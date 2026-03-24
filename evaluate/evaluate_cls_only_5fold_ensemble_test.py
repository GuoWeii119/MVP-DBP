#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Load CLS-Only 5-fold checkpoints on the independent test set (tst),
average positive-class probabilities, apply thresholding, and save metrics.

By default, checkpoints are loaded from:
    evaluate/cls_only_labda=0.7/fold_{0..4}

Outputs (written to --ckpt_dir or --output_dir by default):
    test_ensemble_metrics.txt
    test_ensemble_results.csv
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

# Paths inside the MVP-DBP project
_THIS = Path(__file__).resolve().parent
PROJECT_ROOT = _THIS.parent
TRAINING_DIR = PROJECT_ROOT / "training"
sys.path.insert(0, str(TRAINING_DIR))

from dataset_module_residue_level import DBP_ResidueLevel_Dataset  # noqa: E402
from lightning_module_residue_level import ResidueLevelTrainer  # noqa: E402
from metrics import calculate_metrics  # noqa: E402
from utils_residue_level import dataset_collate_fn_residue_level  # noqa: E402


def extract_mcc_from_filename(filename: str) -> float:
    """Extract MCC from a checkpoint filename for best-ckpt selection."""
    match = re.search(r"(?:mcc|val_mcc)=([\d.]+)", filename)
    if match:
        try:
            return float(match.group(1).rstrip("."))
        except ValueError:
            return 0.0
    return 0.0


def load_cls_only_five_folds(
    ckpt_root: Path,
    config: dict,
    device: torch.device,
    n_folds: int = 5,
) -> list:
    """Load the best .ckpt (by val_mcc) from each fold directory."""
    model_config = config["model_config"]
    trainer_config = config["trainer_config"]
    models = []
    for fold in range(n_folds):
        fold_dir = ckpt_root / f"fold_{fold}"
        if not fold_dir.is_dir():
            raise FileNotFoundError(f"Missing directory: {fold_dir}")
        ckpts = [f for f in os.listdir(fold_dir) if f.endswith(".ckpt")]
        if not ckpts:
            raise FileNotFoundError(f"No .ckpt files found in {fold_dir}")
        best = sorted(ckpts, key=extract_mcc_from_filename)[-1]
        ckpt_path = fold_dir / best
        print(f"  Fold {fold}: {best}")
        model = ResidueLevelTrainer.load_from_checkpoint(
            str(ckpt_path),
            model_config=model_config,
            trainer_config=trainer_config,
            map_location=device,
        )
        model.eval()
        model.to(device)
        models.append(model)
    return models


def get_cls_only_probs(model: ResidueLevelTrainer, dataloader: DataLoader, device: torch.device) -> np.ndarray:
    """Return positive-class probabilities (N,) in dataloader order."""
    chunks: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for batch in dataloader:
            _, (f1, f2, f3), mask, _, _ = batch
            f1 = f1.to(device)
            f2 = f2.to(device)
            f3 = f3.to(device)
            mask = mask.to(device)
            logits, _ = model.model(f1, f2, f3, mask)
            if logits.size(1) == 2:
                p = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            else:
                p = torch.sigmoid(logits).squeeze(1).cpu().numpy()
            chunks.append(np.asarray(p).reshape(-1))
    return np.concatenate(chunks, axis=0)


def collect_labels(dataloader: DataLoader) -> np.ndarray:
    """Return ground-truth labels (N,) in dataloader order."""
    parts: list[np.ndarray] = []
    for batch in dataloader:
        _, _, _, y, _ = batch
        parts.append(y.cpu().numpy().reshape(-1))
    return np.concatenate(parts, axis=0)


def resolve_from_config_path(path_str: str, config_path: Path) -> Path:
    """Resolve relative paths from config location; keep absolute paths unchanged."""
    p = Path(path_str)
    if p.is_absolute():
        return p.resolve()
    return (config_path.parent / p).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate CLS-Only 5-fold ensemble on tst with mean probability",
    )
    parser.add_argument(
        "--ckpt_dir",
        type=str,
        default="cls_only_labda=0.7",
        help="5-fold checkpoint root relative to evaluate/ (contains fold_0..fold_4)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "training" / "configs" / "config_residue_level.yaml"),
        help="CLS-Only config file (model_config / trainer_config / dataset)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="",
        help="Output directory for metrics and csv; default is --ckpt_dir",
    )
    parser.add_argument(
        "--metrics_name",
        type=str,
        default="test_ensemble_metrics.txt",
    )
    parser.add_argument(
        "--results_name",
        type=str,
        default="test_ensemble_results.csv",
    )
    parser.add_argument("--cuda", action="store_true", help="Use GPU when available")
    parser.add_argument("--threshold", type=float, default=None, help="Classification threshold; default from config trainer_config.threshold")
    args = parser.parse_args()

    device = torch.device("cuda" if (args.cuda and torch.cuda.is_available()) else "cpu")
    print(f"Device: {device}")

    config_path = Path(args.config)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    ckpt_root = Path(args.ckpt_dir)
    if not ckpt_root.is_absolute():
        ckpt_root = (_THIS / ckpt_root).resolve()
    print(f"Checkpoint root: {ckpt_root}")

    out_dir = Path(args.output_dir) if args.output_dir.strip() else ckpt_root
    if not out_dir.is_absolute():
        out_dir = (_THIS / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ds_cfg = config["dataset"]
    feature_dir = resolve_from_config_path(ds_cfg["feature_dir"], config_path)
    label_file = resolve_from_config_path(ds_cfg["test_label_file"], config_path)
    test_name = ds_cfg.get("test_dataset_name", "tst")
    max_seq_len = int(config["model_config"]["max_seq_len"])
    batch_size = int(config["trainer_config"].get("batch_size", 16))
    threshold = float(args.threshold if args.threshold is not None else config["trainer_config"].get("threshold", 0.5))

    print(f"  feature_dir = {feature_dir}")
    print(f"  label_file  = {label_file}")
    print(f"  dataset_name = {test_name}, threshold = {threshold}")

    test_dataset = DBP_ResidueLevel_Dataset(
        feature_dir=str(feature_dir),
        dataset_name=test_name,
        label_file=str(label_file),
        is_training=False,
        max_seq_len=max_seq_len,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: dataset_collate_fn_residue_level(b, max_seq_len=max_seq_len),
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    print("Loading 5-fold models...")
    models = load_cls_only_five_folds(ckpt_root, config, device, n_folds=5)

    all_fold_probs: list[np.ndarray] = []
    for fold, m in enumerate(models):
        p = get_cls_only_probs(m, test_loader, device)
        all_fold_probs.append(p)
        print(f"  Fold {fold} prob shape: {p.shape}, range [{p.min():.4f}, {p.max():.4f}]")

    avg_probs = np.mean(np.stack(all_fold_probs, axis=0), axis=0)
    y_true = collect_labels(test_loader).astype(np.int64)
    if len(y_true) != len(avg_probs):
        raise RuntimeError(f"Label count {len(y_true)} does not match prediction count {len(avg_probs)}")

    y_pred = (avg_probs >= threshold).astype(int)
    metrics = calculate_metrics(avg_probs, y_pred, y_true)

    print("\n=== Test set — 5-fold CLS-Only ensemble (mean probability) ===")
    for k, v in metrics.items():
        if k in ("tp", "tn", "fp", "fn"):
            print(f"  {k}: {int(v)}")
        else:
            print(f"  {k}: {v:.6f}")

    metrics_path = out_dir / args.metrics_name
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write("Lambda 0.7 - 5-Fold Ensemble (avg prob) on test set\n")
        for k, v in metrics.items():
            if k in ("tp", "tn", "fp", "fn"):
                f.write(f"{k}: {int(v)}\n")
            else:
                f.write(f"{k}: {v}\n")
    print(f"\nMetrics saved to {metrics_path}")

    results_df = pd.DataFrame(
        {
            "true_label": y_true,
            "pred_prob": avg_probs,
            "pred_label": y_pred,
        }
    )
    csv_path = out_dir / args.results_name
    results_df.to_csv(csv_path, index=False)
    print(f"Per-sample results saved to {csv_path}")


if __name__ == "__main__":
    main()
