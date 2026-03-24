import os
import yaml
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from torch.utils.data import DataLoader
import pytorch_lightning as L
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor, EarlyStopping

# Import custom modules
from dataset_module_residue_level import DBP_ResidueLevel_Dataset
from utils_residue_level import dataset_collate_fn_residue_level
from lightning_module_residue_level import ResidueLevelTrainer

from metrics import calculate_metrics

def train_fold(fold, train_idx, val_idx, full_dataset, config):
    """Single-fold training logic."""
    print(f"\n==== Starting fold {fold} training (CLS Only) ====")

    # Split dataset
    train_set = torch.utils.data.Subset(full_dataset, train_idx)
    val_set = torch.utils.data.Subset(full_dataset, val_idx)

    train_loader = DataLoader(
        train_set,
        batch_size=config['trainer_config']['batch_size'],
        shuffle=True,
        num_workers=config['trainer_config']['num_workers'],
        collate_fn=lambda b: dataset_collate_fn_residue_level(b, config['model_config']['max_seq_len'])
    )

    val_loader = DataLoader(
        val_set,
        batch_size=config['trainer_config']['batch_size'],
        shuffle=False,
        num_workers=config['trainer_config']['num_workers'],
        collate_fn=lambda b: dataset_collate_fn_residue_level(b, config['model_config']['max_seq_len'])
    )

    # Initialize trainer module
    model = ResidueLevelTrainer(config['model_config'], config['trainer_config'])

    # 1. Save best model (monitor val_mcc)
    fold_checkpoint_dir = Path(config['trainer_config']['output_path']) / f"fold_{fold}"
    fold_checkpoint_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_callback = ModelCheckpoint(
        monitor='val_mcc',
        mode='max',
        dirpath=str(fold_checkpoint_dir),
        filename='best-model-{epoch:02d}-{val_mcc:.3f}',
        save_top_k=1,
        save_last=False,
        verbose=False
    )

    # 2. Early stopping
    early_stop_callback = EarlyStopping(
        monitor='val_mcc',
        min_delta=0.001,
        patience=15,
        verbose=True,
        mode='max'
    )

    trainer = L.Trainer(
        max_epochs=config['trainer_config']['epochs'],
        accelerator='auto',
        devices=1,
        callbacks=[checkpoint_callback, early_stop_callback, LearningRateMonitor(logging_interval='epoch')],
        gradient_clip_val=config['trainer_config'].get('grad_clip', 1.0),
        accumulate_grad_batches=config['trainer_config'].get('grad_accum', 1),
        log_every_n_steps=5
    )

    trainer.fit(model, train_loader, val_loader)

    # Print final learned fusion weights for this fold
    if hasattr(model.model, 'fusion_weights'):
        final_weights = torch.softmax(model.model.fusion_weights, dim=0).detach().cpu().numpy()
        print(
            f"Fold {fold} training finished. Learned fusion weights: ESM2={final_weights[0]:.3f}, ProtBert={final_weights[1]:.3f}, ProtT5={final_weights[2]:.3f}")
    else:
        print(f"Fold {fold} training finished. Warning: Model does not have 'fusion_weights' attribute")

    return checkpoint_callback.best_model_path


def main():
    import argparse
    parser = argparse.ArgumentParser(description='CLS Only 5-fold CV. Use --ntxent_weight 0 for CE-only ablation (Section 3.2.2).')
    parser.add_argument('--config', type=str, default=None, help='Path to config YAML (default: configs/config_residue_level.yaml)')
    parser.add_argument('--ntxent_weight', type=float, default=None, help='Override NT-Xent weight (e.g. 0 for CE-only). If 0, output_path becomes checkpoints/cls_only_no_ntxent')
    args = parser.parse_args()

    # 1. Load configuration
    config_path = Path(args.config) if args.config else (Path(__file__).parent / 'configs' / 'config_residue_level.yaml')
    if not config_path.is_absolute():
        config_path = Path(__file__).parent / config_path
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # CLI override: ablation with lambda=0 (CE-only, disable NT-Xent)
    if args.ntxent_weight is not None:
        config['trainer_config']['ntxent_weight'] = args.ntxent_weight
        if args.ntxent_weight == 0:
            config['trainer_config']['output_path'] = 'checkpoints/cls_only_no_ntxent'
            print(f"[Ablation] ntxent_weight=0 (CE-only). Output dir: {config['trainer_config']['output_path']}")

    # Set output path (convert to absolute path)
    output_path = Path(__file__).parent / config['trainer_config']['output_path']
    output_path.mkdir(parents=True, exist_ok=True)
    config['trainer_config']['output_path'] = str(output_path.resolve())

    # Resolve dataset paths (convert relative paths to absolute paths)
    script_dir = Path(__file__).parent.resolve()  # MVP-DBP/training
    project_root = script_dir.parent  # MVP-DBP root

    def resolve_path(path_str):
        """Convert a relative path string to absolute path."""
        path = Path(path_str)
        if path.is_absolute():
            return str(path.resolve())
        # Resolve relative path based on config file location
        return str((config_path.parent / path).resolve())

    # Convert dataset paths
    config['dataset']['feature_dir'] = resolve_path(config['dataset']['feature_dir'])
    config['dataset']['train_label_file'] = resolve_path(config['dataset']['train_label_file'])
    config['dataset']['test_label_file'] = resolve_path(config['dataset']['test_label_file'])

    # Clean old fold directories (avoid stale models/logs)
    print(f"\nCleaning old checkpoint directory: {output_path}")
    import shutil
    for fold_dir in output_path.glob('fold_*'):
        if fold_dir.is_dir():
            print(f"  Removing old directory: {fold_dir}")
            shutil.rmtree(fold_dir)

    # Clean old CSV result file (if it exists)
    old_results = output_path / "test_ensemble_results.csv"
    if old_results.exists():
        print(f"  Removing old result file: {old_results}")
        old_results.unlink()

    L.seed_everything(config.get('seed', 42))

    # 2. Prepare full training set
    full_train_dataset = DBP_ResidueLevel_Dataset(
        feature_dir=config['dataset']['feature_dir'],
        dataset_name=config['dataset']['train_dataset_name'],
        label_file=config['dataset']['train_label_file'],
        max_seq_len=config['model_config']['max_seq_len']
    )

    # 3. 5-fold split
    from sklearn.model_selection import KFold
    kf = KFold(n_splits=config['trainer_config']['k_fold'], shuffle=True, random_state=42)

    best_model_paths = []
    for fold, (train_idx, val_idx) in enumerate(kf.split(np.arange(len(full_train_dataset)))):
        best_path = train_fold(fold, train_idx, val_idx, full_train_dataset, config)
        best_model_paths.append(best_path)

    # 4. Ensemble inference on test set
    exp_label = "CLS Only (no NT-Xent)" if 'no_ntxent' in config['trainer_config']['output_path'] else "CLS Only"
    print(f"\n==== Loading best 5-fold models for test-set ensemble evaluation ({exp_label}) ====")
    test_dataset = DBP_ResidueLevel_Dataset(
        feature_dir=config['dataset']['feature_dir'],
        dataset_name=config['dataset']['test_dataset_name'],
        label_file=config['dataset']['test_label_file'],
        max_seq_len=config['model_config']['max_seq_len']
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config['trainer_config']['batch_size'],
        shuffle=False,
        collate_fn=lambda b: dataset_collate_fn_residue_level(b, config['model_config']['max_seq_len'])
    )

    all_fold_probs = []
    y_true = None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for fold_idx, path in enumerate(best_model_paths):
        print(f"Running inference with fold {fold_idx} model: {Path(path).name}")
        model_module = ResidueLevelTrainer.load_from_checkpoint(path).to(device)
        model_module.eval()

        fold_probs = []
        current_y_true = []

        with torch.no_grad():
            for batch in test_loader:
                _, (f1, f2, f3), mask, y, _ = batch
                logits, _ = model_module.model(f1.to(device), f2.to(device), f3.to(device), mask.to(device))
                probs = torch.softmax(logits, dim=-1)[:, 1]
                fold_probs.append(probs.cpu().numpy())
                current_y_true.append(y.numpy())

        all_fold_probs.append(np.concatenate(fold_probs))
        if y_true is None:
            y_true = np.concatenate(current_y_true)

    # 5. Ensemble logic: average probabilities
    avg_probs = np.mean(all_fold_probs, axis=0)
    final_preds = (avg_probs >= config['trainer_config'].get('threshold', 0.5)).astype(int)

    # 6. Compute metrics
    final_metrics = calculate_metrics(avg_probs, final_preds, y_true)

    print("\n" + "=" * 30)
    print(f"Final test-set ensemble results (5-Fold Ensemble - {exp_label})")
    for k, v in final_metrics.items():
        print(f"{k:10}: {v:.4f}")
    print("=" * 30)

    # Save predictions and metrics
    output_dir = Path(config['trainer_config']['output_path'])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save CSV results
    results_df = pd.DataFrame({
        'true_label': y_true,
        'pred_prob': avg_probs,
        'pred_label': final_preds
    })
    results_df.to_csv(output_dir / "test_ensemble_results.csv", index=False)
    print(f"Results saved to: {output_dir / 'test_ensemble_results.csv'}")

    # Save metrics to text file
    metrics_file = output_dir / "test_ensemble_metrics.txt"
    with open(metrics_file, 'w') as f:
        for k, v in final_metrics.items():
            f.write(f'{k}: {v}\n')
    print(f"Metrics saved to: {metrics_file}")


if __name__ == "__main__":
    main()
