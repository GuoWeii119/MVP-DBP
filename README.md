# MVP-DBP

Open-source code for MVP-DBP experiments (feature extraction, training, and evaluation).

## Data and precomputed features

**`data_set/feature-L/` is not included in this GitHub repository** (residue-level PLM features are very large). You must either:

- Run the feature extraction scripts below to generate them locally, or  
- Obtain the feature files from another release (e.g. Zenodo) if you publish them separately.

Training and evaluation expect features under `data_set/feature-L/` in the layout described in `training/configs/config_residue_level.yaml` (`esm2_L/`, `protBert_L/`, `protT5_L/`).

---

## 1) Extract residue-level PLM features

Scripts live in `feature-extraction/`. Paths inside the scripts are relative to that folder (`../data_set/...`), so **run each script from `feature-extraction/`** after placing FASTA/CSV inputs under `data_set/` as in the script definitions (e.g. `data_set/data/tr.fasta`, `data_set/data/tst.fasta`, generalization splits under `data_set/Generalization test/`).

Feature extraction dependencies (`transformers`, `biopython`, `sentencepiece`) are listed in `requirements.txt`. Install everything with `pip install -r requirements.txt` (see §2). `sentencepiece` is required for ProtT5.

From the project root:

```bash
cd feature-extraction

python esm2_L.py
python protBert_L.py
python protT5_L.py
```

Each script downloads the corresponding Hugging Face model on first use (or uses your local cache). Outputs are written as **pickle-serialized lists** saved with a `.npy` filename (this matches the training dataloader), for example:

- `../data_set/feature-L/esm2_L/tr_ESM2_L.npy`
- `../data_set/feature-L/protBert_L/tr_ProtBert_L.npy`
- `../data_set/feature-L/protT5_L/tr_ProtT5_L.npy`

To load in Python:

```python
import pickle
with open("path/to/tr_ESM2_L.npy", "rb") as f:
    features = pickle.load(f)  # list of (seq_len, dim) arrays
```

Optional: set `HF_ENDPOINT` if you use a mirror (the scripts set `https://hf-mirror.com` by default).

---

## 2) Create a Conda environment

```bash
conda create -n mvp-dbp python=3.10 -y
conda activate mvp-dbp
```

Install dependencies in the project root:

```bash
pip install -r requirements.txt
```

---

## 3) Train with lambda = 0.7

Training script: `training/train_residue_level.py`

This runs 5-fold training, saves best checkpoints per fold, then ensemble-evaluates on the test set.

From the project root:

```bash
python training/train_residue_level.py --ntxent_weight 0.7
```

Explicit config:

```bash
python training/train_residue_level.py \
  --config training/configs/config_residue_level.yaml \
  --ntxent_weight 0.7
```

### Training outputs

Default output directory: `trainer_config.output_path` in the config (default: `training/checkpoints/cls_only`):

- `training/checkpoints/cls_only/fold_0/*.ckpt` … `fold_4/*.ckpt`
- `training/checkpoints/cls_only/test_ensemble_metrics.txt`
- `training/checkpoints/cls_only/test_ensemble_results.csv`

`test_ensemble_results.csv` contains `true_label`, `pred_prob`, and `pred_label`.

---

## 4) Evaluate with pretrained checkpoints

Evaluation script: `evaluate/evaluate_cls_only_5fold_ensemble_test.py`

By default it loads checkpoints from:

- `evaluate/cls_only_labda=0.7/fold_0/*.ckpt` … `fold_4/*.ckpt`

If multiple checkpoints exist in one fold, the script picks the best by `val_mcc` / `mcc` in the filename.

```bash
python evaluate/evaluate_cls_only_5fold_ensemble_test.py
python evaluate/evaluate_cls_only_5fold_ensemble_test.py --cuda
python evaluate/evaluate_cls_only_5fold_ensemble_test.py --ckpt_dir cls_only_labda=0.7
python evaluate/evaluate_cls_only_5fold_ensemble_test.py --threshold 0.5
```

Custom output paths:

```bash
python evaluate/evaluate_cls_only_5fold_ensemble_test.py \
  --output_dir evaluate/cls_only_labda=0.7 \
  --metrics_name test_ensemble_metrics.txt \
  --results_name test_ensemble_results.csv
```

---

## 5) Config file

Default: `training/configs/config_residue_level.yaml`

Override with `--config`. Main fields:

- Dataset paths (`feature_dir`, `train_label_file`, `test_label_file`)
- Model (`model_config`)
- Training / threshold (`trainer_config`)

---

## 6) Notes

- Without CUDA, scripts fall back to CPU.
- For evaluation, each `fold_*` directory must contain at least one `.ckpt`.
- Add `data_set/feature-L/` to `.gitignore` if you generate features locally and do not want to commit them.
