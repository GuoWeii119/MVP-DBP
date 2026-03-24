"""
Extract ProtT5 residue-level (per-residue) features.
No pooling: keep one embedding per residue.
Output shape per sequence: (seq_len, 1024).
"""

import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
import torch
import pickle

try:
    import sentencepiece  # noqa: F401
except ImportError:
    print("="*60)
    print("Missing required dependency: sentencepiece")
    print("="*60)
    print("\nInstall with:")
    print("  pip install sentencepiece")
    print("="*60)
    raise ImportError("Install sentencepiece: pip install sentencepiece") from None

from transformers import T5EncoderModel, T5Tokenizer
from Bio import SeqIO
import numpy as np
import pandas as pd
import time

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("Loading ProtT5 model...")
print(f"Using device: {device}")

model_name = "Rostlab/prot_t5_xl_half_uniref50-enc"

print("\nTrying to load model from local cache...")
model_loaded = False
tokenizer_loaded = False

try:
    print("Prefer local cache (local_files_only=True)...")
    try:
        model = T5EncoderModel.from_pretrained(model_name, local_files_only=True, use_safetensors=True)
    except Exception:
        print("Safetensors load failed; trying bin format...")
        try:
            model = T5EncoderModel.from_pretrained(model_name, local_files_only=True, use_safetensors=False)
        except ValueError as ve:
            if "torch.load" in str(ve) or "v2.6" in str(ve):
                print("Local bin may be outdated; downloading safetensors from hub...")
                model = T5EncoderModel.from_pretrained(model_name, local_files_only=False, use_safetensors=True)
            else:
                raise

    model = model.to(device)
    model = model.eval()
    print("ProtT5 loaded successfully from local cache.")
    model_loaded = True

    try:
        tokenizer = T5Tokenizer.from_pretrained(model_name, do_lower_case=False, local_files_only=True)
        print("Tokenizer loaded from local cache.")
        tokenizer_loaded = True
    except Exception:
        print("Tokenizer local load failed; downloading from hub...")
        tokenizer = T5Tokenizer.from_pretrained(model_name, do_lower_case=False, local_files_only=False)
        print("Tokenizer downloaded and loaded.")
        tokenizer_loaded = True

except Exception as e:
    error_msg = str(e)
    if "not found" in error_msg.lower() or "local_files_only" in error_msg.lower():
        print("Model not in local cache; downloading from Hugging Face...")
        max_retries = 3
        for attempt in range(max_retries):
            try:
                print(f"\nDownload attempt {attempt + 1}/{max_retries} (model + tokenizer)...")
                try:
                    model = T5EncoderModel.from_pretrained(model_name, local_files_only=False, use_safetensors=True)
                except Exception:
                    model = T5EncoderModel.from_pretrained(model_name, local_files_only=False, use_safetensors=False)
                model = model.to(device)
                model = model.eval()
                print("ProtT5 downloaded and loaded.")
                model_loaded = True

                tokenizer = T5Tokenizer.from_pretrained(model_name, do_lower_case=False, local_files_only=False)
                print("Tokenizer downloaded and loaded.")
                tokenizer_loaded = True
                break
            except Exception:
                if attempt < max_retries - 1:
                    print(f"Retrying in 5 seconds... ({attempt + 2}/{max_retries})")
                    time.sleep(5)
                else:
                    raise
    else:
        raise

if not model_loaded or not tokenizer_loaded:
    raise RuntimeError("Failed to load model or tokenizer")

# Output under: data_set/feature-L/protT5_L/
datasets = [
    {
        'name': 'tr',
        'fasta': '../data_set/data/tr.fasta',
        'csv': None,
        'output': '../data_set/feature-L/protT5_L/tr_ProtT5_L.npy'
    },
    {
        'name': 'tst',
        'fasta': '../data_set/data/tst.fasta',
        'csv': None,
        'output': '../data_set/feature-L/protT5_L/tst_ProtT5_L.npy'
    },
    {
        'name': 'train_1075',
        'fasta': '../data_set/Generalization test/train_1075.fasta',
        'csv': '../data_set/Generalization test/train_1075.csv',
        'output': '../data_set/feature-L/protT5_L/train_1075_ProtT5_L.npy'
    },
    {
        'name': 'test_186',
        'fasta': '../data_set/Generalization test/test_186.fasta',
        'csv': '../data_set/Generalization test/test_186.csv',
        'output': '../data_set/feature-L/protT5_L/test_186_ProtT5_L.npy'
    }
]

for dataset_info in datasets:
    dataset_name = dataset_info['name']
    output_file = dataset_info['output']

    input_file = None
    input_type = None

    if dataset_info.get('fasta') and os.path.exists(dataset_info['fasta']):
        input_file = dataset_info['fasta']
        input_type = 'fasta'
    elif dataset_info.get('csv') and os.path.exists(dataset_info['csv']):
        input_file = dataset_info['csv']
        input_type = 'csv'
    else:
        print(f"\nSkipping {dataset_name}: input file not found")
        continue

    print(f"\n{'='*60}")
    print(f"Processing: {dataset_name}")
    print(f"{'='*60}")

    output_dir = os.path.dirname(output_file)
    os.makedirs(output_dir, exist_ok=True)
    abs_output = os.path.abspath(output_file)
    print(f"Input: {input_file} (type: {input_type})")
    print(f"Output path: {output_file}")
    print(f"Output absolute path: {abs_output}")

    embeddings_list = []

    if input_type == 'fasta':
        sequences = [str(record.seq) for record in SeqIO.parse(input_file, 'fasta')]
    elif input_type == 'csv':
        df = pd.read_csv(input_file, header=0)
        data_columns = [int(i) for i in df.columns.tolist()]
        df.columns = data_columns
        sequences = df[df.columns[0]].astype(str).tolist()

    for idx, sequence in enumerate(sequences):
        seq_len = len(sequence)
        if (idx + 1) % 100 == 0 or idx == 0:
            print(f"Processing sequence {idx + 1}/{len(sequences)} of length {seq_len}")

        # T5 expects space-separated amino acids
        sequence_spaced = ' '.join(list(sequence))

        inputs = tokenizer(sequence_spaced, return_tensors="pt", add_special_tokens=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            try:
                outputs = model(**inputs)
                embeddings = outputs.last_hidden_state
            except RuntimeError as e:
                print(f"  RuntimeError during embedding for sequence length {seq_len}: {e}")
                continue

        # Slice to original sequence length (encoding length may differ)
        emb = embeddings[0, :seq_len, :]

        residue_features = emb.cpu().numpy()
        embeddings_list.append(residue_features)

    if embeddings_list:
        with open(output_file, 'wb') as f:
            pickle.dump(embeddings_list, f)

        seq_lens = [emb.shape[0] for emb in embeddings_list]
        print(f"\nSaved {len(embeddings_list)} residue-level embeddings to: {output_file}")
        print(f"Feature dim: {embeddings_list[0].shape[1]} (per residue)")
        print(f"Sequence length: min={min(seq_lens)}, max={max(seq_lens)}, avg={np.mean(seq_lens):.1f}")
        print(f"List of {len(embeddings_list)} arrays, each (seq_len, 1024)")
    else:
        print(f"\nNo embeddings saved for {dataset_name}")

print("\n" + "="*60)
print("All files processed successfully!")
print("="*60)
print("\nOutput directory: data_set/feature-L/protT5_L/")
print("Format: each .npy file is pickle-serialized list of (seq_len, 1024) numpy arrays")
print("Load: import pickle; open('file.npy','rb') as f: features = pickle.load(f)")
