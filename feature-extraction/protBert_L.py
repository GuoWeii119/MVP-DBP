"""
Extract ProtBert residue-level (per-residue) features.
No pooling: keep one embedding per residue.
Output shape per sequence: (seq_len, 1024).
"""

import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
import torch
from transformers import AutoTokenizer, AutoModel
from Bio import SeqIO
import numpy as np
import pandas as pd
import time
import pickle

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("Loading ProtBert model...")
print(f"Using device: {device}")

model_name = "Rostlab/prot_bert"

print("\nTrying to load model from local cache...")
model_loaded = False

try:
    print("Prefer local cache (local_files_only=True)...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, do_lower_case=False, local_files_only=True)
        model = AutoModel.from_pretrained(model_name, local_files_only=True, use_safetensors=True)
    except Exception:
        print("Safetensors load failed; trying bin format...")
        import warnings
        warnings.filterwarnings("ignore", category=UserWarning)
        tokenizer = AutoTokenizer.from_pretrained(model_name, do_lower_case=False, local_files_only=True)
        try:
            model = AutoModel.from_pretrained(model_name, local_files_only=True, use_safetensors=False)
        except ValueError as ve:
            if "torch.load" in str(ve) or "v2.6" in str(ve):
                print("Local bin may be outdated; downloading safetensors from hub...")
                tokenizer = AutoTokenizer.from_pretrained(model_name, do_lower_case=False, local_files_only=False)
                model = AutoModel.from_pretrained(model_name, local_files_only=False, use_safetensors=True)
            else:
                raise

    model = model.to(device)
    model = model.eval()
    print("ProtBert loaded successfully from local cache.")
    model_loaded = True
except Exception as e:
    error_msg = str(e)
    if "not found" in error_msg.lower() or "local_files_only" in error_msg.lower():
        print("Model not in local cache; downloading from Hugging Face...")
        max_retries = 3
        for attempt in range(max_retries):
            try:
                print(f"\nDownload attempt {attempt + 1}/{max_retries}...")
                tokenizer = AutoTokenizer.from_pretrained(model_name, do_lower_case=False, local_files_only=False)
                try:
                    model = AutoModel.from_pretrained(model_name, local_files_only=False, use_safetensors=True)
                except Exception:
                    model = AutoModel.from_pretrained(model_name, local_files_only=False, use_safetensors=False)
                model = model.to(device)
                model = model.eval()
                print("ProtBert downloaded and loaded successfully.")
                model_loaded = True
                break
            except Exception:
                if attempt < max_retries - 1:
                    print(f"Retrying in 5 seconds... ({attempt + 2}/{max_retries})")
                    time.sleep(5)
                else:
                    raise
    else:
        raise

if not model_loaded:
    raise RuntimeError("Failed to load model")

# Output under: data_set/feature-L/protBert_L/
datasets = [
    {
        'name': 'tr',
        'fasta': '../data_set/data/tr.fasta',
        'csv': None,
        'output': '../data_set/feature-L/protBert_L/tr_ProtBert_L.npy'
    },
    {
        'name': 'tst',
        'fasta': '../data_set/data/tst.fasta',
        'csv': None,
        'output': '../data_set/feature-L/protBert_L/tst_ProtBert_L.npy'
    },
    {
        'name': 'train_1075',
        'fasta': '../data_set/Generalization test/train_1075.fasta',
        'csv': '../data_set/Generalization test/train_1075.csv',
        'output': '../data_set/feature-L/protBert_L/train_1075_ProtBert_L.npy'
    },
    {
        'name': 'test_186',
        'fasta': '../data_set/Generalization test/test_186.fasta',
        'csv': '../data_set/Generalization test/test_186.csv',
        'output': '../data_set/feature-L/protBert_L/test_186_ProtBert_L.npy'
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

        # ProtBert expects space-separated amino acids
        sequence_spaced = ' '.join(list(sequence))
        seq_list = [sequence_spaced]

        try:
            ids = tokenizer.batch_encode_plus(seq_list, add_special_tokens=True, padding=True, truncation=True, max_length=512)
            input_ids = torch.tensor(ids['input_ids']).to(device)
            attention_mask = torch.tensor(ids['attention_mask']).to(device)

            with torch.no_grad():
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                seq_embedding = outputs.last_hidden_state

            seq_len_mask = (attention_mask[0] == 1).sum().item()
            # Skip [CLS] and [SEP]
            seq_emd = seq_embedding[0, 1:seq_len_mask - 1, :]

            # Align token length to original sequence (tokenizer may split some residues)
            if seq_emd.size(0) > seq_len:
                residue_features = seq_emd[:seq_len, :].cpu().numpy()
            elif seq_emd.size(0) < seq_len:
                padding = seq_emd[-1:, :].repeat(seq_len - seq_emd.size(0), 1)
                residue_features = torch.cat([seq_emd, padding], dim=0).cpu().numpy()
            else:
                residue_features = seq_emd.cpu().numpy()

            embeddings_list.append(residue_features)

        except RuntimeError as e:
            print(f"  RuntimeError during embedding for sequence length {seq_len}: {e}")
            continue
        except Exception as e:
            print(f"  Error during embedding: {e}")
            continue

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
print("\nOutput directory: data_set/feature-L/protBert_L/")
print("Format: each .npy file is pickle-serialized list of (seq_len, 1024) numpy arrays")
print("Load: import pickle; open('file.npy','rb') as f: features = pickle.load(f)")
