"""
Residue-level feature dataset loader.
Loads residue-level PLM features from the feature-L directory
(list format, each item is (seq_len, feature_dim)).
"""

import os
import pickle
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from pathlib import Path


class DBP_ResidueLevel_Dataset(Dataset):
    """
    DNA-binding protein dataset with residue-level PLM features.

    Loads three residue-level PLM feature files:
    - ESM2_L: list, each item is (seq_len, 1280)
    - ProtBert_L: list, each item is (seq_len, 1024)
    - ProtT5_L: list, each item is (seq_len, 1024)
    """
    def __init__(self, 
                 feature_dir,
                 dataset_name='tr',
                 label_file=None,
                 is_training=True,
                 max_seq_len=512):
        """
        Args:
            feature_dir: feature directory (e.g. '../../data_set/feature-L')
            dataset_name: dataset split name ('tr', 'tst', 'train_1075', 'test_186')
            label_file: label CSV path (second column is the label)
            is_training: whether this is training split
            max_seq_len: max sequence length (for truncation/padding)
        """
        self.feature_dir = Path(feature_dir)
        self.dataset_name = dataset_name
        self.is_training = is_training
        self.max_seq_len = max_seq_len
        
        # Load feature files (pickle is used because sequence lengths vary)
        f1_path = self.feature_dir / 'esm2_L' / f'{dataset_name}_ESM2_L.npy'
        f2_path = self.feature_dir / 'protBert_L' / f'{dataset_name}_ProtBert_L.npy'
        f3_path = self.feature_dir / 'protT5_L' / f'{dataset_name}_ProtT5_L.npy'
        
        if not f1_path.exists():
            raise FileNotFoundError(f"Feature file not found: {f1_path}")
        if not f2_path.exists():
            raise FileNotFoundError(f"Feature file not found: {f2_path}")
        if not f3_path.exists():
            raise FileNotFoundError(f"Feature file not found: {f3_path}")
        
        # Load feature arrays (pickle format)
        with open(f1_path, 'rb') as f:
            self.f1_list = pickle.load(f)  # list, each item is (seq_len, 1280)
        with open(f2_path, 'rb') as f:
            self.f2_list = pickle.load(f)  # list, each item is (seq_len, 1024)
        with open(f3_path, 'rb') as f:
            self.f3_list = pickle.load(f)  # list, each item is (seq_len, 1024)
        
        # Check whether feature counts are consistent
        assert len(self.f1_list) == len(self.f2_list) == len(self.f3_list), \
            f"Feature count mismatch: f1={len(self.f1_list)}, f2={len(self.f2_list)}, f3={len(self.f3_list)}"
        
        self.n_samples = len(self.f1_list)
        
        # Load labels
        if label_file is not None:
            if os.path.exists(label_file):
                df = pd.read_csv(label_file)
                data_columns = [int(i) for i in df.columns.tolist()]
                df.columns = data_columns
                self.labels = df[df.columns[1]].values  # second column contains labels
                
                # Ensure label count matches feature count
                if len(self.labels) != self.n_samples:
                    print(f"⚠️  Warning: Label count ({len(self.labels)}) != Feature count ({self.n_samples})")
                    # Truncate or pad to match
                    if len(self.labels) > self.n_samples:
                        self.labels = self.labels[:self.n_samples]
                    else:
                        # If fewer labels than features, pad with 0 (assume negative)
                        self.labels = np.pad(self.labels, (0, self.n_samples - len(self.labels)), 'constant', constant_values=0)
            else:
                print(f"⚠️  Warning: Label file not found: {label_file}, using dummy labels")
                self.labels = np.zeros(self.n_samples, dtype=np.int64)
        else:
            self.labels = np.zeros(self.n_samples, dtype=np.int64)
        
        print(f"Loaded {self.n_samples} samples from {dataset_name}")
        print(f"  ESM2 feature dim: {self.f1_list[0].shape[1] if len(self.f1_list) > 0 else 'N/A'}")
        print(f"  ProtBert feature dim: {self.f2_list[0].shape[1] if len(self.f2_list) > 0 else 'N/A'}")
        print(f"  ProtT5 feature dim: {self.f3_list[0].shape[1] if len(self.f3_list) > 0 else 'N/A'}")
        if label_file:
            print(f"  Positive samples: {self.labels.sum()}, Negative samples: {(self.labels == 0).sum()}")
    
    def __len__(self):
        return self.n_samples
    
    def __getitem__(self, idx):
        """
        Get one sample.
        
        Returns:
            seq_id: sequence id
            f1: ESM2 residue-level feature (seq_len, 1280)
            f2: ProtBert residue-level feature (seq_len, 1024)
            f3: ProtT5 residue-level feature (seq_len, 1024)
            label: label (0 or 1)
            seq_len: original sequence length (used for mask)
        """
        f1 = self.f1_list[idx]  # (seq_len, 1280)
        f2 = self.f2_list[idx]  # (seq_len, 1024)
        f3 = self.f3_list[idx]  # (seq_len, 1024)
        label = self.labels[idx]
        seq_len = f1.shape[0]  # original sequence length
        
        # Convert to torch tensors
        f1 = torch.FloatTensor(f1)
        f2 = torch.FloatTensor(f2)
        f3 = torch.FloatTensor(f3)
        label = torch.LongTensor([label])[0]
        
        return idx, f1, f2, f3, label, seq_len

