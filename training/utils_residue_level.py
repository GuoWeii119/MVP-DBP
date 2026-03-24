import torch

def construct_pos_indices(labels):
    """
    Build positive-pair indices for contrastive learning (NT-Xent loss).
    labels: labels of the current batch (torch.Tensor)
    """
    pos_idx = (labels == 1).nonzero(as_tuple=True)[0]
    if len(pos_idx) < 2:
        return torch.empty((0, 2), dtype=torch.long)
    
    # Build all ordered positive-positive index pairs
    pairs = []
    for i in pos_idx:
        for j in pos_idx:
            if i != j:
                pairs.append([i.item(), j.item()])
                
    return torch.tensor(pairs, dtype=torch.long)

def dataset_collate_fn_residue_level(batch, max_seq_len=512):
    # batch: [(idx, f1, f2, f3, label, seq_len), ...]
    ids, f1s, f2s, f3s, labels, lens = zip(*batch)
    B = len(batch)
    
    # Infer feature dimensions dynamically
    d1, d2, d3 = f1s[0].shape[1], f2s[0].shape[1], f3s[0].shape[1]
    
    # Initialize padded tensors
    f1_p = torch.zeros(B, max_seq_len, d1)
    f2_p = torch.zeros(B, max_seq_len, d2)
    f3_p = torch.zeros(B, max_seq_len, d3)
    mask = torch.zeros(B, max_seq_len, dtype=torch.bool)
    
    for i, (s1, s2, s3, length) in enumerate(zip(f1s, f2s, f3s, lens)):
        curr_l = min(length, max_seq_len)
        f1_p[i, :curr_l, :] = s1[:curr_l, :]
        f2_p[i, :curr_l, :] = s2[:curr_l, :]
        f3_p[i, :curr_l, :] = s3[:curr_l, :]
        mask[i, :curr_l] = True  # True indicates a valid position
        
    # Build contrastive-learning pair indices
    y = torch.tensor(labels, dtype=torch.long)
    pos_idx = construct_pos_indices(y)
    
    return ids, (f1_p, f2_p, f3_p), mask, y, pos_idx

