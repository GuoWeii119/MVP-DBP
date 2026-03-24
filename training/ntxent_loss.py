import torch
import torch.nn as nn
import torch.nn.functional as F


def nt_bxent_loss(features, pos_indices, temperature=0.5):
    """
    NT-Xent loss adapted for the DBP task.
    features: (B, d_plm) extracted embeddings
    pos_indices: (N, 2), each row is [idx_i, idx_j] for a positive DBP pair
    temperature: temperature coefficient controlling distribution smoothness
    """
    if pos_indices.numel() == 0 or pos_indices.shape[0] == 0:
        return torch.tensor(0.0, device=features.device, requires_grad=True)

    # 1. Normalize features onto the unit hypersphere
    features = F.normalize(features, dim=1)

    # 2. Compute cosine-similarity matrix (B, B)
    similarity_matrix = torch.matmul(features, features.T)

    # 3. Extract similarities of positive pairs
    # pos_indices[:, 0] is anchor index, pos_indices[:, 1] is paired positive index
    pos_sim = similarity_matrix[pos_indices[:, 0], pos_indices[:, 1]]

    # 4. Use all-pair similarities in the denominator
    logits = similarity_matrix / temperature

    # Loss objective:
    # -log( exp(sim_pos / t) / sum(exp(sim_all / t)) )
    exp_logits = torch.exp(logits)

    # For each anchor i, denominator is the sum over row i similarities
    sum_exp = exp_logits.sum(dim=1)[pos_indices[:, 0]]

    loss = -torch.log(torch.exp(pos_sim / temperature) / (sum_exp + 1e-8))

    return loss.mean()

