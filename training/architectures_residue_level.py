import torch
import torch.nn as nn
import torch.nn.init as init
import math
from torch.nn import TransformerEncoder, TransformerEncoderLayer

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1024):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class ResidueLevelDBPFuse_CLSOnly(nn.Module):
    """
    Residue-level PLM fusion model (CLS-Only).

    Pipeline:
    1. Projection layers to align dimensions of three PLMs
    2. Learnable weighted fusion: w[0]*z1 + w[1]*z2 + w[2]*z3
    3. Add CLS token + positional encoding
    4. Transformer encoder processing
    5. Extract CLS token feature: cls_out
    6. Feed directly to classifier (skip gated residual connection)
    """
    def __init__(self, 
                 input_dim_1=1280, input_dim_2=1024, input_dim_3=1024, 
                 d_plm=256, num_heads_transformer=4, 
                 num_layers_transformers=2, n_classes=2, drop=0.5, max_seq_len=512):
        super(ResidueLevelDBPFuse_CLSOnly, self).__init__()
        
        # 1. Projection layers (align dimensions across PLMs)
        self.proj_1 = nn.Sequential(nn.Linear(input_dim_1, d_plm), nn.GELU(), nn.Dropout(drop))
        self.proj_2 = nn.Sequential(nn.Linear(input_dim_2, d_plm), nn.GELU(), nn.Dropout(drop))
        self.proj_3 = nn.Sequential(nn.Linear(input_dim_3, d_plm), nn.GELU(), nn.Dropout(drop))

        # 2. Learnable fusion weights
        self.fusion_weights = nn.Parameter(torch.ones(3))

        # 3. Positional encoding and CLS token
        self.pos_encoder = PositionalEncoding(d_plm, max_len=max_seq_len + 1)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_plm))
        
        # 4. Transformer self-attention encoder
        encoder_layer = TransformerEncoderLayer(
            d_model=d_plm, nhead=num_heads_transformer, dim_feedforward=d_plm * 4,
            dropout=drop, activation='gelu', batch_first=True
        )
        self.transformer_encoder = TransformerEncoder(encoder_layer, num_layers=num_layers_transformers)

        # 5. Classifier head (use cls_out directly, no gated residual)
        self.classifier = nn.Sequential(
            nn.Linear(d_plm, d_plm // 2),
            nn.BatchNorm1d(d_plm // 2),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d_plm // 2, n_classes)
        )
        
        self._init_weights()

    def _init_weights(self):
        """Initialize weights."""
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, f1, f2, f3, mask=None):
        """
        Args:
            f1: ESM2 residue-level features (B, L, 1280)
            f2: ProtBert residue-level features (B, L, 1024)
            f3: ProtT5 residue-level features (B, L, 1024)
            mask: valid-position mask (B, L), where True means valid
        
        Returns:
            logits: classification logits (B, 2)
            embeddings: features for contrastive learning (B, d_plm), here cls_out
        """
        B, L, _ = f1.size()
        
        # 1. Project to unified embedding dimension
        z1 = self.proj_1(f1)  # (B, L, 256)
        z2 = self.proj_2(f2)  # (B, L, 256)
        z3 = self.proj_3(f3)  # (B, L, 256)

        # 2. Learnable weighted fusion
        w = torch.softmax(self.fusion_weights, dim=0)
        f_res = w[0] * z1 + w[1] * z2 + w[2] * z3  # (B, L, 256)

        # 3. Build input sequence: [CLS] + [Residue Features]
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, f_res), dim=1)  # (B, L+1, d_plm)
        
        # 4. Build Transformer padding mask
        if mask is not None:
            # CLS token is always valid (True)
            cls_mask = torch.ones(B, 1, dtype=torch.bool, device=mask.device)
            full_mask = torch.cat([cls_mask, mask], dim=1)
            # In PyTorch Transformer, True means masked
            src_key_mask = ~full_mask 
        else:
            src_key_mask = None

        # 5. Transformer interaction with positional encoding
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x, src_key_padding_mask=src_key_mask)
        
        # 6. Extract interaction-aware CLS token feature
        cls_out = x[:, 0, :]  # (B, 256)

        # 7. Feed directly to classifier (no gated residual)
        logits = self.classifier(cls_out)  # (B, 2)

        # Return logits and embeddings (cls_out used for contrastive learning)
        return logits, cls_out

