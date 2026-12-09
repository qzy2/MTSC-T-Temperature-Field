"""MTSC-Transformer model definition (3-layer Pre-LN Transformer encoder)."""

from __future__ import annotations

import torch
from torch import nn


class TransformerClassifier(nn.Module):
    """Multivariate Time-Series Classification Transformer for residual case weighting."""

    def __init__(
        self,
        num_features: int,
        num_classes: int,
        seq_len: int = 3,
        d_model: int = 128,
        nhead: int = 8,
        num_encoder_layers: int = 3,
        dim_feedforward: int = 384,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.d_model = d_model
        self.projection = nn.Sequential(
            nn.Linear(num_features, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.position_embedding = nn.Parameter(torch.zeros(1, seq_len + 1, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers,
            norm=nn.LayerNorm(d_model),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm((seq_len + 1) * d_model),
            nn.Linear((seq_len + 1) * d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, num_classes),
        )
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.position_embedding, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = torch.cat(
            (self.cls_token.expand(x.size(0), -1, -1), self.projection(x)),
            dim=1,
        )
        encoded = self.transformer_encoder(tokens + self.position_embedding)
        return self.classifier(encoded.flatten(1))
