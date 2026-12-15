"""Transformer Encoder and CTC Classification Head for SignFlow."""
from __future__ import annotations

import math
from typing import Optional
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for sequence modeling."""

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 512) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # Shape (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x is (B, T, d_model)
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)


class TransformerCTCEncoder(nn.Module):
    """Transformer Encoder with Linear CTC Gloss Classification Head.

    Architecture Details:
    - Reduced configuration designed for RTX 2050 (4 GB VRAM) and efficient convergence:
        * Hidden dimension: 256
        * Transformer layers: 2-3
        * Attention heads: 4-8
        * Feedforward dimension: 512-1024
    - Supports src_key_padding_mask for clean handling of variable-length batches.
    - Linear projection from backbone feature dim (512) to Transformer hidden dim.
    - Linear head projecting to vocab_size logits for CTC loss and greedy decoding.
    """

    def __init__(
        self,
        vocab_size: int,
        input_dim: int = 512,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        # Projection from backbone features to transformer hidden dimension
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
        )

        self.pos_encoder = PositionalEncoding(hidden_dim, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(hidden_dim),
            enable_nested_tensor=False,
        )

        self.classifier = nn.Linear(hidden_dim, vocab_size)

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass through transformer encoder and classification head.

        Args:
            x: Tensor of shape (B, T, input_dim)
            padding_mask: Boolean tensor of shape (B, T), where True indicates padding.

        Returns:
            logits: Tensor of shape (B, T, vocab_size)
        """
        # Linear projection
        h = self.input_proj(x)  # (B, T, hidden_dim)

        # Positional encoding
        h = self.pos_encoder(h)

        # Transformer encoder with padding mask
        out = self.transformer(h, src_key_padding_mask=padding_mask)

        # Classifier to vocabulary logits
        logits = self.classifier(out)  # (B, T, vocab_size)
        return logits
