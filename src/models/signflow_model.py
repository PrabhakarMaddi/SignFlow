"""Complete SignFlow Model: MC3-18 Backbone + Transformer Encoder + CTC Head."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional
import torch
import torch.nn as nn

from src.models.mc3_18_backbone import MC3Backbone
from src.models.transformer_ctc import TransformerCTCEncoder


class SignFlowModel(nn.Module):
    """SignFlow Continuous Indian Sign Language Recognition Model.

    Pipeline:
        RGB video frames (B, C, T, H, W)
                ↓
        MC3-18 3D CNN (Spatio-Temporal Feature Extraction)
                ↓
        Spatial Average Pooling -> (B, T, 512)
                ↓
        Transformer Encoder (Temporal Self-Attention)
                ↓
        Linear Gloss Classifier -> Logits (B, T, Vocab)
                ↓
        CTC Loss (Training) / Greedy CTC Decoding (Inference)
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        pretrained_backbone: bool = True,
        freeze_backbone: bool = False,
        custom_weights_path: Optional[str | Path] = None,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout

        self.backbone = MC3Backbone(
            pretrained=pretrained_backbone,
            freeze=freeze_backbone,
            custom_weights_path=custom_weights_path,
        )

        self.head = TransformerCTCEncoder(
            vocab_size=vocab_size,
            input_dim=self.backbone.out_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (B, C, T, H, W) video tensor
            padding_mask: (B, T) boolean mask, True where padded

        Returns:
            logits: (B, T, vocab_size)
        """
        feats = self.backbone(x)  # (B, T, 512)

        if padding_mask is not None:
            # Zero out features at padded positions
            feats = feats.masked_fill(padding_mask.unsqueeze(-1), 0.0)

        logits = self.head(feats, padding_mask=padding_mask)  # (B, T, vocab_size)
        return logits

    def get_ctc_logits(
        self,
        x: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return logits transposed to (T, B, vocab_size) for torch.nn.CTCLoss."""
        logits = self.forward(x, padding_mask=padding_mask)
        return logits.transpose(0, 1)  # (T, B, vocab_size)
