"""Causal Transformer baseline for sequence-to-sequence prediction."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class CausalTransformerBaseline(nn.Module):
    """Causal (autoregressive) Transformer — each output depends only on past inputs.

    Architecture:
        input projection → N × (causal self-attention + FFN) → output projection
    Positional encoding is sinusoidal and accounts for irregular timestamps.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        max_len: int = 512,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.output_proj = nn.Linear(hidden_dim, output_dim)
        self.max_len = max_len

        # Learnable sinusoidal positional encoding table.
        pe = torch.zeros(max_len, hidden_dim)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, hidden_dim, 2).float() * (-math.log(10000.0) / hidden_dim))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def _causal_mask(self, T: int, device: torch.device) -> Tensor:
        """Upper-triangular mask so position t only attends to positions ≤ t."""
        return torch.triu(torch.ones(T, T, device=device), diagonal=1).bool()

    def forward(self, u: Tensor, timestamps: Tensor | None = None) -> dict[str, Tensor]:
        B, T, _ = u.shape
        x = self.input_proj(u)  # (B, T, H)

        # Add positional encoding — use integer step index (not raw time).
        x = x + self.pe[:T].unsqueeze(0)

        mask = self._causal_mask(T, u.device)
        x = self.transformer(x, mask=mask, is_causal=True)
        return {"predictions": self.output_proj(x)}
