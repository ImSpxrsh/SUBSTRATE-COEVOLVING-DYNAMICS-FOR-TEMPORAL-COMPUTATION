"""Causal temporal convolution baseline."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class _CausalConv1d(nn.Module):
    """1D convolution that never reads future timesteps."""

    def __init__(self, channels: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.left_padding = dilation * (kernel_size - 1)
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=self.left_padding,
        )

    def forward(self, x: Tensor) -> Tensor:
        y = self.conv(x)
        if self.left_padding > 0:
            y = y[..., : -self.left_padding]
        return y


class _TemporalBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.conv1 = _CausalConv1d(hidden_dim, kernel_size, dilation)
        self.conv2 = _CausalConv1d(hidden_dim, kernel_size, dilation)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        y = self.conv1(x.transpose(1, 2)).transpose(1, 2)
        y = self.dropout(self.activation(self.norm1(y)))
        y = self.conv2(y.transpose(1, 2)).transpose(1, 2)
        y = self.dropout(self.activation(self.norm2(y)))
        return residual + y


class TemporalConvNetBaseline(nn.Module):
    """Dilated causal TCN for sequence-to-sequence prediction.

    The receptive field grows exponentially with depth while preserving the
    same output length and the same forward contract as the other baselines.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 5,
        kernel_size: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        assert num_layers >= 1, f"num_layers must be >= 1, got {num_layers}"
        assert kernel_size >= 2, f"kernel_size must be >= 2, got {kernel_size}"
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [
                _TemporalBlock(
                    hidden_dim=hidden_dim,
                    kernel_size=kernel_size,
                    dilation=2**layer,
                    dropout=dropout,
                )
                for layer in range(num_layers)
            ]
        )
        self.output_proj = nn.Linear(hidden_dim, output_dim)

    def forward(self, u: Tensor, timestamps: Tensor | None = None) -> dict[str, Tensor]:
        x = self.input_proj(u)
        for block in self.blocks:
            x = block(x)
        return {"predictions": self.output_proj(x)}
