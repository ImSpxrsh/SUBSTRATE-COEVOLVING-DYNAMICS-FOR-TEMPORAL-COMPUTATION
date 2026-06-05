"""Vanilla recurrent baseline."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class VanillaRNNBaseline(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.rnn = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.head = nn.Linear(hidden_dim, output_dim)

    def forward(self, u: Tensor, timestamps: Tensor | None = None) -> dict[str, Tensor]:
        hidden, _ = self.rnn(u)
        return {"predictions": self.head(hidden)}

