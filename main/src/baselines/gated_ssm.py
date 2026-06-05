"""Input-gated state-space baseline."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class _GatedSSMLayer(nn.Module):
    """Causal diagonal state update with input-dependent rates and gates."""

    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.rate_proj = nn.Linear(hidden_dim, hidden_dim)
        self.gate_proj = nn.Linear(hidden_dim, hidden_dim)
        self.candidate_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, dt: Tensor) -> Tensor:
        batch_size, num_steps, hidden_dim = x.shape
        h = x.new_zeros(batch_size, hidden_dim)
        outputs = []
        for step in range(num_steps):
            x_t = x[:, step]
            dt_t = dt[:, step].unsqueeze(-1)
            rate = F.softplus(self.rate_proj(x_t)) + 1.0e-4
            decay = torch.exp(-rate * dt_t.clamp(min=1.0e-4))
            gate = torch.sigmoid(self.gate_proj(x_t))
            candidate = torch.tanh(self.candidate_proj(x_t))
            h = decay * h + (1.0 - decay) * gate * candidate
            outputs.append(self.norm(h + x_t))
        return self.dropout(torch.stack(outputs, dim=1))


class GatedSSMBaseline(nn.Module):
    """Lightweight causal state-space model with timestamp-aware decay.

    This baseline provides a modern recurrent/state-space comparison without
    external kernels or package dependencies.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        assert num_layers >= 1, f"num_layers must be >= 1, got {num_layers}"
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [_GatedSSMLayer(hidden_dim=hidden_dim, dropout=dropout) for _ in range(num_layers)]
        )
        self.output_proj = nn.Linear(hidden_dim, output_dim)

    @staticmethod
    def _delta_t(u: Tensor, timestamps: Tensor | None) -> Tensor:
        batch_size, num_steps, _ = u.shape
        if timestamps is None:
            return u.new_ones(batch_size, num_steps)
        assert timestamps.shape == (batch_size, num_steps), (
            f"Expected timestamps shape ({batch_size},{num_steps}), got {timestamps.shape}"
        )
        dt = timestamps.new_empty(batch_size, num_steps)
        dt[:, 0] = 1.0
        if num_steps > 1:
            dt[:, 1:] = timestamps[:, 1:] - timestamps[:, :-1]
        return dt.to(dtype=u.dtype).clamp(min=1.0e-4)

    def forward(self, u: Tensor, timestamps: Tensor | None = None) -> dict[str, Tensor]:
        dt = self._delta_t(u, timestamps)
        x = self.input_proj(u)
        for layer in self.layers:
            x = layer(x, dt)
        return {"predictions": self.output_proj(x)}
