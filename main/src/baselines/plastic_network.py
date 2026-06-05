"""Plastic recurrent network baseline."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class PlasticNetworkBaseline(nn.Module):
    """Recurrent baseline with a differentiable Hebbian hidden matrix."""

    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.base_recurrent = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.readout = nn.Linear(hidden_dim, output_dim)
        self.log_alpha = nn.Parameter(torch.log(torch.tensor(0.05)))
        self.log_beta = nn.Parameter(torch.log(torch.tensor(0.01)))

    def forward(self, u: Tensor, timestamps: Tensor | None = None) -> dict[str, Tensor]:
        assert u.ndim == 3, f"Expected u shape (B,T,d_u), got {u.shape}"
        batch_size, num_steps, input_dim = u.shape
        assert input_dim == self.input_dim
        state = torch.zeros(batch_size, self.hidden_dim, device=u.device, dtype=u.dtype)
        plastic = torch.zeros(batch_size, self.hidden_dim, self.hidden_dim, device=u.device, dtype=u.dtype)
        states = []
        substrates = []
        predictions = []
        alpha = self.log_alpha.exp()
        beta = self.log_beta.exp()
        for step in range(num_steps):
            recurrent = self.base_recurrent(state) + torch.einsum("bij,bj->bi", plastic, state)
            state = torch.tanh(self.input_proj(u[:, step]) + recurrent / float(self.hidden_dim))
            hebbian = torch.einsum("bi,bj->bij", state, state) / float(self.hidden_dim)
            plastic = plastic + 0.1 * (alpha * hebbian - beta * plastic)
            states.append(state)
            substrates.append(plastic)
            predictions.append(self.readout(state))
        return {
            "states": torch.stack(states, dim=1),
            "substrates": torch.stack(substrates, dim=1),
            "predictions": torch.stack(predictions, dim=1),
        }
