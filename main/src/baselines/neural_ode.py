"""Neural ODE-style baseline with explicit Euler integration."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class NeuralODEBaseline(nn.Module):
    """Baseline dx/dt=f(x,u), y=rho(x), without an evolving substrate."""

    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.encoder = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.vector_field = nn.Sequential(
            nn.Linear(hidden_dim + input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.readout = nn.Linear(hidden_dim, output_dim)

    def forward(self, u: Tensor, timestamps: Tensor) -> dict[str, Tensor]:
        assert u.ndim == 3, f"Expected u shape (B,T,d_u), got {u.shape}"
        batch_size, num_steps, input_dim = u.shape
        assert input_dim == self.input_dim, f"Expected input dim {self.input_dim}, got {input_dim}"
        assert timestamps.shape == (batch_size, num_steps)
        _, hidden = self.encoder(u[:, :1])  # (1,B,H)
        state = hidden[-1]  # (B,H)
        states = [state]
        predictions = [self.readout(state)]
        for step in range(num_steps - 1):
            dt = timestamps[:, step + 1] - timestamps[:, step]  # (B,)
            field_input = torch.cat([state, u[:, step]], dim=-1)  # (B,H+d_u)
            dstate = self.vector_field(field_input)  # (B,H)
            state = state + dt.view(batch_size, 1) * dstate * 0.1  # (B,H)
            states.append(state)
            predictions.append(self.readout(state))
        return {"states": torch.stack(states, dim=1), "predictions": torch.stack(predictions, dim=1)}
