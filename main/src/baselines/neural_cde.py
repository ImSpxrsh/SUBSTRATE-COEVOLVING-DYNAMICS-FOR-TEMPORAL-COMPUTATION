"""Neural CDE-style controlled differential equation baseline."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class NeuralCDEBaseline(nn.Module):
    """Discrete CDE approximation dz = f(z) dX using input increments."""

    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.initial = nn.Linear(input_dim, hidden_dim)
        self.control_field = nn.Linear(hidden_dim, hidden_dim * input_dim)
        self.readout = nn.Linear(hidden_dim, output_dim)

    def forward(self, u: Tensor, timestamps: Tensor) -> dict[str, Tensor]:
        assert u.ndim == 3, f"Expected u shape (B,T,d_u), got {u.shape}"
        batch_size, num_steps, input_dim = u.shape
        assert input_dim == self.input_dim
        state = torch.tanh(self.initial(u[:, 0]))  # (B,H)
        states = [state]
        predictions = [self.readout(state)]
        for step in range(num_steps - 1):
            du = u[:, step + 1] - u[:, step]  # (B,d_u)
            field = self.control_field(state).reshape(
                batch_size, self.hidden_dim, self.input_dim
            )  # (B,H,d_u)
            dz = torch.einsum("bhd,bd->bh", field, du)  # (B,H)
            state = state + 0.1 * dz  # (B,H)
            states.append(state)
            predictions.append(self.readout(state))
        return {"states": torch.stack(states, dim=1), "predictions": torch.stack(predictions, dim=1)}
