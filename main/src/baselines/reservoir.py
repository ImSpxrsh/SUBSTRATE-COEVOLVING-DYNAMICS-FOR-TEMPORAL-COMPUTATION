"""Echo-state reservoir baseline."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class ReservoirBaseline(nn.Module):
    """Fixed random recurrent reservoir with trainable readout."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 128,
        spectral_scale: float = 0.9,
        seed: int = 17,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        generator = torch.Generator().manual_seed(seed)
        recurrent = torch.randn(hidden_dim, hidden_dim, generator=generator) / hidden_dim**0.5
        recurrent = recurrent * spectral_scale
        input_weight = torch.randn(input_dim, hidden_dim, generator=generator) / input_dim**0.5
        self.register_buffer("recurrent", recurrent)
        self.register_buffer("input_weight", input_weight)
        self.readout = nn.Linear(hidden_dim, output_dim)

    def forward(self, u: Tensor, timestamps: Tensor | None = None) -> dict[str, Tensor]:
        assert u.ndim == 3, f"Expected u shape (B,T,d_u), got {u.shape}"
        batch_size, num_steps, input_dim = u.shape
        assert input_dim == self.input_dim
        state = torch.zeros(batch_size, self.recurrent.shape[0], device=u.device, dtype=u.dtype)
        states = []
        predictions = []
        for step in range(num_steps):
            state = torch.tanh(state @ self.recurrent + u[:, step] @ self.input_weight)
            states.append(state)
            predictions.append(self.readout(state))
        return {"states": torch.stack(states, dim=1), "predictions": torch.stack(predictions, dim=1)}
