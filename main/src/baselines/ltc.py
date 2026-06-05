"""Liquid Time-Constant (LTC) network baseline.

Implements the LTC cell from Hasani et al. (2021) "Liquid Time-constant Networks":
    dx/dt = -[1/τ + f(x,I,t)] x + f(x,I,t) A

where τ are learnable time constants and f(x,I,t) is a neural network.
The key insight: each neuron has a state-dependent time constant that varies
with the input, enabling adaptive temporal processing.

This is the closest published model to SCD — LTC adapts its *dynamics* but not
its *coupling structure*, which is what SCD's co-evolving substrate provides.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class LTCCell(nn.Module):
    """Single LTC cell: dx/dt = -(1/τ + f(x,u)) * x + f(x,u) * A."""

    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        # Neural network computing the gating signal f(x, u).
        self.f_net = nn.Sequential(
            nn.Linear(hidden_dim + input_dim, hidden_dim),
            nn.Sigmoid(),
        )
        # Learnable attractor state and time constants.
        self.A   = nn.Parameter(torch.randn(hidden_dim) * 0.1)
        self.tau = nn.Parameter(torch.ones(hidden_dim))  # will be abs-valued

    def forward(self, x: Tensor, u: Tensor, dt: Tensor) -> Tensor:
        """
        x:  (B, H) current state
        u:  (B, d_u) input at this step
        dt: (B,) time increment
        """
        f = self.f_net(torch.cat([x, u], dim=-1))          # (B, H)
        tau = self.tau.abs().clamp(min=1e-2)                # positive time constants
        # Euler integration of the LTC ODE.
        dx = (-(1.0 / tau + f) * x + f * self.A)           # (B, H)
        return x + dt.unsqueeze(-1) * dx


class LTCBaseline(nn.Module):
    """Multi-layer LTC network for sequence-to-sequence prediction."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 1,
    ) -> None:
        super().__init__()
        self.input_dim  = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Stack of LTC cells — each layer feeds into the next.
        self.cells = nn.ModuleList([
            LTCCell(input_dim if i == 0 else hidden_dim, hidden_dim)
            for i in range(num_layers)
        ])
        self.readout = nn.Linear(hidden_dim, output_dim)

    def forward(self, u: Tensor, timestamps: Tensor) -> dict[str, Tensor]:
        B, T, _ = u.shape
        states = [torch.zeros(B, self.hidden_dim, device=u.device) for _ in self.cells]
        predictions: list[Tensor] = []

        for t in range(T):
            dt = (timestamps[:, t] - timestamps[:, t - 1]) if t > 0 else torch.ones(B, device=u.device)
            x_in = u[:, t]
            for i, cell in enumerate(self.cells):
                states[i] = cell(states[i], x_in, dt)
                x_in = states[i]
            predictions.append(self.readout(states[-1]))

        return {"predictions": torch.stack(predictions, dim=1)}


class LSTMBaseline(nn.Module):
    """LSTM baseline — gated memory, stronger than GRU on long-range tasks."""

    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.head = nn.Linear(hidden_dim, output_dim)

    def forward(self, u: Tensor, timestamps: Tensor | None = None) -> dict[str, Tensor]:
        out, _ = self.lstm(u)
        return {"predictions": self.head(out)}
