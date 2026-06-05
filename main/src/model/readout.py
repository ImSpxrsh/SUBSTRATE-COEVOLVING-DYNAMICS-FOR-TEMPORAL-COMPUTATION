"""Readout maps latent state and substrate summaries to predictions."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class Readout(nn.Module):
    """Decode y_t from x_t and optionally Theta_t."""

    def __init__(
        self,
        state_dim: int,
        output_dim: int,
        hidden_dim: int = 128,
        mode: str = "state_and_substrate",
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.mode = mode
        input_dim = state_dim if mode == "state" else state_dim + 1
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: Tensor, theta: Tensor) -> Tensor:
        assert x.ndim == 3, f"Expected x shape (B, n, d_x), got {x.shape}"
        batch_size, num_nodes, state_dim = x.shape
        assert state_dim == self.state_dim, f"Expected state dim {self.state_dim}, got {state_dim}"
        assert theta.shape == (batch_size, num_nodes, num_nodes), (
            f"Expected theta shape ({batch_size},{num_nodes},{num_nodes}), got {theta.shape}"
        )

        # Global state summary: mean_i x_i with shape (B, d_x).
        state_summary = x.mean(dim=1)  # (B, d_x)
        if self.mode == "state":
            readout_input = state_summary  # (B, d_x)
        elif self.mode == "state_and_substrate":
            # Substrate summary: mean_{ij} Theta_ij with shape (B, 1).
            substrate_summary = theta.flatten(-2, -1).mean(dim=-1, keepdim=True)  # (B, 1)
            readout_input = torch.cat([state_summary, substrate_summary], dim=-1)  # (B, d_x+1)
        else:
            raise ValueError(f"Unknown readout mode {self.mode}")

        # Prediction y_t = rho(summary(x_t,Theta_t)) with shape (B, d_y).
        prediction = self.mlp(readout_input)  # (B, d_y)
        return prediction

