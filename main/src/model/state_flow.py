"""State flow operator F_phi."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.utils.math_utils import log_param, normalized_adjacency


class StateFlow(nn.Module):
    """Compute dx/dt from local drive, nonlocal interaction, and diffusion."""

    def __init__(
        self,
        state_dim: int,
        input_dim: int,
        hidden_dim: int = 128,
        diffusion_weight_init: float = 0.1,
        interaction_temperature_init: float | None = None,
        attention_normalize: bool = False,
        vector_field_scale: float = 0.1,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.attention_normalize = attention_normalize
        self.vector_field_scale = vector_field_scale
        init_tau = 1.0 if interaction_temperature_init is None else interaction_temperature_init
        self.log_interaction_temperature = log_param(init_tau)
        self.log_diffusion_weight = log_param(diffusion_weight_init)
        self.local_mlp = nn.Sequential(
            nn.Linear(state_dim + input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, state_dim),
        )

    def set_auto_temperature(self, num_nodes: int) -> None:
        auto_tau = math.sqrt(float(num_nodes))
        with torch.no_grad():
            self.log_interaction_temperature.copy_(
                torch.tensor(math.log(auto_tau), dtype=self.log_interaction_temperature.dtype)
            )

    def forward(self, x: Tensor, theta: Tensor, u: Tensor) -> Tensor:
        assert x.ndim == 3, f"Expected x shape (B, n, d_x), got {x.shape}"
        batch_size, num_nodes, state_dim = x.shape
        assert state_dim == self.state_dim, f"Expected state dim {self.state_dim}, got {state_dim}"
        assert theta.shape == (batch_size, num_nodes, num_nodes), (
            f"Expected theta shape ({batch_size},{num_nodes},{num_nodes}), got {theta.shape}"
        )
        assert u.shape == (batch_size, self.input_dim), (
            f"Expected u shape ({batch_size},{self.input_dim}), got {u.shape}"
        )

        # Local input at every node: [x_i; u] in R^{d_x+d_u}.
        u_nodes = u.unsqueeze(1).expand(batch_size, num_nodes, self.input_dim)  # (B, n, d_u)
        local_input = torch.cat([x, u_nodes], dim=-1)  # (B, n, d_x+d_u)
        # Local drive: Delta x_i_local = phi([x_i;u]).
        delta_local = self.local_mlp(local_input)  # (B, n, d_x)

        if self.attention_normalize:
            # Optional kernel: K = softmax(Theta/sqrt(d_x)) row-wise.
            kernel = F.softmax(theta / math.sqrt(self.state_dim), dim=-1)  # (B, n, n)
        else:
            # Direct kernel: K_ij = Theta_ij with signed interactions.
            kernel = theta  # (B, n, n)

        # Nonlocal integral discretization:
        # Delta x_i_nonlocal = (1/tau) * (1/n) * sum_j K_ij tanh(x_j).
        sigma_x = torch.tanh(x)  # (B, n, d_x)
        tau = self.log_interaction_temperature.exp()  # ()
        delta_nonlocal = torch.bmm(kernel, sigma_x)  # (B, n, d_x)
        delta_nonlocal = delta_nonlocal / (tau * float(num_nodes))  # (B, n, d_x)

        # Diffusion graph operator: -Lx = (D^{-1/2} A D^{-1/2})x - x.
        adjacency_normalized = normalized_adjacency(theta)  # (B, n, n)
        diffusion_weight = self.log_diffusion_weight.exp()  # ()
        neighbor_average = torch.bmm(adjacency_normalized, x)  # (B, n, d_x)
        delta_diffusion = (neighbor_average - x) * diffusion_weight  # (B, n, d_x)

        # Full vector field: dx/dt = local + nonlocal + diffusion.
        # Stable time-unit scaling: the mathematical vector field is the exact
        # sum of local, nonlocal, and diffusion terms, scaled by a named
        # integration factor to keep explicit Euler rollouts finite for dt=1.
        dx = self.vector_field_scale * (delta_local + delta_nonlocal + delta_diffusion)  # (B, n, d_x)
        return dx
