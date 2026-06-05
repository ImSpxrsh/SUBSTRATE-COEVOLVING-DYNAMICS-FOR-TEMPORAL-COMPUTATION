"""Initial condition encoder for x(0) and Theta(0)."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from .projection import ProjectionOperator


class InitialConditionEncoder(nn.Module):
    """Encode observed inputs into differentiable initial conditions.

    Mathematical re-derivation:
        The coupled rollout begins from x_0 in R^{B x n x d_x} and
        Theta_0 in R^{B x n x n}. Theta_0 is not a model parameter; it is a
        differentiable function of the observed sequence through this encoder,
        so gradients flow into encoder weights instead of storing a fixed
        substrate tensor in ``model.parameters()``.
    """

    def __init__(
        self,
        input_dim: int,
        state_dim: int,
        num_nodes: int,
        hidden_dim: int = 128,
        window_size: int = 10,
        substrate_init_mode: str = "low_rank",
        low_rank_r: int = 8,
        projection: ProjectionOperator | None = None,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.state_dim = state_dim
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim
        self.window_size = window_size
        self.substrate_init_mode = substrate_init_mode
        self.low_rank_r = low_rank_r
        self.projection = projection if projection is not None else ProjectionOperator("symmetric")

        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.x_head = nn.Linear(hidden_dim, num_nodes * state_dim)
        if substrate_init_mode == "low_rank":
            self.low_rank_head = nn.Linear(hidden_dim, num_nodes * low_rank_r)
            self.full_head = None
        elif substrate_init_mode == "full":
            self.low_rank_head = None
            self.full_head = nn.Linear(hidden_dim, num_nodes * num_nodes)
        else:
            raise ValueError(f"Unknown substrate_init_mode {substrate_init_mode}")

    def forward(self, u: Tensor) -> tuple[Tensor, Tensor]:
        assert u.ndim == 3, f"Expected u shape (B, T, d_u), got {u.shape}"
        batch_size, num_steps, input_dim = u.shape
        assert input_dim == self.input_dim, f"Expected input dim {self.input_dim}, got {input_dim}"
        assert num_steps >= 1, f"Expected at least one observed step, got {num_steps}"

        # Encoder window: the initial conditions depend on the earliest
        # observed context u_{0:min(T,w)} with shape (B, W, d_u).
        window_steps = min(num_steps, self.window_size)
        u_window = u[:, :window_steps]  # (B, W, d_u)

        # Recurrent summary: h_B approximates the history functional E[u].
        _, hidden = self.gru(u_window)  # (1, B, hidden_dim)
        summary = hidden[-1]  # (B, hidden_dim)

        # Initial latent field: x_0 = reshape(W_x summary) in R^{B x n x d_x}.
        x0 = self.x_head(summary).reshape(batch_size, self.num_nodes, self.state_dim)  # (B, n, d_x)

        if self.substrate_init_mode == "low_rank":
            # Low-rank symmetric substrate: Theta_raw = Z Z^T / sqrt(r).
            assert self.low_rank_head is not None
            factors = self.low_rank_head(summary).reshape(
                batch_size, self.num_nodes, self.low_rank_r
            )  # (B, n, r)
            theta_raw = torch.einsum("bir,bjr->bij", factors, factors) / math.sqrt(
                self.low_rank_r
            )  # (B, n, n)
        elif self.substrate_init_mode == "full":
            # Full substrate: a dense differentiable map from summary to R^{n x n}.
            assert self.full_head is not None
            theta_raw = self.full_head(summary).reshape(
                batch_size, self.num_nodes, self.num_nodes
            )  # (B, n, n)
        else:
            raise ValueError(f"Unknown substrate_init_mode {self.substrate_init_mode}")

        # Initial admissible substrate: Theta_0 = Pi_S(Theta_raw).
        theta0 = self.projection(theta_raw)  # (B, n, n)
        return x0, theta0
