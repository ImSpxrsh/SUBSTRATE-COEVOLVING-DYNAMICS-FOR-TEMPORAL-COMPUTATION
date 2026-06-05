"""Substrate update operator G_psi."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from src.utils.math_utils import log_param


class SubstrateUpdate(nn.Module):
    """Compute dTheta/dt = alpha U[x] - beta Theta + gamma S[x,Theta]."""

    def __init__(
        self,
        state_dim: int,
        hidden_dim: int = 128,
        update_mode: str = "attention",
        log_alpha_init: float = -2.303,
        log_beta_init: float = -4.605,
        log_gamma_init: float = -2.996,
        factored_rank: int = 16,
        use_factored_s: bool = True,
        full_s_threshold: int = 16,
        vector_field_scale: float = 0.1,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.update_mode = update_mode
        self.factored_rank = factored_rank
        self.use_factored_s = use_factored_s
        self.full_s_threshold = full_s_threshold
        self.vector_field_scale = vector_field_scale

        self.log_alpha = nn.Parameter(torch.tensor(log_alpha_init, dtype=torch.float32))
        self.log_beta = nn.Parameter(torch.tensor(log_beta_init, dtype=torch.float32))
        self.log_gamma = nn.Parameter(torch.tensor(log_gamma_init, dtype=torch.float32))

        self.W_h = nn.Linear(state_dim, hidden_dim)
        self.W_Q = nn.Linear(state_dim, hidden_dim)
        self.W_K = nn.Linear(state_dim, hidden_dim)
        self.node_mlp = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, factored_rank),
        )
        self.substrate_summary = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, factored_rank),
        )
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * state_dim + 1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def compute_U(self, x: Tensor) -> Tensor:
        assert x.ndim == 3, f"Expected x shape (B, n, d_x), got {x.shape}"
        batch_size, num_nodes, state_dim = x.shape
        assert state_dim == self.state_dim, f"Expected state dim {self.state_dim}, got {state_dim}"

        if self.update_mode == "hebbian":
            # Hebbian features: h_i = tanh(W_h x_i) with shape (B, n, d_h).
            h = torch.tanh(self.W_h(x))  # (B, n, d_h)
            # Hebbian reinforcement: U_ij = <h_i,h_j>/d_h with shape (B, n, n).
            return torch.bmm(h, h.transpose(1, 2)) / self.hidden_dim

        if self.update_mode == "attention":
            # Query/key maps: Q_i=W_Q x_i and K_j=W_K x_j with shape (B, n, d_h).
            query = self.W_Q(x)  # (B, n, d_h)
            key = self.W_K(x)  # (B, n, d_h)
            # Attention-style reinforcement without softmax:
            # U_ij = <Q_i,K_j>/sqrt(d_h), preserving signed interactions.
            return torch.bmm(query, key.transpose(1, 2)) / math.sqrt(self.hidden_dim)

        if self.update_mode == "combined":
            # Combined reinforcement is the exact average of Hebbian and
            # attention variants specified for U[x].
            h = torch.tanh(self.W_h(x))  # (B, n, d_h)
            hebbian = torch.bmm(h, h.transpose(1, 2)) / self.hidden_dim  # (B, n, n)
            query = self.W_Q(x)  # (B, n, d_h)
            key = self.W_K(x)  # (B, n, d_h)
            attention = torch.bmm(query, key.transpose(1, 2)) / math.sqrt(
                self.hidden_dim
            )  # (B, n, n)
            return 0.5 * hebbian + 0.5 * attention  # (B, n, n)

        raise ValueError(f"Unknown update_mode {self.update_mode}")

    def compute_S(self, x: Tensor, theta: Tensor) -> Tensor:
        assert x.ndim == 3, f"Expected x shape (B, n, d_x), got {x.shape}"
        batch_size, num_nodes, state_dim = x.shape
        assert theta.shape == (batch_size, num_nodes, num_nodes), (
            f"Expected theta shape ({batch_size},{num_nodes},{num_nodes}), got {theta.shape}"
        )

        if (not self.use_factored_s) and num_nodes <= self.full_s_threshold:
            # Pair expansion: x_i and x_j are broadcast to all directed edges.
            xi = x.unsqueeze(2).expand(batch_size, num_nodes, num_nodes, state_dim)  # (B, n, n, d_x)
            xj = x.unsqueeze(1).expand(batch_size, num_nodes, num_nodes, state_dim)  # (B, n, n, d_x)
            theta_edge = theta.unsqueeze(-1)  # (B, n, n, 1)
            # Edge feature [x_i; x_j; Theta_ij] with shape (B, n, n, 2*d_x+1).
            edge_feat = torch.cat([xi, xj, theta_edge], dim=-1)  # (B, n, n, 2*d_x+1)
            # Full structured correction: scalar MLP per edge, vectorized.
            return self.edge_mlp(edge_feat).squeeze(-1)  # (B, n, n)

        # Node embeddings: v_i = MLP_v(x_i) with shape (B, n, r).
        node = self.node_mlp(x)  # (B, n, r)
        # Global substrate summary: mean flatten(Theta) in shape (B, 1).
        theta_mean = theta.mean(dim=(-1, -2)).unsqueeze(-1)  # (B, 1)
        # Summary gate: s = MLP_s(mean Theta) with shape (B, r).
        summary = self.substrate_summary(theta_mean)  # (B, r)
        # Factored correction: S_ij = sum_r v_ir s_r v_jr with shape (B, n, n).
        weighted_node = node * summary.unsqueeze(1)  # (B, n, r)
        return torch.bmm(weighted_node, node.transpose(1, 2))  # (B, n, n)

    def forward(self, x: Tensor, theta: Tensor, u: Tensor | None = None) -> Tensor:
        """Return dTheta before projection."""
        assert x.ndim == 3, f"Expected x shape (B, n, d_x), got {x.shape}"
        batch_size, num_nodes, state_dim = x.shape
        assert state_dim == self.state_dim, f"Expected state dim {self.state_dim}, got {state_dim}"
        assert theta.shape == (batch_size, num_nodes, num_nodes), (
            f"Expected theta shape ({batch_size},{num_nodes},{num_nodes}), got {theta.shape}"
        )
        if u is not None:
            assert u.shape[0] == batch_size, f"Batch size mismatch: x has {batch_size}, u has {u.shape[0]}"

        # Positive coefficients: alpha,beta,gamma = exp(log coefficients),
        # which enforces strict positivity without gradient-killing clamps.
        alpha = self.log_alpha.exp()  # ()
        beta = self.log_beta.exp()  # ()
        gamma = self.log_gamma.exp()  # ()

        # Reinforcement U[x], decay target Theta, and structured correction S[x,Theta].
        U = self.compute_U(x)  # (B, n, n)
        D_term = theta  # (B, n, n)
        S = self.compute_S(x, theta)  # (B, n, n)

        # Coupled substrate vector field: dTheta/dt = alpha U - beta Theta + gamma S.
        # Stable time-unit scaling: dTheta/dt remains the specified
        # alpha U - beta Theta + gamma S field, multiplied by a named
        # integration scale so unit-spaced synthetic timestamps do not
        # numerically overflow before training can regulate the dynamics.
        dtheta = self.vector_field_scale * (alpha * U - beta * D_term + gamma * S)  # (B, n, n)
        return dtheta
