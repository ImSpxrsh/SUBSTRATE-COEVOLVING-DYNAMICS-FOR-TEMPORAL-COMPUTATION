"""Projection operators for admissible substrate spaces."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.utils.math_utils import DEFAULT_SPD_EPS, spd_project, sym


class ProjectionOperator(nn.Module):
    """Differentiable projection Pi_S onto an admissible substrate space."""

    def __init__(
        self,
        mode: str = "symmetric",
        eps: float = DEFAULT_SPD_EPS,
        k: int = 8,
        tau: float = 50.0,
        debug: bool = False,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.eps = eps
        self.k = k
        self.tau = tau
        self.debug = debug
        valid_modes = {"symmetric", "spd", "normalized", "sparse_topk", "none"}
        assert mode in valid_modes, f"Unknown projection mode {mode}; expected {valid_modes}"
        assert eps > 0.0, f"SPD epsilon must be positive, got {eps}"
        assert k >= 1, f"Top-k sparsity k must be at least 1, got {k}"
        assert tau > 0.0, f"Top-k temperature tau must be positive, got {tau}"

    def forward(self, theta: Tensor) -> Tensor:
        """Apply the selected projection to theta.

        Mathematical re-derivation:
            The substrate update first forms Theta_raw = Theta + dt * G.
            The admissible trajectory is obtained by Theta_new = Pi_S(Theta_raw).
            Each mode below implements an exact Pi_S specified by the
            admissible set: identity, symmetric subspace, SPD cone,
            row-stochastic simplex rows, or differentiable top-k sparsity.
        """
        assert theta.ndim >= 2, f"Expected theta with shape (..., n, n), got {theta.shape}"
        n_rows = theta.shape[-2]
        n_cols = theta.shape[-1]
        assert n_rows == n_cols, f"Expected square theta, got {theta.shape}"

        if self.mode == "none":
            # Identity projection: Pi(Theta) = Theta keeps shape (..., n, n).
            return theta

        if self.mode == "symmetric":
            # Orthogonal projection under <A,B>_F: Pi_sym(Theta)=(Theta+Theta^T)/2.
            return sym(theta)  # (..., n, n)

        if self.mode == "spd":
            # Spectral SPD projection: V diag(max(lambda, eps)) V^T.
            return spd_project(theta, eps=self.eps, debug=self.debug)  # (..., n, n)

        if self.mode == "normalized":
            # Row-stochastic projection: Pi_norm(Theta)_ij = exp(Theta_ij)/sum_k exp(Theta_ik).
            return F.softmax(theta, dim=-1)  # (..., n, n)

        # Differentiable sparse top-k approximation:
        # Pi_topk(Theta)_ij = Theta_ij * sigmoid(tau * (|Theta_ij| - kappa_i)).
        n = theta.shape[-1]
        k = min(self.k, n)
        kth_index = n - k + 1
        magnitudes = theta.abs()  # (..., n, n)
        kth_values = magnitudes.kthvalue(kth_index, dim=-1).values  # (..., n)
        mask = torch.sigmoid(self.tau * (magnitudes - kth_values.unsqueeze(-1)))  # (..., n, n)
        return theta * mask  # (..., n, n)

