"""Loss functions for SCD training."""

from __future__ import annotations

import torch
from torch import Tensor

from .regularizers import locality_prior, spatial_coherence, state_smoothness, substrate_smoothness


def prediction_mse(predictions: Tensor, targets: Tensor) -> Tensor:
    assert predictions.shape == targets.shape, f"Expected targets {predictions.shape}, got {targets.shape}"
    return (predictions - targets).pow(2).mean()


def total_loss(
    output: dict[str, Tensor],
    targets: Tensor,
    lambda_x: float = 0.01,
    lambda_theta: float = 0.01,
    lambda_grad: float = 0.001,
    lambda_coupling: float = 0.0,
    geo_distance: Tensor | None = None,
    timestamps: Tensor | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    mse = prediction_mse(output["predictions"], targets)
    dt = None
    if timestamps is not None:
        assert timestamps.ndim == 2, f"Expected timestamps shape (B,T), got {timestamps.shape}"
        dt = timestamps[:, 1:] - timestamps[:, :-1]  # (B,T-1)
    rx = state_smoothness(output["states"], dt=dt)
    rtheta = substrate_smoothness(output["substrates"], dt=dt)
    rgrad = spatial_coherence(output["substrates"])
    rcoupling = locality_prior(output["substrates"], geo_distance)
    total = mse + lambda_x * rx + lambda_theta * rtheta + lambda_grad * rgrad + lambda_coupling * rcoupling
    return total, {"mse": mse, "rx": rx, "rtheta": rtheta, "rgrad": rgrad, "rcoupling": rcoupling}
