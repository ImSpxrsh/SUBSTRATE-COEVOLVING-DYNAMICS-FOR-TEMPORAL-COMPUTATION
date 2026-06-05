"""Loss functions for SCD training."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from .regularizers import locality_prior, spatial_coherence, state_smoothness, substrate_smoothness


def prediction_mse(predictions: Tensor, targets: Tensor) -> Tensor:
    assert predictions.shape == targets.shape, f"Expected targets {predictions.shape}, got {targets.shape}"
    return (predictions - targets).pow(2).mean()


def prediction_loss(predictions: Tensor, targets: Tensor, task: str = "regression") -> Tensor:
    assert predictions.shape == targets.shape, f"Expected targets {predictions.shape}, got {targets.shape}"
    if task == "regression":
        return prediction_mse(predictions, targets)
    if task == "binary":
        return F.binary_cross_entropy_with_logits(predictions, targets)
    if task == "multiclass":
        class_targets = targets.argmax(dim=-1)
        return F.cross_entropy(predictions.flatten(0, -2), class_targets.flatten())
    raise ValueError(f"Unknown task {task}")


def total_loss(
    output: dict[str, Tensor],
    targets: Tensor,
    lambda_x: float = 0.01,
    lambda_theta: float = 0.01,
    lambda_grad: float = 0.001,
    lambda_coupling: float = 0.0,
    geo_distance: Tensor | None = None,
    timestamps: Tensor | None = None,
    task: str = "regression",
) -> tuple[Tensor, dict[str, Tensor]]:
    pred_loss = prediction_loss(output["predictions"], targets, task=task)
    mse = prediction_mse(output["predictions"], targets)
    dt = None
    if timestamps is not None:
        assert timestamps.ndim == 2, f"Expected timestamps shape (B,T), got {timestamps.shape}"
        dt = timestamps[:, 1:] - timestamps[:, :-1]  # (B,T-1)
    rx = state_smoothness(output["states"], dt=dt)
    rtheta = substrate_smoothness(output["substrates"], dt=dt)
    rgrad = spatial_coherence(output["substrates"])
    rcoupling = locality_prior(output["substrates"], geo_distance)
    total = pred_loss + lambda_x * rx + lambda_theta * rtheta + lambda_grad * rgrad + lambda_coupling * rcoupling
    return total, {"prediction": pred_loss, "mse": mse, "rx": rx, "rtheta": rtheta, "rgrad": rgrad, "rcoupling": rcoupling}
