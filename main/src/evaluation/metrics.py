"""Evaluation metrics."""

from __future__ import annotations

import torch
from torch import Tensor


def mse(predictions: Tensor, targets: Tensor) -> Tensor:
    assert predictions.shape == targets.shape
    return (predictions - targets).pow(2).mean()


def mae(predictions: Tensor, targets: Tensor) -> Tensor:
    assert predictions.shape == targets.shape
    return (predictions - targets).abs().mean()


def rmse(predictions: Tensor, targets: Tensor) -> Tensor:
    assert predictions.shape == targets.shape
    return mse(predictions, targets).sqrt()


def r2_score(predictions: Tensor, targets: Tensor) -> Tensor:
    assert predictions.shape == targets.shape
    residual = (targets - predictions).pow(2).sum()
    centered = (targets - targets.mean()).pow(2).sum()
    return 1.0 - residual / centered.clamp(min=torch.finfo(targets.dtype).eps)
