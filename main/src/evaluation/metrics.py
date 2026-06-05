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


def binary_accuracy(logits: Tensor, targets: Tensor) -> Tensor:
    assert logits.shape == targets.shape, f"Expected targets {logits.shape}, got {targets.shape}"
    predicted = (torch.sigmoid(logits) >= 0.5).to(targets.dtype)
    return (predicted == targets).to(torch.float32).mean()


def multiclass_accuracy(logits: Tensor, one_hot_targets: Tensor) -> Tensor:
    assert logits.shape == one_hot_targets.shape, f"Expected targets {logits.shape}, got {one_hot_targets.shape}"
    pred = logits.argmax(dim=-1)
    target = one_hot_targets.argmax(dim=-1)
    return (pred == target).to(torch.float32).mean()


def binary_auroc(logits: Tensor, targets: Tensor) -> Tensor:
    assert logits.shape == targets.shape, f"Expected targets {logits.shape}, got {targets.shape}"
    scores = torch.sigmoid(logits).flatten()
    labels = targets.flatten().to(torch.float32)
    positives = labels.sum()
    negatives = labels.numel() - positives
    if positives == 0 or negatives == 0:
        return logits.new_tensor(float("nan"))
    order = torch.argsort(scores)
    ranks = torch.empty_like(scores)
    ranks[order] = torch.arange(1, scores.numel() + 1, device=scores.device, dtype=scores.dtype)
    positive_rank_sum = ranks[labels.bool()].sum()
    auc = (positive_rank_sum - positives * (positives + 1.0) / 2.0) / (positives * negatives)
    return auc
