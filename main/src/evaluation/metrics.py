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


def mape(predictions: Tensor, targets: Tensor, eps: float = 1.0e-5) -> Tensor:
    assert predictions.shape == targets.shape
    denom = targets.abs().clamp(min=eps)
    return ((predictions - targets).abs() / denom).mean()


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


def binary_f1(logits: Tensor, targets: Tensor) -> Tensor:
    assert logits.shape == targets.shape, f"Expected targets {logits.shape}, got {targets.shape}"
    predicted = (torch.sigmoid(logits) >= 0.5)
    labels = targets.bool()
    tp = (predicted & labels).to(torch.float32).sum()
    fp = (predicted & ~labels).to(torch.float32).sum()
    fn = (~predicted & labels).to(torch.float32).sum()
    denom = 2.0 * tp + fp + fn
    if denom == 0:
        return logits.new_tensor(float("nan"))
    return 2.0 * tp / denom


def binary_auprc(logits: Tensor, targets: Tensor) -> Tensor:
    assert logits.shape == targets.shape, f"Expected targets {logits.shape}, got {targets.shape}"
    scores = torch.sigmoid(logits).flatten()
    labels = targets.flatten().to(torch.float32)
    positives = labels.sum()
    if positives == 0:
        return logits.new_tensor(float("nan"))
    order = torch.argsort(scores, descending=True)
    sorted_labels = labels[order]
    tp = sorted_labels.cumsum(dim=0)
    fp = (1.0 - sorted_labels).cumsum(dim=0)
    recall = tp / positives
    precision = tp / (tp + fp).clamp(min=torch.finfo(scores.dtype).eps)
    recall = torch.cat([scores.new_zeros(1), recall])
    precision = torch.cat([scores.new_ones(1), precision])
    return torch.trapezoid(precision, recall)


def balanced_binary_accuracy(logits: Tensor, targets: Tensor) -> Tensor:
    assert logits.shape == targets.shape, f"Expected targets {logits.shape}, got {targets.shape}"
    predicted = (torch.sigmoid(logits) >= 0.5)
    labels = targets.bool()
    positives = labels.sum()
    negatives = labels.numel() - positives
    if positives == 0 or negatives == 0:
        return logits.new_tensor(float("nan"))
    tpr = (predicted & labels).to(torch.float32).sum() / positives
    tnr = (~predicted & ~labels).to(torch.float32).sum() / negatives
    return 0.5 * (tpr + tnr)
