import torch

from src.evaluation.metrics import (
    balanced_binary_accuracy,
    binary_accuracy,
    binary_auprc,
    binary_auroc,
    binary_f1,
    mape,
    multiclass_accuracy,
    r2_score,
)


def test_binary_metrics():
    logits = torch.tensor([[-10.0], [10.0], [4.0], [-3.0]])
    targets = torch.tensor([[0.0], [1.0], [1.0], [0.0]])
    assert binary_accuracy(logits, targets).item() == 1.0
    assert balanced_binary_accuracy(logits, targets).item() == 1.0
    assert binary_auroc(logits, targets).item() == 1.0
    assert binary_auprc(logits, targets).item() > 0.99
    assert binary_f1(logits, targets).item() == 1.0


def test_multiclass_accuracy():
    logits = torch.tensor([[[2.0, 0.0], [0.2, 1.0]]])
    targets = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    assert multiclass_accuracy(logits, targets).item() == 1.0


def test_mape():
    predictions = torch.tensor([2.0, 4.0])
    targets = torch.tensor([1.0, 2.0])
    assert mape(predictions, targets).item() == 1.0


def test_r2_score_perfect():
    targets = torch.tensor([1.0, 2.0, 3.0, 4.0])
    assert abs(r2_score(targets, targets).item() - 1.0) < 1e-6


def test_r2_score_mean_predictor():
    targets = torch.tensor([1.0, 2.0, 3.0, 4.0])
    mean_pred = targets.mean().expand_as(targets)
    assert abs(r2_score(mean_pred, targets).item()) < 1e-6


def test_r2_score_negative_for_bad_predictor():
    targets = torch.tensor([1.0, 2.0, 3.0, 4.0])
    bad_pred = -targets
    assert r2_score(bad_pred, targets).item() < 0.0
