import torch

from src.evaluation.metrics import (
    balanced_binary_accuracy,
    binary_accuracy,
    binary_auprc,
    binary_auroc,
    binary_f1,
    mape,
    multiclass_accuracy,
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
