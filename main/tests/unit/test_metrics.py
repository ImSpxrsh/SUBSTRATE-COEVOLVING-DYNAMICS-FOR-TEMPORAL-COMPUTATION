import torch

from src.evaluation.metrics import binary_accuracy, binary_auroc, multiclass_accuracy


def test_binary_metrics():
    logits = torch.tensor([[-10.0], [10.0], [4.0], [-3.0]])
    targets = torch.tensor([[0.0], [1.0], [1.0], [0.0]])
    assert binary_accuracy(logits, targets).item() == 1.0
    assert binary_auroc(logits, targets).item() == 1.0


def test_multiclass_accuracy():
    logits = torch.tensor([[[2.0, 0.0], [0.2, 1.0]]])
    targets = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    assert multiclass_accuracy(logits, targets).item() == 1.0

