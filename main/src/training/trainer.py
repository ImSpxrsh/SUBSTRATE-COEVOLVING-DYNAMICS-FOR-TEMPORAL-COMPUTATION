"""Trainer for SCD research experiments."""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader

from .losses import total_loss
from src.evaluation.metrics import (
    balanced_binary_accuracy,
    binary_accuracy,
    binary_auprc,
    binary_auroc,
    binary_f1,
    mae,
    mape,
    mse,
    multiclass_accuracy,
    rmse,
)


def check_gradient_health(model: nn.Module) -> bool:
    import warnings

    issues: list[str] = []
    for name, param in model.named_parameters():
        if param.grad is None:
            issues.append(f"DEAD: {name} has no gradient")
        elif param.grad.abs().max() < 1e-10:
            issues.append(f"VANISHING: {name} grad norm = {param.grad.norm():.2e}")
        elif param.grad.abs().max() > 1e3:
            issues.append(f"EXPLODING: {name} grad norm = {param.grad.norm():.2e}")
    for issue in issues:
        warnings.warn(issue)
    return len(issues) == 0


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        lr: float = 1.0e-3,
        grad_clip: float = 1.0,
        weight_decay: float = 1.0e-4,
        device: torch.device | str | None = None,
        task: str = "regression",
    ) -> None:
        self.model = model
        self.grad_clip = grad_clip
        self.device = torch.device("cpu") if device is None else torch.device(device)
        self.task = task
        self.model.to(self.device)
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    def _move_batch(self, batch):
        u, timestamps, y = batch
        return u.to(self.device), timestamps.to(self.device), y.to(self.device)

    def train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total = 0.0
        count = 0
        for batch in loader:
            u, timestamps, y = self._move_batch(batch)
            self.optimizer.zero_grad(set_to_none=True)
            output = self.model(u, timestamps, y)
            loss, _ = total_loss(output, y, timestamps=timestamps, task=self.task)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()
            total += float(loss.detach())
            count += 1
        return total / max(count, 1)

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> dict[str, float]:
        self.model.eval()
        accum: dict[str, float] = {}
        metric_counts: dict[str, int] = {}
        total_motion = 0.0
        count = 0
        from src.utils.math_utils import substrate_motion

        for batch in loader:
            u, timestamps, y = self._move_batch(batch)
            output = self.model(u, timestamps, y)
            predictions = output["predictions"]
            motion = substrate_motion(output["substrates"])
            metrics = {
                "mse": mse(predictions, y),
                "mae": mae(predictions, y),
                "rmse": rmse(predictions, y),
                "mape": mape(predictions, y),
            }
            if self.task == "binary":
                metrics["accuracy"] = binary_accuracy(predictions, y)
                metrics["balanced_accuracy"] = balanced_binary_accuracy(predictions, y)
                metrics["auroc"] = binary_auroc(predictions, y)
                metrics["auprc"] = binary_auprc(predictions, y)
                metrics["f1"] = binary_f1(predictions, y)
            elif self.task == "multiclass":
                metrics["accuracy"] = multiclass_accuracy(predictions, y)
            for name, value in metrics.items():
                if torch.isfinite(value):
                    accum[name] = accum.get(name, 0.0) + float(value.detach())
                    metric_counts[name] = metric_counts.get(name, 0) + 1
            total_motion += float(motion.detach())
            count += 1
        denom = max(count, 1)
        result = {name: value / max(metric_counts.get(name, 1), 1) for name, value in accum.items()}
        result["substrate_motion"] = total_motion / denom
        return result

    def fit(self, train_loader: DataLoader, val_loader: DataLoader | None = None, epochs: int = 20) -> list[dict[str, float]]:
        history: list[dict[str, float]] = []
        for epoch in range(epochs):
            train_loss = self.train_epoch(train_loader)
            row = {"epoch": float(epoch), "train_loss": train_loss}
            if val_loader is not None:
                row.update({f"val_{k}": v for k, v in self.evaluate(val_loader).items()})
            history.append(row)
        return history
