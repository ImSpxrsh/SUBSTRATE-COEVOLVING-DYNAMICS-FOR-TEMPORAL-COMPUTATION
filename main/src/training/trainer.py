"""Trainer for SCD research experiments."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.utils.data import DataLoader

from .losses import prediction_loss, total_loss
from src.model.scd_model import SCDModel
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
    r2_score,
    rmse,
)


class CompatModel(nn.Module):
    """Wraps a model so Trainer can always call ``forward(u, timestamps, y)``.

    Baselines may only accept 2-3 positional args; this adapter silently
    drops ``y`` if the underlying model raises ``TypeError``.
    """

    def __init__(self, base: nn.Module) -> None:
        super().__init__()
        self.base = base

    def forward(self, u, timestamps, y=None):
        try:
            return self.base(u, timestamps, y)
        except TypeError:
            return self.base(u, timestamps)

    def parameters(self, recurse: bool = True):
        return self.base.parameters(recurse=recurse)

    def state_dict(self, *a, **kw):
        return self.base.state_dict(*a, **kw)

    def load_state_dict(self, *a, **kw):
        return self.base.load_state_dict(*a, **kw)

    def train(self, mode: bool = True):
        self.base.train(mode)
        return super().train(mode)

    def eval(self):
        self.base.eval()
        return super().eval()


def _auto_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _autocast_ctx(device: torch.device):
    """Return an autocast context for mixed precision on the given device."""
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)
    if device.type == "mps":
        return torch.autocast("mps", dtype=torch.bfloat16)
    return torch.autocast("cpu", dtype=torch.bfloat16, enabled=False)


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


def _streaming_eval_forward(model: nn.Module, u, timestamps, y=None):
    """Use SCD streaming eval when available; otherwise use the normal call."""
    target = getattr(model, "base", model)
    if isinstance(target, SCDModel):
        return target(u, timestamps, y, return_trajectories=False)
    return model(u, timestamps, y)


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        lr: float = 1.0e-3,
        grad_clip: float = 1.0,
        weight_decay: float = 1.0e-4,
        device: torch.device | str | None = None,
        task: str = "regression",
        patience: int = 15,
        scheduler: str = "cosine",
        warmup_epochs: int = 5,
        grad_accum_steps: int = 1,
        mixed_precision: bool = True,
    ) -> None:
        self.model = model
        self.grad_clip = grad_clip
        self.device = _auto_device() if device is None else torch.device(device)
        self.task = task
        self.patience = patience
        self.warmup_epochs = warmup_epochs
        self.scheduler_type = scheduler
        self.grad_accum_steps = max(1, grad_accum_steps)
        self.mixed_precision = mixed_precision
        self.model.to(self.device)
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        self._lr = lr
        self._scheduler: torch.optim.lr_scheduler.LRScheduler | None = None

    def _build_scheduler(self, epochs: int) -> torch.optim.lr_scheduler.LRScheduler:
        if self.scheduler_type == "cosine":
            # Linear warmup then cosine decay.
            def lr_lambda(epoch: int) -> float:
                if epoch < self.warmup_epochs:
                    return float(epoch + 1) / max(self.warmup_epochs, 1)
                progress = (epoch - self.warmup_epochs) / max(epochs - self.warmup_epochs, 1)
                return 0.5 * (1.0 + math.cos(math.pi * progress))

            return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
        if self.scheduler_type == "plateau":
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode="min", factor=0.5, patience=5
            )
        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda _: 1.0)

    def _move_batch(self, batch):
        u, timestamps, y = batch
        return u.to(self.device), timestamps.to(self.device), y.to(self.device)

    def train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total = 0.0
        count = 0
        self.optimizer.zero_grad(set_to_none=True)
        ctx = _autocast_ctx(self.device) if self.mixed_precision else torch.autocast("cpu", enabled=False)
        for step, batch in enumerate(loader):
            u, timestamps, y = self._move_batch(batch)
            with ctx:
                output = self.model(u, timestamps, y)
                states_ok = output.get("states", None)
                subs_ok = output.get("substrates", None)
                if (states_ok is not None and subs_ok is not None
                        and states_ok.ndim == 4 and subs_ok.ndim == 4):
                    loss, _ = total_loss(output, y, timestamps=timestamps, task=self.task)
                else:
                    loss = prediction_loss(output["predictions"], y, task=self.task)
                loss = loss / self.grad_accum_steps
            loss.backward()
            total += float(loss.detach()) * self.grad_accum_steps
            count += 1
            if (step + 1) % self.grad_accum_steps == 0 or (step + 1) == len(loader):
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
        return total / max(count, 1)

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> dict[str, float]:
        self.model.eval()
        accum: dict[str, float] = {}
        metric_counts: dict[str, int] = {}
        total_motion = 0.0
        count = 0
        ctx = _autocast_ctx(self.device) if self.mixed_precision else torch.autocast("cpu", enabled=False)

        for batch in loader:
            u, timestamps, y = self._move_batch(batch)
            batch_size = u.shape[0]
            with ctx:
                output = _streaming_eval_forward(self.model, u, timestamps, y)
            predictions = output["predictions"]
            # substrate_motion is returned directly by the model during eval
            # (it does not buffer the full trajectory to save memory).
            if "substrate_motion_scalar" in output:
                motion_val = float(output["substrate_motion_scalar"].detach())
            elif "substrates" in output:
                from src.utils.math_utils import substrate_motion as _sm
                motion_val = float(_sm(output["substrates"]).detach())
            else:
                motion_val = 0.0
            metrics = {
                "mse": mse(predictions, y),
                "mae": mae(predictions, y),
                "rmse": rmse(predictions, y),
                "mape": mape(predictions, y),
                "r2": r2_score(predictions, y),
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
                    accum[name] = accum.get(name, 0.0) + float(value.detach()) * batch_size
                    metric_counts[name] = metric_counts.get(name, 0) + batch_size
            total_motion += motion_val * batch_size
            count += batch_size
        denom = max(count, 1)
        result = {name: value / max(metric_counts.get(name, 1), 1) for name, value in accum.items()}
        result["substrate_motion"] = total_motion / denom
        return result

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
        epochs: int = 100,
    ) -> list[dict[str, float]]:
        scheduler = self._build_scheduler(epochs)
        history: list[dict[str, float]] = []
        best_val_loss = float("inf")
        epochs_without_improvement = 0
        best_state: dict | None = None

        for epoch in range(epochs):
            train_loss = self.train_epoch(train_loader)
            row: dict[str, float] = {"epoch": float(epoch), "train_loss": train_loss}

            val_metrics: dict[str, float] = {}
            if val_loader is not None:
                val_metrics = self.evaluate(val_loader)
                row.update({f"val_{k}": v for k, v in val_metrics.items()})

            # Scheduler step.
            if self.scheduler_type == "plateau" and val_loader is not None:
                assert isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau)
                scheduler.step(val_metrics.get("mse", train_loss))
            else:
                assert not isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau)
                scheduler.step()

            row["lr"] = self.optimizer.param_groups[0]["lr"]
            history.append(row)

            # Early stopping on val MSE (fall back to train loss if no val loader).
            monitor = val_metrics.get("mse", train_loss)
            if monitor < best_val_loss - 1e-6:
                best_val_loss = monitor
                epochs_without_improvement = 0
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= self.patience:
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        return history
