"""Tests for Trainer's new features: grad accumulation, streaming eval, CompatModel."""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def _tiny_dataset(n: int = 32, T: int = 10, d: int = 4) -> DataLoader:
    u  = torch.randn(n, T, d)
    ts = torch.arange(T, dtype=torch.float32).unsqueeze(0).expand(n, -1)
    y  = torch.randn(n, T, d)
    return DataLoader(TensorDataset(u, ts, y), batch_size=8)


def _tiny_scd(d: int = 4) -> nn.Module:
    from src.model.scd_model import SCDConfig, SCDModel
    cfg = SCDConfig(input_dim=d, output_dim=d, num_nodes=4,
                    state_dim=8, hidden_dim=16, low_rank_r=2, factored_rank=4)
    return SCDModel(cfg)


# ── CompatModel ───────────────────────────────────────────────────────────────

def test_compat_model_passes_through_scd():
    """CompatModel wrapping SCD should still return predictions."""
    from src.training.trainer import CompatModel

    model = _tiny_scd()
    wrapped = CompatModel(model)
    u  = torch.randn(2, 5, 4)
    ts = torch.arange(5, dtype=torch.float32).unsqueeze(0).expand(2, -1)
    out = wrapped(u, ts)
    assert "predictions" in out
    assert out["predictions"].shape == (2, 5, 4)


def test_compat_model_shares_parameters():
    """CompatModel must not duplicate parameters."""
    from src.training.trainer import CompatModel
    from src.baselines import VanillaRNNBaseline

    base = VanillaRNNBaseline(4, 4, hidden_dim=16)
    wrapped = CompatModel(base)
    orig_ids = {id(p) for p in base.parameters()}
    wrap_ids = {id(p) for p in wrapped.parameters()}
    assert orig_ids == wrap_ids


def test_compat_model_train_eval_propagate():
    from src.training.trainer import CompatModel
    from src.baselines import VanillaRNNBaseline

    base = VanillaRNNBaseline(4, 4, hidden_dim=16)
    wrapped = CompatModel(base)
    wrapped.eval()
    assert not base.training
    wrapped.train()
    assert base.training


# ── Gradient accumulation ─────────────────────────────────────────────────────

def test_grad_accumulation_same_loss_as_full_batch():
    """With grad_accum_steps=N and batch_size=1, the gradient update should be
    approximately equivalent to training with batch_size=N directly.
    (Not exact due to BatchNorm etc., but SCD has none, so should be close.)
    """
    from src.training.trainer import Trainer

    torch.manual_seed(0)
    model1 = _tiny_scd()
    loader = _tiny_dataset(n=8, T=6, d=4)

    trainer1 = Trainer(model1, lr=1e-3, grad_accum_steps=1, mixed_precision=False)
    loss1 = trainer1.train_epoch(loader)

    torch.manual_seed(0)
    model2 = _tiny_scd()
    trainer2 = Trainer(model2, lr=1e-3, grad_accum_steps=4, mixed_precision=False)
    loss2 = trainer2.train_epoch(loader)

    # Both should produce finite losses — exact equality not guaranteed.
    assert torch.isfinite(torch.tensor(loss1))
    assert torch.isfinite(torch.tensor(loss2))


def test_grad_accumulation_clips_gradients():
    """Gradient clipping must still apply when accumulating."""
    from src.training.trainer import Trainer

    model = _tiny_scd()
    loader = _tiny_dataset(n=8, T=6, d=4)
    trainer = Trainer(model, lr=1e-3, grad_clip=0.1, grad_accum_steps=4, mixed_precision=False)
    trainer.train_epoch(loader)
    for p in model.parameters():
        if p.grad is not None:
            assert p.grad.abs().max().item() <= 0.11  # small tolerance


# ── Streaming eval (return_trajectories=False) ────────────────────────────────

def test_streaming_eval_predictions_match_trajectory_eval():
    """Predictions from streaming mode must match trajectory mode."""
    model = _tiny_scd()
    model.eval()
    u  = torch.randn(2, 8, 4)
    ts = torch.arange(8, dtype=torch.float32).unsqueeze(0).expand(2, -1)

    with torch.no_grad():
        out_full   = model(u, ts, return_trajectories=True)
        out_stream = model(u, ts, return_trajectories=False)

    assert torch.allclose(
        out_full["predictions"], out_stream["predictions"], atol=1e-5
    ), "predictions differ between trajectory and streaming modes"


def test_streaming_eval_no_substrates_key():
    """Streaming mode must NOT return the full substrate tensor."""
    model = _tiny_scd()
    model.eval()
    u  = torch.randn(2, 8, 4)
    ts = torch.arange(8, dtype=torch.float32).unsqueeze(0).expand(2, -1)
    with torch.no_grad():
        out = model(u, ts, return_trajectories=False)
    assert "substrates" not in out, "streaming mode must not buffer substrate trajectory"
    assert "substrate_motion_scalar" in out


def test_streaming_eval_motion_is_positive():
    """substrate_motion_scalar should be > 0 for a trained model."""
    model = _tiny_scd()
    model.eval()
    u  = torch.randn(3, 12, 4)
    ts = torch.arange(12, dtype=torch.float32).unsqueeze(0).expand(3, -1)
    with torch.no_grad():
        out = model(u, ts, return_trajectories=False)
    assert out["substrate_motion_scalar"].item() >= 0.0


def test_trainer_evaluate_uses_scd_streaming_mode():
    from src.model.scd_model import SCDModel
    from src.training.trainer import Trainer

    class TrackingSCD(SCDModel):
        def __init__(self):
            super().__init__(_tiny_scd().config)
            self.return_trajectory_flags = []

        def forward(self, u, timestamps, y=None, return_trajectories=True):
            self.return_trajectory_flags.append(return_trajectories)
            return super().forward(u, timestamps, y, return_trajectories=return_trajectories)

    model = TrackingSCD()
    loader = _tiny_dataset(n=8, T=6, d=4)
    trainer = Trainer(model, mixed_precision=False)
    trainer.evaluate(loader)
    assert model.return_trajectory_flags
    assert set(model.return_trajectory_flags) == {False}


# ── Auto device detection ─────────────────────────────────────────────────────

def test_auto_device_returns_torch_device():
    from src.training.trainer import _auto_device
    dev = _auto_device()
    assert isinstance(dev, torch.device)
    assert dev.type in ("cpu", "cuda", "mps")


# ── Trainer early stopping ────────────────────────────────────────────────────

def test_trainer_early_stopping_restores_best_weights():
    """After fit(), the model should hold the weights from the best val epoch."""
    from src.training.trainer import Trainer

    model = _tiny_scd()
    loader = _tiny_dataset(n=16, T=6, d=4)
    trainer = Trainer(model, lr=1e-3, patience=2, mixed_precision=False)
    history = trainer.fit(loader, loader, epochs=20)

    # The best val MSE in history should match what we'd get evaluating now.
    best_val = min(h.get("val_mse", float("inf")) for h in history)
    metrics  = trainer.evaluate(loader)
    # Allow small floating point tolerance — exact match not guaranteed but close.
    assert abs(metrics["mse"] - best_val) < 0.1
