"""Substrate trajectory analysis helpers."""

from __future__ import annotations

import torch
from torch import Tensor

from src.training.regularizers import total_substrate_motion
from src.utils.math_utils import substrate_motion


def motion_summary(substrates: Tensor) -> dict[str, float]:
    motion = substrate_motion(substrates)
    path_length = total_substrate_motion(substrates)
    return {
        "mean_step_substrate_motion": float(motion.detach()),
        "total_substrate_motion": float(path_length.detach()),
    }


def temporal_motion_curve(substrates: Tensor) -> Tensor:
    assert substrates.ndim == 4, f"Expected substrates shape (B,T,n,n), got {substrates.shape}"
    diffs = substrates[:, 1:] - substrates[:, :-1]  # (B,T-1,n,n)
    return diffs.pow(2).sum(dim=(-1, -2)).sqrt().mean(dim=0)  # (T-1,)


def regime_motion_correlation(substrates: Tensor, regime_signal: Tensor) -> Tensor:
    assert regime_signal.ndim == 1, f"Expected regime signal shape (T-1,), got {regime_signal.shape}"
    curve = temporal_motion_curve(substrates)  # (T-1,)
    assert curve.shape == regime_signal.shape, f"Expected regime shape {curve.shape}, got {regime_signal.shape}"
    curve_centered = curve - curve.mean()
    regime_centered = regime_signal.to(curve.device, curve.dtype) - regime_signal.mean()
    denom = curve_centered.norm() * regime_centered.norm()
    return (curve_centered * regime_centered).sum() / denom.clamp(min=torch.finfo(curve.dtype).eps)
