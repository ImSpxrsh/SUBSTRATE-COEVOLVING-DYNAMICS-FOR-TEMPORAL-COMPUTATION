"""Test fixtures for SCD."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from src.model.scd_model import SCDConfig, SCDModel


def make_small_model(use_grad_ckpt: bool = False) -> SCDModel:
    torch.manual_seed(7)
    config = SCDConfig(
        input_dim=4,
        output_dim=4,
        num_nodes=8,
        state_dim=16,
        hidden_dim=32,
        window_size=5,
        projection_mode="symmetric",
        low_rank_r=4,
        factored_rank=8,
        use_gradient_checkpointing=use_grad_ckpt,
        dt=0.1,
    )
    return SCDModel(config)


def run_forward(model: SCDModel) -> torch.Tensor:
    u = torch.randn(2, 12, 4)
    ts = torch.arange(12).float().unsqueeze(0).expand(2, -1)
    y = torch.randn(2, 12, 4)
    out = model(u, ts, y)
    return out["loss"]

