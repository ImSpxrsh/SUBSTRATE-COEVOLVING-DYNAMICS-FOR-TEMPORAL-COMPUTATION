"""Run synthetic ablations for SCD."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader

from src.data.synthetic import DelayedCopyDataset, RegimeSwitchDataset
from src.evaluation.ablations import FrozenFeedbackWrapper, FrozenSubstrateWrapper, NoProjectionWrapper
from src.model.scd_model import SCDConfig, SCDModel
from src.utils.math_utils import substrate_motion


def evaluate(model, loader):
    total_mse = 0.0
    total_motion = 0.0
    count = 0
    for u, timestamps, y in loader:
        out = model(u, timestamps, y)
        total_mse += float(torch.mean((out["predictions"] - y).pow(2)).detach())
        total_motion += float(substrate_motion(out["substrates"]).detach())
        count += 1
    return {"mse": total_mse / max(count, 1), "substrate_motion": total_motion / max(count, 1)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["delayed_copy", "regime_switch"], default="delayed_copy")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    dataset_cls = RegimeSwitchDataset if args.task == "regime_switch" else DelayedCopyDataset
    dataset = dataset_cls(num_samples=16 if args.smoke else 128, seq_len=12 if args.smoke else 40, input_dim=4)
    loader = DataLoader(dataset, batch_size=4, shuffle=False)
    config = SCDConfig(input_dim=4, output_dim=4, num_nodes=8, state_dim=16, hidden_dim=32, low_rank_r=4)
    model = SCDModel(config)
    variants = {
        "SCD": model,
        "FrozenSubstrate": FrozenSubstrateWrapper(model),
        "FrozenFeedback": FrozenFeedbackWrapper(model),
        "NoProjection": NoProjectionWrapper(model),
    }
    parts = []
    for name, variant in variants.items():
        metrics = evaluate(variant, loader)
        parts.append(f"{name}_MSE={metrics['mse']:.6f} {name}_M_Theta={metrics['substrate_motion']:.6f}")
    print(" ".join(parts))


if __name__ == "__main__":
    main()
