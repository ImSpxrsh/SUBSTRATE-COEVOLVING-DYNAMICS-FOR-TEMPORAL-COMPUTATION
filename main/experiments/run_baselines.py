"""Run dataset-independent baseline comparisons on synthetic tasks."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader

from src.baselines import (
    EvolveGCNBaseline,
    NeuralCDEBaseline,
    NeuralODEBaseline,
    PlasticNetworkBaseline,
    ReservoirBaseline,
    VanillaRNNBaseline,
)
from src.data.synthetic import DelayedCopyDataset, DelayedSumDataset, RegimeSwitchDataset


def build_dataset(task: str, smoke: bool):
    kwargs = {"num_samples": 16 if smoke else 128, "seq_len": 12 if smoke else 40, "input_dim": 4}
    if task == "delayed_copy":
        return DelayedCopyDataset(**kwargs)
    if task == "delayed_sum":
        return DelayedSumDataset(**kwargs)
    if task == "regime_switch":
        return RegimeSwitchDataset(**kwargs)
    raise ValueError(f"Unknown task {task}")


def evaluate(model: torch.nn.Module, loader: DataLoader) -> float:
    total = 0.0
    count = 0
    for u, timestamps, y in loader:
        out = model(u, timestamps)
        total += float(torch.mean((out["predictions"] - y).pow(2)).detach())
        count += 1
    return total / max(count, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["delayed_copy", "delayed_sum", "regime_switch"], default="delayed_copy")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(19)
    dataset = build_dataset(args.task, args.smoke)
    loader = DataLoader(dataset, batch_size=4, shuffle=False)
    models = {
        "VanillaRNN": VanillaRNNBaseline(4, 4, hidden_dim=32),
        "NeuralODE": NeuralODEBaseline(4, 4, hidden_dim=32),
        "NeuralCDE": NeuralCDEBaseline(4, 4, hidden_dim=32),
        "Reservoir": ReservoirBaseline(4, 4, hidden_dim=32),
        "PlasticNetwork": PlasticNetworkBaseline(4, 4, hidden_dim=32),
        "EvolveGCN": EvolveGCNBaseline(4, 4, num_nodes=8, hidden_dim=32),
    }
    parts = [f"{name}_MSE={evaluate(model, loader):.6f}" for name, model in models.items()]
    print(" ".join(parts))


if __name__ == "__main__":
    main()
