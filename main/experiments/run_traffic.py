"""Run SCD on local METR-LA or PEMS-BAY traffic data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader

from src.data import METRLADataset, PEMSBAYDataset
from src.model.scd_model import SCDConfig, SCDModel
from src.training.trainer import Trainer


def main(default_dataset: str | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["metr-la", "pems-bay"], default=default_dataset or "metr-la")
    parser.add_argument("--data", required=True, help="Path to .npz/.csv/.h5 traffic data")
    parser.add_argument("--history-len", type=int, default=12)
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    dataset_cls = METRLADataset if args.dataset == "metr-la" else PEMSBAYDataset
    dataset = dataset_cls(args.data, history_len=args.history_len, horizon=args.horizon)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=args.epochs > 0)
    config = SCDConfig(
        input_dim=dataset.input_dim,
        output_dim=dataset.input_dim,
        num_nodes=min(32, dataset.input_dim),
        state_dim=32,
        hidden_dim=64,
    )
    model = SCDModel(config)
    if args.epochs > 0:
        trainer = Trainer(model)
        history = trainer.fit(loader, epochs=args.epochs)
        metrics = trainer.evaluate(loader)
        print(f"epochs={args.epochs} train_loss={history[-1]['train_loss']:.6f} MSE={metrics['mse']:.6f}")
    else:
        u, timestamps, y = next(iter(loader))
        out = model(u, timestamps, y)
        mse = torch.mean((out["predictions"] - y).pow(2))
        print(f"MSE={mse.item():.6f}")


if __name__ == "__main__":
    main()
