"""Run SCD on local Pathfinder/LRA-style data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader

from src.data import PathfinderDataset
from src.model.scd_model import SCDConfig, SCDModel
from src.training.trainer import Trainer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="Path to .npz or directory with metadata.csv")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--num-classes", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    dataset = PathfinderDataset(args.root, manifest=args.manifest, num_classes=args.num_classes)
    sample_u, _, sample_y = dataset[0]
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=args.epochs > 0)
    config = SCDConfig(
        input_dim=sample_u.shape[-1],
        output_dim=sample_y.shape[-1],
        num_nodes=16,
        state_dim=32,
        hidden_dim=64,
    )
    model = SCDModel(config)
    if args.epochs > 0:
        trainer = Trainer(model, task="multiclass")
        history = trainer.fit(loader, epochs=args.epochs)
        metrics = trainer.evaluate(loader)
        print(
            f"epochs={args.epochs} train_loss={history[-1]['train_loss']:.6f} "
            f"MSE={metrics['mse']:.6f} ACC={metrics.get('accuracy', float('nan')):.6f}"
        )
    else:
        u, timestamps, y = next(iter(loader))
        out = model(u, timestamps, y)
        mse = torch.mean((out["predictions"] - y).pow(2))
        from src.evaluation.metrics import multiclass_accuracy

        acc = multiclass_accuracy(out["predictions"], y)
        print(f"MSE={mse.item():.6f} ACC={acc.item():.6f}")


if __name__ == "__main__":
    main()
