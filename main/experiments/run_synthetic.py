"""Run synthetic SCD experiments."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader, random_split

from src.data.synthetic import DelayedCopyDataset, DelayedSumDataset, IrregularDelayedCopyDataset, RegimeSwitchDataset
from src.model.scd_model import SCDConfig, SCDModel
from src.training.trainer import Trainer
from src.utils.math_utils import substrate_motion


def build_dataset(task: str, smoke: bool, irregular: bool):
    kwargs = {"num_samples": 16 if smoke else 256, "seq_len": 12 if smoke else 50, "input_dim": 4}
    if irregular:
        return IrregularDelayedCopyDataset(**kwargs)
    if task == "delayed_copy":
        return DelayedCopyDataset(**kwargs)
    if task == "delayed_sum":
        return DelayedSumDataset(**kwargs)
    if task == "regime_switch":
        return RegimeSwitchDataset(**kwargs)
    raise ValueError(f"Unknown task {task}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="delayed_copy", choices=["delayed_copy", "delayed_sum", "regime_switch"])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--irregular", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(11)
    dataset = build_dataset(args.task, args.smoke, args.irregular)
    if args.epochs > 0:
        val_size = max(1, len(dataset) // 5)
        train_size = len(dataset) - val_size
        train_set, val_set = random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(3))
        loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)
    else:
        loader = DataLoader(dataset, batch_size=4, shuffle=False)
        val_loader = None
    config = SCDConfig(
        input_dim=4,
        output_dim=4,
        num_nodes=8,
        state_dim=16,
        hidden_dim=32,
        window_size=5,
        low_rank_r=4,
        factored_rank=8,
    )
    model = SCDModel(config)
    if args.epochs > 0:
        trainer = Trainer(model, lr=args.lr)
        history = trainer.fit(loader, val_loader, epochs=args.epochs)
        metrics = trainer.evaluate(val_loader if val_loader is not None else loader)
        print(
            f"epochs={args.epochs} train_loss={history[-1]['train_loss']:.6f} "
            f"MSE={metrics['mse']:.6f} M_Theta={metrics['substrate_motion']:.6f}"
        )
        return

    u, timestamps, y = next(iter(loader))
    out = model(u, timestamps, y)
    mse = torch.mean((out["predictions"] - y).pow(2))
    motion = substrate_motion(out["substrates"])
    print(f"MSE={mse.item():.6f} M_Theta={motion.item():.6f}")
    if not torch.isfinite(mse) or not torch.isfinite(motion):
        raise SystemExit("Non-finite smoke metric")
    if motion.item() <= 0.0:
        raise SystemExit("Substrate motion is not positive")


if __name__ == "__main__":
    main()
