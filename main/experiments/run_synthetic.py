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


def build_dataset(task: str, smoke: bool, irregular: bool):
    kwargs = {"num_samples": 32 if smoke else 512, "seq_len": 20 if smoke else 80, "input_dim": 4}
    if irregular:
        return IrregularDelayedCopyDataset(**kwargs)
    if task == "delayed_copy":
        return DelayedCopyDataset(**kwargs, delay=8)
    if task == "delayed_sum":
        return DelayedSumDataset(**kwargs, delay=8)
    if task == "regime_switch":
        return RegimeSwitchDataset(**kwargs)
    raise ValueError(f"Unknown task {task}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="delayed_copy", choices=["delayed_copy", "delayed_sum", "regime_switch"])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--irregular", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        args.epochs = 10
        args.patience = 5

    torch.manual_seed(11)
    dataset = build_dataset(args.task, args.smoke, args.irregular)

    n = len(dataset)
    test_n = max(1, n // 5)
    val_n = max(1, n // 5)
    train_n = n - val_n - test_n
    gen = torch.Generator().manual_seed(3)
    train_set, val_set, test_set = random_split(dataset, [train_n, val_n, test_n], generator=gen)
    loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)

    config = SCDConfig(
        input_dim=4,
        output_dim=4,
        num_nodes=16 if not args.smoke else 8,
        state_dim=32 if not args.smoke else 16,
        hidden_dim=64 if not args.smoke else 32,
        window_size=10,
        low_rank_r=4,
        factored_rank=8,
        update_mode="attention",
        use_gradient_checkpointing=not args.smoke,
    )
    model = SCDModel(config)

    trainer = Trainer(
        model,
        lr=args.lr,
        patience=args.patience,
        scheduler="cosine",
        warmup_epochs=5,
    )
    history = trainer.fit(loader, val_loader, epochs=args.epochs)
    actual_epochs = len(history)
    val_metrics = trainer.evaluate(val_loader)
    test_metrics = trainer.evaluate(test_loader)
    print(
        f"task={args.task}  epochs={actual_epochs}  "
        f"train_loss={history[-1]['train_loss']:.6f}  "
        f"val_MSE={val_metrics['mse']:.6f}  test_MSE={test_metrics['mse']:.6f}  "
        f"M_Theta={test_metrics['substrate_motion']:.6f}"
    )


if __name__ == "__main__":
    main()
