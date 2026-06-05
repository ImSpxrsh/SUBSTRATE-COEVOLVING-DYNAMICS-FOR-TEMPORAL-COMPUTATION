"""Plot substrate motion over time for SCD on each task.

This generates the per-timestep |dTheta/dt| diagnostic that shows the model is
actively using substrate deformation (vs. a frozen-substrate ablation).

Usage:
    python experiments/plot_substrate_motion.py --smoke
    python experiments/plot_substrate_motion.py --output-dir outputs/plots
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/scd_mpl")

import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from src.data.synthetic import DelayedCopyDataset, DelayedSumDataset, RegimeSwitchDataset
from src.model.scd_model import SCDConfig, SCDModel
from src.training.trainer import Trainer
from torch.utils.data import DataLoader, random_split


TASKS = ["delayed_copy", "delayed_sum", "regime_switch"]
TASK_LABELS = {"delayed_copy": "Delayed Copy", "delayed_sum": "Delayed Sum", "regime_switch": "Regime Switch"}


def build_dataset(task: str, smoke: bool):
    n = 64 if smoke else 256
    seq = 20 if smoke else 60
    kw = dict(num_samples=n, seq_len=seq, input_dim=4, delay=8)
    if task == "delayed_copy":
        return DelayedCopyDataset(**kw)
    if task == "delayed_sum":
        return DelayedSumDataset(**kw)
    return RegimeSwitchDataset(num_samples=n, seq_len=seq, input_dim=4, delay=5)


def train_scd(dataset, epochs: int, smoke: bool) -> SCDModel:
    n = len(dataset)
    val_n = max(1, n // 5)
    gen = torch.Generator().manual_seed(42)
    train_set, val_set = random_split(dataset, [n - val_n, val_n], generator=gen)
    train_loader = DataLoader(train_set, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=16, shuffle=False)
    cfg = SCDConfig(
        input_dim=4, output_dim=4,
        num_nodes=16 if not smoke else 8,
        state_dim=32 if not smoke else 16,
        hidden_dim=64 if not smoke else 32,
        window_size=8, low_rank_r=4, factored_rank=8,
        update_mode="attention",
    )
    model = SCDModel(cfg)
    trainer = Trainer(model, lr=1e-3, patience=15, scheduler="cosine", warmup_epochs=5)
    trainer.fit(train_loader, val_loader, epochs=epochs)
    return model


@torch.no_grad()
def get_substrate_motion_per_step(model: SCDModel, dataset) -> list[float]:
    """Return mean ||dTheta||_F at each time step over the dataset."""
    model.eval()
    device = next(model.parameters()).device
    loader = DataLoader(dataset, batch_size=32, shuffle=False)
    all_substrates: list[torch.Tensor] = []
    for u, timestamps, y in loader:
        u = u.to(device)
        timestamps = timestamps.to(device)
        out = model(u, timestamps)
        # substrates: (B, T, n, n), moved to CPU to free accelerator memory.
        all_substrates.append(out["substrates"].cpu())
    substrates = torch.cat(all_substrates, dim=0)  # (N, T, n, n)
    # dTheta_t = Theta_{t+1} - Theta_t, shape (N, T-1, n, n)
    dtheta = substrates[:, 1:] - substrates[:, :-1]
    # Frobenius norm per step: (N, T-1)
    norms = dtheta.flatten(2).norm(dim=-1)
    # Mean over batch: (T-1,)
    return norms.mean(dim=0).tolist()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/plots"))
    args = parser.parse_args()

    if args.smoke:
        args.epochs = 8

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(7)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), sharey=False)
    fig.suptitle("Substrate Motion $\\|\\partial_t \\Theta\\|_F$ per Timestep", fontsize=13)

    for ax, task in zip(axes, TASKS):
        print(f"Training SCD on {task}...")
        dataset = build_dataset(task, args.smoke)
        model = train_scd(dataset, args.epochs, args.smoke)
        motion = get_substrate_motion_per_step(model, dataset)
        steps = list(range(1, len(motion) + 1))
        ax.plot(steps, motion, color="#2563EB", linewidth=2)
        ax.fill_between(steps, 0, motion, alpha=0.15, color="#2563EB")
        ax.set_xlabel("Time step", fontsize=11)
        ax.set_ylabel("$\\|\\Delta\\Theta\\|_F$", fontsize=11)
        ax.set_title(TASK_LABELS[task], fontsize=11)
        ax.set_xlim(1, len(motion))
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = args.output_dir / "substrate_motion.pdf"
    fig.savefig(out_path, bbox_inches="tight", dpi=200)
    png_path = args.output_dir / "substrate_motion.png"
    fig.savefig(png_path, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"Saved → {out_path}")
    print(f"Saved → {png_path}")


if __name__ == "__main__":
    main()
