"""Generate all paper-quality figures from benchmark CSV results.

Usage:
    python experiments/visualize_results.py --input outputs/lorenz_results.csv
    python experiments/visualize_results.py --input outputs/lorenz_results.csv --show
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/scd_mpl")

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

# ── colour palette ────────────────────────────────────────────────────────────
COLOURS = {
    "SCD":             "#2563EB",   # bold blue  (our model)
    "FrozenSubstrate": "#F59E0B",   # amber
    "FrozenFeedback":  "#F97316",   # orange
    "NoProjection":    "#EF4444",   # red
    "VanillaRNN":      "#6B7280",   # grey
    "NeuralODE":       "#8B5CF6",   # purple
    "NeuralCDE":       "#10B981",   # teal
    "Reservoir":       "#D1D5DB",   # light grey
    "PlasticNetwork":  "#EC4899",   # pink
    "EvolveGCN":       "#14B8A6",   # cyan-teal
}
ABLATIONS = {"FrozenSubstrate", "FrozenFeedback", "NoProjection"}
MODEL_ORDER = ["SCD", "VanillaRNN", "NeuralCDE", "EvolveGCN",
               "PlasticNetwork", "Reservoir", "NeuralODE",
               "FrozenSubstrate", "FrozenFeedback", "NoProjection"]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 150,
})


# ── data loading ─────────────────────────────────────────────────────────────

def load_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _f(row: dict, key: str) -> float | None:
    v = row.get(key, "")
    return float(v) if v else None


def test_rows(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r.get("split") == "test"]


def ordered_models(rows: list[dict]) -> list[str]:
    seen = {r["model"] for r in rows}
    return [m for m in MODEL_ORDER if m in seen] + sorted(seen - set(MODEL_ORDER))


# ── figure 1 : MSE comparison bar chart ───────────────────────────────────────

def fig_mse_bar(rows: list[dict], dataset: str, out_dir: Path) -> Path:
    tr = test_rows(rows)
    models = ordered_models(tr)
    mses = {r["model"]: _f(r, "mse") for r in tr}

    vals = [mses.get(m) for m in models]
    colours = [COLOURS.get(m, "#94A3B8") for m in models]
    hatches = ["///" if m in ABLATIONS else "" for m in models]
    best = min(v for v in vals if v is not None)

    fig, ax = plt.subplots(figsize=(max(6, len(models) * 0.85), 4))
    bars = ax.bar(models, vals, color=colours, hatch=hatches,
                  edgecolor="white", linewidth=0.8, zorder=3)

    # Annotate values above bars
    for bar, val in zip(bars, vals):
        if val is None:
            continue
        style = "bold" if abs(val - best) < 1e-8 else "normal"
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.001,
                f"{val:.4f}", ha="center", va="bottom",
                fontsize=8, fontweight=style)

    # Star the best
    best_idx = vals.index(best)
    ax.bar(models[best_idx], best, color=COLOURS.get(models[best_idx], "#2563EB"),
           edgecolor="#1E40AF", linewidth=2, zorder=4)

    ax.set_ylabel("MSE (↓ lower is better)", fontsize=10)
    ax.set_title(f"Test MSE — {dataset}", fontsize=12, fontweight="bold", pad=10)
    ax.tick_params(axis="x", rotation=35)
    ax.set_ylim(0, max(v for v in vals if v) * 1.22)

    # Legend for hatch
    from matplotlib.patches import Patch
    legend_els = [
        Patch(facecolor="#2563EB", label="SCD (ours)"),
        Patch(facecolor="#6B7280", label="Baselines"),
        Patch(facecolor="#F59E0B", hatch="///", label="Ablations"),
    ]
    ax.legend(handles=legend_els, loc="upper right", framealpha=0.85)
    fig.tight_layout()

    out = out_dir / f"{dataset}_mse_bar.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# ── figure 2 : MSE vs Substrate Motion scatter ────────────────────────────────

def fig_mse_vs_motion(rows: list[dict], dataset: str, out_dir: Path) -> Path:
    tr = test_rows(rows)
    fig, ax = plt.subplots(figsize=(5.5, 4))

    for row in tr:
        mse = _f(row, "mse")
        motion = _f(row, "substrate_motion")
        if mse is None:
            continue
        m = row["model"]
        c = COLOURS.get(m, "#94A3B8")
        motion_x = motion if motion else 0.0
        is_scd = m == "SCD"
        ax.scatter(motion_x, mse, color=c, s=120 if is_scd else 70,
                   zorder=5 if is_scd else 3,
                   edgecolors="#1E293B" if is_scd else "white",
                   linewidths=1.5 if is_scd else 0.8)
        ax.annotate(m, (motion_x, mse),
                    textcoords="offset points", xytext=(6, 2),
                    fontsize=8, color=c,
                    fontweight="bold" if is_scd else "normal")

    ax.set_xlabel("Substrate Motion M_Θ  (↑ more adaptation)", fontsize=10)
    ax.set_ylabel("MSE  (↓ lower is better)", fontsize=10)
    ax.set_title(f"MSE vs Substrate Motion — {dataset}", fontsize=11, fontweight="bold")
    ax.axvline(0.001, linestyle="--", color="#CBD5E1", linewidth=1,
               label="Motion threshold 0.001")
    ax.legend(fontsize=8)
    fig.tight_layout()

    out = out_dir / f"{dataset}_mse_vs_motion.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# ── figure 3 : multi-metric radar / grouped bars ─────────────────────────────

def fig_metrics_grouped(rows: list[dict], dataset: str, out_dir: Path) -> Path:
    tr = test_rows(rows)
    metrics = ["mse", "mae", "rmse"]
    metric_labels = ["MSE ↓", "MAE ↓", "RMSE ↓"]
    models = [m for m in ordered_models(tr) if m not in ABLATIONS]

    data = {m: [_f(next((r for r in tr if r["model"] == m), {}), met) for met in metrics]
            for m in models}

    n_metrics = len(metrics)
    n_models = len(models)
    x = np.arange(n_metrics)
    width = 0.72 / n_models

    fig, ax = plt.subplots(figsize=(7, 4))
    for i, model in enumerate(models):
        vals = data[model]
        offsets = x + (i - n_models / 2 + 0.5) * width
        ax.bar(offsets, [v if v else 0 for v in vals],
               width=width * 0.9,
               color=COLOURS.get(model, "#94A3B8"),
               label=model, zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=10)
    ax.set_ylabel("Value", fontsize=10)
    ax.set_title(f"Multi-metric comparison — {dataset}", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, ncol=2, loc="upper left", framealpha=0.85)
    fig.tight_layout()

    out = out_dir / f"{dataset}_metrics_grouped.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# ── figure 4 : substrate motion comparison (models with motion only) ──────────

def fig_motion_bar(rows: list[dict], dataset: str, out_dir: Path) -> Path:
    tr = [r for r in test_rows(rows) if _f(r, "substrate_motion") is not None]
    if not tr:
        return None

    models = ordered_models(tr)
    motions = {r["model"]: _f(r, "substrate_motion") for r in tr}

    vals = [motions.get(m, 0) for m in models]
    colours = [COLOURS.get(m, "#94A3B8") for m in models]

    fig, ax = plt.subplots(figsize=(max(4, len(models) * 0.9), 3.5))
    bars = ax.bar(models, vals, color=colours, edgecolor="white", linewidth=0.8, zorder=3)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + max(vals) * 0.01,
                f"{val:.4f}", ha="center", va="bottom", fontsize=8)

    ax.set_ylabel("Substrate Motion M_Θ  (Frobenius)", fontsize=10)
    ax.set_title(f"How much does the substrate co-evolve? — {dataset}",
                 fontsize=11, fontweight="bold")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()

    out = out_dir / f"{dataset}_motion_bar.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# ── figure 5 : Lorenz prediction vs ground truth (run a quick forward pass) ───

def fig_lorenz_prediction(out_dir: Path) -> Path | None:
    try:
        import torch
        from src.data.lorenz import LorenzForecastDataset
        from src.model.scd_model import SCDConfig, SCDModel
        from src.training.trainer import Trainer
        from torch.utils.data import DataLoader, random_split
    except Exception:
        return None

    torch.manual_seed(0)
    ds = LorenzForecastDataset(num_samples=300, seq_len=40, seed=0)
    n = len(ds)
    val_n = n // 5
    gen = torch.Generator().manual_seed(0)
    train_set, val_set = random_split(ds, [n - val_n, val_n], generator=gen)
    train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
    val_loader   = DataLoader(val_set,   batch_size=32, shuffle=False)

    cfg = SCDConfig(input_dim=3, output_dim=3, num_nodes=12,
                    state_dim=24, hidden_dim=48, window_size=8,
                    low_rank_r=4, factored_rank=8)
    model = SCDModel(cfg)
    trainer = Trainer(model, lr=1e-3, patience=20, warmup_epochs=5)
    print("  Training SCD on Lorenz-63 for prediction figure (60 epochs)...")
    trainer.fit(train_loader, val_loader, epochs=60)

    model.eval()
    with torch.no_grad():
        u, ts, y = ds[0]
        out = model(u.unsqueeze(0), ts.unsqueeze(0), return_trajectories=False)
        pred = out["predictions"][0].cpu().numpy()   # (T, 3)
        true = y.cpu().numpy()                        # (T, 3)
        t_ax = ts.cpu().numpy()

    coord_names = ["x", "y", "z"]
    fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
    fig.suptitle("Lorenz-63  —  SCD one-step-ahead prediction vs ground truth",
                 fontsize=11, fontweight="bold")
    for i, ax in enumerate(axes):
        ax.plot(t_ax, true[:, i], color="#1E293B", linewidth=1.8,
                label="Ground truth", alpha=0.85)
        ax.plot(t_ax, pred[:, i], color=COLOURS["SCD"], linewidth=1.4,
                linestyle="--", label="SCD prediction")
        ax.set_ylabel(f"coord {coord_names[i]}", fontsize=9)
        ax.legend(fontsize=8, loc="upper right")
    axes[-1].set_xlabel("Time step", fontsize=10)
    fig.tight_layout()

    out = out_dir / "lorenz_prediction.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# ── main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--show", action="store_true", help="Open figures after saving (macOS)")
    parser.add_argument("--lorenz-pred", action="store_true", help="Also generate Lorenz prediction figure (slow)")
    args = parser.parse_args()

    out_dir = args.out_dir or args.input.parent / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_csv(args.input)
    dataset = rows[0]["dataset"] if rows else "unknown"

    saved: list[Path] = []

    try:
        from rich.console import Console
        from rich import box
        console = Console()
        console.print(f"\n[bold cyan]Generating figures for:[/bold cyan] [white]{args.input}[/white]")
        console.print(f"[dim]Output directory:[/dim] {out_dir}\n")
    except ImportError:
        console = None
        print(f"Generating figures → {out_dir}")

    steps = [
        ("MSE bar chart",           lambda: fig_mse_bar(rows, dataset, out_dir)),
        ("MSE vs Substrate Motion", lambda: fig_mse_vs_motion(rows, dataset, out_dir)),
        ("Multi-metric grouped",    lambda: fig_metrics_grouped(rows, dataset, out_dir)),
        ("Substrate motion bar",    lambda: fig_motion_bar(rows, dataset, out_dir)),
    ]
    if args.lorenz_pred and "lorenz" in dataset:
        steps.append(("Lorenz prediction curves", lambda: fig_lorenz_prediction(out_dir)))

    for label, fn in steps:
        if console:
            console.print(f"  [dim]→[/dim] {label}...", end="")
        else:
            print(f"  → {label}...", end="", flush=True)
        out = fn()
        if out:
            saved.append(out)
            if console:
                console.print(f" [green]✓[/green] {out.name}")
            else:
                print(f" ✓ {out.name}")
        else:
            if console:
                console.print(" [yellow]skipped[/yellow]")
            else:
                print(" skipped")

    if console:
        from rich.table import Table
        t = Table(title="Saved figures", box=box.SIMPLE, show_header=False)
        t.add_column(style="green")
        for p in saved:
            t.add_row(str(p))
        console.print(t)
    else:
        print("\nSaved:")
        for p in saved:
            print(f"  {p}")

    if args.show:
        import subprocess
        for p in saved:
            subprocess.run(["open", str(p)])


if __name__ == "__main__":
    main()
