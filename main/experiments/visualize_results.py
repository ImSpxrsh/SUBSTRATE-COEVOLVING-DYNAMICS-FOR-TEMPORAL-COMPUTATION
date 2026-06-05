"""Generate all paper-quality figures from benchmark CSV results.

Usage:
    python experiments/visualize_results.py --input outputs/lorenz_results.csv
    python experiments/visualize_results.py --input outputs/lorenz_results.csv --show
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/scd_mpl")

import json as _json_mod
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

# ── colour palette ────────────────────────────────────────────────────────────
COLOURS = {
    # SCD family — shades of blue
    "SCD":             "#1D4ED8",   # deep blue (main model)
    "SCD-small":       "#3B82F6",   # medium blue
    "SCD-combined":    "#60A5FA",   # light blue
    "SCD-spd":         "#93C5FD",   # pale blue
    # Ablations — warm
    "FrozenSubstrate": "#F59E0B",
    "FrozenFeedback":  "#F97316",
    "NoProjection":    "#EF4444",
    "NoDiffusion":     "#D97706",
    "NoNonlocal":      "#B45309",
    "NoStructuredCorrection": "#FB7185",
    "RandomSubstrateUpdate":  "#BE123C",
    "FixedLearnedSubstrate":  "#FBBF24",
    # Baselines — distinct hues
    "VanillaRNN":      "#6B7280",   # grey
    "LSTM":            "#9CA3AF",   # light grey
    "NLinear":         "#64748B",   # slate
    "DLinear":         "#475569",   # dark slate
    "Transformer":     "#7C3AED",   # violet
    "PatchTST":        "#A855F7",   # purple
    "Informer":        "#C084FC",   # light purple
    "TimesNet":        "#2563EB",   # blue
    "TCN":             "#0F766E",   # green-teal
    "S4D":             "#4F46E5",   # indigo
    "GatedSSM":        "#16A34A",   # green
    "LTC":             "#0891B2",   # cyan
    "NeuralODE":       "#8B5CF6",   # purple
    "NeuralCDE":       "#10B981",   # teal
    "Reservoir":       "#D1D5DB",   # pale grey
    "PlasticNetwork":  "#EC4899",   # pink
    "EvolveGCN":       "#14B8A6",   # cyan-teal
}
ABLATIONS = {
    "FrozenSubstrate",
    "FrozenFeedback",
    "NoProjection",
    "NoDiffusion",
    "NoNonlocal",
    "NoStructuredCorrection",
    "RandomSubstrateUpdate",
    "FixedLearnedSubstrate",
}
MODEL_ORDER = [
    "SCD", "SCD-small", "SCD-combined", "SCD-spd",
    "NLinear", "DLinear", "Transformer", "PatchTST", "Informer", "TimesNet",
    "TCN", "S4D", "GatedSSM", "LTC", "LSTM", "VanillaRNN",
    "NeuralCDE", "EvolveGCN", "PlasticNetwork", "NeuralODE", "Reservoir",
    "FrozenSubstrate", "FrozenFeedback", "NoProjection", "NoDiffusion",
    "NoNonlocal", "NoStructuredCorrection", "RandomSubstrateUpdate",
    "FixedLearnedSubstrate",
]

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


# ── figure 3b : normalized metric heatmap ───────────────────────────────────

def fig_metric_heatmap(rows: list[dict], dataset: str, out_dir: Path) -> Path | None:
    tr = test_rows(rows)
    models = ordered_models(tr)
    candidate_metrics = [
        "mse", "mae", "rmse", "mape", "r2",
        "accuracy", "balanced_accuracy", "auroc", "auprc", "f1",
        "substrate_motion", "seconds",
    ]
    metrics = [
        m for m in candidate_metrics
        if sum(_f(r, m) is not None for r in tr) >= max(2, len(tr) // 3)
    ]
    if not models or not metrics:
        return None

    lower_is_better = {"mse", "mae", "rmse", "mape", "seconds"}
    matrix = np.full((len(models), len(metrics)), np.nan, dtype=float)
    raw_labels = [["" for _ in metrics] for _ in models]
    row_by_model = {r["model"]: r for r in tr}
    for j, metric in enumerate(metrics):
        raw_vals = np.array([
            _f(row_by_model.get(model, {}), metric)
            if model in row_by_model else np.nan
            for model in models
        ], dtype=float)
        finite = raw_vals[np.isfinite(raw_vals)]
        if len(finite) == 0:
            continue
        lo, hi = float(finite.min()), float(finite.max())
        denom = max(hi - lo, 1.0e-12)
        if metric in lower_is_better:
            scores = (hi - raw_vals) / denom
        else:
            scores = (raw_vals - lo) / denom
        matrix[:, j] = scores
        for i, val in enumerate(raw_vals):
            if np.isfinite(val):
                raw_labels[i][j] = f"{val:.3g}"

    fig, ax = plt.subplots(figsize=(max(7, len(metrics) * 0.9), max(4, len(models) * 0.34)))
    im = ax.imshow(matrix, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(metrics)))
    ax.set_xticklabels(metrics, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(models)))
    ax.set_yticklabels(models)
    ax.set_title(f"Normalized model score heatmap — {dataset}", fontsize=11, fontweight="bold")
    ax.set_xlabel("Metric (brighter is better after direction normalization)")
    for i in range(len(models)):
        for j in range(len(metrics)):
            if raw_labels[i][j]:
                ax.text(j, i, raw_labels[i][j], ha="center", va="center", fontsize=6.5, color="white")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="relative score")
    fig.tight_layout()

    out = out_dir / f"{dataset}_metric_heatmap.png"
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


# ── figure 5 : learning curves from saved history JSON ───────────────────────

def fig_learning_curves(history_path: Path, dataset: str, out_dir: Path) -> Path | None:
    if not history_path.exists():
        return None
    with history_path.open() as f:
        all_history: dict[str, list[dict]] = json.load(f)
    if not all_history:
        return None

    n_models = len(all_history)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    fig.suptitle(f"Learning Curves — {dataset}", fontsize=12, fontweight="bold")

    ax_train, ax_val = axes
    for model_name, history in all_history.items():
        epochs = [h["epoch"] for h in history]
        train_losses = [h["train_loss"] for h in history]
        val_mses = [h.get("val_mse", float("nan")) for h in history]
        c = COLOURS.get(model_name, "#94A3B8")
        lw = 2.2 if model_name == "SCD" else 1.3
        ls = "-" if model_name not in ABLATIONS else "--"
        ax_train.plot(epochs, train_losses, color=c, linewidth=lw, linestyle=ls, label=model_name)
        finite_val = [(e, v) for e, v in zip(epochs, val_mses) if not np.isnan(v)]
        if finite_val:
            ev, vv = zip(*finite_val)
            ax_val.plot(ev, vv, color=c, linewidth=lw, linestyle=ls, label=model_name)

    for ax, title, ylabel in [
        (ax_train, "Training Loss", "Loss"),
        (ax_val,   "Validation MSE", "MSE"),
    ]:
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Epoch", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.legend(fontsize=8, ncol=max(1, n_models // 4), loc="upper right", framealpha=0.85)

    fig.tight_layout()
    out = out_dir / f"{dataset}_learning_curves.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# ── figure 6 : substrate evolution heatmaps ─────────────────────────────────

def fig_substrate_heatmaps(substrates_path: Path, dataset: str, out_dir: Path) -> Path | None:
    if not substrates_path.exists():
        return None
    import numpy as np
    data = np.load(str(substrates_path))
    substrates = data["substrates"]  # (T, n, n)
    T = substrates.shape[0]
    if T < 2:
        return None

    # Pick 5 evenly-spaced timepoints.
    indices = [0, T // 4, T // 2, 3 * T // 4, T - 1]
    labels = ["t=0 (init)", "t=T/4", "t=T/2", "t=3T/4", "t=T−1 (final)"]

    vmax = float(np.abs(substrates).max())
    vmin = -vmax

    fig, axes = plt.subplots(1, 5, figsize=(13, 3))
    fig.suptitle(
        f"Substrate Θ evolution — {dataset}\n"
        r"Each cell $\Theta_{ij}$ is the coupling strength from node $j$ to node $i$",
        fontsize=10, fontweight="bold",
    )
    for ax, idx, label in zip(axes, indices, labels):
        im = ax.imshow(substrates[idx], cmap="coolwarm", vmin=vmin, vmax=vmax,
                       interpolation="nearest")
        ax.set_title(label, fontsize=8.5)
        ax.set_xlabel("source j", fontsize=7)
        ax.set_ylabel("target i", fontsize=7)
        ax.tick_params(labelsize=6)
    fig.colorbar(im, ax=axes[-1], fraction=0.046, pad=0.04, label="Θ weight")
    fig.tight_layout()

    out = out_dir / f"{dataset}_substrate_heatmaps.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_substrate_motion_over_time(substrates_path: Path, dataset: str, out_dir: Path) -> Path | None:
    """Per-step ||ΔΘ||_F showing *when* the substrate adapts most."""
    if not substrates_path.exists():
        return None
    import numpy as np
    data = np.load(str(substrates_path))
    substrates = data["substrates"]  # (T, n, n)
    if substrates.shape[0] < 2:
        return None

    diffs = substrates[1:] - substrates[:-1]           # (T-1, n, n)
    motion = np.sqrt((diffs ** 2).sum(axis=(-1, -2)))   # (T-1,)
    steps = np.arange(1, len(motion) + 1)

    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(steps, motion, color=COLOURS["SCD"], linewidth=2)
    ax.fill_between(steps, 0, motion, alpha=0.15, color=COLOURS["SCD"])
    ax.set_xlabel("Time step", fontsize=10)
    ax.set_ylabel(r"$\|\Delta\Theta_t\|_F$", fontsize=10)
    ax.set_title(
        f"Substrate motion per step — {dataset}\n"
        r"How much $\Theta$ changes at each $t$",
        fontsize=10, fontweight="bold",
    )
    ax.set_xlim(1, len(motion))
    fig.tight_layout()

    out = out_dir / f"{dataset}_substrate_motion_over_time.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# ── figure 7 : parameter efficiency scatter ──────────────────────────────────

def fig_param_efficiency(
    rows: list[dict],
    params_path: Path,
    dataset: str,
    out_dir: Path,
) -> Path | None:
    if not params_path.exists():
        return None
    import json
    param_counts: dict[str, int] = json.loads(params_path.read_text())

    tr = test_rows(rows)
    mse_map = {r["model"]: _f(r, "mse") for r in tr}

    models_with_both = [m for m in mse_map if m in param_counts and mse_map[m] is not None]
    if not models_with_both:
        return None

    fig, ax = plt.subplots(figsize=(5.5, 4))
    for model in models_with_both:
        params = param_counts[model]
        mse = mse_map[model]
        c = COLOURS.get(model, "#94A3B8")
        is_scd = model == "SCD"
        ax.scatter(params, mse, color=c, s=130 if is_scd else 75, zorder=5 if is_scd else 3,
                   edgecolors="#1E293B" if is_scd else "white",
                   linewidths=1.5 if is_scd else 0.8)
        ax.annotate(f"{model}\n({params:,}p)", (params, mse),
                    textcoords="offset points", xytext=(7, 2),
                    fontsize=7.5, color=c,
                    fontweight="bold" if is_scd else "normal")

    ax.set_xlabel("Parameter count  (log scale)", fontsize=10)
    ax.set_ylabel("Test MSE  (↓ lower is better)", fontsize=10)
    ax.set_title(f"Parameter efficiency — {dataset}", fontsize=11, fontweight="bold")
    ax.set_xscale("log")
    fig.tight_layout()

    out = out_dir / f"{dataset}_param_efficiency.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# ── figure 8 : runtime / quality / size tradeoff ─────────────────────────────

def fig_runtime_quality(
    rows: list[dict],
    params_path: Path,
    dataset: str,
    out_dir: Path,
) -> Path | None:
    tr = test_rows(rows)
    points = []
    params = {}
    if params_path.exists():
        params = json.loads(params_path.read_text())
    for row in tr:
        mse_v = _f(row, "mse")
        sec_v = _f(row, "seconds")
        if mse_v is None or sec_v is None:
            continue
        points.append((row["model"], max(sec_v, 1.0e-6), mse_v, params.get(row["model"])))
    if len(points) < 2:
        return None

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for model, seconds, mse_v, n_params in points:
        size = 80.0 if n_params is None else float(np.clip(np.log10(max(n_params, 10)) * 28.0, 70.0, 180.0))
        c = COLOURS.get(model, "#94A3B8")
        is_scd = model == "SCD"
        ax.scatter(seconds, mse_v, s=size * (1.25 if is_scd else 1.0), color=c,
                   edgecolors="#1E293B" if is_scd else "white",
                   linewidths=1.5 if is_scd else 0.8, zorder=5 if is_scd else 3)
        label = model if n_params is None else f"{model}\n{n_params:,}p"
        ax.annotate(label, (seconds, mse_v), textcoords="offset points", xytext=(6, 2),
                    fontsize=7.5, color=c, fontweight="bold" if is_scd else "normal")

    ordered = sorted(points, key=lambda item: item[1])
    xs, ys = [], []
    best = float("inf")
    for _, seconds, mse_v, _ in ordered:
        best = min(best, mse_v)
        xs.append(seconds)
        ys.append(best)
    ax.step(xs, ys, where="post", color="#334155", linewidth=1.2, linestyle="--",
            label="best observed frontier")
    ax.set_xscale("log")
    ax.set_xlabel("Training + evaluation seconds (log scale)")
    ax.set_ylabel("Test MSE (↓ lower is better)")
    ax.set_title(f"Runtime / quality / size tradeoff — {dataset}", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, loc="best", framealpha=0.85)
    fig.tight_layout()

    out = out_dir / f"{dataset}_runtime_quality.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# ── figure 9 : dashboard — all key plots in one paper-ready grid ─────────────

def fig_dashboard(rows: list[dict], dataset: str, out_dir: Path,
                  history_path: Path | None = None) -> Path:
    fig = plt.figure(figsize=(14, 10))
    fig.suptitle(f"SCD Benchmark Summary — {dataset.upper()}", fontsize=14,
                 fontweight="bold", y=0.98)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.35)

    # ① MSE bar (top-left)
    ax1 = fig.add_subplot(gs[0, 0])
    tr = test_rows(rows)
    models = ordered_models(tr)
    mse_map = {r["model"]: _f(r, "mse") for r in tr}
    vals = [mse_map.get(m) for m in models]
    best = min(v for v in vals if v is not None)
    colours = [COLOURS.get(m, "#94A3B8") for m in models]
    hatches = ["///" if m in ABLATIONS else "" for m in models]
    bars = ax1.bar(models, [v or 0 for v in vals], color=colours,
                   hatch=hatches, edgecolor="white", linewidth=0.7, zorder=3)
    for bar, val in zip(bars, vals):
        if val is None: continue
        ax1.text(bar.get_x() + bar.get_width() / 2, val + best * 0.03,
                 f"{val:.3f}", ha="center", va="bottom", fontsize=7,
                 fontweight="bold" if abs(val - best) < 1e-8 else "normal")
    ax1.set_title("Test MSE  (↓ lower is better)", fontsize=10, fontweight="bold")
    ax1.tick_params(axis="x", rotation=40, labelsize=8)
    ax1.set_ylabel("MSE")
    ax1.grid(True, alpha=0.2)

    # ② Substrate motion bar (top-right)
    ax2 = fig.add_subplot(gs[0, 1])
    motion_rows = [r for r in tr if _f(r, "substrate_motion") is not None]
    if motion_rows:
        mot_models = ordered_models(motion_rows)
        mot_map = {r["model"]: _f(r, "substrate_motion") for r in motion_rows}
        mot_vals = [mot_map.get(m, 0) or 0 for m in mot_models]
        mot_colours = [COLOURS.get(m, "#94A3B8") for m in mot_models]
        bars2 = ax2.bar(mot_models, mot_vals, color=mot_colours,
                        edgecolor="white", linewidth=0.7, zorder=3)
        for bar, val in zip(bars2, mot_vals):
            ax2.text(bar.get_x() + bar.get_width() / 2,
                     val + max(mot_vals) * 0.02,
                     f"{val:.4f}", ha="center", va="bottom", fontsize=7)
        ax2.set_title("Substrate Motion M_Θ  (↑ more co-evolution)", fontsize=10, fontweight="bold")
        ax2.tick_params(axis="x", rotation=40, labelsize=8)
        ax2.set_ylabel("M_Θ")
        ax2.grid(True, alpha=0.2)

    # ③ MSE vs Motion scatter (bottom-left)
    ax3 = fig.add_subplot(gs[1, 0])
    for row in tr:
        mse_v = _f(row, "mse")
        mot_v = _f(row, "substrate_motion")
        if mse_v is None: continue
        m = row["model"]
        c = COLOURS.get(m, "#94A3B8")
        mx = mot_v if mot_v else 0.0
        ax3.scatter(mx, mse_v, color=c, s=100 if m == "SCD" else 55,
                    zorder=5 if m == "SCD" else 3,
                    edgecolors="#1E293B" if m == "SCD" else "white",
                    linewidths=1.5 if m == "SCD" else 0.7)
        ax3.annotate(m, (mx, mse_v), textcoords="offset points",
                     xytext=(5, 2), fontsize=7.5,
                     fontweight="bold" if m == "SCD" else "normal",
                     color=c)
    ax3.set_xlabel("Substrate Motion M_Θ", fontsize=9)
    ax3.set_ylabel("Test MSE", fontsize=9)
    ax3.set_title("MSE vs Substrate Motion", fontsize=10, fontweight="bold")
    ax3.axvline(0.001, linestyle="--", color="#CBD5E1", linewidth=1)
    ax3.grid(True, alpha=0.2)

    # ④ Learning curves (bottom-right) — from history JSON if present
    ax4 = fig.add_subplot(gs[1, 1])
    if history_path and history_path.exists():
        import json as _json
        all_hist = _json.loads(history_path.read_text())
        for model_name, history in all_hist.items():
            if not history: continue
            epochs_h = [h["epoch"] for h in history]
            val_mses = [h.get("val_mse", float("nan")) for h in history]
            finite = [(e, v) for e, v in zip(epochs_h, val_mses) if not np.isnan(v)]
            if not finite: continue
            ev, vv = zip(*finite)
            c = COLOURS.get(model_name, "#94A3B8")
            lw = 2.0 if model_name == "SCD" else 1.2
            ax4.plot(ev, vv, color=c, linewidth=lw,
                     linestyle="--" if model_name in ABLATIONS else "-",
                     label=model_name)
        ax4.set_xlabel("Epoch", fontsize=9)
        ax4.set_ylabel("Val MSE", fontsize=9)
        ax4.set_title("Validation Loss Curves", fontsize=10, fontweight="bold")
        ax4.legend(fontsize=7.5, ncol=2, loc="upper right", framealpha=0.85)
        ax4.grid(True, alpha=0.2)
    else:
        ax4.text(0.5, 0.5, "Run benchmark to\ngenerate history",
                 ha="center", va="center", transform=ax4.transAxes,
                 fontsize=10, color="#94A3B8")
        ax4.set_title("Validation Loss Curves", fontsize=10, fontweight="bold")
        ax4.axis("off")

    out = out_dir / f"{dataset}_dashboard.png"
    fig.savefig(out, bbox_inches="tight", dpi=180)
    plt.close(fig)
    return out


# ── figure 7 : Lorenz prediction vs ground truth (run a quick forward pass) ───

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
    device = next(model.parameters()).device
    with torch.no_grad():
        u, ts, y = ds[0]
        out = model(u.unsqueeze(0).to(device), ts.unsqueeze(0).to(device), return_trajectories=False)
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

def fig_multi_task_summary(csv_paths: list[Path], out_dir: Path) -> Path | None:
    """Bar chart of SCD vs best baseline across multiple task CSVs."""
    all_data: list[dict] = []
    for p in csv_paths:
        if p.exists():
            for row in load_csv(p):
                if row.get("split") == "test":
                    all_data.append(row)
    if not all_data:
        return None

    tasks = list(dict.fromkeys(r["dataset"] + "/" + r.get("task", r["dataset"]) for r in all_data))
    # Simpler: group by (dataset, synthetic_task) or just dataset.
    from collections import defaultdict
    by_task: dict[str, dict[str, float]] = defaultdict(dict)
    for row in all_data:
        task_key = f"{row.get('task','?')} ({row['dataset']})" if row.get("task") else row["dataset"]
        m = _f(row, "mse")
        if m is not None:
            by_task[task_key][row["model"]] = m

    if not by_task:
        return None

    task_names = sorted(by_task.keys())
    n_tasks = len(task_names)
    fig, axes = plt.subplots(1, n_tasks, figsize=(max(5, n_tasks * 3.5), 4), sharey=False)
    if n_tasks == 1:
        axes = [axes]
    fig.suptitle("SCD vs Baselines — Multi-task Summary", fontsize=12, fontweight="bold")

    for ax, task_name in zip(axes, task_names):
        model_mse = by_task[task_name]
        best_mse = min(model_mse.values())
        sorted_models = sorted(model_mse, key=lambda m: (0 if m.startswith("SCD") else 1, model_mse[m]))
        vals = [model_mse[m] for m in sorted_models]
        colours = [COLOURS.get(m, "#94A3B8") for m in sorted_models]
        hatches = ["///" if m in ABLATIONS else "" for m in sorted_models]
        bars = ax.bar(sorted_models, vals, color=colours, hatch=hatches,
                      edgecolor="white", linewidth=0.7, zorder=3)
        for bar, val, m in zip(bars, vals, sorted_models):
            ax.text(bar.get_x() + bar.get_width() / 2, val + best_mse * 0.02,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=7,
                    fontweight="bold" if abs(val - best_mse) < 1e-8 else "normal")
        ax.set_title(task_name, fontsize=9, fontweight="bold")
        ax.tick_params(axis="x", rotation=40, labelsize=7.5)
        ax.set_ylabel("Test MSE" if ax is axes[0] else "")
        ax.grid(True, axis="y", alpha=0.2)

    fig.tight_layout()
    out = out_dir / "multi_task_summary.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--compare", nargs="*", type=Path, default=None,
                        help="Additional CSV files for multi-task summary figure")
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

    history_path = args.input.with_suffix(".history.json")
    substrates_path = args.input.with_suffix(".substrates.npz")
    params_path = args.input.with_suffix(".params.json")

    steps = [
        ("Dashboard (all-in-one)",       lambda: fig_dashboard(rows, dataset, out_dir, history_path)),
        ("MSE bar chart",                lambda: fig_mse_bar(rows, dataset, out_dir)),
        ("MSE vs Substrate Motion",      lambda: fig_mse_vs_motion(rows, dataset, out_dir)),
        ("Multi-metric grouped",         lambda: fig_metrics_grouped(rows, dataset, out_dir)),
        ("Metric score heatmap",         lambda: fig_metric_heatmap(rows, dataset, out_dir)),
        ("Substrate motion bar",         lambda: fig_motion_bar(rows, dataset, out_dir)),
        ("Learning curves",              lambda: fig_learning_curves(history_path, dataset, out_dir)),
        ("Substrate heatmaps",           lambda: fig_substrate_heatmaps(substrates_path, dataset, out_dir)),
        ("Substrate motion over time",   lambda: fig_substrate_motion_over_time(substrates_path, dataset, out_dir)),
        ("Parameter efficiency",         lambda: fig_param_efficiency(rows, params_path, dataset, out_dir)),
        ("Runtime-quality tradeoff",     lambda: fig_runtime_quality(rows, params_path, dataset, out_dir)),
    ]
    if args.lorenz_pred and "lorenz" in dataset:
        steps.append(("Lorenz prediction curves", lambda: fig_lorenz_prediction(out_dir)))
    if args.compare is not None:
        all_csvs = [args.input] + list(args.compare)
        steps.append(("Multi-task summary", lambda: fig_multi_task_summary(all_csvs, out_dir)))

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
