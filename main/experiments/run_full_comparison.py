"""Full SCD vs baselines comparison across all synthetic tasks.

Trains every model on every task with multiple seeds, then writes a CSV and
a LaTeX table ready to drop into the paper.

Usage (quick smoke test):
    python experiments/run_full_comparison.py --smoke

Usage (paper-quality, expanded model zoo):
    python experiments/run_full_comparison.py --epochs 150 --seeds 3
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split

from src.baselines import (
    CausalTransformerBaseline,
    DLinearBaseline,
    EvolveGCNBaseline,
    GatedSSMBaseline,
    InformerBaseline,
    LSTMBaseline,
    LTCBaseline,
    NeuralCDEBaseline,
    NeuralODEBaseline,
    NLinearBaseline,
    PatchTSTBaseline,
    PlasticNetworkBaseline,
    ReservoirBaseline,
    S4DBaseline,
    TemporalConvNetBaseline,
    TimesNetBaseline,
    VanillaRNNBaseline,
)
from src.data.synthetic import DelayedCopyDataset, DelayedSumDataset, IrregularDelayedCopyDataset, RegimeSwitchDataset
from src.model.scd_model import SCDConfig, SCDModel
from src.training.trainer import CompatModel, Trainer

# ──────────────────────────────────────────────
# Dataset configs (full / smoke)
# ──────────────────────────────────────────────

TASK_CONFIGS = {
    "delayed_copy":           {"delay": 8},
    "delayed_sum":            {"delay": 8},
    "regime_switch":          {"delay": 5},
    "irregular_delayed_copy": {"delay": 8},
}

ALL_TASKS = list(TASK_CONFIGS.keys())


def build_dataset(task: str, smoke: bool, seed: int):
    n = 128 if smoke else 512
    seq = 30 if smoke else 80
    d = 4
    kw = dict(num_samples=n, seq_len=seq, input_dim=d, seed=seed, **TASK_CONFIGS[task])
    if task == "delayed_copy":
        return DelayedCopyDataset(**kw)
    if task == "delayed_sum":
        return DelayedSumDataset(**kw)
    if task == "regime_switch":
        return RegimeSwitchDataset(**kw)
    if task == "irregular_delayed_copy":
        return IrregularDelayedCopyDataset(**kw)
    raise ValueError(task)


def split_loaders(dataset, batch_size: int, seed: int):
    n = len(dataset)
    test_n = max(1, n // 5)
    val_n = max(1, n // 5)
    train_n = n - val_n - test_n
    gen = torch.Generator().manual_seed(seed + 1000)
    train_set, val_set, test_set = random_split(dataset, [train_n, val_n, test_n], generator=gen)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader


# ──────────────────────────────────────────────
# Model factories
# ──────────────────────────────────────────────

def _auto_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_scd(
    input_dim: int,
    output_dim: int,
    smoke: bool,
    small: bool = False,
    update_mode: str = "attention",
    projection_mode: str = "symmetric",
) -> SCDModel:
    if small:
        # Matched-parameter variant (~3.4K params, comparable to VanillaRNN).
        cfg = SCDConfig(
            input_dim=input_dim, output_dim=output_dim,
            num_nodes=4, state_dim=8, hidden_dim=16,
            window_size=4, low_rank_r=2, factored_rank=4,
            projection_mode=projection_mode, update_mode=update_mode,
        )
    else:
        cfg = SCDConfig(
            input_dim=input_dim,
            output_dim=output_dim,
            num_nodes=16 if smoke else 32,
            state_dim=32 if smoke else 64,
            hidden_dim=64 if smoke else 128,
            window_size=8 if smoke else 16,
            low_rank_r=4 if smoke else 8,
            factored_rank=8 if smoke else 16,
            projection_mode=projection_mode,
            update_mode=update_mode,
        )
    return SCDModel(cfg)


def make_baselines(input_dim: int, output_dim: int, smoke: bool) -> dict[str, nn.Module]:
    h = 64 if smoke else 128
    max_len = 512
    patch_len = 8 if smoke else 16
    patch_stride = patch_len // 2
    return {
        "VanillaRNN":    VanillaRNNBaseline(input_dim, output_dim, hidden_dim=h),
        "LSTM":          LSTMBaseline(input_dim, output_dim, hidden_dim=h),
        "NLinear":       NLinearBaseline(input_dim, output_dim, max_len=max_len),
        "DLinear":       DLinearBaseline(input_dim, output_dim, max_len=max_len, moving_avg=patch_len),
        "Transformer":   CausalTransformerBaseline(input_dim, output_dim, hidden_dim=h,
                             num_heads=4 if h >= 64 else 2, num_layers=2),
        "PatchTST":      PatchTSTBaseline(input_dim, output_dim, hidden_dim=h,
                             patch_len=patch_len, stride=patch_stride,
                             num_heads=4 if h >= 64 else 2, num_layers=2),
        "Informer":      InformerBaseline(input_dim, output_dim, hidden_dim=h,
                             num_heads=4 if h >= 64 else 2, num_layers=2),
        "TimesNet":      TimesNetBaseline(input_dim, output_dim, hidden_dim=h, num_blocks=2),
        "TCN":           TemporalConvNetBaseline(input_dim, output_dim, hidden_dim=h,
                             num_layers=5),
        "S4D":           S4DBaseline(input_dim, output_dim, hidden_dim=h, num_layers=4,
                             d_state=32 if smoke else 64),
        "GatedSSM":      GatedSSMBaseline(input_dim, output_dim, hidden_dim=h,
                             num_layers=2),
        "LTC":           LTCBaseline(input_dim, output_dim, hidden_dim=h),
        "NeuralODE":     NeuralODEBaseline(input_dim, output_dim, hidden_dim=h),
        "NeuralCDE":     NeuralCDEBaseline(input_dim, output_dim, hidden_dim=h),
        "Reservoir":     ReservoirBaseline(input_dim, output_dim, hidden_dim=h * 2),
        "PlasticNetwork":PlasticNetworkBaseline(input_dim, output_dim, hidden_dim=h),
        "EvolveGCN":     EvolveGCNBaseline(input_dim, output_dim, num_nodes=8, hidden_dim=h),
    }


def train_with_trainer(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    lr: float,
    patience: int,
    device: torch.device,
    task: str = "regression",
) -> list[dict]:
    wrap = model if isinstance(model, SCDModel) else CompatModel(model)
    trainer = Trainer(
        wrap, lr=lr, grad_clip=1.0, weight_decay=1e-4,
        device=device, task=task, patience=patience,
        scheduler="cosine", warmup_epochs=min(5, epochs // 4),
        mixed_precision=True,
    )
    return trainer.fit(train_loader, val_loader, epochs=epochs)


@torch.no_grad()
def eval_model(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.to(device)
    model.eval()
    total_mse = total_mae = total_motion = 0.0
    count = 0
    is_scd = isinstance(model, SCDModel)
    for u, timestamps, y in loader:
        u, timestamps, y = u.to(device), timestamps.to(device), y.to(device)
        batch_size = u.shape[0]
        if is_scd:
            out = model(u, timestamps, return_trajectories=False)
            motion = float(out.get("substrate_motion_scalar", torch.tensor(0.0)).detach())
        else:
            try:
                out = model(u, timestamps, y)
            except TypeError:
                out = model(u, timestamps)
            motion = 0.0
        pred = out["predictions"]
        total_mse += float((pred - y).pow(2).mean()) * batch_size
        total_mae += float((pred - y).abs().mean()) * batch_size
        total_motion += motion * batch_size
        count += batch_size
    d = max(count, 1)
    return {"mse": total_mse / d, "mae": total_mae / d, "substrate_motion": total_motion / d}


# ──────────────────────────────────────────────
# Run one (task, seed) combination
# ──────────────────────────────────────────────

def run_one(
    task: str,
    seed: int,
    epochs: int,
    smoke: bool,
    batch_size: int,
    lr: float,
    patience: int,
    verbose: bool,
    device: torch.device,
) -> list[dict]:
    torch.manual_seed(seed)
    dataset = build_dataset(task, smoke, seed)
    train_loader, val_loader, test_loader = split_loaders(dataset, batch_size, seed)

    input_dim = dataset[0][0].shape[-1]
    output_dim = dataset[0][2].shape[-1]

    rows: list[dict] = []

    # ── SCD variants ──────────────────────────────────────────────────────────
    scd_variants = [
        ("SCD",          False, "attention",  "symmetric"),
        ("SCD-small",    True,  "attention",  "symmetric"),
        ("SCD-combined", False, "combined",   "symmetric"),
        ("SCD-spd",      False, "attention",  "spd"),
    ]
    for scd_name, small, upd_mode, proj_mode in scd_variants:
        t0 = time.time()
        scd = make_scd(input_dim, output_dim, smoke, small=small,
                       update_mode=upd_mode, projection_mode=proj_mode)
        history = train_with_trainer(scd, train_loader, val_loader, epochs, lr, patience, device)
        val_m  = eval_model(scd, val_loader, device)
        test_m = eval_model(scd, test_loader, device)
        elapsed = time.time() - t0
        if verbose:
            best_epoch = min(history, key=lambda r: r.get("val_mse", r["train_loss"]))
            n_params = sum(p.numel() for p in scd.parameters())
            print(
                f"  {scd_name:<16} task={task} seed={seed}  "
                f"val={val_m['mse']:.5f}  test={test_m['mse']:.5f}  "
                f"M_θ={test_m['substrate_motion']:.5f}  "
                f"params={n_params:,}  epochs={int(best_epoch['epoch'])+1}/{epochs}  t={elapsed:.0f}s"
            )
        for split, m in [("val", val_m), ("test", test_m)]:
            rows.append({"dataset": task, "split": split, "model": scd_name, "seed": seed, **m})

    # ── Baselines ────────────────────────────────
    baselines = make_baselines(input_dim, output_dim, smoke)
    for name, model in baselines.items():
        t0 = time.time()
        train_with_trainer(model, train_loader, val_loader, epochs, lr, patience, device)
        b_val  = eval_model(model, val_loader, device)
        b_test = eval_model(model, test_loader, device)
        elapsed = time.time() - t0
        if verbose:
            n_params = sum(p.numel() for p in model.parameters())
            print(
                f"  {name:<16} task={task} seed={seed}  "
                f"val={b_val['mse']:.5f}  test={b_test['mse']:.5f}  "
                f"params={n_params:,}  t={elapsed:.0f}s"
            )
        for split, m in [("val", b_val), ("test", b_test)]:
            rows.append({"dataset": task, "split": split, "model": name, "seed": seed, **m})

    return rows


# ──────────────────────────────────────────────
# LaTeX table generation
# ──────────────────────────────────────────────

def significance_stars(p: float) -> str:
    if p < 0.001:
        return "^{***}"
    if p < 0.01:
        return "^{**}"
    if p < 0.05:
        return "^{*}"
    return ""


def compute_significance(
    raw_rows: list[dict],
    tasks: list[str],
    baselines: list[str],
) -> dict[tuple[str, str], tuple[float, str]]:
    """Paired t-test: SCD vs each baseline per task.

    Returns {(task, baseline): (p_value, stars)}.
    Requires scipy; gracefully skips if unavailable.
    """
    try:
        from scipy import stats
    except ImportError:
        return {}

    results: dict[tuple[str, str], tuple[float, str]] = {}
    for task in tasks:
        # Collect per-seed test MSE for SCD and each baseline.
        scd_by_seed = {
            r["seed"]: r["mse"]
            for r in raw_rows
            if r["dataset"] == task and r["split"] == "test" and r["model"] == "SCD"
        }
        for baseline in baselines:
            b_by_seed = {
                r["seed"]: r["mse"]
                for r in raw_rows
                if r["dataset"] == task and r["split"] == "test" and r["model"] == baseline
            }
            # Paired samples — same seeds only.
            common = sorted(set(scd_by_seed) & set(b_by_seed))
            if len(common) < 2:
                continue
            scd_vals = [scd_by_seed[s] for s in common]
            b_vals = [b_by_seed[s] for s in common]
            # One-tailed: test whether SCD MSE < baseline MSE.
            _, p = stats.ttest_rel(scd_vals, b_vals, alternative="less")
            results[(task, baseline)] = (float(p), significance_stars(float(p)))
    return results


def print_significance_table(
    sig: dict[tuple[str, str], tuple[float, str]],
    tasks: list[str],
    baselines: list[str],
) -> None:
    if not sig:
        print("  (scipy not installed — skipping significance tests)")
        return
    print("\n── Significance tests (paired t-test, SCD < baseline, one-tailed) ──")
    header = f"{'Baseline':<18}" + "".join(f"{t:<26}" for t in tasks)
    print(header)
    for b in baselines:
        row = f"{b:<18}"
        for t in tasks:
            if (t, b) in sig:
                p, stars = sig[(t, b)]
                row += f"p={p:.4f} {stars or 'ns':<6}          "
            else:
                row += f"{'—':<26}"
        print(row)


def make_latex_table(
    agg: dict[tuple[str, str, str], dict],
    tasks: list[str],
    sig: dict[tuple[str, str], tuple[float, str]] | None = None,
) -> str:
    models_order = [
        "SCD", "SCD-small", "SCD-combined", "SCD-spd",
        "NLinear", "DLinear", "VanillaRNN", "LSTM", "Transformer", "PatchTST",
        "Informer", "TimesNet", "TCN", "S4D", "GatedSSM", "LTC",
        "NeuralODE", "NeuralCDE", "Reservoir", "PlasticNetwork", "EvolveGCN",
    ]
    baselines_order = [m for m in models_order if not m.startswith("SCD")]
    display_names = {
        "SCD":            r"\textbf{SCD (ours)}",
        "SCD-small":      r"\textbf{SCD-small (ours)}",
        "SCD-combined":   r"\textbf{SCD-combined (ours)}",
        "SCD-spd":        r"\textbf{SCD-SPD (ours)}",
        "VanillaRNN":     "GRU",
        "LSTM":           "LSTM",
        "NLinear":        "NLinear",
        "DLinear":        "DLinear",
        "Transformer":    "Transformer",
        "PatchTST":       "PatchTST",
        "Informer":       "Informer",
        "TimesNet":       "TimesNet",
        "TCN":            "TCN",
        "S4D":            "S4D",
        "GatedSSM":       "Gated SSM",
        "LTC":            "LTC",
        "NeuralODE":      "Neural ODE",
        "NeuralCDE":      "Neural CDE",
        "Reservoir":      "Reservoir",
        "PlasticNetwork": "Plastic Net",
        "EvolveGCN":      "EvolveGCN",
    }
    task_display = {
        "delayed_copy":           "Delayed Copy",
        "delayed_sum":            "Delayed Sum",
        "regime_switch":          "Regime Switch",
        "irregular_delayed_copy": "Irregular Copy",
    }

    col_spec = "l" + "".join(["r" for _ in tasks])
    has_sig = bool(sig)
    footnote = (
        r"\footnotesize{$^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$ "
        r"(paired $t$-test, SCD vs.\ baseline, one-tailed).}"
        if has_sig else ""
    )
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Test MSE (mean\,$\pm$\,std over seeds). Lower is better. "
        r"SCD uses a co-evolving substrate; all others use a fixed interaction medium."
        + (r" Significance stars compare SCD to each baseline." if has_sig else "")
        + "}",
        r"\label{tab:synthetic_results}",
        r"\begin{tabular}{" + col_spec + "}",
        r"\toprule",
        "Method & " + " & ".join(task_display.get(t, t) for t in tasks) + r" \\",
        r"\midrule",
    ]

    for model in models_order:
        cells = [display_names.get(model, model)]
        for task in tasks:
            key = (task, "test", model)
            if key not in agg:
                cells.append("—")
                continue
            mean = agg[key]["mse_mean"]
            std = agg[key]["mse_std"]
            cell = f"{mean:.4f}\\,{{\\tiny$\\pm${std:.4f}}}"
            # Append significance stars when this is a baseline row.
            if has_sig and model != "SCD" and sig is not None:
                stars = sig.get((task, model), (1.0, ""))[1]
                if stars:
                    cell += f"\\,{{\\tiny${stars}$}}"
            cells.append(cell)
        lines.append(" & ".join(cells) + r" \\")

    lines += [r"\bottomrule", r"\end{tabular}"]
    if footnote:
        lines.append(footnote)
    lines.append(r"\end{table}")
    return "\n".join(lines)


# ──────────────────────────────────────────────
# Aggregate helper
# ──────────────────────────────────────────────

def aggregate(rows: list[dict]) -> dict[tuple[str, str, str], dict]:
    from collections import defaultdict

    grouped: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for r in rows:
        grouped[(r["dataset"], r["split"], r["model"])].append(r)

    result: dict[tuple[str, str, str], dict] = {}
    for key, group in grouped.items():
        mse_vals = [r["mse"] for r in group if "mse" in r]
        motion_vals = [r["substrate_motion"] for r in group if "substrate_motion" in r]
        if not mse_vals:
            continue
        mean_mse = sum(mse_vals) / len(mse_vals)
        std_mse = (sum((v - mean_mse) ** 2 for v in mse_vals) / max(len(mse_vals) - 1, 1)) ** 0.5
        mean_motion = sum(motion_vals) / max(len(motion_vals), 1) if motion_vals else 0.0
        result[key] = {
            "mse_mean": mean_mse,
            "mse_std": std_mse,
            "substrate_motion_mean": mean_motion,
            "n": len(group),
        }
    return result


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=ALL_TASKS)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--smoke", action="store_true", help="Quick smoke test")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/full_comparison"))
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        args.epochs = 10
        args.seeds = 2
        args.patience = 5

    args.output_dir.mkdir(parents=True, exist_ok=True)
    verbose = not args.quiet

    # Auto-detect device.
    device = _auto_device()
    if verbose:
        print(f"Device: {device}")

    all_rows: list[dict] = []

    for task in args.tasks:
        if verbose:
            print(f"\n{'─'*60}\nTask: {task}\n{'─'*60}")
        for seed in range(args.seeds):
            rows = run_one(
                task=task, seed=seed, epochs=args.epochs, smoke=args.smoke,
                batch_size=args.batch_size, lr=args.lr, patience=args.patience,
                verbose=verbose, device=device,
            )
            all_rows.extend(rows)

    # Write raw CSV.
    csv_path = args.output_dir / "raw_results.csv"
    if all_rows:
        fieldnames = list(all_rows[0].keys())
        with csv_path.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"\nRaw results → {csv_path}")

    # Aggregate.
    agg = aggregate(all_rows)
    baselines_list = [
        "SCD-small", "SCD-combined", "SCD-spd",
        "NLinear", "DLinear", "VanillaRNN", "LSTM", "Transformer", "PatchTST",
        "Informer", "TimesNet", "TCN", "S4D", "GatedSSM", "LTC",
        "NeuralODE", "NeuralCDE", "Reservoir", "PlasticNetwork", "EvolveGCN",
    ]

    # Statistical significance tests.
    sig = compute_significance(all_rows, args.tasks, baselines_list)
    print_significance_table(sig, args.tasks, baselines_list)

    # Print summary table to stdout.
    print("\n── Test MSE (mean ± std) ──────────────────────────────────")
    header = f"{'Model':<18}" + "".join(f"{t:<22}" for t in args.tasks)
    print(header)
    models_order = [
        "SCD", "SCD-small", "SCD-combined", "SCD-spd",
        "NLinear", "DLinear", "VanillaRNN", "LSTM", "Transformer", "PatchTST",
        "Informer", "TimesNet", "TCN", "S4D", "GatedSSM", "LTC",
        "NeuralODE", "NeuralCDE", "Reservoir", "PlasticNetwork", "EvolveGCN",
    ]
    for model in models_order:
        row_str = f"{model:<18}"
        for task in args.tasks:
            key = (task, "test", model)
            if key in agg:
                stars = sig.get((task, model), (1.0, ""))[1] if not model.startswith("SCD") else ""
                row_str += f"{agg[key]['mse_mean']:.5f} ± {agg[key]['mse_std']:.5f} {stars:<4}  "
            else:
                row_str += f"{'—':<22}"
        print(row_str)

    # Substrate motion (SCD only).
    print("\n── SCD Substrate Motion (test, mean over seeds) ──────────")
    for task in args.tasks:
        key = (task, "test", "SCD")
        if key in agg:
            print(f"  {task:<20} M_θ = {agg[key]['substrate_motion_mean']:.6f}")

    # Write LaTeX table with significance stars.
    latex = make_latex_table(agg, args.tasks, sig=sig)
    latex_path = args.output_dir / "table_synthetic.tex"
    latex_path.write_text(latex)
    print(f"\nLaTeX table → {latex_path}")


if __name__ == "__main__":
    main()
