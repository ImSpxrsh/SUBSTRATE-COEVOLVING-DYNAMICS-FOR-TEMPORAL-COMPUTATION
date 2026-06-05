"""Full SCD vs baselines comparison across all synthetic tasks.

Trains every model on every task with multiple seeds, then writes a CSV and
a LaTeX table ready to drop into the paper.

Usage (quick smoke test):
    python experiments/run_full_comparison.py --smoke

Usage (paper-quality, ~15–30 min on CPU):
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
    EvolveGCNBaseline,
    NeuralCDEBaseline,
    NeuralODEBaseline,
    PlasticNetworkBaseline,
    ReservoirBaseline,
    VanillaRNNBaseline,
)
from src.data.synthetic import DelayedCopyDataset, DelayedSumDataset, RegimeSwitchDataset
from src.model.scd_model import SCDConfig, SCDModel
from src.training.trainer import Trainer

# ──────────────────────────────────────────────
# Dataset configs (full / smoke)
# ──────────────────────────────────────────────

TASK_CONFIGS = {
    "delayed_copy": {"delay": 8},
    "delayed_sum": {"delay": 8},
    "regime_switch": {"delay": 5},
}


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

def make_scd(input_dim: int, output_dim: int, smoke: bool) -> SCDModel:
    cfg = SCDConfig(
        input_dim=input_dim,
        output_dim=output_dim,
        num_nodes=16 if smoke else 32,
        state_dim=32 if smoke else 64,
        hidden_dim=64 if smoke else 128,
        window_size=8 if smoke else 16,
        low_rank_r=4 if smoke else 8,
        factored_rank=8 if smoke else 16,
        projection_mode="symmetric",
        update_mode="attention",
        use_gradient_checkpointing=not smoke,
    )
    return SCDModel(cfg)


def make_baselines(input_dim: int, output_dim: int, smoke: bool) -> dict[str, nn.Module]:
    h = 64 if smoke else 128
    return {
        "VanillaRNN": VanillaRNNBaseline(input_dim, output_dim, hidden_dim=h),
        "NeuralODE": NeuralODEBaseline(input_dim, output_dim, hidden_dim=h),
        "NeuralCDE": NeuralCDEBaseline(input_dim, output_dim, hidden_dim=h),
        "Reservoir": ReservoirBaseline(input_dim, output_dim, hidden_dim=h * 2),
        "PlasticNetwork": PlasticNetworkBaseline(input_dim, output_dim, hidden_dim=h),
        "EvolveGCN": EvolveGCNBaseline(input_dim, output_dim, num_nodes=8, hidden_dim=h),
    }


# ──────────────────────────────────────────────
# Generic baseline training loop
# ──────────────────────────────────────────────

def train_baseline(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    lr: float,
    patience: int,
) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    import math

    def lr_lambda(epoch: int) -> float:
        warmup = 5
        if epoch < warmup:
            return float(epoch + 1) / warmup
        progress = (epoch - warmup) / max(epochs - warmup, 1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    best_val = float("inf")
    best_state: dict | None = None
    no_improve = 0

    for epoch in range(epochs):
        model.train()
        for u, timestamps, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            out = model(u, timestamps)
            loss = (out["predictions"] - y).pow(2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        val_mse = 0.0
        count = 0
        with torch.no_grad():
            for u, timestamps, y in val_loader:
                out = model(u, timestamps)
                val_mse += float((out["predictions"] - y).pow(2).mean())
                count += 1
        val_mse /= max(count, 1)

        if val_mse < best_val - 1e-6:
            best_val = val_mse
            no_improve = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)


@torch.no_grad()
def eval_baseline(model: nn.Module, loader: DataLoader) -> dict[str, float]:
    model.eval()
    total_mse = total_mae = 0.0
    count = 0
    for u, timestamps, y in loader:
        out = model(u, timestamps)
        pred = out["predictions"]
        total_mse += float((pred - y).pow(2).mean())
        total_mae += float((pred - y).abs().mean())
        count += 1
    denom = max(count, 1)
    return {"mse": total_mse / denom, "mae": total_mae / denom, "substrate_motion": 0.0}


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
) -> list[dict]:
    torch.manual_seed(seed)
    dataset = build_dataset(task, smoke, seed)
    train_loader, val_loader, test_loader = split_loaders(dataset, batch_size, seed)

    input_dim = dataset[0][0].shape[-1]
    output_dim = dataset[0][2].shape[-1]

    rows: list[dict] = []

    # ── SCD ──────────────────────────────────────
    t0 = time.time()
    scd = make_scd(input_dim, output_dim, smoke)
    trainer = Trainer(
        scd,
        lr=lr,
        grad_clip=1.0,
        weight_decay=1e-4,
        patience=patience,
        scheduler="cosine",
        warmup_epochs=5,
    )
    history = trainer.fit(train_loader, val_loader, epochs=epochs)
    test_metrics = trainer.evaluate(test_loader)
    val_metrics = trainer.evaluate(val_loader)
    elapsed = time.time() - t0
    if verbose:
        best_epoch = min(history, key=lambda r: r.get("val_mse", r["train_loss"]))
        print(
            f"  SCD  task={task} seed={seed}  "
            f"val_mse={val_metrics['mse']:.5f}  test_mse={test_metrics['mse']:.5f}  "
            f"M_θ={test_metrics['substrate_motion']:.5f}  "
            f"epochs={int(best_epoch['epoch'])+1}/{epochs}  t={elapsed:.0f}s"
        )
    for split, m in [("val", val_metrics), ("test", test_metrics)]:
        rows.append({"dataset": task, "split": split, "model": "SCD", "seed": seed, **m})

    # ── Baselines ────────────────────────────────
    baselines = make_baselines(input_dim, output_dim, smoke)
    for name, model in baselines.items():
        t0 = time.time()
        train_baseline(model, train_loader, val_loader, epochs=epochs, lr=lr, patience=patience)
        b_val = eval_baseline(model, val_loader)
        b_test = eval_baseline(model, test_loader)
        elapsed = time.time() - t0
        if verbose:
            print(
                f"  {name:<16} task={task} seed={seed}  "
                f"val_mse={b_val['mse']:.5f}  test_mse={b_test['mse']:.5f}  t={elapsed:.0f}s"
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
    models_order = ["SCD", "VanillaRNN", "NeuralODE", "NeuralCDE", "Reservoir", "PlasticNetwork", "EvolveGCN"]
    baselines_order = [m for m in models_order if m != "SCD"]
    display_names = {
        "SCD": r"\textbf{SCD (ours)}",
        "VanillaRNN": "GRU",
        "NeuralODE": "Neural ODE",
        "NeuralCDE": "Neural CDE",
        "Reservoir": "Reservoir",
        "PlasticNetwork": "Plastic Net",
        "EvolveGCN": "EvolveGCN",
    }
    task_display = {
        "delayed_copy": "Delayed Copy",
        "delayed_sum": "Delayed Sum",
        "regime_switch": "Regime Switch",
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
    parser.add_argument("--tasks", nargs="+", default=["delayed_copy", "delayed_sum", "regime_switch"])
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
    all_rows: list[dict] = []

    for task in args.tasks:
        if verbose:
            print(f"\n{'─'*60}\nTask: {task}\n{'─'*60}")
        for seed in range(args.seeds):
            rows = run_one(
                task=task,
                seed=seed,
                epochs=args.epochs,
                smoke=args.smoke,
                batch_size=args.batch_size,
                lr=args.lr,
                patience=args.patience,
                verbose=verbose,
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
    baselines_list = ["VanillaRNN", "NeuralODE", "NeuralCDE", "Reservoir", "PlasticNetwork", "EvolveGCN"]

    # Statistical significance tests.
    sig = compute_significance(all_rows, args.tasks, baselines_list)
    print_significance_table(sig, args.tasks, baselines_list)

    # Print summary table to stdout.
    print("\n── Test MSE (mean ± std) ──────────────────────────────────")
    header = f"{'Model':<18}" + "".join(f"{t:<22}" for t in args.tasks)
    print(header)
    models_order = ["SCD", "VanillaRNN", "NeuralODE", "NeuralCDE", "Reservoir", "PlasticNetwork", "EvolveGCN"]
    for model in models_order:
        row_str = f"{model:<18}"
        for task in args.tasks:
            key = (task, "test", model)
            if key in agg:
                stars = sig.get((task, model), (1.0, ""))[1] if model != "SCD" else ""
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
