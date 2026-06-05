"""Train/evaluate SCD, ablations, and baselines and write a CSV table."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from src.training.trainer import CompatModel, Trainer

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
from src.data import (
    ETTDataset,
    JapaneseVowelsDataset,
    LorenzForecastDataset,
    LorenzMultistepDataset,
    METRLADataset,
    PEMSBAYDataset,
    PathfinderDataset,
    PhysioNet2012Dataset,
    TSFForecastDataset,
    load_csv_sequences,
    load_npz_sequences,
    load_uea_dataset,
)
from src.data.synthetic import (
    DelayedCopyDataset,
    DelayedSumDataset,
    IrregularDelayedCopyDataset,
    RegimeSwitchDataset,
)
from src.evaluation.ablations import (
    FixedLearnedSubstrateModel,
    FrozenFeedbackWrapper,
    FrozenSubstrateWrapper,
    NoDiffusionWrapper,
    NoNonlocalInteractionWrapper,
    NoProjectionWrapper,
    NoStructuredCorrectionWrapper,
    RandomSubstrateUpdateWrapper,
)
from src.evaluation.metrics import (
    balanced_binary_accuracy,
    binary_accuracy,
    binary_auprc,
    binary_auroc,
    binary_f1,
    mae,
    mape,
    mse,
    multiclass_accuracy,
    r2_score,
    rmse,
)
from src.model.scd_model import SCDConfig, SCDModel
from src.training.losses import prediction_loss, total_loss
from src.utils.math_utils import substrate_motion
from src.utils.checkpointing import save_checkpoint


def _forward(
    model: nn.Module,
    u: torch.Tensor,
    timestamps: torch.Tensor,
    y: torch.Tensor | None = None,
    return_trajectories: bool | None = None,
) -> dict:
    if return_trajectories is not None:
        try:
            return model(u, timestamps, y, return_trajectories=return_trajectories)
        except TypeError:
            pass
    try:
        return model(u, timestamps, y)
    except TypeError:
        return model(u, timestamps)



def _limit_dataset(dataset: Dataset, limit: int | None) -> Dataset:
    if limit is None or limit >= len(dataset):
        return dataset
    return Subset(dataset, list(range(limit)))


def _parse_columns(value: str | None, flag: str) -> list[str]:
    if value is None:
        raise ValueError(f"{flag} is required for this dataset")
    cols = [part.strip() for part in value.split(",") if part.strip()]
    if not cols:
        raise ValueError(f"{flag} must contain at least one column")
    return cols


def _infer_task_from_dataset(dataset: Dataset) -> str:
    _, _, y = dataset[0]
    if y.shape[-1] > 1:
        is_binary_matrix = bool(((y == 0.0) | (y == 1.0)).all())
        row_sums_one = bool(torch.allclose(y.sum(dim=-1), torch.ones_like(y[..., 0])))
        if is_binary_matrix and row_sums_one:
            return "multiclass"
    return "regression"


def build_dataset(args: argparse.Namespace) -> tuple[Dataset, str]:
    """Return dataset and task type: regression, binary, or multiclass."""
    if args.dataset == "synthetic":
        kwargs = {
            "num_samples": 32 if args.smoke else args.num_samples,
            "seq_len": 12 if args.smoke else args.seq_len,
            "input_dim": args.input_dim,
        }
        if args.synthetic_task == "delayed_copy":
            dataset = DelayedCopyDataset(**kwargs)
        elif args.synthetic_task == "delayed_sum":
            dataset = DelayedSumDataset(**kwargs)
        elif args.synthetic_task == "regime_switch":
            dataset = RegimeSwitchDataset(**kwargs)
        elif args.synthetic_task == "irregular_delayed_copy":
            dataset = IrregularDelayedCopyDataset(**kwargs)
        else:
            raise ValueError(f"Unknown synthetic task {args.synthetic_task}")
        return dataset, "regression"

    if args.dataset == "physionet2012":
        assert args.root is not None, "--root is required for physionet2012"
        dataset = PhysioNet2012Dataset(args.root, split=args.split)
        return _limit_dataset(dataset, 64 if args.smoke else args.limit), "binary"

    if args.dataset == "metr-la":
        assert args.data is not None, "--data is required for metr-la"
        dataset = METRLADataset(args.data, history_len=args.history_len, horizon=args.horizon)
        return _limit_dataset(dataset, 64 if args.smoke else args.limit), "regression"

    if args.dataset == "pems-bay":
        assert args.data is not None, "--data is required for pems-bay"
        dataset = PEMSBAYDataset(args.data, history_len=args.history_len, horizon=args.horizon)
        return _limit_dataset(dataset, 64 if args.smoke else args.limit), "regression"

    if args.dataset == "pathfinder":
        assert args.root is not None, "--root is required for pathfinder"
        dataset = PathfinderDataset(args.root, manifest=args.manifest, num_classes=args.num_classes)
        return _limit_dataset(dataset, 32 if args.smoke else args.limit), "multiclass"

    if args.dataset == "lorenz":
        dataset = LorenzForecastDataset(
            num_samples=64 if args.smoke else args.num_samples,
            seq_len=20 if args.smoke else args.seq_len,
            seed=args.seed,
        )
        return dataset, "regression"

    if args.dataset == "lorenz-multistep":
        dataset = LorenzMultistepDataset(
            num_samples=64 if args.smoke else args.num_samples,
            history_len=20 if args.smoke else args.seq_len,
            horizon=3 if args.smoke else args.horizon,
            seed=args.seed,
        )
        return dataset, "regression"

    if args.dataset == "csv":
        assert args.data is not None, "--data is required for csv"
        dataset = load_csv_sequences(
            args.data,
            seq_len=12 if args.smoke else args.seq_len,
            input_cols=_parse_columns(args.input_cols, "--input-cols"),
            target_cols=_parse_columns(args.target_cols, "--target-cols"),
            stride=args.stride,
            horizon=0 if args.forecast_horizon is None else args.forecast_horizon,
            time_col=args.time_col,
            group_col=args.group_col,
            normalize=not args.no_normalize,
        )
        return _limit_dataset(dataset, 64 if args.smoke else args.limit), "regression"

    if args.dataset == "npz":
        assert args.data is not None, "--data is required for npz"
        dataset = load_npz_sequences(
            args.data,
            split=args.npz_split,
            input_key=args.npz_input_key,
            target_key=args.npz_target_key,
            timestamps_key=args.npz_timestamps_key,
            normalize=not args.no_normalize,
        )
        dataset = _limit_dataset(dataset, 64 if args.smoke else args.limit)
        return dataset, _infer_task_from_dataset(dataset)

    if args.dataset == "tsf":
        assert args.data is not None, "--data is required for tsf"
        dataset = TSFForecastDataset(
            args.data,
            seq_len=12 if args.smoke else args.seq_len,
            horizon=args.forecast_horizon,
            stride=args.stride,
            normalize=not args.no_normalize,
            max_series=8 if args.smoke else args.max_series,
        )
        return _limit_dataset(dataset, 64 if args.smoke else args.limit), "regression"

    if args.dataset in ("ett-h1", "ett-h2", "ett-m1", "ett-m2"):
        assert args.data is not None, "--data is required for ETT datasets"
        dataset = ETTDataset(
            args.data,
            seq_len=12 if args.smoke else args.seq_len,
            horizon=1,
            target_only=False,
            stride=args.stride,
        )
        return _limit_dataset(dataset, 64 if args.smoke else args.limit), "regression"

    if args.dataset == "japanese-vowels":
        assert args.root is not None, "--root is required for japanese-vowels"
        split = "train" if args.smoke else "all"
        dataset = JapaneseVowelsDataset(args.root, split=split)
        return _limit_dataset(dataset, 32 if args.smoke else args.limit), "multiclass"

    if args.dataset == "uea":
        assert args.root is not None, "--root is required for uea"
        assert args.uea_name is not None, "--uea-name is required for uea"
        dataset = load_uea_dataset(args.root, args.uea_name, split="all")
        return _limit_dataset(dataset, 32 if args.smoke else args.limit), "multiclass"

    raise ValueError(f"Unknown dataset {args.dataset}")


def split_indices(n: int, seed: int, split_path: Path | None) -> dict[str, list[int]]:
    if split_path is not None and split_path.exists():
        payload = json.loads(split_path.read_text())
        splits = {name: [int(i) for i in indices] for name, indices in payload.items()}
        required = {"train", "val", "test"}
        all_indices = [idx for indices in splits.values() for idx in indices]
        if required.issubset(splits) and all(0 <= idx < n for idx in all_indices):
            return splits
    indices = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    if n < 5:
        splits = {"train": indices, "val": indices, "test": indices}
    else:
        test_size = max(1, n // 5)
        val_size = max(1, n // 5)
        splits = {
            "test": indices[:test_size],
            "val": indices[test_size : test_size + val_size],
            "train": indices[test_size + val_size :],
        }
    if split_path is not None:
        split_path.parent.mkdir(parents=True, exist_ok=True)
        split_path.write_text(json.dumps(splits, indent=2) + "\n")
    return splits


def split_loaders(
    dataset: Dataset,
    batch_size: int,
    seed: int,
    split_path: Path | None,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    splits = split_indices(len(dataset), seed, split_path)
    train_set = Subset(dataset, splits["train"])
    val_set = Subset(dataset, splits["val"])
    test_set = Subset(dataset, splits["test"])
    # pin_memory only helps CUDA; skip for CPU/MPS to avoid overhead.
    pin = torch.cuda.is_available()
    loader_kwargs = {
        "pin_memory": pin,
        "num_workers": num_workers,
        "persistent_workers": num_workers > 0,
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = 2
    return (
        DataLoader(train_set, batch_size=batch_size, shuffle=True, **loader_kwargs),
        DataLoader(val_set, batch_size=batch_size, shuffle=False, **loader_kwargs),
        DataLoader(test_set, batch_size=batch_size, shuffle=False, **loader_kwargs),
    )


def infer_shapes(dataset: Dataset) -> tuple[int, int]:
    u, _, y = dataset[0]
    return int(u.shape[-1]), int(y.shape[-1])


def build_scd(input_dim: int, output_dim: int, args: argparse.Namespace) -> SCDModel:
    config = SCDConfig(
        input_dim=input_dim,
        output_dim=output_dim,
        num_nodes=args.num_nodes,
        state_dim=args.state_dim,
        hidden_dim=args.hidden_dim,
        window_size=min(args.window_size, args.seq_len),
        projection_mode=args.projection_mode,
        substrate_init_mode=args.substrate_init_mode,
        low_rank_r=min(args.low_rank_r, args.num_nodes),
        readout_mode=args.readout_mode,
        use_continuous_time=args.continuous_time,
        use_gradient_checkpointing=not args.no_gradient_checkpointing,
        update_mode=args.update_mode,
        factored_rank=args.factored_rank,
    )
    return SCDModel(config)


def build_baselines(input_dim: int, output_dim: int, args: argparse.Namespace) -> dict[str, nn.Module]:
    h = args.hidden_dim
    n_heads = 4 if h >= 64 else 2
    max_len = max(args.seq_len, args.history_len, 512)
    patch_len = max(4, min(16, max_len // 4))
    patch_stride = max(1, patch_len // 2)
    return {
        "VanillaRNN":  VanillaRNNBaseline(input_dim, output_dim, hidden_dim=h),
        "LSTM":        LSTMBaseline(input_dim, output_dim, hidden_dim=h),
        "NLinear":     NLinearBaseline(input_dim, output_dim, max_len=max_len),
        "DLinear":     DLinearBaseline(input_dim, output_dim, max_len=max_len, moving_avg=min(25, max(3, patch_len))),
        "Transformer": CausalTransformerBaseline(input_dim, output_dim, hidden_dim=max(h, 32),
                           num_heads=n_heads, num_layers=2),
        "PatchTST":    PatchTSTBaseline(
            input_dim, output_dim, hidden_dim=max(h, 32),
            patch_len=patch_len, stride=patch_stride,
            num_heads=n_heads, num_layers=2,
        ),
        "Informer":    InformerBaseline(input_dim, output_dim, hidden_dim=max(h, 32),
                           num_heads=n_heads, num_layers=2),
        "TimesNet":    TimesNetBaseline(input_dim, output_dim, hidden_dim=max(h, 32), num_blocks=2),
        "TCN":         TemporalConvNetBaseline(input_dim, output_dim, hidden_dim=h, num_layers=5),
        "S4D":         S4DBaseline(input_dim, output_dim, hidden_dim=h, num_layers=4),
        "GatedSSM":    GatedSSMBaseline(input_dim, output_dim, hidden_dim=h, num_layers=2),
        "LTC":         LTCBaseline(input_dim, output_dim, hidden_dim=h),
        "NeuralODE":   NeuralODEBaseline(input_dim, output_dim, hidden_dim=h),
        "NeuralCDE":   NeuralCDEBaseline(input_dim, output_dim, hidden_dim=h),
        "Reservoir":   ReservoirBaseline(input_dim, output_dim, hidden_dim=h),
        "PlasticNetwork": PlasticNetworkBaseline(input_dim, output_dim, hidden_dim=h),
        "EvolveGCN":   EvolveGCNBaseline(
            input_dim, output_dim,
            num_nodes=min(args.num_nodes, max(2, input_dim)),
            hidden_dim=h,
        ),
    }


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    task: str,
    epochs: int,
    lr: float,
    weight_decay: float,
    grad_clip: float,
    device: torch.device,
    use_regularizers: bool,
    val_loader: DataLoader | None = None,
    model_name: str = "",
    patience: int = 15,
) -> tuple[float, list[dict]]:
    """Train using the Trainer (early stopping, cosine LR, mixed precision).

    Returns (final_train_loss, epoch_history).
    """
    train_model_obj = model if isinstance(model, SCDModel) else CompatModel(model)
    trainer = Trainer(
        train_model_obj,
        lr=lr,
        grad_clip=grad_clip,
        weight_decay=weight_decay,
        device=device,
        task=task,
        patience=patience,
        scheduler="cosine",
        warmup_epochs=min(5, epochs // 4),
        mixed_precision=True,
    )

    try:
        from rich.console import Console as _C
        _C(width=None).print(
            f"  [dim]▶[/dim] Training [bold cyan]{model_name or 'model'}[/bold cyan] "
            f"[dim]({epochs} epochs, patience={patience})[/dim]"
        )
    except ImportError:
        print(f"  Training {model_name or 'model'} ({epochs} epochs)...")

    history = trainer.fit(train_loader, val_loader, epochs=epochs)
    last_loss = history[-1]["train_loss"] if history else 0.0
    return last_loss, history


@torch.no_grad()
def evaluate_model(model: nn.Module, loader: DataLoader, task: str, device: torch.device) -> dict[str, float]:
    model.to(device)
    model.eval()
    accum: dict[str, float] = {}
    counts: dict[str, int] = {}
    is_scd = isinstance(model, SCDModel)
    for u, timestamps, y in loader:
        u = u.to(device)
        timestamps = timestamps.to(device)
        y = y.to(device)
        batch_size = u.shape[0]
        # Use streaming eval for SCD to avoid buffering the full (B,T,n,n) substrate.
        if is_scd:
            output = model(u, timestamps, return_trajectories=False)
        else:
            output = _forward(model, u, timestamps, y, return_trajectories=False)
        predictions = output["predictions"]
        metrics = {
            "mse": mse(predictions, y),
            "mae": mae(predictions, y),
            "rmse": rmse(predictions, y),
            "mape": mape(predictions, y),
            "r2": r2_score(predictions, y),
        }
        if task == "binary":
            metrics["accuracy"] = binary_accuracy(predictions, y)
            metrics["balanced_accuracy"] = balanced_binary_accuracy(predictions, y)
            metrics["auroc"] = binary_auroc(predictions, y)
            metrics["auprc"] = binary_auprc(predictions, y)
            metrics["f1"] = binary_f1(predictions, y)
        elif task == "multiclass":
            metrics["accuracy"] = multiclass_accuracy(predictions, y)
        # substrate_motion returned as scalar when streaming, or computed from traj.
        if "substrate_motion_scalar" in output:
            metrics["substrate_motion"] = output["substrate_motion_scalar"]
        elif "substrates" in output:
            metrics["substrate_motion"] = substrate_motion(output["substrates"])
        for name, value in metrics.items():
            v = value if isinstance(value, torch.Tensor) else torch.tensor(value)
            if torch.isfinite(v):
                accum[name] = accum.get(name, 0.0) + float(v.detach()) * batch_size
                counts[name] = counts.get(name, 0) + batch_size
    return {name: value / max(counts[name], 1) for name, value in accum.items()}


@lru_cache(maxsize=1)
def git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT.parent,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except Exception:
        return "unknown"


def row_for(args: argparse.Namespace, split: str, task: str, model_name: str, train_loss: float | None, metrics: dict[str, float], elapsed: float) -> dict:
    row = {
        "dataset": args.dataset,
        "split": split,
        "task": task,
        "model": model_name,
        "seed": str(args.seed),
        "epochs": str(args.epochs),
        "batch_size": str(args.batch_size),
        "lr": f"{args.lr:.8g}",
        "num_nodes": str(args.num_nodes),
        "state_dim": str(args.state_dim),
        "hidden_dim": str(args.hidden_dim),
        "git_commit": git_commit(),
        "train_loss": "" if train_loss is None else f"{train_loss:.8f}",
        "seconds": f"{elapsed:.3f}",
    }
    for metric in [
        "mse",
        "mae",
        "rmse",
        "mape",
        "r2",
        "accuracy",
        "balanced_accuracy",
        "auroc",
        "auprc",
        "f1",
        "substrate_motion",
    ]:
        row[metric] = "" if metric not in metrics else f"{metrics[metric]:.8f}"
    return row


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "dataset",
        "split",
        "task",
        "model",
        "seed",
        "epochs",
        "batch_size",
        "lr",
        "num_nodes",
        "state_dim",
        "hidden_dim",
        "git_commit",
        "train_loss",
        "mse",
        "mae",
        "rmse",
        "mape",
        "r2",
        "accuracy",
        "balanced_accuracy",
        "auroc",
        "auprc",
        "f1",
        "substrate_motion",
        "seconds",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_model_artifact(
    model: nn.Module,
    args: argparse.Namespace,
    model_name: str,
    task: str,
    metrics: dict[str, float],
    history: list[dict],
) -> Path:
    ckpt_dir = args.output.parent / f"{args.output.stem}_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    safe_name = "".join(ch.lower() if ch.isalnum() else "_" for ch in model_name).strip("_")
    path = ckpt_dir / f"{safe_name}_seed{args.seed}.pt"
    save_checkpoint(
        path,
        {
            "model": model_name,
            "task": task,
            "state_dict": model.state_dict(),
            "metrics": metrics,
            "history": history,
            "config": vars(args),
        },
    )
    return path


@torch.no_grad()
def _save_substrate_snapshots(
    model: SCDModel,
    loader: DataLoader,
    device: torch.device,
    csv_path: Path,
) -> None:
    """Run one batch through SCD with full trajectories and save Θ snapshots."""
    model.eval()
    try:
        u, timestamps, y = next(iter(loader))
        u = u[:1].to(device)
        timestamps = timestamps[:1].to(device)
        out = model(u, timestamps, return_trajectories=True)
        if "substrates" not in out:
            return
        # Take the first sample: (T, n, n)
        substrates = out["substrates"][0].cpu().float().numpy()
        snap_path = csv_path.with_suffix(".substrates.npz")
        import numpy as np
        np.savez_compressed(str(snap_path), substrates=substrates)
    except Exception:
        pass  # Never break the main run over a diagnostic save.


def _print_rich_summary(rows: list[dict], dataset: str, device: torch.device) -> None:
    try:
        from rich.console import Console
        from rich.table import Table
        from rich import box
        from rich.text import Text
    except ImportError:
        for row in rows:
            print(f"{row['model']:20s} split={row['split']:5s} mse={row['mse']:10s} mae={row['mae']:10s} motion={row['substrate_motion']}")
        return

    console = Console(width=None)
    console.print()

    for split in ("test", "val"):
        split_rows = [r for r in rows if r["split"] == split]
        if not split_rows:
            continue

        table = Table(
            title=f"[bold cyan]{dataset.upper()} — {split.upper()} SPLIT[/bold cyan]",
            box=box.ROUNDED,
            show_lines=True,
            header_style="bold white on dark_blue",
            title_style="bold",
        )

        table.add_column("Model", style="bold", min_width=18)
        table.add_column("MSE ↓", justify="right", min_width=9)
        table.add_column("MAE ↓", justify="right", min_width=9)
        table.add_column("RMSE ↓", justify="right", min_width=9)

        task = split_rows[0].get("task", "")
        if task == "binary":
            table.add_column("AUROC ↑", justify="right", min_width=9)
            table.add_column("F1 ↑", justify="right", min_width=9)
        elif task == "multiclass":
            table.add_column("Acc ↑", justify="right", min_width=9)

        table.add_column("M_Θ (motion)", justify="right", min_width=13)
        table.add_column("Time (s)", justify="right", min_width=10)

        # Find best MSE to highlight
        mse_vals = [float(r["mse"]) for r in split_rows if r["mse"]]
        best_mse = min(mse_vals) if mse_vals else None

        for row in split_rows:
            mse_val = row["mse"]
            model_name = row["model"]

            # Colour the model name
            if model_name == "SCD":
                name_text = Text(model_name, style="bold green")
            elif model_name in ("FrozenSubstrate", "FrozenFeedback", "NoProjection"):
                name_text = Text(model_name, style="yellow")
            else:
                name_text = Text(model_name, style="white")

            # Highlight best MSE in green
            if mse_val and best_mse is not None and abs(float(mse_val) - best_mse) < 1e-8:
                mse_text = Text(f"{float(mse_val):.4f}", style="bold green")
            else:
                mse_text = Text(mse_val if mse_val else "—")

            motion = row.get("substrate_motion", "")
            motion_text = Text(f"{float(motion):.5f}" if motion else "—",
                               style="cyan" if motion and float(motion) > 0.001 else "dim")

            cols = [
                name_text,
                mse_text,
                Text(f"{float(row['mae']):.4f}" if row['mae'] else "—"),
                Text(f"{float(row['rmse']):.4f}" if row['rmse'] else "—"),
            ]
            if task == "binary":
                cols.append(Text(f"{float(row['auroc']):.4f}" if row['auroc'] else "—"))
                cols.append(Text(f"{float(row['f1']):.4f}" if row['f1'] else "—"))
            elif task == "multiclass":
                cols.append(Text(f"{float(row['accuracy']):.4f}" if row['accuracy'] else "—"))
            cols.append(motion_text)
            cols.append(Text(f"{float(row['seconds']):.1f}" if row['seconds'] else "—"))

            table.add_row(*cols)

        console.print(table)

    # Substrate motion legend
    console.print(
        "  [cyan]■[/cyan] M_Θ > 0.001 = substrate is actively co-evolving  "
        "[dim]■[/dim] M_Θ ≈ 0 = frozen/static\n"
        f"  Device: [bold]{device}[/bold]"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=[
            "synthetic", "physionet2012", "metr-la", "pems-bay", "pathfinder",
            "lorenz", "lorenz-multistep",
            "csv", "npz", "tsf",
            "ett-h1", "ett-h2", "ett-m1", "ett-m2",
            "japanese-vowels", "uea",
        ],
        default="synthetic",
    )
    parser.add_argument("--synthetic-task", choices=["delayed_copy", "delayed_sum", "regime_switch", "irregular_delayed_copy"], default="delayed_copy")
    parser.add_argument("--root", default=None)
    parser.add_argument("--data", default=None)
    parser.add_argument("--input-cols", default=None, help="Comma-separated input columns for --dataset csv")
    parser.add_argument("--target-cols", default=None, help="Comma-separated target columns for --dataset csv")
    parser.add_argument("--time-col", default=None, help="Optional timestamp column for --dataset csv")
    parser.add_argument("--group-col", default=None, help="Optional series/group id column for --dataset csv")
    parser.add_argument("--forecast-horizon", type=int, default=None, help="Forecast shift for csv/tsf datasets")
    parser.add_argument("--npz-split", choices=["train", "test", "all"], default="all")
    parser.add_argument("--npz-input-key", default=None)
    parser.add_argument("--npz-target-key", default=None)
    parser.add_argument("--npz-timestamps-key", default=None)
    parser.add_argument("--max-series", type=int, default=None, help="Limit number of series loaded from TSF")
    parser.add_argument("--no-normalize", action="store_true", help="Disable generic csv/npz/tsf normalization")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--split", default="a")
    parser.add_argument("--num-classes", type=int, default=2)
    parser.add_argument("--history-len", type=int, default=12)
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--num-samples", type=int, default=128)
    parser.add_argument("--seq-len", type=int, default=40)
    parser.add_argument("--input-dim", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--num-nodes", type=int, default=8)
    parser.add_argument("--state-dim", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--window-size", type=int, default=5)
    parser.add_argument("--low-rank-r", type=int, default=4)
    parser.add_argument("--factored-rank", type=int, default=8)
    parser.add_argument("--projection-mode", choices=["symmetric", "spd", "normalized", "sparse_topk", "none"], default="symmetric")
    parser.add_argument("--update-mode", choices=["attention", "hebbian", "combined"], default="attention")
    parser.add_argument("--readout-mode", choices=["state", "state_and_substrate"], default="state_and_substrate")
    parser.add_argument("--substrate-init-mode", choices=["low_rank", "full"], default="low_rank")
    parser.add_argument("--continuous-time", action="store_true", help="Use torchdiffeq continuous-time SCD if installed")
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--device", default=None, help="Device override; auto-detects MPS/CUDA/CPU if unset")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker processes")
    parser.add_argument("--deterministic", action="store_true", help="Prefer deterministic torch kernels")
    parser.add_argument("--models", default="scd,ablations,baselines")
    parser.add_argument("--output", type=Path, default=Path("outputs/results.csv"))
    parser.add_argument("--save-models", action="store_true", help="Save trained model checkpoints beside the CSV")
    parser.add_argument("--split-file", type=Path, default=None)
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--uea-name", default=None, help="Dataset name for --dataset uea")
    parser.add_argument("--stride", type=int, default=1, help="Sliding window stride for ETT")
    parser.add_argument(
        "--low-memory",
        action="store_true",
        help="Reduce model size and batch size for 16 GB machines",
    )
    args = parser.parse_args()

    if args.low_memory:
        if args.num_nodes > 16:
            args.num_nodes = 16
        if args.state_dim > 16:
            args.state_dim = 16
        if args.hidden_dim > 32:
            args.hidden_dim = 32
        if args.batch_size > 4:
            args.batch_size = 4

    torch.manual_seed(args.seed)
    if args.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    # Auto-detect device: prefer MPS on Apple Silicon, then CUDA, then CPU.
    if args.device is not None:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    dataset, task = build_dataset(args)
    split_path = args.split_file
    if split_path is None:
        split_path = Path("outputs/splits") / f"{args.dataset}_{args.synthetic_task}_seed{args.seed}.json"
    train_loader, val_loader, test_loader = split_loaders(
        dataset, args.batch_size, args.seed, split_path, num_workers=args.num_workers
    )
    input_dim, output_dim = infer_shapes(dataset)
    selected = {part.strip().lower() for part in args.models.split(",") if part.strip()}
    if "all" in selected:
        selected.update({"scd", "ablations", "baselines"})
    rows: list[dict] = []
    all_history: dict[str, list[dict]] = {}
    saved_models: list[Path] = []
    extra_param_counts: dict[str, int] = {}

    trained_scd: SCDModel | None = None
    if "scd" in selected or "ablations" in selected:
        trained_scd = build_scd(input_dim, output_dim, args)
        start = time.perf_counter()
        train_loss, history = train_model(
            trained_scd, train_loader, task, args.epochs,
            args.lr, args.weight_decay, args.grad_clip, device,
            use_regularizers=True, val_loader=val_loader, model_name="SCD",
            patience=args.patience,
        )
        all_history["SCD"] = history
        metrics = evaluate_model(trained_scd, val_loader, task, device)
        test_metrics = evaluate_model(trained_scd, test_loader, task, device)
        elapsed = time.perf_counter() - start
        rows.append(row_for(args, "val", task, "SCD", train_loss, metrics, elapsed))
        rows.append(row_for(args, "test", task, "SCD", train_loss, test_metrics, elapsed))
        if args.save_models:
            saved_models.append(save_model_artifact(trained_scd, args, "SCD", task, test_metrics, history))

    if "ablations" in selected:
        assert trained_scd is not None
        for name, model in {
            "FrozenSubstrate": FrozenSubstrateWrapper(trained_scd),
            "FrozenFeedback": FrozenFeedbackWrapper(trained_scd),
            "NoProjection": NoProjectionWrapper(trained_scd),
            "NoDiffusion": NoDiffusionWrapper(trained_scd),
            "NoNonlocal": NoNonlocalInteractionWrapper(trained_scd),
            "NoStructuredCorrection": NoStructuredCorrectionWrapper(trained_scd),
            "RandomSubstrateUpdate": RandomSubstrateUpdateWrapper(trained_scd),
        }.items():
            start = time.perf_counter()
            metrics = evaluate_model(model, val_loader, task, device)
            test_metrics = evaluate_model(model, test_loader, task, device)
            elapsed = time.perf_counter() - start
            rows.append(row_for(args, "val", task, name, None, metrics, elapsed))
            rows.append(row_for(args, "test", task, name, None, test_metrics, elapsed))

        fixed_model = FixedLearnedSubstrateModel(build_scd(input_dim, output_dim, args))
        start = time.perf_counter()
        train_loss, history = train_model(
            fixed_model, train_loader, task, args.epochs,
            args.lr, args.weight_decay, args.grad_clip, device,
            use_regularizers=True, val_loader=val_loader,
            model_name="FixedLearnedSubstrate", patience=args.patience,
        )
        all_history["FixedLearnedSubstrate"] = history
        metrics = evaluate_model(fixed_model, val_loader, task, device)
        test_metrics = evaluate_model(fixed_model, test_loader, task, device)
        elapsed = time.perf_counter() - start
        rows.append(row_for(args, "val", task, "FixedLearnedSubstrate", train_loss, metrics, elapsed))
        rows.append(row_for(args, "test", task, "FixedLearnedSubstrate", train_loss, test_metrics, elapsed))
        extra_param_counts["FixedLearnedSubstrate"] = sum(p.numel() for p in fixed_model.parameters())
        if args.save_models:
            saved_models.append(save_model_artifact(fixed_model, args, "FixedLearnedSubstrate", task, test_metrics, history))

    baseline_catalog = build_baselines(input_dim, output_dim, args)
    valid_selectors = {"all", "scd", "ablations", "baselines"} | {
        name.lower() for name in baseline_catalog
    }
    unknown_models = selected - valid_selectors
    if unknown_models:
        raise ValueError(f"Unknown --models entries: {sorted(unknown_models)}")

    selected_baselines = {
        name: model
        for name, model in baseline_catalog.items()
        if "baselines" in selected or name.lower() in selected
    }
    if selected_baselines:
        for name, model in selected_baselines.items():
            start = time.perf_counter()
            train_loss, history = train_model(
                model, train_loader, task, args.epochs,
                args.lr, args.weight_decay, args.grad_clip, device,
                use_regularizers=False, val_loader=val_loader, model_name=name,
                patience=args.patience,
            )
            all_history[name] = history
            metrics = evaluate_model(model, val_loader, task, device)
            test_metrics = evaluate_model(model, test_loader, task, device)
            elapsed = time.perf_counter() - start
            rows.append(row_for(args, "val", task, name, train_loss, metrics, elapsed))
            rows.append(row_for(args, "test", task, name, train_loss, test_metrics, elapsed))
            if args.save_models:
                saved_models.append(save_model_artifact(model, args, name, task, test_metrics, history))

    # Save full config alongside results for reproducibility.
    config_path = args.output.with_suffix(".config.json")
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(vars(args), indent=2, default=str))

    write_rows(args.output, rows)

    # Save training history (loss curves) alongside the CSV.
    history_path = args.output.with_suffix(".history.json")
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(all_history, indent=2))

    # Save substrate snapshots from SCD for heatmap figures.
    if trained_scd is not None:
        _save_substrate_snapshots(trained_scd, test_loader, device, args.output)

    # Save parameter counts for efficiency plot.
    if trained_scd is not None or selected_baselines:
        param_counts: dict[str, int] = {}
        if trained_scd is not None:
            param_counts["SCD"] = sum(p.numel() for p in trained_scd.parameters())
        param_counts.update(extra_param_counts)
        for name, model in baseline_catalog.items():
            param_counts[name] = sum(p.numel() for p in model.parameters())
        params_path = args.output.with_suffix(".params.json")
        params_path.write_text(json.dumps(param_counts, indent=2))

    _print_rich_summary(rows, args.dataset, device)
    print(f"\nWrote {args.output}")
    print(f"Training history → {history_path}")
    if saved_models:
        print("Saved checkpoints:")
        for path in saved_models:
            print(f"  {path}")


if __name__ == "__main__":
    main()
