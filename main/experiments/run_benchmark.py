"""Train/evaluate SCD, ablations, and baselines and write a CSV table."""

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
from torch.utils.data import DataLoader, Dataset, Subset, random_split

from src.baselines import (
    EvolveGCNBaseline,
    NeuralCDEBaseline,
    NeuralODEBaseline,
    PlasticNetworkBaseline,
    ReservoirBaseline,
    VanillaRNNBaseline,
)
from src.data import METRLADataset, PEMSBAYDataset, PathfinderDataset, PhysioNet2012Dataset
from src.data.synthetic import (
    DelayedCopyDataset,
    DelayedSumDataset,
    IrregularDelayedCopyDataset,
    RegimeSwitchDataset,
)
from src.evaluation.ablations import FrozenFeedbackWrapper, FrozenSubstrateWrapper, NoProjectionWrapper
from src.evaluation.metrics import binary_accuracy, binary_auroc, mae, mse, multiclass_accuracy, rmse
from src.model.scd_model import SCDConfig, SCDModel
from src.training.losses import prediction_loss, total_loss
from src.utils.math_utils import substrate_motion


def _forward(model: nn.Module, u: torch.Tensor, timestamps: torch.Tensor, y: torch.Tensor | None = None) -> dict:
    try:
        return model(u, timestamps, y)
    except TypeError:
        return model(u, timestamps)


def _limit_dataset(dataset: Dataset, limit: int | None) -> Dataset:
    if limit is None or limit >= len(dataset):
        return dataset
    return Subset(dataset, list(range(limit)))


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

    raise ValueError(f"Unknown dataset {args.dataset}")


def split_loaders(dataset: Dataset, batch_size: int, seed: int) -> tuple[DataLoader, DataLoader]:
    if len(dataset) < 3:
        return DataLoader(dataset, batch_size=batch_size, shuffle=True), DataLoader(dataset, batch_size=batch_size)
    val_size = max(1, len(dataset) // 5)
    train_size = len(dataset) - val_size
    train_set, val_set = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(seed),
    )
    return (
        DataLoader(train_set, batch_size=batch_size, shuffle=True),
        DataLoader(val_set, batch_size=batch_size, shuffle=False),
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
        low_rank_r=min(args.low_rank_r, args.num_nodes),
        factored_rank=args.factored_rank,
    )
    return SCDModel(config)


def build_baselines(input_dim: int, output_dim: int, args: argparse.Namespace) -> dict[str, nn.Module]:
    return {
        "VanillaRNN": VanillaRNNBaseline(input_dim, output_dim, hidden_dim=args.hidden_dim),
        "NeuralODE": NeuralODEBaseline(input_dim, output_dim, hidden_dim=args.hidden_dim),
        "NeuralCDE": NeuralCDEBaseline(input_dim, output_dim, hidden_dim=args.hidden_dim),
        "Reservoir": ReservoirBaseline(input_dim, output_dim, hidden_dim=args.hidden_dim),
        "PlasticNetwork": PlasticNetworkBaseline(input_dim, output_dim, hidden_dim=args.hidden_dim),
        "EvolveGCN": EvolveGCNBaseline(
            input_dim,
            output_dim,
            num_nodes=min(args.num_nodes, max(2, input_dim)),
            hidden_dim=args.hidden_dim,
        ),
    }


def train_model(
    model: nn.Module,
    loader: DataLoader,
    task: str,
    epochs: int,
    lr: float,
    weight_decay: float,
    grad_clip: float,
    device: torch.device,
    use_regularizers: bool,
) -> float:
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    last_loss = 0.0
    for _ in range(epochs):
        model.train()
        total = 0.0
        count = 0
        for u, timestamps, y in loader:
            u = u.to(device)
            timestamps = timestamps.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            output = _forward(model, u, timestamps, y)
            if use_regularizers and "states" in output and "substrates" in output:
                loss, _ = total_loss(output, y, timestamps=timestamps, task=task)
            else:
                loss = prediction_loss(output["predictions"], y, task=task)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            total += float(loss.detach())
            count += 1
        last_loss = total / max(count, 1)
    return last_loss


@torch.no_grad()
def evaluate_model(model: nn.Module, loader: DataLoader, task: str, device: torch.device) -> dict[str, float]:
    model.to(device)
    model.eval()
    accum: dict[str, float] = {}
    counts: dict[str, int] = {}
    for u, timestamps, y in loader:
        u = u.to(device)
        timestamps = timestamps.to(device)
        y = y.to(device)
        output = _forward(model, u, timestamps, y)
        predictions = output["predictions"]
        metrics = {
            "mse": mse(predictions, y),
            "mae": mae(predictions, y),
            "rmse": rmse(predictions, y),
        }
        if task == "binary":
            metrics["accuracy"] = binary_accuracy(predictions, y)
            metrics["auroc"] = binary_auroc(predictions, y)
        elif task == "multiclass":
            metrics["accuracy"] = multiclass_accuracy(predictions, y)
        if "substrates" in output:
            metrics["substrate_motion"] = substrate_motion(output["substrates"])
        for name, value in metrics.items():
            if torch.isfinite(value):
                accum[name] = accum.get(name, 0.0) + float(value.detach())
                counts[name] = counts.get(name, 0) + 1
    return {name: value / max(counts[name], 1) for name, value in accum.items()}


def row_for(dataset: str, model_name: str, train_loss: float | None, metrics: dict[str, float], elapsed: float) -> dict:
    row = {
        "dataset": dataset,
        "model": model_name,
        "train_loss": "" if train_loss is None else f"{train_loss:.8f}",
        "seconds": f"{elapsed:.3f}",
    }
    for metric in ["mse", "mae", "rmse", "accuracy", "auroc", "substrate_motion"]:
        row[metric] = "" if metric not in metrics else f"{metrics[metric]:.8f}"
    return row


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["dataset", "model", "train_loss", "mse", "mae", "rmse", "accuracy", "auroc", "substrate_motion", "seconds"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["synthetic", "physionet2012", "metr-la", "pems-bay", "pathfinder"], default="synthetic")
    parser.add_argument("--synthetic-task", choices=["delayed_copy", "delayed_sum", "regime_switch", "irregular_delayed_copy"], default="delayed_copy")
    parser.add_argument("--root", default=None)
    parser.add_argument("--data", default=None)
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
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--models", default="scd,ablations,baselines")
    parser.add_argument("--output", type=Path, default=Path("outputs/results.csv"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    dataset, task = build_dataset(args)
    train_loader, val_loader = split_loaders(dataset, args.batch_size, args.seed)
    input_dim, output_dim = infer_shapes(dataset)
    device = torch.device(args.device)
    selected = {part.strip().lower() for part in args.models.split(",") if part.strip()}
    rows: list[dict] = []

    trained_scd: SCDModel | None = None
    if "scd" in selected or "ablations" in selected:
        trained_scd = build_scd(input_dim, output_dim, args)
        start = time.perf_counter()
        train_loss = train_model(
            trained_scd,
            train_loader,
            task,
            args.epochs,
            args.lr,
            args.weight_decay,
            args.grad_clip,
            device,
            use_regularizers=True,
        )
        metrics = evaluate_model(trained_scd, val_loader, task, device)
        elapsed = time.perf_counter() - start
        rows.append(row_for(args.dataset, "SCD", train_loss, metrics, elapsed))

    if "ablations" in selected:
        assert trained_scd is not None
        for name, model in {
            "FrozenSubstrate": FrozenSubstrateWrapper(trained_scd),
            "FrozenFeedback": FrozenFeedbackWrapper(trained_scd),
            "NoProjection": NoProjectionWrapper(trained_scd),
        }.items():
            start = time.perf_counter()
            metrics = evaluate_model(model, val_loader, task, device)
            rows.append(row_for(args.dataset, name, None, metrics, time.perf_counter() - start))

    if "baselines" in selected:
        for name, model in build_baselines(input_dim, output_dim, args).items():
            start = time.perf_counter()
            train_loss = train_model(
                model,
                train_loader,
                task,
                args.epochs,
                args.lr,
                args.weight_decay,
                args.grad_clip,
                device,
                use_regularizers=False,
            )
            metrics = evaluate_model(model, val_loader, task, device)
            rows.append(row_for(args.dataset, name, train_loss, metrics, time.perf_counter() - start))

    write_rows(args.output, rows)
    for row in rows:
        print(
            f"{row['model']} mse={row['mse']} mae={row['mae']} "
            f"acc={row['accuracy']} auroc={row['auroc']} motion={row['substrate_motion']}"
        )
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
