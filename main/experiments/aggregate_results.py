"""Aggregate benchmark CSV files into mean/std tables."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


METRIC_COLUMNS = [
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
]


def read_rows(paths: list[Path]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in paths:
        with path.open(newline="") as handle:
            rows.extend(csv.DictReader(handle))
    return rows


def mean_std(values: list[float]) -> tuple[float, float]:
    mean = sum(values) / len(values)
    if len(values) == 1:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return mean, var**0.5


def aggregate(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    grouped: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row.get("dataset", ""), row.get("split", ""), row.get("model", ""))].append(row)
    output: list[dict[str, str]] = []
    for (dataset, split, model), group in sorted(grouped.items()):
        out = {"dataset": dataset, "split": split, "model": model, "n": str(len(group))}
        for metric in METRIC_COLUMNS:
            values = [float(row[metric]) for row in group if row.get(metric)]
            if values:
                mean, std = mean_std(values)
                out[f"{metric}_mean"] = f"{mean:.8f}"
                out[f"{metric}_std"] = f"{std:.8f}"
                out[f"{metric}_mean_std"] = f"{mean:.4f} ± {std:.4f}"
            else:
                out[f"{metric}_mean"] = ""
                out[f"{metric}_std"] = ""
                out[f"{metric}_mean_std"] = ""
        output.append(out)
    return output


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["dataset", "split", "model", "n"]
    for metric in METRIC_COLUMNS:
        fields.extend([f"{metric}_mean", f"{metric}_std", f"{metric}_mean_std"])
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, rows: list[dict[str, str]], primary_metric: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = ["dataset", "split", "model", "n", primary_metric]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    metric_key = f"{primary_metric}_mean_std"
    for row in rows:
        lines.append(
            "| "
            + " | ".join([row["dataset"], row["split"], row["model"], row["n"], row.get(metric_key, "")])
            + " |"
        )
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/aggregate.csv"))
    parser.add_argument("--markdown", type=Path, default=Path("outputs/aggregate.md"))
    parser.add_argument("--primary-metric", default="mse")
    args = parser.parse_args()
    rows = aggregate(read_rows(args.inputs))
    write_csv(args.output, rows)
    write_markdown(args.markdown, rows, args.primary_metric)
    print(f"Wrote {args.output}")
    print(f"Wrote {args.markdown}")


if __name__ == "__main__":
    main()
