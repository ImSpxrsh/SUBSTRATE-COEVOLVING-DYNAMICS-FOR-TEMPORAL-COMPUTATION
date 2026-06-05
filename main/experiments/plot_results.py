"""Generate basic plots from benchmark CSV files."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def numeric(row: dict[str, str], key: str) -> float | None:
    value = row.get(key, "")
    if value == "":
        return None
    return float(value)


def bar_metric(rows: list[dict[str, str]], metric: str, output: Path, split: str) -> None:
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/substrate_coevolve_mpl")
    import matplotlib.pyplot as plt

    selected = [row for row in rows if row.get("split") == split and numeric(row, metric) is not None]
    labels = [row["model"] for row in selected]
    values = [float(row[metric]) for row in selected]
    fig, ax = plt.subplots(figsize=(max(7, len(labels) * 0.7), 4))
    ax.bar(labels, values)
    ax.set_ylabel(metric)
    ax.set_title(f"{metric} on {split} split")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--metric", default="mse")
    parser.add_argument("--split", default="test")
    parser.add_argument("--output", type=Path, default=Path("outputs/plots/metric.png"))
    args = parser.parse_args()
    bar_metric(read_rows(args.input), args.metric, args.output, args.split)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
