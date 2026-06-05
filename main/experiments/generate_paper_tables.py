"""Generate simple Markdown tables from experiment CSV files."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def csv_to_markdown(path: Path) -> str:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return ""
    headers = list(rows[0].keys())
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(row[h] for h in headers) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("paper_table.md"))
    args = parser.parse_args()
    table = csv_to_markdown(args.input)
    args.output.write_text(table + "\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
