"""CSV time-series loader for user-provided datasets."""

from __future__ import annotations

import csv
from pathlib import Path

import torch

from .synthetic import TensorSequenceDataset, sliding_window_sequences


def load_csv_sequences(
    path: str | Path,
    seq_len: int,
    input_cols: list[str],
    target_cols: list[str],
    stride: int = 1,
) -> TensorSequenceDataset:
    """Load numeric CSV rows into sliding-window sequence samples."""
    path = Path(path)
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        headers = reader.fieldnames
        assert headers is not None, "CSV must include a header row"
        for col in input_cols + target_cols:
            assert col in headers, f"Column {col} not found in CSV headers {headers}"
        rows = []
        for row in reader:
            rows.append([float(row[col]) for col in headers])
    assert rows, f"No rows found in {path}"
    values = torch.tensor(rows, dtype=torch.float32)  # (T_total,d_total)
    input_idx = [headers.index(col) for col in input_cols]
    target_idx = [headers.index(col) for col in target_cols]
    return sliding_window_sequences(values, seq_len, input_idx, target_idx, stride=stride)
