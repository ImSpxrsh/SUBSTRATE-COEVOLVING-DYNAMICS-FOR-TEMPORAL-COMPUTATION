"""CSV time-series loader for user-provided datasets."""

from __future__ import annotations

from pathlib import Path

import torch

from .synthetic import TensorSequenceDataset


def load_csv_sequences(
    path: str | Path,
    seq_len: int,
    input_cols: list[str],
    target_cols: list[str],
    stride: int = 1,
    horizon: int = 0,
    time_col: str | None = None,
    group_col: str | None = None,
    normalize: bool = True,
) -> TensorSequenceDataset:
    """Load numeric CSV rows into sliding-window sequence samples.

    Supports a single long table or multiple independent series distinguished
    by ``group_col``. If ``time_col`` is provided, rows are sorted by
    ``group_col,time_col`` and timestamps are emitted on the observed scale
    (normalised by the median positive step to keep explicit Euler stable).
    ``horizon`` shifts targets forward for forecasting tasks.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")
    assert seq_len >= 2, f"Expected seq_len >= 2, got {seq_len}"
    assert stride >= 1, f"Expected stride >= 1, got {stride}"
    assert horizon >= 0, f"Expected horizon >= 0, got {horizon}"

    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError("pandas is required for CSV datasets: pip install pandas") from exc

    df = pd.read_csv(path)
    required = list(dict.fromkeys(input_cols + target_cols))
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Column {col!r} not found in CSV columns {list(df.columns)}")
    if time_col is not None and time_col not in df.columns:
        raise ValueError(f"time_col {time_col!r} not found in CSV columns {list(df.columns)}")
    if group_col is not None and group_col not in df.columns:
        raise ValueError(f"group_col {group_col!r} not found in CSV columns {list(df.columns)}")

    sort_cols = [c for c in [group_col, time_col] if c is not None]
    if sort_cols:
        df = df.sort_values(sort_cols).reset_index(drop=True)

    numeric = df[required].apply(pd.to_numeric, errors="coerce")
    numeric = numeric.interpolate(limit_direction="both").ffill().bfill().fillna(0.0)
    if normalize:
        mean = numeric.mean(axis=0)
        std = numeric.std(axis=0).replace(0.0, 1.0).fillna(1.0)
        numeric = (numeric - mean) / std
    df = df.copy()
    df[required] = numeric

    windows_u: list[torch.Tensor] = []
    windows_y: list[torch.Tensor] = []
    windows_t: list[torch.Tensor] = []

    grouped = [("", df)] if group_col is None else list(df.groupby(group_col, sort=False))
    for _, frame in grouped:
        if len(frame) < seq_len + horizon:
            continue
        u_values = torch.tensor(frame[input_cols].to_numpy(dtype="float32"), dtype=torch.float32)
        y_values = torch.tensor(frame[target_cols].to_numpy(dtype="float32"), dtype=torch.float32)
        timestamps = _frame_timestamps(frame, time_col)
        for start in range(0, len(frame) - seq_len - horizon + 1, stride):
            stop = start + seq_len
            windows_u.append(u_values[start:stop])
            windows_y.append(y_values[start + horizon : stop + horizon])
            windows_t.append(timestamps[start:stop])

    if not windows_u:
        raise ValueError(
            f"No CSV windows created from {path}: seq_len={seq_len}, horizon={horizon}, stride={stride}"
        )
    return TensorSequenceDataset(
        torch.stack(windows_u, dim=0),
        torch.stack(windows_t, dim=0),
        torch.stack(windows_y, dim=0),
    )


def _frame_timestamps(frame, time_col: str | None) -> torch.Tensor:
    if time_col is None:
        return torch.arange(len(frame), dtype=torch.float32)

    try:
        import pandas as pd
        import numpy as np
    except ImportError as exc:
        raise ImportError("pandas and numpy are required for CSV timestamps") from exc

    series = frame[time_col]
    if pd.api.types.is_numeric_dtype(series):
        values = series.to_numpy(dtype="float64")
    else:
        values = pd.to_datetime(series, errors="coerce").astype("int64").to_numpy(dtype="float64")
        values = values / 1.0e9
    values = values - values[0]
    diffs = np.diff(values)
    positive = diffs[diffs > 0]
    scale = float(np.median(positive)) if len(positive) else 1.0
    if scale <= 0.0:
        scale = 1.0
    return torch.tensor(values / scale, dtype=torch.float32)
