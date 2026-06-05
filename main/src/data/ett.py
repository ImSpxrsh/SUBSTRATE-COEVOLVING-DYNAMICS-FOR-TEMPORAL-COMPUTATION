"""Electricity Transformer Temperature (ETT) dataset loader.

ETT is a standard long-range time-series forecasting benchmark. The four
variants (ETTh1, ETTh2, ETTm1, ETTm2) contain oil temperature and power
load measurements from electricity transformers in China.

Official source: https://github.com/zhouhaoyi/ETDataset
Expected file layout:
    <root>/ETTh1.csv   # hourly, 17420 rows
    <root>/ETTh2.csv
    <root>/ETTm1.csv   # 15-min, 69680 rows
    <root>/ETTm2.csv

Each CSV has columns:
    date, HUFL, HULL, MUFL, MULL, LUFL, LULL, OT

where OT is oil temperature (the canonical target) and the others are
high/medium/low useful/load features.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import Dataset


_ETT_COLUMNS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
_ETT_TARGET = "OT"


def _load_ett_csv(path: Path) -> Tensor:
    """Read ETT CSV and return a float32 tensor of shape (T, 7)."""
    try:
        import pandas as pd
    except ImportError as e:
        raise ImportError("pandas is required to load ETT data: pip install pandas") from e

    df = pd.read_csv(path, parse_dates=["date"], date_format="mixed")
    data = df[_ETT_COLUMNS].values.astype("float32")
    return torch.from_numpy(data)


class ETTDataset(Dataset):
    """Sliding-window one-step-ahead forecasting on ETT data.

    Parameters
    ----------
    path:
        Path to the ETT CSV file (e.g. ``data/ett/ETTh1.csv``).
    seq_len:
        Length of each input sequence window.
    horizon:
        How many steps ahead to predict (target is shifted seq by `horizon`).
        Use horizon=1 for single-step-ahead forecasting.
    target_only:
        If True use only the OT column as both input and target. If False,
        use all 7 features as input and OT as target.
    normalize:
        Apply per-feature z-score normalisation using training-split statistics.
        Pass ``norm_stats=(mean, std)`` to use pre-computed stats from the
        training split.
    norm_stats:
        Optional (mean, std) tensors of shape (d,) to use instead of computing
        from this split.
    stride:
        Step size between consecutive windows (default 1).
    """

    def __init__(
        self,
        path: str | Path,
        seq_len: int = 96,
        horizon: int = 1,
        target_only: bool = False,
        normalize: bool = True,
        norm_stats: tuple[Tensor, Tensor] | None = None,
        stride: int = 1,
    ) -> None:
        super().__init__()
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"ETT file not found: {path}\n"
                "Download from https://github.com/zhouhaoyi/ETDataset and place under data/ett/"
            )

        raw = _load_ett_csv(path)  # (T, 7)

        if normalize:
            if norm_stats is not None:
                mean, std = norm_stats
            else:
                mean = raw.mean(0)
                std = raw.std(0).clamp(min=1e-6)
            raw = (raw - mean) / std
            self.norm_stats = (mean, std)
        else:
            self.norm_stats = None

        # Feature selection.
        ot_idx = _ETT_COLUMNS.index(_ETT_TARGET)
        if target_only:
            feat = raw[:, ot_idx : ot_idx + 1]  # (T, 1)
        else:
            feat = raw  # (T, 7)
        target = raw[:, ot_idx : ot_idx + 1]  # (T, 1)

        windows_u, windows_y, windows_t = [], [], []
        total = raw.shape[0]
        for start in range(0, total - seq_len - horizon + 1, stride):
            windows_u.append(feat[start : start + seq_len])
            windows_y.append(target[start + horizon : start + seq_len + horizon])
            windows_t.append(torch.arange(seq_len, dtype=torch.float32))

        if not windows_u:
            raise ValueError(
                f"No windows created from {path}: total={total}, seq_len={seq_len}, horizon={horizon}"
            )

        self.u = torch.stack(windows_u)  # (N, T, d_in)
        self.y = torch.stack(windows_y)  # (N, T, 1)
        self.timestamps = torch.stack(windows_t)  # (N, T)

    def __len__(self) -> int:
        return self.u.shape[0]

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor]:
        return self.u[index], self.timestamps[index], self.y[index]
