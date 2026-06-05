"""Monash Time Series Forecasting Repository (.tsf) loader."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import Dataset

from .synthetic import TensorSequenceDataset


class TSFMetadata(dict):
    """Dictionary-style metadata parsed from a .tsf file."""


class TSFForecastDataset(Dataset):
    """Sliding-window forecasting dataset for Monash ``.tsf`` files.

    This loader covers many public forecasting datasets distributed by the
    Monash Time Series Forecasting Repository. Each series is treated as an
    independent univariate source, and windows from all series are pooled.
    """

    def __init__(
        self,
        path: str | Path,
        seq_len: int = 96,
        horizon: int | None = None,
        stride: int = 1,
        normalize: bool = True,
        max_series: int | None = None,
    ) -> None:
        super().__init__()
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"TSF file not found: {path}")
        metadata, series = load_tsf(path, max_series=max_series)
        parsed_horizon = int(metadata.get("horizon", 1))
        horizon = parsed_horizon if horizon is None else horizon
        assert seq_len >= 2, f"Expected seq_len >= 2, got {seq_len}"
        assert horizon >= 0, f"Expected horizon >= 0, got {horizon}"
        assert stride >= 1, f"Expected stride >= 1, got {stride}"

        values = [s for s in series if s.numel() >= seq_len + horizon]
        if not values:
            raise ValueError(
                f"No TSF series long enough for seq_len={seq_len}, horizon={horizon} in {path}"
            )

        if normalize:
            joined = torch.cat(values)
            mean = joined.mean()
            std = joined.std().clamp(min=1.0e-6)
            values = [(s - mean) / std for s in values]

        windows_u: list[Tensor] = []
        windows_y: list[Tensor] = []
        windows_t: list[Tensor] = []
        for s in values:
            for start in range(0, s.numel() - seq_len - horizon + 1, stride):
                stop = start + seq_len
                windows_u.append(s[start:stop].unsqueeze(-1))
                windows_y.append(s[start + horizon : stop + horizon].unsqueeze(-1))
                windows_t.append(torch.arange(seq_len, dtype=torch.float32))

        if not windows_u:
            raise ValueError(f"No TSF windows created from {path}")
        self.metadata = metadata
        self._dataset = TensorSequenceDataset(
            torch.stack(windows_u, dim=0),
            torch.stack(windows_t, dim=0),
            torch.stack(windows_y, dim=0),
        )

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor]:
        return self._dataset[index]


def load_tsf(path: str | Path, max_series: int | None = None) -> tuple[TSFMetadata, list[Tensor]]:
    """Parse a Monash ``.tsf`` file into metadata and univariate series."""
    metadata: TSFMetadata = TSFMetadata()
    series: list[Tensor] = []
    in_data = False
    with Path(path).open() as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            lower = line.lower()
            if lower == "@data":
                in_data = True
                continue
            if not in_data:
                if lower.startswith("@"):
                    parts = line[1:].split(maxsplit=1)
                    key = parts[0].lower()
                    value = parts[1].strip() if len(parts) > 1 else "true"
                    metadata[key] = value
                continue
            values_part = line.split(":")[-1]
            values = [_parse_tsf_value(v) for v in values_part.split(",")]
            tensor = torch.tensor(values, dtype=torch.float32)
            tensor = _fill_missing(tensor)
            series.append(tensor)
            if max_series is not None and len(series) >= max_series:
                break
    if not series:
        raise ValueError(f"No time series found in TSF file {path}")
    return metadata, series


def _parse_tsf_value(value: str) -> float:
    value = value.strip()
    if value in {"?", "NaN", "nan", ""}:
        return float("nan")
    return float(value)


def _fill_missing(series: Tensor) -> Tensor:
    if not torch.isnan(series).any():
        return series
    mask = torch.isnan(series)
    if mask.all():
        return torch.zeros_like(series)
    filled = series.clone()
    valid_mean = filled[~mask].mean()
    filled[mask] = valid_mean
    return filled
