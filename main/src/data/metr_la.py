"""Traffic sequence loaders for METR-LA and PEMS-BAY."""

from __future__ import annotations

import csv
import pickle
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import Dataset


def _load_array(path: Path, key: str = "data") -> Tensor:
    """Load traffic data from npz, csv, or h5 into shape (T,N,C)."""
    suffix = path.suffix.lower()
    if suffix == ".npz":
        import numpy as np

        loaded = np.load(path)
        array = loaded[key] if key in loaded else loaded[loaded.files[0]]
        tensor = torch.as_tensor(array, dtype=torch.float32)
    elif suffix == ".csv":
        with path.open(newline="") as handle:
            reader = csv.reader(handle)
            rows = [[float(value) for value in row] for row in reader if row]
        tensor = torch.tensor(rows, dtype=torch.float32)
    elif suffix in {".h5", ".hdf5"}:
        try:
            import pandas as pd
            try:
                frame = pd.read_hdf(path)
                tensor = torch.tensor(frame.values, dtype=torch.float32)
            except Exception:
                raise
        except Exception:
            try:
                import tables
            except ImportError as exc:
                raise ImportError("Install pandas/tables to read DCRNN .h5 traffic files.") from exc
            with tables.open_file(path, mode="r") as h5:
                candidate_paths = ["/df/block0_values", "/speed/block0_values"]
                for candidate in candidate_paths:
                    if candidate in h5:
                        tensor = torch.tensor(h5.get_node(candidate).read(), dtype=torch.float32)
                        break
                else:
                    available = [node._v_pathname for node in h5.walk_nodes("/") if hasattr(node, "shape")]
                    raise ValueError(f"No known traffic value array in {path}; available arrays: {available}")
    else:
        raise ValueError(f"Unsupported traffic file type: {path}")

    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(-1)  # (T,N,1)
    assert tensor.ndim == 3, f"Expected traffic tensor shape (T,N,C), got {tensor.shape}"
    return tensor


def load_adjacency(path: str | Path) -> Tensor:
    """Load an adjacency matrix from csv, npz, pt, or DCRNN pickle."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pt":
        adjacency = torch.load(path, map_location="cpu")
        return adjacency.to(torch.float32)
    if suffix == ".npz":
        import numpy as np

        loaded = np.load(path)
        array = loaded["adjacency"] if "adjacency" in loaded else loaded[loaded.files[0]]
        return torch.as_tensor(array, dtype=torch.float32)
    if suffix == ".csv":
        with path.open(newline="") as handle:
            reader = csv.reader(handle)
            rows = [[float(value) for value in row] for row in reader if row]
        return torch.tensor(rows, dtype=torch.float32)
    if suffix in {".pkl", ".pickle"}:
        with path.open("rb") as handle:
            payload = pickle.load(handle, encoding="latin1")
        if isinstance(payload, tuple) and len(payload) >= 3:
            adjacency = payload[2]
        else:
            adjacency = payload
        return torch.as_tensor(adjacency, dtype=torch.float32)
    raise ValueError(f"Unsupported adjacency file type: {path}")


class TrafficForecastDataset(Dataset):
    """Sliding-window traffic forecasting dataset.

    Data shape is ``(T_total, num_nodes, channels)``. Each sample returns:
        u: timestamps [start, start+history_len)
        y: same length window shifted by ``horizon``

    By default only the first channel is used, matching traffic speed
    prediction conventions for METR-LA and PEMS-BAY.
    """

    def __init__(
        self,
        data_path: str | Path,
        history_len: int = 12,
        horizon: int = 3,
        stride: int = 1,
        channel: int | None = 0,
        data_key: str = "data",
        adjacency_path: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.data_path = Path(data_path)
        self.values = _load_array(self.data_path, key=data_key)  # (T,N,C)
        self.history_len = history_len
        self.horizon = horizon
        self.stride = stride
        self.channel = channel
        assert history_len >= 2, f"history_len must be >= 2, got {history_len}"
        assert horizon >= 1, f"horizon must be >= 1, got {horizon}"
        assert stride >= 1, f"stride must be >= 1, got {stride}"

        total_steps = self.values.shape[0]
        max_start = total_steps - history_len - horizon + 1
        assert max_start > 0, (
            f"Not enough traffic steps: T={total_steps}, history={history_len}, horizon={horizon}"
        )
        self.starts = list(range(0, max_start, stride))
        self.adjacency = None if adjacency_path is None else load_adjacency(adjacency_path)

    @property
    def num_nodes(self) -> int:
        return int(self.values.shape[1])

    @property
    def input_dim(self) -> int:
        if self.channel is None:
            return int(self.values.shape[1] * self.values.shape[2])
        return int(self.values.shape[1])

    def __len__(self) -> int:
        return len(self.starts)

    def _select_features(self, window: Tensor) -> Tensor:
        if self.channel is None:
            return window.flatten(start_dim=1)  # (T,N*C)
        return window[:, :, self.channel]  # (T,N)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor]:
        start = self.starts[index]
        input_stop = start + self.history_len
        target_start = start + self.horizon
        target_stop = target_start + self.history_len
        input_window = self.values[start:input_stop]  # (T,N,C)
        target_window = self.values[target_start:target_stop]  # (T,N,C)
        u = self._select_features(input_window).to(torch.float32)  # (T,d_u)
        y = self._select_features(target_window).to(torch.float32)  # (T,d_y)
        timestamps = torch.arange(self.history_len, dtype=torch.float32)  # (T,)
        return u, timestamps, y


class METRLADataset(TrafficForecastDataset):
    """METR-LA traffic forecasting dataset."""


class PEMSBAYDataset(TrafficForecastDataset):
    """PEMS-BAY traffic forecasting dataset."""
