"""UEA Multivariate Time-Series Classification datasets.

Supports loading any UEA/UCR archive dataset that ships as:
  - Pair of .arff files (<Name>_TRAIN.arff, <Name>_TEST.arff), or
  - A pre-converted .npz file with keys ``X_train``, ``y_train``,
    ``X_test``, ``y_test``.

Well-known multivariate datasets:
  JapaneseVowels   (270 train / 370 test, T=29, d=12, 9 classes)
  CharacterTrajectories (1422 train / 1436 test, T=182, d=3, 20 classes)
  EthanolConcentration  (261 train / 263 test, T=1751, d=3, 4 classes)
  SelfRegulationSCP1    (268 train / 293 test, T=896, d=6, 2 classes)

Download from https://www.timeseriesclassification.com/dataset.php
and place under ``data/uea/<DatasetName>/``.

The returned datasets emit (u, timestamps, y) triples where:
  u         (T, d)  — multivariate input
  timestamps (T,)   — uniform 0..T-1
  y          (T, num_classes)  — one-hot label repeated at every time step
"""

from __future__ import annotations

import re
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import ConcatDataset, Dataset


def _load_arff(path: Path) -> tuple[Tensor, Tensor]:
    """Parse a UEA .arff file into (X, y) where X is (N, T, d) and y is (N,)."""
    try:
        from scipy.io import arff as scipy_arff
        import numpy as np
    except ImportError as e:
        raise ImportError("scipy is required to load .arff files: pip install scipy") from e

    data, meta = scipy_arff.loadarff(str(path))
    import numpy as np  # noqa: F811

    # Each row is a relational attribute (multivariate time series) plus a class label.
    # The relational columns are stored as object arrays of tuples.
    label_col = meta.names()[-1]
    labels_raw = np.array([row[label_col].decode() for row in data])
    classes = sorted(set(labels_raw))
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y = torch.tensor([class_to_idx[c] for c in labels_raw], dtype=torch.long)

    # Collect time-series columns (all except the last label column).
    ts_cols = meta.names()[:-1]
    # Each ts_col is relational; its rows are the time points.
    # data[col] has shape (N,) where each element is a tuple of length T.
    col_arrays = []
    for col in ts_cols:
        col_data = np.array([list(row[col]) for row in data], dtype=np.float32)  # (N, T)
        col_arrays.append(col_data)
    X = np.stack(col_arrays, axis=-1)  # (N, T, d)
    return torch.from_numpy(X), y


def _load_npz(path: Path) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Load a pre-converted .npz file with X_train/y_train/X_test/y_test keys."""
    import numpy as np

    data = np.load(str(path), allow_pickle=True)
    X_train = torch.from_numpy(data["X_train"].astype(np.float32))
    y_train = torch.from_numpy(data["y_train"].astype(np.int64))
    X_test = torch.from_numpy(data["X_test"].astype(np.float32))
    y_test = torch.from_numpy(data["y_test"].astype(np.int64))
    return X_train, y_train, X_test, y_test


def _load_ts(path: Path, class_to_idx: dict[str, int] | None = None) -> tuple[Tensor, Tensor, dict[str, int]]:
    """Parse a UCR/UEA .ts classification file into (X, y, class_map)."""
    data_lines: list[str] = []
    in_data = False
    with path.open() as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.lower() == "@data":
                in_data = True
                continue
            if in_data:
                data_lines.append(line)

    if not data_lines:
        raise ValueError(f"No @data rows found in {path}")

    samples: list[list[list[float]]] = []
    labels: list[str] = []
    for line in data_lines:
        parts = line.split(":")
        if len(parts) < 2:
            raise ValueError(f"Malformed .ts row in {path}: {line[:80]}")
        dims_raw = parts[:-1]
        labels.append(parts[-1].strip())
        dims = [_parse_ts_dimension(dim) for dim in dims_raw]
        samples.append(dims)

    if class_to_idx is None:
        class_to_idx = {label: idx for idx, label in enumerate(sorted(set(labels)))}
    else:
        for label in labels:
            if label not in class_to_idx:
                class_to_idx[label] = len(class_to_idx)
    y = torch.tensor([class_to_idx[label] for label in labels], dtype=torch.long)

    max_len = max(max(len(dim) for dim in sample) for sample in samples)
    n_dims = max(len(sample) for sample in samples)
    X = torch.full((len(samples), max_len, n_dims), float("nan"), dtype=torch.float32)
    for i, sample in enumerate(samples):
        for d, values in enumerate(sample):
            if values:
                X[i, : len(values), d] = torch.tensor(values, dtype=torch.float32)
    return X, y, class_to_idx


def _parse_ts_dimension(text: str) -> list[float]:
    text = text.strip()
    if not text:
        return []
    if "(" in text:
        return [float(match) for match in re.findall(r"\([^,]+,\s*([^)]+)\)", text)]
    return [float(part) for part in text.split(",") if part.strip() not in {"", "?"}]


class _UEASplit(Dataset):
    """Single split of a UEA dataset."""

    def __init__(self, X: Tensor, y: Tensor, num_classes: int, normalize: bool = True) -> None:
        super().__init__()
        # Replace NaNs from variable-length series with zero.
        X = X.nan_to_num(0.0)
        if normalize:
            mean = X.mean(dim=(0, 1), keepdim=True)
            std = X.std(dim=(0, 1), keepdim=True).clamp(min=1e-6)
            X = (X - mean) / std
        self.u = X  # (N, T, d)
        seq_len = X.shape[1]
        self.timestamps = (
            torch.arange(seq_len, dtype=torch.float32).unsqueeze(0).expand(len(X), -1)
        )
        # One-hot label repeated at every time step: (N, T, C).
        one_hot = torch.zeros(len(y), num_classes)
        one_hot.scatter_(1, y.unsqueeze(1), 1.0)
        self.y = one_hot.unsqueeze(1).expand(-1, seq_len, -1)  # (N, T, C)

    def __len__(self) -> int:
        return self.u.shape[0]

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor]:
        return self.u[index], self.timestamps[index], self.y[index]


def load_uea_dataset(
    root: str | Path,
    name: str,
    split: str = "train",
    normalize: bool = True,
) -> Dataset:
    """Load a UEA multivariate classification dataset.

    Parameters
    ----------
    root:
        Directory containing the dataset files, e.g. ``data/uea/JapaneseVowels``.
    name:
        Dataset name, e.g. ``"JapaneseVowels"``.
    split:
        One of ``"train"``, ``"test"``, or ``"all"`` (concatenates both).
    normalize:
        Apply per-feature z-score normalisation within the split.
    """
    root = Path(root)
    npz_path = root / f"{name}.npz"
    train_arff = root / f"{name}_TRAIN.arff"
    test_arff = root / f"{name}_TEST.arff"
    train_ts = root / f"{name}_TRAIN.ts"
    test_ts = root / f"{name}_TEST.ts"

    if npz_path.exists():
        X_train, y_train, X_test, y_test = _load_npz(npz_path)
        num_classes = int(max(y_train.max(), y_test.max()).item()) + 1
    elif train_arff.exists() and test_arff.exists():
        X_train, y_train = _load_arff(train_arff)
        X_test, y_test = _load_arff(test_arff)
        num_classes = int(max(y_train.max(), y_test.max()).item()) + 1
    elif train_ts.exists() and test_ts.exists():
        X_train, y_train, class_to_idx = _load_ts(train_ts)
        X_test, y_test, class_to_idx = _load_ts(test_ts, class_to_idx=class_to_idx)
        num_classes = len(class_to_idx)
    else:
        raise FileNotFoundError(
            f"Dataset '{name}' not found in {root}.\n"
            "Download from https://www.timeseriesclassification.com/dataset.php "
            f"and place {name}_TRAIN.ts/.arff + {name}_TEST.ts/.arff "
            f"(or {name}.npz) under {root}."
        )

    if split == "train":
        return _UEASplit(X_train, y_train, num_classes, normalize)
    if split == "test":
        return _UEASplit(X_test, y_test, num_classes, normalize)
    if split == "all":
        train_ds = _UEASplit(X_train, y_train, num_classes, normalize)
        test_ds = _UEASplit(X_test, y_test, num_classes, normalize)
        return ConcatDataset([train_ds, test_ds])
    raise ValueError(f"split must be 'train', 'test', or 'all', got '{split}'")


class JapaneseVowelsDataset(Dataset):
    """Convenience wrapper for JapaneseVowels (9-class, d=12, T=29)."""

    def __init__(self, root: str | Path, split: str = "train", normalize: bool = True) -> None:
        super().__init__()
        self._ds = load_uea_dataset(root, "JapaneseVowels", split=split, normalize=normalize)

    def __len__(self) -> int:
        return len(self._ds)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor]:
        return self._ds[index]
