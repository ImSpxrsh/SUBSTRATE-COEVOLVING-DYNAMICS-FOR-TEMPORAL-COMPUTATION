"""Generic NPZ sequence dataset loader."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import ConcatDataset, Dataset

from .synthetic import TensorSequenceDataset


def load_npz_sequences(
    path: str | Path,
    split: str = "all",
    input_key: str | None = None,
    target_key: str | None = None,
    timestamps_key: str | None = None,
    normalize: bool = True,
) -> Dataset:
    """Load generic sequence arrays from an ``.npz`` file.

    Accepted layouts:
      - ``u``/``y``/optional ``timestamps``
      - ``X``/``y``/optional ``timestamps``
      - ``X_train``/``y_train`` and ``X_test``/``y_test``

    Targets with shape ``(N,)`` are treated as class labels and converted to
    one-hot labels repeated across time. Regression targets with shape
    ``(N,T)``, ``(N,T,d)``, or ``(N,d)`` are expanded as needed.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"NPZ file not found: {path}")
    assert split in {"train", "test", "all"}, f"split must be train/test/all, got {split}"

    import numpy as np

    arrays = np.load(str(path), allow_pickle=True)

    def has(name: str) -> bool:
        return name in arrays.files

    if input_key is None:
        input_key = "u" if has("u") else "X"
    if target_key is None:
        target_key = "y"

    if has(f"{input_key}_train") and has(f"{target_key}_train"):
        y_train_arr = torch.from_numpy(arrays[f"{target_key}_train"])
        y_test_arr = torch.from_numpy(arrays[f"{target_key}_test"])
        num_classes = _global_num_classes(y_train_arr, y_test_arr)
        train = _make_split(
            torch.from_numpy(arrays[f"{input_key}_train"]),
            y_train_arr,
            None,
            normalize=normalize,
            num_classes=num_classes,
        )
        test = _make_split(
            torch.from_numpy(arrays[f"{input_key}_test"]),
            y_test_arr,
            None,
            normalize=normalize,
            num_classes=num_classes,
        )
        if split == "train":
            return train
        if split == "test":
            return test
        return ConcatDataset([train, test])

    if not has(input_key) or not has(target_key):
        raise ValueError(
            f"Could not find input/target keys {input_key!r}/{target_key!r} in {path}. "
            f"Available keys: {arrays.files}"
        )
    timestamps = torch.from_numpy(arrays[timestamps_key]) if timestamps_key and has(timestamps_key) else None
    return _make_split(
        torch.from_numpy(arrays[input_key]),
        torch.from_numpy(arrays[target_key]),
        timestamps,
        normalize=normalize,
    )


def _make_split(
    X: Tensor,
    y: Tensor,
    timestamps: Tensor | None,
    normalize: bool,
    num_classes: int | None = None,
) -> TensorSequenceDataset:
    X = X.to(torch.float32)
    if X.ndim == 2:
        X = X.unsqueeze(-1)
    assert X.ndim == 3, f"Expected input array shape (N,T,d) or (N,T), got {X.shape}"
    X = X.nan_to_num(0.0)
    if normalize:
        mean = X.mean(dim=(0, 1), keepdim=True)
        std = X.std(dim=(0, 1), keepdim=True).clamp(min=1.0e-6)
        X = (X - mean) / std

    y = _format_targets(y, seq_len=X.shape[1], num_classes=num_classes)
    if timestamps is None:
        ts = torch.arange(X.shape[1], dtype=torch.float32).unsqueeze(0).expand(X.shape[0], -1)
    else:
        ts = timestamps.to(torch.float32)
        if ts.ndim == 1:
            ts = ts.unsqueeze(0).expand(X.shape[0], -1)
    return TensorSequenceDataset(X, ts, y)


def _global_num_classes(*targets: Tensor) -> int | None:
    if not all(t.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8) and t.ndim == 1 for t in targets):
        return None
    return int(max(int(t.max().item()) for t in targets)) + 1


def _format_targets(y: Tensor, seq_len: int, num_classes: int | None = None) -> Tensor:
    if y.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8) and y.ndim == 1:
        labels = y.to(torch.long)
        num_classes = int(labels.max().item()) + 1 if num_classes is None else num_classes
        one_hot = torch.zeros(labels.shape[0], num_classes, dtype=torch.float32)
        one_hot.scatter_(1, labels.unsqueeze(1), 1.0)
        return one_hot.unsqueeze(1).expand(-1, seq_len, -1)

    y = y.to(torch.float32)
    if y.ndim == 1:
        y = y.view(-1, 1, 1).expand(-1, seq_len, -1)
    elif y.ndim == 2:
        if y.shape[1] == seq_len:
            y = y.unsqueeze(-1)
        else:
            y = y.unsqueeze(1).expand(-1, seq_len, -1)
    assert y.ndim == 3, f"Expected target array convertible to (N,T,d), got {y.shape}"
    return y
