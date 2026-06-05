"""Long Range Arena Pathfinder-style dataset loaders."""

from __future__ import annotations

import csv
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import Dataset


def _load_image_tensor(path: Path) -> Tensor:
    """Load an image as a flattened pixel sequence in shape (T,C)."""
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError("Install pillow to load Pathfinder image files.") from exc
    image = Image.open(path).convert("L")
    data = torch.as_tensor(list(image.getdata()), dtype=torch.float32).unsqueeze(-1) / 255.0
    return data  # (H*W,1)


class PathfinderDataset(Dataset):
    """Pathfinder/LRA-style sequence classification dataset.

    Supported formats:
      1. NPZ with arrays ``x`` or ``images`` and ``y`` or ``labels``.
      2. CSV/TXT manifest with columns ``path,label``.

    Targets are returned as one-hot labels repeated for each sequence step so
    the existing sequence training code can consume the dataset directly.
    """

    def __init__(
        self,
        root: str | Path,
        manifest: str | Path | None = None,
        num_classes: int = 2,
        flatten_channels: bool = False,
    ) -> None:
        super().__init__()
        self.root = Path(root)
        self.num_classes = num_classes
        self.flatten_channels = flatten_channels
        self.samples: list[tuple[Path, int]] = []
        self.array_x: Tensor | None = None
        self.array_y: Tensor | None = None

        if self.root.suffix.lower() == ".npz":
            self._load_npz(self.root)
        else:
            manifest_path = self.root / "metadata.csv" if manifest is None else Path(manifest)
            if not manifest_path.is_absolute():
                manifest_path = self.root / manifest_path
            self._load_manifest(manifest_path)

    def _load_npz(self, path: Path) -> None:
        import numpy as np

        loaded = np.load(path)
        x_key = "x" if "x" in loaded else "images"
        y_key = "y" if "y" in loaded else "labels"
        assert x_key in loaded and y_key in loaded, f"Expected x/images and y/labels arrays in {path}"
        x = torch.as_tensor(loaded[x_key], dtype=torch.float32)
        y = torch.as_tensor(loaded[y_key], dtype=torch.long)
        if x.ndim == 3:
            x = x.unsqueeze(-1)  # (N,H,W,1)
        assert x.ndim == 4, f"Expected image array (N,H,W,C), got {x.shape}"
        n, height, width, channels = x.shape
        if self.flatten_channels:
            x = x.reshape(n, height * width * channels, 1)
        else:
            x = x.reshape(n, height * width, channels)
        self.array_x = x / (255.0 if x.max() > 1.0 else 1.0)
        self.array_y = y

    def _load_manifest(self, path: Path) -> None:
        assert path.exists(), f"Pathfinder manifest not found: {path}"
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            assert reader.fieldnames is not None, f"Missing manifest header in {path}"
            assert "path" in reader.fieldnames and "label" in reader.fieldnames, (
                f"Expected path,label columns in {path}, got {reader.fieldnames}"
            )
            for row in reader:
                image_path = Path(row["path"])
                if not image_path.is_absolute():
                    image_path = self.root / image_path
                self.samples.append((image_path, int(row["label"])))
        assert self.samples, f"No Pathfinder samples found in {path}"

    def __len__(self) -> int:
        if self.array_x is not None:
            return int(self.array_x.shape[0])
        return len(self.samples)

    def _target(self, label: int, seq_len: int) -> Tensor:
        one_hot = torch.zeros(self.num_classes, dtype=torch.float32)
        one_hot[label] = 1.0
        return one_hot.unsqueeze(0).expand(seq_len, -1)  # (T,num_classes)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor]:
        if self.array_x is not None and self.array_y is not None:
            u = self.array_x[index].to(torch.float32)  # (T,C)
            label = int(self.array_y[index])
        else:
            path, label = self.samples[index]
            u = _load_image_tensor(path)  # (T,1)
        timestamps = torch.arange(u.shape[0], dtype=torch.float32)  # (T,)
        y = self._target(label, u.shape[0])  # (T,num_classes)
        return u, timestamps, y

