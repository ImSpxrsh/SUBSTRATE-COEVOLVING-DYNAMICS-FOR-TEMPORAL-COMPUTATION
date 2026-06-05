"""Checkpoint helpers."""

from __future__ import annotations

from pathlib import Path

import torch


def save_checkpoint(path: str | Path, payload: dict) -> None:
    torch.save(payload, Path(path))


def load_checkpoint(path: str | Path) -> dict:
    return torch.load(Path(path), map_location="cpu")

