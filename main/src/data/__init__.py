"""Datasets for substrate co-evolution."""

from .csv_timeseries import load_csv_sequences
from .synthetic import (
    DelayedCopyDataset,
    DelayedSumDataset,
    IrregularDelayedCopyDataset,
    RegimeSwitchDataset,
    TensorSequenceDataset,
    sliding_window_sequences,
)

__all__ = [
    "DelayedCopyDataset",
    "DelayedSumDataset",
    "IrregularDelayedCopyDataset",
    "RegimeSwitchDataset",
    "TensorSequenceDataset",
    "load_csv_sequences",
    "sliding_window_sequences",
]
