"""Datasets for substrate co-evolution."""

from .csv_timeseries import load_csv_sequences
from .metr_la import METRLADataset, PEMSBAYDataset, TrafficForecastDataset, load_adjacency
from .pathfinder import PathfinderDataset
from .physionet import PhysioNet2012Dataset, PhysioNetDataset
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
    "METRLADataset",
    "PEMSBAYDataset",
    "PathfinderDataset",
    "PhysioNet2012Dataset",
    "PhysioNetDataset",
    "RegimeSwitchDataset",
    "TensorSequenceDataset",
    "TrafficForecastDataset",
    "load_adjacency",
    "load_csv_sequences",
    "sliding_window_sequences",
]
