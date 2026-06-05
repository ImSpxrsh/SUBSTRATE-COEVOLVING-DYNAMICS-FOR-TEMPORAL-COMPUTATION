"""Datasets for substrate co-evolution."""

from .csv_timeseries import load_csv_sequences
from .ett import ETTDataset
from .lorenz import LorenzDataset, LorenzForecastDataset, LorenzMultistepDataset
from .metr_la import METRLADataset, PEMSBAYDataset, TrafficForecastDataset, load_adjacency
from .npz_timeseries import load_npz_sequences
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
from .tsf import TSFForecastDataset, load_tsf
from .uea import JapaneseVowelsDataset, load_uea_dataset

__all__ = [
    "DelayedCopyDataset",
    "DelayedSumDataset",
    "ETTDataset",
    "IrregularDelayedCopyDataset",
    "JapaneseVowelsDataset",
    "LorenzDataset",
    "LorenzForecastDataset",
    "LorenzMultistepDataset",
    "METRLADataset",
    "PEMSBAYDataset",
    "PathfinderDataset",
    "PhysioNet2012Dataset",
    "PhysioNetDataset",
    "RegimeSwitchDataset",
    "TensorSequenceDataset",
    "TrafficForecastDataset",
    "TSFForecastDataset",
    "load_adjacency",
    "load_csv_sequences",
    "load_npz_sequences",
    "load_tsf",
    "load_uea_dataset",
    "sliding_window_sequences",
]
