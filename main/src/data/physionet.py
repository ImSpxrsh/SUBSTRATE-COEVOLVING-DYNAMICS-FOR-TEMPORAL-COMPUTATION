"""PhysioNet/CinC Challenge 2012 time-series loader."""

from __future__ import annotations

import csv
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import Dataset


DEFAULT_PHYSIONET_VARIABLES = [
    "Age",
    "Gender",
    "Height",
    "ICUType",
    "Weight",
    "Albumin",
    "ALP",
    "ALT",
    "AST",
    "Bilirubin",
    "BUN",
    "Cholesterol",
    "Creatinine",
    "DiasABP",
    "FiO2",
    "GCS",
    "Glucose",
    "HCO3",
    "HCT",
    "HR",
    "K",
    "Lactate",
    "Mg",
    "MAP",
    "MechVent",
    "Na",
    "NIDiasABP",
    "NIMAP",
    "NISysABP",
    "PaCO2",
    "PaO2",
    "pH",
    "Platelets",
    "RespRate",
    "SaO2",
    "SysABP",
    "Temp",
    "TroponinI",
    "TroponinT",
    "Urine",
    "WBC",
]


def _parse_physionet_time(value: str) -> float:
    """Convert HH:MM elapsed time to floating-point hours."""
    hour, minute = value.split(":")
    return float(hour) + float(minute) / 60.0


def _read_outcomes(path: Path, target: str) -> dict[str, float]:
    """Read Outcomes*.txt and map RecordID to target value."""
    outcomes: dict[str, float] = {}
    if not path.exists():
        return outcomes
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames is not None, f"Missing outcome header in {path}"
        assert target in reader.fieldnames, f"Target {target} not found in {reader.fieldnames}"
        for row in reader:
            outcomes[row["RecordID"]] = float(row[target])
    return outcomes


class PhysioNet2012Dataset(Dataset):
    """Load PhysioNet/CinC 2012 records as binned multivariate sequences.

    Expected layout:
        root/
          set-a/
            132539.txt
            ...
          Outcomes-a.txt

    Each record file has rows ``Time,Parameter,Value``. Values are averaged
    within time bins. Missing indicators are concatenated to the value channels
    by default, giving input dimension ``2 * len(variables)``.
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "a",
        variables: list[str] | None = None,
        target: str = "In-hospital_death",
        max_hours: int = 48,
        bin_hours: float = 1.0,
        include_missing_mask: bool = True,
        repeat_target: bool = True,
    ) -> None:
        super().__init__()
        self.root = Path(root)
        self.split = split.lower().replace("set-", "")
        self.variables = DEFAULT_PHYSIONET_VARIABLES if variables is None else variables
        self.variable_to_index = {name: idx for idx, name in enumerate(self.variables)}
        self.target = target
        self.max_hours = max_hours
        self.bin_hours = bin_hours
        self.include_missing_mask = include_missing_mask
        self.repeat_target = repeat_target
        self.num_bins = int(max_hours / bin_hours)
        self.record_dir = self.root / f"set-{self.split}"
        if not self.record_dir.exists():
            self.record_dir = self.root
        assert self.record_dir.exists(), f"Record directory not found: {self.record_dir}"

        outcome_path = self.root / f"Outcomes-{self.split}.txt"
        self.outcomes = _read_outcomes(outcome_path, target)
        self.record_paths = sorted(
            path
            for path in self.record_dir.glob("*.txt")
            if not path.name.lower().startswith("outcomes")
        )
        if self.outcomes:
            self.record_paths = [p for p in self.record_paths if p.stem in self.outcomes]
        assert self.record_paths, f"No PhysioNet record files found in {self.record_dir}"

    def __len__(self) -> int:
        return len(self.record_paths)

    def _load_record(self, path: Path) -> tuple[Tensor, Tensor]:
        num_vars = len(self.variables)
        values = torch.zeros(self.num_bins, num_vars, dtype=torch.float32)  # (T,d)
        counts = torch.zeros(self.num_bins, num_vars, dtype=torch.float32)  # (T,d)
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            assert reader.fieldnames is not None, f"Missing record header in {path}"
            for row in reader:
                parameter = row["Parameter"]
                if parameter not in self.variable_to_index:
                    continue
                time_hours = _parse_physionet_time(row["Time"])
                bin_index = int(time_hours / self.bin_hours)
                if bin_index < 0 or bin_index >= self.num_bins:
                    continue
                try:
                    observed_value = float(row["Value"])
                except ValueError:
                    continue
                var_index = self.variable_to_index[parameter]
                values[bin_index, var_index] += observed_value
                counts[bin_index, var_index] += 1.0

        mask = (counts > 0).to(torch.float32)  # (T,d)
        averaged = values / counts.clamp(min=1.0)  # (T,d)

        # Forward-fill then zero-fill so sparse clinical measurements form a
        # usable sequence without leaking future observations backward.
        filled = averaged.clone()  # (T,d)
        previous = torch.zeros(num_vars, dtype=torch.float32)  # (d,)
        for step in range(self.num_bins):
            present = mask[step].bool()  # (d,)
            previous = torch.where(present, filled[step], previous)  # (d,)
            filled[step] = previous  # (d,)

        if self.include_missing_mask:
            features = torch.cat([filled, mask], dim=-1)  # (T,2d)
        else:
            features = filled  # (T,d)
        timestamps = torch.arange(self.num_bins, dtype=torch.float32) * self.bin_hours  # (T,)
        return features, timestamps

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor]:
        path = self.record_paths[index]
        features, timestamps = self._load_record(path)
        target_value = self.outcomes.get(path.stem, 0.0)
        if self.repeat_target:
            target = torch.full((self.num_bins, 1), target_value, dtype=torch.float32)  # (T,1)
        else:
            target = torch.tensor([[target_value]], dtype=torch.float32)  # (1,1)
        return features, timestamps, target


PhysioNetDataset = PhysioNet2012Dataset
