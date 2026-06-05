"""PhysioNet dataset adapter."""

from __future__ import annotations

from torch.utils.data import Dataset


class PhysioNetDataset(Dataset):
    """Placeholder adapter for PhysioNet time-series records."""

    def __init__(self, *args, **kwargs) -> None:
        raise NotImplementedError("PhysioNet support is scheduled for phase 7.")
