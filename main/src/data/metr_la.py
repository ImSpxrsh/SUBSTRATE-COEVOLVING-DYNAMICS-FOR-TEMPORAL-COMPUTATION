"""METR-LA dataset adapter."""

from __future__ import annotations

from torch.utils.data import Dataset


class METRLADataset(Dataset):
    """Placeholder adapter for METR-LA traffic records."""

    def __init__(self, *args, **kwargs) -> None:
        raise NotImplementedError("METR-LA support is scheduled for phase 7.")
