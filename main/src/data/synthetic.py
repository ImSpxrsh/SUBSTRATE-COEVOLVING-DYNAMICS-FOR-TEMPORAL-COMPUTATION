"""Synthetic delayed-memory tasks."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.utils.data import Dataset


class DelayedCopyDataset(Dataset):
    """Delayed copy task y_t = u_{t-delay} with zero padding before delay."""

    def __init__(
        self,
        num_samples: int = 128,
        seq_len: int = 30,
        input_dim: int = 4,
        delay: int = 5,
        seed: int = 0,
        irregular: bool = False,
    ) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.u = torch.randn(num_samples, seq_len, input_dim, generator=generator)
        if irregular:
            increments = 0.25 + torch.rand(num_samples, seq_len, generator=generator)  # (N,T)
            increments[:, 0] = 0.0
            self.timestamps = increments.cumsum(dim=1).to(torch.float32)  # (N,T)
        else:
            self.timestamps = torch.arange(seq_len, dtype=torch.float32).unsqueeze(0).expand(num_samples, -1)
        self.y = torch.zeros_like(self.u)
        if delay < seq_len:
            self.y[:, delay:] = self.u[:, :-delay]

    def __len__(self) -> int:
        return self.u.shape[0]

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor]:
        return self.u[index], self.timestamps[index], self.y[index]


class DelayedSumDataset(DelayedCopyDataset):
    """Delayed cumulative sum task y_t = sum_d u_{t-delay,d}."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        summed = self.y.sum(dim=-1, keepdim=True)
        self.y = summed.expand_as(self.u)


class RegimeSwitchDataset(Dataset):
    """Three-regime sequence: identity → negation → scaled, with random switch points.

    This is harder than a fixed-midpoint sign flip because each sample has a
    different switch time, forcing the model to track structural change online.
    """

    def __init__(
        self,
        num_samples: int = 128,
        seq_len: int = 30,
        input_dim: int = 4,
        delay: int = 5,
        seed: int = 0,
        irregular: bool = False,
    ) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        u = torch.randn(num_samples, seq_len, input_dim, generator=generator)
        # Random switch points drawn per sample between 1/4 and 3/4 of the sequence.
        low = seq_len // 4
        high = 3 * seq_len // 4
        switch = torch.randint(low, high, (num_samples,), generator=generator)  # (N,)
        y = torch.zeros_like(u)
        for i in range(num_samples):
            s = int(switch[i])
            # Regime 1: y = u (copy with delay)
            if delay < s:
                y[i, delay:s] = u[i, : s - delay]
            # Regime 2: y = -u (negated with delay)
            if delay < seq_len - s:
                y[i, s + delay :] = -u[i, s : seq_len - delay]
        self.u = u
        self.y = y
        if irregular:
            inc = 0.25 + torch.rand(num_samples, seq_len, generator=generator)
            inc[:, 0] = 0.0
            self.timestamps = inc.cumsum(dim=1).to(torch.float32)
        else:
            self.timestamps = torch.arange(seq_len, dtype=torch.float32).unsqueeze(0).expand(num_samples, -1)

    def __len__(self) -> int:
        return self.u.shape[0]

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor]:
        return self.u[index], self.timestamps[index], self.y[index]


class IrregularDelayedCopyDataset(DelayedCopyDataset):
    """Delayed-copy task with nonuniform observation timestamps."""

    def __init__(self, *args, **kwargs) -> None:
        kwargs["irregular"] = True
        super().__init__(*args, **kwargs)


class TensorSequenceDataset(Dataset):
    """Dataset wrapper for tensors u, timestamps, and targets y."""

    def __init__(self, u: Tensor, timestamps: Tensor, y: Tensor) -> None:
        super().__init__()
        assert u.ndim == 3, f"Expected u shape (N,T,d_u), got {u.shape}"
        assert timestamps.shape == u.shape[:2], f"Expected timestamps shape {u.shape[:2]}, got {timestamps.shape}"
        assert y.ndim == 3 and y.shape[:2] == u.shape[:2], f"Expected y shape (N,T,d_y), got {y.shape}"
        self.u = u
        self.timestamps = timestamps
        self.y = y

    def __len__(self) -> int:
        return self.u.shape[0]

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor]:
        return self.u[index], self.timestamps[index], self.y[index]


def sliding_window_sequences(
    values: Tensor,
    seq_len: int,
    input_cols: list[int],
    target_cols: list[int],
    stride: int = 1,
) -> TensorSequenceDataset:
    """Create sequence samples from a dense time-series tensor.

    ``values`` has shape (T_total, d_total). Each sample is a contiguous
    window with inputs values[:, input_cols] and targets values[:, target_cols].
    """
    assert values.ndim == 2, f"Expected values shape (T_total,d), got {values.shape}"
    assert seq_len >= 2, f"Expected seq_len >= 2, got {seq_len}"
    assert stride >= 1, f"Expected stride >= 1, got {stride}"
    windows_u = []
    windows_y = []
    windows_t = []
    for start in range(0, values.shape[0] - seq_len + 1, stride):
        stop = start + seq_len
        window = values[start:stop]  # (seq_len,d)
        windows_u.append(window[:, input_cols])
        windows_y.append(window[:, target_cols])
        windows_t.append(torch.arange(seq_len, dtype=values.dtype, device=values.device))
    assert windows_u, "No windows created; decrease seq_len or provide more rows"
    u = torch.stack(windows_u, dim=0)  # (N,T,d_u)
    y = torch.stack(windows_y, dim=0)  # (N,T,d_y)
    timestamps = torch.stack(windows_t, dim=0)  # (N,T)
    return TensorSequenceDataset(u, timestamps, y)
