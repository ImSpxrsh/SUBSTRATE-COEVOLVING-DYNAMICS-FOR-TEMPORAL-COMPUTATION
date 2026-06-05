"""Lorenz-63 chaotic attractor dataset.

Generates trajectories from the Lorenz system:
    dx/dt = sigma*(y - x)
    dy/dt = x*(rho - z) - y
    dz/dt = x*y - beta*z

Each sample is an independently initialized trajectory integrated with RK4.
The task is multi-step forecasting: predict the next `horizon` steps from
the previous `history_len` steps.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.utils.data import Dataset


def _lorenz_deriv(state: Tensor, sigma: float, rho: float, beta: float) -> Tensor:
    """RHS of Lorenz-63 for a batch of states (B, 3)."""
    x, y, z = state[:, 0], state[:, 1], state[:, 2]
    dx = sigma * (y - x)
    dy = x * (rho - z) - y
    dz = x * y - beta * z
    return torch.stack([dx, dy, dz], dim=1)


def _rk4_step(state: Tensor, dt: float, sigma: float, rho: float, beta: float) -> Tensor:
    k1 = _lorenz_deriv(state, sigma, rho, beta)
    k2 = _lorenz_deriv(state + 0.5 * dt * k1, sigma, rho, beta)
    k3 = _lorenz_deriv(state + 0.5 * dt * k2, sigma, rho, beta)
    k4 = _lorenz_deriv(state + dt * k3, sigma, rho, beta)
    return state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


class LorenzDataset(Dataset):
    """Sliding-window forecasting on Lorenz-63 trajectories.

    Parameters
    ----------
    num_samples:
        Number of independent trajectories.
    history_len:
        Input context length (T_in).
    horizon:
        Forecast horizon (T_out). The model predicts the next `horizon` steps.
    dt:
        Integration step size (default 0.01 gives ~10 Lyapunov times per unit).
    total_steps:
        Total integration steps per trajectory before windowing.
    sigma, rho, beta:
        Lorenz system parameters (classic chaotic regime: 10, 28, 8/3).
    warmup:
        Discard first `warmup` steps to escape the transient.
    normalize:
        Standardize each coordinate to zero mean and unit variance.
    seed:
        Random seed for initial conditions.
    """

    def __init__(
        self,
        num_samples: int = 256,
        history_len: int = 20,
        horizon: int = 5,
        dt: float = 0.01,
        total_steps: int = 500,
        sigma: float = 10.0,
        rho: float = 28.0,
        beta: float = 8.0 / 3.0,
        warmup: int = 200,
        normalize: bool = True,
        seed: int = 0,
    ) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        window = history_len + horizon

        # Initial conditions sampled near the attractor.
        init = torch.randn(num_samples, 3, generator=generator) * 5.0 + torch.tensor([0.0, 0.0, 25.0])

        # Integrate each trajectory.
        state = init.clone()
        for _ in range(warmup):
            state = _rk4_step(state, dt, sigma, rho, beta)

        traj_len = total_steps + window
        traj = torch.empty(num_samples, traj_len, 3)
        traj[:, 0] = state
        for t in range(1, traj_len):
            state = _rk4_step(state, dt, sigma, rho, beta)
            traj[:, t] = state

        if normalize:
            mean = traj.mean(dim=(0, 1), keepdim=True)
            std = traj.std(dim=(0, 1), keepdim=True).clamp(min=1e-6)
            traj = (traj - mean) / std

        # Sliding windows: each trajectory contributes (total_steps+1) windows.
        starts = torch.arange(total_steps + 1)  # (W,)
        # u: input context (N, W, history_len, 3) → flatten to (N*W, history_len, 3)
        u_list, y_list = [], []
        for n in range(num_samples):
            for s in starts.tolist():
                seg = traj[n, s : s + window]  # (window, 3)
                u_list.append(seg[:history_len])
                y_list.append(seg[history_len:])

        self.u = torch.stack(u_list)  # (N_total, history_len, 3)
        self.y = torch.stack(y_list)  # (N_total, horizon, 3)
        self.history_len = history_len
        self.horizon = horizon
        self.timestamps = (
            torch.arange(history_len, dtype=torch.float32).unsqueeze(0).expand(len(self.u), -1)
        )

    def __len__(self) -> int:
        return self.u.shape[0]

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor]:
        return self.u[index], self.timestamps[index], self.y[index]


class LorenzForecastDataset(Dataset):
    """Single-trajectory multi-step forecasting variant.

    Integrates one long trajectory and creates overlapping windows of
    (history_len + horizon) steps. Compatible with the benchmark harness
    which expects (u, timestamps, y) triples with the same sequence length.
    y has the same length as u (shifted by one step forward in time).
    """

    def __init__(
        self,
        num_samples: int = 1000,
        seq_len: int = 50,
        dt: float = 0.01,
        sigma: float = 10.0,
        rho: float = 28.0,
        beta: float = 8.0 / 3.0,
        warmup: int = 500,
        normalize: bool = True,
        seed: int = 0,
    ) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(seed)

        # Integrate one long trajectory.
        total = num_samples + seq_len + warmup
        state = torch.randn(1, 3, generator=generator) * 5.0 + torch.tensor([[0.0, 0.0, 25.0]])
        for _ in range(warmup):
            state = _rk4_step(state, dt, sigma, rho, beta)

        traj = torch.empty(total, 3)
        traj[0] = state[0]
        for t in range(1, total):
            state = _rk4_step(state, dt, sigma, rho, beta)
            traj[t] = state[0]

        if normalize:
            mean = traj.mean(0, keepdim=True)
            std = traj.std(0, keepdim=True).clamp(min=1e-6)
            traj = (traj - mean) / std

        # Input: window [t, t+seq_len), target: one step ahead [t+1, t+seq_len+1).
        windows_u, windows_y = [], []
        for start in range(num_samples):
            windows_u.append(traj[start : start + seq_len])
            windows_y.append(traj[start + 1 : start + seq_len + 1])

        self.u = torch.stack(windows_u)  # (N, T, 3)
        self.y = torch.stack(windows_y)  # (N, T, 3)
        self.timestamps = (
            torch.arange(seq_len, dtype=torch.float32).unsqueeze(0).expand(num_samples, -1)
        )

    def __len__(self) -> int:
        return self.u.shape[0]

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor]:
        return self.u[index], self.timestamps[index], self.y[index]


class LorenzMultistepDataset(Dataset):
    """Multi-step-ahead Lorenz forecasting (horizon > 1).

    Input:  history_len context steps (u).
    Target: y has the same length T as u; the first `horizon` positions contain
            the true future, the rest repeat the last future step.

    This is strictly harder than one-step-ahead — GRUs degrade rapidly beyond
    3–5 steps on chaotic trajectories, favouring structure-aware models.
    """

    def __init__(
        self,
        num_samples: int = 1000,
        history_len: int = 30,
        horizon: int = 10,
        dt: float = 0.01,
        sigma: float = 10.0,
        rho: float = 28.0,
        beta: float = 8.0 / 3.0,
        warmup: int = 500,
        normalize: bool = True,
        seed: int = 0,
    ) -> None:
        super().__init__()
        T = history_len
        generator = torch.Generator().manual_seed(seed)
        total = num_samples + T + horizon + warmup

        state = torch.randn(1, 3, generator=generator) * 5.0 + torch.tensor([[0.0, 0.0, 25.0]])
        for _ in range(warmup):
            state = _rk4_step(state, dt, sigma, rho, beta)

        traj = torch.empty(total, 3)
        traj[0] = state[0]
        for t in range(1, total):
            state = _rk4_step(state, dt, sigma, rho, beta)
            traj[t] = state[0]

        if normalize:
            mean = traj.mean(0, keepdim=True)
            std = traj.std(0, keepdim=True).clamp(min=1e-6)
            traj = (traj - mean) / std

        windows_u, windows_y = [], []
        for start in range(num_samples):
            u_win = traj[start : start + T]
            future = traj[start + T : start + T + horizon]
            pad = future[-1:].expand(T - horizon, -1)
            windows_u.append(u_win)
            windows_y.append(torch.cat([future, pad], dim=0))

        self.u = torch.stack(windows_u)
        self.y = torch.stack(windows_y)
        self.timestamps = (
            torch.arange(T, dtype=torch.float32).unsqueeze(0).expand(num_samples, -1)
        )
        self.horizon = horizon
        self.history_len = history_len

    def __len__(self) -> int:
        return self.u.shape[0]

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor]:
        return self.u[index], self.timestamps[index], self.y[index]
