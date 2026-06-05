"""Exact discrete regularizers from the continuous-time functionals."""

from __future__ import annotations

import torch
from torch import Tensor


def state_smoothness(states: Tensor, dt: Tensor | None = None) -> Tensor:
    """Compute R_x = sum_k ||x_{k+1}-x_k||_F^2 / Delta t_k."""
    assert states.ndim == 4, f"Expected states shape (B,T,n,d_x), got {states.shape}"
    batch_size, num_steps, _, _ = states.shape
    assert num_steps >= 2, f"Expected at least two states, got {num_steps}"
    # Finite differences approximate partial_t x at every interval.
    diffs = states[:, 1:] - states[:, :-1]  # (B, T-1, n, d_x)
    sq = diffs.pow(2).sum(dim=(-1, -2))  # (B, T-1)
    if dt is not None:
        assert dt.shape == (batch_size, num_steps - 1), f"Expected dt shape (B,T-1), got {dt.shape}"
        sq = sq / dt.clamp(min=torch.finfo(dt.dtype).eps)  # (B, T-1)
    return sq.sum(dim=-1).mean()  # ()


def substrate_smoothness(substrates: Tensor, dt: Tensor | None = None) -> Tensor:
    """Compute R_Theta = sum_k ||Theta_{k+1}-Theta_k||_F^2 / Delta t_k."""
    assert substrates.ndim == 4, f"Expected substrates shape (B,T,n,n), got {substrates.shape}"
    batch_size, num_steps, _, _ = substrates.shape
    # Temporal substrate finite differences with shape (B,T-1,n,n).
    diffs = substrates[:, 1:] - substrates[:, :-1]  # (B, T-1, n, n)
    sq = diffs.pow(2).sum(dim=(-1, -2))  # (B,T-1)
    if dt is not None:
        assert dt.shape == (batch_size, num_steps - 1), f"Expected dt shape (B,T-1), got {dt.shape}"
        sq = sq / dt.clamp(min=torch.finfo(dt.dtype).eps)  # (B,T-1)
    return sq.sum(dim=-1).mean()  # ()


def total_substrate_motion(substrates: Tensor) -> Tensor:
    """Approximate integral int ||partial_t Theta||_F dt by path length."""
    assert substrates.ndim == 4, f"Expected substrates shape (B,T,n,n), got {substrates.shape}"
    diffs = substrates[:, 1:] - substrates[:, :-1]  # (B,T-1,n,n)
    motion = diffs.pow(2).sum(dim=(-1, -2)).sqrt().sum(dim=-1).mean()  # ()
    return motion


def spatial_coherence(substrates: Tensor, max_pairs: int = 256) -> Tensor:
    """Compute R_grad from pairwise differences between substrate rows."""
    assert substrates.ndim == 4, f"Expected substrates shape (B,T,n,n), got {substrates.shape}"
    _, _, num_nodes, n_cols = substrates.shape
    assert num_nodes == n_cols, f"Expected square substrates, got {substrates.shape}"
    # Exact row coherence using
    # sum_{i,j} ||r_i-r_j||^2 = 2n sum_i ||r_i-mean(r)||^2.
    # ``max_pairs`` is kept for API compatibility with earlier sampled code.
    centered = substrates - substrates.mean(dim=-2, keepdim=True)  # (B,T,n,n)
    offdiag_scale = 1.0 / float(max(num_nodes * (num_nodes - 1), 1))
    pair_sum = 2.0 * float(num_nodes) * centered.pow(2).sum(dim=(-1, -2))  # (B,T)
    return pair_sum.mul(offdiag_scale).mean()


def locality_prior(substrates: Tensor, geo_distance: Tensor | None) -> Tensor:
    """Compute R_coupling = ||Theta odot D_geo||_F^2, or zero if absent."""
    assert substrates.ndim == 4, f"Expected substrates shape (B,T,n,n), got {substrates.shape}"
    if geo_distance is None:
        return substrates.new_zeros(())
    num_nodes = substrates.shape[-1]
    assert geo_distance.shape == (num_nodes, num_nodes), (
        f"Expected geo_distance shape ({num_nodes},{num_nodes}), got {geo_distance.shape}"
    )
    distance = geo_distance.to(device=substrates.device, dtype=substrates.dtype)  # (n,n)
    weighted = substrates * distance  # (B,T,n,n)
    return weighted.pow(2).sum(dim=(-1, -2, -3)).mean()  # ()
