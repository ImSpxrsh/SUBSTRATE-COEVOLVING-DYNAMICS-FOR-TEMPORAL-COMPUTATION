"""Visualization helpers for substrate trajectories."""

from __future__ import annotations

from torch import Tensor


def substrate_heatmap_data(substrates: Tensor) -> Tensor:
    assert substrates.ndim == 4, f"Expected substrates shape (B,T,n,n), got {substrates.shape}"
    return substrates.mean(dim=0)


def save_substrate_heatmap(substrates: Tensor, path: str, time_index: int = -1) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("Install matplotlib to save substrate heatmaps.") from exc

    heatmaps = substrate_heatmap_data(substrates).detach().cpu()
    selected = heatmaps[time_index]
    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(selected, cmap="coolwarm")
    ax.set_title(f"Mean substrate at t={time_index}")
    ax.set_xlabel("source node j")
    ax.set_ylabel("target node i")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
