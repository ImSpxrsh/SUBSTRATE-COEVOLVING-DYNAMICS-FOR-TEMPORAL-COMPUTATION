"""Modern forecasting baselines for sequence-to-sequence experiments."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class MovingAverage(nn.Module):
    """Centered moving average used by DLinear-style decomposition."""

    def __init__(self, kernel_size: int = 25) -> None:
        super().__init__()
        assert kernel_size >= 1, f"kernel_size must be >= 1, got {kernel_size}"
        self.kernel_size = kernel_size

    def forward(self, x: Tensor) -> Tensor:
        if self.kernel_size == 1:
            return x
        pad_left = (self.kernel_size - 1) // 2
        pad_right = self.kernel_size - 1 - pad_left
        x_t = x.transpose(1, 2)  # (B,C,T)
        x_t = F.pad(x_t, (pad_left, pad_right), mode="replicate")
        trend = F.avg_pool1d(x_t, kernel_size=self.kernel_size, stride=1)
        return trend.transpose(1, 2)


class _TemporalLinear(nn.Module):
    """Shared temporal linear map supporting variable T by slicing weights."""

    def __init__(self, max_len: int = 512, bias: bool = True) -> None:
        super().__init__()
        assert max_len >= 2, f"max_len must be >= 2, got {max_len}"
        self.max_len = max_len
        weight = torch.eye(max_len) + 0.01 * torch.randn(max_len, max_len)
        self.weight = nn.Parameter(weight)
        self.bias = nn.Parameter(torch.zeros(max_len)) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        # x: (B,T,C), apply the same T x T map independently to each channel.
        batch_size, num_steps, channels = x.shape
        if num_steps > self.max_len:
            raise ValueError(
                f"Sequence length {num_steps} exceeds baseline max_len {self.max_len}; "
                "increase --seq-len/max_len for this model."
            )
        x_c = x.transpose(1, 2).reshape(batch_size * channels, num_steps)
        weight = self.weight[:num_steps, :num_steps]
        bias = self.bias[:num_steps] if self.bias is not None else None
        y = F.linear(x_c, weight, bias)
        return y.reshape(batch_size, channels, num_steps).transpose(1, 2)


class DLinearBaseline(nn.Module):
    """DLinear-style decomposition-linear baseline.

    The model decomposes each channel into trend and seasonal components, maps
    each component over the temporal axis, then projects channels to the target
    dimension.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        max_len: int = 512,
        moving_avg: int = 25,
    ) -> None:
        super().__init__()
        self.decomposition = MovingAverage(kernel_size=moving_avg)
        self.seasonal_linear = _TemporalLinear(max_len=max_len)
        self.trend_linear = _TemporalLinear(max_len=max_len)
        self.output_proj = nn.Linear(input_dim, output_dim)

    def forward(self, u: Tensor, timestamps: Tensor | None = None) -> dict[str, Tensor]:
        trend = self.decomposition(u)
        seasonal = u - trend
        x = self.seasonal_linear(seasonal) + self.trend_linear(trend)
        return {"predictions": self.output_proj(x)}


class NLinearBaseline(nn.Module):
    """NLinear baseline with last-value normalization."""

    def __init__(self, input_dim: int, output_dim: int, max_len: int = 512) -> None:
        super().__init__()
        self.temporal_linear = _TemporalLinear(max_len=max_len)
        self.output_proj = nn.Linear(input_dim, output_dim)

    def forward(self, u: Tensor, timestamps: Tensor | None = None) -> dict[str, Tensor]:
        baseline = u[:, -1:, :]
        x = self.temporal_linear(u - baseline) + baseline
        return {"predictions": self.output_proj(x)}


class PatchTSTBaseline(nn.Module):
    """PatchTST-style patch Transformer for time-series windows."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 128,
        patch_len: int = 16,
        stride: int = 8,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
        max_patches: int = 512,
    ) -> None:
        super().__init__()
        assert patch_len >= 2, f"patch_len must be >= 2, got {patch_len}"
        assert stride >= 1, f"stride must be >= 1, got {stride}"
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.patch_len = patch_len
        self.stride = stride
        self.max_patches = max_patches
        self.patch_proj = nn.Linear(input_dim * patch_len, hidden_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=max(1, min(num_heads, hidden_dim // 8 if hidden_dim >= 8 else 1)),
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.patch_head = nn.Linear(hidden_dim, output_dim * patch_len)
        pe = _sinusoidal_encoding(max_patches, hidden_dim)
        self.register_buffer("positional_encoding", pe)

    def forward(self, u: Tensor, timestamps: Tensor | None = None) -> dict[str, Tensor]:
        batch_size, num_steps, _ = u.shape
        patches, padded_steps = _make_patches(u, self.patch_len, self.stride)
        num_patches = patches.shape[1]
        x = self.patch_proj(patches.flatten(-2, -1))
        x = x + self.positional_encoding[:num_patches].unsqueeze(0).to(dtype=x.dtype)
        encoded = self.encoder(x)
        patch_pred = self.patch_head(encoded).reshape(batch_size, num_patches, self.patch_len, self.output_dim)
        pred = _overlap_add(patch_pred, padded_steps, self.patch_len, self.stride)
        return {"predictions": pred[:, :num_steps]}


class InformerBaseline(nn.Module):
    """Informer-inspired efficient Transformer with convolutional distillation."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [_InformerBlock(hidden_dim, num_heads=num_heads, dropout=dropout) for _ in range(num_layers)]
        )
        self.output_proj = nn.Linear(hidden_dim, output_dim)

    def forward(self, u: Tensor, timestamps: Tensor | None = None) -> dict[str, Tensor]:
        x = self.input_proj(u)
        for layer in self.layers:
            x = layer(x)
        return {"predictions": self.output_proj(x)}


class _InformerBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        heads = max(1, min(num_heads, hidden_dim))
        while hidden_dim % heads != 0 and heads > 1:
            heads -= 1
        self.attn = nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.distill = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=1),
            nn.ELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm, need_weights=False)
        x = residual + attn_out
        x = x + self.ffn(self.norm2(x))
        distilled = self.distill(x.transpose(1, 2)).transpose(1, 2)
        return 0.5 * x + 0.5 * distilled


class TimesNetBaseline(nn.Module):
    """TimesNet-style period discovery with 2D temporal convolutions."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 128,
        num_blocks: int = 2,
        top_k: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.top_k = top_k
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.ModuleList([_TimesBlock(hidden_dim, top_k=top_k, dropout=dropout) for _ in range(num_blocks)])
        self.output_proj = nn.Linear(hidden_dim, output_dim)

    def forward(self, u: Tensor, timestamps: Tensor | None = None) -> dict[str, Tensor]:
        x = self.input_proj(u)
        for block in self.blocks:
            x = block(x)
        return {"predictions": self.output_proj(x)}


class _TimesBlock(nn.Module):
    def __init__(self, hidden_dim: int, top_k: int, dropout: float) -> None:
        super().__init__()
        self.top_k = top_k
        self.conv = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: Tensor) -> Tensor:
        batch_size, num_steps, hidden_dim = x.shape
        periods, weights = _top_periods(x, top_k=self.top_k)
        outputs = []
        for period in periods:
            period_int = max(1, int(period))
            padded_steps = math.ceil(num_steps / period_int) * period_int
            pad = padded_steps - num_steps
            x_pad = F.pad(x, (0, 0, 0, pad)) if pad else x
            x_2d = x_pad.reshape(batch_size, padded_steps // period_int, period_int, hidden_dim)
            x_2d = x_2d.permute(0, 3, 1, 2)
            y = self.conv(x_2d).permute(0, 2, 3, 1).reshape(batch_size, padded_steps, hidden_dim)
            outputs.append(y[:, :num_steps])
        stacked = torch.stack(outputs, dim=-1)  # (B,T,H,K)
        weights = weights.to(device=x.device, dtype=x.dtype).view(1, 1, 1, -1)
        return self.norm(x + (stacked * weights).sum(dim=-1))


def _sinusoidal_encoding(length: int, dim: int) -> Tensor:
    pe = torch.zeros(length, dim)
    pos = torch.arange(length).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
    return pe


def _make_patches(x: Tensor, patch_len: int, stride: int) -> tuple[Tensor, int]:
    batch_size, num_steps, channels = x.shape
    if num_steps < patch_len:
        pad = patch_len - num_steps
    else:
        remainder = (num_steps - patch_len) % stride
        pad = 0 if remainder == 0 else stride - remainder
    x_pad = F.pad(x, (0, 0, 0, pad)) if pad else x
    padded_steps = x_pad.shape[1]
    patches = x_pad.unfold(dimension=1, size=patch_len, step=stride)  # (B,P,C,L)
    patches = patches.permute(0, 1, 3, 2).contiguous()  # (B,P,L,C)
    return patches, padded_steps


def _overlap_add(patches: Tensor, total_steps: int, patch_len: int, stride: int) -> Tensor:
    batch_size, num_patches, _, output_dim = patches.shape
    # Absolute time position for each (patch_idx, step_within_patch) pair.
    patch_starts = torch.arange(num_patches, device=patches.device) * stride  # (P,)
    local_steps = torch.arange(patch_len, device=patches.device)  # (L,)
    positions = (patch_starts.unsqueeze(-1) + local_steps.unsqueeze(0)).reshape(-1)  # (P*L,)
    # Flatten patches for vectorised scatter_add_.
    patches_flat = patches.reshape(batch_size, num_patches * patch_len, output_dim)  # (B,P*L,d)
    idx = positions.unsqueeze(0).unsqueeze(-1).expand(batch_size, -1, output_dim)  # (B,P*L,d)
    out = patches.new_zeros(batch_size, total_steps, output_dim)
    out.scatter_add_(1, idx, patches_flat)
    counts = torch.zeros(total_steps, device=patches.device)
    counts.scatter_add_(0, positions, torch.ones(num_patches * patch_len, device=patches.device))
    return out / counts.clamp(min=1.0).view(1, total_steps, 1)


def _top_periods(x: Tensor, top_k: int) -> tuple[list[int], Tensor]:
    num_steps = x.shape[1]
    if num_steps <= 2:
        return [1], x.new_ones(1)
    spectrum = torch.fft.rfft(x.float(), dim=1).abs().mean(dim=(0, 2))
    spectrum[0] = 0.0
    k = min(top_k, max(1, spectrum.numel() - 1))
    values, indices = torch.topk(spectrum, k=k)
    periods = [max(1, int(round(num_steps / max(1, int(idx))))) for idx in indices]
    weights = torch.softmax(values, dim=0)
    return periods, weights
