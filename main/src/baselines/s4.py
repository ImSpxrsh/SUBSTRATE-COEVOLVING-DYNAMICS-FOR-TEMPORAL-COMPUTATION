"""Diagonal State Space (S4D) baseline.

A simplified implementation of the S4D (diagonal structured state space) model
from Gu et al. (2022) "On the Parameterization and Initialization of Diagonal
State Space Models". This captures the long-range dependency modelling of S4
without requiring complex CUDA kernels — sufficient for benchmarking.

Each SSM layer computes:
    x'(t) = A x(t) + B u(t)
    y(t)  = C x(t) + D u(t)
where A is diagonal (complex), enabling O(T log T) convolution via FFT.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class S4DLayer(nn.Module):
    """Single S4D (diagonal SSM) layer with discretisation and FFT convolution."""

    def __init__(self, d_model: int, d_state: int = 64, dt_min: float = 0.001, dt_max: float = 0.1) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state

        # Initialise diagonal A in the left half-plane (negative real part).
        # Use the HiPPO-LegS initialisation for the imaginary parts.
        A_re = -0.5 * torch.ones(d_model, d_state)
        A_im = math.pi * torch.arange(1, d_state + 1).unsqueeze(0).expand(d_model, -1).float()
        self.A_re = nn.Parameter(A_re)
        self.A_im = nn.Parameter(A_im)

        # B, C, D initialised as real scalars.
        self.B = nn.Parameter(torch.randn(d_model, d_state) * 0.01)
        self.C = nn.Parameter(torch.randn(d_model, d_state) * 0.01)
        self.D = nn.Parameter(torch.ones(d_model))

        # Log-parameterised step size per model dim.
        log_dt = torch.rand(d_model) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        self.log_dt = nn.Parameter(log_dt)

    def _kernel(self, T: int) -> Tensor:
        """Compute the SSM convolution kernel of length T."""
        dt = self.log_dt.exp()                          # (d_model,)
        A = -self.A_re.abs() + 1j * self.A_im           # (d_model, d_state), complex

        # Discretise using ZOH: Ā = exp(A·dt), B̄ = (Ā - I) A⁻¹ B.
        dtA = dt.unsqueeze(1) * A                        # (d_model, d_state)
        A_bar = dtA.exp()                                # (d_model, d_state)
        B_bar = (A_bar - 1.0) / A * self.B              # (d_model, d_state)

        # Compute kernel: K_t = C · Ā^t · B̄  summed over states.
        # Shape of powers: (T, d_model, d_state)
        t = torch.arange(T, device=dt.device).float()
        powers = A_bar.unsqueeze(0) ** t.view(T, 1, 1)  # (T, d_model, d_state)
        K = (self.C.unsqueeze(0) * powers * B_bar.unsqueeze(0)).real.sum(-1)  # (T, d_model)
        return K.T  # (d_model, T)

    def forward(self, u: Tensor) -> Tensor:
        """u: (B, T, d_model) → (B, T, d_model)"""
        B, T, d = u.shape
        # Causal convolution via FFT.
        K = self._kernel(T)          # (d_model, T)
        # Pad to length 2T for circular-free convolution.
        u_f = torch.fft.rfft(u.transpose(1, 2), n=2 * T)  # (B, d, T+1)
        K_f = torch.fft.rfft(K, n=2 * T)                  # (d, T+1)
        y_f = u_f * K_f.unsqueeze(0)
        y = torch.fft.irfft(y_f, n=2 * T)[..., :T]        # (B, d, T)
        y = y.transpose(1, 2)                              # (B, T, d)
        return y + u * self.D.unsqueeze(0).unsqueeze(0)


class S4DBaseline(nn.Module):
    """Stack of S4D layers with skip connections and layer norm."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 4,
        d_state: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "ssm":  S4DLayer(hidden_dim, d_state=d_state),
                "norm": nn.LayerNorm(hidden_dim),
                "drop": nn.Dropout(dropout),
            })
            for _ in range(num_layers)
        ])
        self.output_proj = nn.Linear(hidden_dim, output_dim)

    def forward(self, u: Tensor, timestamps: Tensor | None = None) -> dict[str, Tensor]:
        x = self.input_proj(u)
        for layer in self.layers:
            residual = x
            x = layer["norm"](x)
            x = layer["ssm"](x)
            x = layer["drop"](x)
            x = x + residual
        return {"predictions": self.output_proj(x)}
