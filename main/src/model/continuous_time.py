"""Continuous-time SCD formulation with torchdiffeq when installed."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class ContinuousSCDODEFunc(nn.Module):
    """ODE dz/dt for z=[flatten(x), flatten(Theta)]."""

    def __init__(self, model: nn.Module, input_buffer: Tensor, time_buffer: Tensor) -> None:
        super().__init__()
        self.model = model
        self.register_buffer("input_buffer", input_buffer)
        self.register_buffer("time_buffer", time_buffer)

    def interpolate_input(self, t: Tensor) -> Tensor:
        # Linear interpolation using shared timestamps (batch dim 0).
        # Continuous-time SCD requires all batch elements to share the same
        # observation grid; batches with per-sample irregular timestamps must
        # be padded to a common grid before calling continuous_forward.
        times = self.time_buffer[0]  # (T,)
        u = self.input_buffer  # (B,T,d_u)
        idx = torch.searchsorted(times, t.clamp(times[0], times[-1])).clamp(1, times.numel() - 1)
        t0 = times[idx - 1]
        t1 = times[idx]
        alpha = (t - t0) / (t1 - t0)
        return (1.0 - alpha) * u[:, idx - 1] + alpha * u[:, idx]

    def forward(self, t: Tensor, z: Tensor) -> Tensor:
        batch_size = z.shape[0]
        num_nodes = self.model.config.num_nodes
        state_dim = self.model.config.state_dim
        x_dim = num_nodes * state_dim
        x = z[:, :x_dim].reshape(batch_size, num_nodes, state_dim)  # (B,n,d_x)
        theta = z[:, x_dim:].reshape(batch_size, num_nodes, num_nodes)  # (B,n,n)
        theta = self.model.projection(theta)  # (B,n,n)
        u_t = self.interpolate_input(t)  # (B,d_u)
        dx = self.model.state_flow(x, theta, u_t)  # (B,n,d_x)
        dtheta = self.model.substrate_update(x, theta, u_t)  # (B,n,n)
        return torch.cat([dx.reshape(batch_size, -1), dtheta.reshape(batch_size, -1)], dim=-1)


def odeint_adjoint_rollout(model: nn.Module, u: Tensor, timestamps: Tensor) -> Tensor:
    try:
        from torchdiffeq import odeint_adjoint
    except ImportError as exc:
        raise ImportError("Install torchdiffeq to use continuous-time SCD.") from exc

    if timestamps.shape[0] > 1 and not torch.allclose(timestamps[0], timestamps[1], atol=1e-5):
        raise ValueError(
            "Continuous-time SCD requires all batch elements to share the same observation "
            "timestamps. Got differing timestamps across the batch. Either use a common "
            "observation grid or use the discrete (default) SCD forward pass."
        )

    x0, theta0 = model.encoder(u)
    batch_size = u.shape[0]
    z0 = torch.cat([x0.reshape(batch_size, -1), theta0.reshape(batch_size, -1)], dim=-1)
    func = ContinuousSCDODEFunc(model, u, timestamps)
    return odeint_adjoint(func, z0, timestamps[0], method="dopri5", rtol=1e-3, atol=1e-4)


def continuous_forward(
    model: nn.Module,
    u: Tensor,
    timestamps: Tensor,
    y: Tensor | None = None,
) -> dict[str, Tensor]:
    """Run the continuous-time model and decode predictions at observation times."""
    z_traj = odeint_adjoint_rollout(model, u, timestamps)  # (T,B,n*d_x+n*n)
    z_traj = z_traj.transpose(0, 1)  # (B,T,n*d_x+n*n)
    batch_size, num_steps, _ = z_traj.shape
    num_nodes = model.config.num_nodes
    state_dim = model.config.state_dim
    x_dim = num_nodes * state_dim
    states = z_traj[:, :, :x_dim].reshape(batch_size, num_steps, num_nodes, state_dim)  # (B,T,n,d_x)
    substrates_raw = z_traj[:, :, x_dim:].reshape(batch_size, num_steps, num_nodes, num_nodes)  # (B,T,n,n)
    substrates = model.projection(substrates_raw.flatten(0, 1)).reshape(
        batch_size, num_steps, num_nodes, num_nodes
    )  # (B,T,n,n)
    pred_traj = model.readout.forward_sequence(states, substrates)  # (B,T,d_y)
    output = {"states": states, "substrates": substrates, "predictions": pred_traj}
    if y is not None:
        assert y.shape == pred_traj.shape, f"Expected y shape {pred_traj.shape}, got {y.shape}"
        output["loss"] = torch.mean((pred_traj - y).pow(2))
    return output
