"""Discrete substrate co-evolution model."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .encoder import InitialConditionEncoder
from .projection import ProjectionOperator
from .readout import Readout
from .state_flow import StateFlow
from .substrate_update import SubstrateUpdate


@dataclass
class SCDConfig:
    input_dim: int
    output_dim: int
    num_nodes: int = 32
    state_dim: int = 64
    hidden_dim: int = 128
    window_size: int = 10
    projection_mode: str = "symmetric"
    substrate_init_mode: str = "low_rank"
    low_rank_r: int = 8
    readout_mode: str = "state_and_substrate"
    use_continuous_time: bool = False
    dt: float = 0.1
    use_gradient_checkpointing: bool = True
    interaction_temperature_init: float | None = None
    diffusion_weight_init: float = 0.1
    update_mode: str = "attention"
    log_alpha_init: float = -2.303
    log_beta_init: float = -4.605
    log_gamma_init: float = -2.996
    factored_rank: int = 16
    use_factored_s: bool = True
    eps_spd: float = 1.0e-4
    topk_k: int = 8
    topk_tau: float = 50.0


class SCDModel(nn.Module):
    """Unroll x_{k+1}=x_k+dt F and Theta_{k+1}=Pi(Theta_k+dt G)."""

    def __init__(self, config: SCDConfig | dict) -> None:
        super().__init__()
        if isinstance(config, dict):
            config = SCDConfig(**config)
        self.config = config

        self.projection = ProjectionOperator(
            mode=config.projection_mode,
            eps=config.eps_spd,
            k=config.topk_k,
            tau=config.topk_tau,
        )
        self.encoder = InitialConditionEncoder(
            input_dim=config.input_dim,
            state_dim=config.state_dim,
            num_nodes=config.num_nodes,
            hidden_dim=config.hidden_dim,
            window_size=config.window_size,
            substrate_init_mode=config.substrate_init_mode,
            low_rank_r=config.low_rank_r,
            projection=self.projection,
        )
        init_tau = config.interaction_temperature_init
        if init_tau is None:
            init_tau = float(config.num_nodes) ** 0.5
        self.state_flow = StateFlow(
            state_dim=config.state_dim,
            input_dim=config.input_dim,
            hidden_dim=config.hidden_dim,
            diffusion_weight_init=config.diffusion_weight_init,
            interaction_temperature_init=init_tau,
        )
        self.substrate_update = SubstrateUpdate(
            state_dim=config.state_dim,
            hidden_dim=config.hidden_dim,
            update_mode=config.update_mode,
            log_alpha_init=config.log_alpha_init,
            log_beta_init=config.log_beta_init,
            log_gamma_init=config.log_gamma_init,
            factored_rank=config.factored_rank,
            use_factored_s=config.use_factored_s,
        )
        self.readout = Readout(
            state_dim=config.state_dim,
            output_dim=config.output_dim,
            hidden_dim=config.hidden_dim,
            mode=config.readout_mode,
        )

    def _step(self, x: Tensor, theta: Tensor, u_t: Tensor, dt: Tensor) -> tuple[Tensor, Tensor]:
        batch_size, num_nodes, state_dim = x.shape
        assert theta.shape == (batch_size, num_nodes, num_nodes), (
            f"Expected theta shape ({batch_size},{num_nodes},{num_nodes}), got {theta.shape}"
        )
        assert u_t.shape == (batch_size, self.config.input_dim), (
            f"Expected u_t shape ({batch_size},{self.config.input_dim}), got {u_t.shape}"
        )
        assert dt.shape == (batch_size,), f"Expected dt shape (B,), got {dt.shape}"

        # Continuous vector fields evaluated at the current coupled state.
        dx = self.state_flow(x, theta, u_t)  # (B, n, d_x)
        dtheta = self.substrate_update(x, theta, u_t)  # (B, n, n)

        # Irregular timestamp update: dt is per sample and broadcasts over
        # node and feature axes for x and over both substrate axes for Theta.
        dt_x = dt.view(batch_size, 1, 1)  # (B, 1, 1)
        dt_theta = dt.view(batch_size, 1, 1)  # (B, 1, 1)
        x_new = x + dt_x * dx  # (B, n, d_x)
        theta_raw = theta + dt_theta * dtheta  # (B, n, n)
        theta_new = self.projection(theta_raw)  # (B, n, n)
        return x_new, theta_new

    def forward(
        self,
        u: Tensor,
        timestamps: Tensor,
        y: Tensor | None = None,
        return_trajectories: bool = True,
    ) -> dict[str, Tensor]:
        assert u.ndim == 3, f"Expected u shape (B, T, d_u), got {u.shape}"
        batch_size, num_steps, input_dim = u.shape
        assert input_dim == self.config.input_dim, f"Expected input dim {self.config.input_dim}, got {input_dim}"
        assert timestamps.shape == (batch_size, num_steps), (
            f"Expected timestamps shape ({batch_size},{num_steps}), got {timestamps.shape}"
        )
        assert num_steps >= 1, f"Expected at least one time step, got {num_steps}"
        if self.config.use_continuous_time:
            from .continuous_time import continuous_forward

            return continuous_forward(self, u, timestamps, y)

        # Checkpointing saves training memory, but only adds overhead during
        # no-grad evaluation/inference.
        use_ckpt = (
            self.training
            and torch.is_grad_enabled()
            and self.config.use_gradient_checkpointing
            and num_steps > 20
        )

        # Initial conditions are differentiable functions of u, not parameters.
        x, theta = self.encoder(u)  # (B, n, d_x), (B, n, n)

        if return_trajectories:
            states = [x]
            substrates = [theta]
        else:
            predictions = [self.readout(x, theta)]
            # Streaming eval: track only the previous substrate for motion.
            theta_prev = theta
            motion_accum = theta.new_zeros(())

        deltas = timestamps[:, 1:] - timestamps[:, :-1]  # (B,T-1)
        for step in range(num_steps - 1):
            dt = deltas[:, step]  # (B,)
            u_t = u[:, step]  # (B, d_u)
            if use_ckpt:
                x, theta = checkpoint(self._step, x, theta, u_t, dt, use_reentrant=False)
            else:
                x, theta = self._step(x, theta, u_t, dt)
            if return_trajectories:
                states.append(x)
                substrates.append(theta)
            else:
                predictions.append(self.readout(x, theta))
                diff = theta - theta_prev
                motion_accum = motion_accum + diff.pow(2).sum(dim=(-1, -2)).mean().sqrt()
                theta_prev = theta

        if return_trajectories:
            state_traj = torch.stack(states, dim=1)  # (B, T, n, d_x)
            substrate_traj = torch.stack(substrates, dim=1)  # (B, T, n, n)
            pred_traj = self.readout.forward_sequence(state_traj, substrate_traj)  # (B,T,d_y)
            output: dict[str, Tensor] = {
                "states": state_traj,
                "substrates": substrate_traj,
                "predictions": pred_traj,
            }
        else:
            pred_traj = torch.stack(predictions, dim=1)  # (B, T, d_y)
            n_intervals = max(num_steps - 1, 1)
            output = {
                "predictions": pred_traj,
                "substrate_motion_scalar": motion_accum / n_intervals,
            }

        if y is not None:
            assert y.shape == pred_traj.shape, f"Expected y shape {pred_traj.shape}, got {y.shape}"
            output["loss"] = torch.mean((pred_traj - y).pow(2))
        return output
