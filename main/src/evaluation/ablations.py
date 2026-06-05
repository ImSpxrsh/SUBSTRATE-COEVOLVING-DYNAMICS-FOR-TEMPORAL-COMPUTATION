"""Ablation wrappers for substrate co-evolution."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class FrozenSubstrateWrapper(nn.Module):
    """Run the state dynamics while holding Theta_t = Theta_0 for all t."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        u: Tensor,
        timestamps: Tensor,
        y: Tensor | None = None,
        return_trajectories: bool = True,
    ) -> dict[str, Tensor]:
        assert u.ndim == 3, f"Expected u shape (B,T,d_u), got {u.shape}"
        batch_size, num_steps, _ = u.shape
        x, theta0 = self.model.encoder(u)  # (B,n,d_x), (B,n,n)
        theta = theta0
        predictions = [self.model.readout(x, theta0)]
        if return_trajectories:
            states = [x]
            substrates = [theta0]
        for step in range(num_steps - 1):
            dt = timestamps[:, step + 1] - timestamps[:, step]  # (B,)
            u_t = u[:, step]  # (B,d_u)
            dx = self.model.state_flow(x, theta0, u_t)  # (B,n,d_x)
            x = x + dt.view(batch_size, 1, 1) * dx  # (B,n,d_x)
            theta = theta0
            predictions.append(self.model.readout(x, theta))
            if return_trajectories:
                states.append(x)
                substrates.append(theta)
        pred_traj = torch.stack(predictions, dim=1)
        if return_trajectories:
            output = {
                "states": torch.stack(states, dim=1),
                "substrates": torch.stack(substrates, dim=1),
                "predictions": pred_traj,
            }
        else:
            output = {
                "predictions": pred_traj,
                "substrate_motion_scalar": pred_traj.new_zeros(()),
            }
        if y is not None:
            output["loss"] = torch.mean((output["predictions"] - y).pow(2))
        return output


class FrozenFeedbackWrapper(nn.Module):
    """Update Theta without letting the current state feed back into G."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        u: Tensor,
        timestamps: Tensor,
        y: Tensor | None = None,
        return_trajectories: bool = True,
    ) -> dict[str, Tensor]:
        assert u.ndim == 3, f"Expected u shape (B,T,d_u), got {u.shape}"
        batch_size, num_steps, _ = u.shape
        x, theta = self.model.encoder(u)  # (B,n,d_x), (B,n,n)
        feedback_state = x.detach()  # (B,n,d_x)
        predictions = [self.model.readout(x, theta)]
        if return_trajectories:
            states = [x]
            substrates = [theta]
        else:
            theta_prev = theta
            motion_accum = theta.new_zeros(())
        for step in range(num_steps - 1):
            dt = timestamps[:, step + 1] - timestamps[:, step]  # (B,)
            u_t = u[:, step]  # (B,d_u)
            dx = self.model.state_flow(x, theta, u_t)  # (B,n,d_x)
            dtheta = self.model.substrate_update(feedback_state, theta, u_t)  # (B,n,n)
            x = x + dt.view(batch_size, 1, 1) * dx  # (B,n,d_x)
            theta = self.model.projection(theta + dt.view(batch_size, 1, 1) * dtheta)  # (B,n,n)
            predictions.append(self.model.readout(x, theta))
            if return_trajectories:
                states.append(x)
                substrates.append(theta)
            else:
                diff = theta - theta_prev
                motion_accum = motion_accum + diff.pow(2).sum(dim=(-1, -2)).mean().sqrt()
                theta_prev = theta
        pred_traj = torch.stack(predictions, dim=1)
        if return_trajectories:
            output = {
                "states": torch.stack(states, dim=1),
                "substrates": torch.stack(substrates, dim=1),
                "predictions": pred_traj,
            }
        else:
            output = {
                "predictions": pred_traj,
                "substrate_motion_scalar": motion_accum / max(num_steps - 1, 1),
            }
        if y is not None:
            output["loss"] = torch.mean((output["predictions"] - y).pow(2))
        return output


class NoProjectionWrapper(nn.Module):
    """Run the coupled update with Pi_S replaced by the identity map."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        u: Tensor,
        timestamps: Tensor,
        y: Tensor | None = None,
        return_trajectories: bool = True,
    ) -> dict[str, Tensor]:
        assert u.ndim == 3, f"Expected u shape (B,T,d_u), got {u.shape}"
        batch_size, num_steps, _ = u.shape
        x, theta = self.model.encoder(u)  # (B,n,d_x), (B,n,n)
        predictions = [self.model.readout(x, theta)]
        if return_trajectories:
            states = [x]
            substrates = [theta]
        else:
            theta_prev = theta
            motion_accum = theta.new_zeros(())
        for step in range(num_steps - 1):
            dt = timestamps[:, step + 1] - timestamps[:, step]  # (B,)
            u_t = u[:, step]  # (B,d_u)
            dx = self.model.state_flow(x, theta, u_t)  # (B,n,d_x)
            dtheta = self.model.substrate_update(x, theta, u_t)  # (B,n,n)
            x = x + dt.view(batch_size, 1, 1) * dx  # (B,n,d_x)
            theta = theta + dt.view(batch_size, 1, 1) * dtheta  # (B,n,n)
            predictions.append(self.model.readout(x, theta))
            if return_trajectories:
                states.append(x)
                substrates.append(theta)
            else:
                diff = theta - theta_prev
                motion_accum = motion_accum + diff.pow(2).sum(dim=(-1, -2)).mean().sqrt()
                theta_prev = theta
        pred_traj = torch.stack(predictions, dim=1)
        if return_trajectories:
            output = {
                "states": torch.stack(states, dim=1),
                "substrates": torch.stack(substrates, dim=1),
                "predictions": pred_traj,
            }
        else:
            output = {
                "predictions": pred_traj,
                "substrate_motion_scalar": motion_accum / max(num_steps - 1, 1),
            }
        if y is not None:
            output["loss"] = torch.mean((output["predictions"] - y).pow(2))
        return output


class ParameterOverrideWrapper(nn.Module):
    """Evaluate a trained SCD model with one scalar mechanism disabled."""

    def __init__(self, model: nn.Module, parameter_path: str, value: float) -> None:
        super().__init__()
        self.model = model
        self.parameter_path = parameter_path
        self.value = float(value)

    def _parameter(self) -> nn.Parameter:
        target = self.model
        parts = self.parameter_path.split(".")
        for part in parts[:-1]:
            target = getattr(target, part)
        return getattr(target, parts[-1])

    def forward(
        self,
        u: Tensor,
        timestamps: Tensor,
        y: Tensor | None = None,
        return_trajectories: bool = True,
    ) -> dict[str, Tensor]:
        param = self._parameter()
        original = param.detach().clone()
        try:
            with torch.no_grad():
                param.fill_(self.value)
            return self.model(u, timestamps, y, return_trajectories=return_trajectories)
        finally:
            with torch.no_grad():
                param.copy_(original)


class NoDiffusionWrapper(ParameterOverrideWrapper):
    """Disable graph diffusion in the state flow."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__(model, "state_flow.log_diffusion_weight", -20.0)


class NoNonlocalInteractionWrapper(ParameterOverrideWrapper):
    """Disable nonlocal substrate-mediated interactions in the state flow."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__(model, "state_flow.log_interaction_temperature", 20.0)


class NoStructuredCorrectionWrapper(ParameterOverrideWrapper):
    """Disable the S[x,Theta] structured correction term in G."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__(model, "substrate_update.log_gamma", -20.0)


class RandomSubstrateUpdateWrapper(nn.Module):
    """Replace learned substrate updates with random projected perturbations."""

    def __init__(self, model: nn.Module, scale: float = 0.01) -> None:
        super().__init__()
        self.model = model
        self.scale = scale

    def forward(
        self,
        u: Tensor,
        timestamps: Tensor,
        y: Tensor | None = None,
        return_trajectories: bool = True,
    ) -> dict[str, Tensor]:
        assert u.ndim == 3, f"Expected u shape (B,T,d_u), got {u.shape}"
        batch_size, num_steps, _ = u.shape
        x, theta = self.model.encoder(u)
        predictions = [self.model.readout(x, theta)]
        if return_trajectories:
            states = [x]
            substrates = [theta]
        else:
            theta_prev = theta
            motion_accum = theta.new_zeros(())
        for step in range(num_steps - 1):
            dt = timestamps[:, step + 1] - timestamps[:, step]
            u_t = u[:, step]
            dx = self.model.state_flow(x, theta, u_t)
            noise_scale = theta.detach().std(dim=(-1, -2), keepdim=True).clamp(min=1.0e-3)
            dtheta = torch.randn_like(theta) * noise_scale * self.scale
            x = x + dt.view(batch_size, 1, 1) * dx
            theta = self.model.projection(theta + dt.view(batch_size, 1, 1) * dtheta)
            predictions.append(self.model.readout(x, theta))
            if return_trajectories:
                states.append(x)
                substrates.append(theta)
            else:
                diff = theta - theta_prev
                motion_accum = motion_accum + diff.pow(2).sum(dim=(-1, -2)).mean().sqrt()
                theta_prev = theta
        pred_traj = torch.stack(predictions, dim=1)
        if return_trajectories:
            output = {
                "states": torch.stack(states, dim=1),
                "substrates": torch.stack(substrates, dim=1),
                "predictions": pred_traj,
            }
        else:
            output = {
                "predictions": pred_traj,
                "substrate_motion_scalar": motion_accum / max(num_steps - 1, 1),
            }
        if y is not None:
            output["loss"] = torch.mean((output["predictions"] - y).pow(2))
        return output


class FixedLearnedSubstrateModel(nn.Module):
    """Trainable ablation with one global learned substrate and no G update."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        n = model.config.num_nodes
        self.learned_theta = nn.Parameter(torch.eye(n) * 0.1)

    def forward(
        self,
        u: Tensor,
        timestamps: Tensor,
        y: Tensor | None = None,
        return_trajectories: bool = True,
    ) -> dict[str, Tensor]:
        assert u.ndim == 3, f"Expected u shape (B,T,d_u), got {u.shape}"
        batch_size, num_steps, _ = u.shape
        x, _ = self.model.encoder(u)
        theta = self.model.projection(self.learned_theta).unsqueeze(0).expand(batch_size, -1, -1)
        predictions = [self.model.readout(x, theta)]
        if return_trajectories:
            states = [x]
            substrates = [theta]
        for step in range(num_steps - 1):
            dt = timestamps[:, step + 1] - timestamps[:, step]
            u_t = u[:, step]
            dx = self.model.state_flow(x, theta, u_t)
            x = x + dt.view(batch_size, 1, 1) * dx
            predictions.append(self.model.readout(x, theta))
            if return_trajectories:
                states.append(x)
                substrates.append(theta)
        pred_traj = torch.stack(predictions, dim=1)
        if return_trajectories:
            output = {
                "states": torch.stack(states, dim=1),
                "substrates": torch.stack(substrates, dim=1),
                "predictions": pred_traj,
            }
        else:
            output = {
                "predictions": pred_traj,
                "substrate_motion_scalar": pred_traj.new_zeros(()),
            }
        if y is not None:
            output["loss"] = torch.mean((output["predictions"] - y).pow(2))
        return output
