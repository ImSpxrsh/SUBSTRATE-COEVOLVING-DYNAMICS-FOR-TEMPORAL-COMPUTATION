"""Ablation wrappers for substrate co-evolution."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class FrozenSubstrateWrapper(nn.Module):
    """Run the state dynamics while holding Theta_t = Theta_0 for all t."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, u: Tensor, timestamps: Tensor, y: Tensor | None = None) -> dict[str, Tensor]:
        assert u.ndim == 3, f"Expected u shape (B,T,d_u), got {u.shape}"
        batch_size, num_steps, _ = u.shape
        x, theta0 = self.model.encoder(u)  # (B,n,d_x), (B,n,n)
        theta = theta0
        states = [x]
        substrates = [theta0]
        predictions = [self.model.readout(x, theta0)]
        for step in range(num_steps - 1):
            dt = timestamps[:, step + 1] - timestamps[:, step]  # (B,)
            u_t = u[:, step]  # (B,d_u)
            dx = self.model.state_flow(x, theta0, u_t)  # (B,n,d_x)
            x = x + dt.view(batch_size, 1, 1) * dx  # (B,n,d_x)
            theta = theta0
            states.append(x)
            substrates.append(theta)
            predictions.append(self.model.readout(x, theta))
        output = {
            "states": torch.stack(states, dim=1),
            "substrates": torch.stack(substrates, dim=1),
            "predictions": torch.stack(predictions, dim=1),
        }
        if y is not None:
            output["loss"] = torch.mean((output["predictions"] - y).pow(2))
        return output


class FrozenFeedbackWrapper(nn.Module):
    """Update Theta without letting the current state feed back into G."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, u: Tensor, timestamps: Tensor, y: Tensor | None = None) -> dict[str, Tensor]:
        assert u.ndim == 3, f"Expected u shape (B,T,d_u), got {u.shape}"
        batch_size, num_steps, _ = u.shape
        x, theta = self.model.encoder(u)  # (B,n,d_x), (B,n,n)
        feedback_state = x.detach()  # (B,n,d_x)
        states = [x]
        substrates = [theta]
        predictions = [self.model.readout(x, theta)]
        for step in range(num_steps - 1):
            dt = timestamps[:, step + 1] - timestamps[:, step]  # (B,)
            u_t = u[:, step]  # (B,d_u)
            dx = self.model.state_flow(x, theta, u_t)  # (B,n,d_x)
            dtheta = self.model.substrate_update(feedback_state, theta, u_t)  # (B,n,n)
            x = x + dt.view(batch_size, 1, 1) * dx  # (B,n,d_x)
            theta = self.model.projection(theta + dt.view(batch_size, 1, 1) * dtheta)  # (B,n,n)
            states.append(x)
            substrates.append(theta)
            predictions.append(self.model.readout(x, theta))
        output = {
            "states": torch.stack(states, dim=1),
            "substrates": torch.stack(substrates, dim=1),
            "predictions": torch.stack(predictions, dim=1),
        }
        if y is not None:
            output["loss"] = torch.mean((output["predictions"] - y).pow(2))
        return output


class NoProjectionWrapper(nn.Module):
    """Run the coupled update with Pi_S replaced by the identity map."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, u: Tensor, timestamps: Tensor, y: Tensor | None = None) -> dict[str, Tensor]:
        assert u.ndim == 3, f"Expected u shape (B,T,d_u), got {u.shape}"
        batch_size, num_steps, _ = u.shape
        x, theta = self.model.encoder(u)  # (B,n,d_x), (B,n,n)
        states = [x]
        substrates = [theta]
        predictions = [self.model.readout(x, theta)]
        for step in range(num_steps - 1):
            dt = timestamps[:, step + 1] - timestamps[:, step]  # (B,)
            u_t = u[:, step]  # (B,d_u)
            dx = self.model.state_flow(x, theta, u_t)  # (B,n,d_x)
            dtheta = self.model.substrate_update(x, theta, u_t)  # (B,n,n)
            x = x + dt.view(batch_size, 1, 1) * dx  # (B,n,d_x)
            theta = theta + dt.view(batch_size, 1, 1) * dtheta  # (B,n,n)
            states.append(x)
            substrates.append(theta)
            predictions.append(self.model.readout(x, theta))
        output = {
            "states": torch.stack(states, dim=1),
            "substrates": torch.stack(substrates, dim=1),
            "predictions": torch.stack(predictions, dim=1),
        }
        if y is not None:
            output["loss"] = torch.mean((output["predictions"] - y).pow(2))
        return output
