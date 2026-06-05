import torch

from src.model.substrate_update import SubstrateUpdate


def test_substrate_update_shape_and_gradients():
    updater = SubstrateUpdate(state_dim=6, hidden_dim=16, factored_rank=4)
    x = torch.randn(2, 5, 6, requires_grad=True)
    theta = torch.randn(2, 5, 5, requires_grad=True)
    dtheta = updater(x, theta)
    assert dtheta.shape == theta.shape
    dtheta.sum().backward()
    assert updater.log_alpha.grad is not None
    assert updater.log_beta.grad is not None
    assert updater.log_gamma.grad is not None

