import torch

from src.model.state_flow import StateFlow


def test_state_flow_shape():
    flow = StateFlow(state_dim=6, input_dim=4, hidden_dim=16)
    x = torch.randn(2, 5, 6)
    theta = torch.randn(2, 5, 5)
    u = torch.randn(2, 4)
    dx = flow(x, theta, u)
    assert dx.shape == x.shape

