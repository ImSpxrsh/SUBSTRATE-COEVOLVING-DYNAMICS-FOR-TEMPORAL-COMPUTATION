import torch

from src.training.regularizers import spatial_coherence, state_smoothness, substrate_smoothness, total_substrate_motion


def test_regularizers_are_scalar():
    states = torch.randn(2, 5, 4, 3)
    substrates = torch.randn(2, 5, 4, 4)
    assert state_smoothness(states).shape == ()
    assert substrate_smoothness(substrates).shape == ()
    assert spatial_coherence(substrates).shape == ()
    assert total_substrate_motion(substrates).shape == ()


def test_regularizers_accept_irregular_dt():
    states = torch.randn(2, 5, 4, 3)
    substrates = torch.randn(2, 5, 4, 4)
    dt = torch.rand(2, 4) + 0.1
    assert state_smoothness(states, dt=dt).shape == ()
    assert substrate_smoothness(substrates, dt=dt).shape == ()
