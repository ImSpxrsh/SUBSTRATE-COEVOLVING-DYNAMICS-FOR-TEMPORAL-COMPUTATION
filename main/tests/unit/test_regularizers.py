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


def test_spatial_coherence_matches_pairwise_reference():
    substrates = torch.randn(2, 3, 5, 5)
    theta_i = substrates[:, :, :, None, :]
    theta_j = substrates[:, :, None, :, :]
    reference = (theta_i - theta_j).pow(2).sum(dim=-1)
    reference = reference.sum(dim=(-1, -2)).mul(1.0 / (5 * 4)).mean()
    assert torch.allclose(spatial_coherence(substrates), reference, atol=1.0e-5)
