import torch

from conftest import make_small_model


def test_full_forward_outputs_shapes():
    model = make_small_model()
    u = torch.randn(3, 9, 4)
    ts = torch.arange(9).float().unsqueeze(0).expand(3, -1)
    out = model(u, ts)
    assert out["states"].shape == (3, 9, 8, 16)
    assert out["substrates"].shape == (3, 9, 8, 8)
    assert out["predictions"].shape == (3, 9, 4)

