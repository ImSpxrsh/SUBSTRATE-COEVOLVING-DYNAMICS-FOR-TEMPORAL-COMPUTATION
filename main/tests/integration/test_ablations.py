import torch

from conftest import make_small_model
from src.evaluation.ablations import FrozenFeedbackWrapper, FrozenSubstrateWrapper, NoProjectionWrapper


def test_ablation_wrappers_forward_shapes():
    model = make_small_model()
    u = torch.randn(2, 8, 4)
    timestamps = torch.arange(8).float().unsqueeze(0).expand(2, -1)
    for wrapper_cls in [FrozenSubstrateWrapper, FrozenFeedbackWrapper, NoProjectionWrapper]:
        out = wrapper_cls(model)(u, timestamps)
        assert out["predictions"].shape == (2, 8, 4)
        assert out["states"].shape[:2] == (2, 8)
        assert out["substrates"].shape == (2, 8, 8, 8)


def test_frozen_substrate_has_zero_motion():
    model = make_small_model()
    frozen = FrozenSubstrateWrapper(model)
    u = torch.randn(2, 8, 4)
    timestamps = torch.arange(8).float().unsqueeze(0).expand(2, -1)
    out = frozen(u, timestamps)
    assert torch.allclose(out["substrates"][:, 0], out["substrates"][:, -1], atol=1e-6)
