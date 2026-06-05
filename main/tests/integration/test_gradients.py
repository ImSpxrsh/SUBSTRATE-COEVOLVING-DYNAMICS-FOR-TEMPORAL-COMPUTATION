import pytest
import torch

from conftest import make_small_model, run_forward


def test_alpha_beta_gamma_get_gradients():
    model = make_small_model()
    loss = run_forward(model)
    loss.backward()
    assert model.substrate_update.log_alpha.grad is not None
    assert model.substrate_update.log_beta.grad is not None
    assert model.substrate_update.log_gamma.grad is not None
    for name in ["log_alpha", "log_beta", "log_gamma"]:
        g = getattr(model.substrate_update, name).grad
        assert g.abs().item() > 1e-12, f"{name} gradient is effectively zero"


def test_encoder_gets_gradients():
    model = make_small_model()
    loss = run_forward(model)
    loss.backward()
    encoder_grads = [p.grad for p in model.encoder.parameters()]
    assert all(g is not None for g in encoder_grads)
    assert any(g.abs().max() > 1e-10 for g in encoder_grads)


def test_substrate_is_not_in_parameters():
    model = make_small_model()
    param_names = [n for n, _ in model.named_parameters()]
    substrate_names = [n for n in param_names if "theta" in n.lower() and "log" not in n.lower()]
    assert len(substrate_names) == 0, f"Substrate found in parameters: {substrate_names}"


def test_no_inplace_operations_break_autograd():
    model = make_small_model()
    try:
        loss = run_forward(model)
        loss.backward()
    except RuntimeError as e:
        if "in-place" in str(e).lower() or "version" in str(e).lower():
            pytest.fail(f"In-place operation detected: {e}")
        raise


def test_substrate_motion_positive():
    model = make_small_model()
    u = torch.randn(2, 50, 4)
    ts = torch.arange(50).float().unsqueeze(0).expand(2, -1)
    out = model(u, ts)
    theta_0 = out["substrates"][:, 0]
    theta_T = out["substrates"][:, -1]
    motion = (theta_T - theta_0).norm(dim=(-1, -2)).mean()
    assert motion.item() > 1e-6, f"Substrate not moving: M_Theta = {motion.item():.2e}"


def test_frozen_ablation_substrate_constant():
    from src.evaluation.ablations import FrozenSubstrateWrapper

    model = make_small_model()
    frozen = FrozenSubstrateWrapper(model)
    u = torch.randn(2, 20, 4)
    ts = torch.arange(20).float().unsqueeze(0).expand(2, -1)
    out = frozen(u, ts)
    for t in range(1, out["substrates"].shape[1]):
        assert torch.allclose(out["substrates"][:, 0], out["substrates"][:, t], atol=1e-6), (
            f"Frozen substrate changed at t={t}"
        )


def test_extended_ablation_forward_shapes():
    from src.evaluation.ablations import (
        FixedLearnedSubstrateModel,
        NoDiffusionWrapper,
        NoNonlocalInteractionWrapper,
        NoStructuredCorrectionWrapper,
        RandomSubstrateUpdateWrapper,
    )

    model = make_small_model()
    u = torch.randn(2, 8, 4)
    ts = torch.arange(8).float().unsqueeze(0).expand(2, -1)
    wrappers = [
        NoDiffusionWrapper(model),
        NoNonlocalInteractionWrapper(model),
        NoStructuredCorrectionWrapper(model),
        RandomSubstrateUpdateWrapper(model),
        FixedLearnedSubstrateModel(make_small_model()),
    ]
    for wrapper in wrappers:
        out = wrapper(u, ts, return_trajectories=False)
        assert out["predictions"].shape == (2, 8, 4)


def test_gradient_checkpointing_same_result():
    model_no_ckpt = make_small_model(use_grad_ckpt=False)
    model_ckpt = make_small_model(use_grad_ckpt=True)
    model_ckpt.load_state_dict(model_no_ckpt.state_dict())
    u = torch.randn(2, 30, 4)
    ts = torch.arange(30).float().unsqueeze(0).expand(2, -1)
    y = torch.randn(2, 30, 4)
    out1 = model_no_ckpt(u, ts, y)
    out2 = model_ckpt(u, ts, y)
    assert torch.allclose(out1["predictions"], out2["predictions"], atol=1e-5)
