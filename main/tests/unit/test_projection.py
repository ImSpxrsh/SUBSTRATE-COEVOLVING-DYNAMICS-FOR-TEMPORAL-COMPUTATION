import torch

from src.model.projection import ProjectionOperator


def test_symmetric_projection_correctness():
    theta = torch.randn(4, 8, 8)
    proj = ProjectionOperator("symmetric")
    out = proj(theta)
    assert torch.allclose(out, out.transpose(-1, -2), atol=1e-6)


def test_spd_projection_positive_definite():
    theta = torch.randn(4, 8, 8)
    proj = ProjectionOperator("spd", eps=1e-4)
    out = proj(theta)
    eigenvalues = torch.linalg.eigvalsh(out)
    assert eigenvalues.min() > 0, f"Min eigenvalue: {eigenvalues.min()}"


def test_spd_projection_handles_nan_input():
    theta = torch.randn(4, 8, 8)
    theta[0, 0, 0] = float("nan")
    proj = ProjectionOperator("spd", eps=1e-4)
    out = proj(theta)
    assert not torch.isnan(out).any()


def test_spd_projection_gradient_flows():
    theta = torch.randn(4, 8, 8, requires_grad=True)
    proj = ProjectionOperator("spd", eps=1e-4)
    out = proj(theta)
    loss = out.sum()
    loss.backward()
    assert theta.grad is not None
    assert not torch.isnan(theta.grad).any()
    assert theta.grad.abs().max() > 1e-10


def test_normalized_projection_rows_sum_to_one():
    theta = torch.randn(4, 8, 8)
    proj = ProjectionOperator("normalized")
    out = proj(theta)
    row_sums = out.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)


def test_sparse_topk_projection_sparsity():
    k = 3
    theta = torch.randn(4, 8, 8)
    proj = ProjectionOperator("sparse_topk", k=k, tau=100.0)
    out = proj(theta)
    near_zero = (out.abs() < 0.01).float().sum(dim=-1)
    assert near_zero.mean() > (8 - k - 1)


def test_all_projections_preserve_batch_shape():
    for mode in ["symmetric", "spd", "normalized", "sparse_topk", "none"]:
        theta = torch.randn(3, 5, 12, 12)
        proj = ProjectionOperator(mode, eps=1e-4, k=4)
        out = proj(theta)
        assert out.shape == theta.shape, f"Shape mismatch for mode {mode}"

