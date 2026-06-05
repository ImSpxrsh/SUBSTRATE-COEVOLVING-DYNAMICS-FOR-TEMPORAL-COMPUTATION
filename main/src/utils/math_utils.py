"""Mathematical tensor utilities for substrate co-evolution.

This module contains the phase-0 mathematical primitives used by the
projection, state-flow, substrate-update, and training regularizer modules.
Every function is written as a differentiable PyTorch operation unless the
mathematical predicate is inherently boolean, as in ``is_spd``.
"""

from __future__ import annotations

import math
import warnings

import torch
from torch import Tensor, nn


DEFAULT_SPD_EPS = 1.0e-4
DEFAULT_DEGREE_EPS = 1.0e-8
DEFAULT_SYMMETRY_ATOL = 1.0e-6
DEFAULT_POSITIVE_ATOL = 0.0
DEFAULT_RECURSION_MULTIPLIER = 10.0


def _square_eye_like(matrix: Tensor) -> Tensor:
    """Return an identity matrix matching the final two dimensions.

    Mathematical definition:
        I_n is the multiplicative identity in R^{n x n}.

    PyTorch implementation note:
        The identity is allocated with the same device and dtype as the input
        matrix so it can be safely combined with CPU, GPU, float32, float64,
        or mixed precision tensors.
    """
    assert matrix.ndim >= 2, f"Expected matrix with at least 2 dims, got {matrix.shape}"
    n_rows = matrix.shape[-2]
    n_cols = matrix.shape[-1]
    assert n_rows == n_cols, f"Expected square matrix, got {matrix.shape}"

    # Identity matrix: I in R^{n x n}, broadcastable across batch dimensions.
    eye = torch.eye(n_rows, device=matrix.device, dtype=matrix.dtype)  # (n, n)
    return eye


def sym(theta: Tensor) -> Tensor:
    """Project a matrix onto the symmetric subspace.

    Mathematical definition:
        sym(Theta) = (Theta + Theta^T) / 2.

    This is the orthogonal projection onto symmetric matrices under the
    Frobenius inner product <A,B>_F = tr(A^T B).

    PyTorch implementation note:
        ``transpose(-1, -2)`` preserves arbitrary leading batch dimensions, so
        inputs shaped ``(..., n, n)`` return tensors shaped ``(..., n, n)``.
    """
    assert theta.ndim >= 2, f"Expected theta with at least 2 dims, got {theta.shape}"
    n_rows = theta.shape[-2]
    n_cols = theta.shape[-1]
    assert n_rows == n_cols, f"Expected square theta, got {theta.shape}"

    # Symmetric projection: Theta_sym = (Theta + Theta^T) / 2 with shape (..., n, n).
    theta_sym = (theta + theta.transpose(-1, -2)) / 2
    return theta_sym


def is_spd(
    theta: Tensor,
    positive_atol: float = DEFAULT_POSITIVE_ATOL,
    symmetry_atol: float = DEFAULT_SYMMETRY_ATOL,
) -> Tensor:
    """Check whether each matrix is symmetric positive definite.

    Mathematical definition:
        Theta is SPD iff Theta = Theta^T and lambda_min(Theta) > 0.

    PyTorch implementation note:
        ``torch.linalg.eigvalsh`` is used because the input is mathematically
        symmetric, producing real eigenvalues for every matrix in the batch.
        The return value has shape ``theta.shape[:-2]`` and dtype ``bool``.
    """
    assert theta.ndim >= 2, f"Expected theta with at least 2 dims, got {theta.shape}"
    n_rows = theta.shape[-2]
    n_cols = theta.shape[-1]
    assert n_rows == n_cols, f"Expected square theta, got {theta.shape}"

    # Symmetry predicate: ||Theta - Theta^T||_max <= atol with shape (...).
    symmetric = torch.isclose(
        theta,
        theta.transpose(-1, -2),
        atol=symmetry_atol,
        rtol=0.0,
    ).all(dim=(-1, -2))

    # Eigenvalue predicate: lambda_min(Theta) > positive_atol with shape (...).
    eigenvalues = torch.linalg.eigvalsh(theta)  # (..., n)
    positive = eigenvalues.min(dim=-1).values > positive_atol  # (...)

    # SPD predicate: both symmetry and strict eigenvalue positivity must hold.
    return symmetric & positive


def spd_project(
    theta: Tensor,
    eps: float = DEFAULT_SPD_EPS,
    debug: bool = False,
    _recursed: bool = False,
) -> Tensor:
    """Project a matrix onto the epsilon-floored SPD cone.

    Mathematical definition:
        Let Theta_sym = (Theta + Theta^T) / 2 = V diag(lambda) V^T.
        Pi_SPD(Theta) = V diag(max(lambda_i, eps)) V^T.

    This is the Frobenius-nearest projection onto the positive semidefinite
    cone with an eigenvalue floor eps > 0. PyTorch's autograd differentiates
    through ``torch.linalg.eigh`` and the eigenvalue clamp.

    PyTorch implementation note:
        The input and output both have shape ``(..., n, n)``. NaN inputs and
        rare LAPACK failures are handled without changing device or dtype.
    """
    assert theta.ndim >= 2, f"Expected theta with at least 2 dims, got {theta.shape}"
    n_rows = theta.shape[-2]
    n_cols = theta.shape[-1]
    assert n_rows == n_cols, f"Expected square theta, got {theta.shape}"
    assert eps > 0.0, f"SPD eigenvalue floor eps must be positive, got {eps}"

    # First orthogonally project to symmetric matrices because the SPD cone
    # is a subset of the symmetric matrix space.
    theta_sym = sym(theta)  # (..., n, n)

    # NaN guard: eigendecomposition is undefined for NaN entries, so replace
    # invalid values by zero and add eps * I to preserve strict positivity.
    if torch.isnan(theta_sym).any():
        eye = _square_eye_like(theta_sym)  # (n, n)
        theta_clean = theta_sym.nan_to_num(0.0)  # (..., n, n)
        return theta_clean + eps * eye  # (..., n, n)

    try:
        # Spectral theorem: a real symmetric matrix decomposes as
        # Theta_sym = V diag(lambda) V^T with orthonormal eigenvectors V.
        eigenvalues, eigenvectors = torch.linalg.eigh(theta_sym)  # (..., n), (..., n, n)

        # Epsilon floor: lambda_i^+ = max(lambda_i, eps) enforces strict
        # positive definiteness while preserving eigenvectors.
        eigenvalues_clamped = eigenvalues.clamp(min=eps)  # (..., n)

        # Reconstruction: V diag(lambda^+) V^T. Multiplying V by
        # lambda.unsqueeze(-2) is exactly V @ diag(lambda) in batched form.
        theta_spd = (
            eigenvectors * eigenvalues_clamped.unsqueeze(-2)
        ) @ eigenvectors.transpose(-1, -2)  # (..., n, n)

        # Numerical cleanup: floating point reconstruction can introduce tiny
        # antisymmetric residuals, so project back to the symmetric subspace.
        theta_spd = sym(theta_spd)  # (..., n, n)

        if debug:
            # Verification: lambda_min should remain above eps / 2 after
            # reconstruction; if it does not, retry once with a larger floor.
            min_eigenvalue = torch.linalg.eigvalsh(theta_spd).min()  # scalar
            if bool(min_eigenvalue <= eps / 2) and not _recursed:
                larger_eps = eps * DEFAULT_RECURSION_MULTIPLIER
                return spd_project(theta, eps=larger_eps, debug=debug, _recursed=True)
            assert bool(min_eigenvalue > 0.0), (
                f"SPD projection failed: min_eig={min_eigenvalue}"
            )

        return theta_spd

    except RuntimeError as error:
        # LAPACK fallback: if eigh fails for an ill-conditioned symmetric
        # matrix, shifting by eps * I moves eigenvalues uniformly upward.
        warnings.warn(f"eigh failed: {error}. Using fallback Theta_sym + eps * I")
        eye = _square_eye_like(theta_sym)  # (n, n)
        return theta_sym + eps * eye  # (..., n, n)


def log_param(
    init_value: float,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> nn.Parameter:
    """Create a log-parameterized positive scalar.

    Mathematical definition:
        For a strictly positive scalar a > 0, optimize rho = log(a) and recover
        a = exp(rho). This maps R to R_{>0} smoothly.

    PyTorch implementation note:
        The returned ``nn.Parameter`` stores ``log(init_value)`` as a scalar
        tensor. Modules should call ``parameter.exp()`` inside ``forward``.
    """
    assert init_value > 0.0, f"Initial positive parameter must be > 0, got {init_value}"

    # Scalar rho = log(init_value) with shape () for log-parameterization.
    value = torch.tensor(math.log(init_value), dtype=dtype, device=device)  # ()
    return nn.Parameter(value)


def normalized_laplacian(
    theta: Tensor,
    degree_eps: float = DEFAULT_DEGREE_EPS,
) -> Tensor:
    """Compute the symmetric normalized graph Laplacian of a substrate.

    Mathematical definition:
        A = (Theta + Theta^T) / 2,
        D_ii = sum_j |A_ij|,
        L = I - D^{-1/2} A D^{-1/2}.

    The diffusion term uses ``-L x`` because graph diffusion follows the
    Laplacian and the negative sign drives states toward neighbor averages.

    PyTorch implementation note:
        The input and output both have shape ``(..., n, n)``. Absolute degree
        weights stabilize signed substrates while preserving differentiability
        almost everywhere through ``abs``.
    """
    assert theta.ndim >= 2, f"Expected theta with at least 2 dims, got {theta.shape}"
    n_rows = theta.shape[-2]
    n_cols = theta.shape[-1]
    assert n_rows == n_cols, f"Expected square theta, got {theta.shape}"
    assert degree_eps > 0.0, f"Degree floor must be positive, got {degree_eps}"

    adjacency_normalized = normalized_adjacency(theta, degree_eps=degree_eps)  # (..., n, n)

    # Normalized graph Laplacian: L = I - D^{-1/2} A D^{-1/2}.
    eye = _square_eye_like(theta)  # (n, n)
    laplacian = eye - adjacency_normalized  # (..., n, n)
    return laplacian


def normalized_adjacency(
    theta: Tensor,
    degree_eps: float = DEFAULT_DEGREE_EPS,
) -> Tensor:
    """Compute D^{-1/2} A D^{-1/2} for the symmetrized substrate."""
    assert theta.ndim >= 2, f"Expected theta with at least 2 dims, got {theta.shape}"
    n_rows = theta.shape[-2]
    n_cols = theta.shape[-1]
    assert n_rows == n_cols, f"Expected square theta, got {theta.shape}"
    assert degree_eps > 0.0, f"Degree floor must be positive, got {degree_eps}"

    adjacency = sym(theta)  # (..., n, n)
    degree = adjacency.abs().sum(dim=-1).clamp(min=degree_eps)  # (..., n)
    degree_inv_sqrt = degree.rsqrt()  # (..., n)
    return adjacency * degree_inv_sqrt.unsqueeze(-1) * degree_inv_sqrt.unsqueeze(-2)


def frobenius_norm(tensor: Tensor, squared: bool = False) -> Tensor:
    """Compute the Frobenius norm over the final two tensor dimensions.

    Mathematical definition:
        ||A||_F = sqrt(sum_{i,j} A_ij^2), and ||A||_F^2 = sum_{i,j} A_ij^2.

    PyTorch implementation note:
        For inputs shaped ``(..., m, n)``, the result has shape ``...``.
        ``squared=True`` returns the exact squared Frobenius norm without the
        square root, which is useful for integral regularizers.
    """
    assert tensor.ndim >= 2, f"Expected tensor with at least 2 dims, got {tensor.shape}"

    # Squared Frobenius norm: sum over matrix axes with shape (...).
    norm_squared = tensor.pow(2).sum(dim=(-1, -2))  # (...)

    if squared:
        return norm_squared

    # Frobenius norm: sqrt(||A||_F^2) with shape (...).
    norm = norm_squared.sqrt()  # (...)
    return norm


def substrate_motion(substrates: Tensor, squared: bool = False) -> Tensor:
    """Measure temporal substrate motion by finite differences.

    Mathematical definition:
        M_Theta = mean_{B,T-1} ||Theta_{k+1} - Theta_k||_F.
        If ``squared=True``, compute the mean squared Frobenius motion instead.

    This is the discrete motion functional used to verify that the substrate
    actually evolves through the coupled update equations.

    PyTorch implementation note:
        Inputs have shape ``(B, T, n, n)``. The output is a scalar tensor.
    """
    assert substrates.ndim == 4, (
        f"Expected substrates with shape (B, T, n, n), got {substrates.shape}"
    )
    batch_size, num_steps, n_rows, n_cols = substrates.shape
    assert n_rows == n_cols, f"Expected square substrates, got {substrates.shape}"
    assert num_steps >= 2, f"Expected at least two time steps, got {num_steps}"
    assert batch_size >= 1, f"Expected nonempty batch, got {batch_size}"

    # Temporal finite difference: Delta Theta_k = Theta_{k+1} - Theta_k
    # with shape (B, T - 1, n, n).
    diffs = substrates[:, 1:] - substrates[:, :-1]  # (B, T - 1, n, n)

    # Frobenius motion per batch and time interval with shape (B, T - 1).
    motion_per_step = frobenius_norm(diffs, squared=squared)  # (B, T - 1)

    # Mean motion over all batch elements and time intervals is scalar.
    motion = motion_per_step.mean()  # ()
    return motion
