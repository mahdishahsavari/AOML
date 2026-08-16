"""Numerical utilities for the AOML / SPN framework.

Shared building blocks: dtype/device resolution, wavefunction normalization,
Hilbert-space inner products and distances, finite-difference Laplacians and
positive-reparameterization helpers.
"""

from __future__ import annotations

import math
import warnings

import torch
import torch.nn.functional as F

__all__ = [
    "resolve_real_dtype",
    "resolve_complex_dtype",
    "resolve_device",
    "inverse_softplus",
    "one_hot",
    "normalize_states",
    "inner_product_matrix",
    "pairwise_hilbert_distance2",
    "finite_difference_laplacian",
    "kinetic_energy",
]

_REAL_DTYPES = {"float32": torch.float32, "float64": torch.float64}
_COMPLEX_DTYPES = {
    "float32": torch.complex64,
    "float64": torch.complex128,
    "complex64": torch.complex64,
    "complex128": torch.complex128,
}


def resolve_real_dtype(precision: str) -> torch.dtype:
    """Map a user-facing precision string to a real torch dtype."""
    try:
        return _REAL_DTYPES[str(precision).lower()]
    except KeyError:
        raise ValueError(
            f"precision must be one of {sorted(_REAL_DTYPES)}, got {precision!r}"
        )


def resolve_complex_dtype(precision: str) -> torch.dtype:
    """Map a user-facing precision string to a complex torch dtype."""
    try:
        return _COMPLEX_DTYPES[str(precision).lower()]
    except KeyError:
        raise ValueError(
            f"precision must be one of {sorted(_COMPLEX_DTYPES)}, got {precision!r}"
        )


def resolve_device(device) -> torch.device:
    """Resolve a device request, gracefully falling back to CPU."""
    dev = device if isinstance(device, torch.device) else torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        warnings.warn(
            "CUDA device requested but CUDA is not available; falling back to CPU.",
            RuntimeWarning,
        )
        dev = torch.device("cpu")
    if dev.type == "mps" and not torch.backends.mps.is_available():
        warnings.warn(
            "MPS device requested but unavailable; falling back to CPU.",
            RuntimeWarning,
        )
        dev = torch.device("cpu")
    return dev


def inverse_softplus(x: float) -> float:
    """Return v such that softplus(v) == x. Used to initialize positive parameters."""
    x = float(x)
    if x <= 0:
        raise ValueError("inverse_softplus requires a strictly positive value")
    return math.log(math.expm1(x))


def one_hot(labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    """One-hot encode an integer label tensor (long, shape (N,))."""
    return F.one_hot(labels.long().contiguous(), num_classes)


def normalize_states(psi: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Normalize wavefunctions so that <Psi|Psi> = 1 over the last axis."""
    norm = torch.linalg.vector_norm(psi, dim=-1, keepdim=True)
    return psi / norm.clamp_min(eps)


def inner_product_matrix(a: torch.Tensor, b: torch.Tensor = None) -> torch.Tensor:
    """Gram matrix of Hilbert inner products G_ij = <a_i | b_j> (complex)."""
    if b is None:
        b = a
    return a @ b.conj().transpose(-1, -2)


def pairwise_hilbert_distance2(a: torch.Tensor, b: torch.Tensor = None) -> torch.Tensor:
    """Squared Hilbert distance ||a_i - b_j||^2, fully vectorized.

    For normalized states this reduces to 2 - 2*Re<a_i|b_j>, but the general
    form below is numerically safe even if states drift from unit norm.
    """
    if b is None:
        b = a
    na = a.abs().pow(2).sum(dim=-1, keepdim=True)                    # (Na, 1)
    nb = b.abs().pow(2).sum(dim=-1, keepdim=True).transpose(-1, -2)  # (1, Nb)
    gram_real = inner_product_matrix(a, b).real                      # (Na, Nb)
    d2 = na + nb - 2.0 * gram_real
    return d2.clamp_min(0.0)


def finite_difference_laplacian(
    dim: int, device=None, dtype: torch.dtype = torch.complex64
) -> torch.Tensor:
    """Discrete Laplacian (second-difference operator) on the basis axis.

    Returns the (dim, dim) tridiagonal matrix with -2 on the diagonal and +1
    on the off-diagonals. This operator is negative semi-definite, so the
    kinetic energy T = -<Psi|Lap|Psi> is non-negative, consistent with
    H = -nabla^2 + V in normalized units (hbar = 1).
    """
    if dim < 2:
        raise ValueError("basis_dim must be >= 2 for the Laplacian stencil")
    main = -2.0 * torch.ones(dim, device=device)
    off = torch.ones(dim - 1, device=device)
    lap = torch.diag(main) + torch.diag(off, 1) + torch.diag(off, -1)
    return lap.to(dtype)


def kinetic_energy(psi: torch.Tensor, laplacian: torch.Tensor) -> torch.Tensor:
    """Kinetic energy T_i = -<Psi_i|nabla^2|Psi_i> >= 0, batched over samples."""
    return -torch.einsum("nk,kl,nl->n", psi.conj(), laplacian, psi).real
