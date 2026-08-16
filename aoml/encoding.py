"""Quantum state encoders: x in R^D  ->  |Psi_x> in C^K with <Psi_x|Psi_x> = 1.

Two encodings from Section 2.2 of the theoretical framework:

* ``HilbertSpaceEncoder``      -- Approach A: spectral basis expansion with
  complex-phase coefficients  w_k(x) = a_k(x) * exp(i * phi_k(x)).
* ``GaussianWavePacketEncoder``-- Approach B: x parameterizes the center of a
  localized Gaussian wave packet sampled against learnable anchor orbitals.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import inverse_softplus, normalize_states

__all__ = ["HilbertSpaceEncoder", "GaussianWavePacketEncoder"]


class HilbertSpaceEncoder(nn.Module):
    r"""Spectral-basis (discrete-to-continuous) quantum feature encoder.

    The classical feature vector x is mapped to a normalized state vector in a
    K-dimensional Hilbert space spanned by orthonormal atomic-orbital-like
    basis kets. Coefficients use complex phase encoding, which preserves phase
    relations and avoids sign-cancellation artifacts in inner products:

        mode='phase_only':  w_k = exp(i * 2*pi*s*tanh(Wx + b)_k)
        mode='amp_phase' :  w_k = tanh(Ax + c)_k * exp(i * 2*pi*s*tanh(Wx + b)_k)

    followed by L2 normalization N(x) so that <Psi_x|Psi_x> = 1.
    """

    def __init__(
        self,
        in_features: int,
        basis_dim: int,
        mode: str = "amp_phase",
        phase_scale: float = 1.0,
    ):
        super().__init__()
        if in_features < 1:
            raise ValueError("in_features must be >= 1")
        if basis_dim < 2:
            raise ValueError("basis_dim must be >= 2")
        if mode not in ("amp_phase", "phase_only"):
            raise ValueError("mode must be 'amp_phase' or 'phase_only'")
        self.in_features = in_features
        self.basis_dim = basis_dim
        self.mode = mode
        self.phase_scale = float(phase_scale)

        self.phase_proj = nn.Linear(in_features, basis_dim)
        self.amp_proj = (
            nn.Linear(in_features, basis_dim) if mode == "amp_phase" else None
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.phase_proj.weight, gain=1.0)
        nn.init.zeros_(self.phase_proj.bias)
        if self.amp_proj is not None:
            nn.init.xavier_uniform_(self.amp_proj.weight, gain=1.0)
            nn.init.zeros_(self.amp_proj.bias)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """Encode real features (N, D) into normalized complex states (N, K)."""
        phase = (2.0 * math.pi) * self.phase_scale * \
            torch.tanh(self.phase_proj(X))
        real = torch.cos(phase)
        imag = torch.sin(phase)
        if self.amp_proj is not None:
            amp = torch.tanh(self.amp_proj(X))
            real = amp * real
            imag = amp * imag
        psi = torch.complex(real, imag)
        return normalize_states(psi)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, basis_dim={self.basis_dim}, "
            f"mode={self.mode}, phase_scale={self.phase_scale}"
        )


class GaussianWavePacketEncoder(nn.Module):
    r"""Continuous wave-packet field encoder (framework Section 2.2, Approach B).

    The sample x parameterizes the spatial center of a localized Gaussian wave
    packet. The packet is evaluated against K learnable anchor orbitals with
    learnable momenta k_j, producing

        psi_x(j) = exp(-||x - c_j||^2 / (2 sigma^2)) * exp(i * k_j . x)

    then L2-normalized in Hilbert space.
    """

    def __init__(self, in_features: int, basis_dim: int, width: float = 1.0):
        super().__init__()
        if in_features < 1:
            raise ValueError("in_features must be >= 1")
        if basis_dim < 2:
            raise ValueError("basis_dim must be >= 2")
        if width <= 0:
            raise ValueError("width must be positive")
        self.in_features = in_features
        self.basis_dim = basis_dim

        self.anchors = nn.Parameter(torch.empty(basis_dim, in_features))
        self.momenta = nn.Parameter(torch.empty(basis_dim, in_features))
        self.raw_width = nn.Parameter(
            torch.tensor(inverse_softplus(float(width))))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.anchors, mean=0.0, std=1.0)
        nn.init.normal_(self.momenta, mean=0.0, std=0.5)

    @property
    def width(self) -> torch.Tensor:
        return F.softplus(self.raw_width)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """Encode real features (N, D) into normalized complex states (N, K)."""
        sigma = self.width
        d2 = torch.cdist(X, self.anchors).pow(2)            # (N, K)
        amp = torch.exp(-d2 / (2.0 * sigma.pow(2)))         # (N, K)
        phase = X @ self.momenta.t()                        # (N, K)
        psi = torch.complex(amp * torch.cos(phase), amp * torch.sin(phase))
        return normalize_states(psi)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, basis_dim={self.basis_dim}"
