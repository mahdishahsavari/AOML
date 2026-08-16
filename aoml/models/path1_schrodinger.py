"""Path 1: Schrodinger Potential Dynamics (Hamiltonian & energy spectrum).

Each class c induces an attractive Gaussian potential field built from the
training wavefunctions; inference assigns a query state to the deepest
potential well via energy expectation minimization:

    V_c(Psi) = -A * mean_{j in class c} exp(-||Psi - Psi_j||^2 / (2 sigma^2))
    H_c      = -nabla^2 + V_c
    E_c(x)   = <Psi_x|H_c|Psi_x>  =  T(Psi_x) + V_c(Psi_x)
    y_hat    = argmin_c E_c(x)
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils import (
    finite_difference_laplacian,
    inverse_softplus,
    kinetic_energy,
    normalize_states,
    one_hot,
    pairwise_hilbert_distance2,
)

__all__ = ["SchrodingerPotentialNet"]


class SchrodingerPotentialNet(nn.Module):
    """Hamiltonian / energy-spectrum model (Path 1).

    Notes
    -----
    * Training uses a leave-one-out potential: sample i is excluded from its
      own class well, otherwise every point trivially minimizes its energy by
      sitting inside its own delta-like well.
    * After training, call :meth:`finalize_memory` to store the inference
      memory bank. ``memory='full'`` keeps all training wells (exact),
      ``memory='prototype'`` compresses each class into one centroid state,
      yielding true O(C*K) inference independent of the training set size.
    """

    def __init__(
        self,
        encoder: nn.Module,
        sigma: float = 1.0,
        amplitude: float = 1.0,
        kinetic_weight: float = 1.0,
    ):
        super().__init__()
        if sigma <= 0 or amplitude <= 0:
            raise ValueError("sigma and amplitude must be positive")
        self.encoder = encoder
        # Positive reparameterization: sigma = softplus(raw_sigma), etc.
        self.raw_sigma = nn.Parameter(
            torch.tensor(inverse_softplus(float(sigma))))
        self.raw_amplitude = nn.Parameter(
            torch.tensor(inverse_softplus(float(amplitude)))
        )
        self.kinetic_weight = float(kinetic_weight)
        self.memory_mode: Optional[str] = None
        self.num_classes_: Optional[int] = None
        self._lap_cache: Dict[Tuple, torch.Tensor] = {}

    # ------------------------------------------------------------------ #
    # Parameter accessors
    # ------------------------------------------------------------------ #
    @property
    def sigma(self) -> torch.Tensor:
        return F.softplus(self.raw_sigma)

    @property
    def amplitude(self) -> torch.Tensor:
        return F.softplus(self.raw_amplitude)

    def encode(self, X: torch.Tensor) -> torch.Tensor:
        """Map raw features to normalized quantum states."""
        return self.encoder(X)

    def _laplacian(self, dim: int, device, dtype) -> torch.Tensor:
        key = (dim, str(device), dtype)
        lap = self._lap_cache.get(key)
        if lap is None:
            lap = finite_difference_laplacian(dim, device=device, dtype=dtype)
            self._lap_cache[key] = lap
        return lap

    def gaussian_kernel(self, d2: torch.Tensor) -> torch.Tensor:
        """exp(-d2 / (2 sigma^2)) elementwise."""
        return torch.exp(-d2 / (2.0 * self.sigma.pow(2)))

    # ------------------------------------------------------------------ #
    # Training-time physics
    # ------------------------------------------------------------------ #
    def training_energies(
        self, psi: torch.Tensor, y: torch.Tensor, num_classes: int
    ) -> torch.Tensor:
        """Energy spectrum E (N, C) for a training batch, with LOO correction.

        The potential of sample i in its own class excludes the self-term
        (diagonal of the kernel matrix) and divides by (M_c - 1).
        """
        n = psi.shape[0]
        device = psi.device
        y_onehot = one_hot(y, num_classes).to(psi.real.dtype)          # (N, C)

        d2 = pairwise_hilbert_distance2(psi)                           # (N, N)
        w = self.gaussian_kernel(d2)
        w = w.masked_fill(torch.eye(n, dtype=torch.bool, device=device), 0.0)

        counts = y_onehot.sum(dim=0)                                   # (C,)
        weighted = w @ y_onehot                                        # (N, C)
        denom = (counts.unsqueeze(0) - y_onehot).clamp_min(1.0)        # (N, C)
        potential = -self.amplitude * weighted / denom

        lap = self._laplacian(psi.shape[-1], device, psi.dtype)
        kinetic = self.kinetic_weight * kinetic_energy(psi, lap)       # (N,)
        return kinetic.unsqueeze(1) + potential

    def kinetic_penalty(self, psi: torch.Tensor) -> torch.Tensor:
        """Mean kinetic energy: smoothness regularizer (ground-state prior)."""
        lap = self._laplacian(psi.shape[-1], psi.device, psi.dtype)
        return kinetic_energy(psi, lap).mean()

    # ------------------------------------------------------------------ #
    # Inference memory bank
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def finalize_memory(
        self,
        psi_train: torch.Tensor,
        y_train: torch.Tensor,
        num_classes: int,
        memory: str = "full",
    ) -> "SchrodingerPotentialNet":
        """Store the potential-field representation used at inference time."""
        if memory not in ("full", "prototype"):
            raise ValueError("memory must be 'full' or 'prototype'")
        psi_train = psi_train.detach()
        y_train = y_train.long().detach()
        counts = torch.bincount(y_train, minlength=num_classes).to(
            psi_train.real.dtype)

        for name in ("mem_states", "mem_labels", "mem_counts", "mem_protos"):
            if hasattr(self, name):
                delattr(self, name)

        self.memory_mode = memory
        self.num_classes_ = num_classes
        self.register_buffer("mem_counts", counts)

        if memory == "full":
            self.register_buffer("mem_states", psi_train)
            self.register_buffer("mem_labels", y_train)
        else:
            protos = []
            for c in range(num_classes):
                mask = y_train == c
                if mask.any():
                    mu = psi_train[mask].mean(dim=0, keepdim=True)
                else:
                    mu = torch.zeros(
                        1, psi_train.shape[-1],
                        dtype=psi_train.dtype, device=psi_train.device,
                    )
                protos.append(normalize_states(mu).squeeze(0))
            self.register_buffer("mem_protos", torch.stack(protos, dim=0))
        return self

    def inference_energies(self, psi: torch.Tensor) -> torch.Tensor:
        """Energy spectrum E (N, C) for query states against the stored field."""
        if self.memory_mode is None or self.num_classes_ is None:
            raise RuntimeError(
                "Memory bank is empty; call finalize_memory() first.")
        lap = self._laplacian(psi.shape[-1], psi.device, psi.dtype)
        kinetic = self.kinetic_weight * kinetic_energy(psi, lap)

        if self.memory_mode == "full":
            d2 = pairwise_hilbert_distance2(psi, self.mem_states)      # (N, M)
            w = self.gaussian_kernel(d2)
            y_onehot = one_hot(self.mem_labels, self.num_classes_).to(w.dtype)
            potential = -self.amplitude * \
                (w @ y_onehot) / self.mem_counts.clamp_min(1.0)
        else:
            d2 = pairwise_hilbert_distance2(psi, self.mem_protos)      # (N, C)
            potential = -self.amplitude * self.gaussian_kernel(d2)

        return kinetic.unsqueeze(1) + potential
