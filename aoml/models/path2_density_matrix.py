"""Path 2: Quantum Density Matrix Statistics & Interference (Fidelity).

Each class is summarized by the mixed-state density matrix of its training
wavefunctions; a query is scored by the quantum fidelity (transition
probability / constructive interference overlap):

    rho_c   = (1 / M_c) * sum_{i in c} |Psi_i><Psi_i|
    F_c(x)  = <Psi_x|rho_c|Psi_x> = (1/M_c) * sum_i |<Psi_x|Psi_i>|^2
    y_hat   = argmax_c p_c * F_c(x)          (quantum maximum likelihood)
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from ..utils import one_hot

__all__ = ["DensityMatrixNet"]


class DensityMatrixNet(nn.Module):
    """Density-matrix / fidelity model (Path 2).

    Training fidelities use an analytic leave-one-out correction: for sample i
    of class c, the self-overlap |<Psi_i|Psi_i>|^2 = 1 is removed,
        F_loo = (M_c * F - 1) / (M_c - 1),
    which prevents the trivial solution of every sample maximizing fidelity
    with itself.
    """

    def __init__(self, encoder: nn.Module, temperature: float = 0.1):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.encoder = encoder
        self.temperature = float(temperature)
        self.num_classes_: Optional[int] = None

    def encode(self, X: torch.Tensor) -> torch.Tensor:
        """Map raw features to normalized quantum states."""
        return self.encoder(X)

    # ------------------------------------------------------------------ #
    # Density matrices & fidelities
    # ------------------------------------------------------------------ #
    def class_density_matrices(
        self, psi: torch.Tensor, y: torch.Tensor, num_classes: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Stacked class density matrices rho (C, K, K) and class counts (C,).

        rho_c is Hermitian, positive semi-definite with unit trace for any
        non-empty class (symmetrized explicitly for numerical safety).
        """
        y_onehot = one_hot(y, num_classes).to(psi.real.dtype)          # (N, C)
        counts = y_onehot.sum(dim=0)                                   # (C,)
        y_complex = y_onehot.to(psi.dtype)
        rho = torch.einsum("nc,nk,nl->ckl", y_complex, psi, psi.conj())
        rho = rho / counts.clamp_min(1.0).view(-1, 1, 1).to(rho.dtype)
        rho = 0.5 * (rho + rho.conj().transpose(-1, -2))
        return rho, counts

    def training_fidelities(
        self, psi: torch.Tensor, y: torch.Tensor, num_classes: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """LOO fidelities (N, C), class density matrices and class counts."""
        rho, counts = self.class_density_matrices(psi, y, num_classes)
        fidelity = torch.einsum(
            "nk,ckl,nl->nc", psi.conj(), rho, psi
        ).real.clamp_min(0.0)

        y_mask = one_hot(y, num_classes).to(torch.bool)                # (N, C)
        m_c = counts.unsqueeze(0)                                      # (1, C)
        loo = (m_c * fidelity - 1.0) / (m_c - 1.0).clamp_min(1.0)
        use_loo = y_mask & (m_c > 1.0)
        fidelity_loo = torch.where(use_loo, loo, fidelity)
        return fidelity_loo, rho, counts

    # ------------------------------------------------------------------ #
    # Inference memory bank
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def finalize_memory(
        self, psi_train: torch.Tensor, y_train: torch.Tensor, num_classes: int
    ) -> "DensityMatrixNet":
        """Store per-class density matrices and priors for O(C*K^2) inference."""
        psi_train = psi_train.detach()
        y_train = y_train.long().detach()
        rho, counts = self.class_density_matrices(
            psi_train, y_train, num_classes)
        priors = counts / counts.sum().clamp_min(1.0)

        for name in ("class_rho", "class_priors", "class_counts"):
            if hasattr(self, name):
                delattr(self, name)
        self.num_classes_ = num_classes
        self.register_buffer("class_rho", rho)
        self.register_buffer("class_priors", priors)
        self.register_buffer("class_counts", counts)
        return self

    def inference_fidelities(self, psi: torch.Tensor) -> torch.Tensor:
        """Fidelity matrix F (N, C) of query states against stored rho_c."""
        if self.num_classes_ is None:
            raise RuntimeError(
                "Memory bank is empty; call finalize_memory() first.")
        return torch.einsum(
            "nk,ckl,nl->nc", psi.conj(), self.class_rho, psi
        ).real.clamp_min(0.0)

    def posterior(self, fidelity: torch.Tensor) -> torch.Tensor:
        """Normalized posterior proportional to prior_c * F_c (softmax form)."""
        log_prior = self.class_priors.clamp_min(1e-12).log().unsqueeze(0)
        logits = fidelity / self.temperature + log_prior
        return torch.softmax(logits, dim=-1)
