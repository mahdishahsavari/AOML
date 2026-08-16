"""Quantum-kernel regression (framework Section 4.2).

Prediction is a weighted interference average over the training wavefunctions:

    Path 'density_matrix':  kappa_ij = |<Psi_i|Psi_j>|^2
    Path 'schrodinger'   :  kappa_ij = exp(-||Psi_i - Psi_j||^2 / (2 sigma^2))

    y_hat = sum_j kappa_ij * y_j / sum_j kappa_ij

This is the normalized (scale-stable) form of the continuous potential
expectation value; both kernels are fully differentiable.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils import (
    inner_product_matrix,
    inverse_softplus,
    pairwise_hilbert_distance2,
)

__all__ = ["QuantumKernelRegressor"]


class QuantumKernelRegressor(nn.Module):
    """Weighted-average quantum kernel regressor with LOO training targets."""

    def __init__(
        self,
        encoder: nn.Module,
        path: str = "density_matrix",
        sigma: float = 1.0,
        ridge: float = 1e-3,
    ):
        super().__init__()
        if path not in ("density_matrix", "schrodinger"):
            raise ValueError("path must be 'density_matrix' or 'schrodinger'")
        if sigma <= 0:
            raise ValueError("sigma must be positive")
        self.encoder = encoder
        self.path = path
        self.raw_sigma = nn.Parameter(
            torch.tensor(inverse_softplus(float(sigma))))
        self.ridge = float(ridge)

    @property
    def sigma(self) -> torch.Tensor:
        return F.softplus(self.raw_sigma)

    def encode(self, X: torch.Tensor) -> torch.Tensor:
        return self.encoder(X)

    def kernel(self, psi_q: torch.Tensor, psi_ref: torch.Tensor) -> torch.Tensor:
        """Interference kernel kappa (N_q, N_ref), always real non-negative."""
        if self.path == "schrodinger":
            d2 = pairwise_hilbert_distance2(psi_q, psi_ref)
            return torch.exp(-d2 / (2.0 * self.sigma.pow(2)))
        return inner_product_matrix(psi_q, psi_ref).abs().pow(2)

    def training_predictions(
        self, psi: torch.Tensor, y: torch.Tensor
    ) -> torch.Tensor:
        """LOO kernel predictions for the training batch (self-term masked)."""
        n = psi.shape[0]
        w = self.kernel(psi, psi)
        w = w.masked_fill(
            torch.eye(n, dtype=torch.bool, device=psi.device), 0.0)
        y_ref = y.to(w.dtype)
        denom = w.sum(dim=-1) + self.ridge
        num = w @ y_ref + self.ridge * y_ref.mean()
        return num / denom.clamp_min(1e-12)

    @torch.no_grad()
    def finalize_memory(
        self, psi_train: torch.Tensor, y_train: torch.Tensor
    ) -> "QuantumKernelRegressor":
        for name in ("reg_states", "reg_targets"):
            if hasattr(self, name):
                delattr(self, name)
        self.register_buffer("reg_states", psi_train.detach())
        self.register_buffer(
            "reg_targets", y_train.detach().to(psi_train.real.dtype)
        )
        return self

    def predict(self, psi: torch.Tensor) -> torch.Tensor:
        """Kernel-weighted average over the stored training states."""
        if not hasattr(self, "reg_states"):
            raise RuntimeError(
                "Memory bank is empty; call finalize_memory() first.")
        w = self.kernel(psi, self.reg_states)
        denom = w.sum(dim=-1) + self.ridge
        num = w @ self.reg_targets + self.ridge * self.reg_targets.mean()
        return num / denom.clamp_min(1e-12)
