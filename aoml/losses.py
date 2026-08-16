"""Quantum loss functions for AOML / SPN (framework Section 5.1)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = [
    "energy_margin_loss",
    "fidelity_cross_entropy",
    "hilbert_schmidt_distance",
    "pairwise_hs_separation",
    "von_neumann_entropy",
    "cluster_entropy_loss",
]


def energy_margin_loss(
    energies: torch.Tensor,
    targets: torch.Tensor,
    margin: float = 0.1,
    beta: float = 1.0,
) -> torch.Tensor:
    """Path 1 classification loss: softplus over the energy gap.

    For sample i with true class y, the gap is
        dE_i = E_y(x_i) - min_{c != y} E_c(x_i)
    and valid data configurations correspond to dE < 0 (deepest well wins).

        L = mean_i softplus(beta * (dE_i + margin)) / 1
    """
    if energies.dim() != 2:
        raise ValueError("energies must have shape (N, C)")
    idx = targets.long().unsqueeze(1)
    e_true = energies.gather(1, idx).squeeze(1)
    target_mask = torch.zeros_like(energies, dtype=torch.bool)
    target_mask.scatter_(1, idx, True)
    e_others = energies.masked_fill(
        target_mask, float("inf")).min(dim=1).values
    gap = e_true - e_others
    return F.softplus(beta * (gap + margin)).mean()


def fidelity_cross_entropy(
    fidelity: torch.Tensor,
    targets: torch.Tensor,
    log_prior: torch.Tensor = None,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Path 2 classification loss: cross-entropy over fidelity logits.

    logits = F / temperature + log(prior_c), faithful to the quantum maximum
    likelihood rule  argmax_c p_c * F(rho_new, rho_c).
    """
    logits = fidelity / float(temperature)
    if log_prior is not None:
        logits = logits + log_prior.unsqueeze(0)
    return F.cross_entropy(logits, targets.long())


def hilbert_schmidt_distance(rho_a: torch.Tensor, rho_b: torch.Tensor) -> torch.Tensor:
    """D_HS(rho_a, rho_b) = Tr[(rho_a - rho_b)^2] = ||rho_a - rho_b||_F^2.

    The equality holds because the difference of two Hermitian matrices is
    Hermitian, so Tr(D^2) = sum_ij |D_ij|^2.
    """
    diff = rho_a - rho_b
    return diff.abs().pow(2).sum(dim=(-2, -1))


def pairwise_hs_separation(rho: torch.Tensor) -> torch.Tensor:
    """Mean pairwise Hilbert-Schmidt distance between class density matrices.

    rho: stacked class density matrices of shape (C, K, K). Maximizing this
    quantity drives class orbitals toward mutual orthogonality.
    """
    num_classes = rho.shape[0]
    if num_classes < 2:
        return torch.zeros((), dtype=rho.real.dtype, device=rho.device)
    diff = rho.unsqueeze(0) - rho.unsqueeze(1)             # (C, C, K, K)
    hs = diff.abs().pow(2).sum(dim=(-2, -1))               # (C, C)
    iu = torch.triu_indices(num_classes, num_classes,
                            offset=1, device=rho.device)
    return hs[iu[0], iu[1]].mean()


def von_neumann_entropy(rho: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Von Neumann entropy S(rho) = -Tr(rho log rho) via eigendecomposition."""
    herm = 0.5 * (rho + rho.conj().transpose(-1, -2))
    eigvals = torch.linalg.eigvalsh(herm)
    eigvals = eigvals.clamp_min(eps)
    return -(eigvals * eigvals.log()).sum(dim=-1)


def cluster_entropy_loss(
    probs: torch.Tensor, balance_weight: float = 1.0, eps: float = 1e-12
) -> torch.Tensor:
    """Unsupervised clustering objective.

    Minimizes the mean per-sample assignment entropy (crisp assignments) while
    maximizing the entropy of the marginal cluster distribution (balanced usage
    of all clusters, preventing collapse onto a single eigenmode):

        L = mean_i H(p_i) - balance_weight * H(mean_i p_i)
    """
    sample_entropy = -(probs * probs.clamp_min(eps).log()).sum(dim=-1).mean()
    marginal = probs.mean(dim=0)
    marginal_entropy = -(marginal * marginal.clamp_min(eps).log()).sum()
    return sample_entropy - float(balance_weight) * marginal_entropy
