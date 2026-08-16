# AOML — Atomic Orbital Machine Learning / Schrödinger Potential Networks

AOML replaces classical Euclidean feature spaces with a complex Hilbert space.
Data samples are encoded as normalized quantum wavefunctions |Ψₓ⟩ and
inference is performed through physical invariants:

| Path                          | Mechanism                                          | Decision rule            |
| ----------------------------- | -------------------------------------------------- | ------------------------ |
| **1 — Schrödinger Potential** | Class Gaussian wells → Hamiltonian H_c = −∇² + V_c | argmin_c ⟨Ψ\|H_c\|Ψ⟩     |
| **2 — Density Matrix**        | ρ_c = mean \|Ψᵢ⟩⟨Ψᵢ\| per class                    | argmax_c p_c·⟨Ψ\|ρ_c\|Ψ⟩ |

## Installation

### Stable release (recommended)

```bash
pip install aoml
```

## GPU support (CUDA 12.1 example)

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install aoml
```

## From source (latest development version)

```bash
git clone https://github.com/mahdishahsavari/aoml.git
cd aoml
pip install -e .
```
