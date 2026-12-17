# AOML — Atomic Orbital Machine Learning

[![Preprint (Research Square)](https://img.shields.io/badge/Preprint-Research%20Square-0A66C2.svg)](https://www.researchsquare.com/article/rs-11852154/v1)
[![DOI (Zenodo)](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.21939942-blue.svg)](https://doi.org/10.5281/zenodo.21939942)
[![Tests](https://github.com/mahdishahsavari/AOML/actions/workflows/tests.yml/badge.svg)](https://github.com/mahdishahsavari/AOML/actions/workflows/tests.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-3776AB.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official PyTorch and scikit-learn-compatible implementation of:

> **Atomic Orbital Machine Learning: A Hilbert-Space Learning Framework via Schrödinger Potential Dynamics and Quantum Density Matrix Interference**  
> Mahdi Shahsavari — *Faculty of Mathematical Sciences and Computer, Kharazmi University*  
> Status: **Under review at *Applied Intelligence* (Springer)** · [Preprint (Research Square)](https://www.researchsquare.com/article/rs-11852154/v1) · [Archive (Zenodo)](https://doi.org/10.5281/zenodo.21939942) · [Google Scholar](https://scholar.google.com/citations?user=4eQ_SuMAAAAJ&hl=en)

---

## Overview

**Atomic Orbital Machine Learning (AOML)** — also referred to as **Schrödinger Potential Networks (SPN)** — recasts machine learning in a continuous complex Hilbert space $\mathcal{H} = L^2(\mathbb{R}^3)$ instead of finite-dimensional Euclidean feature spaces. Data samples are encoded as normalized quantum wavefunctions $|\Psi_{\mathbf{x}}\rangle$, and inference is performed through two fully differentiable, physically grounded pathways:

| Pathway | Mechanism | Decision Rule | Inference Complexity |
| :--- | :--- | :--- | :---: |
| **Path 1 — Schrödinger Potential** | Class-specific Gaussian potential wells $V_c \rightarrow \hat{H}_c = -\nabla^2 + V_c$ | $\arg\min_c \langle \Psi \| \hat{H}_c \| \Psi \rangle$ | $\mathcal{O}(C \cdot K)$ |
| **Path 2 — Density Matrix** | Mixed-state class density operators $\rho_c = \frac{1}{M_c}\sum_i \|\Psi_i\rangle\langle\Psi_i\|$ | $\arg\max_c\, p_c \langle \Psi \| \rho_c \| \Psi \rangle$ | $\mathcal{O}(C \cdot K)$ |

### Key Properties
- **Unified framework:** Supports **Classification** (`AOMLClassifier`), **Regression** (`AOMLRegressor`), and **Unsupervised Clustering** (`AOMLClusterer`) with a standard scikit-learn API.
- **$M$-independent inference latency:** Inference scales with the number of classes $C$ and basis dimension $K$ rather than the training set size $M$ (flat `2.1–3.1 ms` per 100-sample query on Digits while RBF-SVC grows `5.5×`).
- **End-to-end differentiable:** Trainable on CPU or CUDA via standard PyTorch optimizers with task-specific quantum losses.
- **Noise robustness & physical interpretability:** Gaussian wavepacket smoothing provides smoother relative degradation under input noise, with interpretable energy spectra and nodal boundaries.

---

## Empirical Highlights

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/fig1_inference_scaling.png" alt="Inference time scaling vs training size" width="100%"/>
      <br/><sub><b>Inference scaling (Digits):</b> AOML latency stays flat as training size <i>M</i> grows, whereas SVC increases 5.5×.</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/fig2_noise_robustness.png" alt="Noise robustness comparison" width="100%"/>
      <br/><sub><b>Noise robustness (Digits):</b> Relative accuracy degradation under increasing Gaussian input noise &sigma;.</sub>
    </td>
  </tr>
</table>

---

## Installation

Requires **Python 3.9+** and **PyTorch 2.0+**.

### Install directly from GitHub

```bash
pip install git+https://github.com/mahdishahsavari/AOML.git
```

### Install from source (development & tests)

```bash
git clone https://github.com/mahdishahsavari/AOML.git
cd AOML
pip install -e ".[dev]"
```

### Optional GPU support (CUDA 12.1 example)

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install git+https://github.com/mahdishahsavari/AOML.git
```

---

## Quickstart

All estimators follow the scikit-learn interface (`fit`, `predict`, `predict_proba`, `fit_predict`):

```python
from aoml import AOMLClassifier, AOMLRegressor, AOMLClusterer

# 1. Classification (Path 2: Quantum Density Matrix)
clf = AOMLClassifier(
    path="density_matrix",  # or "schrodinger"
    basis_dim=64,
    lr=1e-2,
    epochs=200,
    device="cpu",           # or "cuda"
)
clf.fit(X_train, y_train)
proba = clf.predict_proba(X_test)

# 2. Regression (Path 1: Schrödinger Potential)
reg = AOMLRegressor(path="schrodinger", basis_dim=64, device="cpu")
reg.fit(X_train, y_train)
y_pred = reg.predict(X_test)

# 3. Unsupervised Clustering
clu = AOMLClusterer(n_clusters=3, basis_dim=32, device="cpu")
labels = clu.fit_predict(X)
```

To run the complete end-to-end synthetic demonstration across all three tasks and both inference pathways:

```bash
python example.py
```

---

## Repository Structure

```text
AOML/
├── aoml/
│   ├── __init__.py
│   ├── encoding.py                 # HilbertSpaceEncoder & GaussianWavePacketEncoder
│   ├── estimators.py               # scikit-learn API: AOMLClassifier, AOMLRegressor, AOMLClusterer
│   ├── losses.py                   # Quantum energy-margin, Hilbert-Schmidt, MSE & entropy losses
│   ├── utils.py
│   └── models/
│       ├── path1_schrodinger.py    # Schrödinger Potential Network (Path 1)
│       ├── path2_density_matrix.py # Quantum Density Matrix Network (Path 2)
│       └── kernel.py               # Quantum-kernel Nadaraya-Watson regressor
├── tests/
│   └── test_estimators.py          # Unit & integration test suite
├── assets/                         # Paper benchmark figures
├── example.py                      # End-to-end classification, regression & clustering demo
├── pyproject.toml
└── LICENSE
```

---

## Running Tests

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

---

## Citation

If you use this code or framework in your research, please cite the preprint:

```bibtex
@misc{shahsavari2026aoml,
  author       = {Mahdi Shahsavari},
  title        = {Atomic Orbital Machine Learning: A Hilbert-Space Learning Framework via Schr{\"o}dinger Potential Dynamics and Quantum Density Matrix Interference},
  year         = {2026},
  howpublished = {Preprint on Research Square / Zenodo},
  doi          = {10.5281/zenodo.21939942},
  url          = {https://www.researchsquare.com/article/rs-11852154/v1},
  note         = {Under review at Applied Intelligence}
}
```

---

## License & Contact

Released under the [MIT License](LICENSE).  
For questions or collaboration inquiries, contact **Mahdi Shahsavari** at `m.shahsavari@khu.ac.ir`.
