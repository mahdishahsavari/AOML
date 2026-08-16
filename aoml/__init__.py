"""AOML -- Atomic Orbital Machine Learning / Schrodinger Potential Networks.

A physics-inspired machine learning framework that encodes data as quantum
wavefunctions in Hilbert space and performs inference through Schrodinger
potential dynamics (Path 1) or density-matrix fidelity interference (Path 2).
"""

from . import encoding, losses, models, utils
from .encoding import GaussianWavePacketEncoder, HilbertSpaceEncoder
from .estimators import AOMLClassifier, AOMLClusterer, AOMLRegressor
from .models import DensityMatrixNet, QuantumKernelRegressor, SchrodingerPotentialNet

__version__ = "0.1.0"

__all__ = [
    "AOMLClassifier",
    "AOMLRegressor",
    "AOMLClusterer",
    "HilbertSpaceEncoder",
    "GaussianWavePacketEncoder",
    "SchrodingerPotentialNet",
    "DensityMatrixNet",
    "QuantumKernelRegressor",
    "encoding",
    "models",
    "losses",
    "utils",
    "__version__",
]
