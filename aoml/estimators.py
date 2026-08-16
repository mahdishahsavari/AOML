"""Scikit-learn compatible high-level estimators for AOML / SPN.

* ``AOMLClassifier`` -- Path 1 (Schrodinger potential) or Path 2 (density matrix)
* ``AOMLRegressor``  -- quantum-kernel regression under both paths
* ``AOMLClusterer``  -- density-matrix spectral clustering (Path 2)

All estimators are standard sklearn estimators: ``fit`` / ``predict`` /
``predict_proba`` / ``fit_predict``, ``get_params`` / ``set_params``,
clone-safe constructors, and full GPU support via the ``device`` argument.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.base import (
    BaseEstimator,
    ClassifierMixin,
    ClusterMixin,
    RegressorMixin,
)
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from .encoding import GaussianWavePacketEncoder, HilbertSpaceEncoder
from .losses import (
    cluster_entropy_loss,
    energy_margin_loss,
    fidelity_cross_entropy,
    pairwise_hs_separation,
)
from .models import DensityMatrixNet, QuantumKernelRegressor, SchrodingerPotentialNet
from .utils import resolve_device, resolve_real_dtype

__all__ = ["AOMLClassifier", "AOMLRegressor", "AOMLClusterer"]

_PATHS = ("density_matrix", "schrodinger")
_ENCODERS = ("amp_phase", "phase_only", "wavepacket")


def _seed_everything(random_state) -> None:
    if random_state is None:
        return
    seed = int(random_state)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class _AOMLBase:
    """Shared plumbing: runtime resolution, encoder factory, tensor prep."""

    # -- runtime ----------------------------------------------------------- #
    def _np_dtype(self):
        return np.float32 if str(self.precision) == "float32" else np.float64

    def _resolve_runtime(self) -> None:
        self.device_ = resolve_device(self.device)
        self.real_dtype_ = resolve_real_dtype(self.precision)
        _seed_everything(self.random_state)

    # -- model factory ------------------------------------------------------- #
    def _make_encoder(self, n_features: int) -> torch.nn.Module:
        if self.encoder == "wavepacket":
            return GaussianWavePacketEncoder(
                n_features, self.basis_dim, width=self.wavepacket_width
            )
        if self.encoder in ("amp_phase", "phase_only"):
            return HilbertSpaceEncoder(
                n_features, self.basis_dim, mode=self.encoder,
                phase_scale=self.phase_scale,
            )
        raise ValueError(
            f"encoder must be one of {_ENCODERS}, got {self.encoder!r}")

    def _make_net(self, module: torch.nn.Module) -> torch.nn.Module:
        return module.to(self.device_).to(self.real_dtype_)

    # -- data prep ----------------------------------------------------------- #
    def _prepare_X(self, X) -> torch.Tensor:
        X = check_array(X, dtype=self._np_dtype(), ensure_2d=True)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, but the model was fitted with "
                f"{self.n_features_in_} features."
            )
        return torch.from_numpy(np.ascontiguousarray(X)).to(self.device_)

    # -- training loop ------------------------------------------------------- #
    def _optimize(self, net: torch.nn.Module, loss_fn) -> torch.nn.Module:
        epochs = int(self.epochs)
        optimizer = torch.optim.Adam(
            net.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        best_loss = float("inf")
        bad_epochs = 0
        history = []
        report_every = max(1, epochs // 10)

        for epoch in range(1, epochs + 1):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(net)
            loss.backward()
            optimizer.step()

            value = float(loss.detach())
            history.append(value)
            if self.verbose and (epoch == 1 or epoch % report_every == 0):
                print(
                    f"[{type(self).__name__}] epoch {epoch:4d}/{epochs} | "
                    f"loss {value:.6f}"
                )

            if self.patience and self.patience > 0:
                if value < best_loss - 1e-6:
                    best_loss, bad_epochs = value, 0
                else:
                    bad_epochs += 1
                    if bad_epochs >= self.patience:
                        if self.verbose:
                            print(
                                f"[{type(self).__name__}] early stopping at "
                                f"epoch {epoch}"
                            )
                        break

        self.loss_history_ = history
        return net


# =========================================================================== #
# Classification
# =========================================================================== #
class AOMLClassifier(_AOMLBase, BaseEstimator, ClassifierMixin):
    """Atomic Orbital Machine Learning classifier.

    Data samples are encoded as normalized quantum states |Psi_x> in a
    K-dimensional Hilbert space, then classified through one of two dual paths:

    * ``path='schrodinger'`` (Path 1): each class builds an attractive Gaussian
      potential field over the training wavefunctions; the predicted class is
      the deepest potential well, i.e. the minimum of the Hamiltonian energy
      expectation  E_c = <Psi|(-nabla^2 + V_c)|Psi>.  Trained with the
      softplus energy-margin loss plus a kinetic-energy smoothness term.

    * ``path='density_matrix'`` (Path 2): each class is summarized by a density
      matrix rho_c; the predicted class maximizes the quantum fidelity
      F_c = <Psi|rho_c|Psi> (constructive interference), trained with
      cross-entropy plus Hilbert-Schmidt orthogonality regularization.

    Examples
    --------
    >>> from aoml import AOMLClassifier
    >>> clf = AOMLClassifier(path="density_matrix", basis_dim=64, epochs=100,
    ...                      device="cuda")
    >>> clf.fit(X_train, y_train)
    >>> y_pred = clf.predict(X_test)
    >>> proba = clf.predict_proba(X_test)
    """

    def __init__(
        self,
        path: str = "density_matrix",
        basis_dim: int = 64,
        encoder: str = "amp_phase",
        sigma: float = 1.0,
        amplitude: float = 1.0,
        temperature: float = 0.1,
        kinetic_weight: float = 1.0,
        margin: float = 0.1,
        beta: float = 1.0,
        hs_weight: float = 0.1,
        memory: str = "full",
        lr: float = 1e-3,
        epochs: int = 100,
        weight_decay: float = 1e-4,
        patience: int = 0,
        phase_scale: float = 1.0,
        wavepacket_width: float = 1.0,
        device: str = "cuda",
        precision: str = "float32",
        random_state=None,
        verbose: bool = False,
    ):
        self.path = path
        self.basis_dim = basis_dim
        self.encoder = encoder
        self.sigma = sigma
        self.amplitude = amplitude
        self.temperature = temperature
        self.kinetic_weight = kinetic_weight
        self.margin = margin
        self.beta = beta
        self.hs_weight = hs_weight
        self.memory = memory
        self.lr = lr
        self.epochs = epochs
        self.weight_decay = weight_decay
        self.patience = patience
        self.phase_scale = phase_scale
        self.wavepacket_width = wavepacket_width
        self.device = device
        self.precision = precision
        self.random_state = random_state
        self.verbose = verbose

    # ------------------------------------------------------------------ #
    def fit(self, X, y) -> "AOMLClassifier":
        if self.path not in _PATHS:
            raise ValueError(
                f"path must be one of {_PATHS}, got {self.path!r}")
        self._resolve_runtime()

        X_np, y_np = check_X_y(X, y, dtype=self._np_dtype())
        self.n_features_in_ = X_np.shape[1]

        self.label_encoder_ = LabelEncoder().fit(y_np)
        y_enc = self.label_encoder_.transform(y_np).astype(np.int64)
        self.classes_ = self.label_encoder_.classes_
        num_classes = int(self.classes_.shape[0])
        if num_classes < 2:
            raise ValueError("AOMLClassifier requires at least 2 classes.")

        Xt = torch.from_numpy(np.ascontiguousarray(X_np)).to(self.device_)
        yt = torch.from_numpy(y_enc).to(self.device_)

        encoder = self._make_encoder(self.n_features_in_)
        if self.path == "schrodinger":
            net = SchrodingerPotentialNet(
                encoder,
                sigma=self.sigma,
                amplitude=self.amplitude,
                kinetic_weight=self.kinetic_weight,
            )
        else:
            net = DensityMatrixNet(encoder, temperature=self.temperature)
        net = self._make_net(net)

        if self.path == "schrodinger":
            def loss_fn(model):
                psi = model.encode(Xt)
                energies = model.training_energies(psi, yt, num_classes)
                loss = energy_margin_loss(
                    energies, yt, margin=self.margin, beta=self.beta
                )
                if model.kinetic_weight > 0:
                    loss = loss + model.kinetic_weight * \
                        model.kinetic_penalty(psi)
                return loss
        else:
            def loss_fn(model):
                psi = model.encode(Xt)
                fidelity_loo, rho, counts = model.training_fidelities(
                    psi, yt, num_classes
                )
                priors = counts / counts.sum().clamp_min(1.0)
                log_prior = priors.clamp_min(1e-12).log()
                loss = fidelity_cross_entropy(
                    fidelity_loo, yt, log_prior, model.temperature
                )
                if self.hs_weight and self.hs_weight > 0:
                    loss = loss - self.hs_weight * pairwise_hs_separation(rho)
                return loss

        self._optimize(net, loss_fn)

        net.eval()
        with torch.no_grad():
            psi_train = net.encode(Xt)
            if self.path == "schrodinger":
                net.finalize_memory(
                    psi_train, yt, num_classes, memory=self.memory)
            else:
                net.finalize_memory(psi_train, yt, num_classes)
        self.net_ = net
        self.num_classes_ = num_classes
        return self

    # ------------------------------------------------------------------ #
    def decision_function(self, X) -> np.ndarray:
        """Class scores: -E_c (Path 1) or F_c (Path 2); higher is better."""
        check_is_fitted(self, "net_")
        Xt = self._prepare_X(X)
        with torch.no_grad():
            psi = self.net_.encode(Xt)
            if self.path == "schrodinger":
                scores = -self.net_.inference_energies(psi)
            else:
                scores = self.net_.inference_fidelities(psi)
        return scores.cpu().numpy()

    def predict_proba(self, X) -> np.ndarray:
        """Class posterior probabilities of shape (N, C)."""
        check_is_fitted(self, "net_")
        Xt = self._prepare_X(X)
        with torch.no_grad():
            psi = self.net_.encode(Xt)
            if self.path == "schrodinger":
                energies = self.net_.inference_energies(psi)
                proba = torch.softmax(-energies / self.temperature, dim=-1)
            else:
                fidelity = self.net_.inference_fidelities(psi)
                proba = self.net_.posterior(fidelity)
        return proba.cpu().numpy()

    def predict(self, X) -> np.ndarray:
        proba = self.predict_proba(X)
        indices = np.argmax(proba, axis=1)
        return self.label_encoder_.inverse_transform(indices)


# =========================================================================== #
# Regression
# =========================================================================== #
class AOMLRegressor(_AOMLBase, BaseEstimator, RegressorMixin):
    """Atomic Orbital Machine Learning regressor.

    Prediction is a quantum-interference weighted average over the stored
    training wavefunctions, with kernel kappa = |<Psi|Psi>|^2 (density-matrix
    path) or kappa = exp(-||Psi - Psi'||^2 / 2 sigma^2) (Schrodinger path).
    The encoder and sigma are trained end-to-end by minimizing the LOO
    quantum MSE.

    Examples
    --------
    >>> from aoml import AOMLRegressor
    >>> reg = AOMLRegressor(path="density_matrix", basis_dim=64, epochs=100)
    >>> reg.fit(X_train, y_train)
    >>> y_pred = reg.predict(X_test)
    """

    def __init__(
        self,
        path: str = "density_matrix",
        basis_dim: int = 64,
        encoder: str = "amp_phase",
        sigma: float = 1.0,
        ridge: float = 1e-3,
        standardize_target: bool = True,
        lr: float = 1e-3,
        epochs: int = 100,
        weight_decay: float = 1e-4,
        patience: int = 0,
        phase_scale: float = 1.0,
        wavepacket_width: float = 1.0,
        device: str = "cuda",
        precision: str = "float32",
        random_state=None,
        verbose: bool = False,
    ):
        self.path = path
        self.basis_dim = basis_dim
        self.encoder = encoder
        self.sigma = sigma
        self.ridge = ridge
        self.standardize_target = standardize_target
        self.lr = lr
        self.epochs = epochs
        self.weight_decay = weight_decay
        self.patience = patience
        self.phase_scale = phase_scale
        self.wavepacket_width = wavepacket_width
        self.device = device
        self.precision = precision
        self.random_state = random_state
        self.verbose = verbose

    # ------------------------------------------------------------------ #
    def fit(self, X, y) -> "AOMLRegressor":
        if self.path not in _PATHS:
            raise ValueError(
                f"path must be one of {_PATHS}, got {self.path!r}")
        self._resolve_runtime()

        X_np, y_np = check_X_y(X, y, dtype=self._np_dtype())
        y_np = y_np.astype(self._np_dtype(), copy=False)
        if y_np.ndim != 1:
            raise ValueError(
                "AOMLRegressor supports single-target regression only.")
        self.n_features_in_ = X_np.shape[1]

        if self.standardize_target:
            self._y_mean = float(y_np.mean())
            self._y_std = float(y_np.std())
            if self._y_std < 1e-12:
                self._y_std = 1.0
            y_scaled = (y_np - self._y_mean) / self._y_std
        else:
            self._y_mean, self._y_std = 0.0, 1.0
            y_scaled = y_np

        Xt = torch.from_numpy(np.ascontiguousarray(X_np)).to(self.device_)
        ytt = torch.from_numpy(np.ascontiguousarray(y_scaled)).to(self.device_)

        encoder = self._make_encoder(self.n_features_in_)
        net = QuantumKernelRegressor(
            encoder, path=self.path, sigma=self.sigma, ridge=self.ridge
        )
        net = self._make_net(net)

        def loss_fn(model):
            psi = model.encode(Xt)
            pred = model.training_predictions(psi, ytt)
            return F.mse_loss(pred, ytt)

        self._optimize(net, loss_fn)

        net.eval()
        with torch.no_grad():
            psi_train = net.encode(Xt)
            net.finalize_memory(psi_train, ytt)
        self.net_ = net
        return self

    # ------------------------------------------------------------------ #
    def predict(self, X) -> np.ndarray:
        check_is_fitted(self, "net_")
        Xt = self._prepare_X(X)
        with torch.no_grad():
            psi = self.net_.encode(Xt)
            pred = self.net_.predict(psi)
        return pred.cpu().numpy() * self._y_std + self._y_mean


# =========================================================================== #
# Unsupervised clustering
# =========================================================================== #
class AOMLClusterer(_AOMLBase, BaseEstimator, ClusterMixin):
    """Density-matrix spectral clustering (Path 2 unsupervised formulation).

    The global density matrix rho_total = mean_i |Psi_i><Psi_i| is
    eigendecomposed; the top ``n_clusters`` eigenvectors define the principal
    quantum cluster axes. Samples are assigned by maximum nodal-surface
    overlap  argmax_k |<Psi_x|v_k>|^2.

    The encoder is trained with a crispness + balance entropy objective in an
    alternating scheme (the spectral basis is recomputed every step and
    detached, so no gradients flow through the eigensolver).

    Examples
    --------
    >>> from aoml import AOMLClusterer
    >>> clu = AOMLClusterer(n_clusters=3, basis_dim=32, epochs=100)
    >>> labels = clu.fit_predict(X)
    """

    def __init__(
        self,
        n_clusters: int = 3,
        basis_dim: int = 64,
        encoder: str = "amp_phase",
        temperature: float = 0.1,
        balance_weight: float = 1.0,
        lr: float = 1e-3,
        epochs: int = 100,
        weight_decay: float = 1e-4,
        patience: int = 0,
        phase_scale: float = 1.0,
        wavepacket_width: float = 1.0,
        device: str = "cuda",
        precision: str = "float32",
        random_state=None,
        verbose: bool = False,
    ):
        self.n_clusters = n_clusters
        self.basis_dim = basis_dim
        self.encoder = encoder
        self.temperature = temperature
        self.balance_weight = balance_weight
        self.lr = lr
        self.epochs = epochs
        self.weight_decay = weight_decay
        self.patience = patience
        self.phase_scale = phase_scale
        self.wavepacket_width = wavepacket_width
        self.device = device
        self.precision = precision
        self.random_state = random_state
        self.verbose = verbose

    # ------------------------------------------------------------------ #
    def _spectral_basis(self, psi: torch.Tensor) -> torch.Tensor:
        """Top-``n_clusters`` eigenvectors of the global density matrix."""
        rho = torch.einsum("nk,nl->kl", psi, psi.conj()) / psi.shape[0]
        rho = 0.5 * (rho + rho.conj().transpose(-1, -2))
        _, eigvecs = torch.linalg.eigh(rho)
        basis = eigvecs[:, -self.n_clusters:].flip(dims=(1,))
        return basis.detach()

    # ------------------------------------------------------------------ #
    def fit(self, X, y=None) -> "AOMLClusterer":
        if self.n_clusters < 2:
            raise ValueError("n_clusters must be >= 2")
        if self.basis_dim < self.n_clusters:
            raise ValueError("basis_dim must be >= n_clusters")
        self._resolve_runtime()

        X_np = check_array(X, dtype=self._np_dtype())
        self.n_features_in_ = X_np.shape[1]
        Xt = torch.from_numpy(np.ascontiguousarray(X_np)).to(self.device_)

        encoder = self._make_encoder(self.n_features_in_)
        encoder = self._make_net(encoder)

        def loss_fn(model):
            psi = model(Xt)
            with torch.no_grad():
                basis = self._spectral_basis(psi.detach())
            overlaps = (psi @ basis).abs().pow(2)
            probs = torch.softmax(overlaps / self.temperature, dim=-1)
            return cluster_entropy_loss(probs, balance_weight=self.balance_weight)

        self._optimize(encoder, loss_fn)

        encoder.eval()
        with torch.no_grad():
            psi = encoder(Xt)
            basis = self._spectral_basis(psi)
            overlaps = (psi @ basis).abs().pow(2)
            self.labels_ = overlaps.argmax(dim=-1).cpu().numpy()
        self.encoder_ = encoder
        self.basis_ = basis
        return self

    # ------------------------------------------------------------------ #
    def predict(self, X) -> np.ndarray:
        check_is_fitted(self, "encoder_")
        Xt = self._prepare_X(X)
        with torch.no_grad():
            psi = self.encoder_(Xt)
            overlaps = (psi @ self.basis_).abs().pow(2)
        return overlaps.argmax(dim=-1).cpu().numpy()

    def transform(self, X) -> np.ndarray:
        """Soft cluster-assignment probabilities of shape (N, n_clusters)."""
        check_is_fitted(self, "encoder_")
        Xt = self._prepare_X(X)
        with torch.no_grad():
            psi = self.encoder_(Xt)
            overlaps = (psi @ self.basis_).abs().pow(2)
            probs = torch.softmax(overlaps / self.temperature, dim=-1)
        return probs.cpu().numpy()

    def fit_predict(self, X, y=None) -> np.ndarray:
        return self.fit(X).labels_
