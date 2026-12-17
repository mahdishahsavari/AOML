"""Test suite for the AOML / SPN library.

Run with:
    pytest tests/ -v

The suite is intentionally lightweight (small basis_dim / epochs / datasets)
so it completes in under a minute on CPU, while still verifying:
  * quantum state encoding (normalization, complex dtype, gradients)
  * physics validity (density matrices Hermitian/PSD/unit-trace, T >= 0)
  * loss function mathematics (HS distance, entropy, margin ordering)
  * all three estimators on both inference paths
  * scikit-learn API compatibility (clone, get/set_params, NotFittedError)
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from sklearn.base import clone
from sklearn.datasets import make_blobs, make_classification, make_regression
from sklearn.exceptions import NotFittedError
from sklearn.metrics import accuracy_score, adjusted_rand_score, r2_score

from aoml import (
    AOMLClassifier,
    AOMLClusterer,
    AOMLRegressor,
    DensityMatrixNet,
    GaussianWavePacketEncoder,
    HilbertSpaceEncoder,
    SchrodingerPotentialNet,
)
from aoml.losses import (
    cluster_entropy_loss,
    energy_margin_loss,
    fidelity_cross_entropy,
    hilbert_schmidt_distance,
    pairwise_hs_separation,
    von_neumann_entropy,
)
from aoml.utils import (
    finite_difference_laplacian,
    inner_product_matrix,
    inverse_softplus,
    kinetic_energy,
    normalize_states,
    one_hot,
    pairwise_hilbert_distance2,
    resolve_device,
)

DEVICE = "cpu"
SEED = 42


# --------------------------------------------------------------------------- #
# Fixtures (small synthetic datasets, module-scoped for speed)
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def binary_data():
    return make_classification(
        n_samples=200, n_features=8, n_informative=6, n_redundant=0,
        n_classes=2, class_sep=2.5, random_state=SEED,
    )


@pytest.fixture(scope="module")
def multiclass_data():
    return make_classification(
        n_samples=240, n_features=8, n_informative=6, n_redundant=0,
        n_classes=3, n_clusters_per_class=1, class_sep=2.0, random_state=SEED,
    )


@pytest.fixture(scope="module")
def regression_data():
    return make_regression(
        n_samples=150, n_features=6, n_informative=4, noise=0.5, random_state=SEED
    )


@pytest.fixture(scope="module")
def blob_data():
    return make_blobs(
        n_samples=180, centers=3, cluster_std=0.6, n_features=4, random_state=SEED
    )


# --------------------------------------------------------------------------- #
# Encoders
# --------------------------------------------------------------------------- #
class TestEncoders:
    @pytest.mark.parametrize("mode", ["amp_phase", "phase_only"])
    def test_hilbert_encoder_shape_dtype_normalization(self, mode):
        enc = HilbertSpaceEncoder(in_features=5, basis_dim=16, mode=mode)
        psi = enc(torch.randn(12, 5))
        assert psi.shape == (12, 16)
        assert psi.is_complex()
        norms = psi.abs().pow(2).sum(dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    def test_hilbert_encoder_gradients_flow(self):
        enc = HilbertSpaceEncoder(in_features=4, basis_dim=8)
        loss = enc(torch.randn(6, 4)).abs().sum()
        loss.backward()
        grads = [p.grad for p in enc.parameters() if p.grad is not None]
        assert len(grads) > 0

    def test_hilbert_encoder_invalid_args(self):
        with pytest.raises(ValueError):
            HilbertSpaceEncoder(in_features=4, basis_dim=1)
        with pytest.raises(ValueError):
            HilbertSpaceEncoder(in_features=4, basis_dim=8, mode="bogus")

    def test_wavepacket_encoder(self):
        enc = GaussianWavePacketEncoder(in_features=5, basis_dim=16, width=1.0)
        psi = enc(torch.randn(10, 5))
        assert psi.shape == (10, 16)
        assert psi.is_complex()
        norms = psi.abs().pow(2).sum(dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


# --------------------------------------------------------------------------- #
# Utils
# --------------------------------------------------------------------------- #
class TestUtils:
    def test_normalize_states(self):
        psi = torch.randn(7, 9, dtype=torch.complex64)
        norms = normalize_states(psi).abs().pow(2).sum(-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    def test_pairwise_distance_diagonal_zero(self):
        psi = normalize_states(torch.randn(10, 8, dtype=torch.complex64))
        d2 = pairwise_hilbert_distance2(psi)
        assert torch.allclose(torch.diagonal(d2), torch.zeros(10), atol=1e-5)
        assert (d2 >= -1e-6).all()

    def test_pairwise_distance_normalized_identity(self):
        a = normalize_states(torch.randn(6, 8, dtype=torch.complex64))
        b = normalize_states(torch.randn(5, 8, dtype=torch.complex64))
        d2 = pairwise_hilbert_distance2(a, b)
        expected = (2.0 - 2.0 * inner_product_matrix(a, b).real).clamp_min(0.0)
        assert torch.allclose(d2, expected, atol=1e-4)

    def test_laplacian_negative_semidefinite(self):
        lap = finite_difference_laplacian(32, dtype=torch.float64)
        eigvals = torch.linalg.eigvalsh(lap)
        assert (eigvals <= 1e-9).all()

    def test_kinetic_energy_nonnegative(self):
        psi = normalize_states(torch.randn(20, 32, dtype=torch.complex64))
        lap = finite_difference_laplacian(32, dtype=torch.complex64)
        assert (kinetic_energy(psi, lap) >= -1e-6).all()

    def test_one_hot(self):
        oh = one_hot(torch.tensor([0, 2, 1]), 3)
        assert oh.shape == (3, 3)
        assert oh.sum().item() == 3

    def test_inverse_softplus_roundtrip(self):
        for v in (0.1, 1.0, 5.0):
            out = float(torch.nn.functional.softplus(
                torch.tensor(inverse_softplus(v))))
            assert abs(out - v) < 1e-5


# --------------------------------------------------------------------------- #
# Loss functions
# --------------------------------------------------------------------------- #
class TestLosses:
    def test_energy_margin_loss_ordering(self):
        # true class deepest
        good = torch.tensor([[0.1, 0.9, 0.8], [0.2, 0.95, 0.7]])
        # true class shallowest
        bad = torch.tensor([[0.9, 0.1, 0.8], [0.85, 0.7, 0.05]])
        y = torch.tensor([0, 0])
        assert energy_margin_loss(good, y, margin=0.0) < energy_margin_loss(
            bad, y, margin=0.0
        )

    def test_energy_margin_loss_positive(self):
        energies = torch.rand(10, 4)
        targets = torch.randint(0, 4, (10,))
        assert energy_margin_loss(energies, targets).item() > 0

    def test_fidelity_cross_entropy_matches_softmax_ce(self):
        fidelity = torch.rand(8, 3).clamp_min(1e-3)
        targets = torch.randint(0, 3, (8,))
        loss = fidelity_cross_entropy(fidelity, targets, temperature=0.5)
        expected = torch.nn.functional.cross_entropy(fidelity / 0.5, targets)
        assert torch.allclose(loss, expected, atol=1e-6)

    def test_hs_distance_zero_symmetry_positivity(self):
        psi = normalize_states(torch.randn(9, 5, dtype=torch.complex64))
        rho = torch.einsum("nk,nl->kl", psi, psi.conj()) / psi.shape[0]
        phi = normalize_states(torch.randn(9, 5, dtype=torch.complex64))
        sigma = torch.einsum("nk,nl->kl", phi, phi.conj()) / phi.shape[0]

        assert hilbert_schmidt_distance(
            rho, rho).item() == pytest.approx(0.0, abs=1e-5)
        d1 = hilbert_schmidt_distance(rho, sigma)
        d2 = hilbert_schmidt_distance(sigma, rho)
        assert torch.allclose(d1, d2, atol=1e-5)
        assert d1.item() >= 0

    def test_hs_distance_orthogonal_rank1(self):
        e0 = torch.zeros(4, dtype=torch.complex64)
        e1 = torch.zeros(4, dtype=torch.complex64)
        e0[0] = 1.0
        e1[1] = 1.0
        rho0 = torch.outer(e0, e0.conj())
        rho1 = torch.outer(e1, e1.conj())
        assert hilbert_schmidt_distance(
            rho0, rho1).item() == pytest.approx(2.0, abs=1e-5)

    def test_pairwise_hs_separation(self):
        rhos = torch.stack(
            [torch.outer(v, v.conj())
             for v in torch.eye(3, dtype=torch.complex64)]
        )
        assert pairwise_hs_separation(
            rhos).item() == pytest.approx(2.0, abs=1e-5)
        assert pairwise_hs_separation(rhos[:1]).item() == 0.0

    def test_von_neumann_entropy_pure_vs_maximally_mixed(self):
        K = 8
        pure = torch.zeros(K, K, dtype=torch.complex128)
        pure[0, 0] = 1.0
        mixed = torch.eye(K, dtype=torch.complex128) / K
        assert von_neumann_entropy(pure).item() == pytest.approx(0.0, abs=1e-6)
        assert von_neumann_entropy(mixed).item() == pytest.approx(
            float(np.log(K)), abs=1e-6
        )

    def test_cluster_entropy_loss_crisp_balanced_minimum(self):
        probs = torch.softmax(torch.randn(50, 4), dim=-1)
        assert torch.isfinite(cluster_entropy_loss(probs, balance_weight=1.0))
        # 48 one-hot rows, perfectly balanced
        crisp = torch.eye(4).repeat(12, 1)
        loss = cluster_entropy_loss(crisp, balance_weight=1.0)
        # sample entropy = 0, marginal entropy = log(4)  ->  loss = -log(4)
        assert loss.item() == pytest.approx(-float(np.log(4)), abs=1e-6)


# --------------------------------------------------------------------------- #
# Model cores (physics validity)
# --------------------------------------------------------------------------- #
class TestModelCores:
    def test_path1_requires_memory_before_inference(self):
        net = SchrodingerPotentialNet(HilbertSpaceEncoder(4, 8))
        psi = net.encode(torch.randn(5, 4))
        with pytest.raises(RuntimeError):
            net.inference_energies(psi)

    def test_path2_requires_memory_before_inference(self):
        net = DensityMatrixNet(HilbertSpaceEncoder(4, 8))
        psi = net.encode(torch.randn(5, 4))
        with pytest.raises(RuntimeError):
            net.inference_fidelities(psi)

    def test_density_matrices_are_valid_quantum_states(self):
        net = DensityMatrixNet(HilbertSpaceEncoder(4, 8))
        X = torch.randn(30, 4)
        y = torch.tensor([0] * 10 + [1] * 10 + [2] * 10)
        psi = net.encode(X)
        rho, counts = net.class_density_matrices(psi, y, 3)

        assert rho.shape == (3, 8, 8)
        assert torch.equal(counts.long(), torch.tensor([10, 10, 10]))
        # Hermitian
        assert torch.allclose(rho, rho.conj().transpose(-1, -2), atol=1e-5)
        # Unit trace
        traces = torch.diagonal(rho, dim1=-2, dim2=-1).real.sum(-1)
        assert torch.allclose(traces, torch.ones(3), atol=1e-4)
        # Positive semi-definite
        assert (torch.linalg.eigvalsh(rho) >= -1e-5).all()


# --------------------------------------------------------------------------- #
# AOMLClassifier
# --------------------------------------------------------------------------- #
class TestAOMLClassifier:
    @pytest.mark.parametrize("path", ["density_matrix", "schrodinger"])
    def test_fit_predict_learns_binary(self, binary_data, path):
        X, y = binary_data
        clf = AOMLClassifier(
            path=path, basis_dim=16, epochs=120, lr=1e-2,
            device=DEVICE, random_state=SEED,
        )
        clf.fit(X, y)
        assert accuracy_score(y, clf.predict(X)) > 0.85
        assert 0 < len(clf.loss_history_) <= 120

    @pytest.mark.parametrize("path", ["density_matrix", "schrodinger"])
    def test_predict_proba_properties(self, multiclass_data, path):
        X, y = multiclass_data
        clf = AOMLClassifier(
            path=path, basis_dim=16, epochs=40, lr=1e-2,
            device=DEVICE, random_state=SEED,
        )
        clf.fit(X, y)
        proba = clf.predict_proba(X)
        assert proba.shape == (X.shape[0], 3)
        assert np.all((proba >= 0) & (proba <= 1))
        assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-4)
        assert np.array_equal(clf.classes_, np.unique(y))

    def test_string_labels(self, multiclass_data):
        X, y_int = multiclass_data
        y_str = np.array(["alpha", "beta", "gamma"])[y_int]
        clf = AOMLClassifier(
            basis_dim=16, epochs=30, lr=1e-2, device=DEVICE, random_state=SEED
        )
        clf.fit(X, y_str)
        preds = clf.predict(X)
        assert set(np.unique(preds)) <= {"alpha", "beta", "gamma"}
        assert accuracy_score(y_str, preds) > 0.5

    def test_prototype_memory_mode(self, binary_data):
        X, y = binary_data
        clf = AOMLClassifier(
            path="schrodinger", memory="prototype", basis_dim=16,
            epochs=120, lr=1e-2, device=DEVICE, random_state=SEED,
        )
        clf.fit(X, y)
        assert accuracy_score(y, clf.predict(X)) > 0.75

    def test_decision_function_shape(self, binary_data):
        X, y = binary_data
        clf = AOMLClassifier(
            basis_dim=16, epochs=20, lr=1e-2, device=DEVICE, random_state=SEED
        )
        clf.fit(X, y)
        assert clf.decision_function(X).shape == (X.shape[0], 2)

    def test_not_fitted_raises(self, binary_data):
        X, _ = binary_data
        with pytest.raises(NotFittedError):
            AOMLClassifier().predict(X)
        with pytest.raises(NotFittedError):
            AOMLClassifier().predict_proba(X)

    def test_invalid_path_raises(self, binary_data):
        X, y = binary_data
        with pytest.raises(ValueError):
            AOMLClassifier(path="bogus").fit(X, y)

    def test_single_class_raises(self, binary_data):
        X, y = binary_data
        with pytest.raises(ValueError):
            AOMLClassifier(basis_dim=8, epochs=5, device=DEVICE).fit(
                X, np.zeros_like(y)
            )

    def test_feature_mismatch_raises(self, binary_data):
        X, y = binary_data
        clf = AOMLClassifier(
            basis_dim=8, epochs=10, lr=1e-2, device=DEVICE, random_state=SEED
        )
        clf.fit(X, y)
        with pytest.raises(ValueError):
            clf.predict(X[:, :-1])

    def test_wavepacket_encoder_smoke(self, binary_data):
        X, y = binary_data
        clf = AOMLClassifier(
            encoder="wavepacket", basis_dim=8, epochs=15, lr=1e-2,
            device=DEVICE, random_state=SEED,
        )
        clf.fit(X, y)
        assert clf.predict(X).shape == y.shape

    def test_float64_precision(self, binary_data):
        X, y = binary_data
        clf = AOMLClassifier(
            basis_dim=8, epochs=15, lr=1e-2, precision="float64",
            device=DEVICE, random_state=SEED,
        )
        clf.fit(X, y)
        assert clf.predict_proba(X).dtype == np.float64


# --------------------------------------------------------------------------- #
# AOMLRegressor
# --------------------------------------------------------------------------- #
class TestAOMLRegressor:
    @pytest.mark.parametrize("path", ["density_matrix", "schrodinger"])
    def test_fit_predict_and_memory_reconstruction(self, regression_data, path):
        X, y = regression_data
        reg = AOMLRegressor(
            path=path, basis_dim=16, epochs=80, lr=1e-2,
            device=DEVICE, random_state=SEED,
        )
        reg.fit(X, y)
        pred = reg.predict(X)
        assert pred.shape == (X.shape[0],)
        assert np.isfinite(pred).all()
        # The memory bank contains self-overlaps (kappa_ii = 1), so training
        # targets must be reconstructed almost exactly.
        assert r2_score(y, pred) > 0.8

    @pytest.mark.parametrize("path", ["density_matrix", "schrodinger"])
    def test_generalization_beats_mean_baseline(self, path):
        X, y = make_regression(
            n_samples=200, n_features=6, n_informative=4, noise=0.3,
            random_state=SEED + 1,
        )
        X_tr, X_te, y_tr, y_te = X[:150], X[150:], y[:150], y[150:]
        reg = AOMLRegressor(
            path=path, basis_dim=24, epochs=120, lr=1e-2,
            device=DEVICE, random_state=SEED,
        )
        reg.fit(X_tr, y_tr)
        assert r2_score(y_te, reg.predict(X_te)) > 0.0

    def test_standardize_target_flag(self, regression_data):
        X, y = regression_data
        for flag in (True, False):
            reg = AOMLRegressor(
                basis_dim=8, epochs=20, lr=1e-2, standardize_target=flag,
                device=DEVICE, random_state=SEED,
            )
            reg.fit(X, y)
            assert np.isfinite(reg.predict(X)).all()

    def test_not_fitted_raises(self, regression_data):
        X, _ = regression_data
        with pytest.raises(NotFittedError):
            AOMLRegressor().predict(X)

    def test_invalid_path_raises(self, regression_data):
        X, y = regression_data
        with pytest.raises(ValueError):
            AOMLRegressor(path="bogus").fit(X, y)


# --------------------------------------------------------------------------- #
# AOMLClusterer
# --------------------------------------------------------------------------- #
class TestAOMLClusterer:
    def test_fit_predict_blobs(self, blob_data):
        X, y_true = blob_data
        clu = AOMLClusterer(
            n_clusters=3, basis_dim=16, epochs=80, lr=1e-2,
            device=DEVICE, random_state=SEED,
        )
        labels = clu.fit_predict(X)
        assert labels.shape == (X.shape[0],)
        assert set(np.unique(labels)) <= {0, 1, 2}
        assert adjusted_rand_score(y_true, labels) > 0.5
        assert np.array_equal(clu.predict(X), labels)  # consistency

    def test_transform_soft_assignments(self, blob_data):
        X, _ = blob_data
        clu = AOMLClusterer(
            n_clusters=3, basis_dim=16, epochs=40, lr=1e-2,
            device=DEVICE, random_state=SEED,
        )
        clu.fit(X)
        probs = clu.transform(X)
        assert probs.shape == (X.shape[0], 3)
        assert np.all((probs >= 0) & (probs <= 1))
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)

    def test_invalid_config_raises(self, blob_data):
        X, _ = blob_data
        with pytest.raises(ValueError):
            AOMLClusterer(n_clusters=1).fit(X)
        with pytest.raises(ValueError):
            AOMLClusterer(n_clusters=8, basis_dim=4).fit(X)

    def test_not_fitted_raises(self, blob_data):
        X, _ = blob_data
        with pytest.raises(NotFittedError):
            AOMLClusterer().predict(X)


# --------------------------------------------------------------------------- #
# Scikit-learn compatibility
# --------------------------------------------------------------------------- #
class TestSklearnCompatibility:
    def test_clone_preserves_params(self):
        clf = AOMLClassifier(path="schrodinger",
                             basis_dim=32, epochs=7, lr=0.01)
        cloned = clone(clf)
        assert cloned is not clf
        assert cloned.get_params() == clf.get_params()

    def test_get_set_params_roundtrip(self):
        reg = AOMLRegressor()
        params = reg.get_params()
        assert params["path"] == "density_matrix"
        assert params["basis_dim"] == 64
        reg.set_params(epochs=11, basis_dim=32)
        assert reg.epochs == 11
        assert reg.basis_dim == 32

    def test_classifier_exposes_sklearn_attributes(self, binary_data):
        X, y = binary_data
        clf = AOMLClassifier(
            basis_dim=8, epochs=10, lr=1e-2, device=DEVICE, random_state=SEED
        )
        clf.fit(X, y)
        assert clf.n_features_in_ == X.shape[1]
        assert len(clf.classes_) == 2


# --------------------------------------------------------------------------- #
# Devices
# --------------------------------------------------------------------------- #
class TestDevices:
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_classifier_on_cuda(self, binary_data):
        X, y = binary_data
        clf = AOMLClassifier(
            basis_dim=8, epochs=15, lr=1e-2, device="cuda", random_state=SEED
        )
        clf.fit(X, y)
        assert clf.predict(X).shape == y.shape

    def test_cuda_fallback_to_cpu(self):
        if torch.cuda.is_available():
            pytest.skip("CUDA is available; fallback path not applicable")
        with pytest.warns(RuntimeWarning):
            dev = resolve_device("cuda")
        assert dev.type == "cpu"
