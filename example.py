"""End-to-end demonstration of the AOML / SPN library.

Runs three experiments on synthetic data:
  1. Multi-class classification with BOTH inference paths.
  2. Regression with quantum-kernel interpolation (both paths).
  3. Unsupervised clustering via density-matrix spectral decomposition.

Usage:
    python example.py
"""

import time

import numpy as np
import torch
from sklearn.datasets import make_blobs, make_classification, make_regression
from sklearn.metrics import accuracy_score, adjusted_rand_score, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from aoml import AOMLClassifier, AOMLClusterer, AOMLRegressor


def banner(title: str) -> None:
    print("\n" + "=" * 74)
    print(title)
    print("=" * 74)


def run_classification(device: str) -> None:
    banner("1) CLASSIFICATION -- make_classification (4 classes, 16 features)")
    X, y = make_classification(
        n_samples=1000,
        n_features=16,
        n_informative=12,
        n_redundant=2,
        n_classes=4,
        n_clusters_per_class=1,
        class_sep=1.2,
        random_state=42,
    )
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    scaler = StandardScaler().fit(X_tr)
    X_tr, X_te = scaler.transform(X_tr), scaler.transform(X_te)

    for path in ("density_matrix", "schrodinger"):
        clf = AOMLClassifier(
            path=path,
            basis_dim=64,
            sigma=1.0,
            temperature=0.1,
            lr=1e-2,
            epochs=250,
            weight_decay=1e-4,
            device=device,
            precision="float32",
            random_state=42,
        )
        t0 = time.time()
        clf.fit(X_tr, y_tr)
        elapsed = time.time() - t0

        y_pred = clf.predict(X_te)
        proba = clf.predict_proba(X_te)
        acc = accuracy_score(y_te, y_pred)
        print(
            f"  path={path:<15} | test accuracy = {acc:.4f} | "
            f"fit time = {elapsed:.1f}s | proba shape = {proba.shape} | "
            f"row sum = {proba.sum(axis=1).mean():.4f}"
        )


def run_regression(device: str) -> None:
    banner("2) REGRESSION -- make_regression (12 features, noise=5)")
    X, y = make_regression(
        n_samples=700, n_features=12, n_informative=9, noise=5.0, random_state=7
    )
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, random_state=7)
    scaler = StandardScaler().fit(X_tr)
    X_tr, X_te = scaler.transform(X_tr), scaler.transform(X_te)

    for path in ("density_matrix", "schrodinger"):
        reg = AOMLRegressor(
            path=path,
            basis_dim=64,
            sigma=1.0,
            lr=1e-2,
            epochs=300,
            device=device,
            random_state=7,
        )
        t0 = time.time()
        reg.fit(X_tr, y_tr)
        elapsed = time.time() - t0

        r2 = r2_score(y_te, reg.predict(X_te))
        print(
            f"  path={path:<15} | test R^2 = {r2:.4f} | fit time = {elapsed:.1f}s"
        )


def run_clustering(device: str) -> None:
    banner("3) CLUSTERING -- make_blobs (3 Gaussian blobs, 8 features)")
    X, y_true = make_blobs(
        n_samples=750, centers=3, cluster_std=1.1, n_features=8, random_state=3
    )
    X = StandardScaler().fit_transform(X)

    clu = AOMLClusterer(
        n_clusters=3,
        basis_dim=32,
        temperature=0.1,
        balance_weight=1.0,
        lr=1e-2,
        epochs=250,
        device=device,
        random_state=3,
    )
    t0 = time.time()
    labels = clu.fit_predict(X)
    elapsed = time.time() - t0

    ari = adjusted_rand_score(y_true, labels)
    soft = clu.transform(X)
    print(f"  ARI = {ari:.4f} | fit time = {elapsed:.1f}s")
    print(
        f"  soft assignments: shape={soft.shape}, "
        f"row sums ~ {soft.sum(axis=1).mean():.3f}, "
        f"mean confidence = {soft.max(axis=1).mean():.3f}"
    )


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"AOML / SPN demo | torch={torch.__version__} | device={device}")
    run_classification(device)
    run_regression(device)
    run_clustering(device)
    print("\nAll experiments completed.")


if __name__ == "__main__":
    main()
