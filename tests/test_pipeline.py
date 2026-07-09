"""Unit tests for preprocessing and evaluation components."""

import sys
from pathlib import Path

import numpy as np
import pytest

# Allow imports from the project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluation import evaluate_clustering, noise_fraction
from preprocessing import preprocess


# ---------------------------------------------------------------------------
# Preprocessing tests
# ---------------------------------------------------------------------------

def _make_df(n: int = 50) -> "pd.DataFrame":
    import pandas as pd
    rng = np.random.default_rng(0)
    data = {
        "Channel": rng.integers(1, 3, n),
        "Region": rng.integers(1, 4, n),
        "Fresh": rng.integers(1000, 50000, n),
        "Milk": rng.integers(500, 30000, n),
        "Grocery": rng.integers(500, 40000, n),
        "Frozen": rng.integers(100, 20000, n),
        "Detergents_Paper": rng.integers(50, 15000, n),
        "Delicassen": rng.integers(50, 10000, n),
    }
    return pd.DataFrame(data)


def test_scaler_zero_mean():
    """After preprocessing, each feature should have mean approximately 0."""
    df = _make_df(100)
    X_scaled, _ = preprocess(df)
    assert np.allclose(X_scaled.mean(axis=0), 0, atol=1e-10), (
        "Scaled feature means should be ~0."
    )


def test_scaler_unit_variance():
    """After preprocessing, each feature should have std approximately 1."""
    df = _make_df(100)
    X_scaled, _ = preprocess(df)
    assert np.allclose(X_scaled.std(axis=0), 1, atol=1e-10), (
        "Scaled feature stds should be ~1."
    )


def test_preprocess_output_shape():
    """Preprocessing should return (n_samples, 6) - only spend columns."""
    df = _make_df(80)
    X_scaled, _ = preprocess(df)
    assert X_scaled.shape == (80, 6), f"Unexpected shape: {X_scaled.shape}"


def test_preprocess_no_nan():
    """Preprocessed array must contain no NaN or infinite values."""
    df = _make_df(50)
    X_scaled, _ = preprocess(df)
    assert not np.any(np.isnan(X_scaled)), "NaN found in scaled data."
    assert not np.any(np.isinf(X_scaled)), "Inf found in scaled data."


# ---------------------------------------------------------------------------
# Evaluation tests
# ---------------------------------------------------------------------------

def _dummy_labels(n: int, k: int) -> np.ndarray:
    """Evenly spaced cluster labels 0 .. k-1."""
    return np.tile(np.arange(k), n // k + 1)[:n]


def test_evaluate_returns_dict():
    """evaluate_clustering should return a dict with three metric keys."""
    rng = np.random.default_rng(1)
    X = rng.standard_normal((100, 6))
    labels = _dummy_labels(100, 3)
    metrics = evaluate_clustering(X, labels)
    assert metrics is not None
    assert set(metrics.keys()) == {"silhouette", "davies_bouldin", "calinski_harabasz"}


def test_silhouette_in_range():
    """Silhouette score must lie in [-1, 1]."""
    rng = np.random.default_rng(2)
    X = rng.standard_normal((120, 4))
    labels = _dummy_labels(120, 4)
    metrics = evaluate_clustering(X, labels)
    assert metrics is not None
    assert -1.0 <= metrics["silhouette"] <= 1.0


def test_evaluate_excludes_noise():
    """evaluate_clustering should handle DBSCAN-style -1 noise labels."""
    rng = np.random.default_rng(3)
    X = rng.standard_normal((100, 4))
    labels = _dummy_labels(100, 3)
    labels[0] = -1  # inject one noise point
    labels[1] = -1
    metrics = evaluate_clustering(X, labels)
    assert metrics is not None, "Should still return metrics with 2 noise points."


def test_evaluate_returns_none_for_single_cluster():
    """If all labels are the same, metrics cannot be computed."""
    X = np.random.default_rng(4).standard_normal((50, 4))
    labels = np.zeros(50, dtype=int)
    result = evaluate_clustering(X, labels)
    assert result is None


def test_noise_fraction():
    """noise_fraction should correctly report proportion of -1 labels."""
    labels = np.array([-1, -1, 0, 0, 1, 1, 1, 1])
    assert noise_fraction(labels) == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# Clustering label length tests
# ---------------------------------------------------------------------------

def test_kmeans_label_count():
    """K-Means should return one label per input sample."""
    from clustering import CustomerSegmentation
    X = np.random.default_rng(5).standard_normal((90, 6))
    seg = CustomerSegmentation(X)
    labels = seg.cluster_kmeans(n_clusters=3)
    assert len(labels) == 90


def test_hierarchical_label_count():
    """Hierarchical clustering should return one label per sample."""
    from clustering import CustomerSegmentation
    X = np.random.default_rng(6).standard_normal((75, 6))
    seg = CustomerSegmentation(X)
    labels = seg.cluster_hierarchical(n_clusters=4)
    assert len(labels) == 75


def test_dbscan_label_count():
    """DBSCAN should return one label per sample (including -1 for noise)."""
    from clustering import CustomerSegmentation
    X = np.random.default_rng(7).standard_normal((60, 6))
    seg = CustomerSegmentation(X)
    labels = seg.cluster_dbscan(eps=1.0, min_samples=5)
    assert len(labels) == 60
