"""Tests for the refactored shared pipeline and the Kenyan persona layer."""

import sys
from pathlib import Path

import numpy as np

# Allow imports from the project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from clustering import CustomerSegmentation
from config import K_RANGE, SPEND_COLUMNS
from pipeline import best_config, run_experiment_sweep
from preprocessing import preprocess
from segments import label_segments
from tests.test_pipeline import _make_df


# ---------------------------------------------------------------------------
# pipeline.run_experiment_sweep
# ---------------------------------------------------------------------------

def test_sweep_returns_expected_shape():
    """Sweep yields metric rows for every configuration and one inertia per K."""
    df = _make_df(120)
    X_scaled, _ = preprocess(df)
    metrics_df, inertias = run_experiment_sweep(X_scaled)

    # KMeans + Hierarchical over K_RANGE, plus DBSCAN grid rows.
    assert len(metrics_df) > len(K_RANGE)
    assert len(inertias) == len(K_RANGE)
    assert {"algorithm", "params"}.issubset(metrics_df.columns)
    assert set(metrics_df["algorithm"]) >= {"K-Means", "Hierarchical (Ward)", "DBSCAN"}


def test_best_config_picks_max_silhouette():
    """best_config returns the highest-silhouette K-Means row, or None."""
    df = _make_df(120)
    X_scaled, _ = preprocess(df)
    metrics_df, _ = run_experiment_sweep(X_scaled)

    best = best_config(metrics_df, "K-Means")
    assert best is not None
    km_rows = metrics_df[metrics_df["algorithm"] == "K-Means"].dropna(subset=["silhouette"])
    assert best["silhouette"] == km_rows["silhouette"].max()


def test_best_config_none_for_unknown_algorithm():
    df = _make_df(80)
    X_scaled, _ = preprocess(df)
    metrics_df, _ = run_experiment_sweep(X_scaled)
    assert best_config(metrics_df, "Nonexistent") is None


# ---------------------------------------------------------------------------
# segments.label_segments
# ---------------------------------------------------------------------------

def test_label_segments_one_persona_per_cluster():
    """Each non-noise cluster becomes exactly one persona with content."""
    df = _make_df(150)
    X_scaled, _ = preprocess(df)
    labels = CustomerSegmentation(X_scaled).cluster_kmeans(3)

    personas = label_segments(df, labels, SPEND_COLUMNS)
    assert len(personas) == len(set(labels))
    for p in personas:
        assert p.name and isinstance(p.name, str)
        assert p.actions, "every persona needs at least one recommended action"
        assert p.size > 0
        assert set(p.profile.keys()) == set(SPEND_COLUMNS)


def test_label_segments_shares_sum_to_one():
    """Size and revenue shares should each cover the whole population."""
    df = _make_df(150)
    X_scaled, _ = preprocess(df)
    labels = CustomerSegmentation(X_scaled).cluster_kmeans(4)

    personas = label_segments(df, labels, SPEND_COLUMNS)
    assert sum(p.size_share for p in personas) == \
        __import__("pytest").approx(1.0, abs=1e-2)
    assert sum(p.revenue_share for p in personas) == \
        __import__("pytest").approx(1.0, abs=1e-2)


def test_label_segments_names_unique():
    """Collisions on a base persona name are disambiguated by tier suffix."""
    df = _make_df(200)
    X_scaled, _ = preprocess(df)
    labels = CustomerSegmentation(X_scaled).cluster_kmeans(5)

    personas = label_segments(df, labels, SPEND_COLUMNS)
    names = [p.name for p in personas]
    assert len(names) == len(set(names)), "persona names must be unique"


def test_label_segments_ignores_noise():
    """DBSCAN-style -1 labels are excluded from personas."""
    df = _make_df(120)
    X_scaled, _ = preprocess(df)
    labels = CustomerSegmentation(X_scaled).cluster_kmeans(3)
    labels[:5] = -1

    personas = label_segments(df, labels, SPEND_COLUMNS)
    assert all(p.cluster_id != -1 for p in personas)
    assert sum(p.size for p in personas) == len(labels) - 5
