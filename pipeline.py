"""Shared experiment sweep - the single implementation used by both the batch
pipeline (main.py) and the web dashboard (app.py).

Previously this K-Means / Hierarchical / DBSCAN sweep was copy-pasted in two
places that could drift apart. It now lives here so both callers stay in sync.
"""

import logging

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from clustering import CustomerSegmentation
from config import (
    DBSCAN_EPS_GRID,
    DBSCAN_MIN_SAMPLES,
    K_RANGE,
    RANDOM_STATE,
)
from evaluation import evaluate_clustering, noise_fraction

logger = logging.getLogger(__name__)


def run_experiment_sweep(X_scaled: np.ndarray) -> tuple[pd.DataFrame, list[float]]:
    """Run every clustering configuration and collect quality metrics.

    Covers K-Means and Hierarchical (Ward) for K in ``K_RANGE`` and DBSCAN
    across ``DBSCAN_EPS_GRID`` (fixed ``DBSCAN_MIN_SAMPLES``).

    Args:
        X_scaled: Preprocessed feature matrix (n_samples, n_features).

    Returns:
        Tuple of (metrics DataFrame, list of K-Means inertias for the elbow
        curve). The DataFrame has columns: algorithm, params, silhouette,
        davies_bouldin, calinski_harabasz, and (DBSCAN only) n_clusters_found
        and noise_fraction. Rows for configurations with fewer than two
        clusters carry NaN metric cells.
    """
    segmenter = CustomerSegmentation(X_scaled)
    records: list[dict] = []
    inertias: list[float] = []

    # --- K-Means -----------------------------------------------------------
    for k in K_RANGE:
        labels = segmenter.cluster_kmeans(k, random_state=RANDOM_STATE)
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit(X_scaled)
        inertias.append(km.inertia_)
        rec = {"algorithm": "K-Means", "params": f"K={k}"}
        metrics = evaluate_clustering(X_scaled, labels)
        if metrics:
            rec.update(metrics)
        records.append(rec)

    # --- Hierarchical (Ward) ----------------------------------------------
    for k in K_RANGE:
        labels = segmenter.cluster_hierarchical(k, linkage="ward")
        rec = {"algorithm": "Hierarchical (Ward)", "params": f"K={k}"}
        metrics = evaluate_clustering(X_scaled, labels)
        if metrics:
            rec.update(metrics)
        records.append(rec)

    # --- DBSCAN ------------------------------------------------------------
    for eps in DBSCAN_EPS_GRID:
        labels = segmenter.cluster_dbscan(eps=eps, min_samples=DBSCAN_MIN_SAMPLES)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        rec = {
            "algorithm": "DBSCAN",
            "params": f"eps={eps}, min_samples={DBSCAN_MIN_SAMPLES}",
            "n_clusters_found": n_clusters,
            "noise_fraction": round(noise_fraction(labels), 4),
        }
        metrics = evaluate_clustering(X_scaled, labels)
        if metrics:
            rec.update(metrics)
        records.append(rec)

    metrics_df = pd.DataFrame(records)
    logger.info("Experiment sweep complete: %d configurations.", len(metrics_df))
    return metrics_df, inertias


def best_config(metrics_df: pd.DataFrame, algorithm: str) -> dict | None:
    """Return the highest-silhouette row for one algorithm as a dict.

    Args:
        metrics_df: Output of run_experiment_sweep().
        algorithm: One of the algorithm names present in the DataFrame.

    Returns:
        The best row as a dict, or None if no valid (>=2 cluster) row exists.
    """
    subset = metrics_df[metrics_df["algorithm"] == algorithm]
    if "silhouette" not in subset.columns:
        return None
    subset = subset.dropna(subset=["silhouette"])
    if subset.empty:
        return None
    return subset.loc[subset["silhouette"].idxmax()].to_dict()
