"""Internal clustering evaluation metrics."""

import logging
from typing import Optional

import numpy as np
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

logger = logging.getLogger(__name__)

MetricsDict = dict[str, float]


def evaluate_clustering(X: np.ndarray, labels: np.ndarray) -> Optional[MetricsDict]:
    """Compute silhouette, Davies-Bouldin, and Calinski-Harabasz scores.

    DBSCAN can produce noise points (label == -1). These are excluded from
    metric calculation because they do not belong to any cluster. If fewer
    than two non-noise clusters exist, metrics cannot be computed.

    Args:
        X: Feature matrix used for clustering (n_samples, n_features).
        labels: Cluster label array (n_samples,). -1 means noise.

    Returns:
        Dict with keys 'silhouette', 'davies_bouldin', 'calinski_harabasz',
        or None if fewer than two clusters are present.
    """
    mask = labels != -1
    X_valid = X[mask]
    labels_valid = labels[mask]

    unique_clusters = set(labels_valid)
    if len(unique_clusters) < 2:
        logger.warning(
            "Cannot compute metrics: only %d cluster(s) found (after removing noise).",
            len(unique_clusters),
        )
        return None

    sil = silhouette_score(X_valid, labels_valid)
    dbi = davies_bouldin_score(X_valid, labels_valid)
    chi = calinski_harabasz_score(X_valid, labels_valid)

    metrics: MetricsDict = {
        "silhouette": round(float(sil), 4),
        "davies_bouldin": round(float(dbi), 4),
        "calinski_harabasz": round(float(chi), 4),
    }
    logger.info("Metrics - Silhouette: %.4f  DBI: %.4f  CHI: %.4f", sil, dbi, chi)
    return metrics


def noise_fraction(labels: np.ndarray) -> float:
    """Return the fraction of points labelled as noise by DBSCAN.

    Args:
        labels: Label array where -1 indicates a noise point.

    Returns:
        Float in [0, 1].
    """
    return float((labels == -1).sum() / len(labels))
