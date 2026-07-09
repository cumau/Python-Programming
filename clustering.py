"""Clustering algorithms: K-Means, Agglomerative, and DBSCAN."""

import logging
from typing import Any

import numpy as np
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans

logger = logging.getLogger(__name__)


class CustomerSegmentation:
    """Encapsulates clustering methods for customer spend data.

    Attributes:
        X_scaled: Preprocessed feature matrix (n_samples, n_features).
    """

    def __init__(self, X_scaled: np.ndarray) -> None:
        if X_scaled.ndim != 2:
            raise ValueError("X_scaled must be a 2-D array.")
        self.X_scaled = X_scaled
        logger.info("CustomerSegmentation initialised with %d samples.", X_scaled.shape[0])

    def cluster_kmeans(self, n_clusters: int, random_state: int = 42) -> np.ndarray:
        """Run K-Means and return integer cluster labels.

        Args:
            n_clusters: Number of clusters K.
            random_state: Seed for reproducibility.

        Returns:
            Integer label array of shape (n_samples,).
        """
        logger.info("Fitting K-Means with K=%d", n_clusters)
        km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
        labels = km.fit_predict(self.X_scaled)
        logger.info("K-Means inertia: %.4f", km.inertia_)
        return labels

    def cluster_hierarchical(self, n_clusters: int, linkage: str = "ward") -> np.ndarray:
        """Run Agglomerative Hierarchical Clustering.

        Args:
            n_clusters: Number of clusters.
            linkage: Linkage criterion ('ward', 'complete', 'average', 'single').

        Returns:
            Integer label array of shape (n_samples,).
        """
        logger.info("Fitting Agglomerative Clustering with K=%d, linkage=%s", n_clusters, linkage)
        hc = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage)
        labels = hc.fit_predict(self.X_scaled)
        return labels

    def cluster_dbscan(self, eps: float, min_samples: int) -> np.ndarray:
        """Run DBSCAN density-based clustering.

        Points labelled -1 are noise (not assigned to any cluster).

        Args:
            eps: Neighbourhood radius.
            min_samples: Minimum neighbours to form a core point.

        Returns:
            Integer label array of shape (n_samples,); -1 denotes noise.
        """
        logger.info("Fitting DBSCAN with eps=%.3f, min_samples=%d", eps, min_samples)
        db = DBSCAN(eps=eps, min_samples=min_samples)
        labels = db.fit_predict(self.X_scaled)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = (labels == -1).sum()
        logger.info("DBSCAN: %d clusters found, %d noise points", n_clusters, n_noise)
        return labels


def find_best_k(
    segmenter: CustomerSegmentation,
    k_range: range,
    method: str = "kmeans",
) -> dict[int, float]:
    """Compute silhouette scores for a range of K values.

    Args:
        segmenter: Fitted CustomerSegmentation instance.
        k_range: Range of K values to evaluate (e.g. range(2, 7)).
        method: 'kmeans' or 'hierarchical'.

    Returns:
        Dict mapping K -> silhouette score.
    """
    from evaluation import evaluate_clustering

    scores: dict[int, float] = {}
    for k in k_range:
        if method == "kmeans":
            labels = segmenter.cluster_kmeans(k)
        else:
            labels = segmenter.cluster_hierarchical(k)
        metrics = evaluate_clustering(segmenter.X_scaled, labels)
        if metrics is not None:
            scores[k] = metrics["silhouette"]
            logger.info("%s K=%d silhouette=%.4f", method.upper(), k, scores[k])
    return scores
