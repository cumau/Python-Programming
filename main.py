"""Orchestrates the customer segmentation pipeline end-to-end.

Usage:
    python main.py

Outputs (written to results/):
    metrics.csv           - silhouette / DBI / CHI for every configuration
    cluster_assignments.csv - sample-level cluster labels for best K-Means
    figures/              - PNG plots
"""

import logging
import sys
from pathlib import Path

from clustering import CustomerSegmentation, find_best_k
from config import (
    DATA_PATH,
    DBSCAN_MIN_SAMPLES,
    K_RANGE,
    RANDOM_STATE,
    RESULTS_DIR,
    SPEND_COLUMNS,
)
from data_loader import describe_dataset, ensure_dataset, load_data
from pipeline import best_config, run_experiment_sweep
from preprocessing import preprocess
from visualization import (
    plot_cluster_profiles,
    plot_correlation_heatmap,
    plot_elbow,
    plot_pca_scatter,
    plot_silhouette,
)

# Ensure results dir exists before FileHandler is created
RESULTS_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(RESULTS_DIR / "experiment.log", mode="w"),
    ],
)
logger = logging.getLogger(__name__)


def _ensure_results_dir() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "figures").mkdir(exist_ok=True)


def main() -> None:
    _ensure_results_dir()
    ensure_dataset(DATA_PATH)

    # --- 1. Load and inspect ---
    df = load_data(DATA_PATH)
    stats = describe_dataset(df)
    logger.info("Dataset statistics:\n%s", stats.to_string())
    stats.to_csv(RESULTS_DIR / "dataset_stats.csv")

    # --- 2. EDA plots ---
    plot_correlation_heatmap(df, SPEND_COLUMNS, "correlation_heatmap.png")

    # --- 3. Preprocess ---
    X_scaled, _ = preprocess(df)
    segmenter = CustomerSegmentation(X_scaled)

    # --- 4. Run the full experiment sweep (shared with the dashboard) ---
    logger.info("=== Clustering experiment sweep ===")
    metrics_df, inertias = run_experiment_sweep(X_scaled)
    metrics_df.to_csv(RESULTS_DIR / "metrics.csv", index=False)
    logger.info("Metrics saved to %s", RESULTS_DIR / "metrics.csv")
    plot_elbow(list(K_RANGE), inertias, "elbow_kmeans.png")

    # --- 5. Best K-Means: detailed analysis ---
    best_k_scores = find_best_k(segmenter, K_RANGE, method="kmeans")
    best_k = max(best_k_scores, key=best_k_scores.get)
    logger.info("Best K for K-Means by silhouette: K=%d (score=%.4f)", best_k, best_k_scores[best_k])

    best_labels = segmenter.cluster_kmeans(best_k, random_state=RANDOM_STATE)
    plot_silhouette(X_scaled, best_labels, f"K-Means Silhouette (K={best_k})", f"silhouette_kmeans_k{best_k}.png")
    plot_pca_scatter(X_scaled, best_labels, f"K-Means Clusters (K={best_k})", f"pca_kmeans_k{best_k}.png")
    plot_cluster_profiles(df, best_labels, SPEND_COLUMNS, f"K-Means Cluster Profiles (K={best_k})", f"profiles_kmeans_k{best_k}.png")

    # Save cluster assignments
    df_out = df[SPEND_COLUMNS].copy()
    df_out["KMeans_Cluster"] = best_labels
    df_out.to_csv(RESULTS_DIR / "cluster_assignments.csv", index=False)

    # --- 6. Best Hierarchical: plots ---
    hc_scores = find_best_k(segmenter, K_RANGE, method="hierarchical")
    best_k_hc = max(hc_scores, key=hc_scores.get)
    hc_labels = segmenter.cluster_hierarchical(best_k_hc, linkage="ward")
    plot_pca_scatter(X_scaled, hc_labels, f"Hierarchical Clusters (K={best_k_hc})", f"pca_hierarchical_k{best_k_hc}.png")

    # --- 7. Best DBSCAN: plots ---
    best_db = best_config(metrics_df, "DBSCAN")
    if best_db is not None:
        best_eps = float(best_db["params"].split(",")[0].split("=")[1])
        db_labels = segmenter.cluster_dbscan(eps=best_eps, min_samples=DBSCAN_MIN_SAMPLES)
        plot_pca_scatter(X_scaled, db_labels, f"DBSCAN Clusters (eps={best_eps})", f"pca_dbscan_eps{best_eps}.png")

    logger.info("Pipeline complete. All results in %s", RESULTS_DIR)


if __name__ == "__main__":
    main()
