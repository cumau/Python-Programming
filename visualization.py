"""Plotting utilities: silhouette, PCA scatter, cluster profiles, elbow.

Each plot function accepts an optional ``filename``. When given, the figure is
saved under results/figures/ and closed (returns None). When omitted, the live
Figure is returned so callers (e.g. the Streamlit app) can render it directly.
"""

import logging
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for script execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples

logger = logging.getLogger(__name__)

FIGURES_DIR = Path("results/figures")


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _save_or_return(
    fig: plt.Figure,
    filename: Optional[str],
    description: str,
    **savefig_kwargs,
) -> Optional[plt.Figure]:
    """Save the figure if a filename is given (and close it), else return it."""
    if filename is None:
        return fig
    _ensure_dir(FIGURES_DIR)
    out = FIGURES_DIR / filename
    fig.savefig(out, dpi=150, **savefig_kwargs)
    plt.close(fig)
    logger.info("%s saved to %s", description, out)
    return None


def plot_silhouette(
    X: np.ndarray,
    labels: np.ndarray,
    title: str,
    filename: Optional[str] = None,
) -> Optional[plt.Figure]:
    """Build a silhouette analysis plot.

    Each cluster's silhouette coefficients are shown as horizontal bars,
    sorted by score. The average silhouette is marked with a dashed line.

    Args:
        X: Scaled feature matrix.
        labels: Cluster labels (must have >=2 distinct values, no -1 noise).
        title: Plot title.
        filename: Output filename (saved under results/figures/). If None,
            the Figure is returned instead of being saved.
    """
    sample_sil = silhouette_samples(X, labels)
    avg_sil = sample_sil.mean()
    unique_labels = sorted(set(labels))
    n_clusters = len(unique_labels)

    fig, ax = plt.subplots(figsize=(8, 5))
    y_lower = 10
    colors = plt.cm.tab10(np.linspace(0, 1, n_clusters))

    for i, cluster_id in enumerate(unique_labels):
        cluster_sil = np.sort(sample_sil[labels == cluster_id])
        size = cluster_sil.shape[0]
        y_upper = y_lower + size
        ax.fill_betweenx(
            np.arange(y_lower, y_upper),
            0,
            cluster_sil,
            facecolor=colors[i],
            edgecolor=colors[i],
            alpha=0.7,
        )
        ax.text(-0.05, y_lower + 0.5 * size, str(cluster_id))
        y_lower = y_upper + 10

    ax.axvline(x=avg_sil, color="red", linestyle="--", label=f"Avg = {avg_sil:.3f}")
    ax.set_title(title)
    ax.set_xlabel("Silhouette coefficient")
    ax.set_ylabel("Cluster")
    ax.legend(loc="upper right")
    ax.set_xlim([-0.2, 1.0])
    plt.tight_layout()
    return _save_or_return(fig, filename, "Silhouette plot")


def plot_pca_scatter(
    X: np.ndarray,
    labels: np.ndarray,
    title: str,
    filename: Optional[str] = None,
) -> Optional[plt.Figure]:
    """Project X to 2D via PCA and produce a scatter plot coloured by cluster.

    Args:
        X: Scaled feature matrix.
        labels: Cluster labels (-1 noise points shown in black).
        title: Plot title.
        filename: Output filename. If None, the Figure is returned.
    """
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)
    explained = pca.explained_variance_ratio_.sum() * 100

    fig, ax = plt.subplots(figsize=(7, 5))
    unique_labels = sorted(set(labels))
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))

    for i, lbl in enumerate(unique_labels):
        mask = labels == lbl
        color = "black" if lbl == -1 else colors[i]
        label_str = "Noise" if lbl == -1 else f"Cluster {lbl}"
        ax.scatter(coords[mask, 0], coords[mask, 1], c=[color], label=label_str, s=30, alpha=0.7)

    ax.set_title(f"{title}\n(PCA - {explained:.1f}% variance explained)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(markerscale=1.5, fontsize=8)
    plt.tight_layout()
    return _save_or_return(fig, filename, "PCA scatter")


def plot_cluster_profiles(
    df_orig: pd.DataFrame,
    labels: np.ndarray,
    feature_cols: list[str],
    title: str,
    filename: Optional[str] = None,
) -> Optional[plt.Figure]:
    """Bar chart of mean original spend per cluster per feature.

    Uses original (not log-scaled) values so the y-axis is interpretable
    in monetary units.

    Args:
        df_orig: DataFrame with original spend values.
        labels: Cluster labels.
        feature_cols: Column names to include.
        title: Plot title.
        filename: Output filename. If None, the Figure is returned.
    """
    df_plot = df_orig[feature_cols].copy()
    df_plot["Cluster"] = labels
    df_plot = df_plot[df_plot["Cluster"] != -1]
    profile = df_plot.groupby("Cluster")[feature_cols].mean()

    fig, ax = plt.subplots(figsize=(10, 5))
    profile.T.plot(kind="bar", ax=ax, color=plt.cm.tab10.colors[:len(profile)])
    ax.set_title(title)
    ax.set_xlabel("Spending Category")
    ax.set_ylabel("Mean Annual Spend (monetary units)")
    ax.legend(title="Cluster", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    return _save_or_return(fig, filename, "Cluster profile chart", bbox_inches="tight")


def plot_elbow(
    k_values: list[int],
    inertias: list[float],
    filename: Optional[str] = None,
) -> Optional[plt.Figure]:
    """Plot K-Means inertia vs K (elbow curve).

    Args:
        k_values: List of K values tested.
        inertias: Corresponding inertia values.
        filename: Output filename. If None, the Figure is returned.
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(k_values, inertias, marker="o", color="steelblue")
    ax.set_title("K-Means Elbow Curve")
    ax.set_xlabel("Number of Clusters (K)")
    ax.set_ylabel("Inertia")
    plt.tight_layout()
    return _save_or_return(fig, filename, "Elbow plot")


def plot_correlation_heatmap(
    df: pd.DataFrame,
    feature_cols: list[str],
    filename: Optional[str] = None,
) -> Optional[plt.Figure]:
    """Build a correlation heatmap for spend features.

    Args:
        df: DataFrame containing spend columns.
        feature_cols: Columns to include.
        filename: Output filename. If None, the Figure is returned.
    """
    corr = df[feature_cols].corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="Greys", ax=ax, linewidths=0.5)
    ax.set_title("Spend Feature Correlation Heatmap")
    plt.tight_layout()
    return _save_or_return(fig, filename, "Correlation heatmap")
