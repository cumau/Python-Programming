"""Preprocessing pipeline: feature selection, log-transform, and scaling."""

import logging
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from data_loader import SPEND_COLUMNS

logger = logging.getLogger(__name__)


def preprocess(df: pd.DataFrame) -> Tuple[np.ndarray, StandardScaler]:
    """Select spend features, apply log1p transform, and standardise.

    Wholesale spend values are right-skewed (a few very large spenders).
    log1p compresses extreme values before StandardScaler centres and
    scales each feature to zero mean and unit variance - a prerequisite
    for distance-based clustering algorithms.

    Args:
        df: Raw DataFrame from data_loader.load_data().

    Returns:
        Tuple of (X_scaled, fitted_scaler) where X_scaled is an ndarray
        of shape (n_samples, 6) and fitted_scaler can invert the transform.
    """
    logger.info("Selecting spend features: %s", SPEND_COLUMNS)
    X = df[SPEND_COLUMNS].values.astype(float)

    logger.info("Applying log1p transform to reduce skewness.")
    X_log = np.log1p(X)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_log)
    logger.info(
        "Scaling complete. Feature means (should be ~0): %s",
        np.round(X_scaled.mean(axis=0), 4),
    )
    return X_scaled, scaler


def get_feature_names() -> list[str]:
    """Return the ordered list of spend feature names used in clustering."""
    return list(SPEND_COLUMNS)
