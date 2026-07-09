"""Load, download, and validate the UCI Wholesale Customers dataset."""

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

EXPECTED_COLUMNS = {
    "Channel", "Region",
    "Fresh", "Milk", "Grocery", "Frozen", "Detergents_Paper", "Delicassen",
}

SPEND_COLUMNS = ["Fresh", "Milk", "Grocery", "Frozen", "Detergents_Paper", "Delicassen"]

# Local defaults (kept here, not imported from config, to avoid a circular
# import - config imports SPEND_COLUMNS from this module).
_DEFAULT_DATA_PATH = Path("data/wholesale_customers.csv")
_UCI_DATASET_ID = 292


def ensure_dataset(path: str | Path = _DEFAULT_DATA_PATH) -> Path:
    """Return the dataset path, downloading it from UCI on first use.

    Any entry point (batch pipeline, web app, or model builder) can call this
    so none of them silently assume the CSV already exists.

    Args:
        path: Where the CSV should live.

    Returns:
        The resolved path to the dataset CSV.

    Raises:
        SystemExit: If the dataset is missing and cannot be downloaded.
    """
    path = Path(path)
    if path.exists():
        logger.info("Dataset already present at %s", path)
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading Wholesale Customers dataset via ucimlrepo …")
    try:
        from ucimlrepo import fetch_ucirepo

        dataset = fetch_ucirepo(id=_UCI_DATASET_ID)
        df = pd.concat([dataset.data.features, dataset.data.targets], axis=1)
        df.to_csv(path, index=False)
        logger.info("Dataset saved to %s (%d rows)", path, len(df))
    except Exception as exc:  # noqa: BLE001 - surface any download failure clearly
        logger.error("Could not download dataset automatically: %s", exc)
        raise SystemExit(
            f"Please place 'Wholesale customers data.csv' at {path}"
        ) from exc
    return path


def load_data(path: str | Path) -> pd.DataFrame:
    """Load dataset from CSV, validate structure, and return a DataFrame.

    Args:
        path: File path to the CSV dataset.

    Returns:
        Raw DataFrame with all original columns.

    Raises:
        FileNotFoundError: If the file does not exist at *path*.
        ValueError: If required columns are missing from the file.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")

    logger.info("Loading dataset from %s", path)
    df = pd.read_csv(path)
    logger.info("Loaded %d rows and %d columns", *df.shape)

    missing = EXPECTED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")

    _report_missing(df)
    return df


def _report_missing(df: pd.DataFrame) -> None:
    """Log missing value counts per column."""
    nulls = df.isnull().sum()
    nulls = nulls[nulls > 0]
    if nulls.empty:
        logger.info("No missing values detected.")
    else:
        logger.warning("Missing values found:\n%s", nulls.to_string())


def describe_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Return descriptive statistics for the spend columns only.

    Args:
        df: Raw DataFrame as returned by load_data().

    Returns:
        DataFrame with count/mean/std/min/max for spend columns.
    """
    stats = df[SPEND_COLUMNS].describe().loc[["count", "mean", "std", "min", "max"]]
    logger.info("Dataset statistics computed for %d spend features", len(SPEND_COLUMNS))
    return stats.round(2)
