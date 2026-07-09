"""Central configuration - the single source of truth for constants.

Previously these values were copy-pasted across main.py, app.py, and
segment_model.py. Import them from here instead so a change (e.g. the K range
or the random seed) only has to be made in one place.
"""

from pathlib import Path

# Re-export the spend feature list from its canonical home (data_loader) so
# callers can do `from config import SPEND_COLUMNS` without triggering a
# circular import.
from data_loader import SPEND_COLUMNS  # noqa: F401  (re-exported for convenience)

# --- Paths -----------------------------------------------------------------
DATA_PATH = Path("data/wholesale_customers.csv")
RESULTS_DIR = Path("results")
MODEL_PATH = RESULTS_DIR / "segment_model.joblib"

# --- Dataset ---------------------------------------------------------------
UCI_DATASET_ID = 292  # UCI "Wholesale customers" dataset

# --- Clustering search space ----------------------------------------------
K_RANGE = range(2, 7)
DBSCAN_EPS_GRID = [0.3, 0.5, 0.7, 1.0, 1.5, 2.0]
DBSCAN_MIN_SAMPLES = 5

# --- Reproducibility -------------------------------------------------------
RANDOM_STATE = 42

# --- Kenyan market framing -------------------------------------------------
# The UCI spend values are unitless monetary amounts. For the demo we present
# them as Kenyan Shillings (KES). This is a framing device, not a currency
# conversion - the dashboard states as much so the story stays honest.
CURRENCY = "KES"
