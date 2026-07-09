"""AI solution: discover customer segments, then predict segments for new customers.

This module operationalises the clustering analysis into a deployable AI
system using the *cluster-then-predict* pattern:

1. DISCOVER  - K-Means (the unsupervised AI method selected in the
   comparative study) uncovers natural customer segments from spend data.
2. LEARN     - a supervised Random Forest classifier is trained to map raw
   spend features to the discovered segment labels.
3. DEPLOY    - the fitted preprocessing + classifier are persisted with
   joblib, and `predict_segment()` assigns any NEW customer to a segment
   in real time, solving the business problem end-to-end.

Usage:
    python segment_model.py

Outputs (written to results/):
    segment_model.joblib      - persisted end-to-end model
    segment_model_report.txt  - hold-out evaluation (accuracy, per-class report)
"""

import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

from clustering import CustomerSegmentation, find_best_k
from config import DATA_PATH, K_RANGE, MODEL_PATH, RANDOM_STATE, RESULTS_DIR, SPEND_COLUMNS
from data_loader import ensure_dataset, load_data
from preprocessing import preprocess

logger = logging.getLogger(__name__)

# Human-readable names derived from the cluster-profile analysis
# (Cluster 0: high Fresh spend = food-service; Cluster 1: high
# Grocery/Detergents spend = retail). Only defined for the K=2 solution.
SEGMENT_NAMES = {0: "Food-service (high Fresh)", 1: "Retail (high Grocery/Detergents)"}


@dataclass
class SegmentPredictor:
    """End-to-end AI model: raw spend values in, customer segment out.

    Bundles the fitted scaler and classifier so a single object can be
    persisted and later used to score new customers.

    Attributes:
        scaler: StandardScaler fitted on log1p-transformed training data.
        classifier: RandomForestClassifier trained on K-Means segment labels.
        feature_names: Ordered spend features the model expects.
        segment_names: Optional mapping from label to business name.
    """

    scaler: StandardScaler
    classifier: RandomForestClassifier
    feature_names: list[str] = field(default_factory=lambda: list(SPEND_COLUMNS))
    segment_names: dict[int, str] = field(default_factory=dict)

    def predict_segment(self, spend: dict[str, float]) -> tuple[int, str]:
        """Assign a new customer to a segment from raw annual spend values.

        Args:
            spend: Mapping of feature name -> annual spend, e.g.
                {"Fresh": 12000, "Milk": 4000, "Grocery": 5000,
                 "Frozen": 2000, "Detergents_Paper": 1500, "Delicassen": 800}

        Returns:
            Tuple of (segment_label, segment_name).

        Raises:
            KeyError: If any expected spend feature is missing.
            ValueError: If any spend value is negative.
        """
        missing = [f for f in self.feature_names if f not in spend]
        if missing:
            raise KeyError(f"Missing spend features: {missing}")
        values = np.array([[float(spend[f]) for f in self.feature_names]])
        if (values < 0).any():
            raise ValueError("Spend values must be non-negative.")
        X_scaled = self.scaler.transform(np.log1p(values))
        label = int(self.classifier.predict(X_scaled)[0])
        name = self.segment_names.get(label, f"Segment {label}")
        logger.info("New customer assigned to segment %d (%s)", label, name)
        return label, name


def discover_segments(X_scaled: np.ndarray) -> tuple[np.ndarray, int]:
    """Step 1 - unsupervised discovery of customer segments via K-Means.

    Selects K by silhouette score over K_RANGE, matching main.py.

    Args:
        X_scaled: Preprocessed feature matrix.

    Returns:
        Tuple of (segment_labels, best_k).
    """
    segmenter = CustomerSegmentation(X_scaled)
    scores = find_best_k(segmenter, K_RANGE, method="kmeans")
    best_k = max(scores, key=scores.get)
    logger.info("Segment discovery: best K=%d (silhouette=%.4f)", best_k, scores[best_k])
    labels = segmenter.cluster_kmeans(best_k, random_state=RANDOM_STATE)
    return labels, best_k


def train_segment_classifier(
    X_scaled: np.ndarray,
    labels: np.ndarray,
    test_size: float = 0.25,
) -> tuple[RandomForestClassifier, str]:
    """Step 2 - train and evaluate a supervised model on discovered segments.

    A stratified hold-out split plus 5-fold cross-validation guard against
    an over-optimistic accuracy estimate.

    Args:
        X_scaled: Preprocessed feature matrix.
        labels: Segment labels produced by discover_segments().
        test_size: Fraction of samples reserved for the hold-out test set.

    Returns:
        Tuple of (fitted_classifier, evaluation_report_text).
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, labels, test_size=test_size, stratify=labels, random_state=RANDOM_STATE
    )
    clf = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)
    clf.fit(X_train, y_train)

    cv_scores = cross_val_score(clf, X_train, y_train, cv=5)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    importances = sorted(
        zip(SPEND_COLUMNS, clf.feature_importances_), key=lambda p: p[1], reverse=True
    )
    report_lines = [
        "Segment classifier evaluation (Random Forest, 200 trees)",
        f"Train/test split: {len(y_train)}/{len(y_test)} (stratified, seed={RANDOM_STATE})",
        f"5-fold CV accuracy (train): {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}",
        f"Hold-out test accuracy:     {acc:.4f}",
        "",
        "Confusion matrix (rows=true, cols=predicted):",
        str(confusion_matrix(y_test, y_pred)),
        "",
        classification_report(y_test, y_pred, digits=4),
        "Feature importances:",
        *[f"  {name:<18} {imp:.4f}" for name, imp in importances],
    ]
    report = "\n".join(report_lines)
    logger.info("Classifier evaluation:\n%s", report)
    return clf, report


def build_and_save(data_path: Path = DATA_PATH, model_path: Path = MODEL_PATH) -> SegmentPredictor:
    """Run the full discover -> learn -> persist workflow.

    Args:
        data_path: Location of the wholesale customers CSV.
        model_path: Where to persist the fitted SegmentPredictor.

    Returns:
        The fitted SegmentPredictor.
    """
    RESULTS_DIR.mkdir(exist_ok=True)
    ensure_dataset(data_path)
    df = load_data(data_path)
    X_scaled, scaler = preprocess(df)

    labels, best_k = discover_segments(X_scaled)
    clf, report = train_segment_classifier(X_scaled, labels)

    names = SEGMENT_NAMES if best_k == 2 else {}
    predictor = SegmentPredictor(scaler=scaler, classifier=clf, segment_names=names)

    joblib.dump(predictor, model_path)
    (RESULTS_DIR / "segment_model_report.txt").write_text(report, encoding="utf-8")
    logger.info("Model persisted to %s", model_path)
    return predictor


def load_predictor(model_path: Path = MODEL_PATH) -> SegmentPredictor:
    """Load a previously persisted SegmentPredictor.

    Args:
        model_path: Path written by build_and_save().

    Returns:
        The deserialised SegmentPredictor.

    Raises:
        FileNotFoundError: If no model has been built yet.
    """
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"No model at {model_path} - run `python segment_model.py` first."
        )
    return joblib.load(model_path)


def ensure_model(model_path: Path = MODEL_PATH) -> SegmentPredictor:
    """Return a fitted predictor, building and persisting one if none exists.

    Lets any entry point (e.g. the web dashboard) score customers on first
    launch without a separate build step.
    """
    if Path(model_path).exists():
        return load_predictor(model_path)
    logger.info("No persisted model at %s - building one now.", model_path)
    return build_and_save(model_path=model_path)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s - %(message)s",
        stream=sys.stdout,
    )
    predictor = build_and_save()

    # Demonstrate scoring two unseen customers with contrasting profiles.
    demo_customers = {
        "restaurant-like": {
            "Fresh": 30000, "Milk": 2000, "Grocery": 2500,
            "Frozen": 4000, "Detergents_Paper": 300, "Delicassen": 1200,
        },
        "supermarket-like": {
            "Fresh": 3000, "Milk": 9000, "Grocery": 18000,
            "Frozen": 800, "Detergents_Paper": 7000, "Delicassen": 900,
        },
    }
    for desc, spend in demo_customers.items():
        label, name = predictor.predict_segment(spend)
        logger.info("Demo %s customer -> segment %d: %s", desc, label, name)


if __name__ == "__main__":
    # Run via the imported module, not this "__main__" alias: otherwise the
    # persisted SegmentPredictor is pickled as __main__.SegmentPredictor and
    # cannot be loaded by code that does `import segment_model`.
    import segment_model

    segment_model.main()
