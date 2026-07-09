"""Unit tests for the segment prediction AI model (segment_model.py)."""

import sys
from pathlib import Path

import numpy as np
import pytest

# Allow imports from the project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from preprocessing import preprocess
from segment_model import (
    SEGMENT_NAMES,
    SegmentPredictor,
    discover_segments,
    train_segment_classifier,
)
from tests.test_pipeline import _make_df


def _fitted_predictor(n: int = 120) -> SegmentPredictor:
    """Build a small end-to-end predictor on synthetic data."""
    df = _make_df(n)
    X_scaled, scaler = preprocess(df)
    labels, best_k = discover_segments(X_scaled)
    clf, _ = train_segment_classifier(X_scaled, labels)
    names = SEGMENT_NAMES if best_k == 2 else {}
    return SegmentPredictor(scaler=scaler, classifier=clf, segment_names=names)


def test_discover_segments_valid_labels():
    """Discovery should label every sample with a non-negative segment id."""
    df = _make_df(100)
    X_scaled, _ = preprocess(df)
    labels, best_k = discover_segments(X_scaled)
    assert len(labels) == 100
    assert best_k >= 2
    assert set(np.unique(labels)) == set(range(best_k))


def test_classifier_report_contains_accuracy():
    """Training should produce a text report with hold-out accuracy."""
    df = _make_df(120)
    X_scaled, _ = preprocess(df)
    labels, _ = discover_segments(X_scaled)
    clf, report = train_segment_classifier(X_scaled, labels)
    assert "Hold-out test accuracy" in report
    assert hasattr(clf, "predict")


def test_predict_segment_returns_known_label():
    """A new customer must be assigned to one of the discovered segments."""
    predictor = _fitted_predictor()
    spend = {
        "Fresh": 12000, "Milk": 4000, "Grocery": 5000,
        "Frozen": 2000, "Detergents_Paper": 1500, "Delicassen": 800,
    }
    label, name = predictor.predict_segment(spend)
    assert label in set(predictor.classifier.classes_)
    assert isinstance(name, str) and name


def test_predict_segment_missing_feature_raises():
    """Omitting a spend feature should raise KeyError, not fail silently."""
    predictor = _fitted_predictor()
    with pytest.raises(KeyError):
        predictor.predict_segment({"Fresh": 1000})


def test_predict_segment_negative_spend_raises():
    """Negative spend values are invalid input."""
    predictor = _fitted_predictor()
    spend = {
        "Fresh": -5, "Milk": 4000, "Grocery": 5000,
        "Frozen": 2000, "Detergents_Paper": 1500, "Delicassen": 800,
    }
    with pytest.raises(ValueError):
        predictor.predict_segment(spend)
