"""Standalone web dashboard for the Kenyan FMCG customer-segmentation demo.

A small Flask app that reuses the whole Python pipeline (data_loader,
preprocessing, clustering, evaluation, pipeline, segments, segment_model) and
serves JSON to a single-page front-end. Run it with:

    python app.py

then open http://localhost:5000. On first launch it downloads the UCI dataset
and builds the segment-prediction model automatically, so no prior step is
needed.
"""

import functools
import logging
import math
import sys

import numpy as np
from flask import Flask, jsonify, render_template, request
from sklearn.decomposition import PCA

from clustering import CustomerSegmentation
from config import (
    CURRENCY,
    DATA_PATH,
    DBSCAN_MIN_SAMPLES,
    K_RANGE,
    RANDOM_STATE,
    SPEND_COLUMNS,
)
from data_loader import ensure_dataset, load_data
from evaluation import evaluate_clustering, noise_fraction
from pipeline import best_config, run_experiment_sweep
from preprocessing import preprocess
from segment_model import ensure_model
from segments import label_segments

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s - %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# ---------------------------------------------------------------------------
# One-time state - built once when the server starts.
# ---------------------------------------------------------------------------

logger.info("Preparing dataset, pipeline, and model …")
ensure_dataset(DATA_PATH)
_DF = load_data(DATA_PATH)
_X_SCALED, _ = preprocess(_DF)
_SEGMENTER = CustomerSegmentation(_X_SCALED)
_PCA_COORDS = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(_X_SCALED)
_TOTAL_SPEND_PER_ROW = _DF[SPEND_COLUMNS].sum(axis=1).to_numpy()

_METRICS_DF, _INERTIAS = run_experiment_sweep(_X_SCALED)
_BEST_KM = best_config(_METRICS_DF, "K-Means")
_DEFAULT_K = int(_BEST_KM["params"].split("=")[1]) if _BEST_KM else 2

_PREDICTOR = ensure_model()
logger.info("Ready. Default K-Means K=%d.", _DEFAULT_K)


# ---------------------------------------------------------------------------
# Cached clustering
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=128)
def _labels(algorithm: str, k: int, eps: float, min_samples: int) -> tuple[int, ...]:
    """Return cluster labels for the given parameters (cached, hashable tuple)."""
    if algorithm == "K-Means":
        labels = _SEGMENTER.cluster_kmeans(k, random_state=RANDOM_STATE)
    elif algorithm == "Hierarchical (Ward)":
        labels = _SEGMENTER.cluster_hierarchical(k, linkage="ward")
    else:  # DBSCAN
        labels = _SEGMENTER.cluster_dbscan(eps=eps, min_samples=min_samples)
    return tuple(int(x) for x in labels)


def _default_personas() -> dict[int, dict]:
    """Personas for the default K-Means solution, keyed by cluster id.

    The prediction model discovers segments with the same K and seed, so a
    predicted label maps directly onto one of these personas.
    """
    labels = np.array(_labels("K-Means", _DEFAULT_K, 0.0, 0))
    return {p.cluster_id: p.to_dict() for p in label_segments(_DF, labels, SPEND_COLUMNS)}


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/overview")
def api_overview():
    total_spend = float(_TOTAL_SPEND_PER_ROW.sum())
    n_customers = len(_DF)
    personas = list(_default_personas().values())
    personas.sort(key=lambda p: p["revenue_share"], reverse=True)
    return jsonify(
        {
            "currency": CURRENCY,
            "n_customers": n_customers,
            "total_spend": round(total_spend, 2),
            "avg_spend": round(total_spend / n_customers, 2),
            "n_segments": len(personas),
            "default_k": _DEFAULT_K,
            "top_segment": personas[0] if personas else None,
            "categories": SPEND_COLUMNS,
        }
    )


@app.route("/api/cluster")
def api_cluster():
    algorithm = request.args.get("algorithm", "K-Means")
    k = int(request.args.get("k", _DEFAULT_K))
    eps = float(request.args.get("eps", 0.7))
    min_samples = int(request.args.get("min_samples", DBSCAN_MIN_SAMPLES))

    labels = np.array(_labels(algorithm, k, eps, min_samples))
    metrics = evaluate_clustering(_X_SCALED, labels)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    personas = [p.to_dict() for p in label_segments(_DF, labels, SPEND_COLUMNS)]

    points = [
        {
            "x": round(float(_PCA_COORDS[i, 0]), 4),
            "y": round(float(_PCA_COORDS[i, 1]), 4),
            "cluster": int(labels[i]),
            "spend": round(float(_TOTAL_SPEND_PER_ROW[i]), 0),
        }
        for i in range(len(labels))
    ]

    if algorithm == "DBSCAN":
        params = f"eps={eps}, min_samples={min_samples}"
    else:
        params = f"K={k}"

    return jsonify(
        {
            "algorithm": algorithm,
            "params": params,
            "metrics": metrics,  # dict or null
            "n_clusters": n_clusters,
            "noise_fraction": round(noise_fraction(labels), 4) if algorithm == "DBSCAN" else None,
            "categories": SPEND_COLUMNS,
            "points": points,
            "personas": personas,
            "currency": CURRENCY,
        }
    )


@app.route("/api/comparison")
def api_comparison():
    df = _METRICS_DF.copy()
    # Replace NaN with None so the JSON is valid.
    records = df.astype(object).where(df.notna(), None).to_dict(orient="records")
    return jsonify(
        {
            "rows": records,
            "k_values": list(K_RANGE),
            "inertias": [round(float(v), 2) for v in _INERTIAS],
            "best_kmeans": _BEST_KM["params"] if _BEST_KM else None,
        }
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    spend = request.get_json(silent=True) or {}
    try:
        spend = {k: float(v) for k, v in spend.items()}
    except (TypeError, ValueError):
        return jsonify({"error": "All spend values must be numeric."}), 400

    try:
        label, _ = _PREDICTOR.predict_segment(spend)
    except KeyError as exc:
        return jsonify({"error": str(exc)}), 400
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    persona = _default_personas().get(label)
    customer_total = sum(spend.get(c, 0.0) for c in SPEND_COLUMNS)
    # Suggested M-Pesa credit float: ~15% of annual spend, rounded to nearest 1,000.
    suggested_credit = int(math.ceil(customer_total * 0.15 / 1000.0) * 1000)

    return jsonify(
        {
            "label": label,
            "segment": persona["name"] if persona else f"Segment {label}",
            "description": persona["description"] if persona else "",
            "actions": persona["actions"] if persona else [],
            "customer_total": round(customer_total, 2),
            "segment_avg_spend": persona["avg_spend_kes"] if persona else None,
            "suggested_credit_kes": suggested_credit,
            "currency": CURRENCY,
        }
    )


if __name__ == "__main__":
    # use_reloader=False so the heavy one-time startup runs once, not twice.
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
