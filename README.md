# Soko Insights - Customer Segmentation for Kenyan FMCG

A customer-segmentation demo that clusters the **UCI Wholesale Customers**
dataset (440 customers x 6 annual-spend categories) and reframes it as a
**Kenyan FMCG distributor's client book** - dukas, supermarkets, hotels and
kiosks. It turns anonymous clusters into named business segments with concrete
actions (M-Pesa credit float, delivery-route cadence, product-mix pushes).

> The UCI spend figures are unitless; they are presented as **KES** as a framing
> device for the demo, not a currency conversion.

## Features

- **Interactive Flask dashboard** ("Soko Insights") with a light/dark toggle:
  - **Overview** - headline KPIs in KES and the highest-value segment.
  - **Segment Explorer** - switch algorithm (K-Means / Hierarchical / DBSCAN)
    and adjust K / eps live; the customer map, spend profiles, quality metrics,
    and segment "playbook" cards update instantly.
  - **Score a Customer** - enter a prospect's spend to get their segment and a
    suggested M-Pesa credit float (Random Forest model).
  - **How we chose it** - the full algorithm-comparison sweep and elbow curve.
- **Clean, modular pipeline**: `data_loader` -> `preprocessing` -> `clustering`
  -> `evaluation`, with a shared experiment sweep (`pipeline.py`), central
  config (`config.py`), and the Kenyan persona layer (`segments.py`).
- **Batch pipeline** (`main.py`) that writes metrics, figures, and cluster
  assignments for an offline report.

## Quick start

```bash
pip install -r requirements.txt
python app.py          # dashboard at http://localhost:5000
```

On first launch the app downloads the dataset and builds the model
automatically. See **[QUICKSTART.md](QUICKSTART.md)** for the batch pipeline,
the AI model, and the full walkthrough.

## Tests

```bash
python -m pytest tests/ -q
```

## Project layout

| Path | Responsibility |
|---|---|
| `config.py` | Central constants (paths, K range, seeds) |
| `data_loader.py` | Download / load / validate the dataset |
| `preprocessing.py` | log1p transform + StandardScaler |
| `clustering.py` | K-Means / Hierarchical / DBSCAN |
| `evaluation.py` | Silhouette / Davies-Bouldin / Calinski-Harabasz |
| `pipeline.py` | Shared experiment sweep |
| `segments.py` | Kenyan FMCG personas + recommended actions |
| `segment_model.py` | Cluster-then-predict Random Forest model |
| `visualization.py` | Matplotlib figures for the offline report |
| `main.py` | Batch entry point |
| `app.py`, `templates/`, `static/` | Flask web dashboard (front-end + Chart.js) |
| `tests/` | pytest suite |
