# Quickstart - Customer Segmentation System

Clustering analysis (K-Means, Hierarchical, DBSCAN) of the UCI Wholesale
Customers dataset - framed as a **Kenyan FMCG distributor's client book** -
plus an AI segment-prediction model and an interactive browser dashboard
("Soko Insights").

**This folder contains code only.** No dataset and no results ship with it -
everything is downloaded / generated the first time you run the scripts.

**The program starts at `main.py`.** Full path from zero to a running system:

```
install dependencies  →  python main.py  →  everything else
     (Step 1)              (Step 2)         (Steps 3–5)
```

---

## Step 1 - Install dependencies

Requires **Python 3.10+** (tested on Python 3.14.3, Windows 11) and pip.

```powershell
pip install -r requirements.txt
```

> **Note (Python 3.13/3.14):** the exact versions pinned in
> `requirements.txt` target older Python releases. If the install fails on a
> newer Python, install the latest versions instead:
>
> ```powershell
> pip install scikit-learn pandas numpy matplotlib seaborn ucimlrepo pytest joblib scipy flask
> ```

## Step 2 - START HERE: run the analysis pipeline

```powershell
python main.py
```

This is the entry point of the whole system. On the **first run** it
downloads the dataset from the UCI repository (needs internet once) and
saves it to `data/wholesale_customers.csv`; later runs reuse that file.
It then runs all clustering experiments (~10 seconds) and creates:

| Output | What it is |
|---|---|
| `data/wholesale_customers.csv` | The dataset (440 customers, 6 spend features) |
| `results/metrics.csv` | Silhouette / Davies-Bouldin / Calinski-Harabasz for every configuration |
| `results/cluster_assignments.csv` | Per-customer cluster labels for the best K-Means |
| `results/dataset_stats.csv` | Descriptive statistics of the spend features |
| `results/figures/*.png` | Elbow curve, silhouette plot, PCA scatters, correlation heatmap, cluster profiles |
| `results/experiment.log` | Full run log |

You don't strictly have to run this first anymore - the dashboard and the AI
model now download the dataset themselves on first launch (via
`data_loader.ensure_dataset`). Run `main.py` when you want the offline figures
and CSV artifacts.

## Step 3 - Run the interactive dashboard (browser)

```powershell
python app.py
```

Your browser can then open **http://localhost:5000** (open it manually if it
doesn't). On first launch the app downloads the dataset and builds the
segment-prediction model automatically, so it works even before Step 2. The
single-page "Soko Insights" dashboard has four sections:

1. **Overview** - headline KPIs in KES and the highest-value segment.
2. **Segment Explorer** - switch grouping method and drag the K / eps sliders;
   the customer map, spend profiles, quality metrics, and **segment playbook
   cards** (Kenyan-distributor actions) update live.
3. **Score a Customer** - enter a prospect's spend to get their segment and a
   suggested M-Pesa credit float.
4. **How we chose it** - the full experiment sweep table and elbow curve.

**Demo idea:** select DBSCAN and slide eps from 0.3 → 0.7 → 2.0 to show
"all noise → tight clusters → one giant blob" live.

**To stop it:** press **Ctrl+C** in the terminal where you started it. If the
port is ever stuck, kill whatever holds it:

```powershell
Get-NetTCPConnection -LocalPort 5000 | Select-Object -ExpandProperty OwningProcess | ForEach-Object { Stop-Process -Id $_ -Force }
```

## Step 4 - Build the segment-prediction AI model (Assignment 3)

```powershell
python segment_model.py
```

Discovers the K-Means segments, trains a Random Forest to assign **new**
customers to a segment, evaluates it (cross-validation + hold-out), and
persists the model to `results/segment_model.joblib` (report:
`results/segment_model_report.txt`). Score a new customer from Python:

```python
from segment_model import load_predictor
label, name = load_predictor().predict_segment({
    "Fresh": 30000, "Milk": 2000, "Grocery": 2500,
    "Frozen": 4000, "Detergents_Paper": 300, "Delicassen": 1200,
})
```

## Step 5 - Run the tests

```powershell
python -m pytest tests/ -q
```

All tests should pass (preprocessing, evaluation, clustering, segment-model,
experiment-sweep, and Kenyan-persona checks).

---

## Project layout

| File | Responsibility |
|---|---|
| `config.py` | Central constants (paths, K range, seeds) - single source of truth |
| `data_loader.py` | `ensure_dataset` (download), load/validate CSV, descriptive stats |
| `preprocessing.py` | log1p transform + StandardScaler |
| `clustering.py` | `CustomerSegmentation` class (K-Means / Hierarchical / DBSCAN) |
| `evaluation.py` | Internal quality metrics, noise handling |
| `pipeline.py` | Shared experiment sweep reused by `main.py` and `app.py` |
| `segments.py` | Kenyan FMCG persona layer (business names + recommended actions) |
| `visualization.py` | All matplotlib plots (for the offline `main.py` figures) |
| `main.py` | **Batch entry point** - end-to-end pipeline → `data/` + `results/` |
| `app.py` | **Flask web dashboard** (`python app.py` → http://localhost:5000) |
| `templates/`, `static/` | Dashboard front-end (HTML, CSS, JS, vendored Chart.js) |
| `segment_model.py` | AI solution: cluster-then-predict segment model |
| `tests/` | pytest suite (`test_pipeline.py`, `test_segment_model.py`) |
