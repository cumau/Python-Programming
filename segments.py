"""Business translation layer - turn raw clusters into Kenyan FMCG personas.

Clustering produces anonymous groups (Cluster 0, Cluster 1, …). This module
reads each cluster's average spend profile and translates it into a persona a
Kenyan FMCG distributor would recognise - a "Hotels & Restaurants" segment, a
"Supermarkets & Minimarts" segment, and so on - together with concrete actions
(delivery cadence, M-Pesa credit, product-mix pushes).

The mapping is deterministic and profile-driven, so it works for any number of
clusters K the user selects in the dashboard, and re-running never shuffles the
labels for a fixed profile.

UCI spend values are treated as Kenyan Shillings (KES) - a framing device for
the demo, not a currency conversion.
"""

import logging
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from config import CURRENCY

logger = logging.getLogger(__name__)

# A category is "distinctive" for a cluster when its mean is at least this many
# times the population mean for that category.
_DOMINANCE_THRESHOLD = 1.15

# Which persona each spend category points to, plus the distributor playbook.
_CATEGORY_PERSONA = {
    "Fresh": "Hotels & Restaurants",
    "Milk": "Supermarkets & Minimarts",
    "Grocery": "Supermarkets & Minimarts",
    "Detergents_Paper": "Supermarkets & Minimarts",
    "Frozen": "Butcheries & Cold-chain Stores",
    "Delicassen": "Specialty & Deli Shops",
}

_PERSONA_LIBRARY = {
    "Hotels & Restaurants": {
        "description": (
            "Hotels, restaurants and food kiosks buying fresh produce in volume. "
            "Perishables dominate the basket, so reliability beats price."
        ),
        "actions": [
            "Run a daily / next-day fresh-produce delivery route - perishables move fast.",
            "Bundle Fresh + Frozen on a cold-chain van and upsell Delicassen lines.",
            "Offer 7-day M-Pesa (Lipa Mdogo Mdogo) credit tied to daily order size.",
        ],
    },
    "Supermarkets & Minimarts": {
        "description": (
            "Supermarkets and neighbourhood minimarts reselling packaged staples - "
            "groceries, milk and household/detergent lines at steady weekly volumes."
        ),
        "actions": [
            "Schedule weekly bulk restocks with volume rebates on Grocery, Milk & Detergents.",
            "Push private-label Detergents_Paper - highest margin and strong attach rate.",
            "Extend 30-day invoice credit via Lipa na M-Pesa Buy Goods.",
        ],
    },
    "Butcheries & Cold-chain Stores": {
        "description": (
            "Butcheries and frozen-goods shops that depend on cold-chain reliability - "
            "a frozen stock-out is a lost sale."
        ),
        "actions": [
            "Guarantee cold-chain delivery slots; prioritise frozen availability.",
            "Cross-sell Fresh and Delicassen to lift the average basket.",
        ],
    },
    "Specialty & Deli Shops": {
        "description": (
            "Delis and specialty shops chasing variety and premium lines rather than "
            "price - smaller, more frequent orders."
        ),
        "actions": [
            "Offer a curated premium Delicassen assortment with small, frequent drops.",
            "Send SMS new-arrival alerts; these buyers follow variety, not discounts.",
        ],
    },
    "Duka & Kiosk Retailers": {
        "description": (
            "Small dukas and kiosks with modest, general-purpose baskets. High in number, "
            "low in per-order value - reach and cashflow matter most."
        ),
        "actions": [
            "Enable low minimum-orders with boda-boda micro-delivery to reach dense kiosks.",
            "Offer M-Pesa float credit (KES 5,000–20,000) to smooth daily cashflow.",
            "Send SMS restock reminders on fast movers (Milk, Grocery staples).",
        ],
    },
}


@dataclass
class SegmentPersona:
    """A cluster translated into a Kenyan FMCG business segment."""

    cluster_id: int
    name: str
    description: str
    size: int
    size_share: float          # fraction of customers, 0–1
    revenue_share: float       # fraction of total annual spend, 0–1
    avg_spend_kes: float       # mean total annual spend per customer (KES)
    top_categories: list[str]
    actions: list[str]
    currency: str = CURRENCY
    profile: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def label_segments(
    df_orig: pd.DataFrame,
    labels: np.ndarray,
    feature_cols: list[str],
) -> list[SegmentPersona]:
    """Translate cluster labels into ranked Kenyan FMCG personas.

    Args:
        df_orig: DataFrame with original (unscaled) spend values.
        labels: Cluster label per row; -1 (DBSCAN noise) is ignored.
        feature_cols: Spend columns to profile.

    Returns:
        List of SegmentPersona, ordered by revenue share (largest first).
    """
    frame = df_orig[feature_cols].copy()
    frame["_cluster"] = labels
    frame = frame[frame["_cluster"] != -1]
    if frame.empty:
        return []

    population_mean = frame[feature_cols].mean()
    total_revenue = float(frame[feature_cols].to_numpy().sum())
    total_customers = len(frame)

    personas: list[SegmentPersona] = []
    base_name_counts: dict[str, int] = {}

    grouped = frame.groupby("_cluster")
    for cluster_id, group in grouped:
        profile = group[feature_cols].mean()
        size = len(group)
        cluster_revenue = float(group[feature_cols].to_numpy().sum())
        avg_spend = float(profile.sum())

        base_name = _assign_base_name(profile, population_mean)
        top_categories = _top_categories(profile, population_mean)

        library = _PERSONA_LIBRARY[base_name]
        personas.append(
            SegmentPersona(
                cluster_id=int(cluster_id),
                name=base_name,  # tier suffix applied after collision check
                description=library["description"],
                size=size,
                size_share=round(size / total_customers, 4),
                revenue_share=round(cluster_revenue / total_revenue, 4) if total_revenue else 0.0,
                avg_spend_kes=round(avg_spend, 2),
                top_categories=top_categories,
                actions=list(library["actions"]),
                profile={c: round(float(profile[c]), 2) for c in feature_cols},
            )
        )
        base_name_counts[base_name] = base_name_counts.get(base_name, 0) + 1

    _disambiguate_names(personas, base_name_counts)
    personas.sort(key=lambda p: p.revenue_share, reverse=True)
    logger.info("Labelled %d segment personas.", len(personas))
    return personas


def _assign_base_name(profile: pd.Series, population_mean: pd.Series) -> str:
    """Pick a persona from the cluster's defining spend category.

    A category defines a segment when the cluster both *over-indexes* on it
    (spends more than the population average) and *actually buys a lot of it*.
    Ratio alone is misleading: a small-average category like Frozen can post a
    high ratio while being a minor line in the basket. We therefore rank the
    over-indexed categories by ratio × absolute spend, so the label reflects
    what the segment mostly buys, not a statistical quirk.
    """
    ratios = (profile / population_mean.replace(0, np.nan)).fillna(0)
    distinctive = ratios[ratios >= _DOMINANCE_THRESHOLD]
    if distinctive.empty:
        # Nothing stands out - a general, modest basket.
        return "Duka & Kiosk Retailers"
    scores = distinctive * profile[distinctive.index]
    return _CATEGORY_PERSONA[scores.idxmax()]


def _top_categories(profile: pd.Series, population_mean: pd.Series, n: int = 2) -> list[str]:
    """Return the n categories where this cluster over-indexes the most."""
    ratios = (profile / population_mean.replace(0, np.nan)).fillna(0)
    return list(ratios.sort_values(ascending=False).head(n).index)


def _disambiguate_names(personas: list[SegmentPersona], counts: dict[str, int]) -> None:
    """Append a spend-tier suffix when two clusters share a base persona name."""
    seen: dict[str, int] = {}
    # Rank duplicates by average spend so the labels are meaningful, not arbitrary.
    for base_name, count in counts.items():
        if count < 2:
            continue
        same = sorted(
            [p for p in personas if p.name == base_name],
            key=lambda p: p.avg_spend_kes,
            reverse=True,
        )
        tiers = _tier_labels(len(same))
        for persona, tier in zip(same, tiers):
            persona.name = f"{base_name} - {tier}"
    _ = seen  # (kept for clarity; no cross-call state needed)


def _tier_labels(n: int) -> list[str]:
    """Spend-tier qualifiers for n clusters sharing one base persona."""
    if n == 2:
        return ["flagship", "neighbourhood"]
    if n == 3:
        return ["flagship", "mid-tier", "neighbourhood"]
    return [f"tier {i + 1}" for i in range(n)]
