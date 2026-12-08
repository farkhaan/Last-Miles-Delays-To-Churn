"""Leakage-free feature engineering & Portuguese/English review NLP signals.

Transforms the first-order cohort table into modeling-ready covariates:
- Delay decomposition (seller dispatch lag vs carrier last-mile transit vs total delay)
- Haversine shipping distance between seller and customer zip centroids
- Exploratory multilingual review-text keyword indicators
- Cohort censoring windows for 90-day and 180-day repeat-purchase indicators
"""

from __future__ import annotations

import logging
import math
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from src.ingest import load_config

LOGGER = logging.getLogger(__name__)

# Narrow Portuguese and English complaint phrases; generic delivery mentions are excluded.
LOGISTICS_COMPLAINT_PATTERNS = [
    r"\batras\w*", r"\bdemor\w*", r"\bnao\s+cheg\w*", r"\bnao\s+receb\w*",
    r"\bextravi\w*", r"\bperdid\w*\s+(?:no\s+)?(?:envio|transporte)\b",
    r"\b(late|delay\w*)\b", r"\bnever\s+(?:arrived|received)\b",
    r"\b(delivery|shipping)\s+(?:was\s+)?(?:late|delayed|missing)\b",
]
QUALITY_COMPLAINT_PATTERNS = [
    r"\bdefeit\w*", r"\bquebrad\w*", r"\berrad\w*", r"\bpessim\w*",
    r"\bhorrivel\b", r"\bruim\b", r"\bfals\w*", r"\bdamaged\b", r"\bbroken\b",
]

LOGISTICS_REGEX = re.compile("|".join(LOGISTICS_COMPLAINT_PATTERNS), flags=re.IGNORECASE)
QUALITY_REGEX = re.compile("|".join(QUALITY_COMPLAINT_PATTERNS), flags=re.IGNORECASE)


def haversine_km(lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series) -> pd.Series:
    """Vectorized Haversine great-circle distance in kilometers."""
    r = 6371.0
    phi1 = np.radians(lat1.astype(float))
    phi2 = np.radians(lat2.astype(float))
    dphi = np.radians(lat2.astype(float) - lat1.astype(float))
    dlam = np.radians(lon2.astype(float) - lon1.astype(float))
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def assign_delay_bucket(delay_days: pd.Series) -> pd.Series:
    """Map continuous delay_days into interpretable operational severity tiers."""
    bins = [-np.inf, 0.0, 3.0, 7.0, np.inf]
    labels = [
        "On-Time / Early",
        "Minor Delay (>0 to 3d)",
        "Moderate Delay (>3 to 7d)",
        "Severe Delay (>7d)",
    ]
    return pd.cut(delay_days, bins=bins, labels=labels, right=True)


def extract_review_signals(text_series: pd.Series) -> pd.DataFrame:
    """Extract keyword complaint flags; these are not a validated classifier."""
    cleaned = text_series.fillna("").astype(str)
    normalized = cleaned.apply(
        lambda s: "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(c))
    )
    has_logistics_mention = normalized.apply(lambda s: int(bool(LOGISTICS_REGEX.search(s))))
    has_quality_mention = normalized.apply(lambda s: int(bool(QUALITY_REGEX.search(s))))
    char_len = cleaned.str.strip().str.len()
    return pd.DataFrame(
        {
            "keyword_logistics_complaint": has_logistics_mention,
            "keyword_quality_complaint": has_quality_mention,
            "review_char_len": char_len,
        },
        index=text_series.index,
    )


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create modeling-ready customer cohort features without target leakage."""
    out = df.copy()

    # Clean extreme timestamp anomalies (negative transit or missing values)
    out["delay_days"] = pd.to_numeric(out["delay_days"], errors="coerce")
    out["seller_dispatch_days"] = pd.to_numeric(out["seller_dispatch_days"], errors="coerce").clip(lower=0.0, upper=90.0)
    out["carrier_transit_days"] = pd.to_numeric(out["carrier_transit_days"], errors="coerce").clip(lower=0.0, upper=120.0)
    out["total_fulfillment_days"] = pd.to_numeric(out["total_fulfillment_days"], errors="coerce").clip(lower=0.0, upper=180.0)
    out["promised_lead_days"] = pd.to_numeric(out["promised_lead_days"], errors="coerce").clip(lower=1.0, upper=120.0)

    # Filter out physically impossible negative fulfillment or missing core delay
    out = out.dropna(subset=["delay_days", "items_price_brl", "total_freight_brl"]).copy()
    out["delay_days_winsor"] = out["delay_days"].clip(lower=-45.0, upper=60.0)
    out["is_late"] = (out["delay_days"] > 0.0).astype(int)
    out["late_severity_days"] = np.maximum(0.0, out["delay_days_winsor"])
    out["delay_bucket"] = assign_delay_bucket(out["delay_days"])

    # Economics & freight friction
    out["items_price_brl"] = out["items_price_brl"].clip(lower=0.01)
    out["total_freight_brl"] = out["total_freight_brl"].clip(lower=0.0)
    out["log_price"] = np.log1p(out["items_price_brl"])
    out["freight_ratio"] = (out["total_freight_brl"] / out["items_price_brl"]).clip(upper=5.0)
    if "is_interstate" not in out.columns:
        out["is_interstate"] = (out["customer_state"] != out["seller_state"]).astype(int)
    else:
        out["is_interstate"] = pd.to_numeric(out["is_interstate"], errors="coerce").fillna(0).astype(int)
    out["is_southeast_buyer"] = out["customer_state"].isin(["SP", "RJ", "MG", "ES"]).astype(int)
    out["is_credit_card"] = (out["primary_payment_type"] == "credit_card").astype(int)
    out["product_weight_kg"] = (pd.to_numeric(out["product_weight_g"], errors="coerce").fillna(500.0) / 1000.0).clip(0.01, 100.0)

    # Geodesic distance
    dist = haversine_km(
        out["seller_lat"], out["seller_lng"], out["customer_lat"], out["customer_lng"]
    )
    out["shipping_distance_km"] = dist.fillna(dist.median()).clip(lower=0.0, upper=4500.0)
    out["log_distance_km"] = np.log1p(out["shipping_distance_km"])

    # Seasonality fixed effects (purchase quarter)
    ts = pd.to_datetime(out["order_purchase_ts"])
    out["purchase_year_quarter"] = ts.dt.to_period("Q").astype(str)
    out["is_q4_peak"] = ts.dt.month.isin([11, 12]).astype(int)

    # Review & NLP complaint extraction (preserve NaN for unreviewed orders)
    out["review_score"] = pd.to_numeric(out["review_score"], errors="coerce")
    out["is_low_review"] = np.where(
        out["review_score"].isna(),
        np.nan,
        (out["review_score"] <= 2.0).astype(float),
    )
    nlp_df = extract_review_signals(out["review_text"])
    out = pd.concat([out, nlp_df], axis=1)

    # Top-K category grouping (prevent high-cardinality sparsity)
    top_cats = out["product_category_en"].value_counts().nlargest(12).index
    out["category_grouped"] = np.where(
        out["product_category_en"].isin(top_cats), out["product_category_en"], "other"
    )

    # Fixed-horizon strictly post-delivery retention outcomes (no censoring or pre-delivery bias)
    out["post_survival_days"] = pd.to_numeric(out["post_survival_days"], errors="coerce").clip(lower=0.5)
    out["repurchased_90d"] = (
        (out["event_post_repurchase"] == 1) & (out["post_survival_days"] <= 90.0)
    ).astype(int)
    out["repurchased_180d"] = (
        (out["event_post_repurchase"] == 1) & (out["post_survival_days"] <= 180.0)
    ).astype(int)
    out["churned_180d"] = 1 - out["repurchased_180d"]
    out["eligible_180d"] = (out["followup_available_days"] >= 180.0).astype(int)
    out["eligible_90d"] = (out["followup_available_days"] >= 90.0).astype(int)
    return out


def run_feature_pipeline(config_path: Path | str = "config.yaml") -> pd.DataFrame:
    """Load processed cohort Parquet, engineer features, and save features.parquet."""
    cfg = load_config(config_path)
    root = Path(config_path).resolve().parent
    processed_dir = root / cfg["data"]["processed_dir"]
    cohort = pd.read_parquet(processed_dir / "customer_cohort.parquet")
    featured = engineer_features(cohort)
    out_path = processed_dir / "customer_features.parquet"
    featured.to_parquet(out_path, index=False)
    LOGGER.info("Saved %d engineered customer records to %s", len(featured), out_path)
    return featured


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    run_feature_pipeline()
