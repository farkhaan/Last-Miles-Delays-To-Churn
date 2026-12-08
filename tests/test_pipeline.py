"""Unit tests for feature engineering, keyword indicators, and cohort outcomes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features import assign_delay_bucket, engineer_features, extract_review_signals, haversine_km


def test_haversine_known_distance() -> None:
    # Sao Paulo (-23.5505, -46.6333) to Rio de Janeiro (-22.9068, -43.1729) ~ 357 km
    d = haversine_km(
        pd.Series([-23.5505]),
        pd.Series([-46.6333]),
        pd.Series([-22.9068]),
        pd.Series([-43.1729]),
    )
    assert 345.0 < float(d.iloc[0]) < 370.0


def test_delay_bucketing() -> None:
    s = pd.Series([-3.0, 0.0, 1.5, 5.0, 12.0])
    buckets = assign_delay_bucket(s).astype(str).tolist()
    assert buckets == [
        "On-Time / Early",
        "On-Time / Early",
        "Minor Delay (>0 to 3d)",
        "Moderate Delay (>3 to 7d)",
        "Severe Delay (>7d)",
    ]


def test_review_nlp_signals() -> None:
    texts = pd.Series([
        "Produto chegou muito atrasado, correios demorou demais.",
        "Chegou com defeito e quebrado.",
        "Tudo perfeito, entrega r?pida!",
        "Minha encomenda n?o chegou e est? atrasada.",
        None,
    ])
    sig = extract_review_signals(texts)
    assert sig.loc[0, "keyword_logistics_complaint"] == 1
    assert sig.loc[1, "keyword_quality_complaint"] == 1
    assert sig.loc[2, "keyword_logistics_complaint"] == 0
    assert sig.loc[3, "keyword_logistics_complaint"] == 1
    assert sig.loc[4, "review_char_len"] == 0


def test_engineer_features_no_leakage_and_horizons() -> None:
    df = pd.DataFrame({
        "order_id": ["o1", "o2", "o3"],
        "customer_unique_id": ["u1", "u2", "u3"],
        "customer_state": ["SP", "BA", "RJ"],
        "seller_state": ["SP", "SP", "RJ"],
        "order_purchase_ts": pd.to_datetime(["2018-01-01", "2018-01-02", "2018-01-03"]),
        "delay_days": [-2.0, 8.5, 0.0],
        "seller_dispatch_days": [1.0, 4.0, 1.0],
        "carrier_transit_days": [3.0, 14.0, 2.0],
        "total_fulfillment_days": [4.0, 18.0, 3.0],
        "promised_lead_days": [6.0, 9.5, 5.0],
        "items_price_brl": [100.0, 200.0, 50.0],
        "total_freight_brl": [15.0, 40.0, 10.0],
        "primary_payment_type": ["credit_card", "boleto", "credit_card"],
        "product_weight_g": [500.0, 2000.0, 300.0],
        "seller_lat": [-23.55, -23.55, -22.90],
        "seller_lng": [-46.63, -46.63, -43.17],
        "customer_lat": [-23.55, -12.97, -22.90],
        "customer_lng": [-46.63, -38.50, -43.17],
        "review_score": [5.0, 1.0, np.nan],
        "review_text": ["Excelente", "Entrega atrasou muito", None],
        "product_category_en": ["bed_bath_table", "electronics", "sports_leisure"],
        "event_post_repurchase": [1, 0, 0],
        "post_survival_days": [45.0, 200.0, 200.0],
        "followup_available_days": [210.0, 200.0, 195.0],
    })
    out = engineer_features(df)
    assert out["is_late"].tolist() == [0, 1, 0]
    assert out["is_interstate"].tolist() == [0, 1, 0]
    assert out["repurchased_90d"].tolist() == [1, 0, 0]
    assert out["repurchased_180d"].tolist() == [1, 0, 0]
    assert out["eligible_180d"].tolist() == [1, 1, 1]
    assert out["is_low_review"].iloc[0] == 0.0
    assert out["is_low_review"].iloc[1] == 1.0
    assert np.isnan(out["is_low_review"].iloc[2])
    assert np.isfinite(out["shipping_distance_km"]).all()
