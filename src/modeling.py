"""Descriptive, survival, cross-fitted adjustment, and prediction pipeline.

Runs:
1. Cohort & operational delay decomposition statistics
2. Kaplan-Meier cumulative repurchase analysis & Log-Rank test
3. Cox Proportional Hazards regression
4. Cross-fitted AIPW adjusted associations + full-covariate SMD balance
5. Pre-review operational ML early-warning models + assumption-based voucher scenarios

Exports JSON metrics, LaTeX tables, and analysis figures.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from src.ingest import load_config

LOGGER = logging.getLogger(__name__)


def _format_p(p: float) -> str:
    if p < 0.001:
        return "$<0.001$"
    return f"{p:.3f}"


def compute_smd(df: pd.DataFrame, cols: list[str], treat_col: str, weights: np.ndarray | None = None) -> dict[str, float]:
    """Compute Standardized Mean Differences between treated and control groups."""
    t = df[treat_col].values.astype(bool)
    w = np.ones(len(df)) if weights is None else weights
    smds: dict[str, float] = {}
    for col in cols:
        x = df[col].values.astype(float)
        xt, wt = x[t], w[t]
        xc, wc = x[~t], w[~t]
        mt = np.average(xt, weights=wt)
        mc = np.average(xc, weights=wc)
        vt = np.average((xt - mt) ** 2, weights=wt)
        vc = np.average((xc - mc) ** 2, weights=wc)
        pooled_sd = np.sqrt(0.5 * (vt + vc))
        smds[col] = float(abs(mt - mc) / pooled_sd) if pooled_sd > 1e-12 else 0.0
    return smds


def build_design_matrix(df: pd.DataFrame, numeric_cols: list[str], cat_cols: list[str]) -> pd.DataFrame:
    """Create clean numeric + one-hot design matrix without NaNs."""
    X_num = df[numeric_cols].astype(float).copy()
    X_cat = pd.get_dummies(df[cat_cols].astype(str), drop_first=True, dtype=float)
    X = pd.concat([X_num, X_cat], axis=1)
    return X.fillna(0.0)


def run_aipw_association(
    df: pd.DataFrame,
    cov_num: list[str],
    cov_cat: list[str],
    treat_col: str,
    outcome_col: str,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Cross-fitted AIPW estimate with influence-function uncertainty."""
    from sklearn.model_selection import StratifiedKFold

    work = df.dropna(subset=[outcome_col, treat_col]).copy()
    work = work.sort_values("customer_unique_id", kind="mergesort").reset_index(drop=True)
    X = build_design_matrix(work, cov_num, cov_cat)
    T = work[treat_col].values.astype(int)
    Y = work[outcome_col].values.astype(float)
    n = len(work)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    e = np.full(n, np.nan)
    mu1 = np.full(n, np.nan)
    mu0 = np.full(n, np.nan)
    binary = set(np.unique(Y)).issubset({0.0, 1.0})

    for train_idx, valid_idx in folds.split(X, T):
        ps = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, C=1.0)),
        ])
        ps.fit(X.iloc[train_idx], T[train_idx])
        e[valid_idx] = ps.predict_proba(X.iloc[valid_idx])[:, 1]
        if binary:
            from sklearn.ensemble import HistGradientBoostingClassifier
            model1 = HistGradientBoostingClassifier(max_depth=3, max_iter=100, random_state=seed)
            model0 = HistGradientBoostingClassifier(max_depth=3, max_iter=100, random_state=seed)
            model1.fit(X.iloc[train_idx][T[train_idx] == 1], Y[train_idx][T[train_idx] == 1])
            model0.fit(X.iloc[train_idx][T[train_idx] == 0], Y[train_idx][T[train_idx] == 0])
            mu1[valid_idx] = model1.predict_proba(X.iloc[valid_idx])[:, 1]
            mu0[valid_idx] = model0.predict_proba(X.iloc[valid_idx])[:, 1]
        else:
            from sklearn.ensemble import HistGradientBoostingRegressor
            model1 = HistGradientBoostingRegressor(max_depth=3, max_iter=100, random_state=seed)
            model0 = HistGradientBoostingRegressor(max_depth=3, max_iter=100, random_state=seed)
            model1.fit(X.iloc[train_idx][T[train_idx] == 1], Y[train_idx][T[train_idx] == 1])
            model0.fit(X.iloc[train_idx][T[train_idx] == 0], Y[train_idx][T[train_idx] == 0])
            mu1[valid_idx] = model1.predict(X.iloc[valid_idx])
            mu0[valid_idx] = model0.predict(X.iloc[valid_idx])

    e = np.clip(e, 0.02, 0.98)
    psi1 = mu1 + T * (Y - mu1) / e
    psi0 = mu0 + (1 - T) * (Y - mu0) / (1.0 - e)
    influence = (psi1 - psi0)
    ate = float(np.mean(influence))
    se = float(np.std(influence, ddof=1) / np.sqrt(n))
    rng = np.random.default_rng(seed)
    boot = np.array([rng.choice(influence, size=n, replace=True).mean() for _ in range(n_boot)])
    ci_low, ci_high = (float(np.percentile(boot, q)) for q in (2.5, 97.5))

    # Stabilized, truncated IPW diagnostics across every numeric and one-hot covariate.
    p_treat = T.mean()
    weights = np.where(T == 1, p_treat / e, (1.0 - p_treat) / (1.0 - e))
    weights = np.clip(weights, 0.1, 10.0)
    diag = X.assign(_T=T)
    smd_before = compute_smd(diag, list(X.columns), "_T")
    smd_after = compute_smd(diag, list(X.columns), "_T", weights=weights)
    return {
        "outcome": outcome_col, "n": int(n), "treated_n": int(T.sum()), "control_n": int((1-T).sum()),
        "treated_mean": float(Y[T == 1].mean()), "control_mean": float(Y[T == 0].mean()),
        "naive_diff": float(Y[T == 1].mean() - Y[T == 0].mean()),
        "aipw_ate": ate, "se": se, "ci_low": ci_low, "ci_high": ci_high,
        "smd_before": smd_before, "smd_after": smd_after,
        "max_smd_before": float(max(smd_before.values())),
        "max_smd_after": float(max(smd_after.values())),
        "propensity_min": float(e.min()), "propensity_max": float(e.max()),
        "uncertainty_method": "bootstrap of cross-fitted influence values; nuisance models held fixed",
    }

def run_predictive_and_roi(
    df: pd.DataFrame,
    cfg: dict[str, Any],
    seed: int = 42,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Train pre-review operational models predicting low satisfaction & run CLV ROI simulation."""
    work = df.dropna(
        subset=[
            "is_low_review",
            "seller_dispatch_days",
            "carrier_transit_days",
            "delay_days_winsor",
            "promised_lead_days",
            "items_price_brl",
            "total_freight_brl",
        ]
    ).copy()

    num_features = [
        "seller_dispatch_days",
        "carrier_transit_days",
        "delay_days_winsor",
        "promised_lead_days",
        "log_price",
        "freight_ratio",
        "log_distance_km",
        "product_weight_kg",
        "is_interstate",
        "is_credit_card",
        "is_q4_peak",
    ]
    cat_features = ["category_grouped"]

    X = work[num_features + cat_features]
    y = work["is_low_review"].astype(int)
    ordered_idx = work.sort_values(["order_purchase_ts", "order_id"], kind="mergesort").index.to_numpy()
    train_end = int(len(ordered_idx) * 0.60)
    split_at = int(len(ordered_idx) * 0.75)
    idx_fit = ordered_idx[:train_end]
    idx_val = ordered_idx[train_end:split_at]
    idx_train = ordered_idx[:split_at]
    idx_test = ordered_idx[split_at:]

    pre = ColumnTransformer([
        ("num", StandardScaler(), num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features),
    ])

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight=None),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, max_depth=10, min_samples_leaf=25, class_weight=None, n_jobs=-1, random_state=seed
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_depth=6, learning_rate=0.06, max_iter=200, class_weight=None, random_state=seed
        ),
    }

    results: dict[str, Any] = {
        "n_fit": int(len(idx_fit)), "n_validation": int(len(idx_val)),
        "n_train": int(len(idx_train)), "n_test": int(len(idx_test)), "models": {},
    }
    validation_auc: dict[str, float] = {}
    validation_probs: dict[str, np.ndarray] = {}
    for name, clf in models.items():
        pipe = Pipeline([("pre", pre), ("clf", clf)])
        pipe.fit(X.loc[idx_fit], y.loc[idx_fit])
        probs = pipe.predict_proba(X.loc[idx_val])[:, 1]
        validation_probs[name] = probs
        validation_auc[name] = float(roc_auc_score(y.loc[idx_val], probs))

    # Select using the chronological validation block, then refit before the untouched test period.
    best_model_name = max(validation_auc, key=validation_auc.get)
    best_validation_probs = validation_probs[best_model_name]
    results["validation_roc_auc"] = validation_auc
    results["best_model_validation_roc_auc"] = validation_auc[best_model_name]
    best_probs = np.zeros(len(idx_test))
    for name, clf in models.items():
        pipe = Pipeline([("pre", pre), ("clf", clf)])
        pipe.fit(X.loc[idx_train], y.loc[idx_train])
        probs = pipe.predict_proba(X.loc[idx_test])[:, 1]
        roc = float(roc_auc_score(y.loc[idx_test], probs))
        pr = float(average_precision_score(y.loc[idx_test], probs))
        brier = float(brier_score_loss(y.loc[idx_test], probs))
        results["models"][name] = {"roc_auc": roc, "pr_auc": pr, "brier": brier}
        if name == best_model_name:
            best_probs = probs

    # Scenario scores are evaluated on the untouched test period. Risk cutoffs
    # come from validation predictions, never from test outcomes or in-sample fits.
    roi_cfg = cfg["roi_simulation"]
    margin_rate = float(roi_cfg["gross_margin_rate"])
    voucher_cost = float(roi_cfg["voucher_cost_brl"])
    redemption_p = float(roi_cfg["voucher_redemption_prob"])
    uplift = float(roi_cfg["retention_uplift_on_treated"])
    test_df = work.loc[idx_test].copy()
    test_df["pred_risk"] = best_probs
    avg_order_value = float(test_df["items_price_brl"].mean())
    q90 = float(np.quantile(best_validation_probs, 0.90))
    q75 = float(np.quantile(best_validation_probs, 0.75))
    breakeven_aov = voucher_cost / (uplift * margin_rate)
    masks = {
        "Blanket Retention Campaign (100%)": np.ones(len(test_df), dtype=bool),
        "Rule-Based Late Delivery Trigger (delay > 0d)": test_df["is_late"].values == 1,
        "ML Risk Above Validation Top-Decile Threshold": test_df["pred_risk"].values >= q90,
        f"Value-Aware Risk x Margin (AOV >= {breakeven_aov:.0f} BRL)":
            (test_df["pred_risk"].values >= q75) & (test_df["items_price_brl"].values >= breakeven_aov),
    }
    policies = []
    for pname, mask in masks.items():
        n_targeted = int(mask.sum())
        share_targeted = float(n_targeted / len(test_df))
        risk_capture = float(test_df.loc[mask, "is_low_review"].sum() / max(1, test_df["is_low_review"].sum()))
        segment_aov = float(test_df.loc[mask, "items_price_brl"].mean()) if n_targeted else 0.0
        voucher_cost_total = n_targeted * redemption_p * voucher_cost
        gross = n_targeted * redemption_p * uplift * segment_aov * margin_rate
        net = gross - voucher_cost_total
        roi = net / voucher_cost_total * 100.0 if voucher_cost_total else 0.0
        sensitivity = {}
        for assumed_uplift in (0.02, 0.045, 0.08, 0.12):
            sensitivity[f"{assumed_uplift:.1%}"] = float(
                n_targeted * redemption_p * (assumed_uplift * segment_aov * margin_rate - voucher_cost)
            )
        policies.append({
            "policy": pname, "n_targeted": n_targeted, "share_targeted": share_targeted,
            "low_review_capture_rate": risk_capture, "segment_aov_brl": segment_aov,
            "gross_margin_gained_brl": float(gross), "voucher_cost_brl": float(voucher_cost_total),
            "net_clv_brl": float(net), "roi_pct": float(roi),
            "net_by_assumed_uplift_brl": sensitivity,
        })
    results["best_model"] = best_model_name
    results["test_low_review_rate"] = float(y.loc[idx_test].mean())
    results["avg_order_value_brl"] = avg_order_value
    results["breakeven_aov_brl"] = float(breakeven_aov)
    results["scenario_assumptions"] = {
        "gross_margin_rate": margin_rate, "voucher_cost_brl": voucher_cost,
        "redemption_probability": redemption_p, "assumed_incremental_repeat_probability_per_redeemer": uplift,
        "interpretation": "scenario only; uplift is assumed, not estimated from these observational data",
        "model_selection": "best ROC-AUC among models evaluated on the middle 15% chronological validation block",
        "holdout": "latest 25% of reviewed orders by purchase timestamp; selected model refit on earliest 75%",
        "risk_thresholds": "validation-period predictions from the selected model fitted on the earliest 60%",
    }
    results["policies"] = policies
    return results, test_df


def export_latex_tables(summary: dict[str, Any], tables_dir: Path) -> None:
    """Write clean booktabs LaTeX tables directly from empirical metrics."""
    tables_dir.mkdir(parents=True, exist_ok=True)

    # 1. Delay bucket summary table
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{First Delivered Order Performance, Satisfaction, and 180-Day Repeat Purchase by Delay Tier}",
        "\\label{tab:delay_buckets}",
        "\\small",
        "\\begin{tabular}{lrrrrr}",
        "\\toprule",
        "Delay Tier & Customers & Text Reviews & Mean Stars & Keyword Hits in Text (\\%) & Repeat by 180d (\\%) \\\\",
        "\\midrule",
    ]
    for row in summary["delay_bucket_stats"]:
        lines.append(
            f"{row['bucket']} & {row['n']:,} & {row['text_review_n']:,} & "
            f"{row['mean_review']:.2f} & {row['logistics_complaint_keyword_pct']:.2f} & "
            f"{row['repeat_180d_pct']:.2f} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])
    (tables_dir / "tab_delay_buckets.tex").write_text("\n".join(lines), encoding="utf-8")

    # 2. Cox PH table
    cox = summary["cox_ph"]
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Cox Proportional Hazards Model of Time-to-Repurchase (Concordance = "
        + f"{cox['concordance']:.3f}" + ")}",
        "\\label{tab:cox_ph}",
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        "Covariate & Hazard Ratio & 95\\% CI & Coef. ($\\beta$) & $p$-value \\\\",
        "\\midrule",
    ]
    label_map = {
        "is_late": "Late First Delivery ($\\text{Delay} > 0$)",
        "seller_dispatch_days": "Seller Dispatch Lag (days)",
        "carrier_transit_days": "Carrier Transit Time (days)",
        "log_price": "Log Order Price (BRL)",
        "freight_ratio": "Freight-to-Price Ratio",
        "log_distance_km": "Log Shipping Distance (km)",
        "is_interstate": "Interstate Shipment",
        "is_credit_card": "Credit Card Payment",
        "is_q4_peak": "Q4 Peak Season",
    }
    for term, vals in cox["terms"].items():
        lbl = label_map.get(term, term.replace("_", "\\_"))
        lines.append(
            f"{lbl} & {vals['hr']:.3f} & [{vals['ci_low']:.3f}, {vals['ci_high']:.3f}] & "
            f"{vals['coef']:.3f} & {_format_p(vals['p'])} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])
    (tables_dir / "tab_cox_ph.tex").write_text("\n".join(lines), encoding="utf-8")

    # 3. Cross-fitted AIPW table
    c_rep = summary["adjusted_repurchase_180d"]
    c_rev = summary["adjusted_review_score"]
    c_low = summary["adjusted_low_review"]
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Cross-Fitted AIPW Estimates for Late First Delivery}",
        "\\label{tab:adjusted_aipw}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        "Outcome Variable & $N$ & Treated Mean & Control Mean & Naive Diff. & AIPW Estimate & 95\\% CI \\\\",
        "\\midrule",
        f"180-Day Repeat Purchase (pp) & {c_rep['n']:,} & {c_rep['treated_mean']*100:.2f}\\% & {c_rep['control_mean']*100:.2f}\\% & "
        f"{c_rep['naive_diff']*100:+.2f} pp & {c_rep['aipw_ate']*100:+.2f} pp & "
        f"[{c_rep['ci_low']*100:+.2f}, {c_rep['ci_high']*100:+.2f}] \\\\",
        f"Review Score (1--5 stars) & {c_rev['n']:,} & {c_rev['treated_mean']:.2f} & {c_rev['control_mean']:.2f} & "
        f"{c_rev['naive_diff']:+.3f} & {c_rev['aipw_ate']:+.3f} & "
        f"[{c_rev['ci_low']:+.3f}, {c_rev['ci_high']:+.3f}] \\\\",
        f"Low Satisfaction ($\\le 2$ stars) & {c_low['n']:,} & {c_low['treated_mean']*100:.2f}\\% & {c_low['control_mean']*100:.2f}\\% & "
        f"{c_low['naive_diff']*100:+.2f} pp & {c_low['aipw_ate']*100:+.2f} pp & "
        f"[{c_low['ci_low']*100:+.2f}, {c_low['ci_high']*100:+.2f}] \\\\",
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
    ]
    (tables_dir / "tab_adjusted_aipw.tex").write_text("\n".join(lines), encoding="utf-8")

    # 4. ML & ROI table
    ml = summary["predictive_roi"]
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Pre-Review Operational Risk Prediction and Simulated Retention ROI (Held-Out Test Set, $N = "
        + f"{ml['n_test']:,}" + "$)}",
        "\\label{tab:ml_roi}",
        "\\small",
        "\\begin{tabular}{p{4.1cm}rrrrr}",
        "\\toprule",
        "Policy & Targeted (\\%) & Risk Capt. (\\%) & Cost (BRL) & Margin (BRL) & Net BRL (ROI) \\\\",
        "\\midrule",
    ]
    policy_labels = {
        "Blanket Retention Campaign (100%)": "Blanket campaign (all orders)",
        "Rule-Based Late Delivery Trigger (delay > 0d)": "Late-delivery trigger",
        "ML Risk Above Validation Top-Decile Threshold": "Validation risk top decile",
    }
    for p in ml["policies"]:
        pname = policy_labels.get(p["policy"], "Value-aware risk + order-value gate")
        lines.append(
            f"{pname} & {p['share_targeted']*100:.1f}\\% & {p['low_review_capture_rate']*100:.1f}\\% & "
            f"{p['voucher_cost_brl']:,.0f} & {p['gross_margin_gained_brl']:,.0f} & "
            f"{p['net_clv_brl']:+,.0f} ({p['roi_pct']:+.1f}\\%) \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])
    (tables_dir / "tab_ml_roi.tex").write_text("\n".join(lines), encoding="utf-8")

    value_policy = next(p for p in ml["policies"] if p["policy"].startswith("Value-Aware"))
    sensitivity_lines = [
        "\\begin{table}[htbp]", "\\centering",
        "\\caption{Value-Aware Voucher Scenario Sensitivity to Assumed Incremental Repeat Probability}",
        "\\label{tab:roi_sensitivity}", "\\small", "\\begin{tabular}{lrrrr}", "\\toprule",
        "Assumed uplift per redeemer & 2.0\\% & 4.5\\% & 8.0\\% & 12.0\\% " + r"\\", "\\midrule",
        "Net expected gain (BRL) & " + " & ".join(
            f"{value_policy['net_by_assumed_uplift_brl'][key]:+,.0f}"
            for key in ("2.0%", "4.5%", "8.0%", "12.0%")
) + " " + r"\\",
        "\\bottomrule", "\\end{tabular}", "\\end{table}",
    ]
    (tables_dir / "tab_roi_sensitivity.tex").write_text("\n".join(sensitivity_lines), encoding="utf-8")


def _run_all_models(config_path: Path | str = "config.yaml") -> dict[str, Any]:
    """Execute full empirical analysis suite and persist JSON + LaTeX tables."""
    cfg = load_config(config_path)
    root = Path(config_path).resolve().parent
    processed_dir = root / cfg["data"]["processed_dir"]
    reports_dir = root / "reports"
    tables_dir = root / "paper" / "tables"
    reports_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(processed_dir / "customer_features.parquet")
    # Post-delivery at-risk cohort: excludes pre-delivery split-basket repeats and post-cutoff deliveries
    post_df = df[(df["had_predeliv_repeat"] == 0) & (df["followup_available_days"] > 0)].copy()
    elig = post_df[post_df["eligible_180d"] == 1].copy()

    # 1. Descriptive & Bucket Stats
    bucket_order = [
        "On-Time / Early",
        "Minor Delay (>0 to 3d)",
        "Moderate Delay (>3 to 7d)",
        "Severe Delay (>7d)",
    ]
    bucket_stats = []
    for b in bucket_order:
        sub = elig[elig["delay_bucket"] == b]
        bucket_stats.append({
            "bucket": b,
            "n": int(len(sub)),
            "share_pct": float(len(sub) / len(elig) * 100.0),
            "mean_review": float(sub["review_score"].mean()),
            "text_review_n": int(sub["has_review_text"].sum()),
            "logistics_complaint_keyword_pct": float(
                sub.loc[sub["has_review_text"] == 1, "keyword_logistics_complaint"].mean() * 100.0
            ),
            "repeat_180d_pct": float(sub["repurchased_180d"].mean() * 100.0),
            "churn_180d_pct": float(sub["churned_180d"].mean() * 100.0),
        })

    # 2. Kaplan-Meier & Log-Rank (strictly post-delivery survival)
    km_curves = {}
    for b in bucket_order:
        sub = post_df[post_df["delay_bucket"] == b]
        kmf = KaplanMeierFitter()
        kmf.fit(sub["post_survival_days"], event_observed=sub["event_post_repurchase"], label=b)
        timeline = np.linspace(0, 365, 74)
        surv_vals = np.interp(timeline, kmf.survival_function_.index.values, kmf.survival_function_[b].values)
        km_curves[b] = {
            "timeline": timeline.tolist(),
            "cum_repurchase": (1.0 - surv_vals).tolist(),
        }
    lr = multivariate_logrank_test(post_df["post_survival_days"], post_df["delay_bucket"], post_df["event_post_repurchase"])

    # 3. Cox PH
    cox_covs_num = [
        "is_late",
        "seller_dispatch_days",
        "carrier_transit_days",
        "log_price",
        "freight_ratio",
        "log_distance_km",
        "is_interstate",
        "is_credit_card",
        "is_q4_peak",
    ]
    cox_df = post_df[cox_covs_num + ["post_survival_days", "event_post_repurchase"]].dropna().copy()
    cph = CoxPHFitter(penalizer=0.01)
    cph.fit(cox_df, duration_col="post_survival_days", event_col="event_post_repurchase")
    cox_terms = {}
    for term in cox_covs_num:
        row = cph.summary.loc[term]
        cox_terms[term] = {
            "coef": float(row["coef"]),
            "hr": float(row["exp(coef)"]),
            "ci_low": float(row["exp(coef) lower 95%"]),
            "ci_high": float(row["exp(coef) upper 95%"]),
            "p": float(row["p"]),
        }

    # 4. Cross-fitted adjusted associations on the 180-day eligible cohort
    cov_num = [
        "log_price",
        "freight_ratio",
        "log_distance_km",
        "product_weight_kg",
        "promised_lead_days",
        "is_interstate",
        "is_southeast_buyer",
        "is_credit_card",
        "is_q4_peak",
    ]
    cov_cat = ["category_grouped", "purchase_year_quarter"]
    seed = int(cfg["project"]["random_seed"])
    adjusted_rep = run_aipw_association(elig, cov_num, cov_cat, "is_late", "repurchased_180d", seed=seed)
    adjusted_rev = run_aipw_association(elig, cov_num, cov_cat, "is_late", "review_score", seed=seed)
    adjusted_low = run_aipw_association(elig, cov_num, cov_cat, "is_late", "is_low_review", seed=seed)

    # 5. Mediation

    # 6. Pre-Review ML & ROI
    ml_roi, test_df = run_predictive_and_roi(df, cfg, seed=seed)
    test_df.to_parquet(processed_dir / "test_predictions.parquet", index=False)

    summary = {
        "dataset_overview": {
            "total_unique_customers": int(len(df)),
            "predelivery_repeat_customers": int((df["had_predeliv_repeat"] == 1).sum()),
            "post_delivery_at_risk_customers": int(len(post_df)),
            "eligible_180d_customers": int(len(elig)),
            "overall_repeat_ever_pct": float(df["event_repurchase"].mean() * 100.0),
            "post_delivery_repeat_ever_pct": float(post_df["event_post_repurchase"].mean() * 100.0),
            "eligible_180d_repeat_pct": float(elig["repurchased_180d"].mean() * 100.0),
            "late_rate_pct": float(df["is_late"].mean() * 100.0),
            "mean_delay_days": float(df["delay_days_winsor"].mean()),
            "median_delay_days": float(df["delay_days_winsor"].median()),
            "mean_dispatch_days": float(df["seller_dispatch_days"].mean()),
            "mean_carrier_days": float(df["carrier_transit_days"].mean()),
            "mean_review_score": float(df["review_score"].mean()),
        },
        "delay_bucket_stats": bucket_stats,
        "kaplan_meier": {
            "curves": km_curves,
            "logrank_stat": float(lr.test_statistic),
            "logrank_p": float(lr.p_value),
        },
        "cox_ph": {
            "n": int(len(cox_df)),
            "events": int(cox_df["event_post_repurchase"].sum()),
            "concordance": float(cph.concordance_index_),
            "terms": cox_terms,
        },
        "adjusted_repurchase_180d": adjusted_rep,
        "adjusted_review_score": adjusted_rev,
        "adjusted_low_review": adjusted_low,
        "predictive_roi": ml_roi,
    }

    with open(reports_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    export_latex_tables(summary, tables_dir)
    LOGGER.info("Empirical pipeline completed. Metrics saved to reports/metrics_summary.json")
    return summary


def run_all_models(config_path: Path | str = "config.yaml") -> dict[str, Any]:
    """Run the models with deterministic single-threaded numerical kernels."""
    with threadpool_limits(limits=1):
        return _run_all_models(config_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    run_all_models()
