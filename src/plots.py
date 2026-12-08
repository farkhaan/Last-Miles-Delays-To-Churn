"""Publication-quality matplotlib/seaborn figures synced to empirical results."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.ingest import load_config

LOGGER = logging.getLogger(__name__)


def set_pub_style() -> None:
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update({
        "font.family": "serif",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "figure.dpi": 300,
    })


def generate_figures(config_path: Path | str = "config.yaml") -> None:
    """Create 4 publication figures in paper/figures/ (both PDF and PNG)."""
    set_pub_style()
    cfg = load_config(config_path)
    root = Path(config_path).resolve().parent
    processed_dir = root / cfg["data"]["processed_dir"]
    fig_dir = root / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    with open(root / "reports" / "metrics_summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)
    df = pd.read_parquet(processed_dir / "customer_features.parquet")

    # Figure 1: Review Satisfaction & 180d Retention Decay Across Delay Severity
    buckets = summary["delay_bucket_stats"]
    bdf = pd.DataFrame(buckets)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    palette = ["#2b5c8f", "#e69f00", "#d55e00", "#9e1b32"]

    sns.barplot(data=bdf, x="bucket", y="mean_review", hue="bucket", palette=palette, legend=False, ax=axes[0])
    axes[0].set_title("(a) Mean Customer Review Score (1–5)", fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Mean Review Score")
    axes[0].set_ylim(1.0, 5.0)
    axes[0].tick_params(axis="x", rotation=18)
    for i, v in enumerate(bdf["mean_review"]):
        axes[0].text(i, v + 0.08, f"{v:.2f}", ha="center", fontsize=8.5, fontweight="bold")

    sns.barplot(data=bdf, x="bucket", y="repeat_180d_pct", hue="bucket", palette=palette, legend=False, ax=axes[1])
    axes[1].set_title("(b) 180-Day Repeat Purchase Rate (%)", fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Repeat Purchase Rate (%)")
    axes[1].tick_params(axis="x", rotation=18)
    for i, v in enumerate(bdf["repeat_180d_pct"]):
        axes[1].text(i, v + 0.05, f"{v:.2f}%", ha="center", fontsize=8.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_delay_gradient.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig1_delay_gradient.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    # Figure 2: Kaplan-Meier Cumulative Repurchase Incidence + Delay Decomposition
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    curves = summary["kaplan_meier"]["curves"]
    colors = {
        "On-Time / Early": "#2b5c8f",
        "Minor Delay (>0 to 3d)": "#e69f00",
        "Moderate Delay (>3 to 7d)": "#d55e00",
        "Severe Delay (>7d)": "#9e1b32",
    }
    for label, cdata in curves.items():
        axes[0].plot(
            cdata["timeline"],
            np.array(cdata["cum_repurchase"]) * 100.0,
            label=label,
            color=colors[label],
            linewidth=2.0,
        )
    axes[0].set_title(
        f"(a) Cumulative Repurchase Incidence (Log-Rank p={summary['kaplan_meier']['logrank_p']:.2e})",
        fontweight="bold",
        fontsize=9.5,
    )
    axes[0].set_xlabel("Days Since First Delivery")
    axes[0].set_ylabel("Cumulative Repeat Purchase (%)")
    axes[0].legend(frameon=True, fontsize=7.5)

    # Panel B: Seller Dispatch vs Carrier Transit for On-Time vs Late
    decomp = (
        df.groupby("is_late")[["seller_dispatch_days", "carrier_transit_days"]]
        .mean()
        .rename(index={0: "On-Time / Early", 1: "Late Delivery (>0d)"})
    )
    decomp.plot(
        kind="bar",
        stacked=True,
        color=["#4c78a8", "#f58518"],
        ax=axes[1],
        rot=0,
    )
    axes[1].set_title("(b) Fulfillment Time Decomposition (Mean Days)", fontweight="bold", fontsize=9.5)
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Days")
    axes[1].legend(["Seller Dispatch Lag", "Carrier Last-Mile Transit"], frameon=True, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_survival_and_decomposition.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig2_survival_and_decomposition.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    # Figure 3: IPW Covariate Balance Love Plot
    bal_before = summary["adjusted_repurchase_180d"]["smd_before"]
    bal_after = summary["adjusted_repurchase_180d"]["smd_after"]
    cov_names = sorted(
        bal_before,
        key=lambda cov: max(bal_before[cov], bal_after[cov]),
        reverse=True,
    )[:12]
    y_pos = np.arange(len(cov_names))

    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    ax.scatter([bal_before[c] for c in cov_names], y_pos, label="Unweighted", color="#b22222", s=55, marker="o")
    ax.scatter([bal_after[c] for c in cov_names], y_pos, label="IPW Weighted", color="#1f77b4", s=55, marker="D")
    ax.axvline(0.10, color="#444444", linestyle="--", linewidth=1.0, label="Balance Threshold (0.10)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(cov_names, fontsize=8.5)
    ax.set_xlabel("Absolute Standardized Mean Difference (|SMD|)")
    ax.set_title("Largest Covariate Imbalances Before and After Weighting", fontweight="bold")
    ax.legend(frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_covariate_balance.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig3_covariate_balance.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    # Figure 4: Net CLV Policy Comparison
    pol_df = pd.DataFrame(summary["predictive_roi"]["policies"])
    short_labels = ["Late-delivery\ntrigger", "Validation risk\ntop decile", "Value-aware risk +\norder-value gate"]
    fig, (ax_all, ax_targeted) = plt.subplots(
        1, 2, figsize=(10.2, 4.35), gridspec_kw={"width_ratios": [0.85, 2.15]}
    )
    blanket = pol_df.iloc[0]
    blanket_bar = ax_all.bar(["All orders"], [blanket["net_clv_brl"]], color="#b22222", width=0.55)[0]
    ax_all.axhline(0, color="#222222", linewidth=0.9)
    ax_all.set_title("(a) Blanket campaign", fontweight="bold")
    ax_all.set_ylabel("Net CLV impact (BRL)")
    ax_all.set_ylim(-125000, 7000)
    ax_all.text(
        blanket_bar.get_x() + blanket_bar.get_width() / 2,
        -99000,
        f"{blanket['net_clv_brl']:+,.0f} BRL\n({blanket['roi_pct']:+.1f}% ROI)",
        ha="center", va="center", color="white", fontsize=8.5, fontweight="bold",
    )

    targeted = pol_df.iloc[1:].reset_index(drop=True)
    targeted_colors = ["#b22222" if v < 0 else "#2b5c8f" for v in targeted["net_clv_brl"]]
    bars = ax_targeted.bar(short_labels, targeted["net_clv_brl"], color=targeted_colors, width=0.58)
    ax_targeted.axhline(0, color="#222222", linewidth=0.9)
    ax_targeted.set_title("(b) Targeted policies (expanded scale)", fontweight="bold")
    ax_targeted.set_ylabel("Net CLV impact (BRL)")
    ax_targeted.set_ylim(-8500, 2500)
    local_span = 11000
    for bar, (_, row) in zip(bars, targeted.iterrows()):
        value = row["net_clv_brl"]
        label_y = value + (local_span * 0.055 if value >= 0 else -local_span * 0.055)
        ax_targeted.text(
            bar.get_x() + bar.get_width() / 2,
            label_y,
            f"{value:+,.0f} BRL\n({row['roi_pct']:+.1f}% ROI)",
            ha="center", va="center", fontsize=8.2, fontweight="bold",
        )
    fig.text(0.5, 0.01, "Note: panels use different vertical scales.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(fig_dir / "fig4_roi_simulation.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig4_roi_simulation.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    LOGGER.info("Generated 4 figures in %s", fig_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    generate_figures()
