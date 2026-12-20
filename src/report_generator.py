"""
report_generator.py — Final Tables, Figures & Research Report
Project: Horizon- and Regime-Specific ML for Stock Return Prediction
Market: Indian Equity (NSE) exclusively

Generates:
  results/figures/fig1_model_accuracy_auc.png
  results/figures/fig2_net_cagr_comparison.png
  results/figures/fig3_cost_sensitivity.png
  results/figures/fig4_shap_importance_1d.png
  results/figures/fig5_shap_importance_5d.png
  results/figures/fig6_feature_stability.png
  results/figures/fig7_equity_curves.png
  results/tables/final_summary_table.csv
  reports/final_research_report.md

Usage:
    python src/report_generator.py
"""
import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR   = PROJECT_ROOT / "results" / "tables"
FIGURES_DIR  = PROJECT_ROOT / "results" / "figures"
REPORTS_DIR  = PROJECT_ROOT / "reports"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Colour palette (colour-blind safe) ───────────────────────────────────────
COLORS = {
    "Naive":  "#4878CF",
    "LogReg": "#6ACC65",
    "RF":     "#D65F5F",
    "XGB":    "#B47CC7",
    "LSTM":   "#C4AD66",
    "BnH":    "#77BEDB",
}
MODEL_ORDER = ["Naive", "LogReg", "RF", "XGB", "LSTM"]

plt.rcParams.update({
    "figure.dpi":         150,
    "font.family":        "DejaVu Sans",
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.labelsize":     11,
    "axes.titlesize":     12,
    "legend.fontsize":    9,
    "xtick.labelsize":    9,
    "ytick.labelsize":    9,
})


# ─────────────────────────────────────────────────────────────────────────────
# Data loaders
# ─────────────────────────────────────────────────────────────────────────────
def load_ml_results():
    p = PROJECT_ROOT / "artifacts/kaggle/tabular_ml_models/results_all_splits.csv"
    return pd.read_csv(p)

def load_lstm_results():
    p = PROJECT_ROOT / "artifacts/kaggle/lstm_sequence_models/lstm_results_all_splits.csv"
    df = pd.read_csv(p)
    df["model"] = "LSTM"
    return df

def load_backtest():
    return pd.read_csv(TABLES_DIR / "backtest_results.csv")

def load_cost_sensitivity():
    return pd.read_csv(TABLES_DIR / "cost_sensitivity.csv")

def load_feature_rankings():
    return pd.read_csv(TABLES_DIR / "feature_rankings.csv")

def load_shap_stability():
    return pd.read_csv(TABLES_DIR / "shap_stability.csv")

def load_equity_curves():
    with open(PROJECT_ROOT / "results/tables/equity_curves.json") as f:
        return json.load(f)


# ─────────────────────────────────────────────────────────────────────────────
# Figure 1 — Model Accuracy & AUC (1d and 5d)
# ─────────────────────────────────────────────────────────────────────────────
def fig1_accuracy_auc(ml_res, lstm_res):
    logger.info("Generating Fig 1: Accuracy & AUC")
    combined = pd.concat([
        ml_res[["model", "horizon", "accuracy", "roc_auc"]],
        lstm_res[["model", "horizon", "accuracy", "roc_auc"]],
    ], ignore_index=True)

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))
    fig.suptitle("Track B (Unpurged Legacy 44-Feat Baseline) Predictive Performance — NSE (2020–2025 H1)\n"
                 "Mean ± std across 6 walk-forward splits (train_rows=18,435 at split_1; zero purge/embargo)", fontsize=12.4, fontweight="bold")

    for col_idx, metric in enumerate(["accuracy", "roc_auc"]):
        for row_idx, horizon in enumerate([1, 5]):
            ax    = axes[row_idx, col_idx]
            sub   = combined[combined["horizon"] == horizon]
            means = sub.groupby("model")[metric].mean().reindex(MODEL_ORDER)
            stds  = sub.groupby("model")[metric].std().reindex(MODEL_ORDER)

            x     = np.arange(len(MODEL_ORDER))
            bars  = ax.bar(x, means, yerr=stds, capsize=4,
                           color=[COLORS[m] for m in MODEL_ORDER],
                           alpha=0.88, edgecolor="white", linewidth=0.8)
            ax.axhline(0.5, color="black", lw=1.0, ls="--", alpha=0.6, label="Random (0.50)")
            ax.set_xticks(x); ax.set_xticklabels(MODEL_ORDER)
            ax.set_ylabel("Accuracy" if metric == "accuracy" else "ROC-AUC")
            ax.set_title(f"{'Accuracy' if metric=='accuracy' else 'ROC-AUC'} — {horizon}-day horizon")
            ymin = min(float((means - stds).min()) - 0.015, 0.445)
            ymax = max(float((means + stds).max()) + 0.022, 0.565)
            ax.set_ylim(ymin, ymax)
            ax.legend(fontsize=8, loc="upper right")
            for bar, val, sd in zip(bars, means, stds):
                if not np.isnan(val):
                    sd_v = 0.0 if np.isnan(sd) else float(sd)
                    ax.text(bar.get_x() + bar.get_width()/2, val + sd_v + 0.003,
                            f"{val:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIGURES_DIR / "fig1_model_accuracy_auc.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    logger.info("  Saved: %s", out)


# ─────────────────────────────────────────────────────────────────────────────
# Figure 2 — Net CAGR Comparison (gross vs net, 1d and 5d)
# ─────────────────────────────────────────────────────────────────────────────
def fig2_net_cagr(backtest_df):
    logger.info("Generating Fig 2: Net CAGR Comparison")
    models_only = backtest_df[backtest_df["model"] != "BuyAndHold"].copy()
    models_only["horizon"] = models_only["horizon"].astype(int)
    bah_mean = backtest_df[backtest_df["model"] == "BuyAndHold"]["bah_cagr"].mean()

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4))
    fig.suptitle("Track B (Unpurged Legacy): Gross vs Net CAGR (28 bps Effective RT)\n"
                 "23 bps NSE delivery statutory (both-side STT) + 5 bps slippage | Full 5d windows | Mean of 6 splits",
                 fontsize=11.8, fontweight="bold")

    for idx, horizon in enumerate([1, 5]):
        ax  = axes[idx]
        sub = models_only[models_only["horizon"] == horizon]
        means_gross = sub.groupby("model")["gross_cagr"].mean().reindex(MODEL_ORDER)
        means_net   = sub.groupby("model")["net_cagr"].mean().reindex(MODEL_ORDER)

        x     = np.arange(len(MODEL_ORDER))
        width = 0.38
        ax.bar(x - width/2, means_gross * 100, width, label="Gross CAGR",
               color=[COLORS[m] for m in MODEL_ORDER], alpha=0.45, edgecolor="#444444", lw=0.4)
        b2 = ax.bar(x + width/2, means_net * 100, width, label="Net CAGR (28 bps RT)",
                    color=[COLORS[m] for m in MODEL_ORDER], alpha=1.0, edgecolor="#222222", lw=0.5)

        ax.axhline(bah_mean * 100, color="#222222", lw=1.4, ls="--",
                   label=f"EW-15 B&H ({bah_mean*100:.1f}%)", zorder=2)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels(MODEL_ORDER)
        ax.set_ylabel("Annualised Return (%)")
        ax.set_title(f"{horizon}-day Horizon")
        lo = min(float(means_net.min()) * 100, 0.0) - 5.5
        hi = max(float(means_gross.max()) * 100, bah_mean * 100) + 6.5
        ax.set_ylim(lo, hi)
        ax.legend(fontsize=8, loc="upper right")

        bah_pct = bah_mean * 100.0
        for bar, val in zip(b2, means_net):
            if not np.isnan(val):
                v = val * 100
                if v >= 12.0 and abs(v - bah_pct) <= 2.5:
                    ax.text(bar.get_x() + bar.get_width()/2, v - 1.3,
                            f"{v:.1f}%", ha="center", va="top", fontsize=7.6,
                            fontweight="bold", color="white", zorder=4)
                else:
                    ypos = v + (0.8 if v >= 0 else -0.8)
                    va = "bottom" if v >= 0 else "top"
                    ax.text(bar.get_x() + bar.get_width()/2, ypos,
                            f"{v:.1f}%", ha="center", va=va, fontsize=7.6,
                            fontweight="bold", color="#111111",
                            bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85), zorder=4)

    plt.tight_layout(rect=[0, 0, 1, 0.91])
    out = FIGURES_DIR / "fig2_net_cagr_comparison.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    logger.info("  Saved: %s", out)


# ─────────────────────────────────────────────────────────────────────────────
# Figure 3 — Cost Sensitivity
# ─────────────────────────────────────────────────────────────────────────────
def fig3_cost_sensitivity(cost_df):
    logger.info("Generating Fig 3: Cost Sensitivity")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    fig.suptitle("Track B: Transaction Cost Sensitivity — Mean Net CAGR vs Effective RT Cost\n"
                 "Corrected exact weight turnover | 6 walk-forward splits (2020–2025 H1)",
                 fontsize=12.2, fontweight="bold")

    for idx, horizon in enumerate([1, 5]):
        ax  = axes[idx]
        sub = cost_df[cost_df["horizon"] == horizon]
        for model in MODEL_ORDER:
            m_sub = sub[sub["model"] == model].sort_values("rt_bps")
            if m_sub.empty: continue
            ax.plot(m_sub["rt_bps"], m_sub["mean_net_cagr"] * 100,
                    marker="o", label=model, color=COLORS[model], linewidth=2.0, markersize=4.5)

        ax.axhline(0, color="black", lw=0.8, ls="--", alpha=0.5)
        ax.axvline(23, color="#555555", lw=1.0, ls=":", alpha=0.8, label="Statutory (23 bps)")
        ax.axvline(28, color="#111111", lw=1.2, ls="-.", alpha=0.8, label="Base eff. (28 bps)")
        ax.set_xlabel("Effective Round-Trip Transaction Cost (bps)")
        ax.set_ylabel("Mean Net CAGR (%)")
        ax.set_title(f"{horizon}-day Horizon")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=7, fontsize=8.0, frameon=True, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.05, 1, 0.91])
    out = FIGURES_DIR / "fig3_cost_sensitivity.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    logger.info("  Saved: %s", out)


# ─────────────────────────────────────────────────────────────────────────────
# Figure 4 & 5 — SHAP Feature Importance (1d and 5d)
# ─────────────────────────────────────────────────────────────────────────────
FAMILY_COLORS = {
    "Returns":        "#4878CF",
    "Volatility":     "#D65F5F",
    "Momentum":       "#B47CC7",
    "Trend":          "#6ACC65",
    "Volume":         "#C4AD66",
    "Microstructure": "#8C564B",
    "CrossSec":       "#E377C2",
    "Mkt/Beta":       "#17BECF",
    "Calendar":       "#77BEDB",
}

def _feature_family(name: str) -> str:
    """Aligned verbatim with feature family definitions in src/feature_engineering.py."""
    if name.startswith("cs_"):
        return "CrossSec"
    if name.startswith(("mkt_", "beta_", "excess_", "resid_", "vol_ratio_")):
        return "Mkt/Beta"
    if name.startswith(("overnight_", "intraday_", "close_loc")):
        return "Microstructure"
    if name.startswith(("dow_", "month")):
        return "Calendar"
    if name in FAMILY_MAP:
        return FAMILY_MAP[name]
    if name.startswith(("return_", "ret_")):
        return "Returns"
    if name.startswith(("dist_52w", "rsi_", "roc_", "williams_", "macd")):
        return "Momentum"
    if name.startswith(("price_", "sma_", "ema_")):
        return "Trend"
    if name.startswith(("volatility_", "realized_", "atr_", "bb_", "hl_")):
        return "Volatility"
    if name.startswith(("volume_", "relative_")):
        return "Volume"
    return "Other"
FAMILY_MAP = {
    "return_1d": "Returns", "return_2d": "Returns", "return_5d": "Returns",
    "return_10d": "Returns", "return_20d": "Returns",
    "sma_5": "Trend", "sma_10": "Trend", "sma_20": "Trend", "sma_50": "Trend",
    "ema_5": "Trend", "ema_10": "Trend", "ema_20": "Trend", "ema_50": "Trend",
    "price_sma_ratio_5": "Trend", "price_sma_ratio_10": "Trend",
    "price_sma_ratio_20": "Trend", "price_sma_ratio_50": "Trend",
    "price_ema_ratio_5": "Trend", "price_ema_ratio_10": "Trend",
    "price_ema_ratio_20": "Trend", "price_ema_ratio_50": "Trend",
    "sma_5_20_ratio": "Trend", "sma_10_50_ratio": "Trend",
    "rsi_14": "Momentum", "roc_5": "Momentum", "roc_10": "Momentum", "roc_20": "Momentum",
    "williams_r_14": "Momentum", "macd": "Momentum", "macd_signal": "Momentum",
    "macd_histogram": "Momentum", "macd_pct": "Momentum",
    "macd_signal_pct": "Momentum", "macd_histogram_pct": "Momentum",
    "volatility_5d": "Volatility", "volatility_10d": "Volatility", "volatility_20d": "Volatility",
    "realized_vol_20d": "Volatility", "atr_14": "Volatility", "atr_14_pct": "Volatility",
    "bb_width_20": "Volatility", "hl_range_pct": "Volatility",
    "volume_change_1d": "Volume", "volume_sma_5": "Volume", "volume_sma_10": "Volume",
    "volume_sma_20": "Volume", "relative_volume_5": "Volume", "relative_volume_10": "Volume",
    "relative_volume_20": "Volume", "volume_trend_5d": "Volume",
    "day_of_week": "Calendar", "month": "Calendar",
}

def fig_shap(feat_rank_df, horizon, fig_num):
    logger.info("Generating Fig %d: SHAP Feature Importance (%dd)", fig_num, horizon)
    sub = feat_rank_df[feat_rank_df["horizon"] == horizon].head(20).copy()
    sub["family"] = sub["feature"].map(_feature_family)
    colors = [FAMILY_COLORS.get(f, "#aaaaaa") for f in sub["family"]]

    fig, ax = plt.subplots(figsize=(10.5, 7.2))
    bars = ax.barh(sub["feature"][::-1], sub["mean_abs_shap"][::-1] * 1000,
                   color=colors[::-1], alpha=0.85, edgecolor="white")
    ax.set_xlabel("Mean |SHAP| × 1000")
    ax.set_title(f"Top-20 SHAP Feature Importance — {horizon}-day Horizon (75 Features, Raw Direction)\n"
                 f"Fixed 150-tree XGBoost, median-imputed, purged+embargoed (mean across 6 splits)", fontsize=10.8)

    # Legend for families
    from matplotlib.patches import Patch
    legend_items = [Patch(color=c, label=f) for f, c in FAMILY_COLORS.items()]
    ax.legend(handles=legend_items, loc="lower right", fontsize=8, ncol=2)

    plt.tight_layout()
    out = FIGURES_DIR / f"fig{fig_num}_shap_importance_{horizon}d.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    logger.info("  Saved: %s", out)


# ─────────────────────────────────────────────────────────────────────────────
# Figure 6 — Feature Stability (Spearman r heatmap)
# ─────────────────────────────────────────────────────────────────────────────
def fig6_feature_stability(shap_stab_df):
    logger.info("Generating Fig 6: Feature Stability")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("SHAP Feature Importance Stability Across Walk-Forward Splits (Raw Direction, Fixed-150)\n"
                 "Pairwise Spearman Correlation of Feature Rankings & Tie-Corrected Kendall's W", fontsize=11.6, fontweight="bold")

    SPLIT_LABELS = ["S1\n2020", "S2\n2021", "S3\n2022", "S4\n2023", "S5\n2024", "S6\n2025"]
    n = 6

    for idx, horizon in enumerate([1, 5]):
        ax  = axes[idx]
        sub = shap_stab_df[
            (shap_stab_df["horizon"] == horizon) &
            (shap_stab_df["split_a"] != "ALL")
        ]

        # Build symmetric matrix
        mat = np.ones((n, n))
        for _, row in sub.iterrows():
            try:
                splits  = ["split_1","split_2","split_3","split_4","split_5","split_6_final"]
                i = splits.index(row["split_a"])
                j = splits.index(row["split_b"])
                mat[i, j] = row["spearman_r"]
                mat[j, i] = row["spearman_r"]
            except (ValueError, KeyError):
                pass

        im = ax.imshow(mat, vmin=0.0, vmax=1.0, cmap="RdYlGn", aspect="auto")
        ax.set_xticks(range(n)); ax.set_xticklabels(SPLIT_LABELS, fontsize=8)
        ax.set_yticks(range(n)); ax.set_yticklabels(SPLIT_LABELS, fontsize=8)
        ax.set_title(f"{horizon}-day Horizon (tie-corr W = "
                     f"{shap_stab_df[(shap_stab_df['horizon']==horizon) & (shap_stab_df['split_a']=='ALL')]['kendalls_W'].values[0]:.2f})")

        for i in range(n):
            for j in range(n):
                tc = "black" if 0.25 <= mat[i, j] <= 0.85 else "white"
                ax.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center",
                        fontsize=7.6, color=tc, fontweight="bold")

        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    out = FIGURES_DIR / "fig6_feature_stability.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    logger.info("  Saved: %s", out)


# ─────────────────────────────────────────────────────────────────────────────
# Figure 7 — Equity Curves (1d horizon, split_1 COVID as showcase)
# ─────────────────────────────────────────────────────────────────────────────
def fig7_equity_curves(equity_json):
    logger.info("Generating Fig 7: Equity Curves")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle("Track B: Net Equity Curves — 1-day Horizon (Corrected Turnover, 28 bps Effective RT)\n"
                 "NSE Top-15 Large-Caps — Each Walk-Forward Split's Test Period (B&H ≈ Naive)", fontsize=11.8, fontweight="bold")

    split_labels = {
        "split_1": "2020 (COVID)",
        "split_2": "2021",
        "split_3": "2022",
        "split_4": "2023",
        "split_5": "2024",
        "split_6_final": "2025 H1",
    }
    splits_order = list(split_labels.keys())

    for ax_idx, split_key in enumerate(splits_order):
        ax  = axes[ax_idx // 3][ax_idx % 3]
        ax.set_title(split_labels[split_key], fontsize=10)
        ax.axhline(1.0, color="black", lw=0.7, ls=":")

        for model in MODEL_ORDER:
            ec_key = f"{model}|{split_key}|1d"
            if ec_key not in equity_json:
                continue
            curve = equity_json[ec_key]
            net_dict = curve.get("net_equity", curve.get("net", {}))
            if not net_dict:
                continue
            
            # net_dict is {date_str: daily_return}
            # sort by date to be safe and compute cumprod
            returns = [net_dict[k] for k in sorted(net_dict.keys())]
            net_curve = np.cumprod(1 + np.array(returns))
            
            x = np.arange(len(net_curve))
            ax.plot(x, net_curve, label=model, color=COLORS[model], linewidth=1.3, alpha=0.9)

        # B&H curve is identical to Naive gross curve (no transaction costs)
        bah_key = f"Naive|{split_key}|1d"
        if bah_key in equity_json:
            bah_dict = equity_json[bah_key].get("gross", {})
            if bah_dict:
                returns = [bah_dict[k] for k in sorted(bah_dict.keys())]
                bah_curve = np.cumprod(1 + np.array(returns))
                ax.plot(np.arange(len(bah_curve)), bah_curve,
                        label="B&H", color=COLORS["BnH"], linewidth=1.3, ls="--", alpha=0.7)

        ax.set_xlabel("Trading Day"); ax.set_ylabel("Portfolio Value (INR 1 start)")

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.04, 1, 0.93])
    out = FIGURES_DIR / "fig7_equity_curves.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    logger.info("  Saved: %s", out)


# ─────────────────────────────────────────────────────────────────────────────
# Figure 8 — Regression Metrics (MAE / MSE / RMSE / MAPE / R2)
# ─────────────────────────────────────────────────────────────────────────────
def load_regression_metrics():
    p = TABLES_DIR / "regression_metrics.csv"
    return pd.read_csv(p)


def fig8_regression_metrics(reg_df):
    logger.info("Generating Fig 8: Proper Probabilistic Calibration Metrics (Brier, LogLoss, Skill, ECE)")
    non_naive = ["LogReg", "RF", "XGB", "LSTM"]
    metrics = [
        ("Brier", "Brier Score (lower better)", False),
        ("LogLoss", "LogLoss (coin-flip = 0.6931)", True),
        ("Brier_Skill", "Brier Skill vs Base Rate", False),
        ("ECE", "Expected Calibration Error (10-bin)", False),
    ]
    horizons = [1, 5]
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 7.6))
    fig.suptitle(
        "Track B Probabilistic Calibration Metrics (Proper Scoring Rules, Excl. Degenerate Naive=1.0)\n"
        "Replaces unit-mismatched (y_prob − 0.5 vs return) proxy plot | 6 walk-forward splits",
        fontsize=12.4, fontweight="bold",
    )

    for r_idx, h in enumerate(horizons):
        sub = reg_df[(reg_df["horizon"] == h) & (reg_df["model"].isin(non_naive))]
        for c_idx, (col, title, ref_ll) in enumerate(metrics):
            ax = axes[r_idx, c_idx]
            if f"{col}_mean" not in sub.columns:
                ax.set_visible(False)
                continue
            means = [float(sub[sub["model"] == m][f"{col}_mean"].iloc[0]) for m in non_naive]
            stds = [float(sub[sub["model"] == m][f"{col}_std"].iloc[0]) for m in non_naive]
            x = np.arange(len(non_naive))
            bars = ax.bar(x, means, yerr=stds, capsize=3.5, color=[COLORS[m] for m in non_naive],
                          alpha=0.88, edgecolor="#222222", lw=0.45)
            if ref_ll:
                ax.axhline(np.log(2.0), color="#d62728", ls="--", lw=1.0, label="0.6931")
                ax.legend(fontsize=7.3, loc="upper left")
            if col == "Brier_Skill":
                ax.axhline(0.0, color="#111111", ls="--", lw=0.9)
            ax.set_xticks(x); ax.set_xticklabels(non_naive, fontsize=8.5)
            ax.set_title(f"{title} — {h}d", fontsize=9.1)
            lo = min(0.0, min(m - s for m, s in zip(means, stds)) - 0.002) if col == "Brier_Skill" else min(m - s for m, s in zip(means, stds)) * 0.996 if col in {"Brier", "LogLoss"} else 0.0
            hi = max(m + s for m, s in zip(means, stds))
            span = max(hi - lo, 0.005)
            ax.set_ylim(lo - 0.08 * span if col != "ECE" else 0.0, hi + 0.25 * span)
            for b, v, s in zip(bars, means, stds):
                ypos = v + s + 0.03 * span if v >= 0 else v - s - 0.03 * span
                ax.text(b.get_x() + b.get_width()/2, ypos, f"{v:.4f}", ha="center",
                        va="bottom" if v >= 0 else "top", fontsize=7.0, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out = FIGURES_DIR / "fig8_regression_metrics.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    logger.info("  Saved: %s", out)


# ─────────────────────────────────────────────────────────────────────────────
# Final Summary Table
# ─────────────────────────────────────────────────────────────────────────────
def build_final_summary_table(ml_res, lstm_res, backtest_df, reg_df=None, equity_json=None):
    logger.info("Building final summary table")
    combined = pd.concat([
        ml_res[["model", "horizon", "accuracy", "roc_auc"]],
        lstm_res[["model", "horizon", "accuracy", "roc_auc"]],
    ], ignore_index=True)

    bt = backtest_df[backtest_df["model"] != "BuyAndHold"].copy()
    bt["horizon"] = bt["horizon"].astype(int)

    # Build regression metrics lookup if available
    reg_lookup = {}
    if reg_df is not None:
        for _, r in reg_df.iterrows():
            key = (r["model"], int(r["horizon"]))
            reg_lookup[key] = r

    splits_ord = ["split_1", "split_2", "split_3", "split_4", "split_5", "split_6_final"]
    rows = []
    for horizon in [1, 5]:
        for model in MODEL_ORDER:
            pred_sub = combined[(combined["model"] == model) & (combined["horizon"] == horizon)]
            bt_sub   = bt[(bt["model"] == model) & (bt["horizon"] == horizon)]
            reg_row  = reg_lookup.get((model, horizon), None)

            # Continuous stitched 2020-2025 H1 NET Max DD from equity_curves.json
            cont_net_dd = np.nan
            if equity_json:
                parts = []
                for sp in splits_ord:
                    k = f"{model}|{sp}|{horizon}d"
                    if k in equity_json:
                        s_net = pd.Series({pd.Timestamp(d): v for d, v in equity_json[k]["net"].items()})
                        parts.append(s_net)
                if parts:
                    cn = pd.concat(parts).sort_index()
                    eq_c = (1.0 + cn).cumprod()
                    cont_net_dd = float((eq_c / eq_c.cummax() - 1.0).min())

            row = {
                "Horizon":      f"{horizon}d",
                "Model":        model,
                "Accuracy":     round(pred_sub["accuracy"].mean(), 4),
                "ROC-AUC":      round(pred_sub["roc_auc"].mean(), 4),
                "Gross CAGR":   f"{bt_sub['gross_cagr'].mean()*100:.2f}%",
                "Net CAGR":     f"{bt_sub['net_cagr'].mean()*100:.2f}%",
                "Gross Sh0":    round(bt_sub["gross_sharpe"].mean(), 2),
                "Net Sh0":      round(bt_sub["net_sharpe"].mean(), 2) if "net_sharpe" in bt_sub.columns else np.nan,
                "Net Sh6":      round(bt_sub["net_sharpe_rf6"].mean(), 2) if "net_sharpe_rf6" in bt_sub.columns else np.nan,
                "Gross DD (avg)": f"{bt_sub['gross_max_dd'].mean()*100:.2f}%",
                "Net DD (avg)": f"{bt_sub['net_max_dd'].mean()*100:.2f}%" if "net_max_dd" in bt_sub.columns else "—",
                "Net DD (cont)": f"{cont_net_dd*100:.2f}%" if np.isfinite(cont_net_dd) else "—",
                "Cost Drag":    f"{(bt_sub['gross_cagr'].mean() - bt_sub['net_cagr'].mean())*100:.2f} pp",
            }
            if reg_row is not None:
                if "Brier_mean" in reg_row:
                    row["Brier"] = round(reg_row["Brier_mean"], 4)
                    row["LogLoss"] = round(reg_row["LogLoss_mean"], 4)
                if "Brier_Skill_mean" in reg_row:
                    row["Brier_Skill"] = round(reg_row["Brier_Skill_mean"], 4)
                if "ECE_mean" in reg_row:
                    row["ECE"] = round(reg_row["ECE_mean"], 4)

            rows.append(row)

    df = pd.DataFrame(rows)
    out = TABLES_DIR / "final_summary_table.csv"
    df.to_csv(out, index=False)
    logger.info("  Saved: %s (%d rows)", out, len(df))
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Final Report (Markdown)
# ─────────────────────────────────────────────────────────────────────────────
def write_final_report(summary_df, reg_df=None):
    logger.info("Writing final research report dynamically from verified CSV/JSON artifacts...")

    # Load Track B tables
    bt_df = pd.read_csv(TABLES_DIR / "backtest_results.csv")
    bt_m = bt_df[bt_df["model"] != "BuyAndHold"].copy()
    bt_m["horizon"] = bt_m["horizon"].astype(int)
    cost_df = pd.read_csv(TABLES_DIR / "cost_sensitivity.csv")
    rc_df = pd.read_csv(TABLES_DIR / "regime_conditional.csv")
    rk_b = pd.read_csv(TABLES_DIR / "ranking_stability.csv")
    ps_df = pd.read_csv(TABLES_DIR / "prediction_stability.csv")
    rob_sum = json.loads((TABLES_DIR / "robustness_summary.json").read_text(encoding="utf-8"))
    shap_sum = json.loads((TABLES_DIR / "explainability_summary.json").read_text(encoding="utf-8"))
    shap_reg_df = pd.read_csv(TABLES_DIR / "shap_importance_by_regime.csv")

    # Compute exact row-count (n)-weighted Track B regime SHAP Spearman correlations
    from scipy.stats import spearmanr as _spearmanr
    fc_shap = [c for c in shap_reg_df.columns if c not in ["split", "horizon", "regime", "n"]]
    shap_reg_corrs = {}
    for h_s in [1, 5]:
        regs = sorted(shap_reg_df["regime"].unique())
        def _wmean(reg_lbl):
            sr = shap_reg_df[(shap_reg_df["horizon"] == h_s) & (shap_reg_df["regime"] == reg_lbl)]
            return np.average(sr[fc_shap].to_numpy(dtype=np.float64), axis=0, weights=sr["n"].to_numpy(dtype=np.float64))
        shap_reg_corrs[h_s] = {
            f"{a} vs {b}": round(float(_spearmanr(_wmean(a), _wmean(b))[0]), 4)
            for i, a in enumerate(regs) for b in regs[i + 1:]
        }

    # Load Track A (v2) + RQ4 tables
    v2_sum = json.loads((TABLES_DIR / "v2_audit_summary.json").read_text(encoding="utf-8"))
    v2_ic = pd.read_csv(TABLES_DIR / "v2_ic_stats_hac_fdr.csv")
    v2_pair = pd.read_csv(TABLES_DIR / "v2_paired_tests.csv")
    v2_reg = pd.read_csv(TABLES_DIR / "v2_regime_analysis.csv")
    v2_conf = pd.read_csv(TABLES_DIR / "v2_regime_year_confounding.csv")
    v2_hrk = pd.read_csv(TABLES_DIR / "v2_horizon_ranking.csv")
    v2_route = pd.read_csv(TABLES_DIR / "v2_regime_conditional_routing.csv")
    v2_sa = pd.read_csv(TABLES_DIR / "v2_strategy_audit.csv")
    v2_sens = pd.read_csv(TABLES_DIR / "v2_stale_bar_sensitivity.csv")
    v2_pwr = json.loads((TABLES_DIR / "v2_power_analysis.json").read_text(encoding="utf-8"))
    rq4_df = pd.read_csv(TABLES_DIR / "rq4_leakage_ablation.csv")
    rq4_sum = json.loads((TABLES_DIR / "rq4_summary.json").read_text(encoding="utf-8"))
    shap_diag = pd.read_csv(TABLES_DIR / "shap_diagnostics.csv")
    coll_df = pd.read_csv(TABLES_DIR / "v2_collapse_diagnostics.csv") if (TABLES_DIR / "v2_collapse_diagnostics.csv").is_file() else pd.DataFrame()
    abl_df = pd.read_csv(TABLES_DIR / "v2_xgb_feature_ablation_fixed.csv") if (TABLES_DIR / "v2_xgb_feature_ablation_fixed.csv").is_file() else pd.DataFrame()

    # Track B summaries
    h1_tbl = summary_df[summary_df["Horizon"] == "1d"].to_markdown(index=False)
    h5_tbl = summary_df[summary_df["Horizon"] == "5d"].to_markdown(index=False)
    bh_mean_cagr = bt_df[bt_df["model"] == "BuyAndHold"]["bah_cagr"].mean() * 100.0
    rk1 = rk_b[rk_b["horizon"] == 1].iloc[0]
    rk5 = rk_b[rk_b["horizon"] == 5].iloc[0]
    rc_mean = rc_df["cond_cagr"].mean() * 100.0
    rc_xgb = rc_df["xgb_cagr"].mean() * 100.0
    rc_naive = rc_df["naive_cagr"].mean() * 100.0

    # Track B cost sweep summary rows at 0, 23, 28, 50 bps
    cs_piv = cost_df[cost_df["rt_bps"].isin([0, 23, 28, 50])].pivot_table(
        index=["horizon", "model"], columns="rt_bps", values="mean_net_cagr"
    ).reset_index()
    for bps in [0, 23, 28, 50]:
        if bps in cs_piv.columns:
            cs_piv[f"{bps} bps"] = cs_piv[bps].map(lambda v: f"{v*100:.2f}%")
    cs_show = cs_piv[["horizon", "model", "0 bps", "23 bps", "28 bps", "50 bps"]].to_markdown(index=False)

    # Track B calibration table
    cal_tbl = ""
    if reg_df is not None and "Brier_mean" in reg_df.columns:
        c_sub = reg_df[["horizon", "model", "BaseRate_mean", "Brier_mean", "Brier_Skill_mean",
                        "LogLoss_mean", "LogLoss_Skill_mean", "ECE_mean"]].copy()
        c_sub.columns = ["Horizon", "Model", "BaseRate", "Brier", "Brier_Skill", "LogLoss", "LogLoss_Skill", "ECE"]
        for col in ["BaseRate", "Brier", "Brier_Skill", "LogLoss", "LogLoss_Skill", "ECE"]:
            c_sub[col] = c_sub[col].map(lambda v: f"{v:.4f}")
        cal_tbl = c_sub.to_markdown(index=False)

    # Clean SHAP tables (Raw-Dir & CS-Excess Fixed-150)
    sh1_tbl = pd.DataFrame(shap_sum["top5_features_1d"]).to_markdown(index=False)
    sh5_tbl = pd.DataFrame(shap_sum["top5_features_5d"]).to_markdown(index=False)
    sh1_cs_tbl = pd.DataFrame(shap_sum["cs_top5_features_1d"]).to_markdown(index=False) if "cs_top5_features_1d" in shap_sum else ""
    sh5_cs_tbl = pd.DataFrame(shap_sum["cs_top5_features_5d"]).to_markdown(index=False) if "cs_top5_features_5d" in shap_sum else ""
    cs_reg_corrs = shap_sum.get("cs_regime_spearman", {})
    cs_reg_1d_str = ", ".join(f"{k.replace('_', ' ')}: {v:.4f}" for k, v in cs_reg_corrs.get("1d", {}).items())
    cs_reg_5d_str = ", ".join(f"{k.replace('_', ' ')}: {v:.4f}" for k, v in cs_reg_corrs.get("5d", {}).items())

    # Collapse diagnostics summary & fixed-tree 75 vs 35 ablation table
    if not coll_df.empty:
        coll_agg = coll_df.groupby(["horizon", "model"]).agg(
            n_dates=("n_dates", "sum"),
            n_const_days=("n_const_days", "sum"),
            n_valid_days=("n_valid_days", "sum"),
            min_split_uniq=("total_unique_scores", "min"),
        ).reset_index()
        coll_agg = coll_agg[coll_agg["n_const_days"] > 0]
        coll_tbl = coll_agg.to_markdown(index=False) if not coll_agg.empty else "_None — zero constant cross-section days._"
    else:
        coll_tbl = "_Collapse diagnostics table not yet generated._"

    if not abl_df.empty:
        abl_cols = [
            "horizon", "target", "n_days", "ic_base35", "seed_std_base35", "ic_full75", "seed_std_full75",
            "diff_75_minus_35", "diff_nw_t", "diff_nw_p",
        ]
        if "diff_bh_q_8" in abl_df.columns:
            abl_cols.append("diff_bh_q_8")
        abl_show = abl_df[abl_cols].copy()
        abl_show["horizon"] = abl_show["horizon"].map(lambda h: f"{int(h)}d")
        for c in ["ic_base35", "ic_full75", "diff_75_minus_35"]:
            abl_show[c] = abl_show[c].map(lambda v: f"{v:+.4f}")
        for c in ["seed_std_base35", "seed_std_full75"]:
            abl_show[c] = abl_show[c].map(lambda v: f"{v:.4f}")
        abl_show["diff_nw_t"] = abl_show["diff_nw_t"].map(lambda v: f"{v:+.2f}")
        abl_show["diff_nw_p"] = abl_show["diff_nw_p"].map(lambda v: f"{v:.4f}")
        if "diff_bh_q_8" in abl_show.columns:
            abl_show["diff_bh_q_8"] = abl_show["diff_bh_q_8"].map(lambda v: f"{v:.4f}")
        abl_tbl = abl_show.to_markdown(index=False)
    else:
        abl_tbl = "_Fixed-tree ablation table not yet generated._"

    # Track A top 5 per horizon + key rows
    ic_rows = []
    for h in [1, 5, 10, 20]:
        top_h = v2_ic[v2_ic["horizon"] == h].sort_values("cs_ic_all", ascending=False).head(5)
        for _, r in top_h.iterrows():
            coll_flag = f"†({int(r['n_const_days'])})" if "n_const_days" in r and int(r["n_const_days"]) > 0 else ""
            ic_rows.append({
                "Horizon": f"{h}d",
                "Model": f"{r['model']}{coll_flag}",
                "CS-IC (All)": f"{r['cs_ic_all']:+.4f}",
                "NW 95% CI": f"[{r['ci95_lo']:+.4f}, {r['ci95_hi']:+.4f}]",
                "NW t": f"{r['nw_t']:+.2f}",
                "BH q (96)": f"{r['bh_q_96']:.4g}",
                "FDR<0.05": "Yes" if bool(r["pass_bh_05"]) else "No",
                "2025 H1 IC": f"{r['cs_ic_25H1']:+.4f}",
                "Splits>0": r["splits_pos"],
            })
    v2_ic_top_tbl = pd.DataFrame(ic_rows).to_markdown(index=False)

    # Key paired tests
    pair_show = v2_pair[[
        "comparison", "horizon", "diff_ic", "ci95_lo", "ci95_hi", "nw_t", "nw_p"
    ]].copy()
    pair_show["horizon"] = pair_show["horizon"].map(lambda x: f"{x}d")
    pair_show["diff_ic"] = pair_show["diff_ic"].map(lambda x: f"{x:+.4f}")
    pair_show["95% CI"] = pair_show.apply(lambda r: f"[{r['ci95_lo']:+.4f}, {r['ci95_hi']:+.4f}]", axis=1)
    pair_show["nw_t"] = pair_show["nw_t"].map(lambda x: f"{x:+.2f}")
    pair_show["nw_p"] = pair_show["nw_p"].map(lambda x: f"{x:.4f}")
    pair_tbl = pair_show[pair_show["comparison"].isin([
        "XGB_Rank_CS vs Reversal2d",
        "RF_Raw vs Reversal2d",
        "XGB_Cls_Raw vs XGB_Cls_Base36 (75 vs 35 feat)",
        "ANN_RankMLP_CS vs ANN_ResMLP_CS (IC+LN vs Huber)",
        "CS_Transformer vs GRU_Huber_CS (uncontrolled)",
        "CS_Transformer vs LSTM_Huber_CS (uncontrolled)",
        "SuperEns_Core3 vs SuperEns_TabTop (+GRU)",
        "XGB_Rank_CS vs Ridge_CS",
    ])][["comparison", "horizon", "diff_ic", "95% CI", "nw_t", "nw_p"]].to_markdown(index=False)

    # v2 strategy audit at 28 bps + benchmarks (format NaN as em-dash; mark collapsed models †)
    sa28 = v2_sa[(v2_sa["rt_bps"] == 28.0) | (v2_sa["horizon"] == 0)].copy()
    if "n_const_days" in sa28.columns:
        sa28["strategy_disp"] = sa28.apply(
            lambda r: f"{r['strategy']}†({int(r['n_const_days'])})" if pd.notna(r["n_const_days"]) and int(r["n_const_days"]) > 0 else str(r["strategy"]),
            axis=1,
        )
    else:
        sa28["strategy_disp"] = sa28["strategy"]
    sa_cols = [
        "strategy_disp", "cagr_pct", "sharpe_rf0", "sharpe_rf6", "max_dd_pct", "turn_x_yr",
        "alpha_vs_ew_pct", "alpha_vs_ew_nw_t", "style_alpha_ann_pct", "style_alpha_nw_t",
        "dynamic_add_pp", "dsr_full_N24", "dsr_t20_N24",
    ]
    if "dsr_t20_nw_consistent_N24" in sa28.columns:
        sa_cols.append("dsr_t20_nw_consistent_N24")
    if "dsr_full_Nall" in sa28.columns:
        sa_cols.append("dsr_full_Nall")
    sa_cols.append("tie_days_pct")
    sa_tbl = sa28[sa_cols].rename(columns={"strategy_disp": "strategy"}).fillna("—").to_markdown(index=False)

    # Regime confounding + v2 routing (post_hoc_6 + prespec_all_22_ml) + horizon concordance
    conf_tbl = v2_conf.to_markdown(index=False)
    rt_cols = (["pool"] if "pool" in v2_route.columns else []) + [
        "horizon", "routed_cagr_pct", "routed_sharpe_rf6", "global_rf_cagr_pct",
        "ew_bh_cagr_pct", "vs_global_rf_pp", "vs_ew_pp", "alpha_nw_t",
    ]
    route_tbl = v2_route[rt_cols].to_markdown(index=False)
    hrk_tbl = v2_hrk.fillna("—").to_markdown(index=False)

    sh_reg_1d_str = ", ".join(f"{k}: {v:.4f}" for k, v in shap_reg_corrs[1].items())
    sh_reg_5d_str = ", ".join(f"{k}: {v:.4f}" for k, v in shap_reg_corrs[5].items())

    # Decoupled 6-protocol RQ4 ablation pivot (AUC + unrounded summary from rq4_summary.json)
    rq4_protos = [p for p in [
        "Random_5Fold_CV",
        "Random_5Fold_Matched_OOS",
        "Date_GroupKFold_OOS",
        "Unpurged_WF_ScalerLeak",
        "Unpurged_WF_CleanScaler",
        "Purged_Embargo_WF",
    ] if p in rq4_df["protocol"].unique()]
    rq4_auc = rq4_df.pivot(index=["horizon", "model"], columns="protocol", values="auc_raw")[rq4_protos].reset_index()
    rq4_auc["Rand-Clean"] = (rq4_auc["Random_5Fold_CV"] - rq4_auc["Purged_Embargo_WF"]).map(lambda v: f"{v:+.4f}")
    rq4_auc["RandOOS-Clean"] = (rq4_auc["Random_5Fold_Matched_OOS"] - rq4_auc["Purged_Embargo_WF"]).map(lambda v: f"{v:+.4f}")
    if "Date_GroupKFold_OOS" in rq4_auc.columns:
        rq4_auc["GrpK-Clean"] = (rq4_auc["Date_GroupKFold_OOS"] - rq4_auc["Purged_Embargo_WF"]).map(lambda v: f"{v:+.4f}")
    rq4_auc["ScLk-Clean"] = (rq4_auc["Unpurged_WF_ScalerLeak"] - rq4_auc["Purged_Embargo_WF"]).map(lambda v: f"{v:+.4f}")
    rq4_auc["PurePurge"] = (rq4_auc["Unpurged_WF_CleanScaler"] - rq4_auc["Purged_Embargo_WF"]).map(lambda v: f"{v:+.4f}")
    for c in rq4_protos:
        rq4_auc[c] = rq4_auc[c].map(lambda v: f"{v:.4f}")
    rq4_tbl = rq4_auc.to_markdown(index=False)

    rq4_bnd_path = TABLES_DIR / "rq4_boundary_effect.csv"
    rq4_bnd_tbl = pd.read_csv(rq4_bnd_path).to_markdown(index=False) if rq4_bnd_path.is_file() else "_Boundary effect table not yet generated._"
    rq4_grp_s = rq4_sum.get("Date_GroupKFold_OOS")
    rq4_1d_oos = rq4_df[(rq4_df["horizon"] == 1) & (rq4_df["protocol"] == "Random_5Fold_Matched_OOS")]
    rq4_1d_cln = rq4_df[(rq4_df["horizon"] == 1) & (rq4_df["protocol"] == "Purged_Embargo_WF")]
    rq4_1d_ic_oos_range = f"{rq4_1d_oos['cs_ic'].min():.4f}–{rq4_1d_oos['cs_ic'].max():.4f}"
    rq4_1d_ic_cln_range = f"{rq4_1d_cln['cs_ic'].min():.4f}–{rq4_1d_cln['cs_ic'].max():.4f}"

    rq4_r_full = rq4_sum["Random_5Fold_CV"]
    rq4_r_oos = rq4_sum["Random_5Fold_Matched_OOS"]
    rq4_sl_s = rq4_sum["Unpurged_WF_ScalerLeak"]
    rq4_pp_s = rq4_sum["Unpurged_WF_CleanScaler"]

    fdr_by_h = v2_sum["ic_pass_bh_by_h"]
    fdr_h_str = ", ".join(f"`{k}d: {v}`" for k, v in sorted(fdr_by_h.items(), key=lambda kv: int(kv[0])))
    fdr_zf_by_h = v2_sum.get("ic_pass_bh_zf_by_h", {})
    fdr_zf_h_str = ", ".join(f"`{k}d: {v}`" for k, v in sorted(fdr_zf_by_h.items(), key=lambda kv: int(kv[0])))
    top1 = v2_ic[v2_ic["horizon"] == 1].sort_values("cs_ic_all", ascending=False).iloc[0]
    xgb1 = v2_ic[(v2_ic["horizon"] == 1) & (v2_ic["model"] == "XGB_Rank_CS")].iloc[0]
    best_sa = sa28[sa28["strategy"] == "10d_LSTM_Huber_CS_Top5Tr20"].iloc[0]
    rf10_sa = sa28[sa28["strategy"] == "10d_RF_Raw_Top5Tr20"].iloc[0]
    vt10_sa = sa28[sa28["strategy"] == "10d_LSTM_Huber_CS_VolTg6"].iloc[0]
    b36_sa = sa28[sa28["strategy"] == "20d_XGB_Cls_Base36_Top5Tr20"].iloc[0]
    max_ew_t = float(sa28["alpha_vs_ew_nw_t"].dropna().max())
    max_st_t = float(sa28["style_alpha_nw_t"].dropna().max())
    dyn_lo = float(v2_sum["dynamic_add_lo_pp"])
    dyn_hi = float(v2_sum["dynamic_add_hi_pp"])
    min_gap_str = ", ".join(f"`{k}d: {v}`" for k, v in sorted(v2_sum["min_gap_by_horizon"].items(), key=lambda kv: int(kv[0])))
    r1d_10d = float(v2_hrk[v2_hrk["comparison"] == "Spearman_1d_vs_10d"]["stat"].iloc[0])
    r5d_10d = float(v2_hrk[v2_hrk["comparison"] == "Spearman_5d_vs_10d"]["stat"].iloc[0])
    r5d_20d = float(v2_hrk[v2_hrk["comparison"] == "Spearman_5d_vs_20d"]["stat"].iloc[0])
    gen_date = pd.Timestamp.now().strftime("%Y-%m-%d")

    # Dynamically compute EW-15 constituent PR/TR outliers (2020-01-01 to 2025-06-26)
    raw_ohlcv_path = PROJECT_ROOT / "data/processed/all_stocks_ohlcv.csv"
    ew_outlier_str = ""
    if raw_ohlcv_path.is_file():
        ro = pd.read_csv(raw_ohlcv_path, parse_dates=["Date"])
        ro_s = ro[(ro["Ticker"] != "^NSEI") & (ro["Date"] >= "2020-01-01") & (ro["Date"] <= "2025-06-26")]
        o_rows = []
        for tkr, g in ro_s.groupby("Ticker"):
            g = g.sort_values("Date")
            if len(g) < 2:
                continue
            yrs_t = (len(g) - 1) / 252.0
            pr_t = ((g["Close"].iloc[-1] / g["Close"].iloc[0]) ** (1.0 / yrs_t) - 1.0) * 100.0
            tr_t = ((g["Adj Close"].iloc[-1] / g["Adj Close"].iloc[0]) ** (1.0 / yrs_t) - 1.0) * 100.0
            o_rows.append((tkr, pr_t, tr_t, tr_t - pr_t))
        if o_rows:
            top_pr = max(o_rows, key=lambda x: x[1])
            bot_pr = min(o_rows, key=lambda x: x[1])
            top_div = max(o_rows, key=lambda x: x[3])
            ew_outlier_str = (
                f"Constituent dispersion (`2020–2025 H1`): highest PR `{top_pr[0]}` **`{top_pr[1]:+.2f}%`** vs "
                f"lowest PR `{bot_pr[0]}` **`{bot_pr[1]:+.2f}%`**; largest dividend gap `{top_div[0]}` **`+{top_div[3]:.2f} pp`** "
                f"(`TR {top_div[2]:.2f}%` vs `PR {top_div[1]:.2f}%`)."
            )

    # Dynamic split_6_final row-count reconciliation
    reg_info_path = PROJECT_ROOT / "data/processed/regime_info.json"
    s6_raw_rows = json.loads(reg_info_path.read_text(encoding="utf-8"))[-1]["test_total"] if reg_info_path.is_file() else 1830
    val_ss_path = PROJECT_ROOT / "data/processed/validation_split_summary.csv"
    s6_eval_rows = int(pd.read_csv(val_ss_path).query("split == 'split_6_final' and horizon == 1")["test_rows"].iloc[0]) if val_ss_path.is_file() else 1815

    # Dynamic Track B max/min continuous net drawdown summary
    bt_m_dd = summary_df["Net DD (cont)"].dropna().astype(str).tolist() if "Net DD (cont)" in summary_df.columns else []
    bt_dd_vals = [float(s.replace("%", "")) for s in bt_m_dd if s not in ("—", "")]
    bt_dd_range_str = f"{min(bt_dd_vals):.2f}% to {max(bt_dd_vals):.2f}%" if bt_dd_vals else "—"

    # Dynamic fixed-tree ablation 1d CSDir note
    abl_1d_cs_str = ""
    if not abl_df.empty:
        r_ac = abl_df[(abl_df["horizon"] == 1) & (abl_df["target"] == "CSDir")]
        if not r_ac.empty:
            ra = r_ac.iloc[0]
            q8_txt = f", `BH q_8 = {ra['diff_bh_q_8']:.4f}`" if "diff_bh_q_8" in abl_df.columns else ""
            abl_1d_cs_str = (
                f"`1d CSDir` improves nominally (`{ra['ic_base35']:+.4f}` → `{ra['ic_full75']:+.4f}`, "
                f"`Δ = {ra['diff_75_minus_35']:+.4f}`, `NW t = {ra['diff_nw_t']:+.2f}`, `p = {ra['diff_nw_p']:.4f}`{q8_txt}), "
                f"which is **nominal/exploratory and does NOT survive multiplicity correction across the 8 tests**."
            )

    # Dynamic 6-protocol RQ4 summary pieces
    rq4_grp_bullet = ""
    if rq4_grp_s is not None:
        rq4_grp_bullet = (
            f"- **`Date_GroupKFold_OOS − Clean` (shuffled date-grouped 5-fold CV on 2020–2025 H1, blocking same-date cross-stock `mkt_*` leakage)**: "
            f"AUC mean **`{rq4_grp_s['auc_diff_mean']:+.4f}`** (range `[{rq4_grp_s['auc_diff_min']:+.4f}, {rq4_grp_s['auc_diff_max']:+.4f}]`); "
            f"CS-IC mean **`{rq4_grp_s['ic_diff_mean']:+.4f}`** (range `[{rq4_grp_s['ic_diff_min']:+.4f}, {rq4_grp_s['ic_diff_max']:+.4f}]`).\n"
        )
    b36_flag_txt = f"†({int(b36_sa['n_const_days'])})" if "n_const_days" in b36_sa and pd.notna(b36_sa["n_const_days"]) and int(b36_sa["n_const_days"]) > 0 else ""

    report = f"""# Horizon- and Regime-Specific ML for Stock Return Prediction (NSE)
## Audited Research Report

**Market**: National Stock Exchange of India (NSE) — 15 Large-Cap Equities + `^NSEI` (Nifty 50 Price-Return Index)  
**Period**: 2015-01-01 to 2025-06-27 (OOS evaluation: 2020-01-01 to 2025-06-26)  
**Report Generated**: {gen_date} *(100% programmatically from verified CSV/JSON outputs — zero hardcoded headline stats)*  
**Cost Basis**: Zero-brokerage NSE equity delivery **23 bps statutory RT** (0.10% STT on *both* buy and sell legs + 0.015% stamp duty buy + 0.00297% Oct-2024 exchange + 0.0001% SEBI + 0.0001% IPFT + 18% GST = ~22.25 bps rounded conservatively to 23 bps) + **5 bps slippage = 28 bps effective RT** (sensitivity: 0–50 bps; futures-proxy L/S: 10 bps RT). *Disclosure*: Oct-2024 statutory rates are applied retroactively to 2020–2024. Zerodha CDSL DP charge (`INR 13.50 + 18% GST = INR 15.93`/scrip/sell-day) noted as a small-account drag.  
**Turnover Convention**: Standard **one-way turnover** (`0.5 × Σ|w_t − w_{{t−1}}|`). Two-way gross traded notional is `2×` one-way. Cost = `one_way_turn × RT_bps = two_way_turn × RT_bps / 2`.  
**Excess-Return Risk-Free Rate**: `rf = 6.0%` annualized (constant approximate Indian T-bill/overnight cash proxy, not historical time-varying RBI T-bill yields)  

---

## 1. Executive Summary & Honest Publication Verdict

This report separates two distinct experimental tracks to preserve full provenance and prevent mixing legacy and upgraded results:

1. **Track B (Unpurged Legacy 44-Feature Baseline, `artifacts/kaggle/`)**: Original 5-model suite (`Naive`, `LogReg`, `RF`, `XGB`, `LSTM`) evaluated at `1d`/`5d` horizons. **Disclosure**: saved Kaggle artifacts used **zero purge and zero embargo** (`split_1` `train_rows = {v2_sum['legacy_split1_train_rows']:,}` for both `1d` and `5d`); current patched `notebooks/01–03` cannot reproduce those legacy CSVs verbatim. Re-evaluated locally with full non-overlapping 5d windows (dropping trailing NaN & incomplete stub windows and phantom missing-return dates), exact `28 bps` RT costs, `Net Sh0`/`Net Sh6`/`Net DD (avg)`/`Net DD (cont)` reporting (continuous net drawdowns: `{bt_dd_range_str}`), and proper probabilistic calibration metrics (`Brier`, `LogLoss`, `Brier_Skill`, 10-bin `ECE`, plus pooled sample-weighted `regression_metrics_pooled.csv`).
2. **Track A (Upgraded v2 75-Feature Cross-Sectional Suite, `artifacts/upgraded_models/`)**: Adjusted, scale-invariant 75-feature pipeline across 4 horizons (`1d`, `5d`, `10d`, `20d`) with strict `h + 1` unique-date label purging + 5-day embargo (**{v2_sum['val_audits_passed']}/{v2_sum['val_audits_total']} audits PASSED**), NB05 re-run locally from patched `src/train_upgraded_models.py` (`{v2_sum['nb05_source']}` — zero `inner_va`/test scaler leak, causal per-date `y_pred_dir`), 3-way exact key alignment (**{v2_sum['key_intersection_count']:,} / {v2_sum['nb05_key_count']:,} keys** across NB04/05/06; **0 NaN/Inf/duplicates**), Newey–West HAC inference, BH-FDR correction across **{v2_sum['n_ic_tests']} base model × horizon tests** (plus zero-fill collapse sensitivity), collapse-free fixed-tree `75 vs 35` XGB feature ablation (3 seeds + 8-test BH-FDR), tie-fair portfolio execution, dividend-vs-price benchmark decomposition, internal style-factor proxy regressions, multi-pool DSR (full NB05 grid, full 3-grid search space `N={v2_sum['n_all_grids_28bps']}`, `Top5Tr20`-only, unified `24×4`, and NW-consistent), `2025-03-18` stale-bar sensitivity, statistical power analysis, moving-block bootstrap joint Wald regime tests, and a decoupled **6-protocol** RQ4 leakage ablation (incl. `Date_GroupKFold_OOS` and boundary-vs-interior test).

**Bottom Line:** Short-horizon **1-day** cross-sectional predictability survives Newey–West HAC and BH-FDR correction (**{v2_sum['ic_pass_bh_q05']}/{v2_sum['n_ic_tests']}** tests pass `q < 0.05`: {fdr_h_str}; zero-fill collapse sensitivity: **{v2_sum['ic_pass_bh_q05_zf']}/{v2_sum['n_ic_tests']}**: {fdr_zf_h_str}; top `1d` model **`{top1['model']}`** = `{top1['cs_ic_all']:+.4f}`, `NW t = {top1['nw_t']:+.2f}`, `q = {top1['bh_q_96']:.2e}`; `XGB_Rank_CS` = `{xgb1['cs_ic_all']:+.4f}`, `NW t = {xgb1['nw_t']:+.2f}`). Note that `XGB_Cls_Raw` (`5d`/`10d`/`20d`) and `XGB_Cls_Base36` exhibit constant cross-section early-stopping days (marked `†` in Sections 7–8; full counts in `results/tables/v2_collapse_diagnostics.csv`), and fixed-tree `75 vs 35` ablation gains are nominal/exploratory (do **not** survive 8-test BH-FDR). **Zero** trading strategies achieve statistically significant post-cost alpha over date-matched `EW-15 (TR)` at `28 bps` RT (best `NW t = {max_ew_t:+.2f}`, `style_α NW t ≤ {max_st_t:+.2f}`, `DSR ≤ {v2_sum['max_dsr_full_N24']:.3f}` at `N=24`, **`≤ {v2_sum['max_dsr_full_Npool']:.3f}`** at `N={v2_sum['dsr_full_pool_n']}` NB05 grid, **`≤ {v2_sum['max_dsr_full_Nall']:.3f}`** at `N={v2_sum['n_all_grids_28bps']}` across all 3 grids at 28 bps / 0% cash, **`≤ {v2_sum['max_dsr_t20_N24']:.3f}`** tie-fair `Top5Tr20`, **`≤ {v2_sum['max_dsr_t20_nw_consistent_N24']:.3f}`** NW-consistent `Top5Tr20`, and `≤ {v2_sum['max_dsr_uni96_N24']:.3f}` unified `24×4`).

---

## 2. Data Audit, Stale-Bar Sensitivity & Benchmark Decomposition

- **Dataset**: `{v2_sum['n_total_rows']:,} × 114` (`{v2_sum['n_stock_rows']:,}` stock rows across 15 NSE large-caps + `{v2_sum['n_nsei_rows']:,}` `^NSEI` rows; `{v2_sum['n_dates_total']:,}` trading dates).
- **Known Data Anomalies**: `{v2_sum['nsei_missing_dates_count']}` dates absent from `^NSEI` (`max |Close − Adj Close| = {v2_sum['nsei_max_adj_close_diff']:.4f}`) and `{v2_sum['zero_vol_stock_rows']}` zero-volume stock rows (`MARUTI.NS` `2015-08-12` + a **Yahoo Finance stale-bar glitch on `2025-03-18`** affecting 14/15 tickers except `ITC.NS`), creating all `{v2_sum['oos_nan_feature_cells']:,}` OOS NaN feature cells (`{v2_sum['oos_nan_rows']}` rows, `{v2_sum['oos_nan_dates_count']}` dates: `{v2_sum['oos_nan_date_min']}` to `{v2_sum['oos_nan_date_max']}`). Excluding those `{v2_sum['oos_nan_dates_count']}` trading days changes pooled CS-IC by at most **`{v2_sum['stale_bar_max_abs_delta_ic']:.5f}`** (`{v2_sum['stale_bar_worst_horizon']}d {v2_sum['stale_bar_worst_model']}`; `results/tables/v2_stale_bar_sensitivity.csv`).
- **PR vs TR Benchmark Decomposition (`2020-01-01` to `2025-06-26`, `n = {v2_pwr['n_oos_days']:,}` days = `{v2_pwr['n_oos_years']:.2f}` yrs)**:
  - `^NSEI Nifty 50` (**Price Return**, Yahoo `Adj Close == Close`, ex-dividends): **{v2_sum['nsei_cagr_pct']:.2f}%** CAGR | Sharpe(rf=0) `{v2_sum['nsei_sharpe_rf0']:.2f}` | Sharpe(rf=6%) `{v2_sum['nsei_sharpe_rf6']:.2f}` | Max DD `{v2_sum['nsei_max_dd_pct']:.2f}%`
  - `EW-15 Close` (**Price Return**, ex-dividends — apples-to-apples vs `^NSEI`): **{v2_sum['ew15_pr_cagr_pct']:.2f}%** CAGR | Sharpe(rf=0) `{v2_sum['ew15_pr_sharpe_rf0']:.2f}` | Sharpe(rf=6%) `{v2_sum['ew15_pr_sharpe_rf6']:.2f}` | Max DD `{v2_sum['ew15_pr_max_dd_pct']:.2f}%`
  - `EW-15 Adj Close` (**Total Return**, incl. reinvested dividends): **{v2_sum['ew15_cagr_pct']:.2f}%** CAGR | Sharpe(rf=0) `{v2_sum['ew15_sharpe_rf0']:.2f}` | Sharpe(rf=6%) `{v2_sum['ew15_sharpe_rf6']:.2f}` | Max DD `{v2_sum['ew15_max_dd_pct']:.2f}%`
  - `EW-15 + VolTg` (**TR, 0 bps, 6% cash**, causal vol-target control): **{v2_sum['ew15_vt6_cagr_pct']:.2f}%** CAGR | Sharpe(rf=0) `{v2_sum['ew15_vt6_sharpe_rf0']:.2f}` | Sharpe(rf=6%) `{v2_sum['ew15_vt6_sharpe_rf6']:.2f}` | Max DD `{v2_sum['ew15_vt6_max_dd_pct']:.2f}%`
  - **Exact Decomposition of `+{v2_sum['total_ew_vs_nsei_gap_pp']:.2f} pp/yr` Total Gap**: **`+{v2_sum['dividend_gap_pp']:.2f} pp/yr` dividends** (~{100.0*v2_sum['dividend_gap_pp']/v2_sum['total_ew_vs_nsei_gap_pp']:.0f}%) + **`+{v2_sum['price_surv_ew_gap_pp']:.2f} pp/yr` pure price survivorship/concentration/equal-weight**.
  - {ew_outlier_str}
- **Statistical Power (`80%` power, `α = 0.05` two-sided; ref `{v2_pwr['ref_strategy']}`, `n = {v2_pwr['ref_strategy_n_days']:,}` days = `{v2_pwr['ref_strategy_n_years']:.2f}` yrs vs `1d` OOS `{v2_pwr['n_oos_days']:,}` days = `{v2_pwr['n_oos_years']:.2f}` yrs)**: Annualized tracking error `{v2_pwr['ref_strategy_te_ann_pct']:.2f}%` → SE(α) = **`{v2_pwr['se_ann_alpha_pp']:.2f} pp/yr`**, MDE(α) = **`{v2_pwr['mde_ann_alpha_80pct_pp']:.2f} pp/yr`** (`{v2_pwr['years_for_80pct_power_at_3pp_alpha']:.1f}` OOS years needed to detect a `3 pp/yr` alpha).

---

## 3. Validation Protocol & Reproducibility Patches

| Split | Train Window | Test Period | Stock Low/Med/High % | Mkt Low/Med/High % |
|-------|--------------|-------------|----------------------|--------------------|
| `split_1` | 2015–2019 | 2020 | {v2_conf.iloc[0]['low_pct']:.1f}/{v2_conf.iloc[0]['med_pct']:.1f}/{v2_conf.iloc[0]['high_pct']:.1f}% | {v2_conf.iloc[0]['mkt_low_pct']:.1f}/{v2_conf.iloc[0]['mkt_med_pct']:.1f}/{v2_conf.iloc[0]['mkt_high_pct']:.1f}% |
| `split_2` | 2015–2020 | 2021 | {v2_conf.iloc[1]['low_pct']:.1f}/{v2_conf.iloc[1]['med_pct']:.1f}/{v2_conf.iloc[1]['high_pct']:.1f}% | {v2_conf.iloc[1]['mkt_low_pct']:.1f}/{v2_conf.iloc[1]['mkt_med_pct']:.1f}/{v2_conf.iloc[1]['mkt_high_pct']:.1f}% |
| `split_3` | 2015–2021 | 2022 | {v2_conf.iloc[2]['low_pct']:.1f}/{v2_conf.iloc[2]['med_pct']:.1f}/{v2_conf.iloc[2]['high_pct']:.1f}% | {v2_conf.iloc[2]['mkt_low_pct']:.1f}/{v2_conf.iloc[2]['mkt_med_pct']:.1f}/{v2_conf.iloc[2]['mkt_high_pct']:.1f}% |
| `split_4` | 2015–2022 | 2023 | {v2_conf.iloc[3]['low_pct']:.1f}/{v2_conf.iloc[3]['med_pct']:.1f}/{v2_conf.iloc[3]['high_pct']:.1f}% | {v2_conf.iloc[3]['mkt_low_pct']:.1f}/{v2_conf.iloc[3]['mkt_med_pct']:.1f}/{v2_conf.iloc[3]['mkt_high_pct']:.1f}% |
| `split_5` | 2015–2023 | 2024 | {v2_conf.iloc[4]['low_pct']:.1f}/{v2_conf.iloc[4]['med_pct']:.1f}/{v2_conf.iloc[4]['high_pct']:.1f}% | {v2_conf.iloc[4]['mkt_low_pct']:.1f}/{v2_conf.iloc[4]['mkt_med_pct']:.1f}/{v2_conf.iloc[4]['mkt_high_pct']:.1f}% |
| `split_6_final` | 2015–2024 | 2025 H1 | {v2_conf.iloc[5]['low_pct']:.1f}/{v2_conf.iloc[5]['med_pct']:.1f}/{v2_conf.iloc[5]['high_pct']:.1f}% | {v2_conf.iloc[5]['mkt_low_pct']:.1f}/{v2_conf.iloc[5]['mkt_med_pct']:.1f}/{v2_conf.iloc[5]['mkt_high_pct']:.1f}% |

- **Purge & Embargo (Track A)**: `h + 1` unique trading dates purged + 5 trading-day embargo (`min gap_trading_days =` {min_gap_str}). Track B legacy Kaggle archives (`artifacts/kaggle/`) used **zero purge/embargo** (`split_1` `train_rows = {v2_sum['legacy_split1_train_rows']:,}`).
- **Row-Count Reconciliation (`split_6_final`)**: `reports/market_regime_report.md` reports **`{s6_raw_rows:,}`** raw rows (`122` dates through `2025-06-27`), whereas evaluation tables (`validation_split_summary.csv`, `v2_regime_year_confounding.csv`) drop `2025-06-27` (`fwd_return_1d = NaN`), leaving **`{s6_eval_rows:,}`** rows (`121` dates through `2025-06-26`).
- **Cross-Stock Regime Beta Bias**: Track B's pooled stock `realized_vol` thresholds systematically label high-beta tickers as `High` vol (`BAJFINANCE.NS 56.7%` vs `HINDUNILVR.NS 17.4%` in `2020–2024` under `split_1` thresholds; see `reports/market_regime_report.md`). Track A (`v2_regime_analysis.csv`, `v2_fig7`) uses date-level `mkt_vol_20d -> mkt_regime`.
- **Validation Imputation & Post-Audit Notebook Patches**: `src/walk_forward_validation.py` and `src/train_upgraded_models.py` impute `NaN`/`Inf` with training-fold medians (`train_medians`). Post-audit (`2026-12-20`), `notebooks/04_upgraded_lstm_gru_kaggle.ipynb` was patched to use `inner_tr` median imputation + `rv_med_tr` fallback, `notebooks/05_upgraded_tabular_kaggle.ipynb` corrected stale `36`-feature wording → **`35`**, and `notebooks/06_ann_deep_ensemble_kaggle.ipynb` replaced alphabetical double-`argsort` Spearman ranking with `scipy.stats.rankdata(..., method='average')`. **Saved `artifacts/upgraded_models/notebook-4/` and `notebook-6/` CSVs predate those patches.**
- **Config Sync & Experiment Logging**: `configs/models.yaml` splits `fixed_xgb_ablation` (`subsample=0.75, colsample_bytree=0.7, reg_alpha=0.5, reg_lambda=5.0`) vs `fixed_xgb_shap` (`subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=5.0`) to match executed code verbatim; `data/configs/*.yaml` is synced identically. Pipeline runs emit metadata manifests under `results/experiment_log/`.
- **Tie-Fair Everywhere**: Alphabetical `method="first"` eliminated in `strategy_optimizer.py`, `cross_family_ensemble.py`, `mega_ensemble_stacking.py`, and patched `notebooks/06_ann_deep_ensemble_kaggle.ipynb`. *(Provenance note: Kaggle's exported `artifacts/upgraded_models/notebook-6/__notebook_source__.ipynb` is plain Python text, left untouched as read-only archive; final evaluation tables recompute everything tie-fairly from `predictions_all_splits.csv`.)*

---

## 4. Track B: Predictive Performance & Calibration (Unpurged Legacy 44-Feat Baseline)

### 1-day Horizon

{h1_tbl}

### 5-day Horizon

{h5_tbl}

### Probabilistic Calibration (Replacing Legacy Return-Scale Proxy Metrics)

> Legacy `MAE`/`MSE`/`RMSE`/`MAPE`/`R2` computed on `y_prob - 0.5` vs continuous returns are retained in `results/tables/regression_metrics.csv` as deprecated proxies only; classifiers should be judged on **proper scoring rules** (`Brier`, `Brier_Skill`, `LogLoss`, `LogLoss_Skill`, and 10-bin `ECE`). Sample-weighted pooled calibration across all 6 splits is saved separately in `results/tables/regression_metrics_pooled.csv`. Note that **`Naive` emits hard `0/1` probabilities**, producing `1e-15` clipping artifacts in `LogLoss` (~17–19) that should not be compared directly to soft probabilistic classifiers.

{cal_tbl}

---

## 5. Track B: Trading Performance & Cost Sensitivity (28 bps Effective RT)

Re-evaluated on legacy `artifacts/kaggle/` predictions with full non-overlapping 5d windows (dropping trailing all-NaN & `<5`-day stub windows and missing-return dates such as `2025-06-27`), exact **one-way turnover** convention, `prev_weights = 0` reset at each split boundary, and **28 bps RT** (`23 bps` statutory + `5 bps` slippage). Mean `BuyAndHold` CAGR across 6 splits: **{bh_mean_cagr:.2f}%**.

> **Drawdown & Sharpe Columns**: `Gross DD (avg)` and `Net DD (avg)` average per-split max drawdowns (smaller because each split resets equity annually), whereas **`Net DD (cont)`** compounds daily net returns continuously across `2020–2025 H1` (`{bt_dd_range_str}` across Track B models, capturing the 2020 COVID-19 crash). `Net Sh0` uses `rf = 0%`; **`Net Sh6`** uses `rf = 6%`.

### Transaction Cost Sweep (Mean Net CAGR across 6 Splits)

{cs_show}

### Track B Ranking Stability & Regime-Conditional Routing

- **Model Accuracy Ranking Stability (Kendall's W, 6 splits)**: `1d W = {rk1['kendalls_W']:.4f} (p = {rk1['p_value']:.4f})`, `5d W = {rk5['kendalls_W']:.4f} (p = {rk5['p_value']:.4f})` (weak agreement).
- **Date-Level Modal Regime Routing (28 bps RT, splits 2–6)**: mean conditional CAGR **`{rc_mean:.2f}%`** vs global XGB **`{rc_xgb:.2f}%`** (`{rob_sum['cond_vs_xgb_mean']*100:+.2f} pp`) vs global Naive **`{rc_naive:.2f}%`** (`{rob_sum['cond_vs_naive_mean']*100:+.2f} pp`). *(Caveat: `regime_conditional.csv` excludes `LSTM` and selects per-regime models using validation accuracy rather than net Sharpe/CAGR.)*

---

## 6. Reproducible Feature Importance (SHAP, 75 Features, Fixed 150 Trees)

Computed via `TreeExplainer` on the **exact 75-feature `feature_list.txt`** using train-median imputation, strict `h + 1 + 5` purging, `configs/models.yaml -> fixed_xgb_shap` hyperparameters (`n_estimators = 150, max_depth = 3, lr = 0.03, subsample = 0.8, colsample_bytree = 0.8, reg_alpha = 0.1, reg_lambda = 5.0, min_child_weight = 80`), and **tie-corrected average-rank Kendall's `W`** (`results/tables/explainability_summary.json`). Fixed 150-tree conservative XGBoost prevents early-stopping split collapse (early-stopped comparison saved in `shap_diagnostics.csv`: max 5d split mass share dropped from **{shap_sum['es_max_split_mass_share_5d']*100:.1f}%** under early stopping to **{shap_sum['fx150_max_split_mass_share_5d']*100:.1f}%** under fixed 150 trees). Cross-regime Spearman correlations below are **row-count (`n`)-weighted** across splits (`regime_spearman_weighting = {shap_sum.get('regime_spearman_weighting', 'row_count_n_weighted')}`).

### A. Raw Direction Target (`fwd_label_{{h}}d`) — Top 5 Features

**1-day Horizon**

{sh1_tbl}

**5-day Horizon**

{sh5_tbl}

- **Cross-Split Stability (Raw-Dir Fixed-150, tie-corr `W`, 6 splits)**: `1d W = {shap_sum['kendalls_W_1d']:.4f}` (`r = {shap_sum['stability_spearman_1d']:.4f}`), `5d W = {shap_sum['kendalls_W_5d']:.4f}` (`r = {shap_sum['stability_spearman_5d']:.4f}`), `10d W = {shap_sum['kendalls_W_10d']:.4f}`, `20d W = {shap_sum['kendalls_W_20d']:.4f}`.
- **Early-Stopped Diagnostic (tie-corr `W`, 6 splits)**: `1d W = {shap_sum['es_kendalls_W_1d']:.4f}` (`r = {shap_sum['es_stability_spearman_1d']:.4f}`), `5d W = {shap_sum['es_kendalls_W_5d']:.4f}` (`r = {shap_sum['es_stability_spearman_5d']:.4f}`), `10d W = {shap_sum['es_kendalls_W_10d']:.4f}`, `20d W = {shap_sum['es_kendalls_W_20d']:.4f}`.
- **Cross-Regime Spearman Correlation (Raw-Dir Fixed-150, `n`-weighted)**: `1d` ({sh_reg_1d_str}) · `5d` ({sh_reg_5d_str}).

### B. Cross-Sectional Excess Target (`fwd_cs_label_{{h}}d`) — Top 5 Features

> Because raw direction (`> 0%`) is dominated by market-wide drift, raw-dir SHAP naturally ranks market-level `mkt_*` features highest. Computing SHAP on the **cross-sectional excess target (`> cross-sectional mean`)** isolates stock-selection drivers (`results/tables/feature_rankings_cs.csv`, `shap_stability_cs.csv`).

**1-day Horizon (CS Excess)**

{sh1_cs_tbl}

**5-day Horizon (CS Excess)**

{sh5_cs_tbl}

- **Cross-Split Stability (CS-Excess Fixed-150, tie-corr `W`, 6 splits)**: `1d W = {shap_sum.get('cs_kendalls_W_1d', 0):.4f}` (`r = {shap_sum.get('cs_stability_spearman_1d', 0):.4f}`), `5d W = {shap_sum.get('cs_kendalls_W_5d', 0):.4f}` (`r = {shap_sum.get('cs_stability_spearman_5d', 0):.4f}`), `10d W = {shap_sum.get('cs_kendalls_W_10d', 0):.4f}`, `20d W = {shap_sum.get('cs_kendalls_W_20d', 0):.4f}`.
- **Cross-Regime Spearman Correlation (CS-Excess Fixed-150, `n`-weighted)**: `1d` ({cs_reg_1d_str}) · `5d` ({cs_reg_5d_str}).

---

## 7. Track A (v2): Cross-Sectional Predictive Evaluation (24 Base Models, 96 Tests)

Using **Newey–West HAC** standard errors (`nw_lag = {{1: 7, 5: 7, 10: 12, 20: 22}}`) and **Benjamini–Hochberg FDR** across all `{v2_sum['n_ic_tests']}` base `model × horizon` tests:
- Pass `nw_p < 0.05`: **{v2_sum['ic_pass_nw_p05']}/{v2_sum['n_ic_tests']}**
- Pass **BH-FDR `q < 0.05`**: **{v2_sum['ic_pass_bh_q05']}/{v2_sum['n_ic_tests']}** ({fdr_h_str})
- Pass **BH-FDR `q < 0.05` (zero-filled constant days)**: **{v2_sum['ic_pass_bh_q05_zf']}/{v2_sum['n_ic_tests']}** ({fdr_zf_h_str})
- Pass **Bonferroni `p < 0.05/96`**: **{v2_sum['ic_pass_bonf_05']}/{v2_sum['n_ic_tests']}**

### Top 5 Base Models per Horizon (`results/tables/v2_ic_stats_hac_fdr.csv`)

*(† denotes partial early-stop collapse with constant cross-section days; exact count shown in parentheses.)*

{v2_ic_top_tbl}

### Early-Stop Collapse Diagnostics (`results/tables/v2_collapse_diagnostics.csv`)

{coll_tbl}

### Paired Newey–West HAC Difference Tests (`results/tables/v2_paired_tests.csv`)

{pair_tbl}

### Collapse-Free Fixed-Tree XGB Feature Ablation (`75 vs 35`, 3 Seeds, `results/tables/v2_xgb_feature_ablation_fixed.csv`)

> Eliminates early-stopping collapse (`configs/models.yaml -> fixed_xgb_ablation`: `n_estimators = 150, max_depth = 3, lr = 0.03, subsample = 0.75, colsample_bytree = 0.7, min_child_weight = 80, reg_alpha = 0.5, reg_lambda = 5.0`, averaged across seeds `[42, 101, 202]`). {abl_1d_cs_str}

{abl_tbl}

---

## 8. Track A (v2): Post-Cost Trading Audit (28 bps RT, One-Way Turnover, Dynamic Multi-Pool DSR)

Evaluated with tie-fair top-5 allocation, **one-way turnover** (`0.5 × Σ|w_t − w_{{t−1}}|`; `CoreTilt_Tr20` range: `{v2_sum['coretilt_turn_min_x_yr']:.2f}–{v2_sum['coretilt_turn_max_x_yr']:.2f}×/yr`, median `{v2_sum['coretilt_turn_med_x_yr']:.2f}×/yr`), date-matched `EW-15 (TR)` benchmarks, `EW-15 (PR)` vs `^NSEI (PR)` decomposition, open-to-open (`t+1` open → `t+2` open) execution check (`max |O2O − C2C| = {v2_sum['max_o2o_diff_pp']:.2f} pp`), static average-weight hindsight test (`dynamic_add_pp = {dyn_lo:+.2f}` to `{dyn_hi:+.2f} pp`), internal 5-factor style regression, and dynamic DSR across **multiple pools** (zero hardcoding):
- Full NB05 28 bps grid (`n = {v2_sum['dsr_full_pool_n']}`, `std_ann = {v2_sum['dsr_ir_std_ann']:.3f}`, `E[max IR|24] = {v2_sum['dsr_expected_max_ir_24']:.3f}`, `E[max IR|{v2_sum['dsr_full_pool_n']}] = {v2_sum['dsr_expected_max_ir_pool']:.3f}`) → **`DSR ≤ {v2_sum['max_dsr_full_N24']:.3f}`** (`≤ {v2_sum['max_dsr_full_Npool']:.3f}` at `N={v2_sum['dsr_full_pool_n']}`, `≤ {v2_sum['max_dsr_full_N124']:.3f}` at `N=124`)
- Full 3-grid search space (`{v2_sum['n_all_grids_28bps']}` unique `(h, model, rule)` at `28 bps / 0% cash`; `{v2_sum['n_total_grid_configs']:,}` total `(h, model, rule, rt_bps, cash_pct)` rows) → **`DSR ≤ {v2_sum['max_dsr_full_Nall']:.3f}`** at `N={v2_sum['n_all_grids_28bps']}`
- Tie-fair `Top5Tr20`-only subset (`n = {v2_sum['dsr_t20_pool_n']}`, `std_ann = {v2_sum['dsr_t20_ir_std_ann']:.3f}`, `E[max IR|24] = {v2_sum['dsr_t20_expected_max_ir_24']:.3f}`) → **`DSR ≤ {v2_sum['max_dsr_t20_N24']:.3f}`** (`{v2_sum['max_dsr_t20_Npool']:.3f}` at `N={v2_sum['dsr_t20_pool_n']}`; `{v2_sum['max_dsr_t20_N124']:.3f}` at `N=124`)
- Unified `24×4` NB04+05+06 `Top5Tr20` pool (`n = {v2_sum['dsr_uni96_pool_n']}`, `std_ann = {v2_sum['dsr_uni96_ir_std_ann']:.3f}`, `E[max IR|24] = {v2_sum['dsr_uni96_expected_max_ir_24']:.3f}`) → **`DSR ≤ {v2_sum['max_dsr_uni96_N24']:.3f}`** (`{v2_sum['max_dsr_uni96_N96']:.3f}` at `N=96`)
- **Scale-consistent NW-HAC excess-IR DSR** (`Top5Tr20`, `N=24`, NW-adjusted pool `std_ann = {v2_sum['dsr_t20_nw_ir_std_ann']:.3f}`) → **`DSR ≤ {v2_sum['max_dsr_t20_nw_consistent_N24']:.3f}`** *(legacy mixed-scale `dsr_t20_nw_N24 ≤ {v2_sum['max_dsr_t20_nw_N24']:.3f}` retained in CSV only for continuity)*

{sa_tbl}

**Highlights:**
- Top `28 bps` net performers: **`10d LSTM_Huber_CS Top5Tr20`** (`{best_sa['cagr_pct']:.2f}%`, `Sh6 = {best_sa['sharpe_rf6']:.2f}`, `NW t = {best_sa['alpha_vs_ew_nw_t']:+.2f}`), **`10d RF_Raw Top5Tr20`** (`{rf10_sa['cagr_pct']:.2f}%`, `NW t = {rf10_sa['alpha_vs_ew_nw_t']:+.2f}`), **`20d XGB_Cls_Base36{b36_flag_txt} Top5Tr20`** (`{b36_sa['cagr_pct']:.2f}%`, `NW t = {b36_sa['alpha_vs_ew_nw_t']:+.2f}`), and **`10d LSTM_Huber_CS VolTg6`** (`{vt10_sa['cagr_pct']:.2f}%`, `DD = {vt10_sa['max_dd_pct']:.2f}%`, `style_α NW t = {vt10_sa['style_alpha_nw_t']:+.2f}` vs `EW-15 + VolTg6` benchmark `{v2_sum['ew15_vt6_cagr_pct']:.2f}%`, `DD = {v2_sum['ew15_vt6_max_dd_pct']:.2f}%`).
- **Daily turnover destruction**: `1d Ensemble_CS EW_Pos` (`{v2_sum['ens1d_ewpos_turn_x_yr']:.1f}×/yr` one-way) yields **`{v2_sum['ens1d_ewpos_cagr_pct']:.2f}%`** (`NW t = {v2_sum['ens1d_ewpos_alpha_nw_t']:+.2f}`, `DD = {v2_sum['ens1d_ewpos_max_dd_pct']:.2f}%`), whereas 20-day tranche smoothing on `1d XGB_Rank_CS Top5Tr20` (`{v2_sum['xgb1d_top5tr20_turn_x_yr']:.1f}×/yr` one-way) retains **`{v2_sum['xgb1d_top5tr20_cagr_pct']:.2f}%`**.
- **None** beat `EW-15 (TR)` significantly after NW-HAC (`max t = {max_ew_t:+.2f}`), style factors (`max t = {max_st_t:+.2f}`), or DSR (`≤ {v2_sum['max_dsr_t20_N24']:.3f}` tie-fair `Top5Tr20`; `≤ {v2_sum['max_dsr_t20_nw_consistent_N24']:.3f}` NW-consistent; `≤ {v2_sum['max_dsr_full_Nall']:.3f}` across all `{v2_sum['n_all_grids_28bps']}` 28 bps configs).

---

## 9. Regime, Horizon & Decoupled 6-Protocol RQ4 Leakage Ablation

### Volatility-Regime Distribution & Calendar-Year Confounding

{conf_tbl}

- **v2 Regime Heterogeneity (Low/Med/High vol, 60 `(horizon, model)` tests)**:
  - **Cochran `Q` (naive)**: **`{v2_sum['regime_het_p05_count']}`** pass `p < 0.05`, **`{v2_sum['regime_het_q60_count']}`** survive BH-FDR `q < 0.05` (`min q = {v2_sum['regime_het_min_q60']:.4f}`).
  - **Moving-Block Bootstrap joint Wald** (`B = 1,000`, `block_len = max(h + 2, 10)` on joint `(IC, mkt_regime)` daily sequence): **`{v2_sum['regime_mbb_wald_p05_count']}`** pass `p < 0.05`, **`{v2_sum['regime_mbb_wald_q60_count']}`** survive BH-FDR `q < 0.05` (`min q = {v2_sum['regime_mbb_wald_min_q60']:.4f}`).
  - *Caveat*: regime-filtered subsets contain non-contiguous gaps (max `n_gaps`: Low `{v2_sum['max_n_gaps_low']}`, Med `{v2_sum['max_n_gaps_med']}`, High `{v2_sum['max_n_gaps_high']}` in `v2_regime_analysis.csv`) and severe calendar-year confounding (e.g., 2020 COVID vs 2023 calm).

### v2 Causal Regime-Conditional Routing (`28 bps` RT, splits 2–6)

Evaluated for both the original **`post_hoc_6`** family winners and the pre-specified **`prespec_all_22_ml`** pool (all 22 ML models, excluding `Reversal2d`/`Mom20d`):

{route_tbl}

### v2 Horizon Ranking Concordance (Unrounded ICs, All 24 vs Sensitivity Subsets)

{hrk_tbl}

- **All 24 models**: **`Kendall's W = {v2_sum['horizon_kendall_W']:.4f} (χ² = {v2_sum['horizon_kendall_chi2']:.2f}, p = {v2_sum['horizon_kendall_p']:.4f})`** (`5d vs 10d ρ = {r5d_10d:+.3f}`, `5d vs 20d ρ = {r5d_20d:+.3f}`, `1d vs 10d ρ = {r1d_10d:+.3f}`).
- **Sensitivity**: Excluding collapsed `XGB_Cls_Base36 & Raw` (`n = 22`): `W = {v2_sum['horizon_ex_coll22_kendall_W']:.4f} (p = {v2_sum['horizon_ex_coll22_kendall_p']:.4f})`. **Excluding naive baselines `Reversal2d & Mom20d` (`n = 22` ML only)**: `W = {v2_sum['horizon_ml22_kendall_W']:.4f} (p = {v2_sum['horizon_ml22_kendall_p']:.4f})` — concordance across horizons weakens once the two deterministic benchmarks are removed.

### Decoupled 6-Protocol RQ4 Leakage Ablation (ROC-AUC, 75 Features, Fixed Trees)

{rq4_tbl}

Across **all 12 `(horizon, model)` pairs** (exact unrounded stats from `results/tables/rq4_summary.json`, zero cherry-picking):
- **`Random_5Fold_CV − Clean` (full 2015–2025)**: AUC mean **`{rq4_r_full['auc_diff_mean']:+.4f}`** (range `[{rq4_r_full['auc_diff_min']:+.4f}, {rq4_r_full['auc_diff_max']:+.4f}]`); CS-IC mean **`{rq4_r_full['ic_diff_mean']:+.4f}`** (range `[{rq4_r_full['ic_diff_min']:+.4f}, {rq4_r_full['ic_diff_max']:+.4f}]`).
- **`Random_5Fold_Matched_OOS − Clean` (strictly 2020–2025 H1, removing date-range confound)**: AUC mean **`{rq4_r_oos['auc_diff_mean']:+.4f}`** (range `[{rq4_r_oos['auc_diff_min']:+.4f}, {rq4_r_oos['auc_diff_max']:+.4f}]`); CS-IC mean **`{rq4_r_oos['ic_diff_mean']:+.4f}`** (range `[{rq4_r_oos['ic_diff_min']:+.4f}, {rq4_r_oos['ic_diff_max']:+.4f}]`). *Notable mechanism*: on `1d`, row-level random CV boosts raw-direction AUC yet **collapses cross-sectional IC to `{rq4_1d_ic_oos_range}`** vs clean **`{rq4_1d_ic_cln_range}`** because same-date cross-stock `mkt_*` leakage memorizes aggregate market drift while corrupting relative stock ranking.
{rq4_grp_bullet}- **`Unpurged_WF_ScalerLeak − Clean`**: AUC mean **`{rq4_sl_s['auc_mean']:+.4f}`** (median `{rq4_sl_s['auc_median']:+.4f}`, negative in `{rq4_sl_s['auc_neg_count']}/12`, range `[{rq4_sl_s['auc_min']:+.4f}, {rq4_sl_s['auc_max']:+.4f}]`); CS-IC mean **`{rq4_sl_s['ic_mean']:+.4f}`** (negative in `{rq4_sl_s['ic_neg_count']}/12`).
- **`Unpurged_WF_CleanScaler − Clean` (pure purge/embargo)**: AUC mean **`{rq4_pp_s['auc_mean']:+.4f}`** (median `{rq4_pp_s['auc_median']:+.4f}`, negative in `{rq4_pp_s['auc_neg_count']}/12`, range `[{rq4_pp_s['auc_min']:+.4f}, {rq4_pp_s['auc_max']:+.4f}]`); CS-IC mean **`{rq4_pp_s['ic_mean']:+.4f}`** (negative in `{rq4_pp_s['ic_neg_count']}/12`).

#### Pure Purge Boundary-vs-Interior Effect (`results/tables/rq4_boundary_effect.csv`)

Evaluates `Unpurged_WF_CleanScaler − Purged_Embargo_WF` strictly on the first `h` leaked boundary test sessions (`boundary_first_h`) versus remaining non-overlapping sessions (`interior_rest`):

{rq4_bnd_tbl}

---

## 10. Revised Research Question & Hypothesis Verdicts

| RQ / H | Question | Verdict | Key Empirical Evidence |
|--------|----------|---------|------------------------|
| **RQ1 / H1** | Performance differs across regimes? | **Not Confirmed (Weak / Confounded)** | Cochran Q `p<0.05`: `{v2_sum['regime_het_p05_count']}` (`q<0.05`: **`{v2_sum['regime_het_q60_count']}`**); MBB joint Wald `p<0.05`: `{v2_sum['regime_mbb_wald_p05_count']}` (`q<0.05`: **`{v2_sum['regime_mbb_wald_q60_count']}`**); severe year confounding |
| **RQ2 / H2** | Ranking changes across horizons? | **Partially Confirmed** | All 24 `W = {v2_sum['horizon_kendall_W']:.4f} (p = {v2_sum['horizon_kendall_p']:.4f})`; ML-only 22 `W = {v2_sum['horizon_ml22_kendall_W']:.4f} (p = {v2_sum['horizon_ml22_kendall_p']:.4f})`; `1d vs 10d ρ = {r1d_10d:+.3f}` |
| **RQ3 / H3** | Regime-conditional routing beats global? | **Mixed / Inconclusive** | Neither `post_hoc_6` nor `prespec_all_22_ml` exceeds `NW t = {v2_route['alpha_nw_t'].max():+.2f}` vs `EW-15 (TR)` |
| **RQ4 / H5** | Leakage control changes estimates? | **Confirmed (Random CV Severe; Boundary Modest)** | Full Random CV `{rq4_r_full['auc_diff_min']:+.4f}` to `{rq4_r_full['auc_diff_max']:+.4f}` AUC (matched-OOS `{rq4_r_oos['auc_diff_min']:+.4f}` to `{rq4_r_oos['auc_diff_max']:+.4f}`, `1d` CS-IC collapses to `{rq4_1d_ic_oos_range}`); pure purge avg `{rq4_pp_s['auc_mean']:+.4f}` (`{rq4_pp_s['auc_neg_count']}/12` neg) |
| **RQ5 / H4** | Predictive skill ≠ trading superiority? | **Strongly Confirmed** | `1d` has `{v2_sum['ic_pass_bh_by_h'].get('1', 0)}/24` FDR ICs, yet daily `1d Ensemble_CS EW_Pos` yields `{v2_sum['ens1d_ewpos_cagr_pct']:.2f}%` (`{v2_sum['ens1d_ewpos_turn_x_yr']:.1f}×/yr` 1-way), and even `1d XGB_Rank_CS Top5Tr20` (`{v2_sum['xgb1d_top5tr20_cagr_pct']:.2f}%`, `{v2_sum['xgb1d_top5tr20_turn_x_yr']:.1f}×/yr` 1-way) trails `EW-15 TR` (`{v2_sum['ew15_cagr_pct']:.2f}%`); zero strategy passes DSR (`≤ {v2_sum['max_dsr_t20_nw_consistent_N24']:.3f}` NW-cons, `≤ {v2_sum['max_dsr_full_Nall']:.3f}` all-grid) |
| **RQ6** | Feature importance stable across splits/regimes? | **Moderately Confirmed (Fixed Trees)** | Fixed-150 75-feat SHAP (tie-corr, `n`-weighted regime): Raw-dir `1d W = {shap_sum['kendalls_W_1d']:.4f}`, `5d W = {shap_sum['kendalls_W_5d']:.4f}`; CS-excess `1d W = {shap_sum.get('cs_kendalls_W_1d', 0):.4f}`, `5d W = {shap_sum.get('cs_kendalls_W_5d', 0):.4f}` |

---

## 11. Disclosures & External Requirements Remaining for Top-Tier Journal Submission

### Methodological, Data & Artifact Disclosures (Unverified / Local Limits)
- **Retroactive Statutory Rates & Flat Risk-Free Proxy**: Oct-2024 Indian statutory equity delivery charges (`23 bps` RT) are applied retroactively to `2020–2024`, and `rf = 6.0%` annualized is a constant approximation rather than historical RBI T-bill yields.
- **No Official NSE Bhavcopy Cross-Check**: Market OHLCV and corporate-action adjustments derive solely from Yahoo Finance (`yfinance`); apart from detecting the `2025-03-18` stale-bar glitch, no official NSE bhavcopy/dividend audit has been performed.
- **Cross-Notebook Architecture Confounding**: Track A compares model families trained across three distinct notebooks (`NB04`, `NB05`, `NB06`) with differing scalers, loss functions, seeds, and frameworks; architectural rankings are therefore **not** strictly controlled single-pipeline ablations.
- **Post-Audit Notebook Patches vs Saved Archives**: `notebooks/04_upgraded_lstm_gru_kaggle.ipynb` (`inner_tr` median imputation + `rv_med_tr` fallback) and `notebooks/06_ann_deep_ensemble_kaggle.ipynb` (`scipy.stats.rankdata` Spearman fix) were patched post-audit; **saved CSVs under `artifacts/upgraded_models/notebook-4/` and `notebook-6/` predate those patches** and were not retrained locally (`tensorflow` and `catboost` are not installed in this environment).
- **Kaggle Export Format**: `artifacts/upgraded_models/notebook-6/__notebook_source__.ipynb` is plain Python text (not valid JSON) and used alphabetical `method="first"` for its unused `top5_bot5_bps` log column; left untouched as read-only provenance. Final evaluation tables recompute everything tie-fairly from `predictions_all_splits.csv`.
- **Legacy Track B Unpurged Archives**: Saved CSVs in `artifacts/kaggle/` used zero purge/embargo and cannot be reproduced verbatim by current patched `notebooks/01–03`.
- **No Blind Post-2025 H2 Holdout & No Manuscript**: All results cover `2015–2025 H1` without an untouched post-2025 H2 forward test, and no standalone LaTeX/DOCX manuscript (`paper/`) currently exists in the repository.

### External Requirements Remaining for Peer-Reviewed Submission
1. **Point-in-Time Survivorship-Free Universe & Total-Return Benchmark**: Upgrade from `N = 15` large-cap survivors to Nifty 100/200 (incl. delisted constituents) and download official Nifty 50 TRI (`^NSEI TRI`).
2. **Official NSE Bhavcopy & Historical Fee/T-Bill Series**: Cross-validate Yahoo OHLCV/corporate actions against NSE bhavcopies and substitute time-varying RBI T-bill yields and year-appropriate STT/exchange rates.
3. **External Factor Benchmarks**: Replace internal long-short proxies with the official IIMA Indian four-factor series (Agarwalla, Jacob, & Varma, 2013).
4. **Orthogonal Non-OHLCV Feeds**: Add `^INDIAVIX`, delivery %, FII/DII flows, sector indices, and global/FX cues.
5. **Unified-Framework Neural Ablation, Retrained NB04/NB06 & Untouched Post-2025 H2 Holdout**: Re-run RNN/TCN/ResMLP/Transformer/CatBoost inside one controlled framework (incl. patched `NB04`/`NB06` on GPU) and evaluate on untouched post-2025 H2+ data.
6. **Real-World Execution & Taxes**: Include flat DP charge (`INR 15.93`/scrip/sell-day), lot sizes, market impact, shorting constraints, and STCG/LTCG taxes.
7. **Manuscript Preparation**: Draft the peer-review manuscript (`paper/`) referencing the audited figures and tables directly.
"""

    out = REPORTS_DIR / "final_research_report.md"
    out.write_text(report, encoding="utf-8")
    logger.info("  Saved: %s", out)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    logger.info("=" * 60)
    logger.info("STAGE 12 — Final Tables, Figures & Research Report")
    logger.info("=" * 60)

    # Load all results
    ml_res    = load_ml_results()
    lstm_res  = load_lstm_results()
    backtest  = load_backtest()
    cost_df   = load_cost_sensitivity()
    feat_rank = load_feature_rankings()
    shap_stab = load_shap_stability()

    # Try equity curves (may not exist if backtest didn't export)
    try:
        equity_json = load_equity_curves()
    except Exception:
        equity_json = {}
        logger.warning("equity_curves.json not found -- skipping Fig 7")

    # Try regression metrics (Stage 11)
    try:
        reg_df = load_regression_metrics()
        logger.info("Regression metrics loaded: %d rows", len(reg_df))
    except Exception:
        reg_df = None
        logger.warning("regression_metrics.csv not found -- regression metrics skipped")

    # Generate all figures
    fig1_accuracy_auc(ml_res, lstm_res)
    fig2_net_cagr(backtest)
    fig3_cost_sensitivity(cost_df)
    fig_shap(feat_rank, 1, 4)
    fig_shap(feat_rank, 5, 5)
    fig6_feature_stability(shap_stab)
    if equity_json:
        fig7_equity_curves(equity_json)
    else:
        logger.info("  Fig 7 skipped (no equity_curves.json)")
    if reg_df is not None:
        fig8_regression_metrics(reg_df)
    else:
        logger.info("  Fig 8 skipped (no regression_metrics.csv)")

    # Final summary table (now includes MAE/MSE/RMSE/MAPE/R2)
    summary_df = build_final_summary_table(ml_res, lstm_res, backtest, reg_df=reg_df, equity_json=equity_json)
    logger.info("Final summary table:\n%s", summary_df.to_string(index=False))

    # Report (now includes regression metrics section)
    report_path = write_final_report(summary_df, reg_df=reg_df)

    logger.info("=" * 60)
    logger.info("STAGE 12 COMPLETE")
    figures = list(FIGURES_DIR.glob("*.png"))
    logger.info("  Figures: %d saved to results/figures/", len(figures))
    logger.info("  Report : %s", report_path)
    logger.info("=" * 60)



if __name__ == "__main__":
    main()
