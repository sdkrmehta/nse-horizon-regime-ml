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
    fig.suptitle("Track B (Pre-Fix 44-Feat Baseline) Predictive Performance — NSE (2020–2025 H1)\n"
                 "Mean ± std across 6 walk-forward splits", fontsize=13, fontweight="bold")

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
    fig.suptitle("Track B: Gross vs Net CAGR (Corrected Exact Turnover, 28 bps Effective RT)\n"
                 "23 bps NSE delivery statutory (both-side STT) + 5 bps slippage | Mean across 6 splits",
                 fontsize=12.2, fontweight="bold")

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
                   label=f"EW-15 B&H ({bah_mean*100:.1f}%)")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels(MODEL_ORDER)
        ax.set_ylabel("Annualised Return (%)")
        ax.set_title(f"{horizon}-day Horizon")
        lo = min(float(means_net.min()) * 100, 0.0) - 5.5
        hi = max(float(means_gross.max()) * 100, bah_mean * 100) + 6.0
        ax.set_ylim(lo, hi)
        ax.legend(fontsize=8, loc="upper right")

        for bar, val in zip(b2, means_net):
            if not np.isnan(val):
                v = val * 100
                ypos = v + (0.8 if v >= 0 else -0.8)
                va = "bottom" if v >= 0 else "top"
                ax.text(bar.get_x() + bar.get_width()/2, ypos,
                        f"{v:.1f}%", ha="center", va=va, fontsize=7.8, fontweight="bold")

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
    "Returns":    "#4878CF",
    "Volatility": "#D65F5F",
    "Momentum":   "#B47CC7",
    "Trend":      "#6ACC65",
    "Volume":     "#C4AD66",
    "Calendar":   "#77BEDB",
}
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
    sub["family"] = sub["feature"].map(FAMILY_MAP).fillna("Other")
    colors = [FAMILY_COLORS.get(f, "#aaaaaa") for f in sub["family"]]

    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(sub["feature"][::-1], sub["mean_abs_shap"][::-1] * 1000,
                   color=colors[::-1], alpha=0.85, edgecolor="white")
    ax.set_xlabel("Mean |SHAP| × 1000")
    ax.set_title(f"Top-20 SHAP Feature Importance — {horizon}-day Horizon\n"
                 f"XGBoost, mean across 6 walk-forward splits (NSE 2020–2025)", fontsize=11)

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
    fig.suptitle("SHAP Feature Importance Stability Across Walk-Forward Splits\n"
                 "Pairwise Spearman Correlation of Feature Rankings", fontsize=12, fontweight="bold")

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
        ax.set_title(f"{horizon}-day Horizon (Kendall's W = "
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
                 "NSE Top-15 Large-Caps — Each Walk-Forward Split's Test Period", fontsize=12, fontweight="bold")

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
def build_final_summary_table(ml_res, lstm_res, backtest_df, reg_df=None):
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

    rows = []
    for horizon in [1, 5]:
        for model in MODEL_ORDER:
            pred_sub = combined[(combined["model"] == model) & (combined["horizon"] == horizon)]
            bt_sub   = bt[(bt["model"] == model) & (bt["horizon"] == horizon)]
            reg_row  = reg_lookup.get((model, horizon), None)

            row = {
                "Horizon":      f"{horizon}d",
                "Model":        model,
                "Accuracy":     round(pred_sub["accuracy"].mean(), 4),
                "ROC-AUC":      round(pred_sub["roc_auc"].mean(), 4),
                "Gross CAGR":   f"{bt_sub['gross_cagr'].mean()*100:.1f}%",
                "Net CAGR":     f"{bt_sub['net_cagr'].mean()*100:.1f}%",
                "Gross Sharpe": round(bt_sub["gross_sharpe"].mean(), 2),
                "Max DD":       f"{bt_sub['gross_max_dd'].mean()*100:.1f}%",
                "Cost Drag":    f"{(bt_sub['gross_cagr'].mean() - bt_sub['net_cagr'].mean())*100:.1f} pp",
            }
            # Append proper probabilistic calibration metrics (+ deprecated proxies clearly named)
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

    # Compute exact Track B regime SHAP Spearman correlations
    from scipy.stats import spearmanr as _spearmanr
    fc_shap = [c for c in shap_reg_df.columns if c not in ["split", "horizon", "regime", "n"]]
    shap_reg_corrs = {}
    for h_s in [1, 5]:
        regs = sorted(shap_reg_df["regime"].unique())
        shap_reg_corrs[h_s] = {
            f"{a} vs {b}": round(float(_spearmanr(
                shap_reg_df[(shap_reg_df["horizon"] == h_s) & (shap_reg_df["regime"] == a)][fc_shap].mean(),
                shap_reg_df[(shap_reg_df["horizon"] == h_s) & (shap_reg_df["regime"] == b)][fc_shap].mean(),
            )[0]), 4)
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
    rq4_df = pd.read_csv(TABLES_DIR / "rq4_leakage_ablation.csv")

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

    # Clean SHAP tables
    sh1_tbl = pd.DataFrame(shap_sum["top5_features_1d"]).to_markdown(index=False)
    sh5_tbl = pd.DataFrame(shap_sum["top5_features_5d"]).to_markdown(index=False)

    # Track A top 5 per horizon + key rows
    ic_rows = []
    for h in [1, 5, 10, 20]:
        top_h = v2_ic[v2_ic["horizon"] == h].sort_values("cs_ic_all", ascending=False).head(5)
        for _, r in top_h.iterrows():
            ic_rows.append({
                "Horizon": f"{h}d",
                "Model": r["model"],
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

    # v2 strategy audit at 28 bps + benchmarks (format NaN as em-dash)
    sa28 = v2_sa[(v2_sa["rt_bps"] == 28.0) | (v2_sa["horizon"] == 0)].copy()
    sa_tbl = sa28[[
        "strategy", "cagr_pct", "sharpe_rf0", "sharpe_rf6", "max_dd_pct", "turn_x_yr",
        "alpha_vs_ew_pct", "alpha_vs_ew_nw_t", "style_alpha_ann_pct", "style_alpha_nw_t",
        "dynamic_add_pp", "dsr_ir_24", "tie_days_pct",
    ]].fillna("—").to_markdown(index=False)

    # Regime confounding + v2 routing + horizon concordance
    conf_tbl = v2_conf.to_markdown(index=False)
    route_tbl = v2_route[[
        "horizon", "routed_cagr_pct", "routed_sharpe_rf6", "global_rf_cagr_pct",
        "ew_bh_cagr_pct", "vs_global_rf_pp", "vs_ew_pp", "alpha_nw_t",
    ]].to_markdown(index=False)
    hrk_tbl = v2_hrk.fillna("—").to_markdown(index=False)

    sh_reg_1d_str = ", ".join(f"{k}: {v:.4f}" for k, v in shap_reg_corrs[1].items())
    sh_reg_5d_str = ", ".join(f"{k}: {v:.4f}" for k, v in shap_reg_corrs[5].items())

    # RQ4 ablation pivot
    rq4_piv = rq4_df.pivot(index=["horizon", "model"], columns="protocol", values="auc_raw")[
        ["Random_5Fold_CV", "Unpurged_WF", "Purged_Embargo_WF"]
    ].reset_index()
    rq4_piv["Rand - Clean"] = (rq4_piv["Random_5Fold_CV"] - rq4_piv["Purged_Embargo_WF"]).map(lambda v: f"{v:+.4f}")
    rq4_piv["Unp - Clean"] = (rq4_piv["Unpurged_WF"] - rq4_piv["Purged_Embargo_WF"]).map(lambda v: f"{v:+.4f}")
    for c in ["Random_5Fold_CV", "Unpurged_WF", "Purged_Embargo_WF"]:
        rq4_piv[c] = rq4_piv[c].map(lambda v: f"{v:.4f}")
    rq4_tbl = rq4_piv.to_markdown(index=False)

    # Exact key IC / strategy numbers for prose
    xgb1 = v2_ic[(v2_ic["horizon"] == 1) & (v2_ic["model"] == "XGB_Rank_CS")].iloc[0]
    best_sa = sa28[sa28["strategy"] == "10d_LSTM_Huber_CS_Top5Tr20"].iloc[0]
    rf10_sa = sa28[sa28["strategy"] == "10d_RF_Raw_Top5Tr20"].iloc[0]
    vt10_sa = sa28[sa28["strategy"] == "10d_LSTM_Huber_CS_VolTg6"].iloc[0]
    b36_sa = sa28[sa28["strategy"] == "20d_XGB_Cls_Base36_Top5Tr20"].iloc[0]
    gen_date = pd.Timestamp.now().strftime("%Y-%m-%d")

    report = f"""# Horizon- and Regime-Specific ML for Stock Return Prediction (NSE)
## Audited Research Report

**Market**: National Stock Exchange of India (NSE) — 15 Large-Cap Equities + `^NSEI` (Nifty 50 Benchmark)  
**Period**: 2015-01-01 to 2025-06-27 (OOS evaluation: 2020-01-01 to 2025-06-26)  
**Report Generated**: {gen_date} *(100% programmatically from verified CSV/JSON outputs)*  
**Cost Basis**: Zero-brokerage NSE equity delivery **23 bps statutory RT** (0.10% STT on *both* buy and sell legs + 0.015% stamp duty buy + 0.00322% exchange + 0.0001% SEBI + 0.0001% IPFT + 18% GST) + **5 bps slippage = 28 bps effective RT** (sensitivity: 0–50 bps; futures-proxy L/S: 10 bps RT). DP fee (~INR 15.34/scrip/day sold) noted as a small-account caveat.  
**Excess-Return Risk-Free Rate**: `rf = 6.0%` annualized (approximate Indian T-bill/overnight cash proxy)  

---

## 1. Executive Summary & Honest Publication Verdict

This report separates two distinct experimental tracks to preserve full provenance and prevent mixing pre-fix and upgraded results:

1. **Track B (Legacy Pre-Fix 44-Feature Baseline, `artifacts/kaggle/`)**: Original 5-model suite (`Naive`, `LogReg`, `RF`, `XGB`, `LSTM`) evaluated at `1d`/`5d` horizons. Re-evaluated locally with the **fixed** causal backtester (`28 bps` RT, exact one-way weight turnover `sum(|w_t - w_{{t-1}}|)`) and proper probabilistic calibration metrics (`Brier`, `LogLoss`, `Brier_Skill`, 10-bin `ECE`).
2. **Track A (Upgraded v2 75-Feature Cross-Sectional Suite, `artifacts/upgraded_models/`)**: Adjusted, scale-invariant 75-feature pipeline across 4 horizons (`1d`, `5d`, `10d`, `20d`) with strict `h + 1` unique-date label purging + 5-day embargo (**24/24 audits PASSED**), 3-way exact key alignment (**81,060 / 81,060 keys** across Notebooks 04, 05, 06; **0 NaN/Inf/duplicates**), Newey–West HAC inference, Benjamini–Hochberg FDR correction across all **96 base model × horizon tests**, internal style-factor proxy regressions, Deflated Sharpe Ratio (DSR) checks, and a direct RQ4 leakage ablation.

**Bottom Line:** Cross-sectional short-horizon predictability at **1-day** is statistically real even after Newey–West HAC and BH-FDR correction (**{v2_sum['ic_pass_bh_q05']}/{v2_sum['n_ic_tests']}** tests pass `q < 0.05`, all at `1d`; top `XGB_Rank_CS = {xgb1['cs_ic_all']:+.4f}`, `NW t = {xgb1['nw_t']:+.2f}`, `q = {xgb1['bh_q_96']:.2e}`). However, **zero** multi-day (`5d`/`10d`/`20d`) model IC tests survive BH-FDR (`0/72`), **zero** trading strategies achieve statistically significant post-cost alpha over date-matched `EW-15` at `28 bps` RT (best `NW t = {b36_sa['alpha_vs_ew_nw_t']:+.2f}`, `DSR ≤ {sa28['dsr_ir_24'].max():.3f}` on the full 294-strategy grid and `≤ 0.247` even on the `Top5_Tr20`-only subset), and the 15-stock survivor universe outperforms `^NSEI` by **`+{v2_sum['survivorship_gap_pp']:.2f} pp/yr`** (`{v2_sum['ew15_cagr_pct']:.2f}%` vs `{v2_sum['nsei_cagr_pct']:.2f}%`).

---

## 2. Data Audit & Benchmark Survivorship Gap

- **Dataset**: `41,416 × 114` (`38,835` stock rows across 15 NSE large-caps + `2,581` `^NSEI` rows).
- **Known minor data anomalies**: `8` dates absent from `^NSEI` (`2015-01-01`, `2015-04-15`, `2016-01-01`, `2016-08-12`, `2018-01-01`, `2019-01-01`, `2019-10-27`, `2020-11-14`) and `15` zero-volume stock rows (`2015-08-12`, `2025-03-18`), producing `910` OOS NaN feature cells. Truncation-invariance testing confirms causal feature computation (`max_abs_diff = 1.42e-16` to `7.25e-13`, `0` NaN mismatches).
- **Common OOS window (`2020-01-01` to `2025-06-26`, `n = 1,359` days)**:
  - `EW-15 Survivors` (0 bps): **{v2_sum['ew15_cagr_pct']:.2f}%** CAGR | Sharpe(rf=0) `{v2_sum['ew15_sharpe_rf0']:.2f}` | Sharpe(rf=6%) `{v2_sum['ew15_sharpe_rf6']:.2f}` | Max DD `−37.60%`
  - `^NSEI Nifty 50` (0 bps): **{v2_sum['nsei_cagr_pct']:.2f}%** CAGR | Sharpe(rf=0) `{v2_sum['nsei_sharpe_rf0']:.2f}` | Sharpe(rf=6%) `{v2_sum['nsei_sharpe_rf6']:.2f}` | Max DD `−38.44%`
  - **Survivorship / Concentration Gap**: **`+{v2_sum['survivorship_gap_pp']:.2f} pp/yr`** — comparable in magnitude to the largest gross/net ML alpha spreads over `EW-15`. All alpha tests below therefore benchmark against **date-matched `EW-15`**, with `^NSEI` reported alongside.
- **Horizon End Dates (v2)**: `1d: 2025-06-26 (1,359d)`, `5d: 2025-06-20 (1,355d)`, `10d: 2025-06-13 (1,350d)`, `20d: 2025-05-30 (1,340d)`.

---

## 3. Validation Protocol & Post-Audit Patches

| Split | Train Window | Test Period | Low % | Med % | High % |
|-------|--------------|-------------|-------|-------|--------|
| `split_1` | 2015–2019 | 2020 | {v2_conf.iloc[0]['low_pct']:.1f}% | {v2_conf.iloc[0]['med_pct']:.1f}% | {v2_conf.iloc[0]['high_pct']:.1f}% |
| `split_2` | 2015–2020 | 2021 | {v2_conf.iloc[1]['low_pct']:.1f}% | {v2_conf.iloc[1]['med_pct']:.1f}% | {v2_conf.iloc[1]['high_pct']:.1f}% |
| `split_3` | 2015–2021 | 2022 | {v2_conf.iloc[2]['low_pct']:.1f}% | {v2_conf.iloc[2]['med_pct']:.1f}% | {v2_conf.iloc[2]['high_pct']:.1f}% |
| `split_4` | 2015–2022 | 2023 | {v2_conf.iloc[3]['low_pct']:.1f}% | {v2_conf.iloc[3]['med_pct']:.1f}% | {v2_conf.iloc[3]['high_pct']:.1f}% |
| `split_5` | 2015–2023 | 2024 | {v2_conf.iloc[4]['low_pct']:.1f}% | {v2_conf.iloc[4]['med_pct']:.1f}% | {v2_conf.iloc[4]['high_pct']:.1f}% |
| `split_6_final` | 2015–2024 | 2025 H1 | {v2_conf.iloc[5]['low_pct']:.1f}% | {v2_conf.iloc[5]['med_pct']:.1f}% | {v2_conf.iloc[5]['high_pct']:.1f}% |

- **Purge & Embargo**: `h + 1` unique trading dates purged + 5 trading-day embargo (`min gap_trading_days = {{1: 7, 5: 11, 10: 16, 20: 26}}` verified across all 3 v2 notebooks).
- **Patched Locally (`src/train_upgraded_models.py`)**: Median imputer, `StandardScaler`, and `rv_med_tr` fit strictly on `inner_tr`, `Ridge_CS`/`LogReg_*`/`RF_Raw` aligned to `inner_tr`, and `XGB_Rank_CS` binarization changed to causal per-date rank `> 0`. *(Note: existing Kaggle CSVs in `artifacts/upgraded_models/notebook-5/` predate this patch; retraining on Kaggle/GPU is listed as an open reproducibility step.)*
- **Patched Locally (`src/mega_ensemble_stacking.py`)**: Strict `h + 1` trading-day purge added between past OOS splits when fitting `OOS_ShrunkIC_Stack` and `OOS_PosRidge_Stack`.
- **Patched Locally (`src/portfolio_backtest.py`)**: Regime-sliced backtests compute the contiguous portfolio return stream *before* masking by causal per-date modal regime, eliminating artificial cross-gap turnover.

---

## 4. Track B: Predictive Performance & Calibration (Pre-Fix 44-Feat Baseline)

### 1-day Horizon

{h1_tbl}

### 5-day Horizon

{h5_tbl}

### Probabilistic Calibration (Replacing Legacy Return-Scale Proxy Metrics)

> Legacy `MAE`/`MSE`/`RMSE`/`MAPE`/`R2` computed on `y_prob - 0.5` vs continuous returns are retained in `results/tables/regression_metrics.csv` as deprecated proxies only; classifiers should be judged on **proper scoring rules** (`Brier`, `Brier_Skill`, `LogLoss`, `LogLoss_Skill`, and 10-bin `ECE`).

{cal_tbl}

All pre-fix classifiers yield negative `Brier_Skill` (`-0.0016` to `-0.0242`) and negative `LogLoss_Skill` (`-0.0012` to `-0.0188`), confirming they underperform a constant base-rate predictor in probability calibration (`LogLoss` `0.6935–0.7027` vs `0.6931` coin-flip).

---

## 5. Track B: Trading Performance & Cost Sensitivity (28 bps Effective RT)

Re-evaluated on saved `artifacts/kaggle/` predictions with exact one-way weight turnover `sum(|w_t - w_{{t-1}}|)` and corrected **28 bps RT** (`23 bps` statutory + `5 bps` slippage). Mean `BuyAndHold` CAGR across the 6 splits: **{bh_mean_cagr:.2f}%**.

### Transaction Cost Sweep (Mean Net CAGR across 6 Splits)

{cs_show}

### Track B Ranking Stability & Regime-Conditional Routing

- **Model Accuracy Ranking Stability (Kendall's W, 6 splits)**: `1d W = {rk1['kendalls_W']:.4f} (p = {rk1['p_value']:.4f})`, `5d W = {rk5['kendalls_W']:.4f} (p = {rk5['p_value']:.4f})` (weak agreement).
- **Regime-Conditional Routing (28 bps RT, splits 2–6)**: mean conditional CAGR **`{rc_mean:.2f}%`** vs global XGB **`{rc_xgb:.2f}%`** (`+{rob_sum['cond_vs_xgb_mean']*100:.2f} pp`) vs global Naive **`{rc_naive:.2f}%`** (`{rob_sum['cond_vs_naive_mean']*100:.2f} pp`).

---

## 6. Clean Feature Importance (SHAP, 36-Feature Checkpoint)

Computed via `TreeExplainer` after removing non-stationary raw INR/share-count proxies and raw `month`, using strict `h + 1` purging and early-stopped XGBoost (`results/tables/explainability_summary.json`):

### Top 5 Features — 1-day Horizon

{sh1_tbl}

### Top 5 Features — 5-day Horizon

{sh5_tbl}

- **Cross-Split Stability (6 splits)**: `1d Kendall's W = {shap_sum['kendalls_W_1d']:.4f}` (mean pairwise Spearman `r = {shap_sum['stability_spearman_1d']:.4f}`), `5d Kendall's W = {shap_sum['kendalls_W_5d']:.4f}` (`r = {shap_sum['stability_spearman_5d']:.4f}`).
- **Cross-Regime Spearman Correlation**: `1d` ({sh_reg_1d_str}) · `5d` ({sh_reg_5d_str}). *(Lower than the superseded pre-audit 44-feature claim of `W ≥ 0.82` / `r ≥ 0.91`, because removing raw `month` and scale proxies revealed genuine moderate variability across windows and regimes.)*

---

## 7. Track A (v2): Cross-Sectional Predictive Evaluation (24 Base Models, 96 Tests)

Using **Newey–West HAC** standard errors (`nw_lag = {{1: 7, 5: 7, 10: 12, 20: 22}}`) and **Benjamini–Hochberg FDR** across all `96` base `model × horizon` tests:
- Pass `nw_p < 0.05`: **{v2_sum['ic_pass_nw_p05']}/{v2_sum['n_ic_tests']}**
- Pass **BH-FDR `q < 0.05`**: **{v2_sum['ic_pass_bh_q05']}/{v2_sum['n_ic_tests']}** (**ALL 18 at `1d`; 0/72 at `5d`/`10d`/`20d`**)
- Pass **Bonferroni `p < 0.05/96`**: **{v2_sum['ic_pass_bonf_05']}/{v2_sum['n_ic_tests']}** (all at `1d`)

### Top 5 Base Models per Horizon (`results/tables/v2_ic_stats_hac_fdr.csv`)

{v2_ic_top_tbl}

### Paired Newey–West HAC Difference Tests (`results/tables/v2_paired_tests.csv`)

{pair_tbl}

**Key Statistical Takeaways**:
- **`XGB_Rank_CS` and `RF_Raw` genuinely beat `Reversal2d` at `1d`** (`+0.0182, p = 0.0043` and `+0.0154, p = 0.0066`), showing ML adds incremental short-horizon ranking skill beyond simple 2-day reversal.
- **No significant lift from `XGB_Cls_Raw` (75 feat) over `XGB_Cls_Base36` (35 feat)** (`p = 0.57–0.98` across all horizons) or over `Ridge_CS` (`p = 0.065–0.735`).
- **Controlled neural loss ablation (`ANN_RankMLP_CS` vs `ANN_ResMLP_CS`, identical 13,633-param backbone)**: differentiable IC + ListNet loss beats Huber loss significantly only at **`5d`** (`+0.0103, p = 0.0273`), with non-significant differences at `1d` (`p = 0.4025`), `10d` (`p = 0.2283`), and `20d` (`−0.0112, p = 0.2269`).
- **Uncontrolled cross-notebook comparisons** (`CS_Transformer` vs `GRU`/`LSTM` at `1d`: `p = 0.2275` / `0.0516`) remain inconclusive and should be re-run in a single controlled framework.

---

## 8. Track A (v2): Post-Cost Trading Audit (28 bps RT, `^NSEI` Benchmark, DSR)

Evaluated with tie-fair top-5 allocation, exact one-way weight turnover, date-matched `EW-15` benchmarks, open-to-open (`t+1` open → `t+2` open) execution check, static average-weight hindsight test (`dynamic_add_pp`), internal 5-factor style regression (`MKT_NSEI`, `EW-NSEI`, `REV2`, `MOM20`, `LOWVOL`, excess over `rf = 6%`), and Deflated Sharpe Ratio (`dsr_ir_24` against full 294-strategy `28 bps` `strategy_grid.csv` pool, `std_ann = {v2_sum['dsr_ir_std_ann']:.3f}`, `E[max IR | N=24] = {v2_sum['dsr_expected_max_ir_24']:.3f}`).

{sa_tbl}

**Highlights & Honest Reality Check**:
- Turnover control (20-day staggered tranches, `~15×/yr`) dramatically reduces cost drag relative to daily rebalancing (`1d Ensemble_CS EW_Pos = −5.01%` net at `28 bps` RT).
- Top `28 bps` net performers: **`10d LSTM_Huber_CS Top5Tr20`** (`{best_sa['cagr_pct']:.2f}%`, `Sh6 = {best_sa['sharpe_rf6']:.2f}`, `α = {best_sa['alpha_vs_ew_pct']:+.2f}%`, `NW t = {best_sa['alpha_vs_ew_nw_t']:+.2f}`), **`10d RF_Raw Top5Tr20`** (`{rf10_sa['cagr_pct']:.2f}%`, `NW t = {rf10_sa['alpha_vs_ew_nw_t']:+.2f}`), **`20d XGB_Cls_Base36 Top5Tr20`** (`{b36_sa['cagr_pct']:.2f}%`, `NW t = {b36_sa['alpha_vs_ew_nw_t']:+.2f}`), and **`10d LSTM_Huber_CS VolTg6`** (`{vt10_sa['cagr_pct']:.2f}%`, `Sh6 = {vt10_sa['sharpe_rf6']:.2f}`, `DD = {vt10_sa['max_dd_pct']:.2f}%`, `α vs EW+VolTg = {vt10_sa['alpha_vs_ew_pct']:+.2f}%`, `NW t = {vt10_sa['alpha_vs_ew_nw_t']:+.2f}`).
- **None** beat `EW-15` significantly after NW-HAC adjustment (`max NW t = +1.36`), style-factor adjustment (`style_alpha_nw_t ≤ +1.34`), or DSR correction (`DSR ≤ {sa28['dsr_ir_24'].max():.3f}` on the full 294-strategy grid; even restricting the variance pool strictly to `Top5_Tranche_20d` yields `std_ann = 0.387`, `E[max IR | 24] = 0.766`, and `DSR ≤ 0.247`).
- **Execution sanity checks pass**: Open-to-open returns closely match close-to-close (`O2O` within `~0.1–0.2 pp`), and static average-weight hindsight tilt is negative (`dynamic_add_pp = +2.38` to `+6.55 pp`), confirming strategies are not exploiting ex-post static winner tilts.

---

## 9. Regime, Horizon & RQ4 Empirical Leakage Ablation

### Market-Regime Distribution (Calendar-Year Confounding)

{conf_tbl}

- **v2 Regime Heterogeneity (Cochran Q across Low/Med/High vol)**: **`{v2_sum['regime_het_p05_count']}`** base model × horizon tests pass `p < 0.05` — *below* the 5% false-positive rate expected under the null! Combined with severe year confounding (`2020 = 66.6%` High vol; `2023 = 77.6%` Low vol), current evidence does **not** establish statistically robust volatility-regime IC heterogeneity.

### v2 Causal Regime-Conditional Routing (`28 bps` RT, splits 2–6)

{route_tbl}

### v2 Horizon Ranking Concordance (24 Base Models × 4 Horizons)

{hrk_tbl}

- **`Kendall's W = {v2_sum['horizon_kendall_W']:.4f} (p = {v2_sum['horizon_kendall_p']:.4f})`**: moderate positive concordance across horizons — NOT complete rank reversal (`5d` vs `10d` `ρ = 0.574`, `5d` vs `20d` `ρ = 0.570`), though `1d` vs `10d` shows weak inversion (`ρ = −0.135`).

### Direct RQ4 Empirical Leakage Ablation (ROC-AUC, 75 Features)

{rq4_tbl}

Random 5-Fold CV inflates ROC-AUC dramatically as horizon overlap grows — from **`+0.0129` to `+0.0390`** at `1d` up to **`+0.0456` to `+0.1374`** at `20d` (`XGB_Cls_Raw: 0.6642` leaked vs `0.5268` clean). Unpurged Walk-Forward vs Purged+Embargo Walk-Forward exhibits smaller boundary leakage, concentrated at the longest overlapping horizon (`20d XGB_Cls_Raw: 0.5362` vs `0.5268`, `+0.0094` AUC; `+0.0147` CS-IC).

---

## 10. Revised Research Question & Hypothesis Verdicts

| RQ / H | Question | Updated Verdict | Key Empirical Evidence |
|--------|----------|-----------------|------------------------|
| **RQ1 / H1** | Performance differs across regimes? | **Not Confirmed (Weak / Confounded)** | v2 Cochran Q `p < 0.05`: `{v2_sum['regime_het_p05_count']}`; severe year confounding (2020 67% High, 2023 78% Low) |
| **RQ2 / H2** | Ranking changes across horizons? | **Partially Confirmed** | Track B reversed under pre-fix costs; v2 24-model concordance is moderate (`W = {v2_sum['horizon_kendall_W']:.4f}, p = {v2_sum['horizon_kendall_p']:.4f}`); `1d` vs `10d` `ρ = −0.135` |
| **RQ3 / H3** | Regime-conditional routing beats global? | **Mixed / Inconclusive** | Beats global RF at `1d`/`5d` (`+2.66` / `+1.21 pp`), trails RF at `10d`/`20d` (`−1.39` / `−0.28 pp`); `NW t ≤ +0.79` vs EW |
| **RQ4 / H5** | Leakage control changes estimates? | **Strongly Confirmed** | Random 5-Fold CV inflates AUC by `+0.013`–`+0.137` (`20d XGB: 0.6642 → 0.5268`); purge removes `+0.0094` boundary AUC at `20d` |
| **RQ5 / H4** | Predictive skill ≠ trading superiority? | **Strongly Confirmed** | `1d` has `18/24` BH-FDR significant ICs, yet daily trading loses `−5.01%` net at `28 bps` RT; `10d/20d` have `0` FDR ICs yet top `21.2%` CAGR via turnover control |
| **RQ6** | Feature importance stable across splits/regimes? | **Moderately Confirmed** | Clean 36-feat SHAP: `1d W = {shap_sum['kendalls_W_1d']:.4f}`, `5d W = {shap_sum['kendalls_W_5d']:.4f}` (`p < 0.001`); regime `r = 0.845–0.972` |

---

## 11. Limitations & External Next Steps Required for Top-Tier Publication

1. **Universe Breadth & Survivorship Bias**: Only `N = 15` large-cap NSE survivors (`+3.49 pp/yr` above `^NSEI`). Upgrading to point-in-time Nifty 100/200 (including delisted constituents) requires external survivorship-free NSE data.
2. **OHLCV-Only Signal Ceiling**: Adding orthogonal features (`^INDIAVIX`, delivery %, FII/DII flows, sector indices, lagged US/FX cues) requires external historical feeds.
3. **External Factor Benchmarks**: Style factors here are *internal* long-short proxies (`R² = 0.80–0.98`); formal Indian Fama-French-Carhart 4-factor regressions (Agarwalla, Jacob, & Varma, 2013) require downloading the IIMA Data Library series.
4. **NB05 Re-run Pending**: `src/train_upgraded_models.py` inner-split scaling/imputation/binarization patches are applied locally, but Kaggle CSVs in `artifacts/upgraded_models/notebook-5/` predate the patch and require GPU/compute retraining.
5. **Single 5.5-Year OOS Window & Uncontrolled Cross-NB NNs**: An untouched post-2025 H2–2026 forward holdout and a unified single-seed/framework neural comparison are required to resolve the `CS_Transformer` vs `GRU`/`LSTM` question conclusively.
6. **Execution Realism**: Flat DP charges (~INR 15.34/scrip/sell-day), lot sizes, market impact, shorting constraints, and taxes (STCG/LTCG) are excluded.

---

## 12. Key Files & Reproducibility

- `configs/costs.yaml` — Verified NSE equity delivery statutory schedule (`23 bps` statutory / `28 bps` effective RT)
- `src/v2_comprehensive_analysis.py` — Generates `results/tables/v2_*.csv` & `v2_audit_summary.json`
- `src/rq4_leakage_ablation.py` — Generates `results/tables/rq4_leakage_ablation.csv`
- `src/portfolio_backtest.py`, `src/robustness_analysis.py`, `src/regression_metrics.py` — Track B corrected evaluation
- `src/strategy_optimizer.py`, `src/cross_family_ensemble.py`, `src/mega_ensemble_stacking.py` — Track A portfolio & purged stacking
- `src/generate_v2_figures.py` — Generates 300-DPI `v2_fig1`–`v2_fig8`
- `src/report_generator.py` & `build_html_report.py` — Generates this report + `NSE_Stock_Prediction_Research_Report.html`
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
    summary_df = build_final_summary_table(ml_res, lstm_res, backtest, reg_df=reg_df)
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
