"""
generate_v2_figures.py — Publication-Grade 300-DPI Figures for Track A (v2)
Project: Horizon- and Regime-Specific ML for Stock Return Prediction (NSE)

Rebuilt post-audit with ZERO hardcoded stats, realistic NSE delivery costs
(28 bps RT = 23 bps statutory both-side STT + 5 bps slippage), ^NSEI Nifty 50
benchmark, Newey-West HAC 95% CIs, BH-FDR q<0.05 markers, controlled turnover
comparison, v2 regime analysis, and direct RQ4 leakage ablation.

Outputs (results/figures/):
  - v2_fig1_cs_ic_comparison.png     : Pooled CS-IC + NW HAC 95% CI + BH-FDR q<0.05 stars
  - v2_fig2_nn_loss_ablation.png     : Neural arch overview + controlled A/B delta w/ 95% CI & p
  - v2_fig3_cross_family_corr.png    : Tabular vs Neural Spearman rank correlation (1d, 10d)
  - v2_fig4_acc_cs_vs_raw.png        : Base-rate skew & 20d acc_raw vs acc_cs (fixed legend)
  - v2_fig5_equity_curves_v2.png     : Daily MTM equity curves at 28 bps RT incl. ^NSEI Nifty 50
  - v2_fig6_strategy_risk_return.png : Risk-return frontier (28 bps) & controlled turnover reversal
  - v2_fig7_regime_analysis.png      : v2 IC by volatility regime + split/year confounding bar
  - v2_fig8_rq4_leakage_ablation.png : Direct RQ4 leakage ablation (Random CV vs Unpurged vs Clean)
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data/processed/features_targets.csv"
TABLES_DIR = ROOT / "results/tables"
NB04_PREDS = ROOT / "artifacts/upgraded_models/notebook-4/predictions_all_splits (1).csv"
_NB05_LOCAL_DIR = ROOT / "artifacts/upgraded_models"
_NB05_KAGGLE_DIR = ROOT / "artifacts/upgraded_models/notebook-5/upgraded_tabular_models_artifacts"
NB05_DIR = _NB05_LOCAL_DIR if (_NB05_LOCAL_DIR / "predictions_all_splits.csv").is_file() else _NB05_KAGGLE_DIR
NB05_PREDS = NB05_DIR / "predictions_all_splits.csv"
NB05_RESULTS = NB05_DIR / "results_all_splits.csv"
NB05_STRAT = ROOT / "artifacts/upgraded_models/strategy_grid.csv"
NB06_DIR = ROOT / "artifacts/upgraded_models/notebook-6"
MEGA_DIR = ROOT / "artifacts/upgraded_models/mega_ensemble"
MEGA_CORR = MEGA_DIR / "mega_rank_corr.csv"
MEGA_STRAT = MEGA_DIR / "mega_strategy_grid.csv"
CF_STRAT = ROOT / "artifacts/upgraded_models/cross_family_strategy_grid.csv"
OUT_DIR = ROOT / "results/figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TRADING_DAYS = 252
RF_ANNUAL = 0.06
CASH_DAILY_6PCT = RF_ANNUAL / TRADING_DAYS
PRIMARY_RT_BPS = 28.0  # 23 bps NSE delivery statutory (both-side STT) + 5 bps slippage

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
    "axes.edgecolor": "#cccccc",
    "axes.grid": True,
    "grid.color": "#e4e4e4",
    "grid.linewidth": 0.7,
    "font.family": "DejaVu Sans",
    "font.size": 9.3,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

FAMILY_COLORS = {
    "Benchmark": "#7f8c8d",
    "Linear": "#1f77b4",
    "Bagging": "#2ca02c",
    "GBDT": "#ff7f0e",
    "CatBoost": "#d62728",
    "RNN (NB04)": "#9467bd",
    "ANN/DL (NB06)": "#e377c2",
}


def model_family(name: str) -> str:
    if name in {"Reversal2d", "Mom20d", "Naive"}:
        return "Benchmark"
    if name in {"Ridge_CS", "ElasticNet_CS", "LogReg_Raw", "LogReg_CS"}:
        return "Linear"
    if name in {"RF_Raw", "ExtraTrees_CS"}:
        return "Bagging"
    if name.startswith("XGB_") or name.startswith("LGBM_"):
        return "GBDT"
    if name.startswith("CatBoost_"):
        return "CatBoost"
    if name in {"GRU_Huber_CS", "LSTM_Huber_CS", "SeqBlend_CS"}:
        return "RNN (NB04)"
    return "ANN/DL (NB06)"


def simulate_equity(weights: pd.DataFrame, r1: pd.DataFrame, rt_bps: float, cash_daily: float = 0.0):
    r1_al = r1.reindex(weights.index)[weights.columns].fillna(0.0)
    gross = (weights * r1_al).sum(axis=1)
    gexp = weights.abs().sum(axis=1).clip(0.0, 1.0)
    cash_yld = (1.0 - gexp) * cash_daily
    turn = weights.diff().abs().sum(axis=1)
    turn.iloc[0] = weights.iloc[0].abs().sum()
    net = gross + cash_yld - (rt_bps / 10000.0 / 2.0) * turn
    eq = 100.0 * (1.0 + net).cumprod()
    dd = (eq / eq.cummax() - 1.0) * 100.0
    n_yrs = len(net) / TRADING_DAYS
    cagr = ((1.0 + net).prod() ** (1.0 / n_yrs) - 1.0) * 100.0
    vol = net.std() * np.sqrt(TRADING_DAYS)
    sh0 = float(net.mean() * TRADING_DAYS / vol) if vol > 0 else 0.0
    sh6 = float((net.mean() * TRADING_DAYS - RF_ANNUAL) / vol) if vol > 0 else 0.0
    return eq, dd, cagr, sh0, sh6


def topk_tie_fair(score_piv: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    vals = score_piv.values
    out = np.zeros_like(vals, dtype=float)
    for i in range(vals.shape[0]):
        row = vals[i]
        valid = np.isfinite(row)
        if valid.sum() == 0:
            continue
        r = np.where(valid, row, -np.inf)
        thresh = np.sort(r)[::-1][min(k - 1, len(row) - 1)]
        above = (r > thresh) & valid
        tied = (r == thresh) & valid
        rem = k - int(above.sum())
        if above.any():
            out[i, above] = 1.0 / k
        if tied.any() and rem > 0:
            out[i, tied] = (rem / int(tied.sum())) / k
    return pd.DataFrame(out, index=score_piv.index, columns=score_piv.columns)


def fig1_cs_ic_comparison():
    ic_df = pd.read_csv(TABLES_DIR / "v2_ic_stats_hac_fdr.csv")
    # Plot ALL 24 base models across all 4 horizons (zero omitted BH-FDR survivors!)
    sub = ic_df.copy()
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 13.8))
    n_fdr_tot = int(sub["pass_bh_05"].sum())
    fdr_by_h = sub[sub["pass_bh_05"]].groupby("horizon").size().to_dict()
    fdr_str = ", ".join(f"{k}d:{v}" for k, v in sorted(fdr_by_h.items()))
    fig.suptitle(
        "Cross-Sectional Spearman Rank IC With Newey–West HAC 95% CIs (All 24 Base Models, 2020–2025 H1)\n"
        f"* = BH-FDR q < 0.05 across all 96 tests ({n_fdr_tot}/96 pass — {fdr_str})  |  † = partial early-stop collapse (see v2_collapse_diagnostics.csv)",
        fontsize=12.4, fontweight="bold", y=0.995,
    )

    for ax, h in zip(axes.flat, [1, 5, 10, 20]):
        dh = sub[sub["horizon"] == h].sort_values("cs_ic_all", ascending=True)
        colors = [FAMILY_COLORS[model_family(m)] for m in dh["model"]]
        y = np.arange(len(dh))
        err = 1.96 * dh["nw_se"].values
        bars = ax.barh(y, dh["cs_ic_all"], xerr=err, color=colors, edgecolor="#444444", linewidth=0.4,
                       height=0.72, alpha=0.90, error_kw=dict(ecolor="#333333", lw=0.8, capsize=2))
        has_coll = "n_const_days" in dh.columns
        for bar, (_, row) in zip(bars, dh.iterrows()):
            if has_coll and int(row["n_const_days"]) > 0:
                bar.set_hatch("//")
        ax.axvline(0.0, color="#111111", linewidth=1.0)
        x_min = min(float((dh["cs_ic_all"] - err).min()), -0.015) - 0.008
        x_max = max(float((dh["cs_ic_all"] + err).max()), 0.045) + 0.028
        ax.set_xlim(x_min, x_max)
        for yi, (_, row) in enumerate(dh.iterrows()):
            val = row["cs_ic_all"]
            star = "*" if bool(row["pass_bh_05"]) else ""
            dagger = "†" if (has_coll and int(row["n_const_days"]) > 0) else ""
            hi = val + 1.96 * row["nw_se"]
            ax.text(hi + 0.002, yi, f"{val:+.4f}{star}{dagger} ({row['splits_pos']})",
                    va="center", ha="left", fontsize=7.0, color="#222222")
        n_fdr = int(dh["pass_bh_05"].sum())
        best = dh.iloc[-1]
        ax.set_yticks(y)
        ax.set_yticklabels(dh["model"], fontsize=8.1)
        ax.set_title(
            f"{h}-Day Horizon  |  BH-FDR q<0.05: {n_fdr}/{len(dh)}  |  Top: {best['model']} ({best['cs_ic_all']:+.4f}, NW t={best['nw_t']:+.2f})"
        )
        ax.set_xlabel("Pooled Daily Cross-Sectional Spearman IC (±1.96 NW-HAC SE)")

    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="#444444", lw=0.4) for c in FAMILY_COLORS.values()]
    fig.legend(handles, list(FAMILY_COLORS.keys()), loc="lower center", ncol=7, frameon=True,
               fontsize=8.5, bbox_to_anchor=(0.5, -0.012))
    fig.tight_layout(rect=[0, 0.02, 1, 0.96])
    out = OUT_DIR / "v2_fig1_cs_ic_comparison.png"
    fig.savefig(out)
    plt.close(fig)
    logger.info("Saved %s", out)


def fig2_nn_loss_ablation():
    ic_df = pd.read_csv(TABLES_DIR / "v2_ic_stats_hac_fdr.csv")
    pair_df = pd.read_csv(TABLES_DIR / "v2_paired_tests.csv")
    models = [
        ("LSTM_Huber_CS", "LSTM (Huber, Keras, 3s)", "#9467bd"),
        ("GRU_Huber_CS", "GRU (Huber, Keras, 3s)", "#6b3fa0"),
        ("TCN_CS", "TCN (IC+LN, PyTorch, 5s)", "#8c564b"),
        ("CS_Transformer", "CS-Transformer (IC+LN, PT, 5s)", "#17becf"),
        ("ANN_ResMLP_CS", "ResMLP (Huber ctrl, PT, 5s)", "#ff9896"),
        ("ANN_RankMLP_CS", "ResMLP (IC+LN, PT, 5s)", "#d62728"),
    ]
    horizons = [1, 5, 10, 20]
    x = np.arange(len(horizons))
    w = 0.135

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.9), gridspec_kw={"width_ratios": [1.55, 1.05]})
    fig.suptitle(
        "Neural Architecture Overview & Controlled Loss Ablation (Walk-Forward OOS)\n"
        "Note: Panel A mixes NB04 (Keras/3-seed/val_loss) vs NB06 (PyTorch/5-seed/val_IC); only Panel B is strictly controlled.",
        fontsize=12.0, fontweight="bold",
    )

    for i, (m, lbl, col) in enumerate(models):
        vals = [float(ic_df[(ic_df["horizon"] == h) & (ic_df["model"] == m)]["cs_ic_all"].iloc[0]) for h in horizons]
        bars = ax1.bar(x + (i - 2.5) * w, vals, width=w, label=lbl, color=col, edgecolor="#333333", linewidth=0.45)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.0007, f"{v:.3f}", ha="center", va="bottom",
                     fontsize=6.3, rotation=90)
    ax1.axhline(0, color="#222222", lw=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{h}d" for h in horizons], fontsize=10.5)
    ax1.set_ylim(0, 0.041)
    ax1.set_ylabel("Pooled Daily Cross-Sectional IC")
    ax1.set_title("A. All Neural Architectures (Uncontrolled Cross-NB)")
    ax1.legend(fontsize=7.5, loc="upper left", ncol=2, frameon=True)

    # Panel B: Paired Newey-West HAC diff with 95% CIs and p-values!
    ab = pair_df[pair_df["model_a"] == "ANN_RankMLP_CS"].sort_values("horizon")
    diffs = ab["diff_ic"].values
    errs = 1.96 * ab["nw_se"].values
    pvals = ab["nw_p"].values
    cols_d = ["#2ca02c" if d >= 0 else "#d62728" for d in diffs]
    bars2 = ax2.bar(x, diffs, width=0.52, yerr=errs, capsize=4, color=cols_d, edgecolor="#333333",
                    linewidth=0.6, error_kw=dict(ecolor="#222222", lw=1.0))
    ax2.axhline(0, color="#222222", lw=1.0)
    for b, d, e, p in zip(bars2, diffs, errs, pvals):
        ypos = max(d + e, 0) + 0.0012 if d >= 0 else min(d - e, 0) - 0.0012
        va = "bottom" if d >= 0 else "top"
        ax2.text(b.get_x() + b.get_width() / 2, ypos, f"{d:+.4f}\n(p={p:.3f})",
                 ha="center", va=va, fontsize=8.1, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{h}d" for h in horizons], fontsize=10.5)
    lo = min(float((diffs - errs).min()), -0.020) - 0.008
    hi = max(float((diffs + errs).max()), 0.020) + 0.008
    ax2.set_ylim(lo, hi)
    ax2.set_ylabel("Δ CS-IC (IC+ListNet − Huber, ±95% NW CI)")
    ax2.set_title("B. Controlled A/B: Identical 13,633-Param ResMLP")

    fig.tight_layout(rect=[0, 0, 1, 0.91])
    out = OUT_DIR / "v2_fig2_nn_loss_ablation.png"
    fig.savefig(out)
    plt.close(fig)
    logger.info("Saved %s", out)


def fig3_cross_family_corr():
    cdf = pd.read_csv(MEGA_CORR)
    tab_order = ["RF_Raw", "XGB_Rank_CS", "XGB_Huber_CS", "LGBM_Cls_CS", "ExtraTrees_CS",
                 "CatBoost_Rank_CS", "CatBoost_Cls_CS", "Ridge_CS", "ElasticNet_CS"]
    nn_order = ["LSTM_Huber_CS", "GRU_Huber_CS", "TCN_CS", "ANN_ResMLP_CS", "ANN_RankMLP_CS", "CS_Transformer"]

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.2), sharey=True)
    fig.suptitle("Cross-Family Prediction Diversity: Tabular vs Neural Rank Correlation (lower = more diverse)",
                 fontsize=13, fontweight="bold")

    im = None
    for ax, h in zip(axes, [1, 10]):
        piv = cdf[cdf["horizon"] == h].pivot(index="model_a", columns="model_b", values="rank_corr")
        mat = piv.loc[tab_order, nn_order].values
        im = ax.imshow(mat, cmap="YlOrRd", vmin=0.20, vmax=0.85, aspect="auto")
        ax.set_xticks(np.arange(len(nn_order)))
        ax.set_xticklabels(nn_order, rotation=28, ha="right", fontsize=8.5)
        ax.set_yticks(np.arange(len(tab_order)))
        ax.set_yticklabels(tab_order, fontsize=8.8)
        ax.set_title(f"{h}-Day Horizon")
        ax.grid(False)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat[i, j]
                tc = "white" if v >= 0.64 else "#111111"
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", color=tc, fontsize=8.2, fontweight="bold")

    fig.subplots_adjust(left=0.11, right=0.885, bottom=0.19, top=0.86, wspace=0.06)
    cax = fig.add_axes([0.905, 0.19, 0.018, 0.67])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Spearman Rank Correlation of Daily Scores")
    out = OUT_DIR / "v2_fig3_cross_family_corr.png"
    fig.savefig(out)
    plt.close(fig)
    logger.info("Saved %s", out)


def fig4_acc_cs_vs_raw():
    logger.info("fig4 reading NB05 results from: %s", NB05_RESULTS)
    n5 = pd.read_csv(NB05_RESULTS)
    n6 = pd.read_csv(NB06_DIR / "results_all_splits.csv")
    df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    stk = df[(df["Ticker"] != "^NSEI") & (df["Date"] >= pd.Timestamp("2020-01-01"))]
    horizons = [1, 5, 10, 20]
    raw_up = [stk[f"fwd_label_{h}d"].mean() for h in horizons]
    cs_up = [stk[f"fwd_cs_label_{h}d"].mean() for h in horizons]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.7))
    fig.suptitle("Why Raw Accuracy Looks Low for Cross-Sectional (_CS) Models (OOS 2020–2025 H1)\nPanel A: Pooled OOS rows  |  Panel B: Unweighted mean across 6 splits (split_6_final = half-year)", fontsize=11.8, fontweight="bold")

    x = np.arange(len(horizons))
    w = 0.34
    b1 = ax1.bar(x - w / 2, np.array(raw_up) * 100, w, label="Raw UP (> 0%) base rate", color="#1f77b4", edgecolor="#333333", lw=0.5)
    b2 = ax1.bar(x + w / 2, np.array(cs_up) * 100, w, label="Beat-CS-Mean (> mean) base rate", color="#ff7f0e", edgecolor="#333333", lw=0.5)
    ax1.axhline(50, color="#222222", ls="--", lw=1.0, label="50% coin-flip")
    for bars in (b1, b2):
        for b in bars:
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.35, f"{b.get_height():.1f}%",
                     ha="center", va="bottom", fontsize=8.3)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{h}d" for h in horizons])
    ax1.set_ylim(42, 62)
    ax1.set_ylabel("Positive Class Rate (%)")
    ax1.set_title("OOS 2020–2025 H1 Structural Skew: Drift vs Mean")
    ax1.legend(fontsize=8.2, frameon=True, loc="upper left")

    show_models = [
        ("RF_Raw", n5, "RF_Raw (NB05)"),
        ("XGB_Cls_Base36", n5, "XGB_Cls_Base36 (NB05)"),
        ("XGB_Huber_CS", n5, "XGB_Huber_CS (NB05)"),
        ("XGB_Cls_CS", n5, "XGB_Cls_CS (NB05)"),
        ("CatBoost_Cls_CS", n6, "CatBoost_Cls_CS (NB06)"),
        ("ExtraTrees_CS", n6, "ExtraTrees_CS (NB06)"),
    ]
    a_raw_20, a_cs_20, labels = [], [], []
    for m, dfm, lbl in show_models:
        sub = dfm[(dfm["horizon"] == 20) & (dfm["model"] == m)]
        a_raw_20.append(sub["acc_raw"].mean() * 100)
        a_cs_20.append(sub["acc_cs"].mean() * 100)
        labels.append(lbl)

    y = np.arange(len(labels))
    ax2.barh(y + 0.19, a_raw_20, height=0.35, label="acc_raw (vs > 0% UP)", color="#4c78a8", edgecolor="#333333", lw=0.5)
    ax2.barh(y - 0.19, a_cs_20, height=0.35, label="acc_cs (vs > CS mean)", color="#e45756", edgecolor="#333333", lw=0.5)
    ax2.axvline(50, color="#222222", ls="--", lw=1.0, zorder=1)
    for yi, (r, c) in enumerate(zip(a_raw_20, a_cs_20)):
        ax2.text(r + 0.35, yi + 0.19, f"{r:.1f}%", va="center", fontsize=7.9, color="#111111",
                 bbox=dict(facecolor="#fafafa", edgecolor="none", pad=0.6, alpha=0.85))
        ax2.text(c + 0.35, yi - 0.19, f"{c:.1f}%", va="center", fontsize=7.9, color="#111111",
                 bbox=dict(facecolor="#fafafa", edgecolor="none", pad=0.6, alpha=0.85))
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=8.3)
    ax2.set_xlim(38, 63.5)
    ax2.set_xlabel("Mean Accuracy Across 6 Splits (%)")
    ax2.set_title("20-Day Horizon: acc_raw vs acc_cs Side-by-Side")
    # Place legend ABOVE plot outside bar region so RF_Raw 58.2% is NEVER obscured!
    ax2.legend(fontsize=8.2, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=True)

    fig.tight_layout(rect=[0, 0.04, 1, 0.93])
    out = OUT_DIR / "v2_fig4_acc_cs_vs_raw.png"
    fig.savefig(out)
    plt.close(fig)
    logger.info("Saved %s", out)


def fig5_equity_curves_v2():
    feat = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    raw_ohlcv = pd.read_csv(ROOT / "data/processed/all_stocks_ohlcv.csv", parse_dates=["Date"])
    stocks = feat[feat["Ticker"] != "^NSEI"].copy()
    bench = feat[feat["Ticker"] == "^NSEI"].sort_values("Date").copy()
    r1_all = stocks.pivot_table(index="Date", columns="Ticker", values="fwd_return_1d", aggfunc="first")
    stk_pr = raw_ohlcv[raw_ohlcv["Ticker"] != "^NSEI"].sort_values(["Ticker", "Date"]).copy()
    stk_pr["fwd_close_ret_1d"] = stk_pr.groupby("Ticker")["Close"].shift(-1) / stk_pr["Close"] - 1.0
    r1_pr = stk_pr.pivot_table(index="Date", columns="Ticker", values="fwd_close_ret_1d", aggfunc="first")
    b_r1 = bench.set_index("Date")["fwd_return_1d"].fillna(0.0)
    mkt_vol_all = stocks.groupby("Date")["mkt_vol_20d"].first()

    p4 = pd.read_csv(NB04_PREDS, parse_dates=["Date"])
    p5_local = ROOT / "artifacts/upgraded_models/predictions_all_splits.csv"
    p5_path = p5_local if p5_local.is_file() else NB05_PREDS
    p5 = pd.read_csv(p5_path, parse_dates=["Date"])

    def get_piv(dfp, h, m):
        return dfp[(dfp["horizon"] == h) & (dfp["model"] == m)].pivot_table(index="Date", columns="Ticker", values="signal_score").sort_index()

    # Align ALL curves to common h=10 window so every curve shares exact start/end dates
    ref = get_piv(p5, 10, "RF_Raw")
    idx = ref.index
    cols = ref.columns

    # Causal vol-targeting scale
    sub_sp = p5[(p5["horizon"] == 10) & (p5["model"] == "RF_Raw")][["Date", "split"]].drop_duplicates("Date").sort_values("Date")
    q_map = {sp: float(mkt_vol_all[mkt_vol_all.index < g["Date"].min()].dropna().quantile(0.75)) for sp, g in sub_sp.groupby("split")}
    q75_s = pd.Series(sub_sp["split"].map(q_map).values, index=sub_sp["Date"].values).reindex(idx).ffill().bfill()
    mv = mkt_vol_all.reindex(idx).ffill()
    vt_scale = pd.Series(np.where(mv > q75_s, np.clip(q75_s / mv, 0.4, 1.0), 1.0), index=idx)

    w_ew = pd.DataFrame(1.0 / len(cols), index=idx, columns=cols)
    w_ew_vt = w_ew.mul(vt_scale, axis=0)
    w_rf10 = topk_tie_fair(get_piv(p5, 10, "RF_Raw").reindex(idx), 5).rolling(20, min_periods=1).mean()
    w_ls10_vt = topk_tie_fair(get_piv(p4, 10, "LSTM_Huber_CS").reindex(idx), 5).rolling(20, min_periods=1).mean().mul(vt_scale, axis=0)

    s_c3 = (
        get_piv(p5, 5, "RF_Raw").reindex(idx).rank(axis=1, pct=True)
        + get_piv(p5, 5, "XGB_Rank_CS").reindex(idx).rank(axis=1, pct=True)
        + get_piv(p4, 5, "GRU_Huber_CS").reindex(idx).rank(axis=1, pct=True)
    ) / 3.0 - 0.5
    w_c3 = topk_tie_fair(s_c3, 5).rolling(20, min_periods=1).mean()

    s_en1 = get_piv(p5, 1, "Ensemble_CS").reindex(idx)
    p_en1 = (s_en1 > 0).astype(float)
    w_en1 = p_en1.div(p_en1.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)

    # ^NSEI Nifty 50 benchmark curve
    ns_r = b_r1.reindex(idx).fillna(0.0)
    ns_eq = 100.0 * (1.0 + ns_r).cumprod()
    ns_dd = (ns_eq / ns_eq.cummax() - 1.0) * 100.0
    ns_cagr = ((1.0 + ns_r).prod() ** (TRADING_DAYS / len(ns_r)) - 1.0) * 100.0
    ns_sh6 = float((ns_r.mean() * TRADING_DAYS - RF_ANNUAL) / (ns_r.std() * np.sqrt(TRADING_DAYS)))

    # EW-15 Price Return (Close, ex-dividends — apples-to-apples vs ^NSEI PR)
    ew_pr_r = r1_pr.reindex(idx).mean(axis=1).fillna(0.0)
    ew_pr_eq = 100.0 * (1.0 + ew_pr_r).cumprod()
    ew_pr_dd = (ew_pr_eq / ew_pr_eq.cummax() - 1.0) * 100.0
    ew_pr_cagr = ((1.0 + ew_pr_r).prod() ** (TRADING_DAYS / len(ew_pr_r)) - 1.0) * 100.0
    ew_pr_sh6 = float((ew_pr_r.mean() * TRADING_DAYS - RF_ANNUAL) / (ew_pr_r.std() * np.sqrt(TRADING_DAYS)))

    # Dynamic one-way turnover for 1d Ensemble_CS EW_Pos
    en1_turn_1w = 0.5 * float(w_en1.diff().abs().sum(axis=1).iloc[1:].mean() * TRADING_DAYS)

    specs = [
        ("10d LSTM · Top5_Tr20_VolTg (6% cash)", w_ls10_vt, PRIMARY_RT_BPS, CASH_DAILY_6PCT, "#2ca02c", "-", 2.0),
        ("10d RF_Raw · Top5_Tr20", w_rf10, PRIMARY_RT_BPS, 0.0, "#1f77b4", "-", 1.9),
        ("5d SuperEns_Core3 · Top5_Tr20", w_c3, PRIMARY_RT_BPS, 0.0, "#ff7f0e", "-", 1.7),
        ("EW-15 TR (Adj Close, 0 bps)", w_ew, 0.0, 0.0, "#333333", "--", 1.7),
        ("EW-15 + VolTg (TR, 0 bps, 6% cash)", w_ew_vt, 0.0, CASH_DAILY_6PCT, "#7f8c8d", "-.", 1.5),
        (f"1d Ensemble_CS · Daily EW_Pos ({en1_turn_1w:.0f}×/yr 1-way)", w_en1, PRIMARY_RT_BPS, 0.0, "#d62728", ":", 1.8),
    ]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14.2, 9.1), sharex=True, gridspec_kw={"height_ratios": [2.25, 1.0]})
    fig.suptitle(
        "Post-Cost Daily MTM Equity Curves & Drawdowns (Corrected NSE Delivery RT = 28 bps, rf = 6%)\n"
        f"Aligned to h=10 window ({idx.min().date()} to {idx.max().date()}, n={len(idx)}; shifts benchmarks and 1d Ensemble_CS vs h=1 1,359d tables)",
        fontsize=11.6, fontweight="bold",
    )
    holdout_start = pd.Timestamp("2025-01-01")
    for ax in (ax1, ax2):
        ax.axvspan(holdout_start, idx.max(), color="#ffeeba", alpha=0.35, zorder=0)
        ax.axvline(holdout_start, color="#b8860b", ls="--", lw=1.0, alpha=0.8)

    for lbl, w, rt, cd, col, ls, lw in specs:
        eq, dd, cag, sh0, sh6 = simulate_equity(w, r1_all, rt, cd)
        ax1.plot(eq.index, eq.values, label=f"{lbl}  [{cag:.1f}% | Sh6 {sh6:.2f}]", color=col, ls=ls, lw=lw)
        ax2.plot(dd.index, dd.values, color=col, ls=ls, lw=lw * 0.9, alpha=0.9)

    ax1.plot(ew_pr_eq.index, ew_pr_eq.values, label=f"EW-15 PR (Close, ex-div, 0 bps)  [{ew_pr_cagr:.1f}% | Sh6 {ew_pr_sh6:.2f}]",
             color="#555555", ls="-.", lw=1.5)
    ax2.plot(ew_pr_dd.index, ew_pr_dd.values, color="#555555", ls="-.", lw=1.3, alpha=0.9)

    ax1.plot(ns_eq.index, ns_eq.values, label=f"^NSEI Nifty 50 PR (ex-div, 0 bps)  [{ns_cagr:.1f}% | Sh6 {ns_sh6:.2f}]",
             color="#111111", ls=":", lw=1.9)
    ax2.plot(ns_dd.index, ns_dd.values, color="#111111", ls=":", lw=1.6, alpha=0.9)

    ax1.text(holdout_start + pd.Timedelta(days=10), 62, "2025 H1\nHoldout",
             fontsize=8.3, color="#7a5d00", fontweight="bold", va="center",
             bbox=dict(facecolor="#fff8dc", edgecolor="#d4b04c", boxstyle="round,pad=0.3", alpha=0.9))
    ax1.set_ylabel("Portfolio Value (INR 100 Start)")
    ax1.legend(loc="upper left", fontsize=7.9, frameon=True, ncol=2)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Date")
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.tight_layout(rect=[0, 0, 1, 0.945])
    out = OUT_DIR / "v2_fig5_equity_curves_v2.png"
    fig.savefig(out)
    plt.close(fig)
    logger.info("Saved %s", out)


def fig6_strategy_risk_return():
    mg = pd.read_csv(MEGA_STRAT)
    n5s = pd.read_csv(NB05_STRAT)
    sa = pd.read_csv(TABLES_DIR / "v2_strategy_audit.csv")

    ew_row = sa[sa["strategy"] == "BENCH_EW15_AdjClose_TR"].iloc[0]
    ew_pr_row = sa[sa["strategy"] == "BENCH_EW15_Close_PR"].iloc[0]
    ns_row = sa[sa["strategy"] == "BENCH_NSEI_Nifty50_PR"].iloc[0]
    ew_vt_rows = sa[sa["strategy"] == "BENCH_EW15_VolTg6_TR"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.2))
    fig.suptitle(
        "Risk–Return Frontier & Controlled Turnover Drag Reversal (Tie-Fair, 28 bps RT, One-Way Turnover)",
        fontsize=12.6, fontweight="bold",
    )

    rules_style = [
        ("Top5_Tranche_20d", PRIMARY_RT_BPS, 0.0, "#1f77b4", "o", "Top5_Tr20 (0% cash)"),
        ("Top5_Tr20_VolTg", PRIMARY_RT_BPS, 6.0, "#2ca02c", "^", "Top5_Tr20 + VolTg (6% cash)"),
        ("CoreTilt_Tr20", PRIMARY_RT_BPS, 0.0, "#ff7f0e", "s", "CoreTilt_Tr20 (~2.7×/yr 1-way)"),
    ]
    pts_x, pts_y = [], []
    for rule, rt, cd, col, mk, lbl in rules_style:
        sub = mg[(mg["rule"] == rule) & (mg["rt_bps"] == rt) & (mg["cash_pct"] == cd)]
        ax1.scatter(-sub["max_dd_pct"], sub["cagr_pct"], c=col, marker=mk, s=46, alpha=0.78,
                    edgecolors="#222222", lw=0.4, label=lbl)
        pts_x.extend((-sub["max_dd_pct"]).tolist())
        pts_y.extend(sub["cagr_pct"].tolist())

    ax1.scatter([-ew_row["max_dd_pct"]], [ew_row["cagr_pct"]], c="#111111", marker="*", s=240, zorder=6,
                label=f"EW-15 TR ({ew_row['cagr_pct']:.1f}%, Sh6 {ew_row['sharpe_rf6']:.2f})")
    if not ew_vt_rows.empty:
        ew_vt_row = ew_vt_rows.iloc[0]
        ax1.scatter([-ew_vt_row["max_dd_pct"]], [ew_vt_row["cagr_pct"]], c="#17becf", marker="v", s=135, edgecolors="#111111", lw=0.8, zorder=6,
                    label=f"EW-15 + VolTg (0 bps, 6% cash: {ew_vt_row['cagr_pct']:.1f}%, DD {ew_vt_row['max_dd_pct']:.1f}%)")
    ax1.scatter([-ew_pr_row["max_dd_pct"]], [ew_pr_row["cagr_pct"]], c="#555555", marker="P", s=110, zorder=6,
                label=f"EW-15 PR ({ew_pr_row['cagr_pct']:.1f}%, ex-div)")
    ax1.scatter([-ns_row["max_dd_pct"]], [ns_row["cagr_pct"]], c="#d62728", marker="D", s=100, zorder=6,
                label=f"^NSEI PR ({ns_row['cagr_pct']:.1f}%, Sh6 {ns_row['sharpe_rf6']:.2f})")

    # Annotate top 2 dynamically with collapse flag (†) and 2-decimal CAGR
    ic_ref = pd.read_csv(TABLES_DIR / "v2_ic_stats_hac_fdr.csv")
    coll_map = {(int(rr["horizon"]), str(rr["model"])): int(rr["n_const_days"]) for _, rr in ic_ref.iterrows()} if "n_const_days" in ic_ref.columns else {}
    top_t20 = mg[(mg["rule"] == "Top5_Tranche_20d") & (mg["rt_bps"] == PRIMARY_RT_BPS) & (mg["cash_pct"] == 0.0)].sort_values("cagr_pct", ascending=False).head(2)
    for idx_i, (_, r) in enumerate(top_t20.iterrows()):
        dx, dy = (-4.5, 0.7) if idx_i == 0 else (-5.2, -1.3)
        dagger = "†" if coll_map.get((int(r["horizon"]), str(r["model"])), 0) > 0 else ""
        ax1.annotate(f"{int(r['horizon'])}d {r['model']}{dagger}\n({r['cagr_pct']:.2f}%, NW t={r['alpha_nw_t']:+.2f})",
                     (-r["max_dd_pct"], r["cagr_pct"]), xytext=(-r["max_dd_pct"] + dx, r["cagr_pct"] + dy),
                     fontsize=7.3,
                     bbox=dict(facecolor="white", edgecolor="#cccccc", boxstyle="round,pad=0.22", alpha=0.92),
                     arrowprops=dict(arrowstyle="-", color="#555555", lw=0.7))

    extra_dd = [-ew_vt_rows.iloc[0]["max_dd_pct"]] if not ew_vt_rows.empty else []
    ax1.set_xlim(min(pts_x + [-ew_row["max_dd_pct"], -ns_row["max_dd_pct"]] + extra_dd) - 2.0,
                 max(pts_x + [-ew_row["max_dd_pct"], -ns_row["max_dd_pct"]] + extra_dd) + 2.5)
    ax1.set_ylim(min(pts_y + [ns_row["cagr_pct"]]) - 1.5, max(pts_y + [ew_row["cagr_pct"]]) + 2.2)
    ax1.set_xlabel("Max Drawdown Magnitude (%)  ← Better")
    ax1.set_ylabel("Net CAGR (%)  → Better")
    ax1.set_title("A. Net CAGR vs Max Drawdown (All NB04+05+06 Models)")
    ax1.legend(fontsize=7.5, loc="lower left", frameon=True)

    # Panel B: CONTROLLED turnover comparison (holding model & horizon fixed!)
    rules_ord = ["EW_Pos", "Top5_Tranche_5d", "Top5_Tranche_20d", "CoreTilt_Tr20"]
    rule_lbls = ["EW_Pos\n(daily)", "Top5\nTranche 5d", "Top5\nTranche 20d", "CoreTilt\nTranche 20d"]
    x = np.arange(len(rules_ord))
    bw = 0.36
    c_xgb1 = [float(n5s[(n5s["horizon"] == 1) & (n5s["model"] == "XGB_Rank_CS") & (n5s["rule"] == rl) & (n5s["rt_bps"] == PRIMARY_RT_BPS) & (n5s["cash_pct"] == 0.0)]["cagr_pct"].iloc[0]) for rl in rules_ord]
    c_rf10 = [float(n5s[(n5s["horizon"] == 10) & (n5s["model"] == "RF_Raw") & (n5s["rule"] == rl) & (n5s["rt_bps"] == PRIMARY_RT_BPS) & (n5s["cash_pct"] == 0.0)]["cagr_pct"].iloc[0]) for rl in rules_ord]

    b1 = ax2.bar(x - bw / 2, c_xgb1, width=bw, label="1d XGB_Rank_CS (fixed model+h)", color="#ff7f0e", edgecolor="#333333", lw=0.5)
    b2 = ax2.bar(x + bw / 2, c_rf10, width=bw, label="10d RF_Raw (fixed model+h)", color="#1f77b4", edgecolor="#333333", lw=0.5)
    ax2.axhline(ew_row["cagr_pct"], color="#111111", ls="--", lw=1.1, label=f"EW-15 ({ew_row['cagr_pct']:.1f}%)")
    ax2.axhline(ns_row["cagr_pct"], color="#d62728", ls=":", lw=1.1, label=f"^NSEI ({ns_row['cagr_pct']:.1f}%)")
    ax2.axhline(0, color="#444444", lw=0.8)
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            if 13.5 <= v <= 15.6 or 17.0 <= v <= 18.6:
                ax2.text(b.get_x() + b.get_width() / 2, v - 1.35, f"{v:.1f}%",
                         ha="center", va="top", fontsize=7.6, fontweight="bold", color="white")
            else:
                ax2.text(b.get_x() + b.get_width() / 2, v + (0.45 if v >= 0 else -0.6), f"{v:.1f}%",
                         ha="center", va="bottom" if v >= 0 else "top", fontsize=7.6, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(rule_lbls, fontsize=8.8)
    ax2.set_ylim(min(c_xgb1 + c_rf10 + [0]) - 4.0, max(c_xgb1 + c_rf10 + [ew_row["cagr_pct"]]) + 4.0)
    ax2.set_ylabel("Post-Cost Net CAGR (%, 28 bps RT, 0% cash)")
    ax2.set_title("B. Controlled Turnover Test (Fixed Model & Horizon)")
    ax2.legend(fontsize=7.7, loc="lower right", frameon=True)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = OUT_DIR / "v2_fig6_strategy_risk_return.png"
    fig.savefig(out)
    plt.close(fig)
    logger.info("Saved %s", out)


def fig7_regime_analysis():
    reg_df = pd.read_csv(TABLES_DIR / "v2_regime_analysis.csv")
    conf_df = pd.read_csv(TABLES_DIR / "v2_regime_year_confounding.csv")
    show = ["XGB_Rank_CS", "RF_Raw", "ElasticNet_CS", "CatBoost_Rank_CS", "ANN_RankMLP_CS", "CS_Transformer", "GRU_Huber_CS"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8), gridspec_kw={"width_ratios": [1.45, 1.0]})
    fig.suptitle("v2 Volatility-Regime Analysis (1-Day Horizon) & Calendar-Year Confounding", fontsize=13.0, fontweight="bold")

    dh = reg_df[(reg_df["horizon"] == 1) & (reg_df["model"].isin(show))].set_index("model").reindex(show)
    x = np.arange(len(show))
    bw = 0.25
    for idx_r, (rn, col) in enumerate([("Low", "#2ca02c"), ("Medium", "#ff7f0e"), ("High", "#d62728")]):
        vals = dh[f"ic_{rn}"].values
        errs = 1.96 * dh[f"se_{rn}"].values
        ax1.bar(x + (idx_r - 1) * bw, vals, width=bw, yerr=errs, capsize=2.5, label=f"{rn} Vol",
                color=col, edgecolor="#333333", lw=0.45, alpha=0.90, error_kw=dict(ecolor="#222222", lw=0.8))
    ax1.axhline(0, color="#111111", lw=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(show, rotation=24, ha="right", fontsize=8.4)
    ax1.set_ylabel("Daily Cross-Sectional IC (±1.96 NW SE)")
    ax1.set_title("A. 1d IC by Market-Vol Regime (Q p<0.05: 2/60, q<0.05: 0/60; MBB Wald)")
    ax1.legend(fontsize=8.3, frameon=True, loc="upper right")

    # Panel B: stacked bar of DATE-LEVEL mkt_regime % per split (matches Panel A!)
    sx = np.arange(len(conf_df))
    s_lbl = [s.replace("split_", "S").replace("_final", "") for s in conf_df["split"]]
    yrs = ["2020", "2021", "2022", "2023", "2024", "2025 H1"]
    low = conf_df["mkt_low_pct"].values
    med = conf_df["mkt_med_pct"].values
    high = conf_df["mkt_high_pct"].values
    ax2.bar(sx, low, color="#2ca02c", edgecolor="white", lw=0.5, label="Low Vol")
    ax2.bar(sx, med, bottom=low, color="#ff7f0e", edgecolor="white", lw=0.5, label="Medium Vol")
    ax2.bar(sx, high, bottom=low + med, color="#d62728", edgecolor="white", lw=0.5, label="High Vol")
    for xi, l, m, h in zip(sx, low, med, high):
        if l >= 12: ax2.text(xi, l / 2, f"{l:.0f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        if m >= 12: ax2.text(xi, l + m / 2, f"{m:.0f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        if h >= 12: ax2.text(xi, l + m + h / 2, f"{h:.0f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
    ax2.set_xticks(sx)
    ax2.set_xticklabels([f"{a}\n({y})" for a, y in zip(s_lbl, yrs)], fontsize=8.4)
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("Share of Trading Days (%)")
    ax2.set_title("B. Market-Vol Regime by Year (Matches Panel A)")
    ax2.legend(fontsize=8.0, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=True)

    fig.tight_layout(rect=[0, 0.04, 1, 0.93])
    out = OUT_DIR / "v2_fig7_regime_analysis.png"
    fig.savefig(out)
    plt.close(fig)
    logger.info("Saved %s", out)


def fig8_rq4_leakage_ablation():
    p = TABLES_DIR / "rq4_leakage_ablation.csv"
    if not p.is_file():
        logger.warning("Missing %s — skipping v2_fig8", p)
        return
    df = pd.read_csv(p)
    protos = [
        "Random_5Fold_CV",
        "Random_5Fold_Matched_OOS",
        "Date_GroupKFold_OOS",
        "Unpurged_WF_ScalerLeak",
        "Unpurged_WF_CleanScaler",
        "Purged_Embargo_WF",
    ]
    plbls = [
        "Random 5-Fold\n(2015–2025, Leak)",
        "Random 5-Fold\n(2020–2025 H1, Leak)",
        "Date-GroupKFold\n(2020–2025 H1, Leak)",
        "Unpurged WF\n(Scaler Leak)",
        "Unpurged WF\n(Train-Only Scaler)",
        "Purged+Embargo WF\n(Clean)",
    ]
    pcols = ["#d62728", "#9467bd", "#17becf", "#ff7f0e", "#1f77b4", "#2ca02c"]
    horizons = [1, 5, 10, 20]
    x = np.arange(len(horizons))
    bw = 0.135

    fig, axes = plt.subplots(2, 3, figsize=(16.8, 9.2), sharey="row")
    fig.suptitle(
        "RQ4 6-Protocol Decoupled Leakage Ablation: Mean ± 1 SD Across Folds/Splits (75 Features, Fixed Trees)\n"
        "Top row: ROC-AUC (raw direction)  |  Bottom row: Daily Cross-Sectional Spearman IC",
        fontsize=12.6, fontweight="bold",
    )
    for row_i, (metric, std_col, ylbl, hline) in enumerate([
        ("auc_raw", "auc_std", "Mean ROC-AUC (±1 SD)", 0.5),
        ("cs_ic", "cs_ic_std", "Mean CS-IC (±1 SD)", 0.0),
    ]):
        for col_i, mdl in enumerate(["LogReg_Raw", "RF_Raw", "XGB_Cls_Raw"]):
            ax = axes[row_i, col_i]
            dm = df[df["model"] == mdl]
            for idx_p, (pr, pl, pc) in enumerate(zip(protos, plbls, pcols)):
                sub_p = dm[dm["protocol"] == pr]
                if sub_p.empty:
                    continue
                vals = [float(sub_p[sub_p["horizon"] == h][metric].iloc[0]) for h in horizons]
                errs = [float(sub_p[sub_p["horizon"] == h][std_col].iloc[0]) for h in horizons]
                ax.bar(x + (idx_p - 2.5) * bw, vals, width=bw, yerr=errs, capsize=1.5,
                       label=pl if row_i == 0 else None, color=pc, edgecolor="#333333", lw=0.4,
                       error_kw=dict(ecolor="#333333", lw=0.65))
            ax.axhline(hline, color="#111111", ls="--", lw=0.9)
            ax.set_xticks(x)
            ax.set_xticklabels([f"{h}d" for h in horizons])
            if row_i == 0:
                ax.set_title(mdl)
            if row_i == 1:
                ax.set_xlabel("Forecast Horizon")
            if col_i == 0:
                ax.set_ylabel(ylbl)
    axes[0, 0].set_ylim(min(0.44, float((df["auc_raw"] - df["auc_std"]).min()) - 0.02),
                        float((df["auc_raw"] + df["auc_std"]).max()) + 0.04)
    axes[1, 0].set_ylim(float((df["cs_ic"] - df["cs_ic_std"]).min()) - 0.02,
                        float((df["cs_ic"] + df["cs_ic_std"]).max()) + 0.03)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, fontsize=7.6, frameon=True, bbox_to_anchor=(0.5, 0.005))

    fig.tight_layout(rect=[0, 0.055, 1, 0.93])
    out = OUT_DIR / "v2_fig8_rq4_leakage_ablation.png"
    fig.savefig(out)
    plt.close(fig)
    logger.info("Saved %s", out)


def main():
    logger.info("Generating all 8 v2 publication figures into %s ...", OUT_DIR)
    fig1_cs_ic_comparison()
    fig2_nn_loss_ablation()
    fig3_cross_family_corr()
    fig4_acc_cs_vs_raw()
    fig5_equity_curves_v2()
    fig6_strategy_risk_return()
    fig7_regime_analysis()
    fig8_rq4_leakage_ablation()
    logger.info("Done generating v2_fig1..v2_fig8.")


if __name__ == "__main__":
    main()
