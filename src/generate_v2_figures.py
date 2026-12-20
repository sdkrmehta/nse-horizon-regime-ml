"""
generate_v2_figures.py — Publication-grade 300-DPI figures for Track A (v2: NB 04 + 05 + 06 + Mega Ensemble)
Preserves original Track B (v1) fig1-fig8 untouched so build_html_report.py stays intact.

Outputs (results/figures/):
  - v2_fig1_cs_ic_comparison.png     : CS-IC across horizons (1d/5d/10d/20d) & model families
  - v2_fig2_nn_loss_ablation.png     : Neural architecture & Huber vs IC+ListNet loss A/B test
  - v2_fig3_cross_family_corr.png    : Tabular vs Neural Spearman prediction rank correlation (1d, 10d)
  - v2_fig4_acc_cs_vs_raw.png        : Why acc_raw looks low for _CS models (base-rate skew diagnosis)
  - v2_fig5_equity_curves_v2.png     : Exact daily MTM equity curves & drawdowns (2020-2025 H1)
  - v2_fig6_strategy_risk_return.png : Risk-return frontier & turnover drag reversal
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "features_targets.csv"
NB04_PREDS = PROJECT_ROOT / "artifacts" / "upgraded_models" / "notebook-4" / "predictions_all_splits (1).csv"
NB05_DIR = PROJECT_ROOT / "artifacts" / "upgraded_models" / "notebook-5" / "upgraded_tabular_models_artifacts"
NB05_PREDS = NB05_DIR / "predictions_all_splits.csv"
NB05_SUM = NB05_DIR / "model_summary.csv"
NB06_DIR = PROJECT_ROOT / "artifacts" / "upgraded_models" / "notebook-6"
NB06_SUM = NB06_DIR / "model_summary.csv"
CF_SUM = PROJECT_ROOT / "artifacts" / "upgraded_models" / "cross_family_summary.csv"
MEGA_DIR = PROJECT_ROOT / "artifacts" / "upgraded_models" / "mega_ensemble"
MEGA_SUM = MEGA_DIR / "mega_summary.csv"
MEGA_CORR = MEGA_DIR / "mega_rank_corr.csv"
MEGA_STRAT = MEGA_DIR / "mega_strategy_grid.csv"
CF_STRAT = PROJECT_ROOT / "artifacts" / "upgraded_models" / "cross_family_strategy_grid.csv"
NB05_STRAT = PROJECT_ROOT / "artifacts" / "upgraded_models" / "notebook-5" / "strategy_grid.csv"
OUT_DIR = PROJECT_ROOT / "results" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TRADING_DAYS = 252
CASH_DAILY_6PCT = 0.06 / TRADING_DAYS

# Clean publication styling
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
    "axes.edgecolor": "#cccccc",
    "axes.grid": True,
    "grid.color": "#e4e4e4",
    "grid.linewidth": 0.7,
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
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
    "Ensemble": "#17becf",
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
    if name in {"ANN_ResMLP_CS", "ANN_RankMLP_CS", "TCN_CS", "CS_Transformer"}:
        return "ANN/DL (NB06)"
    return "Ensemble"


def build_unified_summary() -> pd.DataFrame:
    """Combine NB04, NB05, NB06, cross-family, and mega summaries without duplicates."""
    n5 = pd.read_csv(NB05_SUM)[["horizon", "model", "cs_ic_all", "adj_t_all", "cs_ic_20_24", "cs_ic_25H1", "splits_pos", "auc_cs"]]
    n6 = pd.read_csv(NB06_SUM)[["horizon", "model", "cs_ic_all", "adj_t_all", "cs_ic_20_24", "cs_ic_25H1", "splits_pos", "auc_cs"]]
    cf = pd.read_csv(CF_SUM)[["horizon", "model", "cs_ic_all", "adj_t_all", "cs_ic_20_24", "cs_ic_25H1", "splits_pos", "auc_cs"]]
    mg = pd.read_csv(MEGA_SUM)[["horizon", "model", "cs_ic_all", "adj_t_all", "cs_ic_20_24", "cs_ic_25H1", "splits_pos", "auc_cs"]]
    # Priority: keep NB05/NB06/CF base rows, then append new ensembles from MG
    comb = pd.concat([n5, n6, cf, mg], ignore_index=True)
    comb = comb.drop_duplicates(subset=["horizon", "model"], keep="first")
    return comb


def fig1_cs_ic_comparison(uni: pd.DataFrame):
    keep_models = [
        "Reversal2d", "Ridge_CS", "ElasticNet_CS",
        "RF_Raw", "ExtraTrees_CS", "XGB_Rank_CS", "XGB_Huber_CS", "CatBoost_Rank_CS", "CatBoost_Cls_CS",
        "GRU_Huber_CS", "LSTM_Huber_CS", "ANN_ResMLP_CS", "ANN_RankMLP_CS", "TCN_CS", "CS_Transformer",
        "SuperEns_TabTop", "SuperEns_Core3", "Mega_TabOnly", "Mega_AllCore", "OOS_PosRidge_Stack",
    ]
    sub = uni[uni["model"].isin(keep_models)].copy()
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.5))
    fig.suptitle(
        "Cross-Sectional Spearman Rank IC Across Horizons (v2: Notebooks 04 + 05 + 06, 2020–2025 H1)",
        fontsize=14, fontweight="bold", y=0.995,
    )

    for ax, h in zip(axes.flat, [1, 5, 10, 20]):
        dh = sub[sub["horizon"] == h].dropna(subset=["cs_ic_all"]).sort_values("cs_ic_all", ascending=True)
        colors = [FAMILY_COLORS[model_family(m)] for m in dh["model"]]
        y = np.arange(len(dh))
        ax.barh(y, dh["cs_ic_all"], color=colors, edgecolor="#444444", linewidth=0.4, height=0.72, alpha=0.92)
        ax.axvline(0.0, color="#222222", linewidth=1.0)
        # Annotate exact IC and splits positive
        max_abs = max(abs(dh["cs_ic_all"].min()), abs(dh["cs_ic_all"].max()), 0.03)
        ax.set_xlim(-0.008 if dh["cs_ic_all"].min() >= 0 else dh["cs_ic_all"].min() - 0.012, max_abs + 0.018)
        for yi, (_, row) in enumerate(dh.iterrows()):
            val = row["cs_ic_all"]
            xpos = val + 0.0009 if val >= 0 else val - 0.0009
            ha = "left" if val >= 0 else "right"
            ax.text(xpos, yi, f"{val:+.4f} ({row['splits_pos']})", va="center", ha=ha, fontsize=7.6, color="#222222")
        ax.set_yticks(y)
        ax.set_yticklabels(dh["model"], fontsize=8.3)
        ax.set_title(f"{h}-Day Horizon  |  Best: {dh.iloc[-1]['model']} ({dh.iloc[-1]['cs_ic_all']:+.4f}, t={dh.iloc[-1]['adj_t_all']:+.2f})")
        ax.set_xlabel("Pooled Daily Cross-Sectional Spearman IC")

    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="#444444", lw=0.4) for c in FAMILY_COLORS.values()]
    fig.legend(handles, list(FAMILY_COLORS.keys()), loc="lower center", ncol=8, frameon=True,
               fontsize=8.5, bbox_to_anchor=(0.5, -0.015))
    fig.tight_layout(rect=[0, 0.02, 1, 0.975])
    out = OUT_DIR / "v2_fig1_cs_ic_comparison.png"
    fig.savefig(out)
    plt.close(fig)
    logger.info("Saved %s", out)


def fig2_nn_loss_ablation(uni: pd.DataFrame):
    models = [
        ("LSTM_Huber_CS", "LSTM (Huber, NB04)", "#9467bd"),
        ("GRU_Huber_CS", "GRU (Huber, NB04)", "#6b3fa0"),
        ("TCN_CS", "TCN (IC+ListNet, NB06)", "#8c564b"),
        ("CS_Transformer", "CS-Transformer (IC+LN, NB06)", "#17becf"),
        ("ANN_ResMLP_CS", "ResMLP (Huber ctrl, NB06)", "#ff9896"),
        ("ANN_RankMLP_CS", "ResMLP (IC+ListNet, NB06)", "#d62728"),
    ]
    horizons = [1, 5, 10, 20]
    x = np.arange(len(horizons))
    w = 0.135

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6), gridspec_kw={"width_ratios": [1.55, 1.0]})
    fig.suptitle("Neural Architecture & Loss Function Ablation (Controlled Walk-Forward OOS)", fontsize=13.5, fontweight="bold")

    for i, (m, lbl, col) in enumerate(models):
        vals = [float(uni[(uni["horizon"] == h) & (uni["model"] == m)]["cs_ic_all"].iloc[0]) for h in horizons]
        bars = ax1.bar(x + (i - 2.5) * w, vals, width=w, label=lbl, color=col, edgecolor="#333333", linewidth=0.45)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.0007, f"{v:.3f}", ha="center", va="bottom",
                     fontsize=6.5, rotation=90)
    ax1.axhline(0, color="#222222", lw=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{h}d" for h in horizons], fontsize=10.5)
    ax1.set_ylim(0, 0.039)
    ax1.set_ylabel("Pooled Daily Cross-Sectional IC")
    ax1.set_title("All Neural Architectures Across Horizons")
    ax1.legend(fontsize=7.8, loc="upper left", ncol=2, frameon=True)

    # Right panel: clean A/B delta (ANN_RankMLP_CS minus ANN_ResMLP_CS — IDENTICAL backbone!)
    huber_v = np.array([float(uni[(uni["horizon"] == h) & (uni["model"] == "ANN_ResMLP_CS")]["cs_ic_all"].iloc[0]) for h in horizons])
    rank_v = np.array([float(uni[(uni["horizon"] == h) & (uni["model"] == "ANN_RankMLP_CS")]["cs_ic_all"].iloc[0]) for h in horizons])
    diff_v = rank_v - huber_v
    cols_d = ["#2ca02c" if d >= 0 else "#d62728" for d in diff_v]
    bars2 = ax2.bar(x, diff_v, width=0.52, color=cols_d, edgecolor="#333333", linewidth=0.6)
    ax2.axhline(0, color="#222222", lw=1.0)
    for b, d in zip(bars2, diff_v):
        va = "bottom" if d >= 0 else "top"
        off = 0.00045 if d >= 0 else -0.00045
        ax2.text(b.get_x() + b.get_width() / 2, d + off, f"{d:+.4f}", ha="center", va=va, fontsize=9, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{h}d" for h in horizons], fontsize=10.5)
    ax2.set_ylim(-0.0155, 0.0155)
    ax2.set_ylabel("Δ CS-IC (Ranking Loss − Huber Loss)")
    ax2.set_title("Controlled A/B: Same 13,633-Param ResMLP Backbone")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = OUT_DIR / "v2_fig2_nn_loss_ablation.png"
    fig.savefig(out)
    plt.close(fig)
    logger.info("Saved %s", out)


def fig3_cross_family_corr():
    cdf = pd.read_csv(MEGA_CORR)
    tab_order = ["RF_Raw", "XGB_Rank_CS", "XGB_Huber_CS", "LGBM_Cls_CS", "ExtraTrees_CS", "CatBoost_Rank_CS", "CatBoost_Cls_CS", "Ridge_CS", "ElasticNet_CS"]
    nn_order = ["LSTM_Huber_CS", "GRU_Huber_CS", "TCN_CS", "ANN_ResMLP_CS", "ANN_RankMLP_CS", "CS_Transformer"]

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.2), sharey=True)
    fig.suptitle("Cross-Family Prediction Diversity: Tabular vs Neural Rank Correlation (lower = more diverse)",
                 fontsize=13, fontweight="bold")

    im = None
    for ax, h in zip(axes, [1, 10]):
        piv = cdf[cdf["horizon"] == h].pivot(index="model_a", columns="model_b", values="rank_corr")
        mat = piv.loc[tab_order, nn_order].values
        im = ax.imshow(mat, cmap="YlOrRd", vmin=0.20, vmax=0.80, aspect="auto")
        ax.set_xticks(np.arange(len(nn_order)))
        ax.set_xticklabels(nn_order, rotation=28, ha="right", fontsize=8.5)
        ax.set_yticks(np.arange(len(tab_order)))
        ax.set_yticklabels(tab_order, fontsize=8.8)
        ax.set_title(f"{h}-Day Horizon")
        ax.grid(False)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat[i, j]
                tc = "white" if v >= 0.62 else "#111111"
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
    n5 = pd.read_csv(NB05_DIR / "results_all_splits.csv")
    n6 = pd.read_csv(NB06_DIR / "results_all_splits.csv")

    # Compute exact base rates from dataset
    df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    stk = df[df["Ticker"] != "^NSEI"]
    horizons = [1, 5, 10, 20]
    raw_up = [stk[f"fwd_label_{h}d"].mean() for h in horizons]
    cs_up = [stk[f"fwd_cs_label_{h}d"].mean() for h in horizons]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4))
    fig.suptitle("Why Raw Accuracy Looks Low for Cross-Sectional (_CS) Models", fontsize=13.5, fontweight="bold")

    # Panel 1: target base-rate skew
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
    ax1.set_title("Structural Skew: Market Drift vs Skewed Mean")
    ax1.legend(fontsize=8.2, frameon=True)

    # Panel 2: acc_raw vs acc_cs on 20d (clearest mismatch) + 1d comparison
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
    ax2.axvline(50, color="#222222", ls="--", lw=1.0)
    for yi, (r, c) in enumerate(zip(a_raw_20, a_cs_20)):
        ax2.text(r + 0.35, yi + 0.19, f"{r:.1f}%", va="center", fontsize=7.8,
                 bbox=dict(facecolor="#fafafa", edgecolor="none", pad=0.5, alpha=0.85))
        ax2.text(c + 0.35, yi - 0.19, f"{c:.1f}%", va="center", fontsize=7.8,
                 bbox=dict(facecolor="#fafafa", edgecolor="none", pad=0.5, alpha=0.85))
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=8.3)
    ax2.set_xlim(38, 63)
    ax2.set_xlabel("Mean Accuracy Across 6 Splits (%)")
    ax2.set_title("20-Day Horizon: acc_raw vs acc_cs Side-by-Side")
    ax2.legend(fontsize=8.2, loc="lower right", frameon=True)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = OUT_DIR / "v2_fig4_acc_cs_vs_raw.png"
    fig.savefig(out)
    plt.close(fig)
    logger.info("Saved %s", out)


def simulate_equity(weights: pd.DataFrame, r1: pd.DataFrame, rt_bps: float, cash_daily: float = 0.0) -> tuple[pd.Series, pd.Series]:
    r1_al = r1.reindex(weights.index)[weights.columns].fillna(0.0)
    gross = (weights * r1_al).sum(axis=1)
    gross_exp = weights.abs().sum(axis=1).clip(0.0, 1.0)
    cash_yld = (1.0 - gross_exp) * cash_daily
    turn = weights.diff().abs().sum(axis=1)
    turn.iloc[0] = weights.iloc[0].abs().sum()
    net = gross + cash_yld - (rt_bps / 10000.0 / 2.0) * turn
    eq = 100.0 * (1.0 + net).cumprod()
    dd = (eq / eq.cummax() - 1.0) * 100.0
    return eq, dd


def fig5_equity_curves_v2():
    feat = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    stocks = feat[feat["Ticker"] != "^NSEI"].copy()
    r1_all = stocks.pivot_table(index="Date", columns="Ticker", values="fwd_return_1d", aggfunc="first")
    mkt_vol_all = stocks.groupby("Date")["mkt_vol_20d"].first()

    p4 = pd.read_csv(NB04_PREDS, parse_dates=["Date"])
    p5 = pd.read_csv(NB05_PREDS, parse_dates=["Date"])

    def get_score_piv(dfp: pd.DataFrame, h: int, m: str) -> pd.DataFrame:
        sub = dfp[(dfp["horizon"] == h) & (dfp["model"] == m)]
        return sub.pivot_table(index="Date", columns="Ticker", values="signal_score", aggfunc="first").sort_index()

    def get_vol_q75(dfp: pd.DataFrame, h: int, m: str) -> pd.Series:
        sub = dfp[(dfp["horizon"] == h) & (dfp["model"] == m)][["Date", "split"]].drop_duplicates("Date").sort_values("Date")
        q_map = {}
        for sp, g in sub.groupby("split"):
            q_map[sp] = float(mkt_vol_all[mkt_vol_all.index < g["Date"].min()].dropna().quantile(0.75))
        return pd.Series(sub["split"].map(q_map).values, index=sub["Date"].values)

    ref_piv = get_score_piv(p5, 10, "RF_Raw")
    idx = ref_piv.index
    cols = ref_piv.columns
    q75_s = get_vol_q75(p5, 10, "RF_Raw").reindex(idx).ffill().bfill()
    mv = mkt_vol_all.reindex(idx).ffill()
    vt_scale = pd.Series(np.where(mv > q75_s, np.clip(q75_s / mv, 0.4, 1.0), 1.0), index=idx)

    # Benchmarks
    w_ew = pd.DataFrame(1.0 / len(cols), index=idx, columns=cols)
    w_ew_vt = w_ew.mul(vt_scale, axis=0)

    # 10d RF_Raw Top5_Tr20
    s_rf10 = get_score_piv(p5, 10, "RF_Raw").reindex(idx)
    sel_rf10 = s_rf10.rank(axis=1, ascending=False, method="first").le(5).astype(float)
    w_rf10 = sel_rf10.div(sel_rf10.sum(axis=1), axis=0).rolling(20, min_periods=1).mean()

    # 10d LSTM_Huber_CS Top5_Tr20_VolTg (6% cash)
    s_ls10 = get_score_piv(p4, 10, "LSTM_Huber_CS").reindex(idx)
    sel_ls10 = s_ls10.rank(axis=1, ascending=False, method="first").le(5).astype(float)
    w_ls10_vt = sel_ls10.div(sel_ls10.sum(axis=1), axis=0).rolling(20, min_periods=1).mean().mul(vt_scale, axis=0)

    # 5d SuperEns_Core3 Top5_Tr20 (RF_Raw + XGB_Rank_CS + GRU_Huber_CS equal-weight rank avg)
    s_rf5 = get_score_piv(p5, 5, "RF_Raw").reindex(idx).rank(axis=1, pct=True) - 0.5
    s_xg5 = get_score_piv(p5, 5, "XGB_Rank_CS").reindex(idx).rank(axis=1, pct=True) - 0.5
    s_gr5 = get_score_piv(p4, 5, "GRU_Huber_CS").reindex(idx).rank(axis=1, pct=True) - 0.5
    s_c3 = (s_rf5 + s_xg5 + s_gr5) / 3.0
    sel_c3 = s_c3.rank(axis=1, ascending=False, method="first").le(5).astype(float)
    w_c3 = sel_c3.div(sel_c3.sum(axis=1), axis=0).rolling(20, min_periods=1).mean()

    # High-turnover control: 1d Ensemble_CS EW_Pos (daily rebalancing)
    s_en1 = get_score_piv(p5, 1, "Ensemble_CS").reindex(idx)
    pos_en1 = (s_en1 > 0).astype(float)
    w_en1 = pos_en1.div(pos_en1.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)

    curves = [
        ("10d RF_Raw · Top5_Tr20 (22.3% | Sh 1.10)", w_rf10, 13.0, 0.0, "#1f77b4", "-", 2.0),
        ("5d SuperEns_Core3 · Top5_Tr20 (21.9% | Sh 1.10)", w_c3, 13.0, 0.0, "#ff7f0e", "-", 1.8),
        ("10d LSTM · Top5_Tr20_VolTg (21.4% | Sh 1.37)", w_ls10_vt, 13.0, CASH_DAILY_6PCT, "#2ca02c", "-", 2.1),
        ("EW Buy & Hold Benchmark (18.3% | Sh 0.97)", w_ew, 0.0, 0.0, "#333333", "--", 1.7),
        ("EW B&H + VolTg, 6% cash (17.1% | Sh 1.16)", w_ew_vt, 0.0, CASH_DAILY_6PCT, "#7f8c8d", "-.", 1.5),
        ("1d Ensemble_CS · Daily EW_Pos (173×/yr!)", w_en1, 13.0, 0.0, "#d62728", ":", 1.8),
    ]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.8, 8.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})
    fig.suptitle("Post-Cost Daily MTM Equity Curves & Drawdowns (v2, 2020–2025 H1, 13 bps RT Delivery)",
                 fontsize=13.5, fontweight="bold")

    holdout_start = pd.Timestamp("2025-01-01")
    for ax in (ax1, ax2):
        ax.axvspan(holdout_start, idx.max(), color="#ffeeba", alpha=0.35, zorder=0)
        ax.axvline(holdout_start, color="#b8860b", ls="--", lw=1.0, alpha=0.8)

    for lbl, w, rt, cd, col, ls, lw in curves:
        eq, dd = simulate_equity(w, r1_all, rt, cd)
        ax1.plot(eq.index, eq.values, label=lbl, color=col, linestyle=ls, linewidth=lw)
        ax2.plot(dd.index, dd.values, color=col, linestyle=ls, linewidth=lw * 0.9, alpha=0.92)

    ax1.text(holdout_start + pd.Timedelta(days=10), 82, "2025 H1\nHoldout",
             fontsize=8.5, color="#7a5d00", fontweight="bold", va="center",
             bbox=dict(facecolor="#fff8dc", edgecolor="#d4b04c", boxstyle="round,pad=0.3", alpha=0.9))
    ax1.set_ylabel("Portfolio Value (₹100 Start)")
    ax1.legend(loc="upper left", fontsize=8.3, frameon=True, ncol=2)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Date")
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = OUT_DIR / "v2_fig5_equity_curves_v2.png"
    fig.savefig(out)
    plt.close(fig)
    logger.info("Saved %s", out)


def fig6_strategy_risk_return():
    mg = pd.read_csv(MEGA_STRAT)
    cf = pd.read_csv(CF_STRAT)
    n5s = pd.read_csv(NB05_STRAT)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.8))
    fig.suptitle("Execution Matters More Than AUC: Risk–Return Frontier & Turnover Reversal (13 bps RT)",
                 fontsize=13.2, fontweight="bold")

    # Left panel: Max DD magnitude vs Net CAGR colored by rule (from mega_strategy_grid + EW benchmarks)
    rules_style = [
        ("Top5_Tranche_20d", 13.0, 0.0, "#1f77b4", "o", "Top5_Tr20 (0% cash)"),
        ("Top5_Tr20_VolTg", 13.0, 6.0, "#2ca02c", "^", "Top5_Tr20 + VolTg (6% cash)"),
        ("CoreTilt_Tr20", 13.0, 0.0, "#ff7f0e", "s", "CoreTilt_Tr20 (~5.3×/yr)"),
    ]
    for rule, rt, cd, col, mk, lbl in rules_style:
        sub = mg[(mg["rule"] == rule) & (mg["rt_bps"] == rt) & (mg["cash_pct"] == cd)]
        ax1.scatter(-sub["max_dd_pct"], sub["cagr_pct"], c=col, marker=mk, s=48, alpha=0.78, edgecolors="#222222", lw=0.4, label=lbl)

    # Benchmarks + standout points
    ax1.scatter([37.60], [18.29], c="#111111", marker="*", s=230, zorder=6, label="EW Buy & Hold (18.3%, Sh 0.97)")
    ax1.scatter([23.40], [17.09], c="#555555", marker="*", s=200, zorder=6, label="EW B&H + VolTg (17.1%, Sh 1.16)")

    annotations = [
        (36.73, 22.63, "10d LSTM\n(22.6%, t=+1.65)", (1.2, 0.5)),
        (39.59, 22.29, "10d RF_Raw\n(22.3%)", (0.6, -1.6)),
        (22.39, 21.36, "10d LSTM VolTg\n(Sh 1.37)", (-1.5, 0.9)),
        (25.69, 20.51, "10d RF VolTg\n(Sh 1.32)", (0.8, -1.2)),
    ]
    for xv, yv, txt, (dx, dy) in annotations:
        ax1.annotate(txt, (xv, yv), xytext=(xv + dx, yv + dy), fontsize=7.5,
                     arrowprops=dict(arrowstyle="-", color="#666666", lw=0.6))

    ax1.set_xlabel("Max Drawdown Magnitude (%)  ← Better")
    ax1.set_ylabel("Net CAGR (%)  → Better")
    ax1.set_title("Net CAGR vs Max Drawdown (All NB04+05+06 Models)")
    ax1.set_xlim(20, 44)
    ax1.set_ylim(14.0, 24.8)
    ax1.legend(fontsize=7.7, loc="lower right", frameon=True)

    # Right panel: turnover drag comparison (exact verified rows)
    ew_pos_row = n5s[(n5s["horizon"] == 1) & (n5s["model"] == "Ensemble_CS") & (n5s["rule"] == "EW_Pos") & (n5s["rt_bps"] == 13.0) & (n5s["cash_pct"] == 0.0)].iloc[0]
    core_rf10 = mg[(mg["horizon"] == 10) & (mg["model"] == "RF_Raw") & (mg["rule"] == "CoreTilt_Tr20") & (mg["rt_bps"] == 13.0)].iloc[0]
    top5_c3 = cf[(cf["horizon"] == 5) & (cf["model"] == "SuperEns_Core3") & (cf["rule"] == "Top5_Tranche_20d") & (cf["rt_bps"] == 13.0)].iloc[0]
    top5_rf10 = mg[(mg["horizon"] == 10) & (mg["model"] == "RF_Raw") & (mg["rule"] == "Top5_Tranche_20d") & (mg["rt_bps"] == 13.0) & (mg["cash_pct"] == 0.0)].iloc[0]
    top5_ls10 = mg[(mg["horizon"] == 10) & (mg["model"] == "LSTM_Huber_CS") & (mg["rule"] == "Top5_Tranche_20d") & (mg["rt_bps"] == 13.0) & (mg["cash_pct"] == 0.0)].iloc[0]
    vt_ls10 = mg[(mg["horizon"] == 10) & (mg["model"] == "LSTM_Huber_CS") & (mg["rule"] == "Top5_Tr20_VolTg") & (mg["rt_bps"] == 13.0) & (mg["cash_pct"] == 6.0)].iloc[0]

    items = [
        ("1d Ensemble_CS\nEW_Pos (173×/yr)", ew_pos_row["cagr_pct"], "#d62728"),
        ("EW Buy & Hold\nBenchmark (0×/yr)", 18.29, "#555555"),
        ("10d RF_Raw\nCoreTilt (5.3×/yr)", core_rf10["cagr_pct"], "#ff7f0e"),
        ("10d LSTM VolTg\nTr20 (16×/yr)", vt_ls10["cagr_pct"], "#2ca02c"),
        ("5d SuperEns_Core3\nTop5 Tr20 (16×/yr)", top5_c3["cagr_pct"], "#17becf"),
        ("10d RF_Raw\nTop5 Tr20 (15×/yr)", top5_rf10["cagr_pct"], "#1f77b4"),
        ("10d LSTM\nTop5 Tr20 (16×/yr)", top5_ls10["cagr_pct"], "#9467bd"),
    ]
    labels = [it[0] for it in items]
    vals = [it[1] for it in items]
    cols = [it[2] for it in items]
    y = np.arange(len(items))
    bars = ax2.barh(y, vals, color=cols, edgecolor="#333333", lw=0.5, height=0.68)
    ax2.axvline(18.29, color="#333333", ls="--", lw=1.0, alpha=0.8)
    for b, v in zip(bars, vals):
        ax2.text(v + 0.35, b.get_y() + b.get_height() / 2, f"{v:.2f}%", va="center", fontsize=8.5, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=8.3)
    ax2.set_xlim(0, 26.8)
    ax2.set_xlabel("Post-Cost Net CAGR (%, 2020–2025 H1)")
    ax2.set_title("Turnover Drag Reversal: Daily vs 20-Day Tranches")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = OUT_DIR / "v2_fig6_strategy_risk_return.png"
    fig.savefig(out)
    plt.close(fig)
    logger.info("Saved %s", out)


def main():
    logger.info("Generating v2 publication figures into %s ...", OUT_DIR)
    uni = build_unified_summary()
    fig1_cs_ic_comparison(uni)
    fig2_nn_loss_ablation(uni)
    fig3_cross_family_corr()
    fig4_acc_cs_vs_raw()
    fig5_equity_curves_v2()
    fig6_strategy_risk_return()
    logger.info("All 6 v2 figures generated successfully.")


if __name__ == "__main__":
    main()
