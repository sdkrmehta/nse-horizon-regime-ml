"""Generate 4 crisp, high-legibility vector PDF figures for the strict 8-page IEEE manuscript.
Reads exclusively from verified cash-flow O2O outputs (v3_*) and Muhurat-patched ^NSEI data.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from v2_comprehensive_analysis import (  # noqa: E402
    TRADING_DAYS,
    compute_cashflow_o2o_returns,
    load_nsei_with_muhurat_patch,
    simulate_weights,
    topk_weights_tie_fair,
)

OUT_DIR = ROOT / "my_rp/ieee_paper_final/figures_8p"
OUT_DIR.mkdir(parents=True, exist_ok=True)
TABLES = ROOT / "results/tables"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 7.5,
    "axes.titlesize": 8.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.2,
    "xtick.labelsize": 6.6,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.1,
    "axes.grid": True,
    "grid.color": "#e0e0e0",
    "grid.linewidth": 0.45,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.65,
})


def fig1_ic_c2c_vs_o2o() -> None:
    """Side-by-side comparison of C2C target IC vs executable O2O target IC & C->O overnight gap."""
    df = pd.read_csv(TABLES / "v3_c2c_vs_o2o_ic_96.csv")
    keep = [
        "ElasticNet_CS", "Ridge_CS", "LogReg_CS", "RF_Raw", "CatBoost_Rank_CS",
        "LGBM_Cls_CS", "ExtraTrees_CS", "XGB_Cls_Base36", "XGB_Rank_CS",
        "CS_Transformer", "GRU_Huber_CS", "LSTM_Huber_CS",
    ]
    d1 = df[(df["horizon"] == 1) & (df["model"].isin(keep))].sort_values("ic_o2o", ascending=True).reset_index(drop=True)
    y = np.arange(len(d1))
    short = [
        m.replace("_Huber_CS", "_H").replace("_Rank_CS", "_Rk").replace("_Cls_CS", "_Cl")
         .replace("_Cls_Base36", "_B36*").replace("CS_Transformer", "CS_Xfm")
         .replace("CatBoost", "CB").replace("ElasticNet_CS", "ENet")
         .replace("ExtraTrees_CS", "ET_CS").replace("LogReg_CS", "LR_CS").replace("Ridge_CS", "Ridge")
        for m in d1["model"]
    ]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.16, 2.52), dpi=300, sharey=True, gridspec_kw={"width_ratios": [1.25, 0.85, 0.90]})

    # (a) 1d C2C vs Executable O2O IC
    ax1.axvline(0.0, color="#222222", lw=0.7, ls="--")
    for yi, r in d1.iterrows():
        ax1.plot([r["ic_c2c"], r["ic_o2o"]], [yi, yi], color="#aaaaaa", lw=0.8, zorder=1)
        ax1.plot(r["ic_c2c"], yi, marker="s", ms=3.5, color="#7f8c8d", markerfacecolor="white", mew=0.9, zorder=2)
        col = "#1f4e79" if bool(r["pass_by_o2o"]) else ("#e67e22" if bool(r["pass_bh_o2o"]) else "#999999")
        mfc = col if bool(r["pass_by_o2o"]) else ("white" if bool(r["pass_bh_o2o"]) else "#bbbbbb")
        ax1.plot([r["ic_o2o"] - 1.96 * r["se_o2o"], r["ic_o2o"] + 1.96 * r["se_o2o"]], [yi, yi], color=col, lw=0.85, zorder=2)
        ax1.plot(r["ic_o2o"], yi, marker="o", ms=3.8, color=col, mfc=mfc, mew=0.9, zorder=3)
    ax1.set_yticks(y)
    ax1.set_yticklabels(short, fontsize=6.0)
    ax1.set_xlabel("1d Mean CS-IC")
    ax1.set_title("(a) 1d C2C vs. O2O (BY: 15→5/24)")

    # (b) Untradable overnight gap IC (Close[t] -> Open[t+1])
    ax2.axvline(0.0, color="#222222", lw=0.7, ls="--")
    cols_gap = ["#c0392b" if g >= 0.05 else "#d98880" for g in d1["ic_c2o_gap"]]
    ax2.barh(y, d1["ic_c2o_gap"], height=0.62, color=cols_gap, alpha=0.88)
    ax2.set_xlabel("Gap IC (C[t]→O[t+1])")
    ax2.set_title("(b) Untradable Overnight Gap")

    # (c) Mean C2C vs O2O IC across all 24 models by horizon
    hs = [1, 5, 10, 20]
    xh = np.arange(len(hs))
    bw = 0.26
    mc = [df[df["horizon"] == h]["ic_c2c"].mean() for h in hs]
    mo = [df[df["horizon"] == h]["ic_o2o"].mean() for h in hs]
    mg = [df[df["horizon"] == h]["ic_c2o_gap"].mean() for h in hs]
    # Note: panel c shares y-axis if sharey=True -> DON'T share y on panel c!
    plt.close(fig)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.16, 2.52), dpi=300, gridspec_kw={"width_ratios": [1.32, 0.86, 0.92]})
    ax1.axvline(0.0, color="#222222", lw=0.7, ls="--")
    for yi, r in d1.iterrows():
        ax1.plot([r["ic_c2c"], r["ic_o2o"]], [yi, yi], color="#bbbbbb", lw=0.85, zorder=1)
        ax1.plot(r["ic_c2c"], yi, marker="s", ms=3.4, color="#666666", mfc="white", mew=0.9, zorder=2)
        col = "#1f4e79" if bool(r["pass_by_o2o"]) else ("#e67e22" if bool(r["pass_bh_o2o"]) else "#888888")
        mfc = col if bool(r["pass_by_o2o"]) else ("white" if bool(r["pass_bh_o2o"]) else "#bbbbbb")
        ax1.plot([r["ic_o2o"] - 1.96 * r["se_o2o"], r["ic_o2o"] + 1.96 * r["se_o2o"]], [yi, yi], color=col, lw=0.85, zorder=2)
        ax1.plot(r["ic_o2o"], yi, marker="o", ms=3.8, color=col, mfc=mfc, mew=0.9, zorder=3)
    ax1.set_yticks(y)
    ax1.set_yticklabels(short, fontsize=6.0)
    ax1.set_xlabel("Mean CS-IC (1d, ±1.96 NW SE)")
    ax1.set_title("(a) 1d C2C vs. Exec. O2O")

    ax2.axvline(0.0, color="#222222", lw=0.7, ls="--")
    ax2.barh(y, d1["ic_c2o_gap"], height=0.62, color=cols_gap, alpha=0.88)
    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.set_xlabel("Gap IC (C[t]→O[t+1])")
    ax2.set_title("(b) Overnight Gap IC (1d)")

    ax3.bar(xh - bw, mc, width=bw, color="#7f8c8d", label="C2C Target")
    ax3.bar(xh, mo, width=bw, color="#1f4e79", label="O2O Target")
    ax3.bar(xh + bw, mg, width=bw, color="#c0392b", label="C→O Gap")
    ax3.set_xticks(xh)
    ax3.set_xticklabels([f"{h}d" for h in hs], fontsize=6.6)
    ax3.set_ylabel("Mean IC (24 Models)")
    ax3.set_ylim(0, 0.036)
    ax3.set_title("(c) All-Model Avg. by Horizon")
    ax3.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=5.6)

    handles = [
        plt.Line2D([0], [0], marker="s", color="#666666", mfc="white", ls="none", ms=4, label="C2C target (ref.)"),
        plt.Line2D([0], [0], marker="o", color="#1f4e79", mfc="#1f4e79", lw=0.9, ms=4, label="O2O BY-FDR q<0.05 (5/96)"),
        plt.Line2D([0], [0], marker="o", color="#e67e22", mfc="white", mew=1.0, lw=0.9, ms=4, label="O2O BH-FDR only (12/96)"),
        plt.Line2D([0], [0], marker="o", color="#888888", mfc="#bbbbbb", lw=0.9, ms=4, label="O2O not sig. (79/96)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=True, bbox_to_anchor=(0.45, 0.005), fontsize=5.9, columnspacing=1.0)
    fig.subplots_adjust(left=0.095, right=0.985, top=0.89, bottom=0.22, wspace=0.24)
    fig.savefig(OUT_DIR / "fig_8p_1_ic_by_fdr.pdf")
    plt.close(fig)


def fig2_regime_leakage() -> None:
    conf = pd.read_csv(TABLES / "v2_regime_year_confounding.csv")
    rq4 = pd.read_csv(TABLES / "rq4_leakage_ablation.csv")
    clean = rq4[rq4["protocol"] == "Purged_Embargo_WF"][["horizon", "model", "auc_raw", "cs_ic"]].rename(
        columns={"auc_raw": "auc_c", "cs_ic": "ic_c"}
    )
    m = rq4.merge(clean, on=["horizon", "model"])
    m["d_auc"] = m["auc_raw"] - m["auc_c"]
    m["d_ic"] = m["cs_ic"] - m["ic_c"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.16, 2.28), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.0, 1.0]})

    yrs = ["'20", "'21", "'22", "'23", "'24", "25H1"]
    x = np.arange(len(yrs))
    lo, md, hi = conf["mkt_low_pct"].values, conf["mkt_med_pct"].values, conf["mkt_high_pct"].values
    ax1.bar(x, lo, color="#2ca02c", width=0.68, label="Low")
    ax1.bar(x, md, bottom=lo, color="#f39c12", width=0.68, label="Med")
    ax1.bar(x, hi, bottom=lo + md, color="#c0392b", width=0.68, label="High")
    for xi, l, h in zip(x, lo, hi):
        if l >= 20:
            ax1.text(xi, l / 2, f"{l:.0f}%", ha="center", va="center", color="white", fontsize=6.0, fontweight="bold")
        if h >= 20:
            ax1.text(xi, l + md[xi] + h / 2, f"{h:.0f}%", ha="center", va="center", color="white", fontsize=6.0, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(yrs, fontsize=6.6)
    ax1.set_xlim(-0.55, len(yrs) - 0.45)
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("Trading Days (%)")
    ax1.set_title("(a) Nifty 50 Vol-Regime by Year")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=False, fontsize=6.2, columnspacing=1.0, handletextpad=0.4)

    protos = [
        ("Random_5Fold_CV", "Rand 5F (Full)", "#c0392b", "-o"),
        ("Random_5Fold_Matched_OOS", "Rand 5F (OOS)", "#8e44ad", "--s"),
        ("Date_GroupKFold_OOS", "Date-Grp CV", "#16a085", "-.^"),
        ("Unpurged_WF_ScalerLeak", "Unpurg.+Scal.", "#e67e22", ":d"),
        ("Unpurged_WF_CleanScaler", "Unpurg. Clean", "#2980b9", ":x"),
    ]
    hs = [1, 5, 10, 20]
    xp = np.arange(len(hs))
    for pkey, plbl, col, fmt in protos:
        subp = m[m["protocol"] == pkey].groupby("horizon")[["d_auc", "d_ic"]].mean().reindex(hs)
        ax2.plot(xp, subp["d_auc"].values, fmt, color=col, lw=1.2, ms=3.6, label=plbl)
        ax3.plot(xp, subp["d_ic"].values, fmt, color=col, lw=1.2, ms=3.6, label=plbl)
    for ax, ylbl, tit in [(ax2, "Mean ΔROC-AUC", "(b) RQ4 AUC Inflation vs. Clean"), (ax3, "Mean ΔCS-IC", "(c) RQ4 IC Distortion vs. Clean")]:
        ax.axhline(0.0, color="#222222", lw=0.7)
        ax.set_xticks(xp)
        ax.set_xticklabels([f"{h}d" for h in hs], fontsize=6.8)
        ax.set_xlim(-0.25, 3.25)
        ax.set_ylabel(ylbl)
        ax.set_title(tit)
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(h2, l2, loc="lower center", bbox_to_anchor=(0.67, 0.01), ncol=5, frameon=False, fontsize=5.8, columnspacing=0.9, handlelength=1.8, handletextpad=0.35)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.88, bottom=0.25, wspace=0.36)
    fig.savefig(OUT_DIR / "fig_8p_2_regime_leakage.pdf")
    plt.close(fig)


def fig3_o2o_equity() -> None:
    raw = pd.read_csv(ROOT / "data/processed/all_stocks_ohlcv.csv", parse_dates=["Date"])
    ft = pd.read_csv(ROOT / "data/processed/features_targets.csv", parse_dates=["Date"], usecols=["Date", "Ticker", "mkt_vol_20d"])
    p04 = pd.read_csv(ROOT / "artifacts/upgraded_models/notebook-4/predictions_all_splits (1).csv", parse_dates=["Date"], usecols=["Date", "Ticker", "horizon", "model", "split", "signal_score"])
    p05 = pd.read_csv(ROOT / "artifacts/upgraded_models/predictions_all_splits.csv", parse_dates=["Date"], usecols=["Date", "Ticker", "horizon", "model", "split", "signal_score"])

    r1_o2o, r1_pr, _, _, _ = compute_cashflow_o2o_returns(raw)
    b_o2o, _ = load_nsei_with_muhurat_patch(raw, ROOT / "configs/nsei_muhurat_2020_11_14_patch.json")
    mv = ft[ft["Ticker"] != "^NSEI"].groupby("Date")["mkt_vol_20d"].first().sort_index()

    def piv(df, h, m):
        return df[(df["horizon"] == h) & (df["model"] == m)].pivot_table(index="Date", columns="Ticker", values="signal_score").sort_index()

    idx = piv(p05, 10, "RF_Raw").index.intersection(r1_o2o.index[r1_o2o.notna().sum(axis=1) > 0])
    sub_sp = p05[(p05["horizon"] == 10) & (p05["model"] == "RF_Raw")][["Date", "split"]].drop_duplicates("Date").sort_values("Date")
    q_map = {sp: float(mv[mv.index < g["Date"].min()].dropna().quantile(0.75)) for sp, g in sub_sp.groupby("split")}
    q_s = pd.Series(sub_sp["split"].map(q_map).values, index=sub_sp["Date"].values).reindex(idx).ffill().bfill()
    mv_i = mv.reindex(idx).ffill()
    vt = pd.Series(np.where(mv_i > q_s, np.clip(q_s / mv_i, 0.4, 1.0), 1.0), index=idx)

    w_lstm = topk_weights_tie_fair(piv(p04, 10, "LSTM_Huber_CS").reindex(idx), 5).rolling(20, min_periods=1).mean()
    w_lstm_vt = w_lstm.mul(vt, axis=0)
    w_rf = topk_weights_tie_fair(piv(p05, 10, "RF_Raw").reindex(idx), 5).rolling(20, min_periods=1).mean()
    en1 = (piv(p05, 1, "Ensemble_CS").reindex(idx) > 0).astype(float)
    w_en1 = en1.div(en1.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)

    def path(r_s):
        eq = 100.0 * (1.0 + r_s).cumprod()
        dd = (eq / eq.cummax() - 1.0) * 100.0
        cag = ((1.0 + r_s).prod() ** (TRADING_DAYS / len(r_s)) - 1.0) * 100.0
        return eq, dd, cag

    curves = [
        ("10d LSTM* Top5Tr20 (28 bps)", simulate_weights(w_lstm, r1_o2o, 28.0, 0.0)[0], "#2ca02c", "-", 1.35),
        ("10d LSTM* VolTg6 (28 bps, 6%)", simulate_weights(w_lstm_vt, r1_o2o, 28.0, 0.06)[0], "#16a085", "-.", 1.2),
        ("10d RF_Raw Top5Tr20 (28 bps)", simulate_weights(w_rf, r1_o2o, 28.0, 0.0)[0], "#1f77b4", "-", 1.1),
        ("EW-15 TR O2O (0 bps)", r1_o2o.reindex(idx).mean(axis=1).fillna(0.0), "#333333", "--", 1.15),
        ("EW-15 PR O2O (Open, 0 bps)", r1_pr.reindex(idx).mean(axis=1).fillna(0.0), "#777777", "-.", 0.95),
        ("Nifty 50 PR O2O (Muh. patched)", b_o2o.reindex(idx).dropna(), "#111111", ":", 1.15),
        ("1d Ens. EW_Pos (28 bps)", simulate_weights(w_en1, r1_o2o, 28.0, 0.0)[0], "#c0392b", ":", 1.25),
    ]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.16, 2.58), dpi=300, sharex=True, gridspec_kw={"height_ratios": [2.0, 1.0]})
    ax1.axvspan(pd.Timestamp("2025-01-01"), idx.max(), color="#ffeeba", alpha=0.35, zorder=0)
    ax2.axvspan(pd.Timestamp("2025-01-01"), idx.max(), color="#ffeeba", alpha=0.35, zorder=0)
    for lbl, r_s, col, ls, lw in curves:
        eq, dd, cag = path(r_s)
        ax1.plot(eq.index, eq.values, label=f"{lbl} [{cag:.1f}%]", color=col, ls=ls, lw=lw)
        ax2.plot(dd.index, dd.values, color=col, ls=ls, lw=lw * 0.85, alpha=0.9)
    ax1.set_yscale("log")
    ax1.set_ylabel("Value (INR 100)")
    ax1.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=5.7)
    ax2.set_ylabel("DD (%)")
    ax2.set_xlabel("Date (Aligned 10d Cash-Flow O2O Window: Jan 2020 – Jun 2025)")
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.97, bottom=0.14, hspace=0.12)
    fig.savefig(OUT_DIR / "fig_8p_3_o2o_equity.pdf")
    plt.close(fig)


def fig4_power_dp() -> None:
    pw = json.loads((TABLES / "v3_o2o_power_analysis.json").read_text(encoding="utf-8"))
    cs = pd.read_csv(TABLES / "v3_o2o_cost_size_sensitivity.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.16), dpi=300)
    yrs = np.linspace(2.0, 25.0, 200)
    nr = float(pw["ref_n_years"])
    for key, lbl, col, ls in [
        ("iid_legacy", "IID", "#7f8c8d", "--"),
        ("newey_west_L20", "NW-HAC L=20", "#1f77b4", "-"),
        ("mbb_bl20", "MBB b=20", "#c0392b", "-."),
        ("newey_west_auto", "NW auto", "#2ca02c", ":"),
    ]:
        mde = pw["by_method"][key]["mde_ann_alpha_80pct_pp"]
        ax1.plot(yrs, mde * np.sqrt(nr / yrs), color=col, ls=ls, lw=1.2, label=f"{lbl} ({mde:.2f} pp)")
    ax1.axhline(3.0, color="#333333", ls="--", lw=0.7)
    ax1.axvline(nr, color="#b8860b", lw=0.8)
    ax1.text(nr + 0.4, 8.8, f"OOS\n{nr:.2f}y", fontsize=5.8, color="#7a5d00", va="top")
    ax1.set_xlim(2, 25)
    ax1.set_ylim(1.5, 9.5)
    ax1.set_xlabel("OOS Sample Length (Years)")
    ax1.set_ylabel("80%-Power MDE (pp/yr)")
    ax1.set_title("(a) Cash-Flow O2O Minimum Detectable Alpha")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=5.8)

    sizes = [100000, 500000, 2500000, 10000000]
    xp = np.arange(len(sizes))
    for st, br, lbl, col, mk, ls in [
        ("20d_XGB_Cls_Base36_Top5Tr20", "zero_delivery", "20d XGB† (0 brok.)", "#1f77b4", "o", "-"),
        ("20d_XGB_Cls_Base36_Top5Tr20", "retail_003pct_cap20", "20d XGB† (0.03% cap20)", "#1f77b4", "s", "--"),
        ("10d_LSTM_Huber_CS_Top5Tr20", "zero_delivery", "10d LSTM* (0 brok.)", "#2ca02c", "^", "-"),
        ("10d_RF_Raw_Top5Tr20", "zero_delivery", "10d RF (0 brok.)", "#e67e22", "D", ":"),
    ]:
        sub = cs[(cs["strategy"] == st) & (cs["statutory_model"] == "date_dependent_hist_plus_DP") & (cs["brokerage_mode"] == br) & (cs["slippage_rt_bps"] == 5)].set_index("portfolio_size_inr")
        ax2.plot(xp, [float(sub.loc[s, "net_cagr_pct"]) for s in sizes], color=col, marker=mk, ms=3.5, ls=ls, lw=1.2, label=lbl)
    o2o_aud = pd.read_csv(TABLES / "v3_o2o_primary_audit.csv")
    ew_o2o_cagr = float(o2o_aud[o2o_aud["strategy"] == "BENCH_EW15_TR_O2O"]["cagr_pct"].iloc[0])
    ax2.axhline(ew_o2o_cagr, color="#111111", ls="--", lw=0.8, label=f"EW-15 TR O2O ({ew_o2o_cagr:.1f}%)")
    ax2.axhline(0.0, color="#888888", lw=0.6)
    ax2.set_xticks(xp)
    ax2.set_xticklabels(["INR 1L", "INR 5L", "INR 25L", "INR 1Cr"])
    ax2.set_ylim(-5, 24.5)
    ax2.set_xlabel("Initial Capital (O2O, 20d Tranched Top-5)")
    ax2.set_ylabel("Net CAGR (%, Hist.+5+DP)")
    ax2.set_title("(b) DP & Brokerage Drag by Capital")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=5.7)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.88, bottom=0.18, wspace=0.28)
    fig.savefig(OUT_DIR / "fig_8p_4_power_dp.pdf")
    plt.close(fig)


def main() -> None:
    fig1_ic_c2c_vs_o2o()
    fig2_regime_leakage()
    fig3_o2o_equity()
    fig4_power_dp()
    print(f"Generated 4 v3 cash-flow O2O figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
