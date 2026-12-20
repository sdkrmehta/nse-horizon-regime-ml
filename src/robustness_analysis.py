"""
robustness_analysis.py — Robustness & Sensitivity Analysis
Optimised: pre-compute signals once, sweep costs analytically.
"""
import json, logging
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from scipy import stats

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRED5_PATH   = PROJECT_ROOT / "artifacts/kaggle/tabular_ml_models/predictions_all_splits.csv"
PRED6_PATH   = PROJECT_ROOT / "artifacts/kaggle/lstm_sequence_models/lstm_predictions_all_splits.csv"
ML_RES_PATH  = PROJECT_ROOT / "artifacts/kaggle/tabular_ml_models/results_all_splits.csv"
LSTM_RES_PATH= PROJECT_ROOT / "artifacts/kaggle/lstm_sequence_models/lstm_results_all_splits.csv"
RESULTS_DIR  = PROJECT_ROOT / "results/tables"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
TRADING_DAYS = 252

# ── helpers ───────────────────────────────────────────────────────────────────
def portfolio_metrics(r_arr, periods_per_year=TRADING_DAYS):
    r = pd.Series(r_arr).dropna()
    if len(r) < 5:
        return dict(cagr=np.nan, sharpe=np.nan, max_dd=np.nan)
    cum   = float((1+r).prod()-1)
    nyrs  = len(r)/periods_per_year
    cagr  = (1+cum)**(1/max(nyrs,1/periods_per_year))-1
    vol   = float(r.std()*np.sqrt(periods_per_year))
    sharpe= float(r.mean()*periods_per_year/vol) if vol>0 else 0.0
    peak  = (1+r).cumprod().cummax()
    mdd   = float(((1+r).cumprod()/peak-1).min())
    return dict(cagr=round(cagr,4), sharpe=round(sharpe,4), max_dd=round(mdd,4))

# ── pre-compute arrays for one (model, split, horizon) ───────────────────────
def build_daily_arrays_1d(sub: pd.DataFrame):
    """
    Returns (dates, gross_arr, two_way_turnover_arr) using exact two-way portfolio
    weight turnover: sum(|w_t - w_{t-1}|), including exits to cash.
    (Standard one-way turnover = 0.5 * two_way_turnover.)
    """
    sig_p = sub.pivot_table(index="Date", columns="Ticker",
                             values="y_pred", aggfunc="first").fillna(0)
    ret_p = sub.pivot_table(index="Date", columns="Ticker",
                             values="fwd_return_1d", aggfunc="first")
    dates = sig_p.index.sort_values()
    prev_w = pd.Series(0.0, index=sig_p.columns)
    gross_arr, turn_arr, valid_dates = [], [], []
    for date in dates:
        # Skip trailing dates where all forward 1-day returns are NaN (prevents phantom 0% day)
        if date not in ret_p.index or ret_p.loc[date].notna().sum() == 0:
            continue
        sig  = sig_p.loc[date].astype(float)
        n    = sig.sum()
        fwd  = ret_p.loc[date]
        w    = (sig / n) if n > 0 else pd.Series(0.0, index=sig.index)
        gross= float((w * fwd.fillna(0)).sum()) if n > 0 else 0.0
        turn = float((w - prev_w).abs().sum())
        gross_arr.append(gross)
        turn_arr.append(turn)
        valid_dates.append(date)
        prev_w = w
    return pd.DatetimeIndex(valid_dates), np.array(gross_arr), np.array(turn_arr)


def build_period_arrays_5d(sub: pd.DataFrame):
    """
    Returns (gross_5d, turnover_5d) for causal non-overlapping 5-day windows.
    Uses day-0 predictions only (no look-ahead mode), true 5-day returns
    (no r/5 distortion), and exact portfolio weight turnover.
    """
    dates       = sorted(sub["Date"].unique())
    windows     = [dates[i:i+5] for i in range(0, len(dates), 5)]
    all_tickers = sorted(sub["Ticker"].unique())
    prev_w      = pd.Series(0.0, index=all_tickers)
    gross_5d, turn_5d = [], []
    for w_dates in windows:
        if len(w_dates) < 5:
            continue
        day0 = sub[sub["Date"] == w_dates[0]].drop_duplicates("Ticker", keep="first").set_index("Ticker")
        rets_raw = day0["fwd_return_5d"].reindex(all_tickers)
        if rets_raw.notna().sum() == 0:
            continue
        sigs = day0["y_pred"].reindex(all_tickers).fillna(0.0).astype(float)
        rets = rets_raw.fillna(0.0)
        n    = sigs.sum()
        w    = (sigs / n) if n > 0 else pd.Series(0.0, index=all_tickers)
        gross = float((w * rets).sum()) if n > 0 else 0.0
        turn  = float((w - prev_w).abs().sum())
        gross_5d.append(gross)
        turn_5d.append(turn)
        prev_w = w
    return np.array(gross_5d), np.array(turn_5d)


# ─────────────────────────────────────────────────────────────────────────────
# A. Transaction Cost Sensitivity
# ─────────────────────────────────────────────────────────────────────────────
def cost_sensitivity(all_preds, splits_cfg):
    logger.info("=== A. Transaction Cost Sensitivity (total effective RT cost incl. slippage) ===")
    COST_BPS = [0, 5, 10, 20, 23, 25, 28, 30, 50]

    # Pre-build arrays for every (model, split, horizon) combo
    logger.info("  Pre-building signal/return arrays...")
    cache_1d, cache_5d = {}, {}
    for model in all_preds["model"].unique():
        for sc in splits_cfg:
            label = sc["label"]
            # 1d
            sub = all_preds[(all_preds["model"]==model) &
                            (all_preds["split"]==label) &
                            (all_preds["horizon"]==1)]
            if len(sub) >= 20:
                cache_1d[(model, label)] = build_daily_arrays_1d(sub)
            # 5d
            sub5 = all_preds[(all_preds["model"]==model) &
                             (all_preds["split"]==label) &
                             (all_preds["horizon"]==5)]
            if len(sub5) >= 20:
                cache_5d[(model, label)] = build_period_arrays_5d(sub5)
    logger.info("  Cached %d 1d and %d 5d arrays.", len(cache_1d), len(cache_5d))

    # Sweep total effective RT costs analytically
    rows = []
    for rt_bps in COST_BPS:
        half_rt = (rt_bps/10000)/2
        for model in all_preds["model"].unique():
            # 1d
            cagrs_1d = []
            for sc in splits_cfg:
                key = (model, sc["label"])
                if key not in cache_1d: continue
                _, gross_arr, turn_arr = cache_1d[key]
                net_arr = gross_arr - half_rt * turn_arr
                cagrs_1d.append(portfolio_metrics(net_arr, TRADING_DAYS)["cagr"])
            if cagrs_1d:
                rows.append({"rt_bps": rt_bps, "model": model, "horizon": 1,
                             "mean_net_cagr": round(np.nanmean(cagrs_1d), 4)})
            # 5d
            cagrs_5d = []
            for sc in splits_cfg:
                key = (model, sc["label"])
                if key not in cache_5d: continue
                gross_arr, turn_arr = cache_5d[key]
                net_arr = gross_arr - half_rt * turn_arr
                cagrs_5d.append(portfolio_metrics(net_arr, TRADING_DAYS / 5.0)["cagr"])
            if cagrs_5d:
                rows.append({"rt_bps": rt_bps, "model": model, "horizon": 5,
                             "mean_net_cagr": round(np.nanmean(cagrs_5d), 4)})

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR/"cost_sensitivity.csv", index=False)
    logger.info("  Saved cost_sensitivity.csv (%d rows)", len(df))

    for h in [1, 5]:
        pivot = df[df["horizon"]==h].pivot_table(
            index="model", columns="rt_bps", values="mean_net_cagr").round(4)
        logger.info("Mean Net CAGR h=%dd by RT cost (bps):\n%s", h, pivot.to_string())
    return df


# ─────────────────────────────────────────────────────────────────────────────
# B. Regime-Conditional vs Global
# ─────────────────────────────────────────────────────────────────────────────
def regime_conditional(ml_preds, splits_cfg):
    logger.info("=== B. Regime-Conditional Model Selection ===")
    ml_res = pd.read_csv(ML_RES_PATH)
    SPLITS  = [s["label"] for s in splits_cfg]
    RC_MAP  = {s: f"regime_{s}" for s in SPLITS}
    REGIMES = {0.0:"low", 1.0:"medium", 2.0:"high"}
    with open(PROJECT_ROOT/"configs/costs.yaml") as f:
        cost_cfg = yaml.safe_load(f)
    rt_cost  = cost_cfg["round_trip_cost_pct"]
    slippage = cost_cfg.get("slippage_bps", 5) / 10000
    half_rt  = (rt_cost + slippage) / 2
    logger.info("  Using half-RT cost = %.2f bps (%.1f bps RT + %.0f bps slippage)",
                half_rt * 10000, rt_cost * 10000, slippage * 10000)

    rows = []
    for i, split_label in enumerate(SPLITS):
        if i < 1: continue  # need prior splits for regime accuracy
        prev_splits = SPLITS[:i]
        regime_col  = RC_MAP[split_label]

        # Best model per regime from PRIOR splits only (leakage-safe)
        best = {}
        for rid, rname in REGIMES.items():
            acc_col = f"regime_{rname}_accuracy"
            prior = ml_res[(ml_res["split"].isin(prev_splits)) &
                           (ml_res["horizon"]==1) &
                           ml_res[acc_col].notna()]
            best[rid] = prior.groupby("model")[acc_col].mean().idxmax() if not prior.empty else "XGB"

        logger.info("  %s: regime_best=%s", split_label,
                    {REGIMES[k]: v for k,v in best.items()})

        # Build conditional prediction frame
        test_all = ml_preds[(ml_preds["split"]==split_label) &
                            (ml_preds["horizon"]==1)].copy()
        if regime_col not in test_all.columns: continue

        # Route by date-level modal market regime (consistent with portfolio rebalancing)
        date_modal_reg = (
            test_all.dropna(subset=[regime_col])
            .groupby("Date")[regime_col]
            .agg(lambda s: s.mode().iloc[0] if len(s.mode()) > 0 else np.nan)
        )
        cond_parts = []
        for date, d_reg in date_modal_reg.items():
            mdl = best.get(d_reg, "XGB")
            sel = test_all[(test_all["Date"] == date) & (test_all["model"] == mdl)]
            if sel.empty:
                sel = test_all[(test_all["Date"] == date) & (test_all["model"] == "XGB")]
            if not sel.empty:
                cond_parts.append(sel)

        if not cond_parts: continue
        cond_df = pd.concat(cond_parts, ignore_index=True)
        cond_df["Date"] = pd.to_datetime(cond_df["Date"])

        _, cg, ct = build_daily_arrays_1d(cond_df)
        cond_m = portfolio_metrics(cg - half_rt*ct)

        xgb_df  = test_all[test_all["model"]=="XGB"].copy()
        xgb_df["Date"] = pd.to_datetime(xgb_df["Date"])
        _, xg, xt = build_daily_arrays_1d(xgb_df)
        xgb_m = portfolio_metrics(xg - half_rt*xt)

        naive_df = test_all[test_all["model"]=="Naive"].copy()
        naive_df["Date"] = pd.to_datetime(naive_df["Date"])
        _, ng, nt = build_daily_arrays_1d(naive_df)
        naive_m = portfolio_metrics(ng - half_rt*nt)

        rows.append({"split":split_label,
                     "best_models": str({REGIMES[k]:v for k,v in best.items()}),
                     "cond_cagr":  cond_m["cagr"], "cond_sharpe": cond_m["sharpe"],
                     "xgb_cagr":   xgb_m["cagr"],  "naive_cagr": naive_m["cagr"],
                     "vs_xgb":     round((cond_m["cagr"] or 0)-(xgb_m["cagr"] or 0), 4),
                     "vs_naive":   round((cond_m["cagr"] or 0)-(naive_m["cagr"] or 0), 4)})

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR/"regime_conditional.csv", index=False)
    logger.info("  Saved regime_conditional.csv")
    if not df.empty:
        logger.info("\n%s", df[["split","cond_cagr","xgb_cagr","naive_cagr","vs_xgb","vs_naive"]].to_string(index=False))
        logger.info("Mean: cond=%.4f  vs_xgb=%+.4f  vs_naive=%+.4f",
                    df["cond_cagr"].mean(), df["vs_xgb"].mean(), df["vs_naive"].mean())
    return df


# ─────────────────────────────────────────────────────────────────────────────
# C. Prediction Stability
# ─────────────────────────────────────────────────────────────────────────────
def prediction_stability():
    logger.info("=== C. Prediction Stability ===")
    ml   = pd.read_csv(ML_RES_PATH)[["split","horizon","model","accuracy","roc_auc"]]
    lstm = pd.read_csv(LSTM_RES_PATH)[["split","horizon","model","accuracy","roc_auc"]]
    combined = pd.concat([ml, lstm], ignore_index=True)
    rows = []
    for (model, horizon), g in combined.groupby(["model","horizon"]):
        accs = g["accuracy"].dropna(); aucs = g["roc_auc"].dropna()
        rows.append({"model": model, "horizon": horizon,
                     "acc_mean": round(accs.mean(),4), "acc_std": round(accs.std(),4),
                     "acc_cv_pct": round(accs.std()/accs.mean()*100,2) if accs.mean()!=0 else None,
                     "acc_min": round(accs.min(),4), "acc_max": round(accs.max(),4),
                     "auc_mean": round(aucs.mean(),4) if len(aucs)>0 else None,
                     "auc_std":  round(aucs.std(),4) if len(aucs)>0 else None,
                     "n_splits": len(accs)})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR/"prediction_stability.csv", index=False)
    logger.info("  Saved prediction_stability.csv")
    logger.info("\n%s", df.to_string(index=False))
    return df


# ─────────────────────────────────────────────────────────────────────────────
# D. Ranking Stability — Kendall's W
# ─────────────────────────────────────────────────────────────────────────────
def ranking_stability():
    logger.info("=== D. Ranking Stability (Kendall's W) ===")
    ml   = pd.read_csv(ML_RES_PATH)[["split","horizon","model","accuracy"]]
    lstm = pd.read_csv(LSTM_RES_PATH)[["split","horizon","model","accuracy"]]
    combined = pd.concat([ml, lstm], ignore_index=True)
    rows = []
    for horizon in [1, 5]:
        sub = combined[combined["horizon"]==horizon]
        splits = sorted(sub["split"].unique())
        models = sorted(sub["model"].unique())
        mat = []
        for sp in splits:
            sp_acc = sub[sub["split"]==sp].set_index("model")["accuracy"].reindex(models)
            mat.append(sp_acc.rank(ascending=False).values)
        mat = np.array(mat)
        m, n = mat.shape
        S = np.sum((mat.sum(axis=0) - m*(n+1)/2)**2)
        W = 12*S / (m**2*(n**3-n))
        chi2 = m*(n-1)*W
        p    = 1-stats.chi2.cdf(chi2, df=n-1)
        interp = ("Strong" if W>0.7 else "Moderate" if W>0.5 else "Weak")
        rows.append({"horizon":horizon,"kendalls_W":round(W,4),"chi2":round(chi2,4),
                     "p_value":round(p,4),"agreement":interp})
        logger.info("  h=%dd  W=%.4f  chi2=%.4f  p=%.4f  [%s agreement]",
                    horizon, W, chi2, p, interp)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR/"ranking_stability.csv", index=False)
    logger.info("  Saved ranking_stability.csv")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    logger.info("="*60)
    logger.info("STAGE 9 — Robustness & Sensitivity Analysis")
    logger.info("="*60)
    with open(PROJECT_ROOT/"configs/experiment.yaml") as f:
        splits_cfg = yaml.safe_load(f)["walk_forward"]["splits"]

    logger.info("Loading predictions...")
    ml_preds   = pd.read_csv(PRED5_PATH, parse_dates=["Date"])
    lstm_preds = pd.read_csv(PRED6_PATH, parse_dates=["Date"])
    ml_preds["horizon"]   = ml_preds["horizon"].astype(int)
    lstm_preds["horizon"] = lstm_preds["horizon"].astype(int)
    all_preds = pd.concat([ml_preds, lstm_preds], ignore_index=True)
    logger.info("All preds: %s", all_preds.shape)

    cost_df      = cost_sensitivity(all_preds, splits_cfg)
    regime_df    = regime_conditional(ml_preds, splits_cfg)
    stability_df = prediction_stability()
    ranking_df   = ranking_stability()

    summary = {
        "cost_sensitivity_rows": len(cost_df),
        "regime_conditional_splits": len(regime_df),
        "cond_vs_xgb_mean":   round(regime_df["vs_xgb"].mean(),4)   if not regime_df.empty else None,
        "cond_vs_naive_mean": round(regime_df["vs_naive"].mean(),4) if not regime_df.empty else None,
        "kendalls_W_1d": float(ranking_df[ranking_df["horizon"]==1]["kendalls_W"].iloc[0]) if len(ranking_df)>0 else None,
        "kendalls_W_5d": float(ranking_df[ranking_df["horizon"]==5]["kendalls_W"].iloc[0]) if len(ranking_df)>1 else None,
    }
    with open(RESULTS_DIR/"robustness_summary.json","w") as f:
        json.dump(summary, f, indent=2)

    logger.info("="*60)
    logger.info("STAGE 9 COMPLETE — outputs in results/tables/")
    logger.info("="*60)


if __name__ == "__main__":
    main()
