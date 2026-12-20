"""
cross_family_ensemble.py — Combine Notebook 05 (Tabular) + Notebook 04 (GRU/LSTM)
Project: Horizon- and Regime-Specific ML for Stock Return Prediction (NSE)

Evaluates zero-tuning, equal-weight cross-sectional rank-average ensembles
across genuinely diverse model families (Linear, Bagging RF, XGB Ranker,
LightGBM, GRU, LSTM) using exact daily MTM returns and exact weight turnover.

Crucial A/B control included:
  - SuperEns_TabTop  : RF_Raw + XGB_Rank_CS (pure tabular control)
  - SuperEns_Core3   : RF_Raw + XGB_Rank_CS + GRU_Huber_CS (adds neural GRU)
  - SuperEns_Tab_Seq : 05 Ensemble_CS + 04 SeqBlend_CS (50/50 tabular + neural)
  - SuperEns_AllFam  : Ridge_CS + RF_Raw + XGB_Rank_CS + LGBM_Cls_CS + GRU + LSTM
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "features_targets.csv"
_TAB_CANDIDATES = [
    PROJECT_ROOT / "artifacts" / "upgraded_models" / "predictions_all_splits.csv",
    PROJECT_ROOT / "artifacts" / "upgraded_models" / "notebook-5" / "upgraded_tabular_models_artifacts" / "predictions_all_splits.csv",
]
TAB_PREDS = next((p for p in _TAB_CANDIDATES if p.is_file()), _TAB_CANDIDATES[-1])
SEQ_PREDS = PROJECT_ROOT / "artifacts" / "upgraded_models" / "notebook-4" / "predictions_all_splits (1).csv"
OUT_DIR = PROJECT_ROOT / "artifacts" / "upgraded_models"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TRADING_DAYS = 252
CASH_RATE_DAILY_6PCT = 0.06 / TRADING_DAYS


def compute_cs_ic(df_eval: pd.DataFrame, score_col: str, ret_col: str) -> tuple[float, float]:
    """Vectorized daily cross-sectional Spearman rank IC (Pearson of per-date ranks)."""
    sub = df_eval[["Date", score_col, ret_col]].dropna()
    if len(sub) < 10:
        return np.nan, np.nan
    rs = sub.groupby("Date")[score_col].rank()
    rr = sub.groupby("Date")[ret_col].rank()
    tmp = pd.DataFrame({"Date": sub["Date"].values, "rs": rs.values, "rr": rr.values})
    ms = tmp.groupby("Date")["rs"].transform("mean")
    mr = tmp.groupby("Date")["rr"].transform("mean")
    ds = tmp["rs"] - ms
    dr = tmp["rr"] - mr
    tmp["num"] = ds * dr
    tmp["ds2"] = ds * ds
    tmp["dr2"] = dr * dr
    agg = tmp.groupby("Date")[["num", "ds2", "dr2"]].sum()
    denom = np.sqrt(agg["ds2"] * agg["dr2"])
    ics = (agg["num"] / denom.replace(0, np.nan)).dropna().values
    if len(ics) < 5:
        return np.nan, np.nan
    sd = ics.std(ddof=1)
    return float(ics.mean()), float(ics.mean() / (sd / np.sqrt(len(ics)))) if sd > 0 else 0.0


def newey_west_t_stat(series: np.ndarray, max_lag: int | None = None) -> float:
    x = np.asarray(series, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return np.nan
    mu = x.mean()
    e = x - mu
    if max_lag is None:
        max_lag = max(1, int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))))
    lrv = np.dot(e, e) / n
    for lag in range(1, min(max_lag, n - 1) + 1):
        w = 1.0 - lag / (max_lag + 1.0)
        lrv += 2.0 * w * np.dot(e[lag:], e[:-lag]) / n
    se = np.sqrt(max(lrv, 1e-18) / n)
    return float(mu / se)


def compute_portfolio_metrics(
    net_ret: pd.Series,
    turnover: pd.Series,
    ew_ret: pd.Series,
    rf_annual: float = 0.06,
) -> dict:
    r = net_ret.dropna()
    n_years = len(r) / TRADING_DAYS
    cum = float((1.0 + r).prod() - 1.0)
    cagr = (1.0 + cum) ** (1.0 / max(n_years, 1.0 / TRADING_DAYS)) - 1.0
    vol = float(r.std() * np.sqrt(TRADING_DAYS))
    sharpe = float(r.mean() * TRADING_DAYS / vol) if vol > 0 else 0.0
    sharpe_rf6 = float((r.mean() * TRADING_DAYS - rf_annual) / vol) if vol > 0 else 0.0
    eq = (1.0 + r).cumprod()
    mdd = float((eq / eq.cummax() - 1.0).min())

    diff = (r - ew_ret.reindex(r.index).fillna(0.0)).dropna()
    ann_alpha = float(diff.mean() * TRADING_DAYS)
    d_std = float(diff.std())
    ir = float(diff.mean() / d_std * np.sqrt(TRADING_DAYS)) if d_std > 0 else 0.0
    t_stat = float(diff.mean() / (d_std / np.sqrt(len(diff)))) if d_std > 0 else 0.0
    nw_t = newey_west_t_stat(diff.values)
    two_way_ann = float(turnover.mean()) * TRADING_DAYS
    return {
        "cagr_pct": round(cagr * 100, 2),
        "sharpe": round(sharpe, 2),
        "sharpe_rf6": round(sharpe_rf6, 2),
        "max_dd_pct": round(mdd * 100, 2),
        "turn_x_yr": round(0.5 * two_way_ann, 1),
        "two_way_turn_x_yr": round(two_way_ann, 1),
        "ann_alpha_pct": round(ann_alpha * 100, 2),
        "ir": round(ir, 2),
        "alpha_t": round(t_stat, 2),
        "alpha_nw_t": round(nw_t, 2),
    }


def topk_weights_tie_fair(score_piv: pd.DataFrame, k: int = 5, ascending: bool = False) -> pd.DataFrame:
    """Permutation-invariant top-k (or bottom-k if ascending=True) selection."""
    vals = -score_piv.values if ascending else score_piv.values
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


def simulate_weights(weights: pd.DataFrame, r1: pd.DataFrame, rt_bps: float, cash_daily: float = 0.0):
    r1_al = r1.reindex(weights.index)[weights.columns].fillna(0.0)
    gross = (weights * r1_al).sum(axis=1)
    gross_exp = weights.abs().sum(axis=1).clip(0.0, 1.0)
    cash_yld = (1.0 - gross_exp) * cash_daily
    turn = weights.diff().abs().sum(axis=1)
    turn.iloc[0] = weights.iloc[0].abs().sum()
    net = gross + cash_yld - (rt_bps / 10000.0 / 2.0) * turn
    return net, turn


def main():
    logger.info("=" * 72)
    logger.info("CROSS-FAMILY ENSEMBLE EVALUATION (Notebook 05 Tabular + Notebook 04 Seq)")
    logger.info("=" * 72)

    need_tab = ["Ridge_CS", "RF_Raw", "XGB_Rank_CS", "LGBM_Cls_CS", "Ensemble_CS"]
    tab_all = pd.read_csv(TAB_PREDS, parse_dates=["Date"])
    tab = tab_all[tab_all["model"].isin(need_tab)].copy()
    seq = pd.read_csv(SEQ_PREDS, parse_dates=["Date"])
    combined = pd.concat([tab, seq], ignore_index=True)

    # Verify exact key coverage between tab & seq
    t_keys = set(zip(tab[tab["model"] == "RF_Raw"]["Date"], tab[tab["model"] == "RF_Raw"]["Ticker"], tab[tab["model"] == "RF_Raw"]["horizon"]))
    s_keys = set(zip(seq[seq["model"] == "GRU_Huber_CS"]["Date"], seq[seq["model"] == "GRU_Huber_CS"]["Ticker"], seq[seq["model"] == "GRU_Huber_CS"]["horizon"]))
    logger.info("Key alignment | tabular=%d, neural=%d, intersection=%d", len(t_keys), len(s_keys), len(t_keys & s_keys))

    df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    stocks = df[df["Ticker"] != "^NSEI"].copy()
    r1_all = stocks.pivot_table(index="Date", columns="Ticker", values="fwd_return_1d", aggfunc="first")
    ew_all = r1_all.mean(axis=1)
    mkt_vol_all = stocks.groupby("Date")["mkt_vol_20d"].first()

    ensembles = {
        "SuperEns_TabTop": ["RF_Raw", "XGB_Rank_CS"],
        "SuperEns_Tab_Seq": ["Ensemble_CS", "SeqBlend_CS"],
        "SuperEns_Core3": ["RF_Raw", "XGB_Rank_CS", "GRU_Huber_CS"],
        "SuperEns_AllFam": ["Ridge_CS", "RF_Raw", "XGB_Rank_CS", "LGBM_Cls_CS", "GRU_Huber_CS", "LSTM_Huber_CS"],
    }

    horizons = sorted(combined["horizon"].unique())
    splits = sorted(combined["split"].unique())
    all_eval_models = [
        "GRU_Huber_CS", "LSTM_Huber_CS", "SeqBlend_CS",
        "RF_Raw", "XGB_Rank_CS", "Ensemble_CS",
        "SuperEns_TabTop", "SuperEns_Tab_Seq", "SuperEns_Core3", "SuperEns_AllFam",
    ]

    # Build wide panel per horizon (aligned scores) & compute diversity correlations
    corr_rows = []
    wide_by_h = {}
    for h in horizons:
        sub = combined[combined["horizon"] == h]
        piv = sub.pivot_table(index=["Date", "Ticker", "split"], columns="model", values="signal_score", aggfunc="first").dropna().reset_index()
        meta = sub[sub["model"] == "GRU_Huber_CS"][["Date", "Ticker", "split", "fwd_return", "fwd_cs_excess"]].drop_duplicates(["Date", "Ticker", "split"])
        wide = piv.merge(meta, on=["Date", "Ticker", "split"], how="inner")

        # Cross-sectional rank normalize each base model to [-0.5, +0.5] per Date
        base_cols = ["Ridge_CS", "RF_Raw", "XGB_Rank_CS", "LGBM_Cls_CS", "Ensemble_CS", "GRU_Huber_CS", "LSTM_Huber_CS", "SeqBlend_CS"]
        rk = pd.DataFrame(index=wide.index)
        for c in base_cols:
            rk[c] = wide.groupby("Date")[c].rank(pct=True) - 0.5

        for ens_name, members in ensembles.items():
            wide[ens_name] = rk[members].mean(axis=1).values

        # Cross-family correlation matrix (on CS ranks)
        cm = rk[base_cols].corr(method="spearman")
        for m1 in ["RF_Raw", "XGB_Rank_CS", "Ridge_CS", "Ensemble_CS"]:
            for m2 in ["GRU_Huber_CS", "LSTM_Huber_CS", "SeqBlend_CS"]:
                corr_rows.append({"horizon": h, "tabular_model": m1, "neural_model": m2, "rank_corr": round(float(cm.loc[m1, m2]), 4)})

        wide_by_h[h] = wide

    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(OUT_DIR / "cross_family_corr.csv", index=False)
    logger.info("\n=== TABULAR vs NEURAL PREDICTION RANK CORRELATION (lower = more diversity) ===\n%s",
                corr_df.pivot_table(index="tabular_model", columns=["horizon", "neural_model"], values="rank_corr").round(3).to_string())

    # Predictive summary (CS-IC, adj_t, 2020-24, 2025 H1, splits>0, AUC_cs)
    sum_rows = []
    for h in horizons:
        wide = wide_by_h[h]
        y_cs = (wide["fwd_cs_excess"] > 0).astype(int)
        for m in all_eval_models:
            ic_all, rt_all = compute_cs_ic(wide, m, "fwd_return")
            dev = wide[wide["split"] != "split_6_final"]
            hld = wide[wide["split"] == "split_6_final"]
            ic_dev, _ = compute_cs_ic(dev, m, "fwd_return")
            ic_hld, _ = compute_cs_ic(hld, m, "fwd_return")
            sp_pos = sum(1 for sp in splits if compute_cs_ic(wide[wide["split"] == sp], m, "fwd_return")[0] > 0)
            auc_cs = roc_auc_score(y_cs, wide[m])
            sum_rows.append({
                "horizon": h, "model": m,
                "cs_ic_all": round(ic_all, 4),
                "adj_t_all": round(rt_all / np.sqrt(h), 2),
                "cs_ic_20_24": round(ic_dev, 4),
                "cs_ic_25H1": round(ic_hld, 4),
                "splits_pos": f"{sp_pos}/6",
                "auc_cs": round(auc_cs, 4),
            })
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(OUT_DIR / "cross_family_summary.csv", index=False)
    for h in horizons:
        logger.info("\n=== HORIZON %dd — CROSS-FAMILY PREDICTIVE COMPARISON ===\n%s",
                    h, sum_df[sum_df["horizon"] == h].sort_values("cs_ic_all", ascending=False).to_string(index=False))

    # Portfolio backtest on exact daily MTM & weight turnover
    all_test_dates = sorted(wide_by_h[1]["Date"].unique())
    ew_oos = ew_all.reindex(all_test_dates).fillna(0.0)
    ew_20_24 = ew_oos[ew_oos.index < pd.Timestamp("2025-01-01")]
    ew_25h1 = ew_oos[ew_oos.index >= pd.Timestamp("2025-01-01")]

    vol_q75_map = {}
    for sp in splits:
        min_dt = wide_by_h[1][wide_by_h[1]["split"] == sp]["Date"].min()
        vol_q75_map[sp] = float(mkt_vol_all[mkt_vol_all.index < min_dt].dropna().quantile(0.75))

    strat_rows = []
    for h in horizons:
        wide = wide_by_h[h]
        for m in all_eval_models:
            spiv = wide.pivot_table(index="Date", columns="Ticker", values=m, aggfunc="first").sort_index()
            q75_s = pd.Series(index=spiv.index, dtype=float)
            for sp in splits:
                dt_sp = wide[wide["split"] == sp]["Date"].unique()
                q75_s.loc[q75_s.index.isin(dt_sp)] = vol_q75_map[sp]
            q75_s = q75_s.ffill().bfill()

            w_sel5 = topk_weights_tie_fair(spiv, k=5)
            w_top5_tr20 = w_sel5.rolling(20, min_periods=1).mean()
            mv = mkt_vol_all.reindex(w_top5_tr20.index).ffill()
            scale_s = pd.Series(np.where(mv > q75_s, np.clip(q75_s / mv, 0.4, 1.0), 1.0), index=w_top5_tr20.index)
            w_top5_vt = w_top5_tr20.mul(scale_s, axis=0)
            w_ew_vt = pd.DataFrame(1.0 / len(w_top5_tr20.columns), index=w_top5_tr20.index, columns=w_top5_tr20.columns).mul(scale_s, axis=0)

            rk_p = spiv.rank(axis=1, pct=True).fillna(0.5)
            raw_ct = 0.3 + 1.4 * rk_p
            w_ct = raw_ct.div(raw_ct.sum(axis=1), axis=0).rolling(20, min_periods=1).mean()

            w_lo5 = topk_weights_tie_fair(spiv, k=5, ascending=True)
            w_ls = (0.5 * w_sel5 - 0.5 * w_lo5).rolling(20, min_periods=1).mean()

            for rule, w, cases in [
                ("Top5_Tranche_20d", w_top5_tr20, [(23.0, 0.0), (28.0, 0.0), (35.0, 0.0)]),
                ("Top5_Tr20_VolTg", w_top5_vt, [(23.0, CASH_RATE_DAILY_6PCT), (28.0, 0.0), (28.0, CASH_RATE_DAILY_6PCT)]),
                ("CoreTilt_Tr20", w_ct, [(23.0, 0.0), (28.0, 0.0)]),
                ("LS_Top5Bot5_Tr20", w_ls, [(10.0, 0.0)]),
            ]:
                for rt_bps, c_day in cases:
                    net, turn = simulate_weights(w, r1_all, rt_bps, c_day)
                    # Date-matched (and vol-targeted/cash-matched for VolTg) EW-15 benchmark
                    if rule == "Top5_Tr20_VolTg":
                        ew_h, _ = simulate_weights(w_ew_vt, r1_all, 0.0, c_day)
                    else:
                        ew_h = ew_oos.reindex(w.index).fillna(0.0)
                    ew_h_dev = ew_h[ew_h.index < pd.Timestamp("2025-01-01")]
                    ew_h_hld = ew_h[ew_h.index >= pd.Timestamp("2025-01-01")]
                    fm = compute_portfolio_metrics(net, turn, ew_h)
                    dm = compute_portfolio_metrics(net[net.index < "2025-01-01"], turn[net.index < "2025-01-01"], ew_h_dev)
                    hm = compute_portfolio_metrics(net[net.index >= "2025-01-01"], turn[net.index >= "2025-01-01"], ew_h_hld)
                    strat_rows.append({
                        "horizon": h, "model": m, "rule": rule,
                        "rt_bps": rt_bps, "cash_pct": round(c_day * TRADING_DAYS * 100, 1),
                        **fm, "cagr_20_24": dm["cagr_pct"], "cagr_25H1": hm["cagr_pct"],
                    })

    sdf = pd.DataFrame(strat_rows)
    sdf.to_csv(OUT_DIR / "cross_family_strategy_grid.csv", index=False)

    for rule, rt, cash, title in [
        ("Top5_Tranche_20d", 28.0, 0.0, "PURE STOCK SELECTION — Top5_Tranche_20d (28 bps RT, 0% cash)"),
        ("Top5_Tr20_VolTg", 28.0, 6.0, "ML + VOL-TARGETING — Top5_Tr20_VolTg (28 bps RT, 6% cash)"),
        ("CoreTilt_Tr20", 28.0, 0.0, "LOW-TURNOVER CORE TILT — CoreTilt_Tr20 (28 bps RT, 0% cash)"),
        ("LS_Top5Bot5_Tr20", 10.0, 0.0, "MARKET-NEUTRAL L/S — FUTURES PROXY (10 bps RT)"),
    ]:
        top = sdf[(sdf["rule"] == rule) & (sdf["rt_bps"] == rt) & (sdf["cash_pct"] == cash)].sort_values("sharpe", ascending=False).head(12)
        logger.info("\n=== %s ===\n%s", title,
                    top[["horizon", "model", "cagr_pct", "sharpe", "sharpe_rf6", "max_dd_pct", "turn_x_yr", "ann_alpha_pct", "alpha_nw_t", "cagr_20_24", "cagr_25H1"]].to_string(index=False))

    logger.info("Saved cross-family summaries to %s", OUT_DIR)


if __name__ == "__main__":
    main()
