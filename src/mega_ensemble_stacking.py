"""
mega_ensemble_stacking.py — Combine Notebooks 04 (LSTM/GRU) + 05 (Tabular) + 06 (ANN/TCN/Stockformer/CatBoost)
Project: Horizon- and Regime-Specific ML for Stock Return Prediction (NSE)

Evaluates:
  1. Full cross-family Spearman prediction rank correlation matrix (diversity check)
  2. Zero-tuning equal-weight cross-family rank-average ensembles:
       - Mega_TabOnly    : Ridge_CS, ElasticNet_CS, RF_Raw, ExtraTrees_CS, XGB_Rank_CS, CatBoost_Rank_CS
       - Mega_NNOnly     : GRU_Huber_CS, LSTM_Huber_CS, ANN_RankMLP_CS, TCN_CS, CS_Transformer
       - Mega_BestOfEach : RF_Raw, XGB_Rank_CS, CatBoost_Rank_CS, GRU_Huber_CS, TCN_CS, CS_Transformer
       - Mega_AllCore    : All diverse core models across linear, bagging, GBDT, RNN, ANN, CNN, Transformer
  3. STRICT causal expanding-OOS meta-learners (ZERO look-ahead leakage!):
     For test split k (k >= 2), weights are fitted strictly on realized OOS
     predictions from splits 1 .. k-1. Split 1 uses equal weights as cold-start prior.
       - OOS_ShrunkIC_Stack : max(past CS-IC, 0) weights shrunk 50/50 toward equal weights
       - OOS_PosRidge_Stack : non-negative Ridge on past CS-ranked scores -> CS-ranked returns,
                              normalized and shrunk 50/50 toward equal weights
  4. Exact daily MTM returns, standard one-way turnover (0.5 * sum|w_t - w_{t-1}|),
     permutation-invariant tie-fair top-k selection, and Newey-West HAC t-stats
     for excess alpha vs Equal-Weight Buy-and-Hold.

Usage:
    python src/mega_ensemble_stacking.py
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, roc_auc_score

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "features_targets.csv"
NB04_DIR = PROJECT_ROOT / "artifacts" / "upgraded_models" / "notebook-4"
NB05_DIR = PROJECT_ROOT / "artifacts" / "upgraded_models" / "notebook-5"
NB06_DIR = PROJECT_ROOT / "artifacts" / "upgraded_models" / "notebook-6"
OUT_DIR = PROJECT_ROOT / "artifacts" / "upgraded_models" / "mega_ensemble"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TRADING_DAYS = 252
CASH_RATE_DAILY_6PCT = 0.06 / TRADING_DAYS


def find_preds_csv(root: Path) -> Path | None:
    """Locate predictions_all_splits*.csv recursively inside an artifact directory."""
    if not root.exists():
        return None
    matches = sorted(root.rglob("predictions_all_splits*.csv"))
    return matches[0] if matches else None


def compute_cs_ic(df_eval: pd.DataFrame, score_col: str, ret_col: str) -> tuple[float, float]:
    """Vectorized daily cross-sectional Spearman rank IC & raw t-stat."""
    sub = df_eval[["Date", score_col, ret_col]].dropna()
    if len(sub) < 10:
        return np.nan, np.nan
    rs = sub.groupby("Date")[score_col].rank()
    rr = sub.groupby("Date")[ret_col].rank()
    tmp = pd.DataFrame({"Date": sub["Date"].values, "rs": rs.values, "rr": rr.values})
    ds = tmp["rs"] - tmp.groupby("Date")["rs"].transform("mean")
    dr = tmp["rr"] - tmp.groupby("Date")["rr"].transform("mean")
    tmp["num"] = ds * dr
    tmp["ds2"] = ds * ds
    tmp["dr2"] = dr * dr
    agg = tmp.groupby("Date")[["num", "ds2", "dr2"]].sum()
    denom = np.sqrt(agg["ds2"] * agg["dr2"])
    ics = (agg["num"] / denom.replace(0, np.nan)).dropna().values
    if len(ics) < 5:
        return np.nan, np.nan
    sd = float(ics.std(ddof=1))
    t_raw = float(ics.mean() / (sd / np.sqrt(len(ics)))) if sd > 0 else 0.0
    return float(ics.mean()), t_raw


def newey_west_t_stat(series: np.ndarray, max_lag: int | None = None) -> float:
    """Newey-West HAC t-statistic for H0: E[series] = 0 (handles serial correlation)."""
    x = np.asarray(series, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return np.nan
    mu = x.mean()
    e = x - mu
    if max_lag is None:
        max_lag = max(1, int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))))
    gamma0 = np.dot(e, e) / n
    lrv = gamma0
    for lag in range(1, min(max_lag, n - 1) + 1):
        w = 1.0 - lag / (max_lag + 1.0)
        cov = np.dot(e[lag:], e[:-lag]) / n
        lrv += 2.0 * w * cov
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


def fit_oos_weights(
    past_df: pd.DataFrame,
    members: list[str],
    method: str,
    shrink_eq: float = 0.5,
    ridge_alpha: float = 5000.0,
) -> np.ndarray:
    """Fit causal ensemble weights STRICTLY on past OOS splits (zero look-ahead)."""
    m = len(members)
    eq = np.ones(m, dtype=np.float64) / m
    if past_df.empty or past_df["Date"].nunique() < 60:
        return eq

    if method == "shrunk_ic":
        ics = []
        for col in members:
            ic, _ = compute_cs_ic(past_df, col, "fwd_return")
            ics.append(max(float(ic), 0.0) if np.isfinite(ic) else 0.0)
        ics_arr = np.asarray(ics, dtype=np.float64)
        w = (ics_arr / ics_arr.sum()) if ics_arr.sum() > 1e-12 else eq
        return (1.0 - shrink_eq) * w + shrink_eq * eq

    if method == "pos_ridge":
        X = past_df[members].values
        y = past_df.groupby("Date")["fwd_return"].rank(pct=True).values - 0.5
        meta = Ridge(alpha=ridge_alpha, positive=True, fit_intercept=False)
        meta.fit(X, y)
        w = meta.coef_.astype(np.float64)
        w = (w / w.sum()) if w.sum() > 1e-12 else eq
        return (1.0 - shrink_eq) * w + shrink_eq * eq

    raise ValueError(f"Unknown stacking method: {method}")


def main():
    p04 = find_preds_csv(NB04_DIR)
    p05_local = PROJECT_ROOT / "artifacts" / "upgraded_models" / "predictions_all_splits.csv"
    p05 = p05_local if p05_local.is_file() else find_preds_csv(NB05_DIR)
    p06 = find_preds_csv(NB06_DIR)

    logger.info("=" * 76)
    logger.info("MEGA CROSS-FAMILY ENSEMBLE & CAUSAL OOS STACKING (NB 04 + 05 + 06)")
    logger.info("=" * 76)
    logger.info("NB04 (LSTM/GRU)      : %s", p04)
    logger.info("NB05 (Tabular)       : %s", p05)
    logger.info("NB06 (ANN/DL/CatB)   : %s", p06)

    if p04 is None or p05 is None:
        raise FileNotFoundError("Missing Notebook 04 or Notebook 05 predictions CSV.")
    if p06 is None:
        logger.warning(
            "Notebook 06 predictions not found under %s — run notebooks/06_ann_deep_ensemble_kaggle.ipynb "
            "on Kaggle and extract into artifacts/upgraded_models/notebook-6/ first.",
            NB06_DIR,
        )
        return

    need_04 = ["LSTM_Huber_CS", "GRU_Huber_CS"]
    need_05 = ["Ridge_CS", "RF_Raw", "XGB_Rank_CS", "XGB_Huber_CS", "XGB_Cls_Base36", "LGBM_Cls_CS"]
    need_06 = [
        "ElasticNet_CS", "ExtraTrees_CS",
        "CatBoost_Huber_CS", "CatBoost_Cls_CS", "CatBoost_Rank_CS",
        "ANN_ResMLP_CS", "ANN_RankMLP_CS", "TCN_CS", "CS_Transformer",
    ]

    df04 = pd.read_csv(p04, parse_dates=["Date"])
    df05 = pd.read_csv(p05, parse_dates=["Date"])
    df06 = pd.read_csv(p06, parse_dates=["Date"])

    combined = pd.concat([
        df04[df04["model"].isin(need_04)],
        df05[df05["model"].isin(need_05)],
        df06[df06["model"].isin(need_06)],
    ], ignore_index=True)

    present_models = sorted(combined["model"].unique().tolist())
    logger.info("Loaded %d base models: %s", len(present_models), present_models)

    # Load daily returns & market vol for exact daily MTM portfolio backtest
    feat_df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    stocks = feat_df[feat_df["Ticker"] != "^NSEI"].copy()
    r1_all = stocks.pivot_table(index="Date", columns="Ticker", values="fwd_return_1d", aggfunc="first")
    ew_all = r1_all.mean(axis=1)
    mkt_vol_all = stocks.groupby("Date")["mkt_vol_20d"].first()

    # Candidate ensembles (automatically filter to present models in case CatBoost was skipped)
    def keep_present(cols: list[str]) -> list[str]:
        return [c for c in cols if c in present_models]

    tab_core = keep_present(["Ridge_CS", "ElasticNet_CS", "RF_Raw", "ExtraTrees_CS", "XGB_Rank_CS", "CatBoost_Rank_CS"])
    nn_core = keep_present(["GRU_Huber_CS", "LSTM_Huber_CS", "ANN_RankMLP_CS", "TCN_CS", "CS_Transformer"])
    best_each = keep_present(["RF_Raw", "XGB_Rank_CS", "CatBoost_Rank_CS", "GRU_Huber_CS", "TCN_CS", "CS_Transformer"])
    all_core = keep_present([
        "Ridge_CS", "ElasticNet_CS", "RF_Raw", "ExtraTrees_CS", "XGB_Rank_CS", "LGBM_Cls_CS", "CatBoost_Rank_CS",
        "GRU_Huber_CS", "LSTM_Huber_CS", "ANN_RankMLP_CS", "TCN_CS", "CS_Transformer",
    ])

    fixed_ensembles = {
        "Mega_TabOnly": tab_core,
        "Mega_NNOnly": nn_core,
        "Mega_BestOfEach": best_each,
        "Mega_AllCore": all_core,
    }

    horizons = sorted(combined["horizon"].unique())
    splits = sorted(combined["split"].unique())
    eval_models = (
        keep_present(["RF_Raw", "XGB_Rank_CS", "XGB_Cls_Base36", "CatBoost_Rank_CS", "GRU_Huber_CS", "LSTM_Huber_CS",
                      "ANN_ResMLP_CS", "ANN_RankMLP_CS", "TCN_CS", "CS_Transformer"])
        + list(fixed_ensembles.keys())
        + ["OOS_ShrunkIC_Stack", "OOS_PosRidge_Stack"]
    )

    corr_rows, sum_rows, weight_rows = [], [], []
    wide_by_h = {}

    for h in horizons:
        sub = combined[combined["horizon"] == h]
        piv = sub.pivot_table(index=["Date", "Ticker", "split"], columns="model", values="signal_score", aggfunc="first").dropna().reset_index()
        ref_m = "GRU_Huber_CS" if "GRU_Huber_CS" in piv.columns else present_models[0]
        meta = sub[sub["model"] == ref_m][["Date", "Ticker", "split", "fwd_return", "fwd_cs_excess"]].drop_duplicates(["Date", "Ticker", "split"])
        wide = piv.merge(meta, on=["Date", "Ticker", "split"], how="inner")

        # Cross-sectional rank-normalize base models to [-0.5, +0.5] per Date
        rk = pd.DataFrame(index=wide.index)
        for m in present_models:
            rk[m] = wide.groupby("Date")[m].rank(pct=True) - 0.5
        rk["Date"] = wide["Date"].values
        rk["split"] = wide["split"].values
        rk["fwd_return"] = wide["fwd_return"].values

        # Fixed zero-tuning ensembles
        for ens_name, members in fixed_ensembles.items():
            wide[ens_name] = rk[members].mean(axis=1).values

        # Strict causal expanding-OOS stacking across splits 1..k-1 (PURGED by h+1 trading days!) -> predict split k
        uniq_h_dates = np.sort(wide["Date"].unique())
        for stack_name, method in [("OOS_ShrunkIC_Stack", "shrunk_ic"), ("OOS_PosRidge_Stack", "pos_ridge")]:
            oof_scores = np.zeros(len(wide), dtype=np.float64)
            for idx_s, sp in enumerate(splits):
                cur_mask = (wide["split"] == sp).values
                cur_start = pd.Timestamp(wide.loc[cur_mask, "Date"].min())
                ts_pos = int(np.searchsorted(uniq_h_dates, np.datetime64(cur_start), side="left"))
                purge_pos = max(ts_pos - h - 1, 0)
                purge_dt = pd.Timestamp(uniq_h_dates[purge_pos]) if idx_s > 0 else pd.Timestamp("1900-01-01")
                past_df = rk[rk["split"].isin(splits[:idx_s]) & (rk["Date"] <= purge_dt)]
                w = fit_oos_weights(past_df, all_core, method=method, shrink_eq=0.5, ridge_alpha=5000.0)
                oof_scores[cur_mask] = rk.loc[cur_mask, all_core].values @ w
                weight_rows.append({
                    "horizon": h, "split": sp, "method": stack_name,
                    "past_max_date": str(past_df["Date"].max().date()) if not past_df.empty else "",
                    **{m: round(float(wt), 4) for m, wt in zip(all_core, w)},
                })
            wide[stack_name] = oof_scores

        # Cross-family correlation matrix
        cm = rk[present_models].corr(method="spearman")
        for m1 in present_models:
            for m2 in present_models:
                corr_rows.append({"horizon": h, "model_a": m1, "model_b": m2, "rank_corr": round(float(cm.loc[m1, m2]), 4)})

        # Predictive summary
        y_cs = (wide["fwd_cs_excess"] > 0).astype(int)
        for m in eval_models:
            ic_all, rt_all = compute_cs_ic(wide, m, "fwd_return")
            ic_dev, _ = compute_cs_ic(wide[wide["split"] != "split_6_final"], m, "fwd_return")
            ic_hld, _ = compute_cs_ic(wide[wide["split"] == "split_6_final"], m, "fwd_return")
            sp_pos = sum(1 for sp in splits if compute_cs_ic(wide[wide["split"] == sp], m, "fwd_return")[0] > 0)
            auc_cs = roc_auc_score(y_cs, wide[m])
            acc_cs = accuracy_score(y_cs, (wide[m] > 0).astype(int))
            sum_rows.append({
                "horizon": h, "model": m,
                "cs_ic_all": round(ic_all, 4),
                "adj_t_all": round(rt_all / np.sqrt(h), 2),
                "cs_ic_20_24": round(ic_dev, 4),
                "cs_ic_25H1": round(ic_hld, 4),
                "splits_pos": f"{sp_pos}/6",
                "auc_cs": round(auc_cs, 4),
                "acc_cs": round(acc_cs, 4),
            })

        wide_by_h[h] = wide

    pd.DataFrame(corr_rows).to_csv(OUT_DIR / "mega_rank_corr.csv", index=False)
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(OUT_DIR / "mega_summary.csv", index=False)
    pd.DataFrame(weight_rows).to_csv(OUT_DIR / "mega_oos_stack_weights.csv", index=False)

    for h in horizons:
        logger.info(
            "\n=== HORIZON %dd — MEGA CROSS-FAMILY COMPARISON ===\n%s",
            h, sum_df[sum_df["horizon"] == h].sort_values("cs_ic_all", ascending=False).to_string(index=False),
        )

    # Exact daily MTM post-cost backtest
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
        for m in eval_models:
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
                    # Use date-matched (and vol-targeted/cash-matched for VolTg) EW-15 benchmark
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
    sdf.to_csv(OUT_DIR / "mega_strategy_grid.csv", index=False)

    for rule, rt, cash, title in [
        ("Top5_Tranche_20d", 28.0, 0.0, "PURE STOCK SELECTION — Top5_Tranche_20d (28 bps RT, 0% cash)"),
        ("Top5_Tr20_VolTg", 28.0, 6.0, "ML + VOL-TARGETING — Top5_Tr20_VolTg (28 bps RT, 6% cash)"),
        ("CoreTilt_Tr20", 28.0, 0.0, "LOW-TURNOVER CORE TILT — CoreTilt_Tr20 (28 bps RT, 0% cash)"),
        ("LS_Top5Bot5_Tr20", 10.0, 0.0, "MARKET-NEUTRAL L/S — FUTURES PROXY (10 bps RT)"),
    ]:
        top = sdf[(sdf["rule"] == rule) & (sdf["rt_bps"] == rt) & (sdf["cash_pct"] == cash)].sort_values("sharpe", ascending=False).head(12)
        logger.info(
            "\n=== %s ===\n%s", title,
            top[["horizon", "model", "cagr_pct", "sharpe", "sharpe_rf6", "max_dd_pct", "turn_x_yr", "ann_alpha_pct", "alpha_nw_t", "cagr_20_24", "cagr_25H1"]].to_string(index=False),
        )

    logger.info("Saved mega-ensemble artifacts to %s", OUT_DIR)


if __name__ == "__main__":
    main()
