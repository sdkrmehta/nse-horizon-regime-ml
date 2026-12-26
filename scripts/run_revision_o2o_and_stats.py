"""Compute primary executable Open-to-Open (O2O: AdjOpen[t+2]/AdjOpen[t+1]-1) backtests,
BY-FDR dependence-robust multiplicity sensitivity, correlation-adjusted effective DSR trial
counts (N_eff via eigenvalue participation ratio), O2O HAC/MBB power analysis, detailed DP
drag decomposition (CAGR diff + sum(DP/NAV)), and data-funnel / ^NSEI missing-date audit.

Does NOT modify or delete existing C2C CSVs (preserves full provenance).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from v2_comprehensive_analysis import (
    RF_ANNUAL,
    TRADING_DAYS,
    bh_fdr,
    compute_historical_leg_rates,
    expected_max_sr,
    moving_block_bootstrap_mean_se,
    newey_west_stats,
    psr,
    simulate_weights,
    topk_weights_tie_fair,
)

OUT_DIR = ROOT / "results/tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def by_fdr(pvals: np.ndarray) -> np.ndarray:
    m = len(pvals)
    c_m = float(np.sum(1.0 / np.arange(1, m + 1)))
    order = np.argsort(pvals)
    qvals = np.empty(m, dtype=float)
    prev = 1.0
    for r in range(m - 1, -1, -1):
        idx = order[r]
        q = min(prev, float(pvals[idx]) * m * c_m / (r + 1))
        qvals[idx] = q
        prev = q
    return qvals


def eff_trials_participation(ret_df: pd.DataFrame) -> tuple[float, float, int]:
    """Eigenvalue participation ratio N_eff = (tr R)^2 / tr(R^2) and mean off-diag corr."""
    clean = ret_df.dropna(axis=1, how="all").fillna(0.0)
    stds = clean.std(axis=0)
    clean = clean.loc[:, stds > 1e-12]
    k = clean.shape[1]
    if k <= 1:
        return float(k), 1.0, k
    corr = np.corrcoef(clean.to_numpy(dtype=np.float64), rowvar=False)
    corr = np.where(np.isfinite(corr), corr, 0.0)
    np.fill_diagonal(corr, 1.0)
    tr_r = float(np.trace(corr))
    tr_r2 = float(np.sum(corr * corr))
    n_eff = (tr_r * tr_r) / max(tr_r2, 1e-12)
    off_mask = ~np.eye(k, dtype=bool)
    mean_rho = float(corr[off_mask].mean())
    return n_eff, mean_rho, k


def sim_o2o_cost_size(
    weights: pd.DataFrame,
    r1_mat: pd.DataFrame,
    buy_r: np.ndarray,
    sell_r: np.ndarray,
    dp_inr_arr: np.ndarray,
    slip_rt_bps: float,
    brok_mode: str,
    init_cap: float,
    brok_pct: float = 0.0003,
    brok_cap: float = 20.0,
    gst_rate: float = 0.18,
    cash_ann: float = 0.0,
) -> dict:
    r1_al = r1_mat.reindex(weights.index)[weights.columns].fillna(0.0).to_numpy(dtype=np.float64)
    w_arr = weights.to_numpy(dtype=np.float64)
    n_d = len(w_arr)
    dw = np.vstack([w_arr[0:1], w_arr[1:] - w_arr[:-1]])
    buys = np.maximum(dw, 0.0)
    sells = np.maximum(-dw, 0.0)
    slip_half = (slip_rt_bps / 10000.0) / 2.0

    nav = float(init_cap)
    nav_nodp = float(init_cap)
    net_rets = np.empty(n_d, dtype=np.float64)
    nodp_rets = np.empty(n_d, dtype=np.float64)
    tot_cost = 0.0
    tot_traded = 0.0
    dp_sum = 0.0
    brok_sum = 0.0
    sell_events = 0
    dp_rupees = 0.0
    tickets = []
    ruined = False
    ruined_nodp = False

    for t in range(n_d):
        gr = float(np.dot(w_arr[t], r1_al[t]))
        gexp = min(float(np.abs(w_arr[t]).sum()), 1.0)
        cash_r = (1.0 - gexp) * (cash_ann / TRADING_DAYS)
        if nav <= 0.0:
            net_rets[t] = 0.0
        else:
            b_n = buys[t] * nav
            s_n = sells[t] * nav
            s_mask = s_n > 1.0
            n_s = int(s_mask.sum())
            sell_events += n_s
            if n_s > 0:
                tickets.extend(s_n[s_mask].tolist())
            st_sl = float(b_n.sum() * (buy_r[t] + slip_half) + s_n.sum() * (sell_r[t] + slip_half))
            dp = float(n_s * dp_inr_arr[t]) if dp_inr_arr[t] > 0 else 0.0
            dp_rupees += dp
            brk = 0.0
            if brok_mode == "retail_003pct_cap20":
                bo = np.where(b_n > 1.0, np.minimum(b_n * brok_pct, brok_cap), 0.0)
                so = np.where(s_n > 1.0, np.minimum(s_n * brok_pct, brok_cap), 0.0)
                brk = float((bo.sum() + so.sum()) * (1.0 + gst_rate))
            cost = st_sl + dp + brk
            nr = gr + cash_r - cost / nav
            tot_cost += cost
            tot_traded += float(b_n.sum() + s_n.sum())
            dp_sum += min(dp / nav, 1.0)
            brok_sum += min(brk / nav, 1.0)
            if nr <= -1.0:
                net_rets[t] = -1.0
                nav = 0.0
                ruined = True
            else:
                net_rets[t] = nr
                nav *= 1.0 + nr

        if nav_nodp <= 0.0:
            nodp_rets[t] = 0.0
        else:
            b0 = buys[t] * nav_nodp
            s0 = sells[t] * nav_nodp
            st_sl0 = float(b0.sum() * (buy_r[t] + slip_half) + s0.sum() * (sell_r[t] + slip_half))
            brk0 = 0.0
            if brok_mode == "retail_003pct_cap20":
                bo0 = np.where(b0 > 1.0, np.minimum(b0 * brok_pct, brok_cap), 0.0)
                so0 = np.where(s0 > 1.0, np.minimum(s0 * brok_pct, brok_cap), 0.0)
                brk0 = float((bo0.sum() + so0.sum()) * (1.0 + gst_rate))
            nr0 = gr + cash_r - (st_sl0 + brk0) / nav_nodp
            if nr0 <= -1.0:
                nodp_rets[t] = -1.0
                nav_nodp = 0.0
                ruined_nodp = True
            else:
                nodp_rets[t] = nr0
                nav_nodp *= 1.0 + nr0

    ny = n_d / TRADING_DAYS
    r_s = pd.Series(net_rets, index=weights.index)
    term = float((1.0 + r_s).prod())
    cagr = -100.0 if (ruined or term <= 0.0) else (term ** (1.0 / ny) - 1.0) * 100.0
    term0 = float((1.0 + pd.Series(nodp_rets)).prod())
    cagr_nodp = -100.0 if (ruined_nodp or term0 <= 0.0) else (term0 ** (1.0 / ny) - 1.0) * 100.0
    vol = float(r_s.std() * np.sqrt(TRADING_DAYS))
    sh0 = float(r_s.mean() * TRADING_DAYS / vol) if vol > 0 else 0.0
    sh6 = float((r_s.mean() * TRADING_DAYS - RF_ANNUAL) / vol) if vol > 0 else 0.0
    eq = (1.0 + r_s).cumprod()
    mdd = float((eq / eq.cummax().replace(0.0, np.nan) - 1.0).min()) * 100.0
    one_way_not = 0.5 * tot_traded
    eff_rt = (tot_cost / max(one_way_not, 1.0)) * 10000.0
    return {
        "net_cagr_pct": round(cagr, 2),
        "cagr_nodp_pct": round(cagr_nodp, 2),
        "dp_cagr_diff_pp": round(cagr_nodp - cagr, 2),
        "dp_drag_sum_pp_yr": round((dp_sum / ny) * 100.0, 2),
        "brok_drag_pp_yr": round((brok_sum / ny) * 100.0, 2),
        "sharpe_rf0": round(sh0, 2),
        "sharpe_rf6": round(sh6, 2),
        "max_dd_pct": round(mdd, 2),
        "avg_eff_rt_bps": round(eff_rt, 2),
        "sell_scrip_days_yr": round(sell_events / ny, 1),
        "median_sell_inr": round(float(np.median(tickets)), 0) if tickets else 0.0,
        "total_dp_inr": round(dp_rupees, 2),
        "ruined": bool(ruined),
    }


def main() -> None:
    print("=== LOADING DATA & ARTIFACTS ===")
    ft = pd.read_csv(ROOT / "data/processed/features_targets.csv", parse_dates=["Date"])
    raw_ohlcv = pd.read_csv(ROOT / "data/processed/all_stocks_ohlcv.csv", parse_dates=["Date"])
    costs_cfg = yaml.safe_load((ROOT / "configs/costs.yaml").read_text(encoding="utf-8"))
    feat_list = [l.strip() for l in (ROOT / "data/processed/feature_list.txt").read_text().splitlines() if l.strip()]

    stk_raw = raw_ohlcv[raw_ohlcv["Ticker"] != "^NSEI"].sort_values(["Ticker", "Date"]).copy()
    nsei_raw = raw_ohlcv[raw_ohlcv["Ticker"] == "^NSEI"].sort_values("Date").copy()
    stk_raw["adj_ratio"] = stk_raw["Adj Close"] / stk_raw["Close"].replace(0, np.nan)
    stk_raw["adj_open"] = stk_raw["Open"] * stk_raw["adj_ratio"]
    stk_raw["fwd_c2c_1d"] = stk_raw.groupby("Ticker")["Adj Close"].shift(-1) / stk_raw["Adj Close"] - 1.0
    stk_raw["fwd_o2o_1d"] = stk_raw.groupby("Ticker")["adj_open"].shift(-2) / stk_raw.groupby("Ticker")["adj_open"].shift(-1) - 1.0
    stk_raw["fwd_pr_c2c_1d"] = stk_raw.groupby("Ticker")["Close"].shift(-1) / stk_raw["Close"] - 1.0
    stk_raw["fwd_pr_o2o_1d"] = stk_raw.groupby("Ticker")["Open"].shift(-2) / stk_raw.groupby("Ticker")["Open"].shift(-1) - 1.0

    # Benchmark O2O & C2C
    nsei_raw["fwd_c2c_1d"] = nsei_raw["Close"].shift(-1) / nsei_raw["Close"] - 1.0
    nsei_raw["fwd_o2o_1d"] = nsei_raw["Open"].shift(-2) / nsei_raw["Open"].shift(-1) - 1.0

    r1_c2c = stk_raw.pivot_table(index="Date", columns="Ticker", values="fwd_c2c_1d", aggfunc="first")
    r1_o2o = stk_raw.pivot_table(index="Date", columns="Ticker", values="fwd_o2o_1d", aggfunc="first")
    r1_pr_c2c = stk_raw.pivot_table(index="Date", columns="Ticker", values="fwd_pr_c2c_1d", aggfunc="first")
    r1_pr_o2o = stk_raw.pivot_table(index="Date", columns="Ticker", values="fwd_pr_o2o_1d", aggfunc="first")
    b_c2c = nsei_raw.set_index("Date")["fwd_c2c_1d"]
    b_o2o = nsei_raw.set_index("Date")["fwd_o2o_1d"]
    mkt_vol = ft[ft["Ticker"] != "^NSEI"].groupby("Date")["mkt_vol_20d"].first().sort_index()

    # ── 1. Data Funnel & ^NSEI Missing Dates Audit ────────────────────────────
    stk_dates = sorted(stk_raw["Date"].unique())
    nsei_dset = set(nsei_raw["Date"].unique())
    missing_nsei = [
        {
            "date": str(pd.Timestamp(d).date()),
            "period": "OOS" if pd.Timestamp(d) >= pd.Timestamp("2020-01-01") else "TRAIN",
            "imputation": "bfill_from_2015-01-02" if pd.Timestamp(d) == pd.Timestamp("2015-01-01") else "ffill",
            "in_benchmark_return_series": bool(pd.Timestamp(d) in nsei_dset),
        }
        for d in stk_dates if d not in nsei_dset
    ]
    stk_ft = ft[ft["Ticker"] != "^NSEI"]
    oos_stk = stk_ft[stk_ft["Date"] >= pd.Timestamp("2020-01-01")]
    oos_nan_mask = oos_stk[feat_list].isna()
    funnel = {
        "raw_stock_rows": int(len(stk_raw)),
        "raw_stock_dates": int(len(stk_dates)),
        "raw_nsei_rows": int(len(nsei_raw)),
        "combined_rows": int(len(ft)),
        "nsei_missing_dates_count": len(missing_nsei),
        "nsei_missing_dates": missing_nsei,
        "zero_vol_stock_rows": int((stk_raw["Volume"] == 0).sum()),
        "full_rows_with_any_nan_feature": int(stk_ft[feat_list].isna().any(axis=1).sum()),
        "oos_stock_rows_raw": int(len(oos_stk)),
        "oos_dates_raw": int(oos_stk["Date"].nunique()),
        "oos_rows_with_any_nan_feature": int(oos_nan_mask.any(axis=1).sum()),
        "oos_dates_with_nan_feature": int(oos_stk[oos_nan_mask.any(axis=1)]["Date"].nunique()),
        "oos_nan_feature_cells": int(oos_nan_mask.sum().sum()),
        "oos_aligned_1d_c2c_rows": int((oos_stk["fwd_return_1d"].notna()).sum()),
        "oos_aligned_1d_o2o_rows": int((stk_raw[stk_raw["Date"] >= "2020-01-01"]["fwd_o2o_1d"].notna()).sum()),
        "oos_aligned_5d_rows": int((oos_stk["fwd_return_5d"].notna()).sum()),
        "oos_aligned_10d_rows": int((oos_stk["fwd_return_10d"].notna()).sum()),
        "oos_aligned_20d_rows": int((oos_stk["fwd_return_20d"].notna()).sum()),
        "bfill_2015_01_01_oos_leak": False,
        "bfill_note": "2015-01-01 is row 0; longest trailing feature window is 252 trading days (~2016-01), so zero OOS 2020-2025 features reference the backfilled 2015-01-01 ^NSEI bar.",
        "nsei_oos_missing_2020_11_14_note": "2020-11-14 (Diwali Muhurat Saturday session) was absent from Yahoo ^NSEI; forward-filled for features and 0.0% in aligned benchmark return series.",
    }
    (OUT_DIR / "v2_data_funnel_and_nsei_audit.json").write_text(json.dumps(funnel, indent=2), encoding="utf-8")
    print(f"Saved v2_data_funnel_and_nsei_audit.json ({len(missing_nsei)} missing ^NSEI dates)")

    # ── 2. BY-FDR Multiplicity Sensitivity (IC 96 & Regime 60) ────────────────
    ic_df = pd.read_csv(OUT_DIR / "v2_ic_stats_hac_fdr.csv")
    ic_df["by_q_96"] = by_fdr(ic_df["nw_p"].values)
    ic_df["pass_by_05"] = ic_df["by_q_96"] < 0.05
    ic_df["test_class"] = "confirmatory_base_ic"
    ic_df.to_csv(OUT_DIR / "v2_ic_stats_by_fdr.csv", index=False)

    reg_df = pd.read_csv(OUT_DIR / "v2_regime_analysis.csv")
    reg_df["het_by_q_60"] = np.round(by_fdr(reg_df["het_p"].fillna(1.0).values), 4)
    reg_df["boot_wald_by_q_60"] = np.round(by_fdr(reg_df["boot_wald_p"].fillna(1.0).values), 4)
    reg_df.to_csv(OUT_DIR / "v2_regime_analysis_by_fdr.csv", index=False)
    print(f"BY-FDR IC: {ic_df['pass_by_05'].sum()}/96 (1d={ic_df[ic_df['horizon']==1]['pass_by_05'].sum()}/24, 5d={ic_df[ic_df['horizon']==5]['pass_by_05'].sum()}/24, 10d={ic_df[ic_df['horizon']==10]['pass_by_05'].sum()}/24, 20d={ic_df[ic_df['horizon']==20]['pass_by_05'].sum()}/24)")
    print(f"BY-FDR Regime: Q={(reg_df['het_by_q_60']<0.05).sum()}/60 | MBB={(reg_df['boot_wald_by_q_60']<0.05).sum()}/60")

    # ── 3. Load Track A Predictions & Compute Effective Trial Counts N_eff ────
    p04 = pd.read_csv(ROOT / "artifacts/upgraded_models/notebook-4/predictions_all_splits (1).csv", parse_dates=["Date"])
    p05 = pd.read_csv(ROOT / "artifacts/upgraded_models/predictions_all_splits.csv", parse_dates=["Date"])
    p06 = pd.read_csv(ROOT / "artifacts/upgraded_models/notebook-6/predictions_all_splits.csv", parse_dates=["Date"])

    base_04 = ["LSTM_Huber_CS", "GRU_Huber_CS"]
    base_05 = [
        "Reversal2d", "Mom20d", "Ridge_CS", "LogReg_Raw", "LogReg_CS", "RF_Raw",
        "XGB_Cls_Base36", "XGB_Cls_Raw", "XGB_Cls_CS", "XGB_Huber_CS", "XGB_Rank_CS",
        "LGBM_Cls_CS", "LGBM_Huber_CS",
    ]
    base_06 = [
        "ElasticNet_CS", "ExtraTrees_CS", "CatBoost_Huber_CS", "CatBoost_Cls_CS",
        "CatBoost_Rank_CS", "ANN_ResMLP_CS", "ANN_RankMLP_CS", "TCN_CS", "CS_Transformer",
    ]
    all_base = pd.concat([
        p04[p04["model"].isin(base_04)],
        p05[p05["model"].isin(base_05)],
        p06[p06["model"].isin(base_06)],
    ], ignore_index=True)

    def piv(df_s, h, m):
        return df_s[(df_s["horizon"] == h) & (df_s["model"] == m)].pivot_table(index="Date", columns="Ticker", values="signal_score").sort_index()

    # Build O2O daily active return series across ALL 96 (24x4) Top5Tr20 strategies!
    # Exclude 2025-06-26 (where fwd_o2o_1d is NaN for all tickers) to prevent phantom 0% tail day.
    valid_o2o_dates = r1_o2o.index[r1_o2o.notna().sum(axis=1) > 0]

    def exec_idx(raw_idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
        return raw_idx.intersection(valid_o2o_dates)

    # Full unified 24x4 O2O Top5Tr20 matrix + NB05 Top5Tr20 + NB05 full 294 active returns
    uni_active = {}
    uni_irs = []
    nb05_t20_active = {}
    nb05_t20_irs = []
    for (h_u, m_u), g_u in all_base.groupby(["horizon", "model"]):
        sp_u = g_u.pivot_table(index="Date", columns="Ticker", values="signal_score").sort_index()
        idx_u = exec_idx(sp_u.index)
        w_u = topk_weights_tie_fair(sp_u.reindex(idx_u), k=5).rolling(20, min_periods=1).mean()
        net_u, _ = simulate_weights(w_u, r1_o2o, 28.0, 0.0)
        ew_u = r1_o2o.reindex(idx_u).mean(axis=1).fillna(0.0)
        diff_u = (net_u - ew_u).dropna()
        uni_active[(int(h_u), str(m_u))] = diff_u
        if diff_u.std() > 0:
            uni_irs.append(float(diff_u.mean() / diff_u.std()))
        if m_u in base_05:
            nb05_t20_active[(int(h_u), str(m_u))] = diff_u
            if diff_u.std() > 0:
                nb05_t20_irs.append(float(diff_u.mean() / diff_u.std()))

    uni_mat = pd.DataFrame(uni_active)
    n_eff_96, rho_96, k_96 = eff_trials_participation(uni_mat)
    # 1d subset (24 models)
    mat_24 = pd.DataFrame({k: v for k, v in uni_active.items() if k[0] == 1})
    n_eff_24, rho_24, k_24 = eff_trials_participation(mat_24)
    # NB05 56 Top5Tr20
    t20_mat = pd.DataFrame(nb05_t20_active)
    n_eff_52, rho_52, k_52 = eff_trials_participation(t20_mat)  # 13 base NB05 x 4 = 52 (+Ensemble_CS=56)

    # Also compute true O2O NB05 294-pool IR variance (approximate with actual sg5 grid? Better: compute exact O2O for core NB05!)
    # Check sg5 IR variance (C2C) alongside exact O2O unified-96 & NB05-52!
    sg5 = pd.read_csv(ROOT / "artifacts/upgraded_models/strategy_grid.csv")
    cf = pd.read_csv(ROOT / "artifacts/upgraded_models/cross_family_strategy_grid.csv")
    mg = pd.read_csv(ROOT / "artifacts/upgraded_models/mega_ensemble/mega_strategy_grid.csv")
    full_pool_sg5 = sg5[(sg5["rule"] != "LS_Top5Bot5_Tr20") & (sg5["rt_bps"] == 28.0) & (sg5["cash_pct"] == 0.0)]
    ir_var_294_c2c = float(np.var(full_pool_sg5["ir"].dropna().values / np.sqrt(TRADING_DAYS), ddof=1))
    s510 = {}
    for gd in (sg5, cf, mg):
        for _, rr in gd[(gd["rt_bps"] == 28.0) & (gd["cash_pct"] == 0.0)].iterrows():
            kk = (int(rr["horizon"]), str(rr["model"]), str(rr["rule"]))
            if kk not in s510 and pd.notna(rr["ir"]):
                s510[kk] = float(rr["ir"])
    ir_var_510_c2c = float(np.var(np.array(list(s510.values())) / np.sqrt(TRADING_DAYS), ddof=1))
    ir_var_uni96_o2o = float(np.var(uni_irs, ddof=1))
    ir_var_t20_o2o = float(np.var(nb05_t20_irs, ddof=1))

    # Build exact O2O active-return matrix for ALL 294 NB05 configs? Fast: 294 takes ~2s!
    nb05_models_14 = [m for m in sorted(p05["model"].unique()) if m != "Naive"]
    rules_6 = ["EW_Pos", "Top5_Tranche_5d", "Top5_Tranche_10d", "Top5_Tranche_20d", "Top5_Tr20_VolTg", "CoreTilt_Tr20"]

    def get_vt_scale(idx_dates: pd.DatetimeIndex, df_src: pd.DataFrame, h: int, m: str) -> pd.Series:
        sub = df_src[(df_src["horizon"] == h) & (df_src["model"] == m)][["Date", "split"]].drop_duplicates("Date").sort_values("Date")
        q_map = {sp: float(mkt_vol[mkt_vol.index < g["Date"].min()].dropna().quantile(0.75)) for sp, g in sub.groupby("split")}
        q_s = pd.Series(sub["split"].map(q_map).values, index=sub["Date"].values).reindex(idx_dates).ffill().bfill()
        mv = mkt_vol.reindex(idx_dates).ffill()
        return pd.Series(np.where(mv > q_s, np.clip(q_s / mv, 0.4, 1.0), 1.0), index=idx_dates)

    def build_rule_weights(sp_piv: pd.DataFrame, rule: str, df_src: pd.DataFrame, h: int, m: str) -> pd.DataFrame:
        if rule == "EW_Pos":
            pos = (sp_piv > 0).astype(float)
            return pos.div(pos.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
        if rule == "Top5_Tranche_5d":
            return topk_weights_tie_fair(sp_piv, 5).rolling(5, min_periods=1).mean()
        if rule == "Top5_Tranche_10d":
            return topk_weights_tie_fair(sp_piv, 5).rolling(10, min_periods=1).mean()
        if rule == "Top5_Tranche_20d":
            return topk_weights_tie_fair(sp_piv, 5).rolling(20, min_periods=1).mean()
        if rule == "Top5_Tr20_VolTg":
            w0 = topk_weights_tie_fair(sp_piv, 5).rolling(20, min_periods=1).mean()
            return w0.mul(get_vt_scale(w0.index, df_src, h, m), axis=0)
        if rule == "CoreTilt_Tr20":
            rk = sp_piv.rank(axis=1, pct=True).fillna(0.5)
            tilt = (0.3 + 1.4 * rk).rolling(20, min_periods=1).mean()
            return tilt.div(tilt.sum(axis=1), axis=0)
        raise ValueError(rule)

    o2o_294_active = {}
    o2o_294_irs = []
    for h in [1, 5, 10, 20]:
        for m in nb05_models_14:
            sp_piv = piv(p05, h, m)
            idx_m = exec_idx(sp_piv.index)
            sp_m = sp_piv.reindex(idx_m)
            ew_m = r1_o2o.reindex(idx_m).mean(axis=1).fillna(0.0)
            for rl in rules_6:
                if rl == "Top5_Tranche_5d" and h not in [1, 5]:
                    continue
                if rl == "Top5_Tranche_10d" and h not in [1, 5, 10]:
                    continue
                w_m = build_rule_weights(sp_m, rl, p05, h, m)
                net_m, _ = simulate_weights(w_m, r1_o2o, 28.0, 0.0)
                diff_m = (net_m - ew_m).dropna()
                o2o_294_active[(h, m, rl)] = diff_m
                if diff_m.std() > 0:
                    o2o_294_irs.append(float(diff_m.mean() / diff_m.std()))
    # Note: rule filter yields slightly different count vs sg5 — let's record exact len
    n_294_o2o = len(o2o_294_irs)
    ir_var_294_o2o = float(np.var(o2o_294_irs, ddof=1))
    n_eff_294, rho_294, _ = eff_trials_participation(pd.DataFrame(o2o_294_active))

    dsr_pools = {
        "pool_24_1d_top5tr20_o2o": {
            "N_nominal": k_24, "N_eff_participation": round(n_eff_24, 2), "mean_pairwise_corr": round(rho_24, 3),
            "ir_std_ann": round(float(np.sqrt(ir_var_uni96_o2o * TRADING_DAYS)), 3),
            "note": "Uses unified-96 IR std across 24 1d models",
        },
        "pool_96_all_base_top5tr20_o2o": {
            "N_nominal": k_96, "N_eff_participation": round(n_eff_96, 2), "mean_pairwise_corr": round(rho_96, 3),
            "ir_std_ann": round(float(np.sqrt(ir_var_uni96_o2o * TRADING_DAYS)), 3),
            "E_max_IR_N24": round(expected_max_sr(24, ir_var_uni96_o2o) * np.sqrt(TRADING_DAYS), 3),
            "E_max_IR_Neff": round(expected_max_sr(max(2, int(round(n_eff_96))), ir_var_uni96_o2o) * np.sqrt(TRADING_DAYS), 3),
            "E_max_IR_N96": round(expected_max_sr(k_96, ir_var_uni96_o2o) * np.sqrt(TRADING_DAYS), 3),
        },
        "pool_294_nb05_grid_o2o": {
            "N_nominal": n_294_o2o, "N_eff_participation": round(n_eff_294, 2), "mean_pairwise_corr": round(rho_294, 3),
            "ir_std_ann": round(float(np.sqrt(ir_var_294_o2o * TRADING_DAYS)), 3),
            "E_max_IR_N24": round(expected_max_sr(24, ir_var_294_o2o) * np.sqrt(TRADING_DAYS), 3),
            "E_max_IR_Nfull": round(expected_max_sr(n_294_o2o, ir_var_294_o2o) * np.sqrt(TRADING_DAYS), 3),
        },
        "pool_510_all_grids_c2c_ref": {
            "N_nominal": len(s510),
            "ir_std_ann": round(float(np.sqrt(ir_var_510_c2c * TRADING_DAYS)), 3),
            "E_max_IR_N510": round(expected_max_sr(len(s510), ir_var_510_c2c) * np.sqrt(TRADING_DAYS), 3),
            "note": "Exact union across NB05, cross_family, and mega_ensemble strategy grids (28 bps, 0% cash); C2C reference.",
        },
        "annualization_note": "DSR evaluated on daily active returns (r_strat - r_EW15_TR) under identical O2O execution; annualized IR = daily_IR * sqrt(252); non-normality uses daily skewness and Pearson kurtosis (fisher=False).",
    }
    (OUT_DIR / "v2_dsr_pools_neff.json").write_text(json.dumps(dsr_pools, indent=2), encoding="utf-8")
    print(f"N_eff: 24->{n_eff_24:.1f} (rho={rho_24:.2f}), 96->{n_eff_96:.1f} (rho={rho_96:.2f}), {n_294_o2o}->{n_eff_294:.1f} (rho={rho_294:.2f})")

    # ── 4. Primary Executable O2O Portfolio Audit Table ───────────────────────
    common_o2o = exec_idx(piv(p05, 1, "RF_Raw").index)
    ew_1d_o2o = r1_o2o.reindex(common_o2o).mean(axis=1).fillna(0.0)
    ew_1d_pr_o2o = r1_pr_o2o.reindex(common_o2o).mean(axis=1).fillna(0.0)
    nsei_1d_o2o = b_o2o.reindex(common_o2o).fillna(0.0)
    ew_vt_w = pd.DataFrame(1.0 / r1_o2o.shape[1], index=common_o2o, columns=r1_o2o.columns).mul(get_vt_scale(common_o2o, p05, 1, "RF_Raw"), axis=0)
    ew_vt6_o2o, _ = simulate_weights(ew_vt_w, r1_o2o, 0.0, 0.06)

    # Also build C2C benchmarks on exact 1,359d reference
    common_c2c = piv(p05, 1, "RF_Raw").index
    nsei_1d_c2c = b_c2c.reindex(common_c2c).fillna(0.0)
    ew_pr_c2c = r1_pr_c2c.reindex(common_c2c).mean(axis=1).fillna(0.0)
    ew_tr_c2c = r1_c2c.reindex(common_c2c).mean(axis=1).fillna(0.0)

    def b_row(lbl, br, exec_mode, cash_pct=0.0):
        c = float((1 + br).prod() ** (TRADING_DAYS / len(br)) - 1) * 100
        v = float(br.std() * np.sqrt(TRADING_DAYS))
        eq = (1 + br).cumprod()
        dd = float((eq / eq.cummax() - 1).min()) * 100
        ref_ew = ew_1d_o2o if exec_mode == "O2O" else ew_tr_c2c
        return {
            "strategy": lbl, "exec": exec_mode, "horizon": 0, "rt_bps": 0.0, "cash_pct": cash_pct,
            "n_days": len(br), "cagr_pct": round(c, 2),
            "sharpe_rf0": round(float(br.mean() * TRADING_DAYS / v), 2),
            "sharpe_rf6": round(float((br.mean() * TRADING_DAYS - RF_ANNUAL) / v), 2),
            "max_dd_pct": round(dd, 2), "turn_x_yr": 0.0,
            "alpha_vs_ew_pct": round(float((br - ref_ew.reindex(br.index).fillna(0.0)).mean() * TRADING_DAYS * 100), 2),
            "alpha_nw_t7": np.nan, "alpha_nw_t20": np.nan,
            "dsr_uni96_N24": np.nan, "dsr_uni96_Neff": np.nan, "dsr_uni96_N96": np.nan,
            "dsr_294_N24": np.nan, "dsr_510_N510": np.nan, "cagr_c2c_ref_pct": round(c, 2),
        }

    s_core3_5 = (piv(p05, 5, "RF_Raw").rank(axis=1, pct=True) + piv(p05, 5, "XGB_Rank_CS").rank(axis=1, pct=True) + piv(p04, 5, "GRU_Huber_CS").rank(axis=1, pct=True)) / 3.0 - 0.5
    s_tabtop_1 = (piv(p05, 1, "RF_Raw").rank(axis=1, pct=True) + piv(p05, 1, "XGB_Rank_CS").rank(axis=1, pct=True)) / 2.0 - 0.5

    en1_piv = piv(p05, 1, "Ensemble_CS")
    en1_w = (en1_piv > 0).astype(float)
    en1_w = en1_w.div(en1_w.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)

    cands = [
        ("1d_Ensemble_CS_EW_Pos", en1_w, p05, 1, "Ensemble_CS", False, 0.0),
        ("1d_XGB_Rank_CS_Top5Tr20", topk_weights_tie_fair(piv(p05, 1, "XGB_Rank_CS"), 5).rolling(20, min_periods=1).mean(), p05, 1, "XGB_Rank_CS", False, 0.0),
        ("1d_SuperEns_TabTop_Top5Tr20", topk_weights_tie_fair(s_tabtop_1, 5).rolling(20, min_periods=1).mean(), p05, 1, "RF_Raw", False, 0.0),
        ("5d_XGB_Rank_CS_Top5Tr20", topk_weights_tie_fair(piv(p05, 5, "XGB_Rank_CS"), 5).rolling(20, min_periods=1).mean(), p05, 5, "XGB_Rank_CS", False, 0.0),
        ("5d_SuperEns_Core3_Top5Tr20", topk_weights_tie_fair(s_core3_5, 5).rolling(20, min_periods=1).mean(), p05, 5, "RF_Raw", False, 0.0),
        ("10d_RF_Raw_Top5Tr20", topk_weights_tie_fair(piv(p05, 10, "RF_Raw"), 5).rolling(20, min_periods=1).mean(), p05, 10, "RF_Raw", False, 0.0),
        ("10d_ANN_RankMLP_CS_Top5Tr20", topk_weights_tie_fair(piv(p06, 10, "ANN_RankMLP_CS"), 5).rolling(20, min_periods=1).mean(), p06, 10, "ANN_RankMLP_CS", False, 0.0),
        ("10d_LSTM_Huber_CS_Top5Tr20", topk_weights_tie_fair(piv(p04, 10, "LSTM_Huber_CS"), 5).rolling(20, min_periods=1).mean(), p04, 10, "LSTM_Huber_CS", False, 0.0),
        ("20d_RF_Raw_Top5Tr20", topk_weights_tie_fair(piv(p05, 20, "RF_Raw"), 5).rolling(20, min_periods=1).mean(), p05, 20, "RF_Raw", False, 0.0),
        ("20d_XGB_Cls_Base36_Top5Tr20", topk_weights_tie_fair(piv(p05, 20, "XGB_Cls_Base36"), 5).rolling(20, min_periods=1).mean(), p05, 20, "XGB_Cls_Base36", False, 0.0),
        ("10d_LSTM_Huber_CS_VolTg6", topk_weights_tie_fair(piv(p04, 10, "LSTM_Huber_CS"), 5).rolling(20, min_periods=1).mean(), p04, 10, "LSTM_Huber_CS", True, 0.06),
        ("20d_XGB_Cls_Base36_VolTg6", topk_weights_tie_fair(piv(p05, 20, "XGB_Cls_Base36"), 5).rolling(20, min_periods=1).mean(), p05, 20, "XGB_Cls_Base36", True, 0.06),
    ]

    o2o_rows = [
        b_row("BENCH_NSEI_PR_O2O", nsei_1d_o2o, "O2O"),
        b_row("BENCH_EW15_PR_O2O", ew_1d_pr_o2o, "O2O"),
        b_row("BENCH_EW15_TR_O2O", ew_1d_o2o, "O2O"),
        b_row("BENCH_EW15_VolTg6_TR_O2O", ew_vt6_o2o, "O2O", 6.0),
        b_row("BENCH_NSEI_PR_C2C_REF", nsei_1d_c2c, "C2C"),
        b_row("BENCH_EW15_PR_C2C_REF", ew_pr_c2c, "C2C"),
        b_row("BENCH_EW15_TR_C2C_REF", ew_tr_c2c, "C2C"),
    ]

    for lbl, w0, src_df, h, ref_m, vt, cash in cands:
        idx_o = exec_idx(w0.index)
        wo = w0.reindex(idx_o)
        wc = w0.copy()
        if vt:
            sc_o = get_vt_scale(idx_o, src_df, h, ref_m)
            wo = wo.mul(sc_o, axis=0)
            wc = wc.mul(get_vt_scale(wc.index, src_df, h, ref_m), axis=0)
        net_o, turn_o = simulate_weights(wo, r1_o2o, 28.0, cash)
        net_c, _ = simulate_weights(wc, r1_c2c, 28.0, cash)
        bench_o = simulate_weights(
            pd.DataFrame(1.0 / wo.shape[1], index=idx_o, columns=wo.columns).mul(get_vt_scale(idx_o, src_df, h, ref_m) if vt else 1.0, axis=0),
            r1_o2o, 0.0, cash,
        )[0]
        c_o = float((1 + net_o).prod() ** (TRADING_DAYS / len(net_o)) - 1) * 100
        c_c = float((1 + net_c).prod() ** (TRADING_DAYS / len(net_c)) - 1) * 100
        v_o = float(net_o.std() * np.sqrt(TRADING_DAYS))
        eq_o = (1 + net_o).cumprod()
        dd_o = float((eq_o / eq_o.cummax() - 1).min()) * 100
        diff_o = (net_o - bench_o).dropna()
        mu_ex, _, t7, _, _ = newey_west_stats(diff_o.values)
        _, _, t20, _, _ = newey_west_stats(diff_o.values, max_lag=20)
        ir_d = float(diff_o.mean() / diff_o.std()) if diff_o.std() > 0 else 0.0
        sk_e = float(stats.skew(diff_o.values))
        ku_e = float(stats.kurtosis(diff_o.values, fisher=False))
        d_u24 = psr(ir_d, expected_max_sr(24, ir_var_uni96_o2o), len(diff_o), sk_e, ku_e)
        d_ueff = psr(ir_d, expected_max_sr(max(2, int(round(n_eff_96))), ir_var_uni96_o2o), len(diff_o), sk_e, ku_e)
        d_u96 = psr(ir_d, expected_max_sr(k_96, ir_var_uni96_o2o), len(diff_o), sk_e, ku_e)
        d_294 = psr(ir_d, expected_max_sr(24, ir_var_294_o2o), len(diff_o), sk_e, ku_e)
        d_510 = psr(ir_d, expected_max_sr(len(s510), ir_var_510_c2c), len(diff_o), sk_e, ku_e)

        o2o_rows.append({
            "strategy": lbl, "exec": "O2O", "horizon": h, "rt_bps": 28.0, "cash_pct": cash * 100.0,
            "n_days": len(net_o), "cagr_pct": round(c_o, 2),
            "sharpe_rf0": round(float(net_o.mean() * TRADING_DAYS / v_o), 2),
            "sharpe_rf6": round(float((net_o.mean() * TRADING_DAYS - RF_ANNUAL) / v_o), 2),
            "max_dd_pct": round(dd_o, 2), "turn_x_yr": round(0.5 * float(turn_o.mean() * TRADING_DAYS), 1),
            "alpha_vs_ew_pct": round(float(mu_ex * TRADING_DAYS * 100), 2),
            "alpha_nw_t7": round(t7, 2), "alpha_nw_t20": round(t20, 2),
            "dsr_uni96_N24": round(d_u24, 4), "dsr_uni96_Neff": round(d_ueff, 4),
            "dsr_uni96_N96": round(d_u96, 4), "dsr_294_N24": round(d_294, 4),
            "dsr_510_N510": round(d_510, 4), "cagr_c2c_ref_pct": round(c_c, 2),
        })

    o2o_df = pd.DataFrame(o2o_rows)
    o2o_df.to_csv(OUT_DIR / "v2_o2o_primary_audit.csv", index=False)
    print("\n=== PRIMARY EXECUTABLE O2O AUDIT (28 bps) ===")
    print(o2o_df[["strategy", "exec", "n_days", "cagr_pct", "cagr_c2c_ref_pct", "sharpe_rf6", "alpha_vs_ew_pct", "alpha_nw_t7", "alpha_nw_t20", "dsr_uni96_N24", "dsr_uni96_Neff", "dsr_510_N510"]].to_string(index=False))

    # ── 5. O2O Serial-Dependence-Adjusted Power Analysis ──────────────────────
    w_b36 = topk_weights_tie_fair(piv(p05, 20, "XGB_Cls_Base36"), 5).rolling(20, min_periods=1).mean()
    idx_b = exec_idx(w_b36.index)
    diff_b = (simulate_weights(w_b36.reindex(idx_b), r1_o2o, 28.0, 0.0)[0] - r1_o2o.reindex(idx_b).mean(axis=1).fillna(0.0)).dropna()
    d_arr = diff_b.to_numpy(dtype=np.float64)
    ny_b = len(d_arr) / TRADING_DAYS
    z_a, z_b = stats.norm.ppf(0.975), stats.norm.ppf(0.80)
    te_ann = float(diff_b.std(ddof=1) * np.sqrt(TRADING_DAYS))
    se_iid = float(te_ann / np.sqrt(ny_b) * 100.0)
    mu_b, se_nwa, _, _, _ = newey_west_stats(d_arr)
    lag_a = max(1, int(np.floor(4.0 * (len(d_arr) / 100.0) ** (2.0 / 9.0))))
    _, se_nw20, _, _, _ = newey_west_stats(d_arr, max_lag=20)
    _, se_mbb20, ci_lo, ci_hi = moving_block_bootstrap_mean_se(d_arr, block_len=20, n_boot=2000, seed=42)
    _, se_mbb40, _, _ = moving_block_bootstrap_mean_se(d_arr, block_len=40, n_boot=2000, seed=43)

    def pk(se_pp):
        mde = float((z_a + z_b) * se_pp)
        return {"se_ann_alpha_pp": round(se_pp, 2), "mde_ann_alpha_80pct_pp": round(mde, 2), "years_for_80pct_power_at_3pp_alpha": round(ny_b * (mde / 3.0) ** 2, 1)}

    pw_o2o = {
        "execution": "O2O (AdjOpen[t+2]/AdjOpen[t+1] - 1)",
        "ref_strategy": "20d_XGB_Cls_Base36_Top5Tr20",
        "ref_n_days": len(d_arr),
        "ref_n_years": round(ny_b, 2),
        "ref_ann_alpha_pp": round(float(mu_b * TRADING_DAYS * 100.0), 2),
        "ref_te_ann_pct": round(te_ann * 100.0, 2),
        "acf": {f"lag{k}": round(float(pd.Series(d_arr).autocorr(lag=k)), 4) for k in [1, 5, 10, 20]},
        "nw_lag_auto": lag_a,
        "by_method": {
            "iid_legacy": pk(se_iid),
            "newey_west_auto": {**pk(float(se_nwa * TRADING_DAYS * 100.0)), "nw_lag": lag_a},
            "newey_west_L20": {**pk(float(se_nw20 * TRADING_DAYS * 100.0)), "nw_lag": 20},
            "mbb_bl20": {**pk(float(se_mbb20 * TRADING_DAYS * 100.0)), "block_len": 20, "n_boot": 2000, "ci95_ann_alpha_pp": [round(ci_lo * TRADING_DAYS * 100.0, 2), round(ci_hi * TRADING_DAYS * 100.0, 2)]},
            "mbb_bl40": {**pk(float(se_mbb40 * TRADING_DAYS * 100.0)), "block_len": 40, "n_boot": 2000},
        },
    }
    (OUT_DIR / "v2_o2o_power_analysis.json").write_text(json.dumps(pw_o2o, indent=2), encoding="utf-8")
    print("\n=== O2O POWER ANALYSIS ===")
    print(json.dumps(pw_o2o, indent=2))

    # ── 6. O2O Cost, Brokerage, Slippage, Size & DP Decomposition ─────────────
    c_b = costs_cfg["costs"]
    tax_f = c_b["exchange_charge_pct"] + c_b["ipft_charge_pct"] + c_b["sebi_fee_pct"]
    flat_b = c_b["stt_buy_pct"] + c_b["stamp_duty_pct"] + tax_f * (1.0 + c_b["gst_rate"])
    flat_s = c_b["stt_sell_pct"] + tax_f * (1.0 + c_b["gst_rate"])

    s_list = [
        ("1d_Ensemble_CS_EW_Pos", en1_w.reindex(exec_idx(en1_w.index)), 0.0),
        ("1d_XGB_Rank_CS_Top5Tr20", topk_weights_tie_fair(piv(p05, 1, "XGB_Rank_CS").reindex(exec_idx(piv(p05, 1, "XGB_Rank_CS").index)), 5).rolling(20, min_periods=1).mean(), 0.0),
        ("5d_XGB_Rank_CS_Top5Tr20", topk_weights_tie_fair(piv(p05, 5, "XGB_Rank_CS").reindex(exec_idx(piv(p05, 5, "XGB_Rank_CS").index)), 5).rolling(20, min_periods=1).mean(), 0.0),
        ("10d_LSTM_Huber_CS_Top5Tr20", topk_weights_tie_fair(piv(p04, 10, "LSTM_Huber_CS").reindex(exec_idx(piv(p04, 10, "LSTM_Huber_CS").index)), 5).rolling(20, min_periods=1).mean(), 0.0),
        ("10d_RF_Raw_Top5Tr20", topk_weights_tie_fair(piv(p05, 10, "RF_Raw").reindex(exec_idx(piv(p05, 10, "RF_Raw").index)), 5).rolling(20, min_periods=1).mean(), 0.0),
        ("20d_XGB_Cls_Base36_Top5Tr20", w_b36.reindex(idx_b), 0.0),
    ]
    rows_cs = []
    for s_lbl, w_s, cash_s in s_list:
        hb, hs, hdp = compute_historical_leg_rates(w_s.index, costs_cfg)
        n_d = len(w_s)
        for sm, ba, sa_a, dpa in [
            ("std_rounded_23bps_exDP", np.full(n_d, 0.00115), np.full(n_d, 0.00115), np.zeros(n_d)),
            ("oct2024_flat_plus_DP", np.full(n_d, flat_b), np.full(n_d, flat_s), np.full(n_d, float(c_b["dp_charge_incl_gst_inr"]))),
            ("date_dependent_hist_plus_DP", hb, hs, hdp),
        ]:
            for bm in ["zero_delivery", "retail_003pct_cap20"]:
                for sl in [0, 5, 10, 20]:
                    szs = [10000000] if (sm == "std_rounded_23bps_exDP" and bm == "zero_delivery") else [100000, 500000, 2500000, 10000000]
                    for cap in szs:
                        met = sim_o2o_cost_size(w_s, r1_o2o, ba, sa_a, dpa, float(sl), bm, float(cap),
                                                float(c_b["brokerage_standard_pct"]), float(c_b["brokerage_standard_cap_inr"]), float(c_b["gst_rate"]), cash_s)
                        rows_cs.append({"strategy": s_lbl, "statutory_model": sm, "brokerage_mode": bm, "slippage_rt_bps": sl, "portfolio_size_inr": cap, **met})
    cs_o2o = pd.DataFrame(rows_cs)
    cs_o2o.to_csv(OUT_DIR / "v2_o2o_cost_size_sensitivity.csv", index=False)
    print(f"Saved v2_o2o_cost_size_sensitivity.csv ({len(cs_o2o)} rows, NaNs={cs_o2o['net_cagr_pct'].isna().sum()}, ruined={cs_o2o['ruined'].sum()})")


if __name__ == "__main__":
    main()
