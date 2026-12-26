"""Final scientifically consistent executable O2O audit script.

Fixes EVERY issue identified in the final review without overwriting original
raw data or archived C2C prediction CSVs:
  1. Cash-flow O2O execution returns using split-adjusted market Open prices
     plus separated implied ex-date cash dividends (D[s] = C[s-1]*(1 - a[s-1]/a[s])),
     comparing against legacy AdjOpen[t+2]/AdjOpen[t+1]-1.
  2. Verified Nov 14, 2020 NSE Diwali Muhurat ^NSEI bar (O=12823.35, H=12828.70,
     L=12749.45, C=12780.25, Vol=NaN) loaded from configs/nsei_muhurat_2020_11_14_patch.json,
     plus excluded-NaN sensitivity (never silently replaces missing index return with 0%).
  3. Separate C2C vs. executable O2O predictive-target evaluation across all 24 base
     models x 4 horizons (96 tests), incl. paired (IC_O2O - IC_C2C) NW-HAC tests and
     overnight-gap decomposition (C[t]->O[t+1] vs. O[t+1]->O[t+2]).
  4. Full 510/510 unique (horizon, model, rule) strategy pool recomputed STRICTLY on
     executable cash-flow O2O returns (28 bps, 0% cash, matched EW-15 TR O2O benchmark),
     computing consistent DSR & PSR, correlation matrix PSD check, and eigenvalue
     participation-ratio N_eff across N=24, 96, 294, and 510 pools.
  5. Primary O2O regime routing (RQ3, both post_hoc_6 and prespec_all_22_ml),
     primary O2O portfolio table (CAGR, vol, Sharpe, Sh6, MaxDD, active alpha, NW t7/t20,
     PSR, DSR across consistent O2O pools, C2C ref clearly separated), O2O HAC/MBB power,
     and O2O historical-circular + CDSL DP + brokerage sensitivity (incl. stale-bar excl.).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from v2_comprehensive_analysis import (  # noqa: E402
    RF_ANNUAL,
    SPLITS,
    TRADING_DAYS,
    bh_fdr,
    compute_historical_leg_rates,
    daily_spearman_series,
    expected_max_sr,
    moving_block_bootstrap_mean_se,
    newey_west_stats,
    psr,
    simulate_weights,
    topk_weights_tie_fair,
)

OUT_DIR = ROOT / "results/tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)
HORIZONS = [1, 5, 10, 20]
REGIME_NAMES = {0: "Low", 1: "Medium", 2: "High"}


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


def eff_trials_participation(ret_df: pd.DataFrame) -> tuple[float, float, int, float]:
    """Eigenvalue participation ratio N_eff = (tr R)^2 / tr(R^2), mean off-diag corr, min eig."""
    clean = ret_df.dropna(axis=1, how="all").fillna(0.0)
    stds = clean.std(axis=0)
    clean = clean.loc[:, stds > 1e-12]
    k = clean.shape[1]
    if k <= 1:
        return float(k), 1.0, k, 1.0
    corr = np.corrcoef(clean.to_numpy(dtype=np.float64), rowvar=False)
    corr = np.where(np.isfinite(corr), corr, 0.0)
    np.fill_diagonal(corr, 1.0)
    corr = 0.5 * (corr + corr.T)
    eigs = np.linalg.eigvalsh(corr)
    tr_r = float(np.trace(corr))
    tr_r2 = float(np.sum(corr * corr))
    n_eff = (tr_r * tr_r) / max(tr_r2, 1e-12)
    off_mask = ~np.eye(k, dtype=bool)
    mean_rho = float(corr[off_mask].mean())
    return n_eff, mean_rho, k, float(eigs.min())


def compute_stock_cashflow_returns(raw_ohlcv: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Build split-adjusted market-open execution returns + separated ex-date cash dividends.

    Yahoo Finance Open/High/Low/Close are already split-/bonus-adjusted (0 ratio drops <0.9999;
    0 overnight split-like >30% drops). Dividends appear strictly as upward steps in
    a[s] = AdjClose[s] / Close[s], giving implied cash dividend per share:
      D[s] = Close[s-1] * (1 - a[s-1] / a[s])  when a[s] / a[s-1] > 1 + 1e-5.
    """
    stk = raw_ohlcv[raw_ohlcv["Ticker"] != "^NSEI"].sort_values(["Ticker", "Date"]).copy()
    stk["adj_ratio"] = stk["Adj Close"] / stk["Close"].replace(0, np.nan)
    stk["prev_ar"] = stk.groupby("Ticker")["adj_ratio"].shift(1)
    stk["prev_close"] = stk.groupby("Ticker")["Close"].shift(1)
    stk["ar_step"] = stk["adj_ratio"] / stk["prev_ar"]
    stk["implied_div"] = np.where(
        (stk["ar_step"] > 1.00001) & np.isfinite(stk["prev_close"]),
        stk["prev_close"] * (1.0 - stk["prev_ar"] / stk["adj_ratio"]),
        0.0,
    )
    stk["adj_open"] = stk["Open"] * stk["adj_ratio"]

    # 1d execution returns (signal after Date t close -> enter Open[t+1], exit Open[t+2])
    g = stk.groupby("Ticker")
    o_t1 = g["Open"].shift(-1)
    o_t2 = g["Open"].shift(-2)
    d_t2 = g["implied_div"].shift(-2).fillna(0.0)
    stk["r1_o2o_cf_tr"] = (o_t2 + d_t2) / o_t1 - 1.0
    stk["r1_o2o_pr"] = o_t2 / o_t1 - 1.0
    stk["r1_o2o_adjopen"] = g["adj_open"].shift(-2) / g["adj_open"].shift(-1) - 1.0
    stk["r1_c2c_tr"] = g["Adj Close"].shift(-1) / stk["Adj Close"] - 1.0
    stk["r1_c2c_pr"] = g["Close"].shift(-1) / stk["Close"] - 1.0
    # Overnight gap after signal Close[t] -> entry Open[t+1] (untradable with close signal)
    stk["r_c2o_gap"] = (o_t1 + g["implied_div"].shift(-1).fillna(0.0)) / stk["Close"] - 1.0

    out = {
        "stk_df": stk,
        "r1_o2o_tr": stk.pivot_table(index="Date", columns="Ticker", values="r1_o2o_cf_tr", aggfunc="first"),
        "r1_o2o_pr": stk.pivot_table(index="Date", columns="Ticker", values="r1_o2o_pr", aggfunc="first"),
        "r1_o2o_adjopen": stk.pivot_table(index="Date", columns="Ticker", values="r1_o2o_adjopen", aggfunc="first"),
        "r1_c2c_tr": stk.pivot_table(index="Date", columns="Ticker", values="r1_c2c_tr", aggfunc="first"),
        "r1_c2c_pr": stk.pivot_table(index="Date", columns="Ticker", values="r1_c2c_pr", aggfunc="first"),
        "r_c2o_gap": stk.pivot_table(index="Date", columns="Ticker", values="r_c2o_gap", aggfunc="first"),
        "div_events_count": int((stk["implied_div"] > 0).sum()),
        "ar_downward_anomalies": int((stk["ar_step"] < 0.9999).sum()),
    }

    # Multi-horizon O2O forward TR targets: enter Open[t+1], exit Open[t+1+h] + sum_{k=1..h} D[t+1+k]
    for h in HORIZONS:
        div_sum = pd.Series(0.0, index=stk.index)
        for k in range(1, h + 1):
            div_sum = div_sum + g["implied_div"].shift(-(1 + k)).fillna(0.0)
        o_exit = g["Open"].shift(-(1 + h))
        stk[f"fwd_o2o_tr_{h}d"] = (o_exit + div_sum) / o_t1 - 1.0
        stk[f"fwd_o2o_pr_{h}d"] = o_exit / o_t1 - 1.0
        stk[f"fwd_c2c_tr_{h}d"] = g["Adj Close"].shift(-h) / stk["Adj Close"] - 1.0
    return out


def build_nsei_series(raw_ohlcv: pd.DataFrame, patch_cfg: dict) -> dict:
    """Return ^NSEI price-index series under three explicit treatments:
    (a) patched with verified Nov 14, 2020 Muhurat bar (primary),
    (b) unpatched Yahoo gaps left absent -> excluded-NaN on affected transition days,
    (c) legacy reindex-ffill (0% return on missing day, strictly for comparison).
    """
    nsei_raw = raw_ohlcv[raw_ohlcv["Ticker"] == "^NSEI"].sort_values("Date").copy()
    stk_dates = pd.DatetimeIndex(sorted(raw_ohlcv[raw_ohlcv["Ticker"] != "^NSEI"]["Date"].unique()))

    # (a) Patched with verified Muhurat bar
    p_dt = pd.Timestamp(patch_cfg["date"])
    if p_dt not in set(nsei_raw["Date"]):
        o = patch_cfg["ohlc"]
        patch_row = pd.DataFrame([{
            "Date": p_dt, "Open": float(o["Open"]), "High": float(o["High"]),
            "Low": float(o["Low"]), "Close": float(o["Close"]),
            "Adj Close": float(o["Adj Close"]), "Volume": np.nan, "Ticker": "^NSEI",
        }])
        nsei_patched = pd.concat([nsei_raw, patch_row], ignore_index=True).sort_values("Date").reset_index(drop=True)
    else:
        nsei_patched = nsei_raw.copy()

    # Reindex to stock calendar WITHOUT filling missing dates -> NaN stays NaN!
    np_cal = nsei_patched.set_index("Date").reindex(stk_dates)
    nu_cal = nsei_raw.set_index("Date").reindex(stk_dates)

    b_o2o_patched = np_cal["Open"].shift(-2) / np_cal["Open"].shift(-1) - 1.0
    b_c2c_patched = np_cal["Close"].shift(-1) / np_cal["Close"] - 1.0
    # Unpatched raw-calendar (missing Muhurat bar remains NaN; NO silent 0% fill)
    b_o2o_excl_nan = nu_cal["Open"].shift(-2) / nu_cal["Open"].shift(-1) - 1.0
    b_c2c_excl_nan = nu_cal["Close"].shift(-1) / nu_cal["Close"] - 1.0
    # Legacy Yahoo-only sequential shift (jumped 2020-11-13 -> 2020-11-17)
    nsei_legacy = nsei_raw.copy()
    nsei_legacy["o2o"] = nsei_legacy["Open"].shift(-2) / nsei_legacy["Open"].shift(-1) - 1.0
    nsei_legacy["c2c"] = nsei_legacy["Close"].shift(-1) / nsei_legacy["Close"] - 1.0

    missing_after_patch = [
        str(d.date()) for d in stk_dates if d not in set(nsei_patched["Date"])
    ]
    missing_before_patch = [
        str(d.date()) for d in stk_dates if d not in set(nsei_raw["Date"])
    ]
    return {
        "nsei_patched_df": nsei_patched,
        "b_o2o_patched": b_o2o_patched,
        "b_c2c_patched": b_c2c_patched,
        "b_o2o_excl_nan": b_o2o_excl_nan,
        "b_c2c_excl_nan": b_c2c_excl_nan,
        "b_o2o_legacy_jump": nsei_legacy.set_index("Date")["o2o"],
        "b_c2c_legacy_jump": nsei_legacy.set_index("Date")["c2c"],
        "missing_before_patch": missing_before_patch,
        "missing_after_patch": missing_after_patch,
    }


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
    tot_cost = tot_traded = dp_sum = brok_sum = dp_rupees = 0.0
    sell_events = 0
    tickets: list[float] = []
    ruined = ruined_nodp = False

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
    eff_rt = (tot_cost / max(0.5 * tot_traded, 1.0)) * 10000.0
    t_arr = np.array(tickets, dtype=float)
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
        "sell_scrip_days": int(sell_events),
        "sell_scrip_days_yr": round(sell_events / ny, 1),
        "sell_scrip_days_day": round(sell_events / n_d, 2),
        "median_sell_inr": round(float(np.median(t_arr)), 0) if len(t_arr) else 0.0,
        "mean_sell_inr": round(float(t_arr.mean()), 0) if len(t_arr) else 0.0,
        "pct_sell_lt_2000": round(float((t_arr < 2000.0).mean() * 100.0), 1) if len(t_arr) else 0.0,
        "pct_sell_lt_500": round(float((t_arr < 500.0).mean() * 100.0), 1) if len(t_arr) else 0.0,
        "total_dp_inr": round(dp_rupees, 2),
        "terminal_nav_inr": round(nav, 2),
        "terminal_nav_nodp_inr": round(nav_nodp, 2),
        "ruined": bool(ruined),
    }


def fit_oos_weights(past_df: pd.DataFrame, members: list[str], method: str, shrink_eq: float = 0.5, ridge_alpha: float = 5000.0) -> np.ndarray:
    m = len(members)
    eq = np.ones(m, dtype=np.float64) / m
    if past_df.empty or past_df["Date"].nunique() < 60:
        return eq
    if method == "shrunk_ic":
        ics = []
        for col in members:
            s = daily_spearman_series(past_df, col, "fwd_return")
            v = float(s.mean()) if len(s) >= 5 else 0.0
            ics.append(max(v, 0.0) if np.isfinite(v) else 0.0)
        arr = np.asarray(ics, dtype=np.float64)
        w = (arr / arr.sum()) if arr.sum() > 1e-12 else eq
        return (1.0 - shrink_eq) * w + shrink_eq * eq
    if method == "pos_ridge":
        X = past_df[members].values
        y = past_df.groupby("Date")["fwd_return"].rank(pct=True).values - 0.5
        meta = Ridge(alpha=ridge_alpha, positive=True, fit_intercept=False)
        meta.fit(X, y)
        w = meta.coef_.astype(np.float64)
        w = (w / w.sum()) if w.sum() > 1e-12 else eq
        return (1.0 - shrink_eq) * w + shrink_eq * eq
    raise ValueError(method)


def main() -> None:
    print("=== LOADING DATA, PATCH & ARCHIVED PREDICTIONS ===")
    ft = pd.read_csv(ROOT / "data/processed/features_targets.csv", parse_dates=["Date"])
    raw_ohlcv = pd.read_csv(ROOT / "data/processed/all_stocks_ohlcv.csv", parse_dates=["Date"])
    costs_cfg = yaml.safe_load((ROOT / "configs/costs.yaml").read_text(encoding="utf-8"))
    muh_patch = json.loads((ROOT / "configs/nsei_muhurat_2020_11_14_patch.json").read_text(encoding="utf-8"))
    feat_list = [l.strip() for l in (ROOT / "data/processed/feature_list.txt").read_text().splitlines() if l.strip()]

    cf = compute_stock_cashflow_returns(raw_ohlcv)
    stk_raw = cf["stk_df"]
    r1_o2o_tr = cf["r1_o2o_tr"]
    r1_o2o_pr = cf["r1_o2o_pr"]
    r1_o2o_adj = cf["r1_o2o_adjopen"]
    r1_c2c_tr = cf["r1_c2c_tr"]
    r1_c2c_pr = cf["r1_c2c_pr"]
    r_c2o_gap = cf["r_c2o_gap"]

    nsei_info = build_nsei_series(raw_ohlcv, muh_patch)
    b_o2o_pat = nsei_info["b_o2o_patched"]
    b_c2c_pat = nsei_info["b_c2c_patched"]
    b_o2o_nan = nsei_info["b_o2o_excl_nan"]
    b_c2c_nan = nsei_info["b_c2c_excl_nan"]

    # Compare cash-flow O2O vs legacy AdjOpen O2O
    cf_vs_adj = (r1_o2o_tr - r1_o2o_adj).abs()
    print(f"Cash-flow O2O vs AdjOpen: div_events={cf['div_events_count']}, ar_anomalies={cf['ar_downward_anomalies']}, "
          f"max|r_cf - r_adj|={float(cf_vs_adj.max().max()):.6f} (nonzero on ex-div days)")
    print(f"^NSEI missing before patch: {len(nsei_info['missing_before_patch'])} | after patch: {len(nsei_info['missing_after_patch'])} -> {nsei_info['missing_after_patch']}")

    valid_o2o_dates = r1_o2o_tr.index[r1_o2o_tr.notna().sum(axis=1) > 0]

    def exec_idx(raw_idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
        return raw_idx.intersection(valid_o2o_dates)

    # ── 1. Data Funnel & Corporate Action / ^NSEI Audit ───────────────────────
    stk_ft = ft[ft["Ticker"] != "^NSEI"]
    oos_stk = stk_ft[stk_ft["Date"] >= pd.Timestamp("2020-01-01")]
    oos_nan_mask = oos_stk[feat_list].isna()
    common_o2o_all = exec_idx(pd.DatetimeIndex(sorted(oos_stk["Date"].unique())))

    def _cagr(s: pd.Series) -> float:
        d = s.dropna()
        return round(float(((1.0 + d).prod() ** (TRADING_DAYS / len(d)) - 1.0) * 100.0), 3)

    nsei_comp = {
        "o2o_patched_1358d_cagr_pct": _cagr(b_o2o_pat.reindex(common_o2o_all)),
        "o2o_patched_n_valid": int(b_o2o_pat.reindex(common_o2o_all).notna().sum()),
        "o2o_excl_nan_cagr_pct": _cagr(b_o2o_nan.reindex(common_o2o_all)),
        "o2o_excl_nan_n_valid": int(b_o2o_nan.reindex(common_o2o_all).notna().sum()),
        "o2o_legacy_jump_cagr_pct": _cagr(nsei_info["b_o2o_legacy_jump"].reindex(common_o2o_all)),
        "o2o_legacy_jump_n_valid": int(nsei_info["b_o2o_legacy_jump"].reindex(common_o2o_all).notna().sum()),
        "c2c_patched_1359d_cagr_pct": _cagr(b_c2c_pat.reindex(pd.DatetimeIndex(sorted(oos_stk["Date"].unique())).drop(pd.Timestamp("2025-06-27"), errors="ignore"))),
        "c2c_excl_nan_cagr_pct": _cagr(b_c2c_nan.reindex(pd.DatetimeIndex(sorted(oos_stk["Date"].unique())).drop(pd.Timestamp("2025-06-27"), errors="ignore"))),
    }
    print("^NSEI 2020-11-14 comparison:", json.dumps(nsei_comp))

    funnel = {
        "raw_stock_rows": int(len(stk_raw)),
        "raw_stock_dates": int(stk_raw["Date"].nunique()),
        "raw_nsei_rows_yahoo": int((raw_ohlcv["Ticker"] == "^NSEI").sum()),
        "nsei_rows_after_muhurat_patch": int(len(nsei_info["nsei_patched_df"])),
        "nsei_missing_before_patch_count": len(nsei_info["missing_before_patch"]),
        "nsei_missing_before_patch": nsei_info["missing_before_patch"],
        "nsei_missing_after_patch_count": len(nsei_info["missing_after_patch"]),
        "nsei_missing_after_patch": nsei_info["missing_after_patch"],
        "muhurat_2020_11_14_patch": muh_patch["ohlc"],
        "muhurat_2020_11_14_comparison": nsei_comp,
        "dividend_events_detected": cf["div_events_count"],
        "ar_downward_anomalies": cf["ar_downward_anomalies"],
        "max_abs_cf_vs_adjopen_daily_diff": round(float(cf_vs_adj.max().max()), 6),
        "zero_vol_stock_rows": int((stk_raw["Volume"] == 0).sum()),
        "oos_stock_rows_raw": int(len(oos_stk)),
        "oos_dates_raw": int(oos_stk["Date"].nunique()),
        "oos_rows_with_any_nan_feature": int(oos_nan_mask.any(axis=1).sum()),
        "oos_dates_with_nan_feature": int(oos_stk[oos_nan_mask.any(axis=1)]["Date"].nunique()),
        "oos_nan_feature_cells": int(oos_nan_mask.sum().sum()),
        "oos_aligned_1d_c2c_rows": int(oos_stk["fwd_return_1d"].notna().sum()),
        "oos_aligned_1d_o2o_rows": int(stk_raw[stk_raw["Date"] >= "2020-01-01"]["r1_o2o_cf_tr"].notna().sum()),
        "oos_aligned_5d_c2c_rows": int(oos_stk["fwd_return_5d"].notna().sum()),
        "oos_aligned_5d_o2o_rows": int(stk_raw[stk_raw["Date"] >= "2020-01-01"]["fwd_o2o_tr_5d"].notna().sum()),
        "oos_aligned_10d_c2c_rows": int(oos_stk["fwd_return_10d"].notna().sum()),
        "oos_aligned_10d_o2o_rows": int(stk_raw[stk_raw["Date"] >= "2020-01-01"]["fwd_o2o_tr_10d"].notna().sum()),
        "oos_aligned_20d_c2c_rows": int(oos_stk["fwd_return_20d"].notna().sum()),
        "oos_aligned_20d_o2o_rows": int(stk_raw[stk_raw["Date"] >= "2020-01-01"]["fwd_o2o_tr_20d"].notna().sum()),
        "features_archive_note": "Archived model predictions (NB04/05/06) used features_targets.csv where 2020-11-14 ^NSEI was forward-filled (1 of 1,358 OOS dates). Benchmark & active-return calculations apply the verified Muhurat bar directly without silent 0% fill.",
    }
    (OUT_DIR / "v3_data_funnel_muhurat_audit.json").write_text(json.dumps(funnel, indent=2), encoding="utf-8")

    # ── 2. Load Track A Predictions & Build ALL 510 Strategy Score Matrices ───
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

    # ── 3. Separate C2C vs. Executable O2O Predictive-Target IC Analysis (96) ─
    print("\n=== COMPUTING C2C vs EXECUTABLE O2O TARGET IC (96 TESTS) ===")
    target_lookup = stk_raw[["Date", "Ticker"] + [f"fwd_o2o_tr_{h}d" for h in HORIZONS] + [f"fwd_o2o_pr_{h}d" for h in HORIZONS]].copy()
    gap_lookup = stk_raw[["Date", "Ticker", "r_c2o_gap"]].copy()

    ic_x_rows = []
    for (h, m), g in all_base.groupby(["horizon", "model"]):
        gm = g.merge(target_lookup[["Date", "Ticker", f"fwd_o2o_tr_{h}d", f"fwd_o2o_pr_{h}d"]], on=["Date", "Ticker"], how="left")
        gm = gm.merge(gap_lookup, on=["Date", "Ticker"], how="left")
        ics_c2c = daily_spearman_series(gm, "signal_score", "fwd_return")
        ics_o2o = daily_spearman_series(gm, "signal_score", f"fwd_o2o_tr_{h}d")
        ics_gap = daily_spearman_series(gm, "signal_score", "r_c2o_gap")
        lag_c = max(int(h) + 2, int(np.floor(4.0 * (len(ics_c2c) / 100.0) ** (2.0 / 9.0))))
        lag_o = max(int(h) + 2, int(np.floor(4.0 * (len(ics_o2o) / 100.0) ** (2.0 / 9.0))))
        mu_c, se_c, t_c, p_c, n_c = newey_west_stats(ics_c2c.values, max_lag=lag_c)
        mu_o, se_o, t_o, p_o, n_o = newey_west_stats(ics_o2o.values, max_lag=lag_o)
        mu_g, se_g, t_g, p_g, _ = newey_west_stats(ics_gap.values, max_lag=7)
        al = pd.concat([ics_o2o, ics_c2c], axis=1, keys=["o2o", "c2c"], sort=True).dropna()
        d_oc = (al["o2o"] - al["c2c"]).values
        mu_d, se_d, t_d, p_d, _ = newey_west_stats(d_oc, max_lag=lag_o)
        ic_x_rows.append({
            "horizon": int(h), "model": str(m),
            "n_c2c": n_c, "n_o2o": n_o,
            "ic_c2c": round(mu_c, 5), "se_c2c": round(se_c, 5), "nw_t_c2c": round(t_c, 3), "nw_p_c2c": p_c,
            "ic_o2o": round(mu_o, 5), "se_o2o": round(se_o, 5), "nw_t_o2o": round(t_o, 3), "nw_p_o2o": p_o,
            "ic_c2o_gap": round(mu_g, 5), "nw_t_gap": round(t_g, 3),
            "diff_o2o_minus_c2c": round(mu_d, 5), "diff_nw_t": round(t_d, 3), "diff_nw_p": p_d,
            "transfer_ratio": round(mu_o / mu_c, 3) if abs(mu_c) > 1e-4 else np.nan,
        })
    ic_x = pd.DataFrame(ic_x_rows)
    ic_x["bh_q_c2c"] = bh_fdr(ic_x["nw_p_c2c"].values)
    ic_x["by_q_c2c"] = by_fdr(ic_x["nw_p_c2c"].values)
    ic_x["bh_q_o2o"] = bh_fdr(ic_x["nw_p_o2o"].values)
    ic_x["by_q_o2o"] = by_fdr(ic_x["nw_p_o2o"].values)
    ic_x["pass_bh_c2c"] = ic_x["bh_q_c2c"] < 0.05
    ic_x["pass_by_c2c"] = ic_x["by_q_c2c"] < 0.05
    ic_x["pass_bh_o2o"] = ic_x["bh_q_o2o"] < 0.05
    ic_x["pass_by_o2o"] = ic_x["by_q_o2o"] < 0.05
    ic_x["pass_bonf_o2o"] = ic_x["nw_p_o2o"] < (0.05 / len(ic_x))
    ic_x = ic_x.sort_values(["horizon", "ic_c2c"], ascending=[True, False]).reset_index(drop=True)
    ic_x.to_csv(OUT_DIR / "v3_c2c_vs_o2o_ic_96.csv", index=False)

    for h in HORIZONS:
        sh = ic_x[ic_x["horizon"] == h]
        print(f"  h={h:2d}d | C2C BH={sh['pass_bh_c2c'].sum():2d}/24 BY={sh['pass_by_c2c'].sum():2d}/24 | "
              f"O2O BH={sh['pass_bh_o2o'].sum():2d}/24 BY={sh['pass_by_o2o'].sum():2d}/24 | "
              f"mean_C2C={sh['ic_c2c'].mean():+.4f} mean_O2O={sh['ic_o2o'].mean():+.4f} mean_gap={sh['ic_c2o_gap'].mean():+.4f}")

    # ── 4. Reconstruct ALL Exact 510 Strategies & Evaluate on TRUE O2O TR ─────
    print("\n=== RECONSTRUCTING ALL 510 STRATEGIES ON CASH-FLOW O2O RETURNS ===")
    mkt_vol = stk_ft.groupby("Date")["mkt_vol_20d"].first().sort_index()

    def piv(df_s: pd.DataFrame, h: int, m: str) -> pd.DataFrame:
        return df_s[(df_s["horizon"] == h) & (df_s["model"] == m)].pivot_table(
            index="Date", columns="Ticker", values="signal_score"
        ).sort_index()

    # Pre-build score matrices for all NB04/05/06 models + SuperEns_* + Mega_* + OOS_*
    score_cache: dict[tuple[int, str], pd.DataFrame] = {}
    for src_df in (p04, p05, p06):
        for (h_k, m_k), g_k in src_df.groupby(["horizon", "model"]):
            score_cache[(int(h_k), str(m_k))] = g_k.pivot_table(
                index="Date", columns="Ticker", values="signal_score"
            ).sort_index()

    # SuperEns_* (cross_family_ensemble.py verbatim)
    cf_defs = {
        "SuperEns_TabTop": ["RF_Raw", "XGB_Rank_CS"],
        "SuperEns_Tab_Seq": ["Ensemble_CS", "SeqBlend_CS"],
        "SuperEns_Core3": ["RF_Raw", "XGB_Rank_CS", "GRU_Huber_CS"],
        "SuperEns_AllFam": ["Ridge_CS", "RF_Raw", "XGB_Rank_CS", "LGBM_Cls_CS", "GRU_Huber_CS", "LSTM_Huber_CS"],
    }
    for h in HORIZONS:
        for nm, mems in cf_defs.items():
            idx_c = score_cache[(h, mems[0])].index
            for mm in mems[1:]:
                idx_c = idx_c.intersection(score_cache[(h, mm)].index)
            rk_sum = sum(score_cache[(h, mm)].reindex(idx_c).rank(axis=1, pct=True) - 0.5 for mm in mems) / len(mems)
            score_cache[(h, nm)] = rk_sum

    # Mega_* + OOS_ShrunkIC_Stack + OOS_PosRidge_Stack (mega_ensemble_stacking.py verbatim)
    all_core = [
        "Ridge_CS", "ElasticNet_CS", "RF_Raw", "ExtraTrees_CS", "XGB_Rank_CS", "LGBM_Cls_CS", "CatBoost_Rank_CS",
        "GRU_Huber_CS", "LSTM_Huber_CS", "ANN_RankMLP_CS", "TCN_CS", "CS_Transformer",
    ]
    mg_defs = {
        "Mega_TabOnly": ["Ridge_CS", "ElasticNet_CS", "RF_Raw", "ExtraTrees_CS", "XGB_Rank_CS", "CatBoost_Rank_CS"],
        "Mega_NNOnly": ["GRU_Huber_CS", "LSTM_Huber_CS", "ANN_RankMLP_CS", "TCN_CS", "CS_Transformer"],
        "Mega_BestOfEach": ["RF_Raw", "XGB_Rank_CS", "CatBoost_Rank_CS", "GRU_Huber_CS", "TCN_CS", "CS_Transformer"],
        "Mega_AllCore": all_core,
    }
    comb_mg = pd.concat([
        p04[p04["model"].isin(["LSTM_Huber_CS", "GRU_Huber_CS"])],
        p05[p05["model"].isin(["Ridge_CS", "RF_Raw", "XGB_Rank_CS", "XGB_Huber_CS", "XGB_Cls_Base36", "LGBM_Cls_CS"])],
        p06[p06["model"].isin(["ElasticNet_CS", "ExtraTrees_CS", "CatBoost_Huber_CS", "CatBoost_Cls_CS", "CatBoost_Rank_CS", "ANN_ResMLP_CS", "ANN_RankMLP_CS", "TCN_CS", "CS_Transformer"])],
    ], ignore_index=True)

    for h in HORIZONS:
        for nm, mems in mg_defs.items():
            idx_c = score_cache[(h, mems[0])].index
            for mm in mems[1:]:
                idx_c = idx_c.intersection(score_cache[(h, mm)].index)
            rk_sum = sum(score_cache[(h, mm)].reindex(idx_c).rank(axis=1, pct=True) - 0.5 for mm in mems) / len(mems)
            score_cache[(h, nm)] = rk_sum

        sub_h = comb_mg[(comb_mg["horizon"] == h) & (comb_mg["model"].isin(all_core))]
        piv_h = sub_h.pivot_table(index=["Date", "Ticker", "split"], columns="model", values="signal_score", aggfunc="first").dropna().reset_index()
        meta_h = sub_h[sub_h["model"] == "GRU_Huber_CS"][["Date", "Ticker", "split", "fwd_return"]].drop_duplicates(["Date", "Ticker", "split"])
        wide_h = piv_h.merge(meta_h, on=["Date", "Ticker", "split"], how="inner")
        rk_h = pd.DataFrame({m: wide_h.groupby("Date")[m].rank(pct=True) - 0.5 for m in all_core}, index=wide_h.index)
        rk_h["Date"] = wide_h["Date"].values
        rk_h["split"] = wide_h["split"].values
        rk_h["fwd_return"] = wide_h["fwd_return"].values
        uniq_d = np.sort(wide_h["Date"].unique())
        for sname, meth in [("OOS_ShrunkIC_Stack", "shrunk_ic"), ("OOS_PosRidge_Stack", "pos_ridge")]:
            oof = np.zeros(len(wide_h), dtype=np.float64)
            for idx_s, sp in enumerate(SPLITS):
                cm = (wide_h["split"] == sp).values
                cs_dt = pd.Timestamp(wide_h.loc[cm, "Date"].min())
                tp = int(np.searchsorted(uniq_d, np.datetime64(cs_dt), side="left"))
                pdt = pd.Timestamp(uniq_d[max(tp - h - 1, 0)]) if idx_s > 0 else pd.Timestamp("1900-01-01")
                past_df = rk_h[rk_h["split"].isin(SPLITS[:idx_s]) & (rk_h["Date"] <= pdt)]
                wt = fit_oos_weights(past_df, all_core, method=meth, shrink_eq=0.5, ridge_alpha=5000.0)
                oof[cm] = rk_h.loc[cm, all_core].values @ wt
            tmp_s = pd.DataFrame({"Date": wide_h["Date"].values, "Ticker": wide_h["Ticker"].values, "score": oof})
            score_cache[(h, sname)] = tmp_s.pivot_table(index="Date", columns="Ticker", values="score").sort_index()

    # Exact union of 510 (h, model, rule) tuples from the 3 archived strategy grids @28 bps, 0% cash
    sg5 = pd.read_csv(ROOT / "artifacts/upgraded_models/strategy_grid.csv")
    cf_g = pd.read_csv(ROOT / "artifacts/upgraded_models/cross_family_strategy_grid.csv")
    mg_g = pd.read_csv(ROOT / "artifacts/upgraded_models/mega_ensemble/mega_strategy_grid.csv")
    keys_510: list[tuple[int, str, str]] = []
    seen_510 = set()
    for gd in (sg5, cf_g, mg_g):
        for _, rr in gd[(gd["rt_bps"] == 28.0) & (gd["cash_pct"] == 0.0)].iterrows():
            kk = (int(rr["horizon"]), str(rr["model"]), str(rr["rule"]))
            if kk not in seen_510:
                seen_510.add(kk)
                keys_510.append(kk)
    keys_nb05_294 = set(
        (int(rr["horizon"]), str(rr["model"]), str(rr["rule"]))
        for _, rr in sg5[(sg5["rt_bps"] == 28.0) & (sg5["cash_pct"] == 0.0)].iterrows()
    )

    # Split map for causal vol-targeting
    split_dates_df = p05[p05["horizon"] == 1][["Date", "split"]].drop_duplicates("Date").sort_values("Date")
    q_map_sp = {}
    for sp, g in split_dates_df.groupby("split"):
        hv = mkt_vol[mkt_vol.index < g["Date"].min()].dropna()
        q_map_sp[sp] = float(hv.quantile(0.75)) if len(hv) > 20 else 0.20
    q_series_all = pd.Series(split_dates_df["split"].map(q_map_sp).values, index=split_dates_df["Date"].values)

    def get_vt_scale(idx_dates: pd.DatetimeIndex) -> pd.Series:
        q_s = q_series_all.reindex(idx_dates).ffill().bfill()
        mv = mkt_vol.reindex(idx_dates).ffill()
        return pd.Series(np.where(mv > q_s, np.clip(q_s / mv, 0.4, 1.0), 1.0), index=idx_dates)

    def build_rule_weights(sp_piv: pd.DataFrame, rule: str) -> pd.DataFrame:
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
            return w0.mul(get_vt_scale(w0.index), axis=0)
        if rule == "CoreTilt_Tr20":
            rk = sp_piv.rank(axis=1, pct=True).fillna(0.5)
            tilt = (0.3 + 1.4 * rk).rolling(20, min_periods=1).mean()
            return tilt.div(tilt.sum(axis=1), axis=0)
        raise ValueError(f"Unknown rule: {rule}")

    active_510: dict[tuple[int, str, str], pd.Series] = {}
    pool_510_rows = []
    skipped_510 = []
    for (h, m, rl) in keys_510:
        if (h, m) not in score_cache:
            skipped_510.append((h, m, rl))
            continue
        sp_m = score_cache[(h, m)]
        idx_m = exec_idx(sp_m.index)
        w_m = build_rule_weights(sp_m.reindex(idx_m), rl)
        net_m, turn_m = simulate_weights(w_m, r1_o2o_tr, 28.0, 0.0)
        ew_m = r1_o2o_tr.reindex(idx_m).mean(axis=1).fillna(0.0)
        diff_m = (net_m - ew_m).dropna()
        active_510[(h, m, rl)] = diff_m
        ir_d = float(diff_m.mean() / diff_m.std()) if diff_m.std() > 0 else 0.0
        cagr_m = float((1.0 + net_m).prod() ** (TRADING_DAYS / len(net_m)) - 1.0) * 100.0
        vol_m = float(net_m.std() * np.sqrt(TRADING_DAYS))
        pool_510_rows.append({
            "horizon": h, "model": m, "rule": rl,
            "in_nb05_294": (h, m, rl) in keys_nb05_294,
            "n_days": len(diff_m),
            "cagr_o2o_pct": round(cagr_m, 2),
            "sharpe_rf6_o2o": round(float((net_m.mean() * TRADING_DAYS - RF_ANNUAL) / vol_m), 2) if vol_m > 0 else 0.0,
            "turn_x_yr": round(0.5 * float(turn_m.mean() * TRADING_DAYS), 1),
            "alpha_ew_tr_o2o_pct": round(float(diff_m.mean() * TRADING_DAYS * 100.0), 2),
            "ir_daily": ir_d,
            "ir_ann": round(ir_d * np.sqrt(TRADING_DAYS), 4),
        })

    pool_510_df = pd.DataFrame(pool_510_rows)
    pool_510_df.to_csv(OUT_DIR / "v3_pool_510_o2o.csv", index=False)
    print(f"Recomputed {len(pool_510_df)}/{len(keys_510)} strategies on TRUE cash-flow O2O (skipped={len(skipped_510)})")
    assert len(skipped_510) == 0, f"Skipped strategies: {skipped_510}"

    # Build consistent O2O DSR pools + eigenvalue participation-ratio N_eff
    all_base_keys = sorted(set((int(r["horizon"]), str(r["model"])) for _, r in all_base[["horizon", "model"]].drop_duplicates().iterrows()))
    act_96 = {}
    for (h, m) in all_base_keys:
        if (h, m, "Top5_Tranche_20d") in active_510:
            act_96[(h, m)] = active_510[(h, m, "Top5_Tranche_20d")]
        else:
            idx_u = exec_idx(score_cache[(h, m)].index)
            w_u = topk_weights_tie_fair(score_cache[(h, m)].reindex(idx_u), 5).rolling(20, min_periods=1).mean()
            net_u, _ = simulate_weights(w_u, r1_o2o_tr, 28.0, 0.0)
            ew_u = r1_o2o_tr.reindex(idx_u).mean(axis=1).fillna(0.0)
            act_96[(h, m)] = (net_u - ew_u).dropna()

    act_24 = {k: v for k, v in act_96.items() if k[0] == 1}
    act_294 = {k: active_510[k] for k in active_510 if k in keys_nb05_294}

    def _pool_stats(act_dict: dict, label: str, n_exp_override: int | None = None) -> dict:
        df_a = pd.DataFrame(act_dict)
        n_eff, rho, k_val, min_eig = eff_trials_participation(df_a)
        irs_d = np.array([float(s.mean() / s.std()) for s in act_dict.values() if s.std() > 0], dtype=float)
        var_d = float(np.var(irs_d, ddof=1))
        n_nom = n_exp_override or k_val
        n_eff_int = max(2, int(round(n_eff)))
        return {
            "label": label,
            "exec": "O2O cash-flow TR (28 bps, vs EW-15 TR O2O)",
            "N_nominal": n_nom,
            "N_eff_participation": round(n_eff, 2),
            "N_eff_rounded": n_eff_int,
            "mean_pairwise_corr": round(rho, 3),
            "min_corr_eigenvalue": round(min_eig, 6),
            "ir_std_ann": round(float(np.sqrt(var_d * TRADING_DAYS)), 3),
            "ir_var_daily": var_d,
            "E_max_IR_N24": round(expected_max_sr(24, var_d) * np.sqrt(TRADING_DAYS), 3),
            "E_max_IR_Neff": round(expected_max_sr(n_eff_int, var_d) * np.sqrt(TRADING_DAYS), 3),
            "E_max_IR_Nnominal": round(expected_max_sr(n_nom, var_d) * np.sqrt(TRADING_DAYS), 3),
        }

    p24_info = _pool_stats(act_24, "pool_24_1d_top5tr20_o2o")
    p96_info = _pool_stats(act_96, "pool_96_all_base_top5tr20_o2o")
    p294_info = _pool_stats(act_294, "pool_294_nb05_grid_o2o")
    p510_info = _pool_stats(active_510, "pool_510_all_grids_o2o")

    # Separate C2C 510-pool sensitivity reference (NEVER mixed with O2O!)
    s510_c2c = {}
    for gd in (sg5, cf_g, mg_g):
        for _, rr in gd[(gd["rt_bps"] == 28.0) & (gd["cash_pct"] == 0.0)].iterrows():
            kk = (int(rr["horizon"]), str(rr["model"]), str(rr["rule"]))
            if kk not in s510_c2c and pd.notna(rr["ir"]):
                s510_c2c[kk] = float(rr["ir"])
    c2c_510_var_d = float(np.var(np.array(list(s510_c2c.values())) / np.sqrt(TRADING_DAYS), ddof=1))

    dsr_pools_v3 = {
        "pool_24_1d_o2o": {k: v for k, v in p24_info.items() if k != "ir_var_daily"},
        "pool_96_all_base_o2o": {k: v for k, v in p96_info.items() if k != "ir_var_daily"},
        "pool_294_nb05_o2o": {k: v for k, v in p294_info.items() if k != "ir_var_daily"},
        "pool_510_all_grids_o2o": {k: v for k, v in p510_info.items() if k != "ir_var_daily"},
        "c2c_510_sensitivity_ref_only": {
            "exec": "C2C reference ONLY (never applied to O2O)",
            "N_nominal": len(s510_c2c),
            "ir_std_ann": round(float(np.sqrt(c2c_510_var_d * TRADING_DAYS)), 3),
            "E_max_IR_N510": round(expected_max_sr(len(s510_c2c), c2c_510_var_d) * np.sqrt(TRADING_DAYS), 3),
        },
        "method_notes": (
            "All primary DSR values evaluate daily O2O active returns (r_strat_O2O - r_EW15_TR_O2O) "
            "using identical execution timing, benchmark, daily frequency (annualized IR = daily_IR * sqrt(252)), "
            "daily skewness, and Pearson kurtosis (fisher=False). Effective trial counts use the eigenvalue "
            "participation ratio N_eff = (tr R)^2 / tr(R^2) on each pool's correlation matrix R."
        ),
    }
    (OUT_DIR / "v3_dsr_pools_o2o.json").write_text(json.dumps(dsr_pools_v3, indent=2), encoding="utf-8")
    print("DSR O2O pools summary:")
    for nm, info in [("24", p24_info), ("96", p96_info), ("294", p294_info), ("510", p510_info)]:
        print(f"  N={nm:>3}: N_eff={info['N_eff_participation']:.2f} (rnd {info['N_eff_rounded']}), "
              f"rho_bar={info['mean_pairwise_corr']:.3f}, min_eig={info['min_corr_eigenvalue']:.5f}, "
              f"IR_SD={info['ir_std_ann']:.3f}, E[maxIR|N]={info['E_max_IR_Nnominal']:.3f}, E[maxIR|Neff]={info['E_max_IR_Neff']:.3f}")

    # ── 5. Primary Executable O2O Portfolio Audit Table (Consistent O2O DSR!) ─
    common_o2o = exec_idx(score_cache[(1, "RF_Raw")].index)
    ew_tr_o2o = r1_o2o_tr.reindex(common_o2o).mean(axis=1).fillna(0.0)
    ew_pr_o2o = r1_o2o_pr.reindex(common_o2o).mean(axis=1).fillna(0.0)
    nsei_o2o_pat = b_o2o_pat.reindex(common_o2o)  # NO fillna(0)! Check if any NaN!
    nsei_o2o_nan = b_o2o_nan.reindex(common_o2o)
    ew_vt_w = pd.DataFrame(1.0 / r1_o2o_tr.shape[1], index=common_o2o, columns=r1_o2o_tr.columns).mul(get_vt_scale(common_o2o), axis=0)
    ew_vt6_o2o, _ = simulate_weights(ew_vt_w, r1_o2o_tr, 0.0, 0.06)

    # C2C benchmarks (separate reference rows!)
    common_c2c = score_cache[(1, "RF_Raw")].index
    ew_tr_c2c = r1_c2c_tr.reindex(common_c2c).mean(axis=1).fillna(0.0)
    ew_pr_c2c = r1_c2c_pr.reindex(common_c2c).mean(axis=1).fillna(0.0)
    nsei_c2c_pat = b_c2c_pat.reindex(common_c2c)

    def _bench_row(lbl: str, br: pd.Series, mode: str, cash_pct: float = 0.0) -> dict:
        s = br.dropna()
        c = float((1.0 + s).prod() ** (TRADING_DAYS / len(s)) - 1.0) * 100.0
        v = float(s.std() * np.sqrt(TRADING_DAYS))
        eq = (1.0 + s).cumprod()
        dd = float((eq / eq.cummax() - 1.0).min()) * 100.0
        ref = ew_tr_o2o if mode == "O2O" else ew_tr_c2c
        diff = (s - ref.reindex(s.index)).dropna()
        return {
            "strategy": lbl, "exec": mode, "horizon": 0, "rt_bps": 0.0, "cash_pct": cash_pct,
            "n_days": len(s), "cagr_pct": round(c, 2), "vol_pct": round(v * 100.0, 2),
            "sharpe_rf0": round(float(s.mean() * TRADING_DAYS / v), 2),
            "sharpe_rf6": round(float((s.mean() * TRADING_DAYS - RF_ANNUAL) / v), 2),
            "max_dd_pct": round(dd, 2), "turn_x_yr": 0.0,
            "alpha_vs_ew_pct": round(float(diff.mean() * TRADING_DAYS * 100.0), 2),
            "alpha_nw_t7": np.nan, "alpha_nw_t20": np.nan, "psr_vs_ew": np.nan,
            "dsr_96_N24": np.nan, "dsr_96_Neff": np.nan, "dsr_96_N96": np.nan,
            "dsr_510_Neff": np.nan, "dsr_510_N510": np.nan,
            "cagr_c2c_ref_pct": round(c, 2) if mode == "C2C" else np.nan,
            "archive_flag": "patched_muhurat" if "NSEI" in lbl else "clean",
        }

    # Check if 2020-11-14 patched ^NSEI has zero NaNs across common_o2o
    assert nsei_o2o_pat.isna().sum() == 0, f"Unexpected NaN in patched ^NSEI O2O: {nsei_o2o_pat[nsei_o2o_pat.isna()]}"

    en1_w = build_rule_weights(score_cache[(1, "Ensemble_CS")], "EW_Pos")
    cands = [
        ("1d_Ensemble_CS_EW_Pos", en1_w, 1, False, 0.0, "clean"),
        ("1d_XGB_Rank_CS_Top5Tr20", build_rule_weights(score_cache[(1, "XGB_Rank_CS")], "Top5_Tranche_20d"), 1, False, 0.0, "clean"),
        ("1d_SuperEns_TabTop_Top5Tr20", build_rule_weights(score_cache[(1, "SuperEns_TabTop")], "Top5_Tranche_20d"), 1, False, 0.0, "clean"),
        ("5d_XGB_Rank_CS_Top5Tr20", build_rule_weights(score_cache[(5, "XGB_Rank_CS")], "Top5_Tranche_20d"), 5, False, 0.0, "clean"),
        ("5d_SuperEns_Core3_Top5Tr20", build_rule_weights(score_cache[(5, "SuperEns_Core3")], "Top5_Tranche_20d"), 5, False, 0.0, "pre_patch_nb04"),
        ("10d_RF_Raw_Top5Tr20", build_rule_weights(score_cache[(10, "RF_Raw")], "Top5_Tranche_20d"), 10, False, 0.0, "clean"),
        ("10d_ANN_RankMLP_CS_Top5Tr20", build_rule_weights(score_cache[(10, "ANN_RankMLP_CS")], "Top5_Tranche_20d"), 10, False, 0.0, "pre_patch_nb06"),
        ("10d_LSTM_Huber_CS_Top5Tr20", build_rule_weights(score_cache[(10, "LSTM_Huber_CS")], "Top5_Tranche_20d"), 10, False, 0.0, "pre_patch_nb04"),
        ("20d_RF_Raw_Top5Tr20", build_rule_weights(score_cache[(20, "RF_Raw")], "Top5_Tranche_20d"), 20, False, 0.0, "clean"),
        ("20d_XGB_Cls_Base36_Top5Tr20", build_rule_weights(score_cache[(20, "XGB_Cls_Base36")], "Top5_Tranche_20d"), 20, False, 0.0, "early_stop_collapse"),
        ("10d_LSTM_Huber_CS_VolTg6", build_rule_weights(score_cache[(10, "LSTM_Huber_CS")], "Top5_Tr20_VolTg"), 10, True, 0.06, "pre_patch_nb04"),
        ("20d_XGB_Cls_Base36_VolTg6", build_rule_weights(score_cache[(20, "XGB_Cls_Base36")], "Top5_Tr20_VolTg"), 20, True, 0.06, "early_stop_collapse"),
    ]

    o2o_rows = [
        _bench_row("BENCH_NSEI_PR_O2O_PATCHED", nsei_o2o_pat, "O2O"),
        _bench_row("BENCH_NSEI_PR_O2O_EXCL_MUH", nsei_o2o_nan, "O2O"),
        _bench_row("BENCH_EW15_PR_O2O", ew_pr_o2o, "O2O"),
        _bench_row("BENCH_EW15_TR_O2O", ew_tr_o2o, "O2O"),
        _bench_row("BENCH_EW15_VolTg6_TR_O2O", ew_vt6_o2o, "O2O", 6.0),
        _bench_row("BENCH_NSEI_PR_C2C_REF", nsei_c2c_pat, "C2C"),
        _bench_row("BENCH_EW15_PR_C2C_REF", ew_pr_c2c, "C2C"),
        _bench_row("BENCH_EW15_TR_C2C_REF", ew_tr_c2c, "C2C"),
    ]
    for lbl, w0, h, vt, cash, flag in cands:
        idx_o = exec_idx(w0.index)
        wo = w0.reindex(idx_o)
        net_o, turn_o = simulate_weights(wo, r1_o2o_tr, 28.0, cash)
        net_c, _ = simulate_weights(w0, r1_c2c_tr, 28.0, cash)
        bench_w = pd.DataFrame(1.0 / wo.shape[1], index=idx_o, columns=wo.columns)
        if vt:
            bench_w = bench_w.mul(get_vt_scale(idx_o), axis=0)
        bench_o, _ = simulate_weights(bench_w, r1_o2o_tr, 0.0, cash)

        c_o = float((1.0 + net_o).prod() ** (TRADING_DAYS / len(net_o)) - 1.0) * 100.0
        c_c = float((1.0 + net_c).prod() ** (TRADING_DAYS / len(net_c)) - 1.0) * 100.0
        v_o = float(net_o.std() * np.sqrt(TRADING_DAYS))
        eq_o = (1.0 + net_o).cumprod()
        dd_o = float((eq_o / eq_o.cummax() - 1.0).min()) * 100.0
        diff_o = (net_o - bench_o).dropna()
        mu_ex, _, t7, _, _ = newey_west_stats(diff_o.values)
        _, _, t20, _, _ = newey_west_stats(diff_o.values, max_lag=20)
        ir_d = float(diff_o.mean() / diff_o.std()) if diff_o.std() > 0 else 0.0
        sk_e = float(stats.skew(diff_o.values))
        ku_e = float(stats.kurtosis(diff_o.values, fisher=False))
        sr_o = float(net_o.mean() / net_o.std()) if net_o.std() > 0 else 0.0
        sr_b = float(bench_o.mean() / bench_o.std()) if bench_o.std() > 0 else 0.0
        p_ew = psr(sr_o, sr_b, len(net_o), float(stats.skew(net_o.values)), float(stats.kurtosis(net_o.values, fisher=False)))

        o2o_rows.append({
            "strategy": lbl, "exec": "O2O", "horizon": h, "rt_bps": 28.0, "cash_pct": cash * 100.0,
            "n_days": len(net_o), "cagr_pct": round(c_o, 2), "vol_pct": round(v_o * 100.0, 2),
            "sharpe_rf0": round(float(net_o.mean() * TRADING_DAYS / v_o), 2),
            "sharpe_rf6": round(float((net_o.mean() * TRADING_DAYS - RF_ANNUAL) / v_o), 2),
            "max_dd_pct": round(dd_o, 2), "turn_x_yr": round(0.5 * float(turn_o.mean() * TRADING_DAYS), 1),
            "alpha_vs_ew_pct": round(float(mu_ex * TRADING_DAYS * 100.0), 2),
            "alpha_nw_t7": round(t7, 2), "alpha_nw_t20": round(t20, 2), "psr_vs_ew": round(p_ew, 3),
            "dsr_96_N24": round(psr(ir_d, expected_max_sr(24, p96_info["ir_var_daily"]), len(diff_o), sk_e, ku_e), 4),
            "dsr_96_Neff": round(psr(ir_d, expected_max_sr(p96_info["N_eff_rounded"], p96_info["ir_var_daily"]), len(diff_o), sk_e, ku_e), 4),
            "dsr_96_N96": round(psr(ir_d, expected_max_sr(96, p96_info["ir_var_daily"]), len(diff_o), sk_e, ku_e), 4),
            "dsr_510_Neff": round(psr(ir_d, expected_max_sr(p510_info["N_eff_rounded"], p510_info["ir_var_daily"]), len(diff_o), sk_e, ku_e), 4),
            "dsr_510_N510": round(psr(ir_d, expected_max_sr(510, p510_info["ir_var_daily"]), len(diff_o), sk_e, ku_e), 4),
            "cagr_c2c_ref_pct": round(c_c, 2),
            "archive_flag": flag,
        })

    o2o_df = pd.DataFrame(o2o_rows)
    o2o_df.to_csv(OUT_DIR / "v3_o2o_primary_audit.csv", index=False)
    print("\n=== V3 CASH-FLOW O2O PRIMARY AUDIT (28 bps, CONSISTENT O2O 510 DSR) ===")
    print(o2o_df[["strategy", "n_days", "cagr_pct", "cagr_c2c_ref_pct", "sharpe_rf6", "alpha_vs_ew_pct", "alpha_nw_t7", "alpha_nw_t20", "dsr_96_Neff", "dsr_510_Neff", "dsr_510_N510"]].to_string(index=False))

    # ── 6. O2O Regime-Conditional Routing (RQ3) ───────────────────────────────
    date_reg_map = {}
    for sp in SPLITS:
        sp_dates = sorted(p05[(p05["split"] == sp) & (p05["horizon"] == 1)]["Date"].unique())
        min_dt = pd.Timestamp(sp_dates[0])
        hv = mkt_vol[mkt_vol.index < min_dt].dropna()
        q33, q67 = float(hv.quantile(0.33)), float(hv.quantile(0.67))
        for d in sp_dates:
            v = float(mkt_vol.get(pd.Timestamp(d), np.nan))
            date_reg_map[(sp, pd.Timestamp(d))] = np.nan if not np.isfinite(v) else (0 if v <= q33 else (1 if v <= q67 else 2))

    route_rows = []
    for pool_label, route_cands in [
        ("post_hoc_6", ["RF_Raw", "XGB_Rank_CS", "ElasticNet_CS", "CatBoost_Rank_CS", "GRU_Huber_CS", "ANN_RankMLP_CS"]),
        ("prespec_all_22_ml", sorted(m for m in all_base["model"].unique() if m not in {"Reversal2d", "Mom20d"})),
    ]:
        for h in HORIZONS:
            sub_h = all_base[(all_base["horizon"] == h) & (all_base["model"].isin(route_cands))].copy()
            sub_h["mkt_regime"] = [date_reg_map.get((s, pd.Timestamp(d)), np.nan) for s, d in zip(sub_h["split"], sub_h["Date"])]
            uniq_d = np.sort(sub_h["Date"].unique())
            w_parts = []
            for idx_s in range(1, len(SPLITS)):
                sp = SPLITS[idx_s]
                cur_df = sub_h[sub_h["split"] == sp]
                cs_dt = pd.Timestamp(cur_df["Date"].min())
                tp = int(np.searchsorted(uniq_d, np.datetime64(cs_dt), side="left"))
                purge_dt = pd.Timestamp(uniq_d[max(tp - h - 1, 0)])
                past_df = sub_h[sub_h["split"].isin(SPLITS[:idx_s]) & (sub_h["Date"] <= purge_dt)]
                best = {}
                for rid in [0, 1, 2]:
                    pr = past_df[past_df["mkt_regime"] == rid]
                    if pr["Date"].nunique() < 20:
                        best[rid] = "RF_Raw"
                    else:
                        scs = {m: daily_spearman_series(pr[pr["model"] == m], "signal_score", "fwd_return").mean() for m in route_cands}
                        best[rid] = max(scs, key=lambda k: scs[k] if np.isfinite(scs[k]) else -1e9)
                pm = {m: cur_df[cur_df["model"] == m].pivot_table(index="Date", columns="Ticker", values="signal_score").rank(axis=1, pct=True) - 0.5 for m in route_cands}
                dr = cur_df.drop_duplicates("Date").set_index("Date")["mkt_regime"]
                r_rows = [pm[best.get(int(dr.get(d, 1)), "RF_Raw") if pd.notna(dr.get(d, 1)) else "RF_Raw"].loc[d] for d in sorted(cur_df["Date"].unique())]
                w_parts.append(pd.DataFrame(r_rows, index=sorted(cur_df["Date"].unique())))
            routed_sc = pd.concat(w_parts).sort_index()
            idx_r = exec_idx(routed_sc.index)
            w_r = topk_weights_tie_fair(routed_sc.reindex(idx_r), 5).rolling(20, min_periods=1).mean()
            ew_r = r1_o2o_tr.reindex(idx_r).mean(axis=1).fillna(0.0)
            net_r, turn_r = simulate_weights(w_r, r1_o2o_tr, 28.0, 0.0)
            mu_d, _, nw_t, _, _ = newey_west_stats((net_r - ew_r).values)
            rf_s = score_cache[(h, "RF_Raw")].reindex(idx_r)
            net_rf, _ = simulate_weights(topk_weights_tie_fair(rf_s, 5).rolling(20, min_periods=1).mean(), r1_o2o_tr, 28.0, 0.0)
            c_r = float((1.0 + net_r).prod() ** (TRADING_DAYS / len(net_r)) - 1.0) * 100.0
            c_rf = float((1.0 + net_rf).prod() ** (TRADING_DAYS / len(net_rf)) - 1.0) * 100.0
            c_ew = float((1.0 + ew_r).prod() ** (TRADING_DAYS / len(ew_r)) - 1.0) * 100.0
            route_rows.append({
                "pool": pool_label, "exec": "O2O", "horizon": h, "n_days": len(net_r),
                "routed_cagr_o2o_pct": round(c_r, 2), "global_rf_cagr_o2o_pct": round(c_rf, 2),
                "ew_tr_o2o_pct": round(c_ew, 2), "vs_global_rf_pp": round(c_r - c_rf, 2),
                "alpha_vs_ew_pct": round(float(mu_d * TRADING_DAYS * 100.0), 2), "alpha_nw_t": round(nw_t, 2),
                "turn_x_yr": round(0.5 * float(turn_r.mean() * TRADING_DAYS), 1),
            })
    pd.DataFrame(route_rows).to_csv(OUT_DIR / "v3_regime_routing_o2o.csv", index=False)
    print("\n=== O2O REGIME ROUTING (2021-2025 H1, 28 bps) ===")
    print(pd.DataFrame(route_rows).to_string(index=False))

    # ── 7. O2O Power Analysis (Cash-flow O2O TR) ──────────────────────────────
    w_b36 = build_rule_weights(score_cache[(20, "XGB_Cls_Base36")], "Top5_Tranche_20d")
    idx_b = exec_idx(w_b36.index)
    diff_b = (simulate_weights(w_b36.reindex(idx_b), r1_o2o_tr, 28.0, 0.0)[0] - r1_o2o_tr.reindex(idx_b).mean(axis=1).fillna(0.0)).dropna()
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

    def _pk(se_pp: float) -> dict:
        mde = float((z_a + z_b) * se_pp)
        return {"se_ann_alpha_pp": round(se_pp, 2), "mde_ann_alpha_80pct_pp": round(mde, 2), "years_for_80pct_power_at_3pp_alpha": round(ny_b * (mde / 3.0) ** 2, 1)}

    pw_v3 = {
        "execution": "O2O cash-flow TR ((Open[t+2]+Div[t+2])/Open[t+1]-1)",
        "ref_strategy": "20d_XGB_Cls_Base36_Top5Tr20",
        "ref_n_days": len(d_arr), "ref_n_years": round(ny_b, 2),
        "ref_ann_alpha_pp": round(float(mu_b * TRADING_DAYS * 100.0), 2),
        "ref_te_ann_pct": round(te_ann * 100.0, 2),
        "acf": {f"lag{k}": round(float(pd.Series(d_arr).autocorr(lag=k)), 4) for k in [1, 5, 10, 20]},
        "nw_lag_auto": lag_a,
        "by_method": {
            "iid_legacy": _pk(se_iid),
            "newey_west_auto": {**_pk(float(se_nwa * TRADING_DAYS * 100.0)), "nw_lag": lag_a},
            "newey_west_L20": {**_pk(float(se_nw20 * TRADING_DAYS * 100.0)), "nw_lag": 20},
            "mbb_bl20": {**_pk(float(se_mbb20 * TRADING_DAYS * 100.0)), "block_len": 20, "n_boot": 2000, "ci95_ann_alpha_pp": [round(ci_lo * TRADING_DAYS * 100.0, 2), round(ci_hi * TRADING_DAYS * 100.0, 2)]},
            "mbb_bl40": {**_pk(float(se_mbb40 * TRADING_DAYS * 100.0)), "block_len": 40, "n_boot": 2000},
        },
    }
    (OUT_DIR / "v3_o2o_power_analysis.json").write_text(json.dumps(pw_v3, indent=2), encoding="utf-8")

    # ── 8. O2O Cost, Brokerage, Slippage, Size & DP Decomposition ─────────────
    c_b = costs_cfg["costs"]
    tax_f = c_b["exchange_charge_pct"] + c_b["ipft_charge_pct"] + c_b["sebi_fee_pct"]
    flat_b = c_b["stt_buy_pct"] + c_b["stamp_duty_pct"] + tax_f * (1.0 + c_b["gst_rate"])
    flat_s = c_b["stt_sell_pct"] + tax_f * (1.0 + c_b["gst_rate"])
    s_list = [
        ("1d_Ensemble_CS_EW_Pos", en1_w.reindex(exec_idx(en1_w.index)), 0.0),
        ("1d_XGB_Rank_CS_Top5Tr20", build_rule_weights(score_cache[(1, "XGB_Rank_CS")], "Top5_Tranche_20d").reindex(exec_idx(score_cache[(1, "XGB_Rank_CS")].index)), 0.0),
        ("5d_XGB_Rank_CS_Top5Tr20", build_rule_weights(score_cache[(5, "XGB_Rank_CS")], "Top5_Tranche_20d").reindex(exec_idx(score_cache[(5, "XGB_Rank_CS")].index)), 0.0),
        ("10d_LSTM_Huber_CS_Top5Tr20", build_rule_weights(score_cache[(10, "LSTM_Huber_CS")], "Top5_Tranche_20d").reindex(exec_idx(score_cache[(10, "LSTM_Huber_CS")].index)), 0.0),
        ("10d_RF_Raw_Top5Tr20", build_rule_weights(score_cache[(10, "RF_Raw")], "Top5_Tranche_20d").reindex(exec_idx(score_cache[(10, "RF_Raw")].index)), 0.0),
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
                        met = sim_o2o_cost_size(w_s, r1_o2o_tr, ba, sa_a, dpa, float(sl), bm, float(cap),
                                                float(c_b["brokerage_standard_pct"]), float(c_b["brokerage_standard_cap_inr"]), float(c_b["gst_rate"]), cash_s)
                        rows_cs.append({"strategy": s_lbl, "statutory_model": sm, "brokerage_mode": bm, "slippage_rt_bps": sl, "portfolio_size_inr": cap, **met})
    cs_v3 = pd.DataFrame(rows_cs)
    cs_v3.to_csv(OUT_DIR / "v3_o2o_cost_size_sensitivity.csv", index=False)
    b36_1l = cs_v3[(cs_v3.strategy == "20d_XGB_Cls_Base36_Top5Tr20") & (cs_v3.statutory_model == "date_dependent_hist_plus_DP") & (cs_v3.brokerage_mode == "zero_delivery") & (cs_v3.slippage_rt_bps == 5) & (cs_v3.portfolio_size_inr == 100000)].iloc[0]
    print(f"\nSaved v3_o2o_cost_size_sensitivity.csv ({len(cs_v3)} rows, NaNs={cs_v3.net_cagr_pct.isna().sum()}, ruined={cs_v3.ruined.sum()})")
    print(f"20d XGB ₹1L O2O DP: events={b36_1l.sell_scrip_days}, sum={b36_1l.dp_drag_sum_pp_yr} pp/yr, ΔCAGR={b36_1l.dp_cagr_diff_pp} pp/yr, Net={b36_1l.net_cagr_pct}%, total_DP=₹{b36_1l.total_dp_inr}")


if __name__ == "__main__":
    main()
