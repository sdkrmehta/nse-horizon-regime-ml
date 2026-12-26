"""
v2_comprehensive_analysis.py — Rigorous Statistical, Regime, Horizon, Factor & Cost Audit
Project: Horizon- and Regime-Specific ML for Stock Return Prediction (NSE)

Produces publication-grade, zero-fabrication summary tables in results/tables/:
  - v2_ic_stats_hac_fdr.csv          : All 24 unique base models x 4 horizons (96 tests)
                                       with Newey-West HAC SE/t/p, BH-FDR q, Bonferroni,
                                       sample-weighted pooled AUC/Acc, 2020-24 vs 2025 H1
  - v2_paired_tests.csv              : Paired Newey-West HAC difference tests on key ablations
  - v2_regime_analysis.csv           : v2 IC by volatility regime (Low/Med/High) + HAC t + Wald p
  - v2_regime_year_confounding.csv   : Regime distribution by split/year + within-split regime IC
  - v2_horizon_ranking.csv           : Kendall's W & pairwise Spearman of model rankings across 1/5/10/20d
  - v2_regime_conditional_routing.csv: Strictly causal purged expanding regime-routing on v2 (28 bps)
  - v2_strategy_audit.csv            : Date-matched EW-15 & ^NSEI benchmarks, 23/28/35 bps RT,
                                       rf=0% vs rf=6% Sharpe, O2O vs C2C, static-vs-dynamic tilt,
                                       internal style-factor proxy alpha, DSR (excess IR), PSR,
                                       and permutation-invariant tie-splitting check
  - v2_audit_summary.json            : Headline machine-readable facts for reports/figures
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats
from sklearn.metrics import accuracy_score, roc_auc_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data/processed/features_targets.csv"
RAW_OHLCV_PATH = ROOT / "data/processed/all_stocks_ohlcv.csv"
NB04_PREDS = ROOT / "artifacts/upgraded_models/notebook-4/predictions_all_splits (1).csv"
_NB05_LOCAL = ROOT / "artifacts/upgraded_models/predictions_all_splits.csv"
_NB05_KAGGLE = ROOT / "artifacts/upgraded_models/notebook-5/upgraded_tabular_models_artifacts/predictions_all_splits.csv"
NB05_PREDS = _NB05_LOCAL if _NB05_LOCAL.is_file() else _NB05_KAGGLE
NB06_PREDS = ROOT / "artifacts/upgraded_models/notebook-6/predictions_all_splits.csv"
OUT_DIR = ROOT / "results/tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TRADING_DAYS = 252
RF_ANNUAL = 0.06
CASH_DAILY = RF_ANNUAL / TRADING_DAYS
SPLITS = ["split_1", "split_2", "split_3", "split_4", "split_5", "split_6_final"]
HORIZONS = [1, 5, 10, 20]
REGIME_NAMES = {0: "Low", 1: "Medium", 2: "High"}
EULER = 0.5772156649015329


def newey_west_stats(series: np.ndarray, max_lag: int | None = None) -> tuple[float, float, float, float, int]:
    x = np.asarray(series, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return np.nan, np.nan, np.nan, np.nan, n
    mu = float(x.mean())
    e = x - mu
    if max_lag is None:
        max_lag = max(1, int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))))
    lrv = float(np.dot(e, e) / n)
    for lag in range(1, min(max_lag, n - 1) + 1):
        w = 1.0 - lag / (max_lag + 1.0)
        lrv += 2.0 * w * float(np.dot(e[lag:], e[:-lag]) / n)
    se = float(np.sqrt(max(lrv, 1e-18) / n))
    t_val = mu / se
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(t_val))))
    return mu, se, t_val, p_val, n


def daily_spearman_series(df_sub: pd.DataFrame, score_col: str, ret_col: str) -> pd.Series:
    sub = df_sub[["Date", score_col, ret_col]].dropna()
    if len(sub) < 10:
        return pd.Series(dtype=float)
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
    return (agg["num"] / denom.replace(0, np.nan)).dropna()


def moving_block_bootstrap_regime_wald(
    ics: pd.Series,
    reg_s: pd.Series,
    block_len: int,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Joint 2-df moving-block-bootstrap Wald test for H0: E[IC|Low] = E[IC|Med] = E[IC|High].
    Resamples the joint (IC, mkt_regime) daily timeline in contiguous blocks so serial
    correlation, overlapping horizons, and cross-regime dependence are preserved."""
    al = pd.concat([ics.rename("ic"), reg_s.rename("reg")], axis=1, sort=True).dropna().sort_index()
    vals = al["ic"].to_numpy(dtype=np.float64)
    regs = al["reg"].to_numpy(dtype=np.int64)
    n = len(vals)
    if n < 60:
        return np.nan, np.nan
    obs_m = np.array([vals[regs == k].mean() if (regs == k).sum() >= 5 else np.nan for k in (0, 1, 2)])
    if not np.all(np.isfinite(obs_m)):
        return np.nan, np.nan
    obs_d = np.array([obs_m[0] - obs_m[1], obs_m[2] - obs_m[1]])

    rng = np.random.default_rng(seed)
    bl = max(int(block_len), 5)
    n_blocks = int(np.ceil(n / bl))
    max_start = max(n - bl, 1)
    boot_d = np.empty((n_boot, 2), dtype=np.float64)
    valid = 0
    for _ in range(n_boot):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + bl) for s in starts])[:n]
        bv = vals[idx]
        br = regs[idx]
        c0 = br == 0; c1 = br == 1; c2 = br == 2
        if c0.sum() < 5 or c1.sum() < 5 or c2.sum() < 5:
            continue
        m0, m1, m2 = bv[c0].mean(), bv[c1].mean(), bv[c2].mean()
        boot_d[valid, 0] = m0 - m1
        boot_d[valid, 1] = m2 - m1
        valid += 1
    if valid < 100:
        return np.nan, np.nan
    cov = np.cov(boot_d[:valid], rowvar=False, ddof=1)
    try:
        w_stat = float(obs_d @ np.linalg.pinv(cov) @ obs_d)
        p_val = float(1.0 - stats.chi2.cdf(max(w_stat, 0.0), df=2))
        return w_stat, p_val
    except np.linalg.LinAlgError:
        return np.nan, np.nan


def moving_block_bootstrap_mean_se(
    series: np.ndarray,
    block_len: int = 20,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float, float]:
    """Moving-block bootstrap SE and 95% percentile CI for the mean of a serially correlated series."""
    x = np.asarray(series, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 30:
        return np.nan, np.nan, np.nan, np.nan
    bl = max(2, min(int(block_len), n // 3))
    n_blocks = int(np.ceil(n / bl))
    max_start = max(n - bl, 1)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + bl) for s in starts])[:n]
        means[b] = float(x[idx].mean())
    se = float(np.std(means, ddof=1))
    ci_lo, ci_hi = np.percentile(means, [2.5, 97.5])
    return float(x.mean()), se, float(ci_lo), float(ci_hi)


def compute_historical_leg_rates(dates: pd.DatetimeIndex, costs_cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return daily (buy_rate_pct, sell_rate_pct, dp_inr_per_scrip_sold) arrays from configs/costs.yaml."""
    sched = costs_cfg["historical_statutory_schedule"]
    buy_r = np.zeros(len(dates), dtype=np.float64)
    sell_r = np.zeros(len(dates), dtype=np.float64)
    dp_arr = np.zeros(len(dates), dtype=np.float64)
    for seg in sched:
        m = (dates >= pd.Timestamp(seg["start"])) & (dates <= pd.Timestamp(seg["end"]))
        if not np.any(m):
            continue
        taxable = seg["exchange_charge_pct"] + seg["ipft_charge_pct"] + seg["sebi_fee_pct"]
        gst = seg["gst_rate"]
        buy_r[m] = seg["stt_buy_pct"] + seg["stamp_buy_pct"] + taxable * (1.0 + gst)
        sell_r[m] = seg["stt_sell_pct"] + seg.get("stamp_sell_pct", 0.0) + taxable * (1.0 + gst)
        dp_arr[m] = float(seg["dp_incl_gst_inr"])
    # Fallback for any date outside schedule bounds -> standardized base schedule
    unfilled = buy_r == 0.0
    if np.any(unfilled):
        c = costs_cfg["costs"]
        taxable = c["exchange_charge_pct"] + c["ipft_charge_pct"] + c["sebi_fee_pct"]
        buy_r[unfilled] = c["stt_buy_pct"] + c["stamp_duty_pct"] + taxable * (1.0 + c["gst_rate"])
        sell_r[unfilled] = c["stt_sell_pct"] + taxable * (1.0 + c["gst_rate"])
        dp_arr[unfilled] = float(c["dp_charge_incl_gst_inr"])
    return buy_r, sell_r, dp_arr


def simulate_cost_size_path(
    weights: pd.DataFrame,
    r1_mat: pd.DataFrame,
    buy_stat_rate: np.ndarray,
    sell_stat_rate: np.ndarray,
    dp_per_scrip_inr: np.ndarray,
    slippage_rt_bps: float,
    brokerage_mode: str,
    init_capital_inr: float,
    brok_pct: float = 0.0003,
    brok_cap_inr: float = 20.0,
    gst_rate: float = 0.18,
    cash_ann: float = 0.0,
) -> dict:
    """Exact daily MTM path with separate buy/sell statutory rates, per-order capped brokerage, and CDSL DP fee."""
    r1_al = r1_mat.reindex(weights.index)[weights.columns].fillna(0.0).to_numpy(dtype=np.float64)
    w_arr = weights.to_numpy(dtype=np.float64)
    n_days, n_stk = w_arr.shape
    dw = np.empty_like(w_arr)
    dw[0] = w_arr[0]
    dw[1:] = w_arr[1:] - w_arr[:-1]
    buys = np.maximum(dw, 0.0)
    sells = np.maximum(-dw, 0.0)
    slip_half = (slippage_rt_bps / 10000.0) / 2.0

    # Compound portfolio equity explicitly so INR ticket sizes reflect realized NAV
    nav = float(init_capital_inr)
    net_rets = np.empty(n_days, dtype=np.float64)
    tot_cost_notional = 0.0
    tot_traded_notional = 0.0
    tot_dp_drag_sum = 0.0
    tot_brok_drag_sum = 0.0
    tot_stat_slip_frac_sum = 0.0
    ruined = False
    for t in range(n_days):
        if nav <= 0.0:
            net_rets[t] = 0.0
            continue
        b_not = buys[t] * nav
        s_not = sells[t] * nav
        stat_slip_inr = float(b_not.sum() * (buy_stat_rate[t] + slip_half) + s_not.sum() * (sell_stat_rate[t] + slip_half))
        dp_inr = float((s_not > 1.0).sum() * dp_per_scrip_inr[t]) if dp_per_scrip_inr[t] > 0 else 0.0
        brok_inr = 0.0
        if brokerage_mode == "retail_003pct_cap20":
            b_ord = np.where(b_not > 1.0, np.minimum(b_not * brok_pct, brok_cap_inr), 0.0)
            s_ord = np.where(s_not > 1.0, np.minimum(s_not * brok_pct, brok_cap_inr), 0.0)
            brok_inr = float((b_ord.sum() + s_ord.sum()) * (1.0 + gst_rate))
        cost_inr = stat_slip_inr + dp_inr + brok_inr
        cost_frac = cost_inr / nav
        gross_r = float(np.dot(w_arr[t], r1_al[t]))
        gexp = min(float(np.abs(w_arr[t]).sum()), 1.0)
        cash_r = (1.0 - gexp) * (cash_ann / TRADING_DAYS)
        net_r = gross_r + cash_r - cost_frac
        tot_cost_notional += cost_inr
        tot_traded_notional += float(b_not.sum() + s_not.sum())
        tot_dp_drag_sum += min(dp_inr / nav, 1.0)
        tot_brok_drag_sum += min(brok_inr / nav, 1.0)
        tot_stat_slip_frac_sum += min(stat_slip_inr / nav, 1.0)
        if net_r <= -1.0:
            net_rets[t] = -1.0
            nav = 0.0
            ruined = True
        else:
            net_rets[t] = net_r
            nav = nav * (1.0 + net_r)

    r_s = pd.Series(net_rets, index=weights.index)
    n_yrs = n_days / TRADING_DAYS
    terminal = float((1.0 + r_s).prod())
    cagr = -100.0 if (ruined or terminal <= 0.0) else (terminal ** (1.0 / max(n_yrs, 1.0 / TRADING_DAYS)) - 1.0) * 100.0
    vol = float(r_s.std() * np.sqrt(TRADING_DAYS))
    sh0 = float(r_s.mean() * TRADING_DAYS / vol) if vol > 0 else 0.0
    sh6 = float((r_s.mean() * TRADING_DAYS - RF_ANNUAL) / vol) if vol > 0 else 0.0
    eq = (1.0 + r_s).cumprod()
    mdd = float((eq / eq.cummax().replace(0.0, np.nan) - 1.0).min()) * 100.0
    one_way_notional = 0.5 * tot_traded_notional
    avg_eff_rt_bps = (tot_cost_notional / max(one_way_notional, 1.0)) * 10000.0
    return {
        "net_cagr_pct": round(cagr, 2),
        "sharpe_rf0": round(sh0, 2),
        "sharpe_rf6": round(sh6, 2),
        "max_dd_pct": round(mdd, 2),
        "avg_eff_rt_bps": round(avg_eff_rt_bps, 2),
        "stat_slip_drag_pp_yr": round((tot_stat_slip_frac_sum / n_yrs) * 100.0, 2),
        "dp_drag_pp_yr": round((tot_dp_drag_sum / n_yrs) * 100.0, 2),
        "brok_drag_pp_yr": round((tot_brok_drag_sum / n_yrs) * 100.0, 2),
        "ruined": bool(ruined),
    }


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    m = len(pvals)
    order = np.argsort(pvals)
    qvals = np.empty(m, dtype=float)
    prev = 1.0
    for r in range(m - 1, -1, -1):
        idx = order[r]
        q = min(prev, float(pvals[idx]) * m / (r + 1))
        qvals[idx] = q
        prev = q
    return qvals


def expected_max_sr(n_trials: int, var_sr_daily: float) -> float:
    z1 = stats.norm.ppf(1.0 - 1.0 / n_trials)
    z2 = stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    return float(np.sqrt(var_sr_daily) * ((1.0 - EULER) * z1 + EULER * z2))


def psr(sr_daily: float, sr_bench_daily: float, n: int, skew: float, kurt_fisher_false: float) -> float:
    denom = np.sqrt(max(1.0 - skew * sr_daily + ((kurt_fisher_false - 1.0) / 4.0) * sr_daily ** 2, 1e-12))
    z = (sr_daily - sr_bench_daily) * np.sqrt(max(n - 1, 1)) / denom
    return float(stats.norm.cdf(z))


def simulate_weights(weights: pd.DataFrame, r1_mat: pd.DataFrame, rt_bps: float, cash_ann: float = 0.0):
    r1_al = r1_mat.reindex(weights.index)[weights.columns].fillna(0.0)
    gross = (weights * r1_al).sum(axis=1)
    gexp = weights.abs().sum(axis=1).clip(0.0, 1.0)
    cash_yld = (1.0 - gexp) * (cash_ann / TRADING_DAYS)
    turn = weights.diff().abs().sum(axis=1)
    turn.iloc[0] = weights.iloc[0].abs().sum()
    net = gross + cash_yld - (rt_bps / 10000.0 / 2.0) * turn
    return net, turn


def compute_cashflow_o2o_returns(raw_ohlcv: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute executable Open-to-Open returns using split-adjusted market Open prices
    plus separated implied ex-date cash dividends: D[s] = C[s-1] * (1 - a[s-1]/a[s]),
    where a[s] = AdjClose[s] / Close[s]. Avoids multiplying overnight/intraday price
    moves by a close-based adjustment factor."""
    stk_o = raw_ohlcv[raw_ohlcv["Ticker"] != "^NSEI"].sort_values(["Ticker", "Date"]).copy()
    stk_o["adj_ratio"] = stk_o["Adj Close"] / stk_o["Close"].replace(0, np.nan)
    stk_o["prev_ar"] = stk_o.groupby("Ticker")["adj_ratio"].shift(1)
    stk_o["prev_close"] = stk_o.groupby("Ticker")["Close"].shift(1)
    stk_o["ar_step"] = stk_o["adj_ratio"] / stk_o["prev_ar"]
    stk_o["implied_div"] = np.where(
        (stk_o["ar_step"] > 1.00001) & np.isfinite(stk_o["prev_close"]),
        stk_o["prev_close"] * (1.0 - stk_o["prev_ar"] / stk_o["adj_ratio"]),
        0.0,
    )
    g = stk_o.groupby("Ticker")
    o_t1 = g["Open"].shift(-1)
    o_t2 = g["Open"].shift(-2)
    d_t2 = g["implied_div"].shift(-2).fillna(0.0)
    stk_o["r1_o2o_tr"] = (o_t2 + d_t2) / o_t1 - 1.0
    stk_o["r1_o2o_pr"] = o_t2 / o_t1 - 1.0
    stk_o["r1_c2c_tr"] = g["Adj Close"].shift(-1) / stk_o["Adj Close"] - 1.0
    stk_o["r1_c2c_pr"] = g["Close"].shift(-1) / stk_o["Close"] - 1.0
    return (
        stk_o.pivot_table(index="Date", columns="Ticker", values="r1_o2o_tr", aggfunc="first"),
        stk_o.pivot_table(index="Date", columns="Ticker", values="r1_o2o_pr", aggfunc="first"),
        stk_o.pivot_table(index="Date", columns="Ticker", values="r1_c2c_tr", aggfunc="first"),
        stk_o.pivot_table(index="Date", columns="Ticker", values="r1_c2c_pr", aggfunc="first"),
        stk_o.pivot_table(index="Date", columns="Ticker", values="implied_div", aggfunc="first"),
    )


def load_nsei_with_muhurat_patch(raw_ohlcv: pd.DataFrame, patch_path: Path | None = None) -> tuple[pd.Series, pd.Series]:
    """Return (^NSEI O2O PR, ^NSEI C2C PR) aligned to stock calendar WITHOUT silent 0-fill.
    If patch_path exists, inserts the cross-verified Nov 14, 2020 Muhurat session OHLC."""
    nsei_raw = raw_ohlcv[raw_ohlcv["Ticker"] == "^NSEI"].sort_values("Date").copy()
    stk_dates = pd.DatetimeIndex(sorted(raw_ohlcv[raw_ohlcv["Ticker"] != "^NSEI"]["Date"].unique()))
    if patch_path is not None and patch_path.is_file():
        pcfg = json.loads(patch_path.read_text(encoding="utf-8"))
        p_dt = pd.Timestamp(pcfg["date"])
        if p_dt not in set(nsei_raw["Date"]):
            o = pcfg["ohlc"]
            nsei_raw = pd.concat([nsei_raw, pd.DataFrame([{
                "Date": p_dt, "Open": float(o["Open"]), "High": float(o["High"]),
                "Low": float(o["Low"]), "Close": float(o["Close"]),
                "Adj Close": float(o["Adj Close"]), "Volume": np.nan, "Ticker": "^NSEI",
            }])], ignore_index=True).sort_values("Date").reset_index(drop=True)
    nc = nsei_raw.set_index("Date").reindex(stk_dates)
    return nc["Open"].shift(-2) / nc["Open"].shift(-1) - 1.0, nc["Close"].shift(-1) / nc["Close"] - 1.0


def topk_weights_tie_fair(score_piv: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """Permutation-invariant top-k selection: tied stocks straddling rank k share remaining weight equally."""
    vals = score_piv.values
    n_rows, n_cols = vals.shape
    out = np.zeros((n_rows, n_cols), dtype=float)
    for i in range(n_rows):
        row = vals[i]
        valid = np.isfinite(row)
        if valid.sum() == 0:
            continue
        r = np.where(valid, row, -np.inf)
        thresh = np.sort(r)[::-1][min(k - 1, n_cols - 1)]
        strictly_above = (r > thresh) & valid
        tied_at = (r == thresh) & valid
        n_above = int(strictly_above.sum())
        n_tied = int(tied_at.sum())
        rem = k - n_above
        if n_above > 0:
            out[i, strictly_above] = 1.0 / k
        if n_tied > 0 and rem > 0:
            out[i, tied_at] = (rem / n_tied) / k
    return pd.DataFrame(out, index=score_piv.index, columns=score_piv.columns)


def ols_hac_alpha(y: np.ndarray, X: np.ndarray, names: list[str]) -> dict:
    """OLS regression y = a + b'X + e with Newey-West HAC SE on intercept alpha."""
    n = len(y)
    Xd = np.column_stack([np.ones(n), X])
    beta, _, _, _ = np.linalg.lstsq(Xd, y, rcond=None)
    resid = y - Xd @ beta
    lag = max(1, int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))))
    # Newey-West meat matrix X' Omega X
    scores = Xd * resid[:, None]
    S = scores.T @ scores
    for l in range(1, min(lag, n - 1) + 1):
        w = 1.0 - l / (lag + 1.0)
        G = scores[l:].T @ scores[:-l]
        S += w * (G + G.T)
    bread = np.linalg.inv(Xd.T @ Xd)
    cov = bread @ S @ bread
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    return {
        "alpha_ann_pct": round(float(beta[0] * TRADING_DAYS * 100), 2),
        "alpha_nw_t": round(float(beta[0] / se[0]), 2),
        "betas": {nm: round(float(beta[i + 1]), 3) for i, nm in enumerate(names)},
        "r2": round(float(1.0 - np.var(resid) / max(np.var(y), 1e-18)), 3),
    }


def main():
    logger.info("=" * 76)
    logger.info("V2 COMPREHENSIVE STATISTICAL, REGIME, HORIZON, FACTOR & COST AUDIT")
    logger.info("=" * 76)

    ft = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    raw_ohlcv = pd.read_csv(RAW_OHLCV_PATH, parse_dates=["Date"])
    stk = ft[ft["Ticker"] != "^NSEI"].copy()
    bench_ft = ft[ft["Ticker"] == "^NSEI"].sort_values("Date").copy()

    p04 = pd.read_csv(NB04_PREDS, parse_dates=["Date"])
    p05_src = _NB05_LOCAL if _NB05_LOCAL.is_file() else _NB05_KAGGLE
    logger.info("NB05 predictions source: %s", p05_src)
    p05 = pd.read_csv(p05_src, parse_dates=["Date"])
    p06 = pd.read_csv(NB06_PREDS, parse_dates=["Date"])

    base_models_04 = ["LSTM_Huber_CS", "GRU_Huber_CS"]
    base_models_05 = [
        "Reversal2d", "Mom20d", "Ridge_CS", "LogReg_Raw", "LogReg_CS", "RF_Raw",
        "XGB_Cls_Base36", "XGB_Cls_Raw", "XGB_Cls_CS", "XGB_Huber_CS", "XGB_Rank_CS",
        "LGBM_Cls_CS", "LGBM_Huber_CS",
    ]
    base_models_06 = [
        "ElasticNet_CS", "ExtraTrees_CS", "CatBoost_Huber_CS", "CatBoost_Cls_CS",
        "CatBoost_Rank_CS", "ANN_ResMLP_CS", "ANN_RankMLP_CS", "TCN_CS", "CS_Transformer",
    ]
    all_base = pd.concat([
        p04[p04["model"].isin(base_models_04)],
        p05[p05["model"].isin(base_models_05)],
        p06[p06["model"].isin(base_models_06)],
    ], ignore_index=True)

    # ── 1. Sample-Weighted Pooled IC + Newey-West HAC + BH-FDR (96 tests) ─────
    ic_rows = []
    ic_series_map: dict[tuple[int, str], pd.Series] = {}
    for (h, m), g in all_base.groupby(["horizon", "model"]):
        all_dates_g = pd.DatetimeIndex(sorted(g.dropna(subset=["fwd_return"])["Date"].unique()))
        nunq_day = g.groupby("Date")["signal_score"].nunique()
        n_total_days = int(len(all_dates_g))
        n_const_days = int((nunq_day.reindex(all_dates_g).fillna(0) <= 1).sum())
        ics = daily_spearman_series(g, "signal_score", "fwd_return")
        ic_series_map[(h, m)] = ics
        nw_lag = max(int(h) + 2, int(np.floor(4.0 * (len(ics) / 100.0) ** (2.0 / 9.0))))
        mu, se, nw_t, nw_p, n_d = newey_west_stats(ics.values, max_lag=nw_lag)
        raw_t = float(mu / (ics.std(ddof=1) / np.sqrt(n_d))) if ics.std(ddof=1) > 0 else 0.0

        # Zero-fill sensitivity for constant cross-section early-stop collapse days
        ics_zf = ics.reindex(all_dates_g).fillna(0.0)
        nw_lag_zf = max(int(h) + 2, int(np.floor(4.0 * (len(ics_zf) / 100.0) ** (2.0 / 9.0))))
        mu_zf, _, nw_t_zf, nw_p_zf, _ = newey_west_stats(ics_zf.values, max_lag=nw_lag_zf)

        g_dev = g[g["split"] != "split_6_final"]
        g_hld = g[g["split"] == "split_6_final"]
        ics_dev = daily_spearman_series(g_dev, "signal_score", "fwd_return")
        ics_hld = daily_spearman_series(g_hld, "signal_score", "fwd_return")
        _, _, nw_t_dev, _, _ = newey_west_stats(ics_dev.values, max_lag=nw_lag)
        sp_pos = sum(1 for sp in SPLITS if daily_spearman_series(g[g["split"] == sp], "signal_score", "fwd_return").mean() > 0)

        y_raw = (g["fwd_return"] > 0).astype(int)
        y_cs = (g["fwd_cs_excess"] > 0).astype(int)
        sc = g["signal_score"]
        auc_raw = roc_auc_score(y_raw, sc) if sc.nunique() > 1 else 0.5
        auc_cs = roc_auc_score(y_cs, sc) if sc.nunique() > 1 else 0.5
        # Causal per-date median binarization for acc_cs (avoids full-test-split leak)
        pred_cs = (g.groupby("Date")["signal_score"].rank(pct=True) > 0.5).astype(int)
        acc_cs = accuracy_score(y_cs, pred_cs)
        acc_raw = accuracy_score(y_raw, g["y_pred_dir"].astype(int))

        ic_rows.append({
            "horizon": int(h), "model": m, "n_days": n_d, "n_total_days": n_total_days,
            "n_const_days": n_const_days, "nw_lag": nw_lag,
            "cs_ic_exact": mu,
            "cs_ic_all": round(mu, 5), "nw_se": round(se, 5),
            "ci95_lo": round(mu - 1.96 * se, 5), "ci95_hi": round(mu + 1.96 * se, 5),
            "raw_t": round(raw_t, 3), "adj_t_sqrt_h": round(raw_t / np.sqrt(h), 3),
            "nw_t": round(nw_t, 3), "nw_p": nw_p,
            "cs_ic_zero_fill": round(mu_zf, 5), "nw_t_zf": round(nw_t_zf, 3), "nw_p_zf": nw_p_zf,
            "cs_ic_20_24": round(float(ics_dev.mean()), 5), "nw_t_20_24": round(nw_t_dev, 3),
            "cs_ic_25H1": round(float(ics_hld.mean()), 5),
            "splits_pos": f"{sp_pos}/6",
            "auc_raw_pooled": round(float(auc_raw), 4),
            "auc_cs_pooled": round(float(auc_cs), 4),
            "acc_raw_pooled": round(float(acc_raw), 4),
            "acc_cs_med_pooled": round(float(acc_cs), 4),
        })

    ic_df = pd.DataFrame(ic_rows)
    ic_df["bh_q_96"] = bh_fdr(ic_df["nw_p"].values)
    ic_df["pass_nw_05"] = ic_df["nw_p"] < 0.05
    ic_df["pass_bh_05"] = ic_df["bh_q_96"] < 0.05
    ic_df["pass_bonf_05"] = ic_df["nw_p"] < (0.05 / len(ic_df))
    ic_df["bh_q_96_zf"] = bh_fdr(ic_df["nw_p_zf"].values)
    ic_df["pass_bh_05_zf"] = ic_df["bh_q_96_zf"] < 0.05
    ic_df = ic_df.sort_values(["horizon", "cs_ic_exact"], ascending=[True, False]).reset_index(drop=True)
    ic_exact_piv = ic_df.pivot(index="model", columns="horizon", values="cs_ic_exact")
    ic_df_out = ic_df.drop(columns=["cs_ic_exact"])
    ic_df_out.to_csv(OUT_DIR / "v2_ic_stats_hac_fdr.csv", index=False)
    logger.info("Saved v2_ic_stats_hac_fdr.csv | nw_p<0.05: %d/%d | BH q<0.05: %d/%d | BH_zf q<0.05: %d/%d | Bonf: %d/%d",
                ic_df["pass_nw_05"].sum(), len(ic_df), ic_df["pass_bh_05"].sum(), len(ic_df),
                ic_df["pass_bh_05_zf"].sum(), len(ic_df), ic_df["pass_bonf_05"].sum(), len(ic_df))

    # ── 1b. Yahoo Finance 2025-03-18 Stale-Bar Sensitivity (20 affected dates) ─
    glitch_start = pd.Timestamp("2025-03-18")
    glitch_end = pd.Timestamp("2025-04-17")
    sens_rows = []
    for (h, m), ics in ic_series_map.items():
        nw_lag = max(int(h) + 2, int(np.floor(4.0 * (len(ics) / 100.0) ** (2.0 / 9.0))))
        mu_all, _, t_all, _, n_all = newey_west_stats(ics.values, max_lag=nw_lag)
        clean_ics = ics[(ics.index < glitch_start) | (ics.index > glitch_end)]
        mu_cln, _, t_cln, p_cln, n_cln = newey_west_stats(clean_ics.values, max_lag=nw_lag)
        sens_rows.append({
            "horizon": int(h), "model": m,
            "n_days_all": n_all, "n_days_excl_glitch": n_cln,
            "cs_ic_all": round(mu_all, 5), "cs_ic_excl_glitch": round(mu_cln, 5),
            "delta_ic": round(mu_cln - mu_all, 5),
            "nw_t_all": round(t_all, 3), "nw_t_excl_glitch": round(t_cln, 3),
            "nw_p_excl_glitch": p_cln,
        })
    sens_df = pd.DataFrame(sens_rows).sort_values(["horizon", "cs_ic_all"], ascending=[True, False])
    sens_df.to_csv(OUT_DIR / "v2_stale_bar_sensitivity.csv", index=False)
    logger.info("Saved v2_stale_bar_sensitivity.csv | max|delta_ic|=%.5f", sens_df["delta_ic"].abs().max())

    # ── 2. Paired Newey-West Difference Tests ─────────────────────────────────
    pair_specs = [
        ("XGB_Cls_Raw vs XGB_Cls_Base36 (75 vs 35 feat)", "XGB_Cls_Raw", "XGB_Cls_Base36"),
        ("ANN_RankMLP_CS vs ANN_ResMLP_CS (IC+LN vs Huber)", "ANN_RankMLP_CS", "ANN_ResMLP_CS"),
        ("XGB_Rank_CS vs Reversal2d", "XGB_Rank_CS", "Reversal2d"),
        ("RF_Raw vs Reversal2d", "RF_Raw", "Reversal2d"),
        ("XGB_Rank_CS vs Ridge_CS", "XGB_Rank_CS", "Ridge_CS"),
        ("CS_Transformer vs GRU_Huber_CS (uncontrolled)", "CS_Transformer", "GRU_Huber_CS"),
        ("CS_Transformer vs LSTM_Huber_CS (uncontrolled)", "CS_Transformer", "LSTM_Huber_CS"),
    ]
    pair_rows = []
    for label, m1, m2 in pair_specs:
        for h in HORIZONS:
            al = pd.concat([ic_series_map[(h, m1)], ic_series_map[(h, m2)]], axis=1, keys=["a", "b"], sort=True).dropna()
            d = (al["a"] - al["b"]).values
            nw_lag = max(int(h) + 2, int(np.floor(4.0 * (len(d) / 100.0) ** (2.0 / 9.0))))
            mu, se, t_nw, p_nw, n_d = newey_west_stats(d, max_lag=nw_lag)
            pair_rows.append({
                "comparison": label, "horizon": h, "model_a": m1, "model_b": m2,
                "ic_a": round(float(al["a"].mean()), 5), "ic_b": round(float(al["b"].mean()), 5),
                "diff_ic": round(mu, 5), "nw_se": round(se, 5),
                "ci95_lo": round(mu - 1.96 * se, 5), "ci95_hi": round(mu + 1.96 * se, 5),
                "nw_t": round(t_nw, 3), "nw_p": round(p_nw, 4), "n_days": n_d,
            })

    # Also add SuperEns_Core3 vs SuperEns_TabTop on 5d & 1d
    for h in [1, 5, 10, 20]:
        rf = p05[(p05["horizon"] == h) & (p05["model"] == "RF_Raw")][["Date", "Ticker", "signal_score"]].rename(columns={"signal_score": "RF"})
        xg = p05[(p05["horizon"] == h) & (p05["model"] == "XGB_Rank_CS")][["Date", "Ticker", "signal_score"]].rename(columns={"signal_score": "XGB"})
        gr = p04[(p04["horizon"] == h) & (p04["model"] == "GRU_Huber_CS")][["Date", "Ticker", "signal_score", "fwd_return"]].rename(columns={"signal_score": "GRU"})
        mm = rf.merge(xg, on=["Date", "Ticker"]).merge(gr, on=["Date", "Ticker"])
        for c in ["RF", "XGB", "GRU"]:
            mm[c + "_rk"] = mm.groupby("Date")[c].rank(pct=True) - 0.5
        mm["TabTop"] = (mm["RF_rk"] + mm["XGB_rk"]) / 2.0
        mm["Core3"] = (mm["RF_rk"] + mm["XGB_rk"] + mm["GRU_rk"]) / 3.0
        s_tt = daily_spearman_series(mm, "TabTop", "fwd_return")
        s_c3 = daily_spearman_series(mm, "Core3", "fwd_return")
        al = pd.concat([s_c3, s_tt], axis=1, keys=["a", "b"], sort=True).dropna()
        d = (al["a"] - al["b"]).values
        nw_lag = max(int(h) + 2, int(np.floor(4.0 * (len(d) / 100.0) ** (2.0 / 9.0))))
        mu, se, t_nw, p_nw, n_d = newey_west_stats(d, max_lag=nw_lag)
        pair_rows.append({
            "comparison": "SuperEns_Core3 vs SuperEns_TabTop (+GRU)", "horizon": h,
            "model_a": "SuperEns_Core3", "model_b": "SuperEns_TabTop",
            "ic_a": round(float(al["a"].mean()), 5), "ic_b": round(float(al["b"].mean()), 5),
            "diff_ic": round(mu, 5), "nw_se": round(se, 5),
            "ci95_lo": round(mu - 1.96 * se, 5), "ci95_hi": round(mu + 1.96 * se, 5),
            "nw_t": round(t_nw, 3), "nw_p": round(p_nw, 4), "n_days": n_d,
        })
    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(OUT_DIR / "v2_paired_tests.csv", index=False)
    logger.info("Saved v2_paired_tests.csv (%d rows)", len(pair_df))

    # ── 3. Formal v2 Regime Analysis (with Wald test & year-confounding check) ─
    reg_cols = ["Date", "Ticker"] + [f"regime_{s}" for s in SPLITS]
    reg_map = stk[reg_cols].copy()
    # Assign causal split-specific regime to each prediction row
    ab_reg = all_base.merge(reg_map, on=["Date", "Ticker"], how="left")
    ab_reg["regime"] = np.nan
    for sp in SPLITS:
        msk = ab_reg["split"] == sp
        ab_reg.loc[msk, "regime"] = ab_reg.loc[msk, f"regime_{sp}"]
    ab_reg["regime"] = ab_reg["regime"].astype("Int64")

    # Regime distribution by split (exposes year confounding quantitatively)
    # Include BOTH stock-level regime AND date-level mkt_regime (consistent with v2_fig7)
    mkt_vol = stk.groupby("Date")["mkt_vol_20d"].first().sort_index()
    date_reg_map = {}
    for sp in SPLITS:
        sp_dates = sorted(ab_reg[(ab_reg["split"] == sp) & (ab_reg["horizon"] == 1)]["Date"].unique())
        min_dt = pd.Timestamp(sp_dates[0])
        hist_v = mkt_vol[mkt_vol.index < min_dt].dropna()
        q33, q67 = float(hist_v.quantile(0.33)), float(hist_v.quantile(0.67))
        for d in sp_dates:
            v = float(mkt_vol.get(pd.Timestamp(d), np.nan))
            if not np.isfinite(v):
                date_reg_map[(sp, pd.Timestamp(d))] = np.nan
            elif v <= q33:
                date_reg_map[(sp, pd.Timestamp(d))] = 0
            elif v <= q67:
                date_reg_map[(sp, pd.Timestamp(d))] = 1
            else:
                date_reg_map[(sp, pd.Timestamp(d))] = 2

    ab_reg["mkt_regime"] = [date_reg_map.get((s, pd.Timestamp(d)), np.nan) for s, d in zip(ab_reg["split"], ab_reg["Date"])]

    ref_reg = ab_reg[(ab_reg["horizon"] == 1) & (ab_reg["model"] == "RF_Raw")].dropna(subset=["regime"])
    conf_rows = []
    for sp in SPLITS:
        sr = ref_reg[ref_reg["split"] == sp]
        dr = sr.drop_duplicates("Date").dropna(subset=["mkt_regime"])
        tot = len(sr)
        conf_rows.append({
            "split": sp,
            "n_rows": tot,
            "n_dates": len(dr),
            "low_pct": round(100.0 * (sr["regime"] == 0).mean(), 1),
            "med_pct": round(100.0 * (sr["regime"] == 1).mean(), 1),
            "high_pct": round(100.0 * (sr["regime"] == 2).mean(), 1),
            "mkt_low_pct": round(100.0 * (dr["mkt_regime"] == 0).mean(), 1),
            "mkt_med_pct": round(100.0 * (dr["mkt_regime"] == 1).mean(), 1),
            "mkt_high_pct": round(100.0 * (dr["mkt_regime"] == 2).mean(), 1),
        })
    pd.DataFrame(conf_rows).to_csv(OUT_DIR / "v2_regime_year_confounding.csv", index=False)

    focus_reg_models = [
        "Reversal2d", "Ridge_CS", "ElasticNet_CS", "RF_Raw", "ExtraTrees_CS",
        "XGB_Rank_CS", "XGB_Huber_CS", "CatBoost_Rank_CS", "CatBoost_Cls_CS",
        "GRU_Huber_CS", "LSTM_Huber_CS", "ANN_ResMLP_CS", "ANN_RankMLP_CS", "TCN_CS", "CS_Transformer",
    ]
    reg_rows = []
    for h in HORIZONS:
        nw_lag = max(int(h) + 2, 7)
        for m in focus_reg_models:
            gm = ab_reg[(ab_reg["horizon"] == h) & (ab_reg["model"] == m)]
            ics_full = daily_spearman_series(gm, "signal_score", "fwd_return")
            d_reg = gm.drop_duplicates("Date").set_index("Date")["mkt_regime"]
            reg_means, reg_vars = [], []
            row = {"horizon": h, "model": m}
            # Track non-contiguous regime date gaps (diagnostic for NW on filtered series)
            all_dt_arr = np.sort(ics_full.index.values)
            for rid, rname in REGIME_NAMES.items():
                idx_r = d_reg[d_reg == rid].index
                sr = ics_full.reindex(idx_r).dropna().sort_index()
                pos = np.searchsorted(all_dt_arr, sr.index.values)
                n_gaps = int(np.sum(np.diff(pos) > 1)) if len(pos) > 1 else 0
                mu, se, t_val, p_val, n_d = newey_west_stats(sr.values, max_lag=nw_lag)
                row[f"ic_{rname}"] = round(mu, 4) if np.isfinite(mu) else np.nan
                row[f"se_{rname}"] = round(se, 4) if np.isfinite(se) else np.nan
                row[f"n_{rname}"] = n_d
                row[f"n_gaps_{rname}"] = n_gaps
                row[f"nw_t_{rname}"] = round(t_val, 2) if np.isfinite(t_val) else np.nan
                if np.isfinite(mu) and np.isfinite(se) and se > 0:
                    reg_means.append(mu)
                    reg_vars.append(se ** 2)
            # Naive Cochran Q (diagnostic only — ignores cross-regime dependence & gaps)
            if len(reg_means) == 3:
                w = np.array([1.0 / v for v in reg_vars])
                mu_bar = np.sum(w * np.array(reg_means)) / np.sum(w)
                q_stat = float(np.sum(w * (np.array(reg_means) - mu_bar) ** 2))
                q_p = float(1.0 - stats.chi2.cdf(q_stat, df=2))
                row["het_Q"] = round(q_stat, 2)
                row["het_p"] = round(q_p, 4)
            else:
                row["het_Q"] = np.nan
                row["het_p"] = np.nan
            # Joint moving-block-bootstrap Wald test (preserves dependence, overlap & calendar gaps)
            bw_stat, bw_p = moving_block_bootstrap_regime_wald(
                ics_full, d_reg, block_len=max(int(h) + 2, 10), n_boot=1000, seed=42 + h
            )
            row["boot_wald_stat"] = round(bw_stat, 2) if np.isfinite(bw_stat) else np.nan
            row["boot_wald_p"] = round(bw_p, 4) if np.isfinite(bw_p) else np.nan
            reg_rows.append(row)

    reg_df = pd.DataFrame(reg_rows)
    reg_df["het_q_60"] = np.round(bh_fdr(reg_df["het_p"].fillna(1.0).values), 4)
    reg_df["boot_wald_q_60"] = np.round(bh_fdr(reg_df["boot_wald_p"].fillna(1.0).values), 4)
    reg_df.to_csv(OUT_DIR / "v2_regime_analysis.csv", index=False)
    n_het = int((reg_df["het_p"] < 0.05).sum())
    n_het_q = int((reg_df["het_q_60"] < 0.05).sum())
    n_bw = int((reg_df["boot_wald_p"] < 0.05).sum())
    n_bw_q = int((reg_df["boot_wald_q_60"] < 0.05).sum())
    logger.info(
        "Saved v2_regime_analysis.csv (%d rows | Q p<0.05: %d/%d, q<0.05: %d/%d | MBB Wald p<0.05: %d/%d, q<0.05: %d/%d)",
        len(reg_df), n_het, len(reg_df), n_het_q, len(reg_df), n_bw, len(reg_df), n_bw_q, len(reg_df),
    )

    # ── 4. Formal v2 Horizon Ranking Concordance (RQ2 / H2, UNROUNDED ICs) ───
    def _kendall_w_tie_corr(piv_sub: pd.DataFrame) -> tuple[float, float, float, int]:
        mat_r = np.vstack([stats.rankdata(-piv_sub[h].values, method="average") for h in HORIZONS])
        m_j, n_i = mat_r.shape
        t_sum = 0.0
        for r in mat_r:
            _, cnts = np.unique(r, return_counts=True)
            t_sum += float(np.sum(cnts ** 3 - cnts))
        s_val = float(np.sum((mat_r.sum(axis=0) - m_j * (n_i + 1) / 2.0) ** 2))
        denom = m_j ** 2 * (n_i ** 3 - n_i) - m_j * t_sum
        w_val = float(12.0 * s_val / denom) if denom > 0 else 0.0
        chi2_val = float(m_j * (n_i - 1) * w_val)
        p_val = float(1.0 - stats.chi2.cdf(chi2_val, df=n_i - 1))
        return w_val, chi2_val, p_val, int(n_i)

    rk_piv = ic_exact_piv.copy()
    W, chi2_w, p_w, n_all_m = _kendall_w_tie_corr(rk_piv)
    rk_ex_coll = rk_piv.drop(index=["XGB_Cls_Base36", "XGB_Cls_Raw"], errors="ignore")
    W_ec, chi2_ec, p_ec, n_ec_m = _kendall_w_tie_corr(rk_ex_coll)
    rk_ml_only = rk_piv.drop(index=["Reversal2d", "Mom20d"], errors="ignore")
    W_ml, chi2_ml, p_ml, n_ml_m = _kendall_w_tie_corr(rk_ml_only)
    h_rows = [
        {"comparison": "ALL_4_HORIZONS_KENDALL_W", "n_models": n_all_m, "stat": round(W, 4), "chi2": round(chi2_w, 2), "p_value": round(p_w, 4)},
        {"comparison": "EX_COLLAPSED_XGB_22_KENDALL_W", "n_models": n_ec_m, "stat": round(W_ec, 4), "chi2": round(chi2_ec, 2), "p_value": round(p_ec, 4)},
        {"comparison": "ML_ONLY_22_KENDALL_W", "n_models": n_ml_m, "stat": round(W_ml, 4), "chi2": round(chi2_ml, 2), "p_value": round(p_ml, 4)},
    ]
    for i, h1 in enumerate(HORIZONS):
        for h2 in HORIZONS[i + 1:]:
            rho, p_rho = stats.spearmanr(rk_piv[h1], rk_piv[h2])
            h_rows.append({"comparison": f"Spearman_{h1}d_vs_{h2}d", "n_models": n_all_m, "stat": round(float(rho), 4), "chi2": np.nan, "p_value": round(float(p_rho), 4)})
    pd.DataFrame(h_rows).to_csv(OUT_DIR / "v2_horizon_ranking.csv", index=False)
    logger.info(
        "Saved v2_horizon_ranking.csv | All24 W=%.4f (p=%.4f) | ExColl22 W=%.4f (p=%.4f) | ML22 W=%.4f (p=%.4f)",
        W, p_w, W_ec, p_ec, W_ml, p_ml,
    )

    # ── 5. Formal v2 Causal Regime-Conditional Routing (RQ3 / H3) — PRIMARY O2O (28 bps) ───
    r1_open, r1_open_pr, r1_close, r1_pr, _ = compute_cashflow_o2o_returns(raw_ohlcv)
    b_o2o_ret, b_c2c_ret = load_nsei_with_muhurat_patch(raw_ohlcv, ROOT / "configs/nsei_muhurat_2020_11_14_patch.json")
    valid_o2o_dates = r1_open.index[r1_open.notna().sum(axis=1) > 0]

    route_pools = [
        ("post_hoc_6", ["RF_Raw", "XGB_Rank_CS", "ElasticNet_CS", "CatBoost_Rank_CS", "GRU_Huber_CS", "ANN_RankMLP_CS"]),
        ("prespec_all_22_ml", sorted(m for m in all_base["model"].unique() if m not in {"Reversal2d", "Mom20d"})),
    ]
    route_rows = []
    for pool_label, route_candidates in route_pools:
        for h in HORIZONS:
            sub_h = ab_reg[(ab_reg["horizon"] == h) & (ab_reg["model"].isin(route_candidates))].copy()
            uniq_d = np.sort(sub_h["Date"].unique())
            w_parts = []
            picks_log = []
            for idx_s in range(1, len(SPLITS)):
                sp = SPLITS[idx_s]
                cur_df = sub_h[sub_h["split"] == sp]
                cur_start = pd.Timestamp(cur_df["Date"].min())
                ts_pos = int(np.searchsorted(uniq_d, np.datetime64(cur_start), side="left"))
                purge_dt = pd.Timestamp(uniq_d[max(ts_pos - h - 1, 0)])
                past_df = sub_h[sub_h["split"].isin(SPLITS[:idx_s]) & (sub_h["Date"] <= purge_dt)]
                best_by_reg = {}
                for rid in [0, 1, 2]:
                    pr = past_df[past_df["mkt_regime"] == rid]
                    if pr["Date"].nunique() < 20:
                        best_by_reg[rid] = "RF_Raw"
                    else:
                        scores = {m: daily_spearman_series(pr[pr["model"] == m], "signal_score", "fwd_return").mean() for m in route_candidates}
                        best_by_reg[rid] = max(scores, key=lambda k: scores[k] if np.isfinite(scores[k]) else -1e9)
                picks_log.append({sp: {REGIME_NAMES[k]: v for k, v in best_by_reg.items()}})
                piv_map = {m: cur_df[cur_df["model"] == m].pivot_table(index="Date", columns="Ticker", values="signal_score").rank(axis=1, pct=True) - 0.5 for m in route_candidates}
                d_reg_sp = cur_df.drop_duplicates("Date").set_index("Date")["mkt_regime"]
                routed_rows = []
                for d in sorted(cur_df["Date"].unique()):
                    rid = d_reg_sp.get(d, 1)
                    mdl = best_by_reg.get(int(rid), "RF_Raw") if pd.notna(rid) else "RF_Raw"
                    routed_rows.append(piv_map[mdl].loc[d])
                w_parts.append(pd.DataFrame(routed_rows, index=sorted(cur_df["Date"].unique())))

            routed_scores = pd.concat(w_parts).sort_index()
            idx_ro = routed_scores.index.intersection(valid_o2o_dates)
            sel_r = topk_weights_tie_fair(routed_scores.reindex(idx_ro), k=5).rolling(20, min_periods=1).mean()
            sel_c2c = topk_weights_tie_fair(routed_scores, k=5).rolling(20, min_periods=1).mean()
            ew_h = r1_open.reindex(idx_ro).mean(axis=1).fillna(0.0)
            net_r, turn_r = simulate_weights(sel_r, r1_open, 28.0, 0.0)
            net_r_c2c, _ = simulate_weights(sel_c2c, r1_close, 28.0, 0.0)
            mu_d, _, nw_t_r, _, _ = newey_west_stats((net_r - ew_h).values)
            cagr_r = float((1 + net_r).prod() ** (TRADING_DAYS / len(net_r)) - 1) * 100
            cagr_r_c2c = float((1 + net_r_c2c).prod() ** (TRADING_DAYS / len(net_r_c2c)) - 1) * 100
            vol_r = float(net_r.std() * np.sqrt(TRADING_DAYS))
            sh_r = float(net_r.mean() * TRADING_DAYS / vol_r)
            sh6_r = float((net_r.mean() * TRADING_DAYS - RF_ANNUAL) / vol_r)
            eq_r = (1 + net_r).cumprod()
            dd_r = float((eq_r / eq_r.cummax() - 1).min()) * 100

            rf_s = sub_h[(sub_h["model"] == "RF_Raw") & (sub_h["split"] != "split_1")].pivot_table(index="Date", columns="Ticker", values="signal_score").reindex(idx_ro)
            w_rf = topk_weights_tie_fair(rf_s, k=5).rolling(20, min_periods=1).mean()
            net_rf, _ = simulate_weights(w_rf, r1_open, 28.0, 0.0)
            cagr_rf = float((1 + net_rf).prod() ** (TRADING_DAYS / len(net_rf)) - 1) * 100
            cagr_ew = float((1 + ew_h).prod() ** (TRADING_DAYS / len(ew_h)) - 1) * 100
            route_rows.append({
                "pool": pool_label, "exec": "O2O_cashflow_TR", "horizon": h, "eval_period": "splits_2_to_6 (2021-2025 H1)", "rt_bps": 28.0,
                "routed_cagr_pct": round(cagr_r, 2), "routed_cagr_c2c_ref_pct": round(cagr_r_c2c, 2),
                "routed_sharpe": round(sh_r, 2), "routed_sharpe_rf6": round(sh6_r, 2), "routed_max_dd_pct": round(dd_r, 2),
                "routed_turn_x_yr": round(0.5 * float(turn_r.mean() * TRADING_DAYS), 1),
                "routed_two_way_turn_x_yr": round(float(turn_r.mean() * TRADING_DAYS), 1),
                "alpha_vs_ew_pct": round(float(mu_d * TRADING_DAYS * 100), 2),
                "alpha_nw_t": round(nw_t_r, 2),
                "global_rf_cagr_pct": round(cagr_rf, 2), "ew_bh_cagr_pct": round(cagr_ew, 2),
                "vs_global_rf_pp": round(cagr_r - cagr_rf, 2), "vs_ew_pp": round(cagr_r - cagr_ew, 2),
                "last_split_picks": str(picks_log[-1]),
            })
    pd.DataFrame(route_rows).to_csv(OUT_DIR / "v2_regime_conditional_routing.csv", index=False)
    logger.info("Saved v2_regime_conditional_routing.csv (%d rows, PRIMARY O2O)", len(route_rows))

    # ── 6. Strategy Audit — PRIMARY O2O (Cash-flow Open + Div) & C2C Ref Separate ─
    # Internal style-factor proxies computed on O2O returns for consistent factor alpha!
    b_ret = b_o2o_ret.reindex(valid_o2o_dates).dropna()
    rev2_piv = stk.pivot_table(index="Date", columns="Ticker", values="return_2d")
    mom20_piv = stk.pivot_table(index="Date", columns="Ticker", values="return_20d")
    vol20_piv = stk.pivot_table(index="Date", columns="Ticker", values="realized_vol_20d")

    def ls_factor(sig_piv: pd.DataFrame) -> pd.Series:
        hi = topk_weights_tie_fair(sig_piv, k=5)
        lo = topk_weights_tie_fair(-sig_piv, k=5)
        w = 0.5 * hi - 0.5 * lo
        return (w * r1_open.reindex(w.index)[w.columns].fillna(0.0)).sum(axis=1)

    fac_rev2 = ls_factor(-rev2_piv)
    fac_mom20 = ls_factor(mom20_piv)
    fac_lowvol = ls_factor(-vol20_piv)

    # Full NB05 strategy pool (tie-fair strategy_grid.csv) + Top5_Tranche_20d subset
    strat_opt_path = ROOT / "artifacts/upgraded_models/strategy_grid.csv"
    sg5 = pd.read_csv(strat_opt_path)
    rt_ref = 28.0 if (sg5["rt_bps"] == 28.0).any() else float(sg5["rt_bps"].iloc[0])
    full_pool_df = sg5[(sg5["rule"] != "LS_Top5Bot5_Tr20") & (sg5["rt_bps"] == rt_ref) & (sg5["cash_pct"] == 0.0)]
    ir_pool = full_pool_df["ir"].dropna().values
    n_full_pool = len(ir_pool)
    ir_var_d = float(np.var(ir_pool / np.sqrt(TRADING_DAYS), ddof=1))

    # Count actual unique strategies across ALL 3 grids and compute true pool IR variance
    top5_pool_df = full_pool_df[full_pool_df["rule"] == "Top5_Tranche_20d"]
    n_t20_pool = len(top5_pool_df)
    cf_path = ROOT / "artifacts/upgraded_models/cross_family_strategy_grid.csv"
    mg_path = ROOT / "artifacts/upgraded_models/mega_ensemble/mega_strategy_grid.csv"
    all_grid_dfs = [sg5] + ([pd.read_csv(cf_path)] if cf_path.is_file() else []) + ([pd.read_csv(mg_path)] if mg_path.is_file() else [])
    s_keys_28: dict[tuple[int, str, str], float] = {}
    s_keys_all = set()
    for gd in all_grid_dfs:
        sub28 = gd[(gd["rt_bps"] == rt_ref) & (gd["cash_pct"] == 0.0)]
        for _, rr in sub28.iterrows():
            key = (int(rr["horizon"]), str(rr["model"]), str(rr["rule"]))
            if key not in s_keys_28 and pd.notna(rr["ir"]):
                s_keys_28[key] = float(rr["ir"])
        for _, rr in gd.iterrows():
            s_keys_all.add((int(rr["horizon"]), str(rr["model"]), str(rr["rule"]), float(rr["rt_bps"]), float(rr["cash_pct"])))
    n_all_grids_28 = len(s_keys_28)
    n_total_grid_configs = len(s_keys_all)
    ir_var_d_all510 = float(np.var(np.array(list(s_keys_28.values()), dtype=float) / np.sqrt(TRADING_DAYS), ddof=1))

    # Unrounded O2O IR pools for Top5_Tranche_20d (consistent with O2O primary evaluation!)
    t20_unr_irs, t20_unr_irs_nw = [], []
    for _, rr in top5_pool_df.iterrows():
        h_r, m_r = int(rr["horizon"]), rr["model"]
        sp_r = p05[(p05["horizon"] == h_r) & (p05["model"] == m_r)].pivot_table(index="Date", columns="Ticker", values="signal_score").sort_index()
        idx_r = sp_r.index.intersection(valid_o2o_dates)
        w_r = topk_weights_tie_fair(sp_r.reindex(idx_r), k=5).rolling(20, min_periods=1).mean()
        net_r, _ = simulate_weights(w_r, r1_open, rt_ref, 0.0)
        ew_r = r1_open.reindex(idx_r).mean(axis=1).fillna(0.0)
        d_r = (net_r - ew_r).dropna()
        if d_r.std() > 0:
            t20_unr_irs.append(float(d_r.mean() / d_r.std()))
            mu_r, se_nw_r, _, _, n_r = newey_west_stats(d_r.values)
            if np.isfinite(se_nw_r) and se_nw_r > 0:
                t20_unr_irs_nw.append(float(mu_r / (se_nw_r * np.sqrt(n_r))))
    ir_var_d_t20 = float(np.var(t20_unr_irs, ddof=1))
    ir_var_d_t20_nw = float(np.var(t20_unr_irs_nw, ddof=1))

    # Unified 96-strategy tie-fair Top5_Tranche_20d O2O pool across ALL 24 base models x 4 horizons (NB04+05+06)
    uni_irs = []
    for (h_u, m_u), g_u in all_base.groupby(["horizon", "model"]):
        sp_u = g_u.pivot_table(index="Date", columns="Ticker", values="signal_score").sort_index()
        idx_u = sp_u.index.intersection(valid_o2o_dates)
        w_u = topk_weights_tie_fair(sp_u.reindex(idx_u), k=5).rolling(20, min_periods=1).mean()
        net_u, _ = simulate_weights(w_u, r1_open, 28.0, 0.0)
        ew_u = r1_open.reindex(idx_u).mean(axis=1).fillna(0.0)
        diff_u = (net_u - ew_u).dropna()
        if diff_u.std() > 0:
            uni_irs.append(float(diff_u.mean() / diff_u.std() * np.sqrt(TRADING_DAYS)))
    uni_irs_arr = np.array(uni_irs, dtype=float)
    n_uni_pool = len(uni_irs_arr)
    ir_var_d_uni = float(np.var(uni_irs_arr / np.sqrt(TRADING_DAYS), ddof=1))
    # Load consistent O2O 510-pool variance if computed by scripts/run_final_o2o_audit.py
    p510_o2o_csv = OUT_DIR / "v3_pool_510_o2o.csv"
    if p510_o2o_csv.is_file():
        _p510_df = pd.read_csv(p510_o2o_csv)
        ir_var_d_all510 = float(np.var(_p510_df["ir_daily"].to_numpy(dtype=float), ddof=1))
        n_all_grids_28 = int(len(_p510_df))
    logger.info(
        "DSR IR pools (28 bps) | full NB05 n=%d std=%.3f | NB05 Top5Tr20 unrounded n=%d std=%.3f (NW std=%.3f) | unified 24x4 n=%d std=%.3f | all-grid 28bps n=%d std=%.3f (total configs=%d)",
        n_full_pool, float(np.sqrt(ir_var_d * TRADING_DAYS)),
        n_t20_pool, float(np.sqrt(ir_var_d_t20 * TRADING_DAYS)), float(np.sqrt(ir_var_d_t20_nw * TRADING_DAYS)),
        n_uni_pool, float(np.sqrt(ir_var_d_uni * TRADING_DAYS)),
        n_all_grids_28, float(np.sqrt(ir_var_d_all510 * TRADING_DAYS)), n_total_grid_configs,
    )
    const_days_map = {(int(r["horizon"]), str(r["model"])): int(r["n_const_days"]) for _, r in ic_df.iterrows()}

    # Vol-targeting scale strictly causal per split
    def get_vt_scale(idx_dates: pd.DatetimeIndex, df_src: pd.DataFrame, h: int, m: str) -> pd.Series:
        sub = df_src[(df_src["horizon"] == h) & (df_src["model"] == m)][["Date", "split"]].drop_duplicates("Date").sort_values("Date")
        q_map = {}
        for sp, g in sub.groupby("split"):
            min_dt = g["Date"].min()
            hv = mkt_vol[mkt_vol.index < min_dt].dropna()
            q_map[sp] = float(hv.quantile(0.75)) if len(hv) > 20 else 0.20
        q_s = pd.Series(sub["split"].map(q_map).values, index=sub["Date"].values).reindex(idx_dates).ffill().bfill()
        mv = mkt_vol.reindex(idx_dates).ffill()
        return pd.Series(np.where(mv > q_s, np.clip(q_s / mv, 0.4, 1.0), 1.0), index=idx_dates)

    # Build key candidates + ensembles for audit table
    def build_score_piv(df_src, h, m):
        return df_src[(df_src["horizon"] == h) & (df_src["model"] == m)].pivot_table(index="Date", columns="Ticker", values="signal_score").sort_index()

    s_core3_5 = (
        build_score_piv(p05, 5, "RF_Raw").rank(axis=1, pct=True)
        + build_score_piv(p05, 5, "XGB_Rank_CS").rank(axis=1, pct=True)
        + build_score_piv(p04, 5, "GRU_Huber_CS").rank(axis=1, pct=True)
    ) / 3.0 - 0.5
    s_tabtop_1 = (
        build_score_piv(p05, 1, "RF_Raw").rank(axis=1, pct=True)
        + build_score_piv(p05, 1, "XGB_Rank_CS").rank(axis=1, pct=True)
    ) / 2.0 - 0.5

    candidates = [
        ("1d_XGB_Rank_CS_Top5Tr20", build_score_piv(p05, 1, "XGB_Rank_CS"), p05, 1, "XGB_Rank_CS", False, 0.0),
        ("1d_SuperEns_TabTop_Top5Tr20", s_tabtop_1, p05, 1, "RF_Raw", False, 0.0),
        ("5d_XGB_Rank_CS_Top5Tr20", build_score_piv(p05, 5, "XGB_Rank_CS"), p05, 5, "XGB_Rank_CS", False, 0.0),
        ("5d_SuperEns_Core3_Top5Tr20", s_core3_5, p05, 5, "RF_Raw", False, 0.0),
        ("10d_RF_Raw_Top5Tr20", build_score_piv(p05, 10, "RF_Raw"), p05, 10, "RF_Raw", False, 0.0),
        ("10d_LSTM_Huber_CS_Top5Tr20", build_score_piv(p04, 10, "LSTM_Huber_CS"), p04, 10, "LSTM_Huber_CS", False, 0.0),
        ("10d_ANN_RankMLP_CS_Top5Tr20", build_score_piv(p06, 10, "ANN_RankMLP_CS"), p06, 10, "ANN_RankMLP_CS", False, 0.0),
        ("20d_RF_Raw_Top5Tr20", build_score_piv(p05, 20, "RF_Raw"), p05, 20, "RF_Raw", False, 0.0),
        ("20d_XGB_Cls_Base36_Top5Tr20", build_score_piv(p05, 20, "XGB_Cls_Base36"), p05, 20, "XGB_Cls_Base36", False, 0.0),
        ("10d_LSTM_Huber_CS_VolTg6", build_score_piv(p04, 10, "LSTM_Huber_CS"), p04, 10, "LSTM_Huber_CS", True, 0.06),
        ("10d_RF_Raw_VolTg6", build_score_piv(p05, 10, "RF_Raw"), p05, 10, "RF_Raw", True, 0.06),
        ("20d_XGB_Cls_Base36_VolTg6", build_score_piv(p05, 20, "XGB_Cls_Base36"), p05, 20, "XGB_Cls_Base36", True, 0.06),
    ]

    # Common date window benchmarks — PRIMARY O2O (1d OOS = 2020-01-01 .. 2025-06-25, 1,358 sessions)
    common_idx = build_score_piv(p05, 1, "RF_Raw").index.intersection(valid_o2o_dates)
    ew_1d = r1_open.reindex(common_idx).mean(axis=1).fillna(0.0)
    ew_1d_pr = r1_open_pr.reindex(common_idx).mean(axis=1).fillna(0.0)
    nsei_1d = b_ret.reindex(common_idx).dropna()
    ew_cagr = float((1 + ew_1d).prod() ** (TRADING_DAYS / len(ew_1d)) - 1) * 100
    ew_pr_cagr = float((1 + ew_1d_pr).prod() ** (TRADING_DAYS / len(ew_1d_pr)) - 1) * 100
    nsei_cagr = float((1 + nsei_1d).prod() ** (TRADING_DAYS / len(nsei_1d)) - 1) * 100
    nsei_vol = float(nsei_1d.std() * np.sqrt(TRADING_DAYS))
    ew_vol = float(ew_1d.std() * np.sqrt(TRADING_DAYS))
    ew_pr_vol = float(ew_1d_pr.std() * np.sqrt(TRADING_DAYS))
    logger.info(
        "O2O Benchmark decomposition (n=%d) | ^NSEI PR=%.2f%% | EW-15 PR=%.2f%% (+%.2f pp price/EW/surv) | EW-15 TR=%.2f%% (+%.2f pp div) | Total gap=+%.2f pp",
        len(common_idx), nsei_cagr, ew_pr_cagr, ew_pr_cagr - nsei_cagr, ew_cagr, ew_cagr - ew_pr_cagr, ew_cagr - nsei_cagr,
    )

    # Benchmark rows (O2O primary: PR, TR, and causal vol-targeted EW-15 TR + 6% cash)
    ew_1d_vt_scale = get_vt_scale(common_idx, p05, 1, "RF_Raw")
    ew_1d_vt_w = pd.DataFrame(1.0 / r1_open.shape[1], index=common_idx, columns=r1_open.columns).mul(ew_1d_vt_scale, axis=0)
    ew_1d_vt6, _ = simulate_weights(ew_1d_vt_w, r1_open, 0.0, 0.06)

    audit_rows = []
    for b_lbl, br, b_cash in [
        ("BENCH_NSEI_Nifty50_PR", nsei_1d, 0.0),
        ("BENCH_EW15_Close_PR", ew_1d_pr, 0.0),
        ("BENCH_EW15_AdjClose_TR", ew_1d, 0.0),
        ("BENCH_EW15_VolTg6_TR", ew_1d_vt6, 6.0),
    ]:
        bc = float((1 + br).prod() ** (TRADING_DAYS / len(br)) - 1) * 100
        bv = float(br.std() * np.sqrt(TRADING_DAYS))
        eq = (1 + br).cumprod()
        bdd = float((eq / eq.cummax() - 1).min()) * 100
        audit_rows.append({
            "strategy": b_lbl, "horizon": 0, "rt_bps": 0.0, "cash_pct": b_cash, "n_days": len(br),
            "cagr_pct": round(bc, 2), "sharpe_rf0": round(float(br.mean() * TRADING_DAYS / bv), 2),
            "sharpe_rf6": round(float((br.mean() * TRADING_DAYS - RF_ANNUAL) / bv), 2),
            "max_dd_pct": round(bdd, 2), "turn_x_yr": 0.0, "two_way_turn_x_yr": 0.0,
            "ew_matched_cagr_pct": round(ew_cagr, 2), "nsei_matched_cagr_pct": round(nsei_cagr, 2),
            "alpha_vs_ew_pct": round(float((br - ew_1d).mean() * TRADING_DAYS * 100), 2),
            "alpha_vs_ew_nw_t": np.nan, "alpha_vs_ew_nw_t_L20": np.nan, "alpha_vs_nsei_pct": round(float((br - nsei_1d).mean() * TRADING_DAYS * 100), 2),
            "cagr_o2o_pct": np.nan, "static_tilt_cagr_pct": np.nan, "dynamic_add_pp": np.nan,
            "style_alpha_ann_pct": np.nan, "style_alpha_nw_t": np.nan, "style_r2": np.nan,
            "psr_vs_ew": np.nan,
            "dsr_full_N24": np.nan, "dsr_full_N124": np.nan, "dsr_full_Npool": np.nan,
            "dsr_t20_N24": np.nan, "dsr_t20_Npool": np.nan, "dsr_t20_N124": np.nan,
            "dsr_uni96_N24": np.nan, "dsr_uni96_N96": np.nan, "dsr_t20_nw_N24": np.nan,
            "dsr_t20_nw_consistent_N24": np.nan, "dsr_full_Nall": np.nan,
            "n_const_days": 0, "tie_days_pct": 0.0, "cagr_first_tie_diff_pp": 0.0,
        })

    for lbl, spiv, src_df, h, ref_m, vt, cash in candidates:
        idx_o = spiv.index.intersection(valid_o2o_dates)
        w_fair_c = topk_weights_tie_fair(spiv, k=5).rolling(20, min_periods=1).mean()
        w_fair = topk_weights_tie_fair(spiv.reindex(idx_o), k=5).rolling(20, min_periods=1).mean()
        sel_first = spiv.reindex(idx_o).rank(axis=1, ascending=False, method="first").le(5).astype(float)
        w_first = sel_first.div(sel_first.sum(axis=1), axis=0).rolling(20, min_periods=1).mean()
        if vt:
            sc_vt = get_vt_scale(w_fair.index, src_df, h, ref_m)
            w_fair = w_fair.mul(sc_vt, axis=0)
            w_first = w_first.mul(sc_vt, axis=0)
            w_fair_c = w_fair_c.mul(get_vt_scale(w_fair_c.index, src_df, h, ref_m), axis=0)

        ew_h = r1_open.reindex(w_fair.index).mean(axis=1).fillna(0.0)
        nsei_h = b_ret.reindex(w_fair.index).fillna(0.0)
        bench_h = simulate_weights(
            pd.DataFrame(1.0 / len(w_fair.columns), index=w_fair.index, columns=w_fair.columns).mul(
                get_vt_scale(w_fair.index, src_df, h, ref_m) if vt else 1.0, axis=0
            ), r1_open, 0.0, cash
        )[0]
        tie_frac = float((spiv.reindex(idx_o).nunique(axis=1) < spiv.shape[1]).mean() * 100.0)

        for rt_bps in [23.0, 28.0, 35.0]:
            # PRIMARY executable O2O cash-flow return series used for EVERY downstream metric!
            net, turn = simulate_weights(w_fair, r1_open, rt_bps, cash)
            net_first, _ = simulate_weights(w_first, r1_open, rt_bps, cash)
            net_c2c_ref, _ = simulate_weights(w_fair_c, r1_close, rt_bps, cash)
            net_gross, _ = simulate_weights(w_fair, r1_open, 0.0, cash)
            avg_w = pd.DataFrame(
                np.tile(w_fair.mean(axis=0).values, (len(w_fair), 1)),
                index=w_fair.index, columns=w_fair.columns,
            )
            net_stat, _ = simulate_weights(avg_w, r1_open, 0.0, cash)

            cagr = float((1 + net).prod() ** (TRADING_DAYS / len(net)) - 1) * 100
            cagr_first = float((1 + net_first).prod() ** (TRADING_DAYS / len(net_first)) - 1) * 100
            cagr_o2o = cagr
            cagr_c2c_ref = float((1 + net_c2c_ref).prod() ** (TRADING_DAYS / len(net_c2c_ref)) - 1) * 100
            cagr_g = float((1 + net_gross).prod() ** (TRADING_DAYS / len(net_gross)) - 1) * 100
            cagr_st = float((1 + net_stat).prod() ** (TRADING_DAYS / len(net_stat)) - 1) * 100

            vol = float(net.std() * np.sqrt(TRADING_DAYS))
            eq = (1 + net).cumprod()
            mdd = float((eq / eq.cummax() - 1).min()) * 100

            diff_ew = (net - bench_h).dropna()
            mu_ex, se_ex_nw, nw_t_ex, _, n_ex = newey_west_stats(diff_ew.values)
            _, _, nw_t_ex_l20, _, _ = newey_west_stats(diff_ew.values, max_lag=20)
            diff_nsei = (net - nsei_h).dropna()
            mu_ns, _, _, _, _ = newey_west_stats(diff_nsei.values)

            # Style-factor proxy regression on excess over 6% rf
            rf_d = RF_ANNUAL / TRADING_DAYS
            X_fac = np.column_stack([
                (nsei_h - rf_d).values,
                (ew_h - nsei_h).values,
                fac_rev2.reindex(net.index).fillna(0.0).values,
                fac_mom20.reindex(net.index).fillna(0.0).values,
                fac_lowvol.reindex(net.index).fillna(0.0).values,
            ])
            fac_res = ols_hac_alpha((net - rf_d).values, X_fac, ["MKT_NSEI", "EW_minus_NSEI", "REV2", "MOM20", "LOWVOL"])

            # PSR vs bench & DSR on excess return IR (full pool, Top5Tr20 subset, unified 24x4, NW-HAC adjusted)
            sr_d = float(net.mean() / net.std())
            sk = float(stats.skew(net.dropna()))
            ku = float(stats.kurtosis(net.dropna(), fisher=False))
            p_ew = psr(sr_d, float(bench_h.mean() / bench_h.std()), len(net), sk, ku)
            ir_d = float(diff_ew.mean() / diff_ew.std()) if diff_ew.std() > 0 else 0.0
            # NW-HAC autocorrelation-adjusted daily IR (t_nw / sqrt(n))
            ir_d_nw = float(mu_ex / (se_ex_nw * np.sqrt(n_ex))) if (np.isfinite(se_ex_nw) and se_ex_nw > 0) else 0.0
            sk_e = float(stats.skew(diff_ew.values))
            ku_e = float(stats.kurtosis(diff_ew.values, fisher=False))
            dsr_full_24 = psr(ir_d, expected_max_sr(24, ir_var_d), len(diff_ew), sk_e, ku_e)
            dsr_full_124 = psr(ir_d, expected_max_sr(124, ir_var_d), len(diff_ew), sk_e, ku_e)
            dsr_full_pool = psr(ir_d, expected_max_sr(n_full_pool, ir_var_d), len(diff_ew), sk_e, ku_e)
            dsr_t20_24 = psr(ir_d, expected_max_sr(24, ir_var_d_t20), len(diff_ew), sk_e, ku_e)
            dsr_t20_pool = psr(ir_d, expected_max_sr(n_t20_pool, ir_var_d_t20), len(diff_ew), sk_e, ku_e)
            dsr_t20_124 = psr(ir_d, expected_max_sr(124, ir_var_d_t20), len(diff_ew), sk_e, ku_e)
            dsr_uni_24 = psr(ir_d, expected_max_sr(24, ir_var_d_uni), len(diff_ew), sk_e, ku_e)
            dsr_uni_96 = psr(ir_d, expected_max_sr(n_uni_pool, ir_var_d_uni), len(diff_ew), sk_e, ku_e)
            dsr_t20_nw_24 = psr(ir_d_nw, expected_max_sr(24, ir_var_d_t20), len(diff_ew), sk_e, ku_e)
            dsr_t20_nw_cons_24 = psr(ir_d_nw, expected_max_sr(24, ir_var_d_t20_nw), len(diff_ew), sk_e, ku_e)
            dsr_full_all = psr(ir_d, expected_max_sr(n_all_grids_28, ir_var_d_all510), len(diff_ew), sk_e, ku_e)
            two_way_ann = float(turn.mean() * TRADING_DAYS)

            audit_rows.append({
                "strategy": lbl, "horizon": h, "rt_bps": rt_bps, "cash_pct": cash * 100.0,
                "n_days": len(net),
                "cagr_pct": round(cagr, 2),
                "sharpe_rf0": round(float(net.mean() * TRADING_DAYS / vol), 2),
                "sharpe_rf6": round(float((net.mean() * TRADING_DAYS - RF_ANNUAL) / vol), 2),
                "max_dd_pct": round(mdd, 2),
                "turn_x_yr": round(0.5 * two_way_ann, 1),
                "two_way_turn_x_yr": round(two_way_ann, 1),
                "ew_matched_cagr_pct": round(float((1 + bench_h).prod() ** (TRADING_DAYS / len(bench_h)) - 1) * 100, 2),
                "nsei_matched_cagr_pct": round(float((1 + nsei_h).prod() ** (TRADING_DAYS / len(nsei_h)) - 1) * 100, 2),
                "alpha_vs_ew_pct": round(float(mu_ex * TRADING_DAYS * 100), 2),
                "alpha_vs_ew_nw_t": round(nw_t_ex, 2),
                "alpha_vs_ew_nw_t_L20": round(nw_t_ex_l20, 2),
                "alpha_vs_nsei_pct": round(float(mu_ns * TRADING_DAYS * 100), 2),
                "cagr_o2o_pct": round(cagr_o2o, 2),
                "cagr_c2c_ref_pct": round(cagr_c2c_ref, 2),
                "static_tilt_cagr_pct": round(cagr_st, 2),
                "dynamic_add_pp": round(cagr_g - cagr_st, 2),
                "style_alpha_ann_pct": fac_res["alpha_ann_pct"],
                "style_alpha_nw_t": fac_res["alpha_nw_t"],
                "style_r2": fac_res["r2"],
                "psr_vs_ew": round(p_ew, 3),
                "dsr_full_N24": round(dsr_full_24, 3),
                "dsr_full_N124": round(dsr_full_124, 3),
                "dsr_full_Npool": round(dsr_full_pool, 3),
                "dsr_t20_N24": round(dsr_t20_24, 3),
                "dsr_t20_Npool": round(dsr_t20_pool, 3),
                "dsr_t20_N124": round(dsr_t20_124, 3),
                "dsr_uni96_N24": round(dsr_uni_24, 3),
                "dsr_uni96_N96": round(dsr_uni_96, 3),
                "dsr_t20_nw_N24": round(dsr_t20_nw_24, 3),
                "dsr_t20_nw_consistent_N24": round(dsr_t20_nw_cons_24, 3),
                "dsr_full_Nall": round(dsr_full_all, 3),
                "n_const_days": const_days_map.get((int(h), str(ref_m)), 0),
                "tie_days_pct": round(tie_frac, 1),
                "cagr_first_tie_diff_pp": round(cagr_first - cagr, 2),
            })

    sa_df = pd.DataFrame(audit_rows)
    sa_df.to_csv(OUT_DIR / "v2_strategy_audit.csv", index=False)
    logger.info("Saved v2_strategy_audit.csv (%d rows)", len(sa_df))

    sa28 = sa_df[(sa_df["rt_bps"] == 28.0) & (sa_df["horizon"] > 0)]
    max_o2o_diff = float((sa28["cagr_o2o_pct"] - sa28["cagr_pct"]).abs().max())

    # ── 7. Statistical Power Analysis (PRIMARY O2O: IID, NW-HAC, MBB) ──
    z_a = stats.norm.ppf(0.975)
    z_b = stats.norm.ppf(0.80)
    n_yrs_oos = len(common_idx) / TRADING_DAYS
    sp_b36 = build_score_piv(p05, 20, "XGB_Cls_Base36")
    idx_b36 = sp_b36.index.intersection(valid_o2o_dates)
    w_b36 = topk_weights_tie_fair(sp_b36.reindex(idx_b36), k=5).rolling(20, min_periods=1).mean()
    diff_b36 = (simulate_weights(w_b36, r1_open, 28.0, 0.0)[0] - r1_open.reindex(idx_b36).mean(axis=1).fillna(0.0)).dropna()
    d_arr = diff_b36.to_numpy(dtype=np.float64)
    n_ref = len(d_arr)
    n_yrs_ref = n_ref / TRADING_DAYS

    # (a) IID benchmark (legacy, ignores serial dependence)
    te_ann = float(diff_b36.std(ddof=1) * np.sqrt(TRADING_DAYS))
    se_alpha_iid_pp = float(te_ann / np.sqrt(n_yrs_ref) * 100.0)
    mde_alpha_iid_pp = float((z_a + z_b) * se_alpha_iid_pp)
    yrs_for_3pp_iid = float(((z_a + z_b) * te_ann / 0.03) ** 2)

    # (b) Newey-West HAC (auto lag & L=20 matching 20-day tranche smoothing window)
    mu_d_ref, se_d_nw_auto, _, _, _ = newey_west_stats(d_arr)
    nw_lag_auto = max(1, int(np.floor(4.0 * (n_ref / 100.0) ** (2.0 / 9.0))))
    _, se_d_nw_l20, _, _, _ = newey_west_stats(d_arr, max_lag=20)
    se_alpha_nw_auto_pp = float(se_d_nw_auto * TRADING_DAYS * 100.0)
    se_alpha_nw_l20_pp = float(se_d_nw_l20 * TRADING_DAYS * 100.0)
    mde_alpha_nw_auto_pp = float((z_a + z_b) * se_alpha_nw_auto_pp)
    mde_alpha_nw_l20_pp = float((z_a + z_b) * se_alpha_nw_l20_pp)
    yrs_for_3pp_nw_auto = float(n_yrs_ref * (mde_alpha_nw_auto_pp / 3.0) ** 2)
    yrs_for_3pp_nw_l20 = float(n_yrs_ref * (mde_alpha_nw_l20_pp / 3.0) ** 2)

    # (c) Moving-block bootstrap (block_len=20 matching tranche window; block_len=40 sensitivity)
    _, se_d_mbb20, ci_lo_d20, ci_hi_d20 = moving_block_bootstrap_mean_se(d_arr, block_len=20, n_boot=2000, seed=42)
    _, se_d_mbb40, _, _ = moving_block_bootstrap_mean_se(d_arr, block_len=40, n_boot=2000, seed=43)
    se_alpha_mbb20_pp = float(se_d_mbb20 * TRADING_DAYS * 100.0)
    se_alpha_mbb40_pp = float(se_d_mbb40 * TRADING_DAYS * 100.0)
    mde_alpha_mbb20_pp = float((z_a + z_b) * se_alpha_mbb20_pp)
    mde_alpha_mbb40_pp = float((z_a + z_b) * se_alpha_mbb40_pp)
    yrs_for_3pp_mbb20 = float(n_yrs_ref * (mde_alpha_mbb20_pp / 3.0) ** 2)
    yrs_for_3pp_mbb40 = float(n_yrs_ref * (mde_alpha_mbb40_pp / 3.0) ** 2)

    # Sample autocorrelations of daily active return series
    acf_lags = {f"lag{k}": round(float(pd.Series(d_arr).autocorr(lag=k)), 4) for k in [1, 5, 10, 20]}

    ic_power = {}
    for h_p in HORIZONS:
        sub_p = ic_df[ic_df["horizon"] == h_p]
        med_se = float(sub_p["nw_se"].median())
        med_lag = int(sub_p["nw_lag"].median())
        ic_power[f"{h_p}d"] = {
            "method": "Newey-West HAC",
            "nw_lag": med_lag,
            "median_nw_se": round(med_se, 5),
            "mde_ic_80pct": round(float((z_a + z_b) * med_se), 5),
        }
    power_out = {
        "n_oos_days": len(common_idx),
        "n_oos_years": round(n_yrs_oos, 2),
        "ref_strategy": "20d_XGB_Cls_Base36_Top5Tr20",
        "ref_strategy_n_days": int(n_ref),
        "ref_strategy_n_years": round(float(n_yrs_ref), 2),
        "ref_strategy_ann_alpha_pp": round(float(mu_d_ref * TRADING_DAYS * 100.0), 2),
        "ref_strategy_te_ann_pct": round(te_ann * 100.0, 2),
        "ref_active_return_acf": acf_lags,
        # Primary serial-dependence-corrected estimates (NW-HAC L=20 & MBB bl=20)
        "primary_method": "Newey-West HAC (L=20) & Moving-Block Bootstrap (bl=20, B=2000)",
        "nw_lag_auto": nw_lag_auto,
        "se_ann_alpha_pp": round(se_alpha_nw_l20_pp, 2),
        "mde_ann_alpha_80pct_pp": round(mde_alpha_nw_l20_pp, 2),
        "years_for_80pct_power_at_3pp_alpha": round(yrs_for_3pp_nw_l20, 1),
        "by_method": {
            "iid_legacy": {
                "se_ann_alpha_pp": round(se_alpha_iid_pp, 2),
                "mde_ann_alpha_80pct_pp": round(mde_alpha_iid_pp, 2),
                "years_for_80pct_power_at_3pp_alpha": round(yrs_for_3pp_iid, 1),
            },
            "newey_west_auto": {
                "nw_lag": nw_lag_auto,
                "se_ann_alpha_pp": round(se_alpha_nw_auto_pp, 2),
                "mde_ann_alpha_80pct_pp": round(mde_alpha_nw_auto_pp, 2),
                "years_for_80pct_power_at_3pp_alpha": round(yrs_for_3pp_nw_auto, 1),
                "se_ratio_vs_iid": round(se_alpha_nw_auto_pp / max(se_alpha_iid_pp, 1e-12), 3),
            },
            "newey_west_L20": {
                "nw_lag": 20,
                "se_ann_alpha_pp": round(se_alpha_nw_l20_pp, 2),
                "mde_ann_alpha_80pct_pp": round(mde_alpha_nw_l20_pp, 2),
                "years_for_80pct_power_at_3pp_alpha": round(yrs_for_3pp_nw_l20, 1),
                "se_ratio_vs_iid": round(se_alpha_nw_l20_pp / max(se_alpha_iid_pp, 1e-12), 3),
            },
            "mbb_bl20": {
                "block_len": 20,
                "n_boot": 2000,
                "seed": 42,
                "se_ann_alpha_pp": round(se_alpha_mbb20_pp, 2),
                "ci95_ann_alpha_pp": [round(ci_lo_d20 * TRADING_DAYS * 100.0, 2), round(ci_hi_d20 * TRADING_DAYS * 100.0, 2)],
                "mde_ann_alpha_80pct_pp": round(mde_alpha_mbb20_pp, 2),
                "years_for_80pct_power_at_3pp_alpha": round(yrs_for_3pp_mbb20, 1),
                "se_ratio_vs_iid": round(se_alpha_mbb20_pp / max(se_alpha_iid_pp, 1e-12), 3),
            },
            "mbb_bl40": {
                "block_len": 40,
                "n_boot": 2000,
                "seed": 43,
                "se_ann_alpha_pp": round(se_alpha_mbb40_pp, 2),
                "mde_ann_alpha_80pct_pp": round(mde_alpha_mbb40_pp, 2),
                "years_for_80pct_power_at_3pp_alpha": round(yrs_for_3pp_mbb40, 1),
                "se_ratio_vs_iid": round(se_alpha_mbb40_pp / max(se_alpha_iid_pp, 1e-12), 3),
            },
        },
        "ic_mde_by_horizon": ic_power,
    }
    with open(OUT_DIR / "v2_power_analysis.json", "w") as f:
        json.dump(power_out, f, indent=2)
    logger.info(
        "Saved v2_power_analysis.json | IID MDE=%.2f (%.1fy) | NW-auto(L=%d) MDE=%.2f (%.1fy) | NW-L20 MDE=%.2f (%.1fy) | MBB20 MDE=%.2f (%.1fy)",
        mde_alpha_iid_pp, yrs_for_3pp_iid, nw_lag_auto, mde_alpha_nw_auto_pp, yrs_for_3pp_nw_auto,
        mde_alpha_nw_l20_pp, yrs_for_3pp_nw_l20, mde_alpha_mbb20_pp, yrs_for_3pp_mbb20,
    )

    # ── 7b. Brokerage, Slippage, Date-Dependent Statutory & Portfolio-Size Sensitivity ──
    with open(ROOT / "configs/costs.yaml", encoding="utf-8") as f:
        costs_cfg = yaml.safe_load(f)
    c_base = costs_cfg["costs"]
    en1_piv_sens = build_score_piv(p05, 1, "Ensemble_CS")
    en1_pos_sens = (en1_piv_sens > 0).astype(float)
    w_en1_sens = en1_pos_sens.div(en1_pos_sens.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    sens_strats = [
        ("1d_Ensemble_CS_EW_Pos", w_en1_sens, 0.0),
        ("1d_XGB_Rank_CS_Top5Tr20", topk_weights_tie_fair(build_score_piv(p05, 1, "XGB_Rank_CS"), 5).rolling(20, min_periods=1).mean(), 0.0),
        ("5d_XGB_Rank_CS_Top5Tr20", topk_weights_tie_fair(build_score_piv(p05, 5, "XGB_Rank_CS"), 5).rolling(20, min_periods=1).mean(), 0.0),
        ("10d_LSTM_Huber_CS_Top5Tr20", topk_weights_tie_fair(build_score_piv(p04, 10, "LSTM_Huber_CS"), 5).rolling(20, min_periods=1).mean(), 0.0),
        ("10d_RF_Raw_Top5Tr20", topk_weights_tie_fair(build_score_piv(p05, 10, "RF_Raw"), 5).rolling(20, min_periods=1).mean(), 0.0),
        ("20d_XGB_Cls_Base36_Top5Tr20", topk_weights_tie_fair(build_score_piv(p05, 20, "XGB_Cls_Base36"), 5).rolling(20, min_periods=1).mean(), 0.0),
    ]
    cs_rows = []
    sizes_inr = costs_cfg.get("sensitivity", {}).get("portfolio_sizes_inr", [100000, 500000, 2500000, 10000000])
    slips = costs_cfg.get("sensitivity", {}).get("slippage_rt_bps", [0, 5, 10, 20])
    brok_modes = costs_cfg.get("sensitivity", {}).get("brokerage_modes", ["zero_delivery", "retail_003pct_cap20"])
    tax_flat = c_base["exchange_charge_pct"] + c_base["ipft_charge_pct"] + c_base["sebi_fee_pct"]
    flat_buy_exact = c_base["stt_buy_pct"] + c_base["stamp_duty_pct"] + tax_flat * (1.0 + c_base["gst_rate"])
    flat_sell_exact = c_base["stt_sell_pct"] + tax_flat * (1.0 + c_base["gst_rate"])
    # Standardized rounded 23 bps statutory RT (11.5 bps per leg for exact parity check)
    std23_buy = 0.00115
    std23_sell = 0.00115

    for s_lbl, w_s, cash_s in sens_strats:
        w_o = w_s.reindex(w_s.index.intersection(valid_o2o_dates))
        hb, hs, hdp = compute_historical_leg_rates(w_o.index, costs_cfg)
        n_d = len(w_o)
        for stat_model, b_arr, s_arr, dp_arr in [
            ("std_rounded_23bps_exDP", np.full(n_d, std23_buy), np.full(n_d, std23_sell), np.zeros(n_d)),
            ("oct2024_flat_plus_DP", np.full(n_d, flat_buy_exact), np.full(n_d, flat_sell_exact), np.full(n_d, float(c_base["dp_charge_incl_gst_inr"]))),
            ("date_dependent_hist_plus_DP", hb, hs, hdp),
        ]:
            for brok_mode in brok_modes:
                for slip_bps in slips:
                    # For DP-free standardized model, only run one nominal size (1Cr) to avoid duplicate rows
                    sz_list = [10000000] if (stat_model == "std_rounded_23bps_exDP" and brok_mode == "zero_delivery") else sizes_inr
                    for cap_inr in sz_list:
                        met = simulate_cost_size_path(
                            w_o, r1_open, b_arr, s_arr, dp_arr,
                            slippage_rt_bps=float(slip_bps), brokerage_mode=brok_mode,
                            init_capital_inr=float(cap_inr),
                            brok_pct=float(c_base["brokerage_standard_pct"]),
                            brok_cap_inr=float(c_base["brokerage_standard_cap_inr"]),
                            gst_rate=float(c_base["gst_rate"]),
                            cash_ann=cash_s,
                        )
                        cs_rows.append({
                            "strategy": s_lbl,
                            "statutory_model": stat_model,
                            "brokerage_mode": brok_mode,
                            "slippage_rt_bps": int(slip_bps),
                            "portfolio_size_inr": int(cap_inr),
                            **met,
                        })
    cs_df = pd.DataFrame(cs_rows)
    cs_df.to_csv(OUT_DIR / "v2_cost_size_sensitivity.csv", index=False)
    logger.info("Saved v2_cost_size_sensitivity.csv (%d rows)", len(cs_df))

    # Also emit reconciled ensemble & base-model inventory CSV directly from source files
    inv_rows = []
    for m in sorted(p04["model"].unique()):
        inv_rows.append({"source": "NB04", "model": m, "role": "base" if m in base_models_04 else "in_notebook_ensemble"})
    for m in sorted(p05["model"].unique()):
        role = "base" if m in base_models_05 else ("constant_baseline" if m == "Naive" else "in_notebook_ensemble")
        inv_rows.append({"source": "NB05", "model": m, "role": role})
    for m in sorted(p06["model"].unique()):
        role = "base" if m in base_models_06 else ("in_notebook_stack" if "Stack" in m else "in_notebook_ensemble")
        inv_rows.append({"source": "NB06", "model": m, "role": role})
    if cf_path.is_file():
        for m in sorted(pd.read_csv(cf_path)["model"].unique()):
            if m.startswith("SuperEns_"):
                inv_rows.append({"source": "cross_family_ensemble.py", "model": m, "role": "cross_family_blend"})
    if mg_path.is_file():
        for m in sorted(pd.read_csv(mg_path)["model"].unique()):
            if m.startswith("Mega_"):
                inv_rows.append({"source": "mega_ensemble_stacking.py", "model": m, "role": "mega_ensemble"})
            elif m.startswith("OOS_"):
                inv_rows.append({"source": "mega_ensemble_stacking.py", "model": m, "role": "causal_oos_stack"})
    inv_df = pd.DataFrame(inv_rows)
    inv_df.to_csv(OUT_DIR / "v2_model_ensemble_inventory.csv", index=False)
    n_comb = int(inv_df["role"].isin(["in_notebook_ensemble", "in_notebook_stack", "cross_family_blend", "mega_ensemble", "causal_oos_stack"]).sum())
    n_stk = int(inv_df["role"].isin(["in_notebook_stack", "causal_oos_stack"]).sum())
    logger.info("Saved v2_model_ensemble_inventory.csv | base=%d, naive=1, combiners=%d (ensembles/blends=%d, stacks=%d)",
                int((inv_df["role"] == "base").sum()), n_comb, n_comb - n_stk, n_stk)

    # Extra dynamic audit metadata so report_generator.py has ZERO hardcoded headline stats
    k04 = set(zip(p04["Date"], p04["Ticker"], p04["horizon"]))
    k05 = set(zip(p05["Date"], p05["Ticker"], p05["horizon"]))
    k06 = set(zip(p06["Date"], p06["Ticker"], p06["horizon"]))
    feat_list = [l.strip() for l in (ROOT / "data/processed/feature_list.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    oos_stk = stk[stk["Date"] >= pd.Timestamp("2020-01-01")]
    oos_nan_mask = oos_stk[feat_list].isna()
    oos_nan_rows_df = oos_stk[oos_nan_mask.any(axis=1)]
    nsei_raw = raw_ohlcv[raw_ohlcv["Ticker"] == "^NSEI"]
    stk_raw = raw_ohlcv[raw_ohlcv["Ticker"] != "^NSEI"]
    nsei_missing_dates = sorted(set(stk_raw["Date"].unique()) - set(nsei_raw["Date"].unique()))
    val_audit_path = ROOT / "data/processed/validation_audit.json"
    val_audits = json.loads(val_audit_path.read_text(encoding="utf-8")) if val_audit_path.is_file() else []
    legacy_ml_path = ROOT / "artifacts/kaggle/tabular_ml_models/results_all_splits.csv"
    legacy_s1_tr = int(pd.read_csv(legacy_ml_path).query("split == 'split_1' and horizon == 1")["train_rows"].iloc[0]) if legacy_ml_path.is_file() else -1
    all_stk_dates_arr = np.sort(np.unique(stk["Date"].values.astype("datetime64[ns]")))
    min_gap_h = {}
    for va in val_audits:
        hh = int(va["horizon"])
        p_max = int(np.searchsorted(all_stk_dates_arr, np.datetime64(pd.Timestamp(va["train_date_max"]), "ns")))
        p_min = int(np.searchsorted(all_stk_dates_arr, np.datetime64(pd.Timestamp(va["test_date_min"]), "ns")))
        gap = p_min - p_max
        min_gap_h[str(hh)] = min(min_gap_h.get(str(hh), gap), gap)

    # 1d Ensemble_CS EW_Pos (O2O, 28 bps RT) & CoreTilt turnover range from NB05 strategy_grid.csv
    en1_piv = build_score_piv(p05, 1, "Ensemble_CS")
    idx_en1 = en1_piv.index.intersection(valid_o2o_dates)
    en1_pos = (en1_piv.reindex(idx_en1) > 0).astype(float)
    w_en1_pos = en1_pos.div(en1_pos.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    en1_net, en1_turn = simulate_weights(w_en1_pos, r1_open, 28.0, 0.0)
    en1_cagr = float((1 + en1_net).prod() ** (TRADING_DAYS / len(en1_net)) - 1) * 100
    en1_vol = float(en1_net.std() * np.sqrt(TRADING_DAYS))
    en1_eq = (1 + en1_net).cumprod()
    en1_dd = float((en1_eq / en1_eq.cummax() - 1).min()) * 100
    en1_ew = r1_open.reindex(w_en1_pos.index).mean(axis=1).fillna(0.0)
    en1_alpha_mu, _, en1_alpha_t, _, _ = newey_west_stats((en1_net - en1_ew).values)

    ct_df = full_pool_df[full_pool_df["rule"] == "CoreTilt_Tr20"]
    ct_turn_col = "turn_x_yr" if "turn_x_yr" in ct_df.columns else "turnover_ann"
    ct_turns = (ct_df[ct_turn_col] * (0.5 if ct_turn_col == "turnover_ann" else 1.0)).dropna()

    # Exact benchmark max drawdowns
    bench_map = {r["strategy"]: r for r in audit_rows if r["horizon"] == 0}
    worst_sens = sens_df.loc[sens_df["delta_ic"].abs().idxmax()]
    xgb1_t20_row = sa28[sa28["strategy"] == "1d_XGB_Rank_CS_Top5Tr20"].iloc[0]

    summary = {
        "nb05_source": str(p05_src.relative_to(ROOT)).replace("\\", "/"),
        "n_total_rows": int(len(ft)),
        "n_stock_rows": int(len(stk)),
        "n_nsei_rows": int(len(bench_ft)),
        "n_dates_total": int(stk["Date"].nunique()),
        "nsei_max_adj_close_diff": float((nsei_raw["Close"] - nsei_raw["Adj Close"]).abs().max()),
        "nsei_missing_dates_count": int(len(nsei_missing_dates)),
        "zero_vol_stock_rows": int((stk_raw["Volume"] == 0).sum()),
        "oos_nan_feature_cells": int(oos_nan_mask.sum().sum()),
        "oos_nan_rows": int(len(oos_nan_rows_df)),
        "oos_nan_dates_count": int(oos_nan_rows_df["Date"].nunique()),
        "oos_nan_date_min": str(oos_nan_rows_df["Date"].min().date()) if len(oos_nan_rows_df) else "",
        "oos_nan_date_max": str(oos_nan_rows_df["Date"].max().date()) if len(oos_nan_rows_df) else "",
        "nb04_key_count": int(len(k04)),
        "nb05_key_count": int(len(k05)),
        "nb06_key_count": int(len(k06)),
        "key_intersection_count": int(len(k04 & k05 & k06)),
        "val_audits_passed": int(sum(1 for va in val_audits if va.get("passed"))),
        "val_audits_total": int(len(val_audits)),
        "min_gap_by_horizon": min_gap_h,
        "legacy_split1_train_rows": legacy_s1_tr,
        "n_base_models": int(all_base["model"].nunique()),
        "n_ic_tests": int(len(ic_df)),
        "ic_pass_nw_p05": int(ic_df["pass_nw_05"].sum()),
        "ic_pass_bh_q05": int(ic_df["pass_bh_05"].sum()),
        "ic_pass_bonf_05": int(ic_df["pass_bonf_05"].sum()),
        "ic_pass_bh_by_h": {str(k): int(v) for k, v in ic_df[ic_df["pass_bh_05"]].groupby("horizon").size().items()},
        "ic_pass_bh_q05_zf": int(ic_df["pass_bh_05_zf"].sum()),
        "ic_pass_bh_zf_by_h": {str(k): int(v) for k, v in ic_df[ic_df["pass_bh_05_zf"]].groupby("horizon").size().items()},
        "ew15_cagr_pct": round(ew_cagr, 2),
        "ew15_pr_cagr_pct": round(ew_pr_cagr, 2),
        "nsei_cagr_pct": round(nsei_cagr, 2),
        "total_ew_vs_nsei_gap_pp": round(ew_cagr - nsei_cagr, 2),
        "dividend_gap_pp": round(ew_cagr - ew_pr_cagr, 2),
        "price_surv_ew_gap_pp": round(ew_pr_cagr - nsei_cagr, 2),
        "ew15_sharpe_rf0": round(float(ew_1d.mean() * TRADING_DAYS / ew_vol), 2),
        "ew15_sharpe_rf6": round(float((ew_1d.mean() * TRADING_DAYS - RF_ANNUAL) / ew_vol), 2),
        "ew15_max_dd_pct": bench_map["BENCH_EW15_AdjClose_TR"]["max_dd_pct"],
        "ew15_pr_sharpe_rf0": round(float(ew_1d_pr.mean() * TRADING_DAYS / ew_pr_vol), 2),
        "ew15_pr_sharpe_rf6": round(float((ew_1d_pr.mean() * TRADING_DAYS - RF_ANNUAL) / ew_pr_vol), 2),
        "ew15_pr_max_dd_pct": bench_map["BENCH_EW15_Close_PR"]["max_dd_pct"],
        "ew15_vt6_cagr_pct": bench_map["BENCH_EW15_VolTg6_TR"]["cagr_pct"],
        "ew15_vt6_sharpe_rf0": bench_map["BENCH_EW15_VolTg6_TR"]["sharpe_rf0"],
        "ew15_vt6_sharpe_rf6": bench_map["BENCH_EW15_VolTg6_TR"]["sharpe_rf6"],
        "ew15_vt6_max_dd_pct": bench_map["BENCH_EW15_VolTg6_TR"]["max_dd_pct"],
        "nsei_sharpe_rf0": round(float(nsei_1d.mean() * TRADING_DAYS / nsei_vol), 2),
        "nsei_sharpe_rf6": round(float((nsei_1d.mean() * TRADING_DAYS - RF_ANNUAL) / nsei_vol), 2),
        "nsei_max_dd_pct": bench_map["BENCH_NSEI_Nifty50_PR"]["max_dd_pct"],
        "ens1d_ewpos_cagr_pct": round(en1_cagr, 2),
        "ens1d_ewpos_sharpe_rf0": round(float(en1_net.mean() * TRADING_DAYS / en1_vol), 2),
        "ens1d_ewpos_sharpe_rf6": round(float((en1_net.mean() * TRADING_DAYS - RF_ANNUAL) / en1_vol), 2),
        "ens1d_ewpos_max_dd_pct": round(en1_dd, 2),
        "ens1d_ewpos_turn_x_yr": round(0.5 * float(en1_turn.mean() * TRADING_DAYS), 1),
        "ens1d_ewpos_alpha_pct": round(float(en1_alpha_mu * TRADING_DAYS * 100), 2),
        "ens1d_ewpos_alpha_nw_t": round(float(en1_alpha_t), 2),
        "xgb1d_top5tr20_cagr_pct": float(xgb1_t20_row["cagr_pct"]),
        "xgb1d_top5tr20_turn_x_yr": float(xgb1_t20_row["turn_x_yr"]),
        "dynamic_add_lo_pp": round(float(sa28["dynamic_add_pp"].min()), 2),
        "dynamic_add_hi_pp": round(float(sa28["dynamic_add_pp"].max()), 2),
        "coretilt_turn_min_x_yr": round(float(ct_turns.min()), 2) if len(ct_turns) else None,
        "coretilt_turn_max_x_yr": round(float(ct_turns.max()), 2) if len(ct_turns) else None,
        "coretilt_turn_med_x_yr": round(float(ct_turns.median()), 2) if len(ct_turns) else None,
        "max_n_gaps_low": int(reg_df["n_gaps_Low"].max()),
        "max_n_gaps_med": int(reg_df["n_gaps_Medium"].max()),
        "max_n_gaps_high": int(reg_df["n_gaps_High"].max()),
        "horizon_kendall_W": round(W, 4),
        "horizon_kendall_chi2": round(chi2_w, 2),
        "horizon_kendall_p": round(p_w, 4),
        "horizon_ex_coll22_kendall_W": round(W_ec, 4),
        "horizon_ex_coll22_kendall_p": round(p_ec, 4),
        "horizon_ml22_kendall_W": round(W_ml, 4),
        "horizon_ml22_kendall_p": round(p_ml, 4),
        "regime_het_p05_count": f"{n_het}/{len(reg_df)}",
        "regime_het_q60_count": f"{n_het_q}/{len(reg_df)}",
        "regime_het_min_q60": round(float(reg_df["het_q_60"].min()), 4),
        "regime_mbb_wald_p05_count": f"{n_bw}/{len(reg_df)}",
        "regime_mbb_wald_q60_count": f"{n_bw_q}/{len(reg_df)}",
        "regime_mbb_wald_min_q60": round(float(reg_df["boot_wald_q_60"].min()), 4),
        "stale_bar_max_abs_delta_ic": round(float(sens_df["delta_ic"].abs().max()), 5),
        "stale_bar_worst_model": str(worst_sens["model"]),
        "stale_bar_worst_horizon": int(worst_sens["horizon"]),
        "max_o2o_diff_pp": round(max_o2o_diff, 2),
        "dsr_full_pool_n": n_full_pool,
        "dsr_ir_std_ann": round(float(np.sqrt(ir_var_d * TRADING_DAYS)), 3),
        "dsr_expected_max_ir_24": round(expected_max_sr(24, ir_var_d) * np.sqrt(TRADING_DAYS), 3),
        "dsr_expected_max_ir_124": round(expected_max_sr(124, ir_var_d) * np.sqrt(TRADING_DAYS), 3),
        "dsr_expected_max_ir_pool": round(expected_max_sr(n_full_pool, ir_var_d) * np.sqrt(TRADING_DAYS), 3),
        "dsr_t20_pool_n": n_t20_pool,
        "dsr_t20_ir_std_ann": round(float(np.sqrt(ir_var_d_t20 * TRADING_DAYS)), 3),
        "dsr_t20_expected_max_ir_24": round(expected_max_sr(24, ir_var_d_t20) * np.sqrt(TRADING_DAYS), 3),
        "dsr_t20_expected_max_ir_pool": round(expected_max_sr(n_t20_pool, ir_var_d_t20) * np.sqrt(TRADING_DAYS), 3),
        "dsr_t20_expected_max_ir_124": round(expected_max_sr(124, ir_var_d_t20) * np.sqrt(TRADING_DAYS), 3),
        "dsr_uni96_pool_n": n_uni_pool,
        "dsr_uni96_ir_std_ann": round(float(np.sqrt(ir_var_d_uni * TRADING_DAYS)), 3),
        "dsr_uni96_expected_max_ir_24": round(expected_max_sr(24, ir_var_d_uni) * np.sqrt(TRADING_DAYS), 3),
        "dsr_uni96_expected_max_ir_96": round(expected_max_sr(n_uni_pool, ir_var_d_uni) * np.sqrt(TRADING_DAYS), 3),
        "max_dsr_full_N24": round(float(sa28["dsr_full_N24"].max()), 3),
        "max_dsr_full_N124": round(float(sa28["dsr_full_N124"].max()), 3),
        "max_dsr_full_Npool": round(float(sa28["dsr_full_Npool"].max()), 3),
        "max_dsr_t20_N24": round(float(sa28["dsr_t20_N24"].max()), 3),
        "max_dsr_t20_Npool": round(float(sa28["dsr_t20_Npool"].max()), 3),
        "max_dsr_t20_N124": round(float(sa28["dsr_t20_N124"].max()), 3),
        "max_dsr_uni96_N24": round(float(sa28["dsr_uni96_N24"].max()), 3),
        "max_dsr_uni96_N96": round(float(sa28["dsr_uni96_N96"].max()), 3),
        "max_dsr_t20_nw_N24": round(float(sa28["dsr_t20_nw_N24"].max()), 3),
        "max_dsr_t20_nw_consistent_N24": round(float(sa28["dsr_t20_nw_consistent_N24"].max()), 3),
        "dsr_t20_nw_ir_std_ann": round(float(np.sqrt(ir_var_d_t20_nw * TRADING_DAYS)), 3),
        "dsr_all510_ir_std_ann": round(float(np.sqrt(ir_var_d_all510 * TRADING_DAYS)), 3),
        "dsr_all510_expected_max_ir": round(expected_max_sr(n_all_grids_28, ir_var_d_all510) * np.sqrt(TRADING_DAYS), 3),
        "n_all_grids_28bps": n_all_grids_28,
        "n_total_grid_configs": n_total_grid_configs,
        "max_dsr_full_Nall": round(float(sa28["dsr_full_Nall"].max()), 3),
        "n_derived_combiners": n_comb,
        "n_derived_ensembles_blends": n_comb - n_stk,
        "n_derived_stacks": n_stk,
        "power_iid_mde_pp": round(mde_alpha_iid_pp, 2),
        "power_nw_auto_mde_pp": round(mde_alpha_nw_auto_pp, 2),
        "power_nw_L20_mde_pp": round(mde_alpha_nw_l20_pp, 2),
        "power_mbb20_mde_pp": round(mde_alpha_mbb20_pp, 2),
        "power_nw_L20_yrs_3pp": round(yrs_for_3pp_nw_l20, 1),
        "power_mbb20_yrs_3pp": round(yrs_for_3pp_mbb20, 1),
    }
    with open(OUT_DIR / "v2_audit_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    logger.info("Summary: %s", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
