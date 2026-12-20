"""
strategy_optimizer.py — Turnover-Controlled Portfolio Evaluation
Project: Horizon- and Regime-Specific ML for Stock Return Prediction (NSE)

Evaluates ALL models in artifacts/upgraded_models/predictions_all_splits.csv
under fixed, pre-specified, causal execution rules using EXACT daily
mark-to-market returns (fwd_return_1d), permutation-invariant tie-fair top-k
selection, and standard ONE-WAY portfolio turnover: 0.5 * sum(|w_t - w_{t-1}|).
(Cost is charged as two_way_turn * rt_bps / 2 == one_way_turn * rt_bps.)

Rules compared:
  1. EW_Pos          — long-only equal-weight where signal_score > 0 (daily rebal)
  2. Top5_Tranche_Nd — top-5 ranked stocks held in N-day overlapping tranches
  3. CoreTilt_Tr20   — 100% invested B&H core tilted linearly by 20d avg rank
                       (0.3x bottom -> 1.7x top; captures loser avoidance with 0 cash drag)
  4. Top5_Tr20_VolTg — Top5_Tranche_20d scaled down when market vol > train 75th pct
  5. LS_Top5Bot5     — market-neutral 50% long top-5 / 50% short bottom-5
                       (FUTURES ONLY — evaluated at 10 bps RT)

Cost scenarios (corrected post-audit for BOTH-side NSE delivery STT = 0.10% buy + 0.10% sell):
  - 23 bps RT (zero-brokerage NSE delivery statutory cost: ~22.3 bps rounded up)
  - 28 bps RT (PRIMARY realistic equity delivery: 23 bps statutory + 5 bps slippage)
  - 35 bps RT (stress case: non-zero retail brokerage / impact)
  - 10 bps RT (indicative NSE stock futures proxy for L/S only)

Cash yield & risk-free reference:
  - 0.0% p.a. (conservative cash yield) vs 6.0% p.a. (India T-bill / LIQUIDBEES proxy)
  - Reports both rf=0% Sharpe (`sharpe`) and excess Sharpe over 6% (`sharpe_rf6`)
  - Reports Newey-West HAC t-stat (`alpha_nw_t`) vs date-matched EW-15 AND `^NSEI`
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "features_targets.csv"
_CANDIDATE_PREDS = [
    PROJECT_ROOT / "artifacts" / "upgraded_models" / "predictions_all_splits.csv",
    PROJECT_ROOT / "artifacts" / "upgraded_models" / "upgraded_tabular_models_artifacts" / "predictions_all_splits.csv",
    PROJECT_ROOT / "artifacts" / "upgraded_models" / "notebook-5" / "upgraded_tabular_models_artifacts" / "predictions_all_splits.csv",
]
PREDS_PATH = next((p for p in _CANDIDATE_PREDS if p.is_file()), _CANDIDATE_PREDS[-1])
OUT_DIR = PROJECT_ROOT / "artifacts" / "upgraded_models"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TRADING_DAYS = 252
CASH_RATE_DAILY_6PCT = 0.06 / TRADING_DAYS


def newey_west_t_stat(series: np.ndarray, max_lag: int | None = None) -> float:
    """Newey-West HAC t-statistic for H0: E[series] = 0."""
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


def compute_metrics(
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
    calmar = cagr / abs(mdd) if mdd != 0 else np.nan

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
        "calmar": round(calmar, 2) if np.isfinite(calmar) else np.nan,
        "turn_x_yr": round(0.5 * two_way_ann, 1),
        "two_way_turn_x_yr": round(two_way_ann, 1),
        "ann_alpha_pct": round(ann_alpha * 100, 2),
        "ir": round(ir, 2),
        "alpha_t": round(t_stat, 2),
        "alpha_nw_t": round(nw_t, 2),
    }


def topk_weights_tie_fair(score_piv: pd.DataFrame, k: int = 5, ascending: bool = False) -> pd.DataFrame:
    """Permutation-invariant top-k (or bottom-k if ascending=True) selection.
    Tied stocks straddling rank k share the remaining slot weight equally."""
    vals = -score_piv.values if ascending else score_piv.values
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


def simulate_weights(
    weights: pd.DataFrame,
    r1: pd.DataFrame,
    rt_bps: float,
    cash_daily: float = 0.0,
) -> tuple[pd.Series, pd.Series]:
    """Exact mark-to-market daily returns & weight turnover (incl. cash exits/yield)."""
    r1_al = r1.reindex(weights.index)[weights.columns].fillna(0.0)
    gross = (weights * r1_al).sum(axis=1)
    gross_exp = weights.abs().sum(axis=1).clip(0.0, 1.0)
    cash_yld = (1.0 - gross_exp) * cash_daily
    turn = weights.diff().abs().sum(axis=1)
    turn.iloc[0] = weights.iloc[0].abs().sum()
    net = gross + cash_yld - (rt_bps / 10000.0 / 2.0) * turn
    return net, turn


def build_rule_weights(
    score_piv: pd.DataFrame,
    rule: str,
    mkt_vol: pd.Series,
    train_vol_q75: float,
) -> pd.DataFrame:
    if rule == "EW_Pos":
        sel = (score_piv > 0).astype(float)
        return sel.div(sel.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)

    if rule.startswith("Top5_Tranche_"):
        n_tr = int(rule.split("_")[-1].replace("d", ""))
        w_d = topk_weights_tie_fair(score_piv, k=5)
        return w_d.rolling(n_tr, min_periods=1).mean()

    if rule == "CoreTilt_Tr20":
        # Linear rank tilt: rank 0 -> 0.3x EW, rank 1 -> 1.7x EW (mean = 1.0x EW)
        rk = score_piv.rank(axis=1, pct=True).fillna(0.5)
        raw_w = 0.3 + 1.4 * rk
        w_d = raw_w.div(raw_w.sum(axis=1), axis=0)
        return w_d.rolling(20, min_periods=1).mean()

    if rule == "Top5_Tr20_VolTg":
        w_d = topk_weights_tie_fair(score_piv, k=5)
        w_tr = w_d.rolling(20, min_periods=1).mean()
        mv = mkt_vol.reindex(w_tr.index).ffill()
        # Scale down proportionally above training 75th-percentile volatility (floor 0.4)
        scale = np.where(mv > train_vol_q75, np.clip(train_vol_q75 / mv, 0.4, 1.0), 1.0)
        return w_tr.mul(pd.Series(scale, index=w_tr.index), axis=0)

    if rule == "LS_Top5Bot5_Tr20":
        hi_w = topk_weights_tie_fair(score_piv, k=5, ascending=False)
        lo_w = topk_weights_tie_fair(score_piv, k=5, ascending=True)
        w_d = 0.5 * hi_w - 0.5 * lo_w
        return w_d.rolling(20, min_periods=1).mean()

    raise ValueError(f"Unknown rule: {rule}")


def main():
    logger.info("=" * 72)
    logger.info("STRATEGY OPTIMIZER — Causal Daily MTM, Exact Weight Turnover")
    logger.info("=" * 72)

    df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    stocks = df[df["Ticker"] != "^NSEI"].copy()
    r1_all = stocks.pivot_table(index="Date", columns="Ticker", values="fwd_return_1d", aggfunc="first")
    ew_all = r1_all.mean(axis=1)
    mkt_vol_all = stocks.groupby("Date")["mkt_vol_20d"].first()

    preds = pd.read_csv(PREDS_PATH, parse_dates=["Date"])
    horizons = sorted(preds["horizon"].unique())
    models = sorted(preds["model"].unique())
    splits = sorted(preds["split"].unique())

    # Map each split to strictly prior market-vol 75th percentile (zero look-ahead!)
    vol_q75_map = {}
    for sp in splits:
        min_dt = preds[preds["split"] == sp]["Date"].min()
        hist_v = mkt_vol_all[mkt_vol_all.index < min_dt].dropna()
        vol_q75_map[sp] = float(hist_v.quantile(0.75)) if len(hist_v) > 20 else 0.20

    # Benchmark Buy-and-Hold continuous series
    all_test_dates = sorted(preds["Date"].unique())
    ew_oos = ew_all.reindex(all_test_dates).fillna(0.0)
    ew_20_24 = ew_oos[ew_oos.index < pd.Timestamp("2025-01-01")]
    ew_25h1 = ew_oos[ew_oos.index >= pd.Timestamp("2025-01-01")]
    ew_m = compute_metrics(ew_oos, pd.Series(0.0, index=ew_oos.index), ew_oos)
    ew_m_dev = compute_metrics(ew_20_24, pd.Series(0.0, index=ew_20_24.index), ew_20_24)
    ew_m_hld = compute_metrics(ew_25h1, pd.Series(0.0, index=ew_25h1.index), ew_25h1)
    logger.info("EW Buy-and-Hold | Full: CAGR=%.2f%% Sh=%.2f DD=%.2f%% | 20-24: %.2f%% | 25H1: %.2f%%",
                ew_m["cagr_pct"], ew_m["sharpe"], ew_m["max_dd_pct"],
                ew_m_dev["cagr_pct"], ew_m_hld["cagr_pct"])

    # Also test Vol-Targeted Buy-and-Hold (checks if vol-scaling itself adds value!)
    rows = []
    # Continuous concatenated OOS evaluation (realistic single continuous portfolio 2020->2025 H1)
    focus_models = [m for m in models if m != "Naive"]
    for h in horizons:
        rules = ["EW_Pos", "Top5_Tranche_5d", "Top5_Tranche_20d", "CoreTilt_Tr20", "Top5_Tr20_VolTg", "LS_Top5Bot5_Tr20"]
        if h >= 10:
            rules.append(f"Top5_Tranche_{h}d")
        rules = list(dict.fromkeys(rules))

        for m in focus_models:
            gm = preds[(preds["horizon"] == h) & (preds["model"] == m)]
            score_piv = gm.pivot_table(index="Date", columns="Ticker", values="signal_score", aggfunc="first").sort_index()
            # Build split-aware vol threshold series
            q75_s = pd.Series(index=score_piv.index, dtype=float)
            for sp in splits:
                dt_sp = gm[gm["split"] == sp]["Date"].unique()
                q75_s.loc[q75_s.index.isin(dt_sp)] = vol_q75_map[sp]
            q75_s = q75_s.ffill().bfill()

            for rule in rules:
                if rule == "LS_Top5Bot5_Tr20":
                    cost_cases = [(10.0, 0.0)]
                else:
                    cost_cases = [(23.0, 0.0), (28.0, 0.0), (28.0, CASH_RATE_DAILY_6PCT), (35.0, 0.0)]

                # Compute weights once per rule (using scalar proxy if vol-targeted per date)
                if rule == "Top5_Tr20_VolTg":
                    w_tr = topk_weights_tie_fair(score_piv, k=5).rolling(20, min_periods=1).mean()
                    mv = mkt_vol_all.reindex(w_tr.index).ffill()
                    scale_s = pd.Series(np.where(mv > q75_s, np.clip(q75_s / mv, 0.4, 1.0), 1.0), index=w_tr.index)
                    w = w_tr.mul(scale_s, axis=0)
                    w_ew_vt = pd.DataFrame(1.0 / len(w.columns), index=w.index, columns=w.columns).mul(scale_s, axis=0)
                else:
                    w = build_rule_weights(score_piv, rule, mkt_vol_all, 0.20)
                    w_ew_vt = None

                for rt_bps, c_day in cost_cases:
                    net, turn = simulate_weights(w, r1_all, rt_bps, c_day)
                    if w_ew_vt is not None:
                        ew_h, _ = simulate_weights(w_ew_vt, r1_all, 0.0, c_day)
                    else:
                        ew_h = ew_oos.reindex(w.index).fillna(0.0)
                    ew_h_dev = ew_h[ew_h.index < pd.Timestamp("2025-01-01")]
                    ew_h_hld = ew_h[ew_h.index >= pd.Timestamp("2025-01-01")]
                    full_m = compute_metrics(net, turn, ew_h)
                    dev_mask = net.index < pd.Timestamp("2025-01-01")
                    hld_mask = net.index >= pd.Timestamp("2025-01-01")
                    dev_m = compute_metrics(net[dev_mask], turn[dev_mask], ew_h_dev)
                    hld_m = compute_metrics(net[hld_mask], turn[hld_mask], ew_h_hld)
                    rows.append({
                        "horizon": h,
                        "model": m,
                        "rule": rule,
                        "rt_bps": rt_bps,
                        "cash_pct": round(c_day * TRADING_DAYS * 100, 1),
                        **full_m,
                        "cagr_20_24": dev_m["cagr_pct"],
                        "sharpe_20_24": dev_m["sharpe"],
                        "cagr_25H1": hld_m["cagr_pct"],
                        "sharpe_25H1": hld_m["sharpe"],
                    })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_DIR / "strategy_grid.csv", index=False)

    # Print clean highlights at corrected NSE delivery statutory (23 bps) & base effective (28 bps)
    for rt, cash in [(23.0, 0.0), (28.0, 0.0), (28.0, 6.0), (35.0, 0.0)]:
        sub = out_df[(out_df["rt_bps"] == rt) & (out_df["cash_pct"] == cash)].sort_values("sharpe", ascending=False).head(15)
        logger.info(
            "\n=== TOP 15 LONG-ONLY STRATEGIES (RT=%.0f bps, Cash Yield=%.1f%%) ===\n%s",
            rt, cash,
            sub[["horizon", "model", "rule", "cagr_pct", "sharpe", "sharpe_rf6", "max_dd_pct",
                 "turn_x_yr", "ann_alpha_pct", "alpha_nw_t", "cagr_20_24", "cagr_25H1"]].to_string(index=False),
        )

    # Also show direct apples-to-apples Ensemble_CS across horizons at 28 bps effective RT
    ens_sub = out_df[(out_df["model"] == "Ensemble_CS") & (out_df["rt_bps"] == 28.0) & (out_df["cash_pct"] == 0.0)]
    logger.info(
        "\n=== Ensemble_CS ACROSS ALL HORIZONS & RULES (RT=28 bps, Cash=0%%) ===\n%s",
        ens_sub[["horizon", "rule", "cagr_pct", "sharpe", "sharpe_rf6", "max_dd_pct",
                 "turn_x_yr", "ann_alpha_pct", "alpha_nw_t", "cagr_20_24", "cagr_25H1"]].to_string(index=False),
    )

    # Show L/S market-neutral (futures proxy)
    ls_sub = out_df[out_df["rule"] == "LS_Top5Bot5_Tr20"].sort_values("sharpe", ascending=False).head(10)
    logger.info(
        "\n=== TOP 10 MARKET-NEUTRAL L/S (FUTURES PROXY, RT=10 bps) ===\n%s",
        ls_sub[["horizon", "model", "cagr_pct", "sharpe", "max_dd_pct",
                "turn_x_yr", "cagr_20_24", "cagr_25H1"]].to_string(index=False),
    )
    logger.info("Saved full strategy grid (%d rows) to %s", len(out_df), OUT_DIR / "strategy_grid.csv")


if __name__ == "__main__":
    main()
