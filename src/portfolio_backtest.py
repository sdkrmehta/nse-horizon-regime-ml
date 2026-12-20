"""
portfolio_backtest.py — Trading Strategy & Backtest Evaluation
Project: Horizon- and Regime-Specific ML for Stock Return Prediction
Market: Indian Equity (NSE) exclusively

Strategy (Long-Only, Equal-Weight):
  - Signal = y_pred from ML/LSTM model
  - If y_pred == 1 (predict UP) for a stock on day t → go long that stock
  - If y_pred == 0 → stay in cash for that stock
  - Equal weight across all "buy" positions on each day
  - Cash earns 0 (no risk-free rate assumption — conservative)

Transaction Costs (loaded dynamically from configs/costs.yaml):
  - Statutory round-trip cost: 23 bps (0.23%, both-side 0.10% STT + fees + GST)
  - Slippage: 5 bps (0.05%) → 28 bps effective RT
  - Applied on TURNOVER only: cost = sum(|w_t - w_{t-1}|) * half_RT == one_way * RT
  - Note: prev_weights resets to 0 at the start of each walk-forward split (mild
    conservative entry cost at annual boundaries); continuous stitched net curve
    metrics are also computed and reported separately.

For 5-day horizon:
  - Causal non-overlapping windows: rebalance every 5 trading days
  - Signal = y_pred available ON rebal_date only (no look-ahead mode)
  - Drops trailing all-NaN target windows and incomplete (<5 day) stub windows
  - Return = 5-day cumulative return for held stocks (annualized with 252/5)
  - Two-way weight turnover: sum(|w_t - w_{t-1}|); one-way = 0.5 * two-way.
    Cost = two_way_turnover * (rt_cost + slippage) / 2 == one_way_turnover * (rt_cost + slippage).

Metrics computed per model × split × horizon:
  - Cumulative return
  - Annualised return (CAGR)
  - Annualised Sharpe ratio (daily returns, no risk-free rate)
  - Maximum drawdown
  - Calmar ratio (CAGR / |MaxDD|)
  - Annualised turnover
  - Net metrics (after transaction costs)
  - Per-regime breakdown

HARD CONSTRAINT: Trading signals use only data available at trade time.
  All signals come from pre-computed predictions (tabular ML and LSTM sequence models).
  No look-ahead used here.

Usage:
    python src/portfolio_backtest.py
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# ────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH  = PROJECT_ROOT / "configs" / "experiment.yaml"
COSTS_PATH   = PROJECT_ROOT / "configs" / "costs.yaml"
RESULTS_DIR  = PROJECT_ROOT / "results" / "tables"
PRED5_PATH   = PROJECT_ROOT / "artifacts" / "kaggle" / "tabular_ml_models" / "predictions_all_splits.csv"
PRED6_PATH   = PROJECT_ROOT / "artifacts" / "kaggle" / "lstm_sequence_models" / "lstm_predictions_all_splits.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ────────────────────────────────────────────────────────────
# Load configs
# ────────────────────────────────────────────────────────────
def load_configs():
    with open(CONFIG_PATH) as f:
        exp_cfg = yaml.safe_load(f)
    with open(COSTS_PATH) as f:
        cost_cfg = yaml.safe_load(f)
    return exp_cfg, cost_cfg


# ────────────────────────────────────────────────────────────
# Portfolio Metrics
# ────────────────────────────────────────────────────────────
TRADING_DAYS_PER_YEAR = 252

def compute_portfolio_metrics(
    period_returns: pd.Series,
    label: str = "",
    periods_per_year: float = TRADING_DAYS_PER_YEAR,
    rf_annual: float = 0.06,
) -> dict:
    """
    Compute trading performance metrics from a series of periodic portfolio returns.

    Parameters
    ----------
    period_returns : pd.Series
        Gross or net returns per rebalancing period (as fractions, e.g. 0.01 = 1%).
    label : str
        Optional prefix for result keys.
    periods_per_year : float
        Number of rebalancing periods per trading year (252 for 1d, 252/5 for 5d).
    rf_annual : float
        Annualized risk-free rate for excess Sharpe reporting (default: 6.0%).
    """
    r = period_returns.dropna()
    if len(r) == 0:
        return {}

    cum_ret      = (1 + r).prod() - 1
    n_periods    = len(r)
    n_years      = n_periods / periods_per_year
    cagr         = (1 + cum_ret) ** (1 / max(n_years, 1 / periods_per_year)) - 1
    vol          = r.std() * np.sqrt(periods_per_year)
    sharpe       = (r.mean() * periods_per_year) / vol if vol > 0 else 0.0
    sharpe_rf6   = (r.mean() * periods_per_year - rf_annual) / vol if vol > 0 else 0.0

    # Maximum drawdown on actual compounded equity curve
    cum_curve = (1 + r).cumprod()
    peak      = cum_curve.cummax()
    dd        = (cum_curve - peak) / peak
    max_dd    = dd.min()

    calmar = cagr / abs(max_dd) if max_dd != 0 else np.nan

    prefix = f"{label}_" if label else ""
    return {
        f"{prefix}cum_return":   round(cum_ret,    4),
        f"{prefix}cagr":         round(cagr,       4),
        f"{prefix}sharpe":       round(sharpe,     4),
        f"{prefix}sharpe_rf6":   round(sharpe_rf6, 4),
        f"{prefix}max_dd":       round(max_dd,     4),
        f"{prefix}calmar":       round(calmar,     4) if not np.isnan(calmar) else None,
        f"{prefix}volatility":   round(vol,        4),
        f"{prefix}n_days":       n_periods,
        f"{prefix}n_years":      round(n_years,    3),
    }


# ────────────────────────────────────────────────────────────
# 1-Day Horizon Backtest
# ────────────────────────────────────────────────────────────
def backtest_1d(
    preds: pd.DataFrame,
    half_rt_cost: float,
) -> tuple[dict, pd.Series, pd.Series]:
    """
    Run daily-rebalancing backtest for the 1-day horizon using exact
    portfolio weight turnover: sum(|w_t - w_{t-1}|) * half_rt_cost.
    """
    signal_pivot = preds.pivot_table(
        index="Date", columns="Ticker", values="y_pred", aggfunc="first"
    ).fillna(0)

    return_pivot = preds.pivot_table(
        index="Date", columns="Ticker", values="fwd_return_1d", aggfunc="first"
    )

    dates = signal_pivot.index.sort_values()
    gross_rets, net_rets, turnovers, valid_dates = [], [], [], []
    prev_weights = pd.Series(0.0, index=signal_pivot.columns)

    for date in dates:
        # Skip trailing dates where all forward 1-day returns are NaN (prevents phantom 0% day)
        if date not in return_pivot.index or return_pivot.loc[date].notna().sum() == 0:
            continue
        signals  = signal_pivot.loc[date].astype(float)
        n_long   = signals.sum()
        fwd_rets = return_pivot.loc[date]

        if n_long > 0:
            weights   = signals / n_long
            gross_ret = float((weights * fwd_rets.fillna(0)).sum())
        else:
            weights   = pd.Series(0.0, index=signal_pivot.columns)
            gross_ret = 0.0

        # Two-way weight turnover: sum(|w_t - w_{t-1}|); charges exits to cash properly.
        # Cost = half_rt_cost * two_way_turnover == full_rt_cost * one_way_turnover.
        turnover = float((weights - prev_weights).abs().sum())
        cost     = half_rt_cost * turnover
        net_ret  = gross_ret - cost

        gross_rets.append(gross_ret)
        net_rets.append(net_ret)
        turnovers.append(turnover)
        valid_dates.append(date)
        prev_weights = weights

    gross_daily = pd.Series(gross_rets, index=valid_dates, name="gross")
    net_daily   = pd.Series(net_rets,   index=valid_dates, name="net")

    gross_m = compute_portfolio_metrics(gross_daily, "gross", TRADING_DAYS_PER_YEAR)
    net_m   = compute_portfolio_metrics(net_daily,   "net",   TRADING_DAYS_PER_YEAR)
    metrics = {**gross_m, **net_m}
    two_way_ann = float(np.mean(turnovers)) * TRADING_DAYS_PER_YEAR
    metrics["annual_turnover_two_way"] = round(two_way_ann, 2)
    metrics["annual_turnover_one_way"] = round(0.5 * two_way_ann, 2)
    metrics["annual_turnover"] = metrics["annual_turnover_one_way"]

    return metrics, gross_daily, net_daily


# ────────────────────────────────────────────────────────────
# 5-Day Horizon Backtest (Causal day-0 signal, true 5-day compounding)
# ────────────────────────────────────────────────────────────
def backtest_5d(
    preds: pd.DataFrame,
    half_rt_cost: float,
) -> tuple[dict, pd.Series, pd.Series]:
    """
    Causal non-overlapping 5-day rebalancing backtest.

    On each rebalancing date (window[0], every 5 trading days):
      - Signal = y_pred available ON rebal_date ONLY (no look-ahead mode)
      - Held position earns the actual 5-day fwd_return_5d for held stocks
      - Transaction cost applied on exact portfolio weight turnover
      - Metrics annualized with periods_per_year = 252 / 5 (no r/5 distortion)
    """
    dates = sorted(preds["Date"].unique())
    windows = [dates[i:i+5] for i in range(0, len(dates), 5)]
    all_tickers = sorted(preds["Ticker"].unique())
    periods_per_year = TRADING_DAYS_PER_YEAR / 5.0

    gross_rets, net_rets, turnovers, window_dates = [], [], [], []
    prev_weights = pd.Series(0.0, index=all_tickers)

    for window in windows:
        # Skip incomplete stub windows (<5 days) to avoid counting partial boundary
        # windows as full 5d periods or crossing into the next split's year.
        if len(window) < 5:
            continue

        rebal_date = window[0]
        day0 = preds[preds["Date"] == rebal_date]
        # Defensive dedup by Ticker
        day0 = day0.drop_duplicates(subset="Ticker", keep="first").set_index("Ticker")

        ticker_rets_raw = day0["fwd_return_5d"].reindex(all_tickers)
        # Skip trailing all-NaN target dates (prevents phantom 0%-return 5d windows)
        if ticker_rets_raw.notna().sum() == 0:
            continue

        ticker_signals = day0["y_pred"].reindex(all_tickers).fillna(0.0).astype(float)
        ticker_rets    = ticker_rets_raw.fillna(0.0)
        n_long         = ticker_signals.sum()

        if n_long > 0:
            weights   = ticker_signals / n_long
            gross_ret = float((weights * ticker_rets).sum())
        else:
            weights   = pd.Series(0.0, index=all_tickers)
            gross_ret = 0.0

        # Two-way weight turnover: sum(|w_t - w_{t-1}|); half_rt_cost charges exact RT.
        turnover = float((weights - prev_weights).abs().sum())
        cost     = half_rt_cost * turnover
        net_ret  = gross_ret - cost

        gross_rets.append(gross_ret)
        net_rets.append(net_ret)
        turnovers.append(turnover)
        window_dates.append(rebal_date)
        prev_weights = weights

    gross_period = pd.Series(gross_rets, index=window_dates, name="gross")
    net_period   = pd.Series(net_rets,   index=window_dates, name="net")

    gross_m = compute_portfolio_metrics(gross_period, "gross", periods_per_year)
    net_m   = compute_portfolio_metrics(net_period,   "net",   periods_per_year)
    metrics = {**gross_m, **net_m}
    two_way_ann = float(np.mean(turnovers)) * periods_per_year if turnovers else 0.0
    metrics["annual_turnover_two_way"] = round(two_way_ann, 2)
    metrics["annual_turnover_one_way"] = round(0.5 * two_way_ann, 2)
    metrics["annual_turnover"] = metrics["annual_turnover_one_way"]

    return metrics, gross_period, net_period


# ────────────────────────────────────────────────────────────
# Benchmark: Buy-and-Hold equal-weight portfolio
# ────────────────────────────────────────────────────────────
def compute_benchmark(preds_1d: pd.DataFrame) -> dict:
    """
    Equal-weight buy-and-hold of all NSE stocks in universe for the test period.
    Uses 1-day fwd_return_1d (daily return of each stock).
    """
    daily_ret = (
        preds_1d
        .groupby("Date")["fwd_return_1d"]
        .mean()  # equal-weight average of all stocks
        .dropna()
    )
    return compute_portfolio_metrics(daily_ret, "bah")


# ────────────────────────────────────────────────────────────
# Per-Regime Metrics
# ────────────────────────────────────────────────────────────
REGIME_COL_MAP = {
    "split_1":       "regime_split_1",
    "split_2":       "regime_split_2",
    "split_3":       "regime_split_3",
    "split_4":       "regime_split_4",
    "split_5":       "regime_split_5",
    "split_6_final": "regime_split_6_final",
}
REGIME_NAMES = {0: "low", 1: "medium", 2: "high"}


def backtest_per_regime(
    preds: pd.DataFrame,
    horizon: int,
    half_rt_cost: float,
    split_label: str,
) -> dict:
    """Compute per-regime non-compounded period statistics on the CONTIGUOUS
    backtest return stream. Avoids both fake turnover jumps AND invalid
    compounded CAGR/MaxDD on stitched non-adjacent regime dates."""
    regime_col = REGIME_COL_MAP.get(split_label)
    if regime_col not in preds.columns:
        regime_col = "regime" if "regime" in preds.columns else None
    if regime_col is None:
        return {}

    if horizon == 1:
        _, gross_s, net_s = backtest_1d(preds, half_rt_cost)
        ppy = TRADING_DAYS_PER_YEAR
    else:
        _, gross_s, net_s = backtest_5d(preds, half_rt_cost)
        ppy = TRADING_DAYS_PER_YEAR / 5.0

    # Assign each date its cross-sectional modal regime on that date ONLY (causal)
    date_regime = (
        preds.dropna(subset=[regime_col])
        .groupby("Date")[regime_col]
        .agg(lambda s: s.mode().iloc[0] if len(s.mode()) > 0 else np.nan)
    )
    reg_aligned = date_regime.reindex(net_s.index)

    result = {}
    for regime_id, regime_name in REGIME_NAMES.items():
        mask = reg_aligned == regime_id
        if mask.sum() < 5:
            continue
        gs = gross_s[mask].dropna()
        ns = net_s[mask].dropna()
        result[f"regime_{regime_name}_n_periods"] = int(len(ns))
        result[f"regime_{regime_name}_gross_mean_period_ret"] = round(float(gs.mean()), 6)
        result[f"regime_{regime_name}_gross_ann_mean_ret"] = round(float(gs.mean() * ppy), 4)
        result[f"regime_{regime_name}_gross_hit_rate"] = round(float((gs > 0).mean()), 4)
        result[f"regime_{regime_name}_net_mean_period_ret"] = round(float(ns.mean()), 6)
        result[f"regime_{regime_name}_net_ann_mean_ret"] = round(float(ns.mean() * ppy), 4)
        result[f"regime_{regime_name}_net_hit_rate"] = round(float((ns > 0).mean()), 4)

    return result


# ────────────────────────────────────────────────────────────
# Main
# ────────────────────────────────────────────────────────────
def main():
    logger.info("=" * 60)
    logger.info("BACKTEST — Trading Strategy Evaluation")
    logger.info("=" * 60)

    exp_cfg, cost_cfg = load_configs()
    splits_cfg   = exp_cfg["walk_forward"]["splits"]

    # Transaction cost: corrected NSE equity delivery statutory RT (23 bps) + 5 bps slippage = 28 bps
    rt_cost      = cost_cfg["round_trip_cost_pct"]           # 0.0023 = 23 bps statutory RT (both-side STT)
    slippage     = cost_cfg.get("slippage_bps", 5) / 10000  # 5 bps
    half_rt_cost = (rt_cost + slippage) / 2                 # applied per unit two-way turnover (= RT per one-way)
    logger.info("Round-trip cost: %.1f bps | Slippage: %.0f bps | Effective RT: %.1f bps | Half-RT: %.2f bps",
                rt_cost * 10000, slippage * 10000, (rt_cost + slippage) * 10000, half_rt_cost * 10000)

    # ── Load predictions ─────────────────────────────────────
    logger.info("Loading tabular ML model predictions...")
    ml_preds = pd.read_csv(PRED5_PATH, parse_dates=["Date"])

    logger.info("Loading LSTM sequence model predictions...")
    lstm_preds = pd.read_csv(PRED6_PATH, parse_dates=["Date"])

    # Standardise LSTM column name to match ML predictions
    if "y_true" in lstm_preds.columns and "fwd_label_1d" not in lstm_preds.columns:
        lstm_preds = lstm_preds.rename(columns={"y_true": "fwd_label"})

    # Combine all predictions
    all_preds = pd.concat([ml_preds, lstm_preds], ignore_index=True)
    models    = all_preds["model"].unique()
    logger.info("Models: %s", list(models))

    # ── Run backtests ─────────────────────────────────────────
    all_results   = []
    all_equity    = {}   # equity curves per model×split×horizon

    for split_cfg in splits_cfg:
        label      = split_cfg["label"]
        test_start = split_cfg["test_start"]
        test_end   = split_cfg["test_end"]

        logger.info("-" * 40)
        logger.info("Split: %s | Test: %s → %s", label, test_start, test_end)

        # Benchmark for this split
        bah_preds = ml_preds[
            (ml_preds["split"] == label) &
            (ml_preds["horizon"] == 1) &
            (ml_preds["model"] == "Naive")
        ]
        bah_metrics = compute_benchmark(bah_preds)
        bah_row = {
            "split": label, "horizon": "all", "model": "BuyAndHold",
            "test_start": test_start, "test_end": test_end,
            **bah_metrics,
        }
        all_results.append(bah_row)
        logger.info("  B&H gross_cagr=%.4f  sharpe=%.4f  max_dd=%.4f",
                    bah_metrics.get("bah_cagr", 0),
                    bah_metrics.get("bah_sharpe", 0),
                    bah_metrics.get("bah_max_dd", 0))

        for horizon in [1, 5]:
            for model in models:
                sub = all_preds[
                    (all_preds["split"] == label) &
                    (all_preds["horizon"] == horizon) &
                    (all_preds["model"] == model)
                ].copy()

                if len(sub) < 20:
                    continue

                # Run backtest
                if horizon == 1:
                    m, gross_eq, net_eq = backtest_1d(sub, half_rt_cost)
                else:
                    m, gross_eq, net_eq = backtest_5d(sub, half_rt_cost)

                # Per-regime breakdown
                regime_m = backtest_per_regime(sub, horizon, half_rt_cost, label)

                row = {
                    "split":      label,
                    "horizon":    horizon,
                    "model":      model,
                    "test_start": test_start,
                    "test_end":   test_end,
                    **m,
                    **regime_m,
                }
                all_results.append(row)

                # Store equity curves
                key = f"{model}|{label}|{horizon}d"
                all_equity[key] = {"gross": gross_eq, "net": net_eq}

                logger.info(
                    "  %-10s h=%dd  gross_cagr=%+.4f  net_cagr=%+.4f  sharpe=%.4f  dd=%.4f",
                    model, horizon,
                    m.get("gross_cagr", 0), m.get("net_cagr", 0),
                    m.get("gross_sharpe", 0), m.get("gross_max_dd", 0),
                )

    # ── Save results ──────────────────────────────────────────
    results_df = pd.DataFrame(all_results)
    out_path   = RESULTS_DIR / "backtest_results.csv"
    results_df.to_csv(out_path, index=False)
    logger.info("Saved backtest results: %s (%d rows)", out_path, len(results_df))

    # ── Summary pivot: net CAGR by model × horizon ─────────────
    logger.info("=" * 60)
    logger.info("SUMMARY — Net CAGR (mean across splits)")
    model_results = results_df[results_df["model"] != "BuyAndHold"].copy()

    for h in [1, 5]:
        sub = model_results[model_results["horizon"] == h]
        if sub.empty:
            continue
        pivot = sub.groupby("model")[["gross_cagr", "net_cagr", "gross_sharpe", "net_sharpe", "net_sharpe_rf6", "gross_max_dd", "net_max_dd"]].mean()
        logger.info("Horizon %dd:", h)
        logger.info("\n%s", pivot.round(4).to_string())

    # ── Save equity curves as JSON ────────────────────────────
    equity_summary = {}
    for key, curves in all_equity.items():
        equity_summary[key] = {
            "gross": curves["gross"].to_dict(),
            "net":   curves["net"].to_dict(),
        }
    eq_path = RESULTS_DIR / "equity_curves.json"
    with open(eq_path, "w") as f:
        json.dump({k: {"gross": {str(d): v for d, v in c["gross"].items()},
                       "net":   {str(d): v for d, v in c["net"].items()}}
                   for k, c in all_equity.items()}, f)
    logger.info("Equity curves saved: %s", eq_path)

    logger.info("=" * 60)
    logger.info("BACKTEST COMPLETE")
    logger.info("=" * 60)

    return results_df


if __name__ == "__main__":
    main()
