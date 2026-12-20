"""
feature_engineering.py — Leakage-Safe Feature Engineering
Project: Horizon- and Regime-Specific ML for Stock Return Prediction
Market: Indian Equity (NSE) exclusively

Constructs OHLCV-derived technical features using ONLY data available
at prediction time. Every feature at time t uses information from t
and earlier — never from t+1 onward.

Feature families:
  1. Returns     — Lagged returns (1, 2, 5, 10, 20 days)
  2. Trend       — SMA, EMA, price/SMA ratio
  3. Momentum    — RSI, ROC, Williams %R
  4. Volatility  — Rolling std, ATR, realized volatility
  5. Volume      — Volume change, rolling volume stats, relative volume
  6. Calendar    — Day of week, month

LEAKAGE RULE: All rolling windows end at time t. No centered windows.
No future observations. This is a HARD constraint (AGENTS.md §6).

Usage:
    python src/feature_engineering.py
"""

import logging
from pathlib import Path

import pandas as pd
import numpy as np
import yaml

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "experiment.yaml"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Feature Functions — All operate per-stock, all backward-looking
# ---------------------------------------------------------------------------

def add_return_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Lagged returns: how much the price changed over the past N days.
    These are BACKWARD-looking — perfectly safe.
    """
    close = df["Adj Close"]
    for lag in [1, 2, 5, 10, 20]:
        df[f"return_{lag}d"] = close.pct_change(lag)
    return df


def _get_adjusted_ohlc(df: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    Scale Open, High, Low by Adj Close / Close so all OHLC-derived indicators
    share the exact same dividend/split-adjusted basis as Adj Close.
    """
    close_raw = df["Close"].replace(0, np.nan)
    adj_close = df["Adj Close"]
    adj_factor = adj_close / close_raw
    adj_open = df["Open"] * adj_factor
    adj_high = df["High"] * adj_factor
    adj_low = df["Low"] * adj_factor
    return adj_open, adj_high, adj_low


def add_trend_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Scale-invariant moving-average ratios (all trailing windows ending at t).
    Raw price-level SMAs/EMAs are kept local only so pooled models cannot use
    absolute INR price levels as stock-ID / year proxies.
    """
    close = df["Adj Close"]
    smas = {}

    for window in [5, 10, 20, 50]:
        # Simple Moving Average (trailing)
        sma = close.rolling(window=window, min_periods=window).mean()
        smas[window] = sma

        # Price relative to SMA (stationary ratio)
        df[f"price_sma_ratio_{window}"] = close / sma.replace(0, np.nan)

        # Exponential Moving Average (trailing) -> stationary ratio
        ema = close.ewm(span=window, adjust=False).mean()
        df[f"price_ema_ratio_{window}"] = close / ema.replace(0, np.nan)

    # SMA crossover ratios (short-term vs long-term)
    df["sma_5_20_ratio"] = smas[5] / smas[20].replace(0, np.nan)
    df["sma_10_50_ratio"] = smas[10] / smas[50].replace(0, np.nan)

    return df


def add_momentum_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Momentum indicators — all backward-looking, adjusted, and scale-invariant.
    """
    close = df["Adj Close"]
    _, high, low = _get_adjusted_ohlc(df)

    # --- RSI (Relative Strength Index) — 14-day ---
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(com=13, adjust=False).mean()
    avg_loss = loss.ewm(com=13, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi_14"] = 100 - (100 / (1 + rs))

    # --- Rate of Change (ROC) ---
    for period in [5, 10, 20]:
        df[f"roc_{period}"] = close.pct_change(period, fill_method=None) * 100

    # --- Williams %R (14-day) using adjusted High/Low ---
    # Mathematically bounded to [-100, 0] once High/Low match Adj Close basis.
    hh_14 = high.rolling(window=14, min_periods=14).max()
    ll_14 = low.rolling(window=14, min_periods=14).min()
    df["williams_r_14"] = (
        ((hh_14 - close) / (hh_14 - ll_14).replace(0, np.nan)) * -100
    ).clip(-100.0, 0.0)

    # --- MACD (12, 26, 9) normalized by Adj Close (scale-invariant) ---
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema_12 - ema_26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    close_safe = close.replace(0, np.nan)
    df["macd_pct"] = macd_line / close_safe
    df["macd_signal_pct"] = signal_line / close_safe
    df["macd_histogram_pct"] = (macd_line - signal_line) / close_safe

    return df


def add_volatility_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Volatility measures — all trailing windows, adjusted, and scale-invariant.
    """
    close = df["Adj Close"]
    _, high, low = _get_adjusted_ohlc(df)
    close_safe = close.replace(0, np.nan)
    returns = close.pct_change(fill_method=None)

    # --- Rolling standard deviation of returns ---
    for window in [5, 10, 20]:
        df[f"volatility_{window}d"] = returns.rolling(
            window=window, min_periods=window
        ).std()

    # --- Realized volatility (annualized) ---
    df["realized_vol_20d"] = returns.rolling(
        window=20, min_periods=20
    ).std() * np.sqrt(252)

    # --- Average True Range % (ATR / Adj Close) — 14-day, adjusted ---
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    df["atr_14_pct"] = true_range.ewm(span=14, adjust=False).mean() / close_safe

    # --- Bollinger Band width (20-day, 2 std) ---
    sma_20 = close.rolling(window=20, min_periods=20).mean()
    std_20 = close.rolling(window=20, min_periods=20).std()
    df["bb_width_20"] = (2 * std_20) / sma_20.replace(0, np.nan)

    # --- High-Low range as fraction of Adj Close (using adjusted High/Low) ---
    df["hl_range_pct"] = (high - low) / close_safe

    return df


def add_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Scale-invariant volume-derived features — all trailing.
    Zero-volume days are treated as NaN to prevent division-by-zero spikes,
    and raw share-count SMAs are excluded so pooled models cannot infer stock ID.
    """
    volume = df["Volume"].where(df["Volume"] > 0, np.nan)

    # Symmetric log day-over-day volume change (prevents 5000x spike distortions)
    df["volume_change_1d"] = np.log(volume / volume.shift(1)).clip(-5.0, 5.0)

    # Relative volume (current volume / rolling average), clipped for stability
    for window in [5, 10, 20]:
        vol_ma = volume.rolling(window=window, min_periods=window).mean()
        df[f"relative_volume_{window}"] = (
            volume / vol_ma.replace(0, np.nan)
        ).clip(0.0, 10.0)

    # Volume trend (5-day rolling mean log change)
    vol_ma5 = volume.rolling(5, min_periods=5).mean()
    df["volume_trend_5d"] = np.log(vol_ma5 / vol_ma5.shift(1)).clip(-3.0, 3.0)

    return df


def add_microstructure_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adjusted gap / intraday decomposition, close-location value, 52-week high
    distance, and Amihud illiquidity (all strictly backward-looking).
    """
    close = df["Adj Close"]
    adj_open, adj_high, adj_low = _get_adjusted_ohlc(df)
    prev_close = close.shift(1).replace(0, np.nan)

    # Overnight gap vs intraday return decomposition
    df["overnight_gap_1d"] = ((adj_open / prev_close) - 1.0).clip(-0.25, 0.25)
    df["intraday_ret_1d"] = ((close / adj_open.replace(0, np.nan)) - 1.0).clip(-0.25, 0.25)
    df["overnight_gap_5d_mean"] = df["overnight_gap_1d"].rolling(5, min_periods=5).mean()
    df["intraday_ret_5d_mean"] = df["intraday_ret_1d"].rolling(5, min_periods=5).mean()

    # Close-location value inside the daily range: [0, 1]
    hl_span = (adj_high - adj_low).replace(0, np.nan)
    df["close_loc_value"] = ((close - adj_low) / hl_span).clip(0.0, 1.0)

    # Trailing 52-week (252d) high proximity (classic NSE momentum factor)
    hh_252 = adj_high.rolling(252, min_periods=50).max()
    df["dist_52w_high"] = (close / hh_252.replace(0, np.nan)) - 1.0

    # Trailing 20-day Amihud illiquidity (log-scaled; cross-sectionally standardized later)
    dollar_vol = (df["Close"] * df["Volume"].where(df["Volume"] > 0, np.nan)).replace(0, np.nan)
    ret_abs = close.pct_change(fill_method=None).abs()
    df["_log_amihud_20d"] = np.log((ret_abs / dollar_vol).rolling(20, min_periods=10).mean().replace(0, np.nan))

    # Trailing 5-day return sign-streak / mean-reversion pressure (z-score of 1d return vs 20d vol)
    vol20 = df["volatility_20d"].replace(0, np.nan)
    df["ret_1d_z20"] = (df["return_1d"] / vol20).clip(-6.0, 6.0)
    df["ret_2d_z20"] = (df["return_2d"] / (vol20 * np.sqrt(2.0))).clip(-6.0, 6.0)
    df["ret_5d_z20"] = (df["return_5d"] / (vol20 * np.sqrt(5.0))).clip(-6.0, 6.0)

    return df


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calendar features — known at decision time (safe).
    Cyclical day-of-week encoding avoids artificial Mon-Fri linear gap.
    Raw `month` is omitted to prevent multi-year seasonal overfitting.
    """
    dt = pd.to_datetime(df["Date"])
    dow = dt.dt.dayofweek
    df["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    df["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    return df


def _build_market_context(bench_df: pd.DataFrame, stock_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Build strictly trailing ^NSEI benchmark features aligned to stock_dates."""
    b = (
        bench_df.sort_values("Date")
        .drop_duplicates("Date", keep="last")
        .set_index("Date")["Adj Close"]
        .reindex(stock_dates)
        .ffill()
    )
    mkt = pd.DataFrame(index=stock_dates)
    mkt.index.name = "Date"
    mkt["mkt_return_1d"] = b.pct_change(1, fill_method=None)
    mkt["mkt_return_5d"] = b.pct_change(5, fill_method=None)
    mkt["mkt_return_20d"] = b.pct_change(20, fill_method=None)
    mkt["mkt_vol_20d"] = mkt["mkt_return_1d"].rolling(20, min_periods=20).std() * np.sqrt(252)
    sma20 = b.rolling(20, min_periods=20).mean()
    sma50 = b.rolling(50, min_periods=50).mean()
    mkt["mkt_price_sma_ratio_20"] = b / sma20.replace(0, np.nan)
    mkt["mkt_price_sma_ratio_50"] = b / sma50.replace(0, np.nan)
    mkt["mkt_sma_20_50_ratio"] = sma20 / sma50.replace(0, np.nan)
    return mkt.reset_index()


def add_market_and_cross_sectional_features(
    df: pd.DataFrame,
    benchmark_ticker: str = "^NSEI",
) -> pd.DataFrame:
    """
    Add:
      1. ^NSEI benchmark trend/vol context + stock rolling beta & residual returns
      2. Same-day cross-sectional ranks/z-scores across the stock universe
    All computations are strictly backward-looking / same-day observable (zero leakage).
    """
    stocks = df[df["Ticker"] != benchmark_ticker].copy()
    bench = df[df["Ticker"] == benchmark_ticker].copy()

    if not bench.empty:
        stock_dates = pd.DatetimeIndex(sorted(stocks["Date"].unique()))
        mkt_ctx = _build_market_context(bench, stock_dates)
        stocks = stocks.merge(mkt_ctx, on="Date", how="left")

        # Per-stock rolling beta (60d, min_periods=30) and excess/residual returns
        out_frames = []
        for _, g in stocks.groupby("Ticker"):
            g = g.sort_values("Date").copy()
            r = g["return_1d"]
            rm = g["mkt_return_1d"]
            cov = r.rolling(60, min_periods=30).cov(rm)
            var = rm.rolling(60, min_periods=30).var().replace(0, np.nan)
            g["beta_60d"] = (cov / var).clip(-0.5, 3.0)
            for h in [1, 5, 20]:
                g[f"excess_ret_{h}d"] = g[f"return_{h}d"] - g[f"mkt_return_{h}d"]
                g[f"resid_ret_{h}d"] = g[f"return_{h}d"] - g["beta_60d"] * g[f"mkt_return_{h}d"]
            g["vol_ratio_vs_mkt_20d"] = (
                g["realized_vol_20d"] / g["mkt_vol_20d"].replace(0, np.nan)
            ).clip(0.0, 6.0)
            out_frames.append(g)
        stocks = pd.concat(out_frames, ignore_index=True)

    # Cross-sectional ranks [0, 1] and clipped z-scores across the stock universe on date t
    rank_cols = [
        "return_1d", "return_2d", "return_5d", "return_20d",
        "rsi_14", "relative_volume_20", "realized_vol_20d",
        "dist_52w_high", "close_loc_value", "hl_range_pct",
    ]
    for col in rank_cols:
        if col in stocks.columns:
            stocks[f"cs_rank_{col}"] = stocks.groupby("Date")[col].rank(pct=True)

    z_cols = ["return_2d", "return_20d", "hl_range_pct", "_log_amihud_20d"]
    for col in z_cols:
        if col in stocks.columns:
            mu = stocks.groupby("Date")[col].transform("mean")
            sd = stocks.groupby("Date")[col].transform("std").replace(0, np.nan)
            out_name = "cs_z_amihud_20d" if col == "_log_amihud_20d" else f"cs_z_{col}"
            stocks[out_name] = ((stocks[col] - mu) / sd).clip(-3.0, 3.0)

    # Drop temporary raw Amihud column so absolute INR liquidity never leaks stock ID
    if "_log_amihud_20d" in stocks.columns:
        stocks = stocks.drop(columns=["_log_amihud_20d"])

    # Clean inf/-inf
    num_cols = stocks.select_dtypes(include=[np.number]).columns
    stocks[num_cols] = stocks[num_cols].replace([np.inf, -np.inf], np.nan)

    # Append benchmark rows back (with NaN for stock-only CS columns) for downstream compat
    if "_log_amihud_20d" in bench.columns:
        bench = bench.drop(columns=["_log_amihud_20d"])
    combined = pd.concat([stocks, bench], ignore_index=True)
    return combined.sort_values(["Ticker", "Date"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Master Feature Builder
# ---------------------------------------------------------------------------

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build all features for each stock independently.

    Features are computed per-stock to prevent cross-stock leakage.
    All features use only backward-looking (trailing) calculations.

    Parameters
    ----------
    df : pd.DataFrame
        OHLCV data with targets (from target_engineering.py output).

    Returns
    -------
    pd.DataFrame
        Input data with all feature columns added.
    """
    logger.info("Building features for %d tickers...", df["Ticker"].nunique())

    result_frames = []
    feature_cols = None

    for ticker, group in df.groupby("Ticker"):
        group = group.sort_values("Date").copy()

        group = add_return_features(group)
        group = add_trend_features(group)
        group = add_momentum_features(group)
        group = add_volatility_features(group)
        group = add_volume_features(group)
        group = add_microstructure_features(group)
        group = add_calendar_features(group)

        # Clip any inf/-inf produced by zero-division (e.g. volume ratios when
        # rolling avg volume = 0, or RSI when avg_loss = 0). Replace with NaN so
        # the warm-up / imputation logic handles them consistently.
        num_cols = group.select_dtypes(include=[np.number]).columns
        group[num_cols] = group[num_cols].replace([np.inf, -np.inf], np.nan)

        result_frames.append(group)

    result = pd.concat(result_frames, ignore_index=True)
    result = result.sort_values(["Ticker", "Date"]).reset_index(drop=True)

    # Add ^NSEI market context, rolling beta/residuals, and cross-sectional ranks/z-scores
    result = add_market_and_cross_sectional_features(result, benchmark_ticker="^NSEI")

    original_cols = {"Date", "Ticker", "Open", "High", "Low", "Close", "Adj Close", "Volume"}
    feature_cols = [
        c for c in result.columns
        if c not in original_cols
        and not c.startswith("fwd_")
        and not c.startswith("regime_")
        and c != "realized_vol"
    ]
    logger.info("  Generated %d feature columns", len(feature_cols))

    return result, feature_cols


# ---------------------------------------------------------------------------
# Leakage Audit
# ---------------------------------------------------------------------------

def audit_features_for_leakage(
    df: pd.DataFrame,
    feature_cols: list[str],
    horizons: list[int] = [1, 5],
) -> dict:
    """
    Audit features for potential data leakage.

    Checks:
    1. No feature at time t is correlated > 0.95 with the target
       (would indicate the feature contains future info)
    2. Features at time t don't change when future data is removed
       (verified by construction — all rolling windows are trailing)
    3. Feature NaN pattern: NaN should be at the START (warm-up period),
       not scattered or at the end

    Returns
    -------
    dict with audit results.
    """
    logger.info("Running leakage audit on %d features...", len(feature_cols))
    results = {"passed": True, "suspicious": [], "checks": []}

    # Check 1: Suspiciously high correlation with targets
    for h in horizons:
        target_col = f"fwd_return_{h}d"
        if target_col not in df.columns:
            continue

        valid_mask = df[target_col].notna()
        for feat in feature_cols:
            if feat not in df.columns or df[feat].notna().sum() < 100:
                continue
            mask = valid_mask & df[feat].notna()
            if mask.sum() < 100:
                continue
            corr = df.loc[mask, feat].corr(df.loc[mask, target_col])
            if abs(corr) > 0.90:
                msg = f"HIGH_CORR: {feat} vs {target_col} = {corr:.4f}"
                results["suspicious"].append(msg)
                results["passed"] = False
                logger.warning("  ⚠ %s", msg)

    # Check 2: Feature NaN pattern (should be at start, not end)
    for ticker, group in df.groupby("Ticker"):
        group = group.sort_values("Date")
        for feat in feature_cols[:5]:  # Spot-check first 5 features
            vals = group[feat]
            if vals.isna().any():
                # Find last NaN position
                last_nan_pos = vals.isna()[::-1].idxmax()
                first_valid_pos = vals.first_valid_index()
                # NaN should all be before first valid value
                if first_valid_pos is not None:
                    nans_after_valid = vals.loc[first_valid_pos:].isna().sum()
                    if nans_after_valid > 0:
                        msg = f"NAN_PATTERN: {ticker}/{feat} has {nans_after_valid} NaN after first valid"
                        results["checks"].append(msg)
                        # This is informational, not necessarily leakage
        break  # Only spot-check first ticker

    # Check 3: Range sanity on bounded indicators (catches unadjusted High/Low bugs)
    if "williams_r_14" in df.columns:
        wr = df["williams_r_14"].dropna()
        if (wr < -100.001).any() or (wr > 0.001).any():
            msg = f"RANGE_FAIL: williams_r_14 out of [-100, 0] ({wr.min():.2f}, {wr.max():.2f})"
            results["suspicious"].append(msg)
            results["passed"] = False
            logger.warning("  ⚠ %s", msg)

    if results["passed"]:
        msg = "PASSED: No features with suspiciously high target correlation (>0.90) or out-of-range indicators"
        results["checks"].append(msg)
        logger.info("  ✓ %s", msg)

    return results


def get_feature_summary(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Generate summary statistics for all features."""
    stats = []
    for col in feature_cols:
        s = df[col]
        stats.append({
            "feature": col,
            "count": int(s.notna().sum()),
            "nan_count": int(s.isna().sum()),
            "nan_pct": round(s.isna().mean() * 100, 2),
            "mean": round(s.mean(), 6) if s.notna().any() else None,
            "std": round(s.std(), 6) if s.notna().any() else None,
            "min": round(s.min(), 6) if s.notna().any() else None,
            "max": round(s.max(), 6) if s.notna().any() else None,
        })
    return pd.DataFrame(stats)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    """Build and audit all features."""
    logger.info("=" * 60)
    logger.info("FEATURE ENGINEERING — Leakage-Safe Technical Features")
    logger.info("=" * 60)

    # Load config
    config = load_config()
    horizons = config["horizons"]

    # Load targets data
    targets_path = PROCESSED_DIR / "targets.csv"
    logger.info("Loading targets from %s", targets_path)
    df = pd.read_csv(targets_path, parse_dates=["Date"])
    logger.info("Loaded %d rows, %d tickers", len(df), df["Ticker"].nunique())

    # Build features
    df_feat, feature_cols = build_features(df)

    # Leakage audit
    logger.info("-" * 40)
    audit = audit_features_for_leakage(df_feat, feature_cols, horizons=horizons)

    # Feature summary
    summary = get_feature_summary(df_feat, feature_cols)

    # Warm-up period: drop rows where ANY feature is NaN due to rolling windows
    # The longest rolling window is 50 (SMA-50), so first ~50 rows per stock will have NaN
    warmup_nans_before = df_feat[feature_cols].isna().any(axis=1).sum()
    logger.info("Rows with at least one NaN feature (warm-up): %d", warmup_nans_before)

    # Save full dataset (with NaN — let the validation framework handle dropping)
    output_path = PROCESSED_DIR / "features_targets.csv"
    df_feat.to_csv(output_path, index=False)
    logger.info("Saved features+targets to %s (%d rows × %d cols)",
                output_path, len(df_feat), df_feat.shape[1])

    # Save feature list
    feat_list_path = PROCESSED_DIR / "feature_list.txt"
    with open(feat_list_path, "w", encoding="utf-8") as f:
        f.write("\n".join(feature_cols))
    logger.info("Saved feature list (%d features) to %s", len(feature_cols), feat_list_path)

    # Save feature summary
    summary_path = PROCESSED_DIR / "feature_summary.csv"
    summary.to_csv(summary_path, index=False)
    logger.info("Saved feature summary to %s", summary_path)

    # Final report
    logger.info("=" * 60)
    logger.info("FEATURE ENGINEERING COMPLETE")
    logger.info("  Total features: %d", len(feature_cols))
    logger.info("  Feature families:")

    families = {
        "Returns": [c for c in feature_cols if c.startswith("return_") or c.startswith("ret_")],
        "Trend": [c for c in feature_cols if any(c.startswith(p) for p in ["sma_", "ema_", "price_sma_", "price_ema_"])],
        "Momentum": [c for c in feature_cols if any(c.startswith(p) for p in ["rsi_", "roc_", "williams_", "macd", "dist_52w"])],
        "Volatility": [c for c in feature_cols if any(c.startswith(p) for p in ["volatility_", "realized_", "atr_", "bb_", "hl_"])],
        "Volume": [c for c in feature_cols if any(c.startswith(p) for p in ["volume_", "relative_"])],
        "Microstructure": [c for c in feature_cols if any(c.startswith(p) for p in ["overnight_", "intraday_", "close_loc"])],
        "Market/Beta": [c for c in feature_cols if any(c.startswith(p) for p in ["mkt_", "beta_", "excess_", "resid_", "vol_ratio_"])],
        "CrossSectional": [c for c in feature_cols if c.startswith("cs_")],
        "Calendar": [c for c in feature_cols if c.startswith("dow_")],
    }
    for family, cols in families.items():
        logger.info("    %s: %d features", family, len(cols))

    logger.info("  Leakage audit: %s", "PASSED ✓" if audit["passed"] else "ISSUES ⚠")
    logger.info("  Warm-up NaN rows: %d (will be handled in validation)", warmup_nans_before)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
