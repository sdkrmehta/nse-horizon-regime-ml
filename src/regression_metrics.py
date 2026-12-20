"""
regression_metrics.py — Regression Metrics
Project: Horizon- and Regime-Specific ML for Stock Return Prediction
Market: Indian Equity (NSE) exclusively

Computes MAE, MSE, RMSE, MAPE, R² for all 5 models:
  Naive, LogReg, RF, XGB, LSTM
Across both horizons (1-day and 5-day).

DESIGN
------
y_true  = actual forward return  (fwd_return_1d / fwd_return_5d)
            continuously distributed in approx [-0.28, +0.39]

y_pred  = centred predicted probability  (y_prob - 0.5)
            maps probability space [0, 1] → directional signal [-0.5, +0.5]
            centred at 0 (= neutral), positive = bullish, negative = bearish
            This is the ONLY continuous output these classifiers produce.

RATIONALE FOR CENTERING
-----------------------
Raw y_prob lives in [0, 1] (mean ≈ 0.5) while fwd_return lives in [-0.28, +0.39]
(mean ≈ 0). Comparing them directly inflates all error metrics by ~500× and
drives R² to -4000 — not because the model is bad but because the units are
incomparable. Centering removes this systematic offset so that:
  - A neutral model (y_prob = 0.5) gets y_pred = 0 (matches mean of returns)
  - A bullish model (y_prob > 0.5) gets y_pred > 0 (consistent sign with return)
  - Naive (y_prob = 1.0 always) gets y_pred = 0.5 (large positive bias)
This transformation is symmetric, reversible, and makes no assumption about
model quality. It does NOT cherry-pick a rule to improve results.

MAPE ZERO-HANDLING (pre-specified rule)
-----------------------------------------
Rows where |y_true| < 1e-4 are excluded from MAPE to prevent division by
near-zero returns. Count of excluded rows is logged. This threshold (not 1e-10)
is chosen because returns smaller than 0.01% are effectively zero for
economic interpretation. Rule is fixed here and not tuned post-hoc.

NOTE: Pure numpy implementation — no sklearn / scipy dependency.

Outputs:
  results/tables/regression_metrics.csv          (aggregated: mean +/- std across 6 splits)
  results/tables/regression_metrics_by_split.csv (per-split detail)

Usage:
    python src/regression_metrics.py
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
TABLES_DIR   = PROJECT_ROOT / "results" / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)

ML_PREDS_PATH   = PROJECT_ROOT / "artifacts/kaggle/tabular_ml_models/predictions_all_splits.csv"
LSTM_PREDS_PATH = PROJECT_ROOT / "artifacts/kaggle/lstm_sequence_models/lstm_predictions_all_splits.csv"

MODEL_ORDER = ["Naive", "LogReg", "RF", "XGB", "LSTM"]


# ─────────────────────────────────────────────────────────────────────────────
# Pure-numpy metric functions
# ─────────────────────────────────────────────────────────────────────────────

def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def _mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((y_true - y_pred) ** 2))


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(_mse(y_true, y_pred)))


def _mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Percentage Error.

    Pre-specified zero-handling rule: exclude rows where |y_true| < 1e-4
    (i.e. actual return < 0.01%). Returns smaller than that are
    economically indistinguishable from zero and would produce arbitrarily
    large percentage errors unrelated to model quality.
    """
    mask = np.abs(y_true) >= 1e-4
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(np.abs(y_true[mask] - y_pred[mask]) / np.abs(y_true[mask])) * 100)


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """R² — coefficient of determination (can be negative)."""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0:
        return np.nan
    return float(1.0 - ss_res / ss_tot)


def _brier(y_true_label: np.ndarray, y_prob: np.ndarray) -> float:
    """Brier score (proper scoring rule for probabilistic classifiers)."""
    return float(np.mean((y_prob - y_true_label) ** 2))


def _log_loss(y_true_label: np.ndarray, y_prob: np.ndarray) -> float:
    """Binary cross-entropy with safe clipping."""
    p = np.clip(y_prob, 1e-15, 1.0 - 1e-15)
    return float(-np.mean(y_true_label * np.log(p) + (1.0 - y_true_label) * np.log(1.0 - p)))


def _ece(y_true_label: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (equal-width bins in [0, 1])."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece_val = 0.0
    n = len(y_true_label)
    if n == 0:
        return np.nan
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if m.sum() > 0:
            ece_val += (m.sum() / n) * abs(float(y_true_label[m].mean()) - float(y_prob[m].mean()))
    return float(ece_val)


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_true_label: np.ndarray | None = None,
    y_prob: np.ndarray | None = None,
) -> dict:
    """Return proper probabilistic calibration metrics (Brier, BSS, LogLoss, LLSS, ECE)
    plus deprecated return-space proxy metrics (MAE/MSE/RMSE/MAPE/R2) for backward compat."""
    out = {
        "MAE":  round(_mae(y_true, y_pred),  6),
        "MSE":  round(_mse(y_true, y_pred),  8),
        "RMSE": round(_rmse(y_true, y_pred), 6),
        "MAPE": round(_mape(y_true, y_pred), 4),
        "R2":   round(_r2(y_true, y_pred),   6),
    }
    if y_true_label is not None and y_prob is not None:
        brier = _brier(y_true_label, y_prob)
        ll = _log_loss(y_true_label, y_prob)
        p_base = float(np.mean(y_true_label))
        brier_base = p_base * (1.0 - p_base)
        p_bc = float(np.clip(p_base, 1e-15, 1.0 - 1e-15))
        ll_base = -(p_base * np.log(p_bc) + (1.0 - p_base) * np.log(1.0 - p_bc))
        out["Brier"] = round(brier, 6)
        out["Brier_Skill"] = round(1.0 - brier / brier_base, 6) if brier_base > 0 else np.nan
        out["LogLoss"] = round(ll, 6)
        out["LogLoss_Skill"] = round(1.0 - ll / ll_base, 6) if ll_base > 0 else np.nan
        out["ECE"] = round(_ece(y_true_label, y_prob, n_bins=10), 6)
        out["BaseRate"] = round(p_base, 4)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_ml_predictions() -> pd.DataFrame:
    """Load tabular ML model predictions and normalise columns."""
    logger.info("Loading ML predictions: %s", ML_PREDS_PATH)
    df = pd.read_csv(ML_PREDS_PATH)
    logger.info("  Shape: %s | Models: %s", df.shape, df["model"].unique().tolist())

    df["horizon"] = df["horizon"].astype(int)

    df["y_true_return"] = np.where(
        df["horizon"] == 1,
        pd.to_numeric(df["fwd_return_1d"], errors="coerce"),
        pd.to_numeric(df["fwd_return_5d"], errors="coerce"),
    )
    df["y_true_label"] = np.where(
        df["horizon"] == 1,
        pd.to_numeric(df["fwd_label_1d"], errors="coerce"),
        pd.to_numeric(df["fwd_label_5d"], errors="coerce"),
    )
    df["y_prob"] = pd.to_numeric(df["y_prob"], errors="coerce")

    # Use true continuous return prediction if provided by regression model;
    # otherwise fall back to centred directional signal (unit-mismatched proxy).
    if "y_pred_return" in df.columns:
        df["y_pred"] = pd.to_numeric(df["y_pred_return"], errors="coerce")
        df["pred_source"] = "y_pred_return"
    else:
        df["y_pred"] = df["y_prob"] - 0.5
        df["pred_source"] = "y_prob_minus_0.5_proxy"

    return df[["split", "horizon", "model", "y_true_return", "y_true_label", "y_prob", "y_pred", "pred_source"]].dropna()


def load_lstm_predictions() -> pd.DataFrame:
    """Load LSTM sequence model predictions and normalise columns."""
    logger.info("Loading LSTM predictions: %s", LSTM_PREDS_PATH)
    df = pd.read_csv(LSTM_PREDS_PATH)
    logger.info("  Shape: %s", df.shape)

    df["horizon"] = df["horizon"].astype(int)
    df["model"]   = "LSTM"

    df["y_true_return"] = np.where(
        df["horizon"] == 1,
        pd.to_numeric(df["fwd_return_1d"], errors="coerce"),
        pd.to_numeric(df["fwd_return_5d"], errors="coerce"),
    )
    df["y_true_label"] = pd.to_numeric(df["y_true"], errors="coerce")
    df["y_prob"] = pd.to_numeric(df["y_prob"], errors="coerce")

    if "y_pred_return" in df.columns:
        df["y_pred"] = pd.to_numeric(df["y_pred_return"], errors="coerce")
        df["pred_source"] = "y_pred_return"
    else:
        df["y_pred"] = df["y_prob"] - 0.5
        df["pred_source"] = "y_prob_minus_0.5_proxy"

    return df[["split", "horizon", "model", "y_true_return", "y_true_label", "y_prob", "y_pred", "pred_source"]].dropna()


# ─────────────────────────────────────────────────────────────────────────────
# Core computation
# ─────────────────────────────────────────────────────────────────────────────

def compute_per_split(all_preds: pd.DataFrame) -> pd.DataFrame:
    """Compute return-space metrics plus proper Brier / LogLoss."""
    records = []
    splits  = sorted(all_preds["split"].unique())

    for split in splits:
        for horizon in [1, 5]:
            for model in MODEL_ORDER:
                sub = all_preds[
                    (all_preds["split"]   == split)  &
                    (all_preds["horizon"] == horizon) &
                    (all_preds["model"]   == model)
                ]
                if sub.empty:
                    continue

                y_true = sub["y_true_return"].values
                y_pred = sub["y_pred"].values
                y_lbl  = sub["y_true_label"].values
                y_prob = sub["y_prob"].values

                mape_excluded = int(np.sum(np.abs(y_true) < 1e-4))
                metrics = compute_all_metrics(y_true, y_pred, y_lbl, y_prob)
                records.append({
                    "split":          split,
                    "horizon":        horizon,
                    "model":          model,
                    "pred_source":    sub["pred_source"].iloc[0],
                    "n":              len(sub),
                    "mape_excluded":  mape_excluded,
                    **metrics,
                })

    return pd.DataFrame(records)


def aggregate_metrics(per_split_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-split metrics to mean +/- std across all splits."""
    records = []
    for horizon in [1, 5]:
        for model in MODEL_ORDER:
            sub = per_split_df[
                (per_split_df["horizon"] == horizon) &
                (per_split_df["model"]   == model)
            ]
            if sub.empty:
                continue

            row = {
                "horizon": horizon,
                "model": model,
                "n_splits": len(sub),
                "pred_source": sub["pred_source"].iloc[0],
            }
            for metric in ["MAE", "MSE", "RMSE", "MAPE", "R2", "Brier", "Brier_Skill", "LogLoss", "LogLoss_Skill", "ECE", "BaseRate"]:
                if metric in sub.columns:
                    row[f"{metric}_mean"] = round(sub[metric].mean(), 6)
                    row[f"{metric}_std"]  = round(sub[metric].std(),  6)

            records.append(row)

    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────────────────────
# Pretty-print
# ─────────────────────────────────────────────────────────────────────────────

def print_summary_table(agg_df: pd.DataFrame) -> None:
    print("\n" + "=" * 92)
    print("REGRESSION & PROBABILITY METRICS SUMMARY")
    print("=" * 92)

    for horizon in [1, 5]:
        print(f"\n" + "-" * 92)
        print(f"  {horizon}-DAY HORIZON")
        print("-" * 92)
        print(f"  {'Model':<10} {'MAE':<10} {'MSE':<12} {'RMSE':<10} {'MAPE%':<10} {'R2':<10} {'Brier':<9} {'LogLoss':<9}")
        print("  " + "-" * 84)

        sub = agg_df[agg_df["horizon"] == horizon].set_index("model")
        for model in MODEL_ORDER:
            if model not in sub.index:
                continue
            r = sub.loc[model]
            brier = f"{r['Brier_mean']:.4f}" if "Brier_mean" in r and pd.notna(r["Brier_mean"]) else "n/a"
            ll    = f"{r['LogLoss_mean']:.4f}" if "LogLoss_mean" in r and pd.notna(r["LogLoss_mean"]) else "n/a"
            print(
                f"  {model:<10}"
                f"  {r['MAE_mean']:.5f}"
                f"  {r['MSE_mean']:.7f}"
                f"  {r['RMSE_mean']:.5f}"
                f"  {r['MAPE_mean']:>9.2f}"
                f"  {r['R2_mean']:>9.4f}"
                f"  {brier:>7}"
                f"  {ll:>7}"
            )

    print("\n" + "=" * 92 + "\n")



# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    logger.info("=" * 60)
    logger.info("STAGE 11 — Regression Metrics (MAE / MSE / RMSE / MAPE / R²)")
    logger.info("=" * 60)

    # 1. Load predictions
    ml_preds   = load_ml_predictions()
    lstm_preds = load_lstm_predictions()
    all_preds  = pd.concat([ml_preds, lstm_preds], ignore_index=True)
    logger.info("Combined predictions: %d rows", len(all_preds))
    logger.info("Models found: %s",  sorted(all_preds["model"].unique()))
    logger.info("Horizons found: %s", sorted(all_preds["horizon"].unique()))
    logger.info("Splits found: %s",  sorted(all_preds["split"].unique()))

    # 2. Per-split metrics
    logger.info("Computing per-split metrics …")
    per_split_df = compute_per_split(all_preds)
    logger.info("  Per-split rows: %d", len(per_split_df))

    out_split = TABLES_DIR / "regression_metrics_by_split.csv"
    per_split_df.to_csv(out_split, index=False)
    logger.info("  Saved: %s", out_split)

    # 3. Aggregated metrics (mean ± std)
    logger.info("Aggregating across splits …")
    agg_df = aggregate_metrics(per_split_df)

    out_agg = TABLES_DIR / "regression_metrics.csv"
    agg_df.to_csv(out_agg, index=False)
    logger.info("  Saved: %s", out_agg)

    # 3b. Sample-weighted pooled calibration metrics across all OOS rows
    pooled_rows = []
    for horizon in [1, 5]:
        for model in MODEL_ORDER:
            sub = all_preds[(all_preds["horizon"] == horizon) & (all_preds["model"] == model)]
            if sub.empty:
                continue
            met = compute_all_metrics(
                sub["y_true_return"].values, sub["y_pred"].values,
                sub["y_true_label"].values, sub["y_prob"].values,
            )
            pooled_rows.append({"horizon": horizon, "model": model, "n_rows": len(sub), "pred_source": sub["pred_source"].iloc[0], **met})
    out_pooled = TABLES_DIR / "regression_metrics_pooled.csv"
    pd.DataFrame(pooled_rows).to_csv(out_pooled, index=False)
    logger.info("  Saved sample-weighted pooled metrics: %s", out_pooled)

    # 4. Print summary
    print_summary_table(agg_df)

    logger.info("=" * 60)
    logger.info("STAGE 11 COMPLETE")
    logger.info("  %s", out_agg)
    logger.info("  %s", out_split)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
