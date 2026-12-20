"""
walk_forward_validation.py — Walk-Forward Validation Framework
Project: Horizon- and Regime-Specific ML for Stock Return Prediction
Market: Indian Equity (NSE) exclusively

Implements chronological walk-forward validation with:
  - Expanding training windows (2015-2019 → 2020 test, ..., 2015-2024 → 2025 test)
  - PURGE: removes training observations whose forward-label window overlaps the test period
  - EMBARGO: adds a gap between the purged training end and test start to prevent
    near-boundary information transfer
  - Per-split scaler fitting on training data ONLY (no test data leakage)
  - Full audit trail: every split records exact boundaries, purge counts, embargo counts

HARD CONSTRAINTS (AGENTS.md §6):
  - ALL scalers fit inside training window only
  - Purge overlapping labels for 5-day targets
  - Embargo boundaries
  - Never tune on final holdout

Usage:
    from src.walk_forward_validation import WalkForwardSplitter
    OR
    python src/walk_forward_validation.py   (runs smoke test)
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import StandardScaler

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

# Embargo: number of trading days to drop after purge zone before test begins.
# For the 5-day horizon, the last training label window ends h days after the
# last training date. We add EMBARGO_DAYS on top as an extra safety buffer.
EMBARGO_DAYS = 5  # pre-specified, not tuned after seeing results


def load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class SplitResult:
    """
    All information produced for one walk-forward split.

    Attributes
    ----------
    label : str
        Split identifier (e.g. 'split_1').
    train_start, train_end : pd.Timestamp
        Nominal training boundaries.
    test_start, test_end : pd.Timestamp
        Test boundaries.
    horizon : int
        Forecast horizon in trading days.
    purge_count : int
        Number of training rows removed due to label overlap.
    embargo_count : int
        Number of rows in the embargo zone (discarded from neither set).
    train_idx : np.ndarray
        Integer positions (iloc) of training rows in the full DataFrame.
    test_idx : np.ndarray
        Integer positions (iloc) of test rows in the full DataFrame.
    train_dates : tuple[pd.Timestamp, pd.Timestamp]
        Actual (post-purge) training date range.
    scaler : StandardScaler
        Fitted scaler (fitted on training data only).
    regime_col : str
        Name of the regime column for this split.
    """
    label: str
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    horizon: int
    purge_count: int
    embargo_count: int
    train_idx: np.ndarray
    test_idx: np.ndarray
    train_dates: tuple
    scaler: StandardScaler
    regime_col: str
    feature_cols_used: list = field(default_factory=list)
    train_medians: np.ndarray | None = None
    split_metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Core: Walk-Forward Splitter
# ---------------------------------------------------------------------------

class WalkForwardSplitter:
    """
    Generates leakage-safe walk-forward splits for the NSE dataset.

    For each split defined in experiment.yaml:
      1. Select training rows (Date in [train_start, train_end])
      2. PURGE: drop training rows whose label window (t → t+h) overlaps [test_start, ...]
         For horizon h, any training row with Date > (test_start - h trading days) must be purged
         because its forward label uses data from the test period.
      3. EMBARGO: additionally drop EMBARGO_DAYS rows before test_start as a safety buffer.
      4. Select test rows (Date in [test_start, test_end])
      5. Fit StandardScaler on purged training features only
      6. Return SplitResult

    Parameters
    ----------
    df : pd.DataFrame
        Full dataset with all features, targets, regime columns.
        Must have a 'Date' column (datetime) and a 'Ticker' column.
    feature_cols : list of str
        Feature column names to scale.
    horizons : list of int
        Forecast horizons (e.g. [1, 5]).
    splits_config : list of dict
        Walk-forward split definitions from experiment.yaml.
    embargo_days : int
        Number of extra buffer days beyond the purge zone.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        feature_cols: list[str],
        horizons: list[int],
        splits_config: list[dict],
        embargo_days: int = EMBARGO_DAYS,
    ):
        self.df = df.copy().reset_index(drop=True)
        self.feature_cols = feature_cols
        self.horizons = horizons
        self.splits_config = splits_config
        self.embargo_days = embargo_days

        # Build a sorted unique date array for embargo calculation
        self.all_dates = np.sort(df["Date"].unique())

    def _get_purge_cutoff(
        self,
        test_start: pd.Timestamp,
        horizon: int,
    ) -> pd.Timestamp:
        """
        Compute the last training date that is safe to include (strictly zero
        target-price overlap with test_start).

        A training row at trading date index i with horizon h uses Close[i + h]
        to construct its label. For Close[i + h] to be strictly BEFORE test_start
        (index ts_idx), we need i + h <= ts_idx - 1, i.e., i <= ts_idx - h - 1.
        """
        ts_idx = np.searchsorted(self.all_dates, test_start, side="left")
        purge_idx = max(ts_idx - horizon - 1, 0)
        return pd.Timestamp(self.all_dates[purge_idx])

    def _get_embargo_train_cutoff(
        self,
        test_start: pd.Timestamp,
        horizon: int,
        embargo_days: int,
    ) -> pd.Timestamp:
        """
        Apply an additional embargo buffer of `embargo_days` trading days
        before the purge cutoff so full test years (test_start..test_end)
        remain intact while training ends strictly earlier.
        """
        ts_idx = np.searchsorted(self.all_dates, test_start, side="left")
        purge_idx = max(ts_idx - horizon - 1, 0)
        embargo_idx = max(purge_idx - embargo_days, 0)
        return pd.Timestamp(self.all_dates[embargo_idx])

    def generate_splits(self) -> Iterator[tuple[int, SplitResult]]:
        """
        Yield (horizon, SplitResult) for every combination of split × horizon.

        This is the primary API used by the model-training notebooks.
        """
        df = self.df

        for split_cfg in self.splits_config:
            label = split_cfg["label"]
            train_start = pd.Timestamp(split_cfg["train_start"])
            train_end = pd.Timestamp(split_cfg["train_end"])
            test_start = pd.Timestamp(split_cfg["test_start"])
            test_end = pd.Timestamp(split_cfg["test_end"])
            regime_col = f"regime_{label}"

            for horizon in self.horizons:
                target_col = f"fwd_label_{horizon}d"

                # ---- 1. Raw training mask ----
                raw_train_mask = (
                    (df["Date"] >= train_start) &
                    (df["Date"] <= train_end) &
                    df[target_col].notna()
                )

                # ---- 2. PURGE (zero target-price overlap with test_start) ----
                purge_cutoff = self._get_purge_cutoff(test_start, horizon)
                purge_mask = raw_train_mask & (df["Date"] > purge_cutoff)
                purge_count = int(purge_mask.sum())

                # ---- 3. EMBARGO (applied by pulling training cutoff back) ----
                embargo_cutoff = self._get_embargo_train_cutoff(
                    test_start, horizon, self.embargo_days
                )
                embargo_mask = (
                    raw_train_mask &
                    (df["Date"] > embargo_cutoff) &
                    (df["Date"] <= purge_cutoff)
                )
                embargo_count = int(embargo_mask.sum())

                # Final safe training mask: purged AND embargoed
                train_mask_purged = raw_train_mask & (df["Date"] <= embargo_cutoff)

                # ---- 4. Test mask (full test period preserved) ----
                test_mask = (
                    (df["Date"] >= test_start) &
                    (df["Date"] <= test_end) &
                    df[target_col].notna()
                )

                train_idx = np.where(train_mask_purged)[0]
                test_idx = np.where(test_mask)[0]

                if len(train_idx) == 0:
                    logger.warning("  ⚠ %s h=%d: empty training set — skipping", label, horizon)
                    continue
                if len(test_idx) == 0:
                    logger.warning("  ⚠ %s h=%d: empty test set — skipping", label, horizon)
                    continue

                # ---- 5. Fit median imputer & scaler on training data ONLY ----
                X_train_raw = df.loc[train_mask_purged, self.feature_cols]

                valid_feat_cols = [
                    c for c in self.feature_cols
                    if X_train_raw[c].notna().sum() > 10
                ]
                scaler = StandardScaler()
                X_clean = X_train_raw[valid_feat_cols].replace([np.inf, -np.inf], np.nan)
                train_medians = X_clean.median().fillna(0.0)
                X_fit = X_clean.fillna(train_medians)
                scaler.fit(X_fit)

                # ---- 6. Actual training date range (post-purge + embargo) ----
                train_dates_actual = (
                    df.loc[train_mask_purged, "Date"].min(),
                    df.loc[train_mask_purged, "Date"].max(),
                )

                metadata = {
                    "label": label,
                    "horizon": horizon,
                    "nominal_train_start": str(train_start.date()),
                    "nominal_train_end": str(train_end.date()),
                    "purge_cutoff": str(purge_cutoff.date()),
                    "embargo_cutoff": str(embargo_cutoff.date()),
                    "test_start": str(test_start.date()),
                    "test_end": str(test_end.date()),
                    "train_rows_before_purge": int(raw_train_mask.sum()),
                    "purge_count": purge_count,
                    "embargo_count": embargo_count,
                    "train_rows_after_purge": int(len(train_idx)),
                    "test_rows": int(len(test_idx)),
                    "feature_cols_used": len(valid_feat_cols),
                    "embargo_days": int(self.embargo_days),
                }

                yield horizon, SplitResult(
                    label=label,
                    train_start=train_start,
                    train_end=train_end,
                    test_start=test_start,
                    test_end=test_end,
                    horizon=horizon,
                    purge_count=purge_count,
                    embargo_count=embargo_count,
                    train_idx=train_idx,
                    test_idx=test_idx,
                    train_dates=train_dates_actual,
                    scaler=scaler,
                    regime_col=regime_col,
                    feature_cols_used=valid_feat_cols,
                    train_medians=train_medians.to_numpy(dtype=np.float64),
                    split_metadata=metadata,
                )

    def get_split_arrays(
        self,
        split: SplitResult,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Return scaled feature arrays and labels for a given SplitResult.

        Returns
        -------
        X_train, y_train_label, y_train_return,
        X_test,  y_test_label,  y_test_return
        """
        df = self.df
        h = split.horizon
        target_label_col = f"fwd_label_{h}d"
        target_return_col = f"fwd_return_{h}d"
        cols = split.feature_cols_used or self.feature_cols

        X_train_df = df.iloc[split.train_idx][cols].replace([np.inf, -np.inf], np.nan)
        X_test_df  = df.iloc[split.test_idx][cols].replace([np.inf, -np.inf], np.nan)
        if split.train_medians is not None:
            meds = pd.Series(split.train_medians, index=cols)
        else:
            meds = X_train_df.median().fillna(0.0)
        X_train_raw = X_train_df.fillna(meds).values
        X_test_raw  = X_test_df.fillna(meds).values

        # Scale using training-fitted scaler
        X_train = split.scaler.transform(X_train_raw)
        X_test  = split.scaler.transform(X_test_raw)

        y_train_label  = df.iloc[split.train_idx][target_label_col].values.astype(int)
        y_train_return = df.iloc[split.train_idx][target_return_col].values.astype(float)
        y_test_label   = df.iloc[split.test_idx][target_label_col].values.astype(int)
        y_test_return  = df.iloc[split.test_idx][target_return_col].values.astype(float)

        return X_train, y_train_label, y_train_return, X_test, y_test_label, y_test_return

    def get_test_metadata(self, split: SplitResult) -> pd.DataFrame:
        """
        Return a DataFrame of test-set metadata rows for logging predictions.

        Columns: Date, Ticker, regime, fwd_return_Xd, fwd_label_Xd
        """
        df = self.df
        h = split.horizon
        meta = df.iloc[split.test_idx][
            ["Date", "Ticker", split.regime_col,
             f"fwd_return_{h}d", f"fwd_label_{h}d"]
        ].copy()
        meta["split"] = split.label
        meta["horizon"] = h
        return meta.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Leakage Audit
# ---------------------------------------------------------------------------

def audit_split_for_leakage(
    df: pd.DataFrame,
    split: SplitResult,
) -> dict:
    """
    Verify a split has no temporal leakage.

    Checks:
    1. No training date >= test_start
    2. No test date <= purge_cutoff
    3. Scaler was not fitted on test data (by construction — verified via date check)
    4. Embargo zone contains no training or test rows
    """
    train_dates = df.iloc[split.train_idx]["Date"]
    test_dates  = df.iloc[split.test_idx]["Date"]

    issues = []

    # Check 1: No training date in test period
    train_in_test = (train_dates >= split.test_start).sum()
    if train_in_test > 0:
        issues.append(f"FAIL: {train_in_test} training rows have Date >= test_start")

    # Check 2: No test date in training period
    test_in_train = (test_dates <= split.train_end).sum()
    if test_in_train > 0:
        issues.append(f"FAIL: {test_in_train} test rows have Date <= train_end")

    # Check 3: Strict purge + embargo verification on unique trading calendar
    all_dates = np.sort(df["Date"].unique())
    train_max = train_dates.max()
    test_min = test_dates.min()
    ts_idx = int(np.searchsorted(all_dates, np.datetime64(split.test_start), side="left"))
    tr_idx = int(np.searchsorted(all_dates, np.datetime64(train_max), side="left"))
    gap_days = ts_idx - tr_idx
    embargo_days = int(split.split_metadata.get("embargo_days", EMBARGO_DAYS))
    min_required_gap = split.horizon + 1 + embargo_days
    if gap_days < min_required_gap:
        issues.append(
            f"FAIL: Gap between train_max ({train_max.date()}) and test_start "
            f"({split.test_start.date()}) is {gap_days} trading days; need >= {min_required_gap}"
        )

    # Check 4: Test min date should be >= test_start
    if test_min < split.test_start:
        issues.append(f"FAIL: Test min date {test_min.date()} < test_start {split.test_start.date()}")

    passed = len(issues) == 0
    return {
        "split": split.label,
        "horizon": split.horizon,
        "passed": passed,
        "issues": issues,
        "train_date_max": str(train_max.date()),
        "test_date_min": str(test_min.date()),
        "purge_count": split.purge_count,
        "embargo_count": split.embargo_count,
    }


# ---------------------------------------------------------------------------
# Smoke Test / Main
# ---------------------------------------------------------------------------

def main():
    """
    Smoke test: run the walk-forward splitter on the full dataset,
    print per-split stats, run leakage audit on every split.
    """
    logger.info("=" * 60)
    logger.info("WALK-FORWARD VALIDATION FRAMEWORK — Smoke Test")
    logger.info("=" * 60)

    config = load_config()
    splits_config = config["walk_forward"]["splits"]
    horizons = config["horizons"]
    random_seed = config["random_seed"]

    # Load data
    data_path = PROCESSED_DIR / "features_targets.csv"
    logger.info("Loading data from %s ...", data_path)
    df = pd.read_csv(data_path, parse_dates=["Date"])

    # Load feature list
    feat_path = PROCESSED_DIR / "feature_list.txt"
    with open(feat_path, "r", encoding="utf-8") as f:
        feature_cols = [line.strip() for line in f if line.strip()]
    logger.info("Features: %d columns", len(feature_cols))

    # Exclude benchmark from modelling (keep for backtest only)
    benchmark = config["data"]["benchmark"]
    df_stocks = df[df["Ticker"] != benchmark].copy().reset_index(drop=True)
    logger.info("Stock rows: %d | Tickers: %d", len(df_stocks), df_stocks["Ticker"].nunique())

    # Instantiate splitter
    splitter = WalkForwardSplitter(
        df=df_stocks,
        feature_cols=feature_cols,
        horizons=horizons,
        splits_config=splits_config,
        embargo_days=EMBARGO_DAYS,
    )

    # Run through all splits
    logger.info("-" * 40)
    logger.info("Generating splits (horizon × split combinations)...")
    all_audit = []
    split_summary = []

    for horizon, split in splitter.generate_splits():
        m = split.split_metadata

        logger.info(
            "  %s h=%dd | train=%d rows (purged=%d, embargo=%d) | test=%d rows",
            split.label, horizon,
            m["train_rows_after_purge"], m["purge_count"], m["embargo_count"],
            m["test_rows"],
        )

        # Get arrays (verifies scaler works)
        X_train, y_train_lbl, _, X_test, y_test_lbl, _ = splitter.get_split_arrays(split)

        # Leakage audit
        audit = audit_split_for_leakage(df_stocks, split)
        all_audit.append(audit)
        status = "✓ PASS" if audit["passed"] else "✗ FAIL"
        logger.info("    Leakage audit: %s", status)
        if not audit["passed"]:
            for issue in audit["issues"]:
                logger.error("      %s", issue)

        # Class balance in test
        up_pct = y_test_lbl.mean() * 100
        logger.info(
            "    X_train=%s  X_test=%s  test_up=%.1f%%",
            X_train.shape, X_test.shape, up_pct,
        )

        split_summary.append({
            "split": split.label,
            "horizon": horizon,
            "train_rows": m["train_rows_after_purge"],
            "test_rows": m["test_rows"],
            "purge_count": m["purge_count"],
            "embargo_count": m["embargo_count"],
            "purge_cutoff": m["purge_cutoff"],
            "embargo_cutoff": m["embargo_cutoff"],
            "test_up_pct": round(up_pct, 1),
            "leakage_audit": "PASS" if audit["passed"] else "FAIL",
        })

    # Save summary
    import json
    summary_df = pd.DataFrame(split_summary)
    out_path = PROCESSED_DIR / "validation_split_summary.csv"
    summary_df.to_csv(out_path, index=False)
    logger.info("Saved split summary to %s", out_path)

    # Save audit JSON
    audit_path = PROCESSED_DIR / "validation_audit.json"
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(all_audit, f, indent=2, default=str)

    # Final verdict
    all_passed = all(a["passed"] for a in all_audit)
    total_splits = len(all_audit)
    passed_splits = sum(1 for a in all_audit if a["passed"])

    logger.info("=" * 60)
    logger.info("VALIDATION FRAMEWORK COMPLETE")
    logger.info("  Total split×horizon combinations: %d", total_splits)
    logger.info("  Leakage audit: %d/%d PASSED", passed_splits, total_splits)
    logger.info("  Overall verdict: %s",
                "ALL CLEAR ✓" if all_passed else "⚠ ISSUES FOUND")
    logger.info("  Embargo days: %d", EMBARGO_DAYS)
    logger.info("  Split summary saved to: %s", out_path)
    logger.info("=" * 60)

    return splitter  # Importable and reusable


if __name__ == "__main__":
    main()
