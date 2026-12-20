"""
train_upgraded_models.py — Upgraded Leakage-Free Walk-Forward Training & Ablation
Project: Horizon- and Regime-Specific ML for Stock Return Prediction (NSE)

Compares:
  - Clean 36-feature baseline (XGB_Cls_Base36) vs 75-feature upgraded set (ablation!)
  - Raw direction target (fwd_label_{h}d) vs pure cross-sectional excess return
    target (fwd_cs_excess_{h}d, vol-scaled by trailing 20d vol)
  - Diverse model families:
      Naive, Reversal2d, Mom20d, Ridge_CS, LogReg_Raw, LogReg_CS, RF_Raw,
      XGB_Cls_Base36, XGB_Cls_Raw, XGB_Cls_CS, XGB_Huber_CS, XGB_Rank_CS,
      LGBM_Cls_CS, LGBM_Huber_CS, Ensemble_CS (equal-weight rank blend)
  - Horizons: 1d, 5d, 10d, 20d (strict purge = h + 1 unique trading days + 5d embargo)
  - Chronological purged internal validation split (15% tail) for early stopping

Outputs saved to artifacts/upgraded_models/ (leaves original artifacts/kaggle/ intact).
"""

import logging
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMClassifier, LGBMRegressor, early_stopping as lgb_early_stopping
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRanker, XGBRegressor

warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "experiment.yaml"
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "features_targets.csv"
FEAT_LIST_PATH = PROJECT_ROOT / "data" / "processed" / "feature_list.txt"
OUT_DIR = PROJECT_ROOT / "artifacts" / "upgraded_models"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
EMBARGO_DAYS = 5
VAL_FRAC = 0.15

# Original clean base subset (35 scale-invariant features; day_of_week replaced by
# dow_sin/dow_cos in the rebuilt dataset; legacy key `XGB_Cls_Base36` retained for
# cross-archive continuity with Kaggle NB05 outputs).
BASE36_PREFIXES = (
    "return_", "price_sma_ratio_", "price_ema_ratio_", "sma_5_20_ratio", "sma_10_50_ratio",
    "rsi_14", "roc_", "williams_r_14", "macd_", "volatility_", "realized_vol_20d",
    "atr_14_pct", "bb_width_20", "hl_range_pct", "volume_change_1d", "relative_volume_",
    "volume_trend_5d",
)


def clean(X: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(X), X, 0.0)


def get_purge_embargo_cutoff(
    all_dates_unique: np.ndarray,
    test_start: pd.Timestamp,
    horizon: int,
    embargo_days: int = EMBARGO_DAYS,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    ts_np = np.datetime64(pd.Timestamp(test_start), "ns")
    ts_idx = int(np.searchsorted(all_dates_unique, ts_np, side="left"))
    purge_idx = max(ts_idx - horizon - 1, 0)
    embargo_idx = max(purge_idx - embargo_days, 0)
    return (
        pd.Timestamp(all_dates_unique[purge_idx]),
        pd.Timestamp(all_dates_unique[embargo_idx]),
    )


def get_internal_val_split(
    df_train: pd.DataFrame,
    horizon: int,
    val_frac: float = VAL_FRAC,
    embargo_days: int = EMBARGO_DAYS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    uniq_dates = np.sort(np.unique(df_train["Date"].values.astype("datetime64[ns]")))
    n_val_dates = max(int(len(uniq_dates) * val_frac), 60)
    val_start = pd.Timestamp(uniq_dates[-n_val_dates])
    _, inner_cutoff = get_purge_embargo_cutoff(uniq_dates, val_start, horizon, embargo_days)
    return (
        df_train[df_train["Date"] <= inner_cutoff].copy(),
        df_train[df_train["Date"] >= val_start].copy(),
    )


def compute_cs_ic(df_eval: pd.DataFrame, score_col: str, ret_col: str) -> tuple[float, float]:
    """Mean daily cross-sectional Spearman rank IC and raw t-stat."""
    ics = []
    for _, g in df_eval.groupby("Date"):
        if g[score_col].nunique() > 1 and g[ret_col].nunique() > 1:
            v = g[score_col].corr(g[ret_col], method="spearman")
            if np.isfinite(v):
                ics.append(v)
    if len(ics) < 5:
        return np.nan, np.nan
    arr = np.array(ics)
    sd = arr.std(ddof=1)
    t = float(arr.mean() / (sd / np.sqrt(len(arr)))) if sd > 0 else 0.0
    return float(arr.mean()), t


def build_relevance_labels(df_part: pd.DataFrame, ret_col: str, n_bins: int = 5) -> np.ndarray:
    """Convert daily cross-sectional excess returns into integer relevance labels 0..4."""
    ranks = df_part.groupby("Date")[ret_col].rank(pct=True)
    bins = np.floor(ranks * n_bins).clip(0, n_bins - 1).fillna(n_bins // 2).astype(int)
    return bins.values


def make_cs_rank_frame(df_sub: pd.DataFrame, scores: np.ndarray) -> pd.Series:
    """Rank scores cross-sectionally per Date into [0, 1] centered at 0."""
    tmp = pd.DataFrame({"Date": df_sub["Date"].values, "s": scores}, index=df_sub.index)
    return tmp.groupby("Date")["s"].rank(pct=True) - 0.5


def run_split_horizon(
    df_stocks: pd.DataFrame,
    all_dates_unique: np.ndarray,
    feature_cols: list[str],
    base36_cols: list[str],
    split_cfg: dict,
    horizon: int,
) -> tuple[list[dict], list[pd.DataFrame]]:
    label = split_cfg["label"]
    train_start = pd.Timestamp(split_cfg["train_start"])
    test_start = pd.Timestamp(split_cfg["test_start"])
    test_end = pd.Timestamp(split_cfg["test_end"])

    r_col = f"fwd_return_{horizon}d"
    y_raw_col = f"fwd_label_{horizon}d"
    cs_col = f"fwd_cs_excess_{horizon}d"
    y_cs_col = f"fwd_cs_label_{horizon}d"

    purge_cutoff, embargo_cutoff = get_purge_embargo_cutoff(
        all_dates_unique, test_start, horizon, EMBARGO_DAYS
    )

    train_mask = (
        (df_stocks["Date"] >= train_start)
        & (df_stocks["Date"] <= embargo_cutoff)
        & df_stocks[r_col].notna()
        & df_stocks[cs_col].notna()
    )
    test_mask = (
        (df_stocks["Date"] >= test_start)
        & (df_stocks["Date"] <= test_end)
        & df_stocks[r_col].notna()
        & df_stocks[cs_col].notna()
    )

    df_train = df_stocks[train_mask].sort_values(["Date", "Ticker"]).copy().reset_index(drop=True)
    df_test = df_stocks[test_mask].sort_values(["Date", "Ticker"]).copy().reset_index(drop=True)

    # Strict trading-day gap assertion
    ts_idx = int(np.searchsorted(all_dates_unique, np.datetime64(test_start, "ns"), side="left"))
    tr_idx = int(np.searchsorted(all_dates_unique, np.datetime64(df_train["Date"].max(), "ns"), side="left"))
    gap_days = ts_idx - tr_idx
    assert gap_days >= horizon + 1 + EMBARGO_DAYS, f"{label} h={horizon}: gap={gap_days}"

    # Chronological purged internal validation split for early stopping & fair parity
    inner_tr, inner_va = get_internal_val_split(df_train, horizon)
    inner_tr = inner_tr.sort_values(["Date", "Ticker"]).reset_index(drop=True)
    inner_va = inner_va.sort_values(["Date", "Ticker"]).reset_index(drop=True)

    # Fit median imputer + scalers STRICTLY on inner_tr (zero inner_va or test leakage)
    def fit_transform_median_scaler(cols: list[str]):
        raw_itr = inner_tr[cols].replace([np.inf, -np.inf], np.nan).values
        meds = np.nanmedian(raw_itr, axis=0)
        meds = np.where(np.isfinite(meds), meds, 0.0)
        def _imp(dframe: pd.DataFrame) -> np.ndarray:
            arr = dframe[cols].replace([np.inf, -np.inf], np.nan).values
            return np.where(np.isfinite(arr), arr, meds)
        sc = StandardScaler()
        x_itr = np.clip(sc.fit_transform(_imp(inner_tr)), -5.0, 5.0)
        x_iva = np.clip(sc.transform(_imp(inner_va)), -5.0, 5.0)
        x_te = np.clip(sc.transform(_imp(df_test)), -5.0, 5.0)
        return x_itr, x_iva, x_te

    X_itr_all, X_iva_all, X_te_all = fit_transform_median_scaler(feature_cols)
    X_itr_b36, X_iva_b36, X_te_b36 = fit_transform_median_scaler(base36_cols)

    # Causal trailing-vol scaling for regression targets (median fit strictly on inner_tr)
    rv_med_tr = float(np.nanmedian(inner_tr["realized_vol_20d"].values))
    if not np.isfinite(rv_med_tr):
        rv_med_tr = 0.25

    def vol_scaled_target(dframe: pd.DataFrame) -> np.ndarray:
        v = dframe["realized_vol_20d"].fillna(rv_med_tr).values
        period_vol = np.maximum(v / np.sqrt(252.0 / horizon), 0.005)
        return np.clip(dframe[cs_col].values / period_vol, -4.0, 4.0)

    y_itr_raw = inner_tr[y_raw_col].values.astype(int)
    y_iva_raw = inner_va[y_raw_col].values.astype(int)
    y_itr_cs = inner_tr[y_cs_col].values.astype(int)
    y_iva_cs = inner_va[y_cs_col].values.astype(int)
    y_itr_cs_z = vol_scaled_target(inner_tr)
    y_iva_cs_z = vol_scaled_target(inner_va)

    y_te_raw = df_test[y_raw_col].values.astype(int)
    y_te_cs = df_test[y_cs_col].values.astype(int)

    # Groups for XGBRanker (sorted by Date)
    grp_itr = inner_tr.groupby("Date", sort=True).size().values
    grp_iva = inner_va.groupby("Date", sort=True).size().values
    rel_itr = build_relevance_labels(inner_tr, cs_col, n_bins=5)
    rel_iva = build_relevance_labels(inner_va, cs_col, n_bins=5)

    # Store predictions: dict[model_name -> (signal_score, y_prob_or_nan, y_pred_dir)]
    model_outputs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    # 1. Naive always-long baseline
    model_outputs["Naive"] = (
        np.ones(len(df_test), dtype=float),
        np.ones(len(df_test), dtype=float),
        np.ones(len(df_test), dtype=int),
    )

    # 2. Parameter-free reversal (-return_2d) & momentum (return_20d) benchmarks
    rev_score = -clean(df_test["return_2d"].values)
    model_outputs["Reversal2d"] = (rev_score, np.full(len(df_test), np.nan), (rev_score > 0).astype(int))
    mom_score = clean(df_test["return_20d"].values)
    model_outputs["Mom20d"] = (mom_score, np.full(len(df_test), np.nan), (mom_score > 0).astype(int))

    # 3. Ridge regression on vol-scaled CS excess return (fit on inner_tr for parity with GBDT/NN)
    ridge = Ridge(alpha=5000.0, random_state=RANDOM_SEED)
    ridge.fit(X_itr_all, y_itr_cs_z)
    p_ridge = ridge.predict(X_te_all)
    model_outputs["Ridge_CS"] = (p_ridge, np.full(len(df_test), np.nan), (p_ridge > 0).astype(int))

    # 4. Logistic Regression (raw & CS, fit on inner_tr for parity with GBDT/NN)
    lr_raw = LogisticRegression(C=0.05, max_iter=1000, solver="lbfgs", random_state=RANDOM_SEED)
    lr_raw.fit(X_itr_all, y_itr_raw)
    pr = lr_raw.predict_proba(X_te_all)[:, 1]
    model_outputs["LogReg_Raw"] = (pr - 0.5, pr, (pr >= 0.5).astype(int))

    lr_cs = LogisticRegression(C=0.05, max_iter=1000, solver="lbfgs", random_state=RANDOM_SEED)
    lr_cs.fit(X_itr_all, y_itr_cs)
    pr = lr_cs.predict_proba(X_te_all)[:, 1]
    model_outputs["LogReg_CS"] = (pr - 0.5, pr, (pr >= 0.5).astype(int))

    # 5. Shallow Random Forest (raw, fit on inner_tr for parity with GBDT/NN)
    rf_raw = RandomForestClassifier(
        n_estimators=300, max_depth=5, min_samples_leaf=80,
        max_features="sqrt", n_jobs=-1, random_state=RANDOM_SEED,
    )
    rf_raw.fit(X_itr_all, y_itr_raw)
    pr = rf_raw.predict_proba(X_te_all)[:, 1]
    model_outputs["RF_Raw"] = (pr - 0.5, pr, (pr >= 0.5).astype(int))

    # Shared conservative XGBoost hyperparameters (shallow + strong reg + early stopping)
    xgb_base = dict(
        n_estimators=500, max_depth=3, learning_rate=0.03,
        subsample=0.75, colsample_bytree=0.7, min_child_weight=80,
        reg_alpha=0.5, reg_lambda=5.0, early_stopping_rounds=40,
        random_state=RANDOM_SEED, n_jobs=-1, verbosity=0,
    )

    # 6. Feature ablation: XGB classifier on clean base-36 features ONLY
    xgb_b36 = XGBClassifier(**xgb_base, eval_metric="logloss")
    xgb_b36.fit(X_itr_b36, y_itr_raw, eval_set=[(X_iva_b36, y_iva_raw)], verbose=False)
    pr = xgb_b36.predict_proba(X_te_b36)[:, 1]
    model_outputs["XGB_Cls_Base36"] = (pr - 0.5, pr, (pr >= 0.5).astype(int))

    # 7. XGB classifier on upgraded 75 features (raw & CS)
    xgb_raw = XGBClassifier(**xgb_base, eval_metric="logloss")
    xgb_raw.fit(X_itr_all, y_itr_raw, eval_set=[(X_iva_all, y_iva_raw)], verbose=False)
    pr = xgb_raw.predict_proba(X_te_all)[:, 1]
    model_outputs["XGB_Cls_Raw"] = (pr - 0.5, pr, (pr >= 0.5).astype(int))

    xgb_cs = XGBClassifier(**xgb_base, eval_metric="logloss")
    xgb_cs.fit(X_itr_all, y_itr_cs, eval_set=[(X_iva_all, y_iva_cs)], verbose=False)
    pr = xgb_cs.predict_proba(X_te_all)[:, 1]
    model_outputs["XGB_Cls_CS"] = (pr - 0.5, pr, (pr >= 0.5).astype(int))

    # 8. XGB Pseudo-Huber Regressor on vol-scaled CS excess return (magnitude-aware!)
    xgb_hub = XGBRegressor(**xgb_base, objective="reg:pseudohubererror", eval_metric="rmse")
    xgb_hub.fit(X_itr_all, y_itr_cs_z, eval_set=[(X_iva_all, y_iva_cs_z)], verbose=False)
    pred = xgb_hub.predict(X_te_all)
    model_outputs["XGB_Huber_CS"] = (pred, np.full(len(df_test), np.nan), (pred > 0).astype(int))

    # 9. XGBoost Pairwise Ranker grouped by trading date
    xgb_rnk = XGBRanker(
        n_estimators=400, max_depth=3, learning_rate=0.03,
        subsample=0.75, colsample_bytree=0.7, min_child_weight=40,
        reg_alpha=0.5, reg_lambda=5.0, objective="rank:pairwise",
        eval_metric="ndcg@5", early_stopping_rounds=40,
        random_state=RANDOM_SEED, n_jobs=-1, verbosity=0,
    )
    xgb_rnk.fit(
        X_itr_all, rel_itr, group=grp_itr,
        eval_set=[(X_iva_all, rel_iva)], eval_group=[grp_iva], verbose=False,
    )
    pred = xgb_rnk.predict(X_te_all)
    # Causal per-date cross-sectional median binarization (no full-test-year median leak)
    pred_cs_dir = (make_cs_rank_frame(df_test, pred) > 0.0).astype(int).values
    model_outputs["XGB_Rank_CS"] = (pred, np.full(len(df_test), np.nan), pred_cs_dir)

    # 10. LightGBM Classifier & Huber Regressor (leaf-wise GBDT diversity)
    lgb_base = dict(
        n_estimators=500, max_depth=3, num_leaves=7, learning_rate=0.03,
        subsample=0.75, subsample_freq=1, colsample_bytree=0.7,
        min_child_samples=80, reg_alpha=0.5, reg_lambda=5.0,
        random_state=RANDOM_SEED, n_jobs=-1, verbose=-1,
    )
    lgb_cls = LGBMClassifier(**lgb_base)
    lgb_cls.fit(
        X_itr_all, y_itr_cs,
        eval_set=[(X_iva_all, y_iva_cs)],
        callbacks=[lgb_early_stopping(40, verbose=False)],
    )
    pr = lgb_cls.predict_proba(X_te_all)[:, 1]
    model_outputs["LGBM_Cls_CS"] = (pr - 0.5, pr, (pr >= 0.5).astype(int))

    lgb_hub = LGBMRegressor(**lgb_base, objective="huber")
    lgb_hub.fit(
        X_itr_all, y_itr_cs_z,
        eval_set=[(X_iva_all, y_iva_cs_z)],
        callbacks=[lgb_early_stopping(40, verbose=False)],
    )
    pred = lgb_hub.predict(X_te_all)
    model_outputs["LGBM_Huber_CS"] = (pred, np.full(len(df_test), np.nan), (pred > 0).astype(int))

    # 11. Equal-weight cross-sectional rank-average ensemble (zero post-hoc tuning!)
    ens_members = ["Ridge_CS", "XGB_Huber_CS", "XGB_Rank_CS", "LGBM_Huber_CS", "XGB_Cls_CS", "LGBM_Cls_CS"]
    ens_ranks = pd.concat(
        [make_cs_rank_frame(df_test, model_outputs[m][0]) for m in ens_members],
        axis=1,
    ).mean(axis=1).values
    model_outputs["Ensemble_CS"] = (ens_ranks, np.full(len(df_test), np.nan), (ens_ranks > 0).astype(int))

    # Evaluate and collect rows
    res_rows = []
    pred_frames = []
    for m_name, (score, prob, pred_dir) in model_outputs.items():
        tmp_eval = pd.DataFrame({
            "Date": df_test["Date"].values,
            "score": score,
            "ret": df_test[r_col].values,
            "cs_ret": df_test[cs_col].values,
        })
        cs_ic, raw_t = compute_cs_ic(tmp_eval, "score", "ret")
        auc_raw = roc_auc_score(y_te_raw, score) if len(np.unique(score)) > 1 else 0.5
        auc_cs = roc_auc_score(y_te_cs, score) if len(np.unique(score)) > 1 else 0.5
        acc_raw = accuracy_score(y_te_raw, pred_dir)
        acc_cs = accuracy_score(y_te_cs, pred_dir)

        ll_raw = np.nan
        brier_raw = np.nan
        if np.isfinite(prob).all() and m_name != "Naive":
            p_clip = np.clip(prob, 1e-6, 1 - 1e-6)
            if m_name.endswith("_CS"):
                ll_raw = log_loss(y_te_cs, p_clip)
                brier_raw = float(np.mean((p_clip - y_te_cs) ** 2))
            else:
                ll_raw = log_loss(y_te_raw, p_clip)
                brier_raw = float(np.mean((p_clip - y_te_raw) ** 2))

        res_rows.append({
            "split": label,
            "horizon": horizon,
            "model": m_name,
            "train_rows": len(df_train),
            "test_rows": len(df_test),
            "gap_trading_days": gap_days,
            "cs_ic": round(cs_ic, 5) if np.isfinite(cs_ic) else np.nan,
            "ic_raw_t": round(raw_t, 3) if np.isfinite(raw_t) else np.nan,
            "ic_adj_t": round(raw_t / np.sqrt(horizon), 3) if np.isfinite(raw_t) else np.nan,
            "auc_raw": round(auc_raw, 4),
            "auc_cs": round(auc_cs, 4),
            "acc_raw": round(acc_raw, 4),
            "acc_cs": round(acc_cs, 4),
            "log_loss": round(ll_raw, 4) if np.isfinite(ll_raw) else np.nan,
            "brier": round(brier_raw, 4) if np.isfinite(brier_raw) else np.nan,
        })

        pred_frames.append(pd.DataFrame({
            "Date": df_test["Date"].values,
            "Ticker": df_test["Ticker"].values,
            "split": label,
            "horizon": horizon,
            "model": m_name,
            "signal_score": score.astype(np.float32),
            "y_prob": prob.astype(np.float32),
            "y_pred_dir": pred_dir.astype(np.int8),
            "fwd_return": df_test[r_col].values.astype(np.float32),
            "fwd_cs_excess": df_test[cs_col].values.astype(np.float32),
        }))

    return res_rows, pred_frames


def main():
    t0 = time.time()
    logger.info("=" * 70)
    logger.info("UPGRADED MODEL TRAINING & ABLATION (Walk-Forward, Strict Purge+Embargo)")
    logger.info("=" * 70)

    with open(CONFIG_PATH) as f:
        cfg = yaml.safe_load(f)
    splits_cfg = cfg["walk_forward"]["splits"]
    horizons = cfg["horizons"]
    benchmark = cfg["data"]["benchmark"]

    df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    with open(FEAT_LIST_PATH) as f:
        feature_cols = [l.strip() for l in f if l.strip()]

    base36_cols = [
        c for c in feature_cols
        if any(c.startswith(p) for p in BASE36_PREFIXES) and not c.startswith("cs_")
    ]
    logger.info("Loaded %d features (base36 legacy-key ablation subset: %d actual features) | horizons: %s",
                len(feature_cols), len(base36_cols), horizons)

    df_stocks = df[df["Ticker"] != benchmark].copy().reset_index(drop=True)
    all_dates_unique = np.unique(df_stocks["Date"].values.astype("datetime64[ns]"))

    all_res = []
    all_preds = []
    for split_cfg in splits_cfg:
        for h in horizons:
            ts = time.time()
            res_rows, pred_frames = run_split_horizon(
                df_stocks, all_dates_unique, feature_cols, base36_cols, split_cfg, h
            )
            all_res.extend(res_rows)
            all_preds.extend(pred_frames)
            ens_r = [r for r in res_rows if r["model"] == "Ensemble_CS"][0]
            b36_r = [r for r in res_rows if r["model"] == "XGB_Cls_Base36"][0]
            logger.info(
                "  %-13s h=%2dd | Base36 IC=%+.4f AUC=%.4f | Ens IC=%+.4f AUC_cs=%.4f | %.1fs",
                split_cfg["label"], h, b36_r["cs_ic"], b36_r["auc_raw"],
                ens_r["cs_ic"], ens_r["auc_cs"], time.time() - ts,
            )

    res_df = pd.DataFrame(all_res)
    preds_df = pd.concat(all_preds, ignore_index=True)

    res_df.to_csv(OUT_DIR / "results_all_splits.csv", index=False)
    preds_df.to_csv(OUT_DIR / "predictions_all_splits.csv", index=False)

    # Pooled OOS summary (split_1..5 dev, split_6 holdout, and all 6)
    summary_rows = []
    for (h, m), g in preds_df.groupby(["horizon", "model"]):
        ic_all, rt_all = compute_cs_ic(g, "signal_score", "fwd_return")
        g_dev = g[g["split"] != "split_6_final"]
        g_hld = g[g["split"] == "split_6_final"]
        ic_dev, rt_dev = compute_cs_ic(g_dev, "signal_score", "fwd_return")
        ic_hld, rt_hld = compute_cs_ic(g_hld, "signal_score", "fwd_return")
        rm = res_df[(res_df["horizon"] == h) & (res_df["model"] == m)]
        splits_pos = int((rm["cs_ic"] > 0).sum())
        summary_rows.append({
            "horizon": h,
            "model": m,
            "cs_ic_all": round(ic_all, 4),
            "adj_t_all": round(rt_all / np.sqrt(h), 2),
            "cs_ic_20_24": round(ic_dev, 4),
            "cs_ic_25H1": round(ic_hld, 4),
            "splits_pos": f"{splits_pos}/6",
            "auc_raw": round(rm["auc_raw"].mean(), 4),
            "auc_cs": round(rm["auc_cs"].mean(), 4),
            "acc_raw": round(rm["acc_raw"].mean(), 4),
            "log_loss": round(rm["log_loss"].mean(), 4) if rm["log_loss"].notna().any() else np.nan,
        })
    sum_df = pd.DataFrame(summary_rows).sort_values(["horizon", "cs_ic_all"], ascending=[True, False])
    sum_df.to_csv(OUT_DIR / "model_summary.csv", index=False)

    logger.info("=" * 70)
    logger.info("POOLED OUT-OF-SAMPLE SUMMARY (sorted by CS-IC per horizon)")
    for h in horizons:
        logger.info("\n--- Horizon %dd ---\n%s",
                    h, sum_df[sum_df["horizon"] == h].to_string(index=False))
    logger.info("Total runtime: %.1fs | Saved to %s", time.time() - t0, OUT_DIR)


if __name__ == "__main__":
    main()
