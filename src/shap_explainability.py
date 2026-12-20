"""
shap_explainability.py — SHAP Feature Importance & Stability
Project: Horizon- and Regime-Specific ML for Stock Return Prediction
Market: Indian Equity (NSE) exclusively

Assumption (logged): SHAP computed locally (not Kaggle) because dataset fits
in memory and training is fast enough (~5-10 min total). This is a deviation
from the Kaggle-only protocol for heavy compute, made explicitly here.

Analyses:
  - Re-trains XGBoost (same frozen hyperparams from models.yaml) per split × horizon
  - SHAP TreeExplainer on TEST data only (no leakage)
  - Reports global + per-regime feature importance
  - Cross-split stability: Spearman r, Kendall's W (answers RQ6)

Usage:
    python src/shap_explainability.py
"""
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT  = Path(__file__).resolve().parent.parent
CONFIG_PATH   = PROJECT_ROOT / "configs" / "experiment.yaml"
MODELS_PATH   = PROJECT_ROOT / "configs" / "models.yaml"
DATA_PATH     = PROJECT_ROOT / "data" / "processed" / "features_targets.csv"
FEAT_LIST     = PROJECT_ROOT / "data" / "processed" / "feature_list.txt"
RESULTS_DIR   = PROJECT_ROOT / "results" / "tables"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED  = 42
TRADING_DAYS = 252
EMBARGO_DAYS = 5


# ── Helpers ───────────────────────────────────────────────────────────────────
def get_purge_embargo_cutoff(all_dates_unique, test_start, horizon, embargo_days=EMBARGO_DAYS):
    """
    Strictly purge `horizon + 1` trading days before test_start so no training
    target uses Close[test_start], then pull back an additional `embargo_days`.
    """
    ts_np = np.datetime64(pd.Timestamp(test_start), "ns")
    idx = np.searchsorted(all_dates_unique, ts_np, side="left")
    purge_idx = max(idx - horizon - 1, 0)
    embargo_idx = max(purge_idx - embargo_days, 0)
    return pd.Timestamp(all_dates_unique[purge_idx]), pd.Timestamp(all_dates_unique[embargo_idx])


def get_internal_val_split(df_train, horizon, val_frac=0.10, embargo_days=EMBARGO_DAYS):
    """
    Chronological internal train/val split with horizon purge + embargo
    so XGBoost early stopping never touches test data or overlapping labels.
    """
    uniq_dates = np.sort(df_train["Date"].unique())
    n_val_dates = max(int(len(uniq_dates) * val_frac), 20)
    val_start = pd.Timestamp(uniq_dates[-n_val_dates])
    _, inner_cutoff = get_purge_embargo_cutoff(uniq_dates, val_start, horizon, embargo_days)
    inner_train = df_train[df_train["Date"] <= inner_cutoff]
    inner_val = df_train[df_train["Date"] >= val_start]
    return inner_train, inner_val


def impute_with_medians(X_raw: np.ndarray, medians: np.ndarray) -> np.ndarray:
    arr = np.where(np.isfinite(X_raw), X_raw, np.nan)
    return np.where(np.isfinite(arr), arr, medians)


def fit_median_imputer(X_raw: np.ndarray) -> np.ndarray:
    arr = np.where(np.isfinite(X_raw), X_raw, np.nan)
    meds = np.nanmedian(arr, axis=0)
    return np.where(np.isfinite(meds), meds, 0.0)


def spearman_r(a, b):
    from scipy import stats
    return stats.spearmanr(a, b).correlation


def kendalls_w(values_matrix):
    """Tie-corrected Kendall's W using average ranks (descending importance)."""
    from scipy import stats
    mat = np.asarray(values_matrix, dtype=np.float64)
    rank_matrix = np.array([stats.rankdata(-row, method="average") for row in mat])
    m, n = rank_matrix.shape
    t_sum = 0.0
    for row in rank_matrix:
        _, counts = np.unique(row, return_counts=True)
        t_sum += float(np.sum(counts ** 3 - counts))
    S = float(np.sum((rank_matrix.sum(axis=0) - m * (n + 1) / 2.0) ** 2))
    denom = m ** 2 * (n ** 3 - n) - m * t_sum
    W = (12.0 * S / denom) if denom > 0 else 0.0
    chi2 = m * (n - 1) * W
    p = 1.0 - stats.chi2.cdf(chi2, df=n - 1)
    return round(float(W), 4), round(float(chi2), 4), round(float(p), 4)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    logger.info("=" * 60)
    logger.info("STAGE 10 — SHAP Feature Importance & Stability")
    logger.info("NOTE: Running locally (not Kaggle) — see module docstring.")
    logger.info("=" * 60)

    # ── Lazy imports (heavy) ─────────────────────────────────────────────
    try:
        import shap
        from xgboost import XGBClassifier
        from sklearn.preprocessing import StandardScaler
    except ImportError as e:
        logger.error("Missing package: %s.  Run: pip install shap xgboost scikit-learn", e)
        raise

    # ── Load config ──────────────────────────────────────────────────────
    with open(CONFIG_PATH) as f:
        exp_cfg = yaml.safe_load(f)
    with open(MODELS_PATH) as f:
        mdl_cfg = yaml.safe_load(f)

    splits_cfg   = exp_cfg["walk_forward"]["splits"]
    horizons     = exp_cfg["horizons"]         # [1, 5, 10, 20]
    benchmark    = exp_cfg["data"]["benchmark"]  # ^NSEI
    xgb_raw      = mdl_cfg["xgboost"]
    # Clean XGB params (keep eval_metric & early_stopping_rounds when supported)
    early_stopping = xgb_raw.get("early_stopping_rounds", 30)
    xgb_params = {k: v for k, v in xgb_raw.items()
                  if k not in ("use_label_encoder", "early_stopping_rounds")}
    xgb_params["random_state"] = RANDOM_SEED
    xgb_params["n_jobs"]       = -1
    xgb_params["eval_metric"]  = xgb_raw.get("eval_metric", "logloss")

    # ── Load data ─────────────────────────────────────────────────────────
    logger.info("Loading features_targets.csv...")
    df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    with open(FEAT_LIST) as f:
        feature_cols = [l.strip() for l in f if l.strip()]

    df_stocks = df[df["Ticker"] != benchmark].copy().reset_index(drop=True)
    # Deduplicated sorted unique trading dates (bug fix: avoids counting ticker rows as days)
    all_dates = np.sort(df_stocks["Date"].values.astype("datetime64[ns]"))
    all_dates = np.unique(all_dates)

    logger.info("Stocks df: %s  Features: %d", df_stocks.shape, len(feature_cols))

    REGIME_NAMES = {0: "Low", 1: "Medium", 2: "High"}

    imp_by_split       = []   # early-stopped XGB (raw direction) importance per split × horizon
    imp_by_split_fixed = []   # fixed-150-tree (raw direction) sensitivity (prevents early-stop collapse)
    imp_by_split_cs    = []   # fixed-150-tree (CS excess direction: fwd_cs_label_{h}d)
    diag_rows          = []   # tree count, nonzero features, total mass per split
    regime_imp         = []   # importance per split × horizon × regime (raw FX150)
    regime_imp_cs      = []   # importance per split × horizon × regime (CS FX150)

    total   = len(splits_cfg) * len(horizons)
    combo   = 0

    for split_cfg in splits_cfg:
        label       = split_cfg["label"]
        train_start = pd.Timestamp(split_cfg["train_start"])
        test_start  = pd.Timestamp(split_cfg["test_start"])
        test_end    = pd.Timestamp(split_cfg["test_end"])
        regime_col  = f"regime_{label}"

        for horizon in horizons:
            combo += 1
            t0         = time.time()
            target_col = f"fwd_label_{horizon}d"
            logger.info("[%d/%d] %s  h=%dd", combo, total, label, horizon)

            # Strict purge + embargo on unique trading dates
            purge_cutoff, embargo_cutoff = get_purge_embargo_cutoff(
                all_dates, test_start, horizon, EMBARGO_DAYS
            )

            train_mask = (
                (df_stocks["Date"] >= train_start) &
                (df_stocks["Date"] <= embargo_cutoff) &
                df_stocks[target_col].notna()
            )
            test_mask = (
                (df_stocks["Date"] >= test_start) &
                (df_stocks["Date"] <= test_end) &
                df_stocks[target_col].notna()
            )

            df_train = df_stocks[train_mask].copy()
            df_test  = df_stocks[test_mask].copy()

            if len(df_train) < 100 or len(df_test) < 10:
                logger.warning("  SKIP — insufficient rows")
                continue

            # Median-impute + scale STRICTLY on training data (fixes zero-imputation outliers)
            meds_tr    = fit_median_imputer(df_train[feature_cols].values.astype(np.float64))
            X_train    = impute_with_medians(df_train[feature_cols].values.astype(np.float64), meds_tr)
            X_test     = impute_with_medians(df_test[feature_cols].values.astype(np.float64), meds_tr)
            y_train    = df_train[target_col].values

            scaler      = StandardScaler()
            X_train_sc  = scaler.fit_transform(X_train)
            X_test_sc   = scaler.transform(X_test)

            # Chronological purged internal val split for early stopping (median fit on inner_tr)
            inner_tr, inner_va = get_internal_val_split(df_train, horizon)
            meds_itr = fit_median_imputer(inner_tr[feature_cols].values.astype(np.float64))
            sc_itr   = StandardScaler()
            X_itr_sc = sc_itr.fit_transform(impute_with_medians(inner_tr[feature_cols].values.astype(np.float64), meds_itr))
            y_itr    = inner_tr[target_col].values
            X_iva_sc = sc_itr.transform(impute_with_medians(inner_va[feature_cols].values.astype(np.float64), meds_itr))
            y_iva    = inner_va[target_col].values
            X_te_itr = sc_itr.transform(impute_with_medians(df_test[feature_cols].values.astype(np.float64), meds_itr))

            # (A) Early-stopped XGBoost (logs collapse diagnostics honestly!)
            model = XGBClassifier(**xgb_params, early_stopping_rounds=early_stopping)
            model.fit(X_itr_sc, y_itr, eval_set=[(X_iva_sc, y_iva)], verbose=False)
            best_iter = int(getattr(model, "best_iteration", -1)) + 1
            shap_vals = shap.TreeExplainer(model).shap_values(X_te_itr)
            mean_abs  = np.abs(shap_vals).mean(axis=0)
            imp_row = {"split": label, "horizon": horizon}
            imp_row.update(dict(zip(feature_cols, mean_abs.tolist())))
            imp_by_split.append(imp_row)

            # (B) Fixed conservative 150-tree XGBoost on full purged train (raw direction)
            # Matches configs/models.yaml -> track_a_reference.fixed_xgb_shap verbatim
            fixed_params = dict(xgb_params)
            fixed_params["n_estimators"] = 150
            fixed_params["max_depth"] = 3
            fixed_params["learning_rate"] = 0.03
            fixed_params["subsample"] = 0.8
            fixed_params["colsample_bytree"] = 0.8
            fixed_params["reg_alpha"] = 0.1
            fixed_params["reg_lambda"] = 5.0
            fixed_params["min_child_weight"] = 80
            model_fx = XGBClassifier(**fixed_params)
            model_fx.fit(X_train_sc, y_train, verbose=False)
            shap_fx     = shap.TreeExplainer(model_fx).shap_values(X_test_sc)
            mean_abs_fx = np.abs(shap_fx).mean(axis=0)
            imp_fx_row  = {"split": label, "horizon": horizon}
            imp_fx_row.update(dict(zip(feature_cols, mean_abs_fx.tolist())))
            imp_by_split_fixed.append(imp_fx_row)

            # (C) Fixed conservative 150-tree XGBoost on cross-sectional excess target (fwd_cs_label_{h}d)
            cs_target_col = f"fwd_cs_label_{horizon}d"
            cs_valid_tr = df_train[cs_target_col].notna().values
            y_train_cs = df_train.loc[cs_valid_tr, cs_target_col].values.astype(int)
            model_cs = XGBClassifier(**fixed_params)
            model_cs.fit(X_train_sc[cs_valid_tr], y_train_cs, verbose=False)
            shap_cs     = shap.TreeExplainer(model_cs).shap_values(X_test_sc)
            mean_abs_cs = np.abs(shap_cs).mean(axis=0)
            imp_cs_row  = {"split": label, "horizon": horizon}
            imp_cs_row.update(dict(zip(feature_cols, mean_abs_cs.tolist())))
            imp_by_split_cs.append(imp_cs_row)

            diag_rows.append({
                "split": label, "horizon": horizon,
                "es_n_trees": best_iter,
                "es_nonzero_feats": int((mean_abs > 0).sum()),
                "es_total_mass": round(float(mean_abs.sum()), 5),
                "fx150_n_trees": 150,
                "fx150_nonzero_feats": int((mean_abs_fx > 0).sum()),
                "fx150_total_mass": round(float(mean_abs_fx.sum()), 5),
                "cs150_n_trees": 150,
                "cs150_nonzero_feats": int((mean_abs_cs > 0).sum()),
                "cs150_total_mass": round(float(mean_abs_cs.sum()), 5),
            })

            # Per-regime importance from un-collapsed fixed-150 models (raw & CS)
            if regime_col in df_test.columns:
                for rid, rname in REGIME_NAMES.items():
                    rmask = df_test[regime_col].values == rid
                    if rmask.sum() < 5:
                        continue
                    reg_shap = np.abs(shap_fx[rmask]).mean(axis=0)
                    reg_row  = {
                        "split": label, "horizon": horizon,
                        "regime": rname, "n": int(rmask.sum()),
                    }
                    reg_row.update(dict(zip(feature_cols, reg_shap.tolist())))
                    regime_imp.append(reg_row)

                    reg_shap_cs = np.abs(shap_cs[rmask]).mean(axis=0)
                    reg_row_cs = {
                        "split": label, "horizon": horizon,
                        "regime": rname, "n": int(rmask.sum()),
                    }
                    reg_row_cs.update(dict(zip(feature_cols, reg_shap_cs.tolist())))
                    regime_imp_cs.append(reg_row_cs)

            top5_idx = mean_abs_fx.argsort()[::-1][:5]
            top5     = [(feature_cols[i], round(float(mean_abs_fx[i]), 5)) for i in top5_idx]
            top5_cs  = [(feature_cols[i], round(float(mean_abs_cs[i]), 5)) for i in mean_abs_cs.argsort()[::-1][:5]]
            logger.info("  ES trees=%d (nz=%d) | FX150 (nz=%d) Top5=%s | CS150 (nz=%d) Top5=%s (%ds)",
                        best_iter, int((mean_abs > 0).sum()),
                        int((mean_abs_fx > 0).sum()), top5[:3],
                        int((mean_abs_cs > 0).sum()), top5_cs[:3], int(time.time() - t0))

    # ── Stability analysis ─────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STABILITY ANALYSIS")
    logger.info("=" * 60)

    def summarize_imp(imp_df_in: pd.DataFrame, tag: str):
        stab_rows, rank_rows = [], []
        for horizon in horizons:
            sub = imp_df_in[imp_df_in["horizon"] == horizon]
            sp_list = sub["split"].tolist()
            mat = sub[feature_cols].values
            mean_imp = sub[feature_cols].mean().sort_values(ascending=False)
            logger.info("[%s] Top-10 features (h=%dd, mean |SHAP|):", tag, horizon)
            for rank, (feat, val) in enumerate(mean_imp.head(10).items(), 1):
                logger.info("  %2d. %-30s %.6f", rank, feat, val)
            corr_vals = []
            for i in range(len(sp_list)):
                for j in range(i + 1, len(sp_list)):
                    r = spearman_r(mat[i], mat[j])
                    corr_vals.append(r)
                    stab_rows.append({"horizon": horizon, "split_a": sp_list[i], "split_b": sp_list[j], "spearman_r": round(float(r), 4)})
            mean_corr = float(np.nanmean(corr_vals)) if corr_vals else np.nan
            W, chi2, p = kendalls_w(mat)
            logger.info("  [%s] h=%dd mean_r=%.4f  Kendall's W=%.4f (tie-corr, p=%.4f)", tag, horizon, mean_corr, W, p)
            stab_rows.append({"horizon": horizon, "split_a": "ALL", "split_b": "ALL", "spearman_r": round(mean_corr, 4), "kendalls_W": W, "chi2": chi2, "p_value": p})
            for rank, (feat, val) in enumerate(mean_imp.items(), 1):
                row_d = {"feature": feat, "horizon": horizon, "mean_abs_shap": round(float(val), 6), "global_rank": rank}
                fi = feature_cols.index(feat)
                for sp_lbl, sp_row in zip(sp_list, mat):
                    row_d[f"imp_{sp_lbl}"] = round(float(sp_row[fi]), 6)
                rank_rows.append(row_d)
        return pd.DataFrame(stab_rows), pd.DataFrame(rank_rows)

    imp_df       = pd.DataFrame(imp_by_split)
    imp_fx_df    = pd.DataFrame(imp_by_split_fixed)
    imp_cs_df    = pd.DataFrame(imp_by_split_cs)
    diag_df      = pd.DataFrame(diag_rows)
    regime_df    = pd.DataFrame(regime_imp)
    regime_cs_df = pd.DataFrame(regime_imp_cs)

    # Primary outputs use un-collapsed fixed-150-tree XGBoost on exact 75-feature set;
    # CS-excess target SHAP & early-stopped outputs saved alongside for full transparency!
    stab_fx_df, feat_rank_fx_df = summarize_imp(imp_fx_df, "FX150_RAW")
    stab_cs_df, feat_rank_cs_df = summarize_imp(imp_cs_df, "FX150_CS")
    stab_es_df, feat_rank_es_df = summarize_imp(imp_df, "ES_RAW")

    def _compute_regime_corrs(rdf: pd.DataFrame) -> dict:
        """Row-count (n)-weighted cross-regime Spearman correlation across splits."""
        out = {}
        for h in horizons:
            hr = rdf[rdf["horizon"] == h]
            rc_h = {}
            for r1_name in ["Low", "Medium", "High"]:
                for r2_name in ["Low", "Medium", "High"]:
                    if r1_name >= r2_name:
                        continue
                    s1 = hr[hr["regime"] == r1_name]
                    s2 = hr[hr["regime"] == r2_name]
                    if len(s1) > 0 and len(s2) > 0:
                        w1 = s1["n"].to_numpy(dtype=np.float64)
                        w2 = s2["n"].to_numpy(dtype=np.float64)
                        v1 = np.average(s1[feature_cols].to_numpy(dtype=np.float64), axis=0, weights=w1)
                        v2 = np.average(s2[feature_cols].to_numpy(dtype=np.float64), axis=0, weights=w2)
                        rc_h[f"{r1_name}_vs_{r2_name}"] = round(float(spearman_r(v1, v2)), 4)
            out[f"{h}d"] = rc_h
        return out

    regime_corrs = _compute_regime_corrs(regime_df)
    regime_corrs_cs = _compute_regime_corrs(regime_cs_df)

    # Save outputs
    paths = {
        "shap_importance_by_split.csv":      imp_fx_df,
        "shap_importance_by_split_cs.csv":   imp_cs_df,
        "shap_importance_by_split_es.csv":   imp_df,
        "shap_importance_by_regime.csv":     regime_df,
        "shap_importance_by_regime_cs.csv":  regime_cs_df,
        "shap_stability.csv":                stab_fx_df,
        "shap_stability_cs.csv":             stab_cs_df,
        "shap_stability_es.csv":             stab_es_df,
        "feature_rankings.csv":              feat_rank_fx_df,
        "feature_rankings_cs.csv":           feat_rank_cs_df,
        "feature_rankings_es.csv":           feat_rank_es_df,
        "shap_diagnostics.csv":              diag_df,
    }
    for fname, dframe in paths.items():
        p = RESULTS_DIR / fname
        dframe.to_csv(p, index=False)
        logger.info("Saved: %s (%d rows)", p, len(dframe))

    def _get_all(df_s, h):
        row = df_s[(df_s["horizon"] == h) & (df_s["split_a"] == "ALL")]
        return row.iloc[0] if not row.empty else None

    summary = {
        "n_features": len(feature_cols),
        "primary_model": "XGBClassifier_fixed150_depth3_lr0.03_regL5_mcw80_median_imputed",
        "kendalls_W_method": "tie_corrected_average_ranks",
        "top5_features_1d": feat_rank_fx_df[feat_rank_fx_df["horizon"] == 1].head(5)[["feature", "mean_abs_shap"]].to_dict(orient="records"),
        "top5_features_5d": feat_rank_fx_df[feat_rank_fx_df["horizon"] == 5].head(5)[["feature", "mean_abs_shap"]].to_dict(orient="records"),
        "stability_spearman_1d": float(_get_all(stab_fx_df, 1)["spearman_r"]) if _get_all(stab_fx_df, 1) is not None else None,
        "stability_spearman_5d": float(_get_all(stab_fx_df, 5)["spearman_r"]) if _get_all(stab_fx_df, 5) is not None else None,
        "kendalls_W_1d": float(_get_all(stab_fx_df, 1)["kendalls_W"]) if _get_all(stab_fx_df, 1) is not None else None,
        "kendalls_W_5d": float(_get_all(stab_fx_df, 5)["kendalls_W"]) if _get_all(stab_fx_df, 5) is not None else None,
        "kendalls_W_10d": float(_get_all(stab_fx_df, 10)["kendalls_W"]) if _get_all(stab_fx_df, 10) is not None else None,
        "kendalls_W_20d": float(_get_all(stab_fx_df, 20)["kendalls_W"]) if _get_all(stab_fx_df, 20) is not None else None,
        "es_kendalls_W_1d": float(_get_all(stab_es_df, 1)["kendalls_W"]) if _get_all(stab_es_df, 1) is not None else None,
        "es_kendalls_W_5d": float(_get_all(stab_es_df, 5)["kendalls_W"]) if _get_all(stab_es_df, 5) is not None else None,
        "es_kendalls_W_10d": float(_get_all(stab_es_df, 10)["kendalls_W"]) if _get_all(stab_es_df, 10) is not None else None,
        "es_kendalls_W_20d": float(_get_all(stab_es_df, 20)["kendalls_W"]) if _get_all(stab_es_df, 20) is not None else None,
        "es_stability_spearman_1d": float(_get_all(stab_es_df, 1)["spearman_r"]) if _get_all(stab_es_df, 1) is not None else None,
        "es_stability_spearman_5d": float(_get_all(stab_es_df, 5)["spearman_r"]) if _get_all(stab_es_df, 5) is not None else None,
        "es_max_split_mass_share_5d": round(float(diag_df[diag_df["horizon"] == 5]["es_total_mass"].max() / max(diag_df[diag_df["horizon"] == 5]["es_total_mass"].sum(), 1e-12)), 3),
        "fx150_max_split_mass_share_5d": round(float(diag_df[diag_df["horizon"] == 5]["fx150_total_mass"].max() / max(diag_df[diag_df["horizon"] == 5]["fx150_total_mass"].sum(), 1e-12)), 3),
        "regime_spearman_weighting": "row_count_n_weighted",
        "regime_spearman": regime_corrs,
        "cs_top5_features_1d": feat_rank_cs_df[feat_rank_cs_df["horizon"] == 1].head(5)[["feature", "mean_abs_shap"]].to_dict(orient="records"),
        "cs_top5_features_5d": feat_rank_cs_df[feat_rank_cs_df["horizon"] == 5].head(5)[["feature", "mean_abs_shap"]].to_dict(orient="records"),
        "cs_stability_spearman_1d": float(_get_all(stab_cs_df, 1)["spearman_r"]) if _get_all(stab_cs_df, 1) is not None else None,
        "cs_stability_spearman_5d": float(_get_all(stab_cs_df, 5)["spearman_r"]) if _get_all(stab_cs_df, 5) is not None else None,
        "cs_kendalls_W_1d": float(_get_all(stab_cs_df, 1)["kendalls_W"]) if _get_all(stab_cs_df, 1) is not None else None,
        "cs_kendalls_W_5d": float(_get_all(stab_cs_df, 5)["kendalls_W"]) if _get_all(stab_cs_df, 5) is not None else None,
        "cs_kendalls_W_10d": float(_get_all(stab_cs_df, 10)["kendalls_W"]) if _get_all(stab_cs_df, 10) is not None else None,
        "cs_kendalls_W_20d": float(_get_all(stab_cs_df, 20)["kendalls_W"]) if _get_all(stab_cs_df, 20) is not None else None,
        "cs_regime_spearman": regime_corrs_cs,
    }
    with open(RESULTS_DIR / "explainability_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    logger.info("Summary JSON saved: %s", json.dumps(summary, indent=2))

    logger.info("=" * 60)
    logger.info("STAGE 10 COMPLETE")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
