"""
rq4_leakage_ablation.py — Direct Decoupled Empirical Measurement of Leakage Impact (RQ4)
Project: Horizon- and Regime-Specific ML for Stock Return Prediction (NSE)

  Directly compares FIVE validation protocols on identical features (75) and
  fixed-hyperparameter models (LogReg, RF, XGB_Cls; fixed 200 trees, NO early
  stopping or inner_tr split) across horizons [1, 5, 10, 20]:
    1. Random_5Fold_CV          : Shuffled 5-fold CV (full 2015–2025, future
                                  mixing + overlapping labels + full-sample scaler).
    2. Random_5Fold_Matched_OOS : Shuffled 5-fold CV restricted strictly to the
                                  2020–2025 H1 OOS period (removes date-range
                                  confound vs walk-forward; keeps future mixing).
    3. Unpurged_WF_ScalerLeak   : Expanding walk-forward (2020–2025 H1) with NO
                                  purge/embargo AND full train+test imputer/scaler.
    4. Unpurged_WF_CleanScaler  : Expanding walk-forward with NO purge/embargo,
                                  train-only imputer/scaler (isolates pure purge/embargo).
    5. Purged_Embargo_WF        : Strict h+1 unique-date purge + 5-day embargo;
                                  median imputer & StandardScaler fitted on train ONLY.

  Saves:
    - results/tables/rq4_leakage_ablation.csv         (summary means, SDs, paired p-values)
    - results/tables/rq4_leakage_ablation_splits.csv  (raw per-fold / per-split metrics)
    - results/tables/rq4_summary.json                 (unrounded aggregate stats across all 12 pairs)
"""

from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data/processed/features_targets.csv"
FEAT_PATH = ROOT / "data/processed/feature_list.txt"
CFG_PATH = ROOT / "configs/experiment.yaml"
OUT_CSV = ROOT / "results/tables/rq4_leakage_ablation.csv"
OUT_SPLITS_CSV = ROOT / "results/tables/rq4_leakage_ablation_splits.csv"
OUT_BOUNDARY_CSV = ROOT / "results/tables/rq4_boundary_effect.csv"
OUT_SUMMARY_JSON = ROOT / "results/tables/rq4_summary.json"

SEED = 42
EMBARGO_DAYS = 5
WF_PROTOCOLS = ["Unpurged_WF_ScalerLeak", "Unpurged_WF_CleanScaler", "Purged_Embargo_WF"]
ALL_PROTOCOLS = ["Random_5Fold_CV", "Random_5Fold_Matched_OOS", "Date_GroupKFold_OOS"] + WF_PROTOCOLS


def impute_and_scale(X_tr_raw: np.ndarray, X_te_raw: np.ndarray, fit_on_all: bool = False):
    ref = np.vstack([X_tr_raw, X_te_raw]) if fit_on_all else X_tr_raw
    ref = np.where(np.isfinite(ref), ref, np.nan)
    meds = np.nanmedian(ref, axis=0)
    meds = np.where(np.isfinite(meds), meds, 0.0)

    def _imp(A):
        A = np.where(np.isfinite(A), A, np.nan)
        return np.where(np.isfinite(A), A, meds)

    tr_i = _imp(X_tr_raw)
    te_i = _imp(X_te_raw)
    sc = StandardScaler()
    sc.fit(np.vstack([tr_i, te_i]) if fit_on_all else tr_i)
    return np.clip(sc.transform(tr_i), -5.0, 5.0), np.clip(sc.transform(te_i), -5.0, 5.0)


def compute_cs_ic(dates, scores, rets) -> float:
    df = pd.DataFrame({"d": dates, "s": scores, "r": rets}).dropna()
    if len(df) < 10:
        return np.nan
    rs = df.groupby("d")["s"].rank()
    rr = df.groupby("d")["r"].rank()
    t = pd.DataFrame({"d": df["d"].values, "rs": rs.values, "rr": rr.values})
    ds = t["rs"] - t.groupby("d")["rs"].transform("mean")
    dr = t["rr"] - t.groupby("d")["rr"].transform("mean")
    t["num"] = ds * dr
    t["ds2"] = ds * ds
    t["dr2"] = dr * dr
    agg = t.groupby("d")[["num", "ds2", "dr2"]].sum()
    denom = np.sqrt(agg["ds2"] * agg["dr2"])
    ics = (agg["num"] / denom.replace(0, np.nan)).dropna()
    return float(ics.mean()) if len(ics) >= 5 else np.nan


def get_models():
    return {
        "LogReg_Raw": lambda: LogisticRegression(C=0.05, max_iter=1000, solver="lbfgs", random_state=SEED),
        "RF_Raw": lambda: RandomForestClassifier(
            n_estimators=200, max_depth=5, min_samples_leaf=80, max_features="sqrt", n_jobs=-1, random_state=SEED
        ),
        "XGB_Cls_Raw": lambda: XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.03, subsample=0.75, colsample_bytree=0.7,
            min_child_weight=80, reg_alpha=0.5, reg_lambda=5.0, eval_metric="logloss",
            random_state=SEED, n_jobs=-1, verbosity=0,
        ),
    }


def eval_fold(model_fn, X_tr, y_tr, X_te, y_te, te_dates, te_rets):
    mdl = model_fn()
    mdl.fit(X_tr, y_tr)
    pr = np.clip(mdl.predict_proba(X_te)[:, 1], 1e-6, 1 - 1e-6)
    return {
        "auc_raw": float(roc_auc_score(y_te, pr)),
        "acc_raw": float(accuracy_score(y_te, (pr >= 0.5).astype(int))),
        "log_loss": float(log_loss(y_te, pr)),
        "cs_ic": float(compute_cs_ic(te_dates, pr - 0.5, te_rets)),
    }


def main():
    logger.info("=" * 72)
    logger.info("RQ4 DECOUPLED LEAKAGE ABLATION (6 protocols + boundary-window diagnostic)")
    logger.info("=" * 72)

    with open(CFG_PATH) as f:
        cfg = yaml.safe_load(f)
    splits = cfg["walk_forward"]["splits"]
    horizons = cfg["horizons"]
    bench = cfg["data"]["benchmark"]

    df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    with open(FEAT_PATH) as f:
        feat_cols = [l.strip() for l in f if l.strip()]

    stk = df[df["Ticker"] != bench].sort_values(["Date", "Ticker"]).reset_index(drop=True)
    all_dates = np.sort(np.unique(stk["Date"].values.astype("datetime64[ns]")))
    model_fns = get_models()
    split_rows = []
    boundary_rows = []

    for h in horizons:
        r_col = f"fwd_return_{h}d"
        y_col = f"fwd_label_{h}d"
        sub = stk[stk[r_col].notna() & stk[y_col].notna()].reset_index(drop=True)
        X_all = sub[feat_cols].values.astype(np.float64)
        y_all = sub[y_col].values.astype(int)
        d_all = sub["Date"].values
        ret_all = sub[r_col].values

        # Protocol 1: Shuffled 5-Fold CV (full 2015–2025 sample)
        kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
        for m_name, m_fn in model_fns.items():
            for fold_idx, (tr_i, te_i) in enumerate(kf.split(X_all), 1):
                X_tr, X_te = impute_and_scale(X_all[tr_i], X_all[te_i], fit_on_all=True)
                met = eval_fold(m_fn, X_tr, y_all[tr_i], X_te, y_all[te_i], d_all[te_i], ret_all[te_i])
                split_rows.append({"horizon": h, "model": m_name, "protocol": "Random_5Fold_CV", "fold": f"fold_{fold_idx}", **met})

        # Protocol 2: Shuffled 5-Fold CV matched strictly to 2020–2025 H1 OOS period
        oos_mask = (sub["Date"] >= pd.Timestamp("2020-01-01")).values
        X_oos = X_all[oos_mask]
        y_oos = y_all[oos_mask]
        d_oos = d_all[oos_mask]
        ret_oos = ret_all[oos_mask]
        for m_name, m_fn in model_fns.items():
            for fold_idx, (tr_i, te_i) in enumerate(kf.split(X_oos), 1):
                X_tr, X_te = impute_and_scale(X_oos[tr_i], X_oos[te_i], fit_on_all=True)
                met = eval_fold(m_fn, X_tr, y_oos[tr_i], X_te, y_oos[te_i], d_oos[te_i], ret_oos[te_i])
                split_rows.append({"horizon": h, "model": m_name, "protocol": "Random_5Fold_Matched_OOS", "fold": f"fold_{fold_idx}", **met})

        # Protocol 3: Shuffled Date-Grouped 5-Fold CV on 2020–2025 H1 OOS
        # (blocks same-date cross-stock mkt_* leakage while keeping temporal/overlap mixing)
        uniq_oos_d = np.unique(d_oos)
        rng_d = np.random.default_rng(SEED)
        perm_d = rng_d.permutation(uniq_oos_d)
        date_folds = np.array_split(perm_d, 5)
        for m_name, m_fn in model_fns.items():
            for fold_idx, te_dates_arr in enumerate(date_folds, 1):
                te_m_g = np.isin(d_oos, te_dates_arr)
                tr_m_g = ~te_m_g
                X_tr, X_te = impute_and_scale(X_oos[tr_m_g], X_oos[te_m_g], fit_on_all=True)
                met = eval_fold(m_fn, X_tr, y_oos[tr_m_g], X_te, y_oos[te_m_g], d_oos[te_m_g], ret_oos[te_m_g])
                split_rows.append({"horizon": h, "model": m_name, "protocol": "Date_GroupKFold_OOS", "fold": f"fold_{fold_idx}", **met})

        # Protocols 4-6: Walk-forward (decoupling scaler leak vs purge/embargo)
        wf_preds_cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for proto in WF_PROTOCOLS:
            for m_name, m_fn in model_fns.items():
                for sc in splits:
                    tr_start = pd.Timestamp(sc["train_start"])
                    te_start = pd.Timestamp(sc["test_start"])
                    te_end = pd.Timestamp(sc["test_end"])
                    if proto in ("Unpurged_WF_ScalerLeak", "Unpurged_WF_CleanScaler"):
                        tr_end = pd.Timestamp(sc["train_end"])
                        tr_mask = (sub["Date"] >= tr_start) & (sub["Date"] <= tr_end)
                    else:
                        ts_pos = int(np.searchsorted(all_dates, np.datetime64(te_start, "ns"), side="left"))
                        emb_pos = max(ts_pos - h - 1 - EMBARGO_DAYS, 0)
                        emb_cut = pd.Timestamp(all_dates[emb_pos])
                        tr_mask = (sub["Date"] >= tr_start) & (sub["Date"] <= emb_cut)
                    te_mask = (sub["Date"] >= te_start) & (sub["Date"] <= te_end)
                    fit_all = proto == "Unpurged_WF_ScalerLeak"
                    X_tr, X_te = impute_and_scale(X_all[tr_mask], X_all[te_mask], fit_on_all=fit_all)
                    mdl = m_fn()
                    mdl.fit(X_tr, y_all[tr_mask])
                    pr = np.clip(mdl.predict_proba(X_te)[:, 1], 1e-6, 1 - 1e-6)
                    met = {
                        "auc_raw": float(roc_auc_score(y_all[te_mask], pr)),
                        "acc_raw": float(accuracy_score(y_all[te_mask], (pr >= 0.5).astype(int))),
                        "log_loss": float(log_loss(y_all[te_mask], pr)),
                        "cs_ic": float(compute_cs_ic(d_all[te_mask], pr - 0.5, ret_all[te_mask])),
                    }
                    split_rows.append({"horizon": h, "model": m_name, "protocol": proto, "fold": sc["label"], **met})
                    if proto in ("Unpurged_WF_CleanScaler", "Purged_Embargo_WF"):
                        wf_preds_cache[(proto, m_name, sc["label"])] = (d_all[te_mask], y_all[te_mask], pr, ret_all[te_mask])

        # Boundary-window diagnostic: first h trading dates after boundary vs interior days
        for m_name in model_fns.keys():
            for zone in ("boundary_first_h", "interior_rest"):
                y_u, p_u, d_u, r_u = [], [], [], []
                y_c, p_c, d_c, r_c = [], [], [], []
                for sc in splits:
                    du, yu, pu, ru = wf_preds_cache[("Unpurged_WF_CleanScaler", m_name, sc["label"])]
                    dc, yc, pc, rc = wf_preds_cache[("Purged_Embargo_WF", m_name, sc["label"])]
                    uniq_sp = np.sort(np.unique(du))
                    bnd_dates = uniq_sp[: min(h, len(uniq_sp))]
                    msk = np.isin(du, bnd_dates) if zone == "boundary_first_h" else ~np.isin(du, bnd_dates)
                    if msk.sum() > 0:
                        d_u.append(du[msk]); y_u.append(yu[msk]); p_u.append(pu[msk]); r_u.append(ru[msk])
                        d_c.append(dc[msk]); y_c.append(yc[msk]); p_c.append(pc[msk]); r_c.append(rc[msk])
                yu_a, pu_a = np.concatenate(y_u), np.concatenate(p_u)
                yc_a, pc_a = np.concatenate(y_c), np.concatenate(p_c)
                auc_u = float(roc_auc_score(yu_a, pu_a)) if len(np.unique(yu_a)) > 1 else np.nan
                auc_c = float(roc_auc_score(yc_a, pc_a)) if len(np.unique(yc_a)) > 1 else np.nan
                ic_u = float(compute_cs_ic(np.concatenate(d_u), pu_a - 0.5, np.concatenate(r_u)))
                ic_c = float(compute_cs_ic(np.concatenate(d_c), pc_a - 0.5, np.concatenate(r_c)))
                boundary_rows.append({
                    "horizon": int(h), "model": m_name, "zone": zone, "n_rows": int(len(yu_a)),
                    "n_dates": int(len(np.unique(np.concatenate(d_u)))),
                    "unpurged_clean_auc": round(auc_u, 4), "purged_clean_auc": round(auc_c, 4),
                    "auc_diff_unpurged_minus_purged": round(auc_u - auc_c, 4),
                    "unpurged_clean_ic": round(ic_u, 4), "purged_clean_ic": round(ic_c, 4),
                    "ic_diff_unpurged_minus_purged": round(ic_u - ic_c, 4),
                })
        logger.info("Completed horizon %dd", h)

    sp_df = pd.DataFrame(split_rows)
    sp_df.to_csv(OUT_SPLITS_CSV, index=False)
    bnd_df = pd.DataFrame(boundary_rows)
    bnd_df.to_csv(OUT_BOUNDARY_CSV, index=False)
    logger.info("Saved %s (%d rows)", OUT_BOUNDARY_CSV, len(bnd_df))

    # Summary with mean, std, and paired t-test vs Purged_Embargo_WF (for WF protocols)
    sum_rows = []
    for (h, m_name, proto), g in sp_df.groupby(["horizon", "model", "protocol"]):
        row = {
            "horizon": int(h),
            "model": m_name,
            "protocol": proto,
            "n_folds": len(g),
            "auc_raw": round(float(g["auc_raw"].mean()), 4),
            "auc_std": round(float(g["auc_raw"].std(ddof=1)), 4),
            "acc_raw": round(float(g["acc_raw"].mean()), 4),
            "log_loss": round(float(g["log_loss"].mean()), 4),
            "cs_ic": round(float(g["cs_ic"].mean()), 4),
            "cs_ic_std": round(float(g["cs_ic"].std(ddof=1)), 4),
            "paired_auc_delta_vs_clean": np.nan,
            "paired_auc_p_vs_clean": np.nan,
            "paired_ic_delta_vs_clean": np.nan,
            "paired_ic_p_vs_clean": np.nan,
        }
        if proto in ("Unpurged_WF_ScalerLeak", "Unpurged_WF_CleanScaler"):
            cln = sp_df[(sp_df["horizon"] == h) & (sp_df["model"] == m_name) & (sp_df["protocol"] == "Purged_Embargo_WF")].sort_values("fold")
            cur = g.sort_values("fold")
            d_auc = cur["auc_raw"].values - cln["auc_raw"].values
            d_ic = cur["cs_ic"].values - cln["cs_ic"].values
            row["paired_auc_delta_vs_clean"] = round(float(d_auc.mean()), 4)
            row["paired_auc_p_vs_clean"] = round(float(stats.ttest_1samp(d_auc, 0.0).pvalue), 4) if d_auc.std(ddof=1) > 0 else 1.0
            row["paired_ic_delta_vs_clean"] = round(float(d_ic.mean()), 4)
            row["paired_ic_p_vs_clean"] = round(float(stats.ttest_1samp(d_ic, 0.0).pvalue), 4) if d_ic.std(ddof=1) > 0 else 1.0
        sum_rows.append(row)

    res = pd.DataFrame(sum_rows)
    proto_ord = {p: i for i, p in enumerate(ALL_PROTOCOLS)}
    res["_po"] = res["protocol"].map(proto_ord)
    res = res.sort_values(["horizon", "model", "_po"]).drop(columns=["_po"]).reset_index(drop=True)
    res.to_csv(OUT_CSV, index=False)
    logger.info("Saved %s (%d rows) and %s (%d rows)", OUT_CSV, len(res), OUT_SPLITS_CSV, len(sp_df))

    # Compute exact unrounded aggregate stats across all 12 (horizon, model) pairs
    agg_summary = {}
    for pr in ("Random_5Fold_CV", "Random_5Fold_Matched_OOS", "Date_GroupKFold_OOS"):
        d_auc_list, d_ic_list = [], []
        for (h, m_name), g in sp_df[sp_df["protocol"] == pr].groupby(["horizon", "model"]):
            cln = sp_df[(sp_df["horizon"] == h) & (sp_df["model"] == m_name) & (sp_df["protocol"] == "Purged_Embargo_WF")]
            d_auc_list.append(float(g["auc_raw"].mean() - cln["auc_raw"].mean()))
            d_ic_list.append(float(g["cs_ic"].mean() - cln["cs_ic"].mean()))
        da = np.array(d_auc_list)
        di = np.array(d_ic_list)
        agg_summary[pr] = {
            "auc_diff_min": round(float(da.min()), 4),
            "auc_diff_max": round(float(da.max()), 4),
            "auc_diff_mean": round(float(da.mean()), 4),
            "ic_diff_min": round(float(di.min()), 4),
            "ic_diff_max": round(float(di.max()), 4),
            "ic_diff_mean": round(float(di.mean()), 4),
        }
        logger.info(
            "ALL-12 %s - Clean (unrounded) | AUC mean=%+.4f range=[%+.4f, %+.4f] | IC mean=%+.4f range=[%+.4f, %+.4f]",
            pr, da.mean(), da.min(), da.max(), di.mean(), di.min(), di.max(),
        )

    for pr in ("Unpurged_WF_ScalerLeak", "Unpurged_WF_CleanScaler"):
        d_auc_list, d_ic_list = [], []
        for (h, m_name), g in sp_df[sp_df["protocol"] == pr].groupby(["horizon", "model"]):
            cln = sp_df[(sp_df["horizon"] == h) & (sp_df["model"] == m_name) & (sp_df["protocol"] == "Purged_Embargo_WF")].sort_values("fold")
            cur = g.sort_values("fold")
            d_auc_list.append(float((cur["auc_raw"].values - cln["auc_raw"].values).mean()))
            d_ic_list.append(float((cur["cs_ic"].values - cln["cs_ic"].values).mean()))
        da = np.array(d_auc_list)
        di = np.array(d_ic_list)
        agg_summary[pr] = {
            "auc_mean": round(float(da.mean()), 4),
            "auc_median": round(float(np.median(da)), 4),
            "auc_neg_count": int((da < 0).sum()),
            "auc_min": round(float(da.min()), 4),
            "auc_max": round(float(da.max()), 4),
            "ic_mean": round(float(di.mean()), 4),
            "ic_median": round(float(np.median(di)), 4),
            "ic_neg_count": int((di < 0).sum()),
            "ic_min": round(float(di.min()), 4),
            "ic_max": round(float(di.max()), 4),
        }
        logger.info(
            "ALL-12 %s - Clean (unrounded) | AUC mean=%+.4f median=%+.4f neg=%d/12 range=[%+.4f, %+.4f] | IC mean=%+.4f median=%+.4f neg=%d/12 range=[%+.4f, %+.4f]",
            pr, da.mean(), np.median(da), int((da < 0).sum()), da.min(), da.max(),
            di.mean(), np.median(di), int((di < 0).sum()), di.min(), di.max(),
        )

    with open(OUT_SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(agg_summary, f, indent=2)
    logger.info("Saved %s", OUT_SUMMARY_JSON)


if __name__ == "__main__":
    main()
