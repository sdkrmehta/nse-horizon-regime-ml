"""
rq4_leakage_ablation.py — Direct Empirical Measurement of Leakage Impact (RQ4)
Project: Horizon- and Regime-Specific ML for Stock Return Prediction (NSE)

Directly compares three validation protocols on identical data, features (75),
and models (LogReg, RF, XGB_Cls) across horizons [1, 5, 10, 20]:
  1. Random_5Fold_CV    : Shuffled 5-fold CV (ignores time order, overlapping labels,
                          and future market regimes; full-dataset scaler).
  2. Unpurged_WF        : Chronological expanding walk-forward with NO purge/embargo
                          (last h training labels overlap test_start; full-dataset scaler).
  3. Purged_Embargo_WF  : Strict h+1 unique-date purge + 5-day embargo; scaler &
                          median imputer fitted strictly on inner_tr.

Saves: results/tables/rq4_leakage_ablation.csv
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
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

SEED = 42
EMBARGO_DAYS = 5


def impute_and_scale(X_tr_raw, X_te_raw, fit_on_all=False):
    if fit_on_all:
        ref = np.vstack([X_tr_raw, X_te_raw])
    else:
        ref = X_tr_raw
    ref = np.where(np.isfinite(ref), ref, np.nan)
    meds = np.nanmedian(ref, axis=0)
    meds = np.where(np.isfinite(meds), meds, 0.0)
    def _imp(A):
        A = np.where(np.isfinite(A), A, np.nan)
        return np.where(np.isfinite(A), A, meds)
    tr_i = _imp(X_tr_raw)
    te_i = _imp(X_te_raw)
    sc = StandardScaler()
    if fit_on_all:
        sc.fit(np.vstack([tr_i, te_i]))
    else:
        sc.fit(tr_i)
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


def eval_fold(m_name, model_fn, X_tr, y_tr, X_te, y_te, te_dates, te_rets):
    mdl = model_fn()
    mdl.fit(X_tr, y_tr)
    pr = np.clip(mdl.predict_proba(X_te)[:, 1], 1e-6, 1 - 1e-6)
    return {
        "auc_raw": roc_auc_score(y_te, pr),
        "acc_raw": accuracy_score(y_te, (pr >= 0.5).astype(int)),
        "log_loss": log_loss(y_te, pr),
        "cs_ic": compute_cs_ic(te_dates, pr - 0.5, te_rets),
    }


def main():
    logger.info("=" * 72)
    logger.info("RQ4 EMPIRICAL LEAKAGE ABLATION (Random CV vs Unpurged WF vs Clean WF)")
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
    rows = []

    for h in horizons:
        r_col = f"fwd_return_{h}d"
        y_col = f"fwd_label_{h}d"
        sub = stk[stk[r_col].notna() & stk[y_col].notna()].reset_index(drop=True)
        X_all = sub[feat_cols].values.astype(np.float64)
        y_all = sub[y_col].values.astype(int)
        d_all = sub["Date"].values
        ret_all = sub[r_col].values

        # Protocol 1: Shuffled 5-Fold CV (classic leaked ML-in-finance mistake)
        kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
        for m_name, m_fn in model_fns.items():
            f_metrics = []
            for tr_i, te_i in kf.split(X_all):
                X_tr, X_te = impute_and_scale(X_all[tr_i], X_all[te_i], fit_on_all=True)
                f_metrics.append(eval_fold(m_name, m_fn, X_tr, y_all[tr_i], X_te, y_all[te_i], d_all[te_i], ret_all[te_i]))
            fm = pd.DataFrame(f_metrics).mean()
            rows.append({
                "horizon": h, "model": m_name, "protocol": "Random_5Fold_CV",
                "auc_raw": round(float(fm["auc_raw"]), 4),
                "acc_raw": round(float(fm["acc_raw"]), 4),
                "log_loss": round(float(fm["log_loss"]), 4),
                "cs_ic": round(float(fm["cs_ic"]), 4),
            })

        # Protocol 2: Unpurged Walk-Forward (NO purge, NO embargo, full-data scaler)
        # Protocol 3: Purged + Embargoed Walk-Forward (strict h+1+5 gap, train-only scaler)
        for proto in ["Unpurged_WF", "Purged_Embargo_WF"]:
            for m_name, m_fn in model_fns.items():
                f_metrics = []
                for sc in splits:
                    tr_start = pd.Timestamp(sc["train_start"])
                    te_start = pd.Timestamp(sc["test_start"])
                    te_end = pd.Timestamp(sc["test_end"])
                    if proto == "Unpurged_WF":
                        tr_end = pd.Timestamp(sc["train_end"])
                        tr_mask = (sub["Date"] >= tr_start) & (sub["Date"] <= tr_end)
                        fit_all = True
                    else:
                        ts_pos = int(np.searchsorted(all_dates, np.datetime64(te_start, "ns"), side="left"))
                        emb_pos = max(ts_pos - h - 1 - EMBARGO_DAYS, 0)
                        emb_cut = pd.Timestamp(all_dates[emb_pos])
                        tr_mask = (sub["Date"] >= tr_start) & (sub["Date"] <= emb_cut)
                        fit_all = False
                    te_mask = (sub["Date"] >= te_start) & (sub["Date"] <= te_end)
                    X_tr, X_te = impute_and_scale(X_all[tr_mask], X_all[te_mask], fit_on_all=fit_all)
                    f_metrics.append(eval_fold(m_name, m_fn, X_tr, y_all[tr_mask], X_te, y_all[te_mask], d_all[te_mask], ret_all[te_mask]))
                fm = pd.DataFrame(f_metrics).mean()
                rows.append({
                    "horizon": h, "model": m_name, "protocol": proto,
                    "auc_raw": round(float(fm["auc_raw"]), 4),
                    "acc_raw": round(float(fm["acc_raw"]), 4),
                    "log_loss": round(float(fm["log_loss"]), 4),
                    "cs_ic": round(float(fm["cs_ic"]), 4),
                })
        logger.info("Completed horizon %dd", h)

    res = pd.DataFrame(rows)
    res.to_csv(OUT_CSV, index=False)
    logger.info("Saved %s (%d rows)", OUT_CSV, len(res))
    piv = res.pivot_table(index=["horizon", "model"], columns="protocol", values="auc_raw")[
        ["Random_5Fold_CV", "Unpurged_WF", "Purged_Embargo_WF"]
    ]
    piv["Delta_Rand_vs_Clean"] = (piv["Random_5Fold_CV"] - piv["Purged_Embargo_WF"]).round(4)
    piv["Delta_Unp_vs_Clean"] = (piv["Unpurged_WF"] - piv["Purged_Embargo_WF"]).round(4)
    logger.info("\n=== RQ4 ROC-AUC LEAKAGE ABLATION ===\n%s", piv.to_string())
    piv_ic = res.pivot_table(index=["horizon", "model"], columns="protocol", values="cs_ic")[
        ["Random_5Fold_CV", "Unpurged_WF", "Purged_Embargo_WF"]
    ]
    piv_ic["Delta_Rand_vs_Clean"] = (piv_ic["Random_5Fold_CV"] - piv_ic["Purged_Embargo_WF"]).round(4)
    logger.info("\n=== RQ4 CS-IC LEAKAGE ABLATION ===\n%s", piv_ic.to_string())


if __name__ == "__main__":
    main()
