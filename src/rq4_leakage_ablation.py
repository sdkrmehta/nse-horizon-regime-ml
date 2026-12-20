"""
rq4_leakage_ablation.py — Direct Decoupled Empirical Measurement of Leakage Impact (RQ4)
Project: Horizon- and Regime-Specific ML for Stock Return Prediction (NSE)

Directly compares FOUR validation protocols on identical data, features (75),
and fixed-hyperparameter models (LogReg, RF, XGB_Cls; fixed 200 trees, NO
early stopping or inner_tr split) across horizons [1, 5, 10, 20]:
  1. Random_5Fold_CV          : Shuffled 5-fold CV (2015–2025, future mixing +
                                overlapping labels + full-dataset imputer/scaler).
  2. Unpurged_WF_ScalerLeak   : Expanding walk-forward (2020–2025 H1) with NO
                                purge/embargo AND full train+test imputer/scaler.
  3. Unpurged_WF_CleanScaler  : Expanding walk-forward with NO purge/embargo,
                                train-only imputer/scaler (isolates pure purge/embargo).
  4. Purged_Embargo_WF        : Strict h+1 unique-date purge + 5-day embargo;
                                median imputer & StandardScaler fitted on train ONLY.

Saves:
  - results/tables/rq4_leakage_ablation.csv         (summary means, SDs, paired p-values)
  - results/tables/rq4_leakage_ablation_splits.csv  (raw per-fold / per-split metrics)
"""

from __future__ import annotations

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

SEED = 42
EMBARGO_DAYS = 5
WF_PROTOCOLS = ["Unpurged_WF_ScalerLeak", "Unpurged_WF_CleanScaler", "Purged_Embargo_WF"]
ALL_PROTOCOLS = ["Random_5Fold_CV"] + WF_PROTOCOLS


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
    logger.info("RQ4 DECOUPLED LEAKAGE ABLATION (4 protocols, mean + SD + paired tests)")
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

    for h in horizons:
        r_col = f"fwd_return_{h}d"
        y_col = f"fwd_label_{h}d"
        sub = stk[stk[r_col].notna() & stk[y_col].notna()].reset_index(drop=True)
        X_all = sub[feat_cols].values.astype(np.float64)
        y_all = sub[y_col].values.astype(int)
        d_all = sub["Date"].values
        ret_all = sub[r_col].values

        # Protocol 1: Shuffled 5-Fold CV
        kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
        for m_name, m_fn in model_fns.items():
            for fold_idx, (tr_i, te_i) in enumerate(kf.split(X_all), 1):
                X_tr, X_te = impute_and_scale(X_all[tr_i], X_all[te_i], fit_on_all=True)
                met = eval_fold(m_fn, X_tr, y_all[tr_i], X_te, y_all[te_i], d_all[te_i], ret_all[te_i])
                split_rows.append({"horizon": h, "model": m_name, "protocol": "Random_5Fold_CV", "fold": f"fold_{fold_idx}", **met})

        # Protocols 2-4: Walk-forward (decoupling scaler leak vs purge/embargo)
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
                    met = eval_fold(m_fn, X_tr, y_all[tr_mask], X_te, y_all[te_mask], d_all[te_mask], ret_all[te_mask])
                    split_rows.append({"horizon": h, "model": m_name, "protocol": proto, "fold": sc["label"], **met})
        logger.info("Completed horizon %dd", h)

    sp_df = pd.DataFrame(split_rows)
    sp_df.to_csv(OUT_SPLITS_CSV, index=False)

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

    # Log honest aggregate stats across all 12 (horizon, model) pairs
    for pr in ("Unpurged_WF_ScalerLeak", "Unpurged_WF_CleanScaler"):
        sub_p = res[res["protocol"] == pr]
        logger.info(
            "ALL-12 %s - Clean | AUC mean=%+.4f median=%+.4f neg=%d/12 range=[%+.4f, %+.4f] | IC mean=%+.4f median=%+.4f neg=%d/12 range=[%+.4f, %+.4f]",
            pr,
            sub_p["paired_auc_delta_vs_clean"].mean(), sub_p["paired_auc_delta_vs_clean"].median(),
            int((sub_p["paired_auc_delta_vs_clean"] < 0).sum()),
            sub_p["paired_auc_delta_vs_clean"].min(), sub_p["paired_auc_delta_vs_clean"].max(),
            sub_p["paired_ic_delta_vs_clean"].mean(), sub_p["paired_ic_delta_vs_clean"].median(),
            int((sub_p["paired_ic_delta_vs_clean"] < 0).sum()),
            sub_p["paired_ic_delta_vs_clean"].min(), sub_p["paired_ic_delta_vs_clean"].max(),
        )


if __name__ == "__main__":
    main()
