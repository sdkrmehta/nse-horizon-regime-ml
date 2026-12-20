"""
ablation_xgb_fixed.py — Collapse-Free Fixed-Tree Feature Ablation (75 vs 35) & Seed Sensitivity
Project: Horizon- and Regime-Specific ML for Stock Return Prediction (NSE)

Why this exists (post-audit fix):
  In the early-stopped Track A NB05 suite, `XGB_Cls_Raw` collapses to 1-2 trees
  on several splits (e.g., 5d split_4: 0/245 non-constant days, 10d split_6_final:
  0/112, 20d split_5: 2/246), and even `XGB_Cls_Base36` emits only 7-8 unique
  scores in 10d split_1/split_3 and 20d split_1. That confounds the early-stopped
  `XGB_Cls_Raw vs XGB_Cls_Base36` paired test.

This script runs a strictly clean, collapse-free ablation across all 6 splits x 4 horizons:
  - Fixed conservative XGBoost (n_estimators=150, max_depth=3, lr=0.03,
    subsample=0.75, colsample_bytree=0.7, min_child_weight=80, reg_alpha=0.5,
    reg_lambda=5.0 — NO early stopping!)
  - Multi-seed averaging across SEEDS = [42, 101, 202] (plus per-seed IC std!)
  - Both targets: raw direction (`fwd_label_{h}d`) and CS excess (`fwd_cs_label_{h}d`)
  - Strict h+1 unique-date purge + 5d embargo, train-only median imputer & scaler
  - Paired Newey-West HAC difference test (75 minus 35 features)

Also saves `results/tables/v2_collapse_diagnostics.csv` logging exact unique-score
and constant-day counts per split/horizon for all Track A XGB models.
"""

from __future__ import annotations

import logging
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data/processed/features_targets.csv"
FEAT_PATH = ROOT / "data/processed/feature_list.txt"
CFG_PATH = ROOT / "configs/experiment.yaml"
NB05_LOCAL = ROOT / "artifacts/upgraded_models/predictions_all_splits.csv"
OUT_ABL = ROOT / "results/tables/v2_xgb_feature_ablation_fixed.csv"
OUT_COLLAPSE = ROOT / "results/tables/v2_collapse_diagnostics.csv"

EMBARGO_DAYS = 5
SEEDS = [42, 101, 202]
BASE36_PREFIXES = (
    "return_", "price_sma_ratio_", "price_ema_ratio_", "sma_5_20_ratio", "sma_10_50_ratio",
    "rsi_14", "roc_", "williams_r_14", "macd_", "volatility_", "realized_vol_20d",
    "atr_14_pct", "bb_width_20", "hl_range_pct", "volume_change_1d", "relative_volume_",
    "volume_trend_5d",
)


def daily_spearman(dates, scores, rets) -> pd.Series:
    df = pd.DataFrame({"Date": dates, "s": scores, "r": rets}).dropna()
    rs = df.groupby("Date")["s"].rank()
    rr = df.groupby("Date")["r"].rank()
    t = pd.DataFrame({"Date": df["Date"].values, "rs": rs.values, "rr": rr.values})
    ds = t["rs"] - t.groupby("Date")["rs"].transform("mean")
    dr = t["rr"] - t.groupby("Date")["rr"].transform("mean")
    t["num"] = ds * dr
    t["ds2"] = ds * ds
    t["dr2"] = dr * dr
    agg = t.groupby("Date")[["num", "ds2", "dr2"]].sum()
    denom = np.sqrt(agg["ds2"] * agg["dr2"])
    return (agg["num"] / denom.replace(0, np.nan)).dropna()


def nw_stats(x: np.ndarray, max_lag: int) -> tuple[float, float, float, float]:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    mu = float(x.mean())
    e = x - mu
    lrv = float(np.dot(e, e) / n)
    for lag in range(1, min(max_lag, n - 1) + 1):
        w = 1.0 - lag / (max_lag + 1.0)
        lrv += 2.0 * w * float(np.dot(e[lag:], e[:-lag]) / n)
    se = float(np.sqrt(max(lrv, 1e-18) / n))
    t_val = mu / se
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(t_val))))
    return mu, se, t_val, p_val


def impute_scale(X_tr: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tr = np.where(np.isfinite(X_tr), X_tr, np.nan)
    meds = np.nanmedian(tr, axis=0)
    meds = np.where(np.isfinite(meds), meds, 0.0)
    tr_i = np.where(np.isfinite(tr), tr, meds)
    te = np.where(np.isfinite(X_te), X_te, np.nan)
    te_i = np.where(np.isfinite(te), te, meds)
    sc = StandardScaler()
    return np.clip(sc.fit_transform(tr_i), -5.0, 5.0), np.clip(sc.transform(te_i), -5.0, 5.0)


def write_collapse_diagnostics():
    if not NB05_LOCAL.is_file():
        logger.warning("Missing %s — skipping collapse diagnostics", NB05_LOCAL)
        return
    p05 = pd.read_csv(NB05_LOCAL, parse_dates=["Date"])
    xgb_models = ["XGB_Cls_Base36", "XGB_Cls_Raw", "XGB_Cls_CS", "XGB_Huber_CS", "XGB_Rank_CS"]
    rows = []
    for (h, m, sp), g in p05[p05["model"].isin(xgb_models)].groupby(["horizon", "model", "split"]):
        nunq_day = g.groupby("Date")["signal_score"].nunique()
        rows.append({
            "horizon": int(h),
            "model": m,
            "split": sp,
            "n_dates": int(len(nunq_day)),
            "n_const_days": int((nunq_day <= 1).sum()),
            "n_valid_days": int((nunq_day > 1).sum()),
            "n_tie_days": int((nunq_day < 15).sum()),
            "total_unique_scores": int(g["signal_score"].nunique()),
            "score_std": round(float(g["signal_score"].std()), 6),
        })
    cdf = pd.DataFrame(rows).sort_values(["horizon", "model", "split"])
    cdf.to_csv(OUT_COLLAPSE, index=False)
    logger.info("Saved %s (%d rows)", OUT_COLLAPSE, len(cdf))


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    m = len(pvals)
    order = np.argsort(pvals)
    qvals = np.empty(m, dtype=float)
    prev = 1.0
    for r in range(m - 1, -1, -1):
        idx = order[r]
        q = min(prev, float(pvals[idx]) * m / (r + 1))
        qvals[idx] = q
        prev = q
    return qvals


def main():
    t0 = time.time()
    logger.info("=" * 72)
    logger.info("FIXED-TREE XGB FEATURE ABLATION (75 vs 35 feats, 3 seeds, zero collapse)")
    logger.info("=" * 72)

    write_collapse_diagnostics()

    with open(CFG_PATH) as f:
        cfg = yaml.safe_load(f)
    splits = cfg["walk_forward"]["splits"]
    horizons = cfg["horizons"]
    bench = cfg["data"]["benchmark"]

    df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    with open(FEAT_PATH) as f:
        feat75 = [l.strip() for l in f if l.strip()]
    feat35 = [c for c in feat75 if any(c.startswith(p) for p in BASE36_PREFIXES) and not c.startswith("cs_")]
    logger.info("Features: full=%d, base=%d | Seeds=%s", len(feat75), len(feat35), SEEDS)

    stk = df[df["Ticker"] != bench].sort_values(["Date", "Ticker"]).reset_index(drop=True)
    all_dates = np.sort(np.unique(stk["Date"].values.astype("datetime64[ns]")))

    # Collect per-date OOS predictions for NW-HAC paired comparison across full 2020-2025 H1
    records = []
    for h in horizons:
        r_col = f"fwd_return_{h}d"
        cs_col = f"fwd_cs_excess_{h}d"
        for target_tag, y_col in [("RawDir", f"fwd_label_{h}d"), ("CSDir", f"fwd_cs_label_{h}d")]:
            ic_series = {"base35": [], "full75": []}
            seed_ics = {"base35": [[] for _ in SEEDS], "full75": [[] for _ in SEEDS]}
            y_all_te, p_base_te, p_full_te = [], [], []
            for sc in splits:
                tr_start = pd.Timestamp(sc["train_start"])
                te_start = pd.Timestamp(sc["test_start"])
                te_end = pd.Timestamp(sc["test_end"])
                ts_pos = int(np.searchsorted(all_dates, np.datetime64(te_start, "ns"), side="left"))
                emb_cut = pd.Timestamp(all_dates[max(ts_pos - h - 1 - EMBARGO_DAYS, 0)])

                tr_m = (stk["Date"] >= tr_start) & (stk["Date"] <= emb_cut) & stk[r_col].notna() & stk[cs_col].notna() & stk[y_col].notna()
                te_m = (stk["Date"] >= te_start) & (stk["Date"] <= te_end) & stk[r_col].notna() & stk[cs_col].notna() & stk[y_col].notna()
                tr_df = stk[tr_m]
                te_df = stk[te_m]

                y_tr = tr_df[y_col].values.astype(int)
                y_te = te_df[y_col].values.astype(int)
                d_te = te_df["Date"].values
                r_te = te_df[r_col].values
                y_all_te.append(y_te)

                for tag, cols in [("base35", feat35), ("full75", feat75)]:
                    X_tr, X_te = impute_scale(tr_df[cols].values.astype(np.float64), te_df[cols].values.astype(np.float64))
                    sp_probs = []
                    for si, seed in enumerate(SEEDS):
                        clf = XGBClassifier(
                            n_estimators=150, max_depth=3, learning_rate=0.03,
                            subsample=0.75, colsample_bytree=0.7, min_child_weight=80,
                            reg_alpha=0.5, reg_lambda=5.0, eval_metric="logloss",
                            random_state=seed, n_jobs=-1, verbosity=0,
                        )
                        clf.fit(X_tr, y_tr)
                        pr = clf.predict_proba(X_te)[:, 1]
                        sp_probs.append(pr)
                        seed_ics[tag][si].append(daily_spearman(d_te, pr, r_te))
                    p_avg = np.mean(sp_probs, axis=0)
                    ic_series[tag].append(daily_spearman(d_te, p_avg, r_te))
                    if tag == "base35":
                        p_base_te.append(p_avg)
                    else:
                        p_full_te.append(p_avg)

            s35 = pd.concat(ic_series["base35"]).sort_index()
            s75 = pd.concat(ic_series["full75"]).sort_index()
            al = pd.concat([s75, s35], axis=1, keys=["f75", "b35"]).dropna()
            nw_lag = max(int(h) + 2, int(np.floor(4.0 * (len(al) / 100.0) ** (2.0 / 9.0))))
            ic35, se35, t35, p35 = nw_stats(al["b35"].values, nw_lag)
            ic75, se75, t75, p75 = nw_stats(al["f75"].values, nw_lag)
            diff_mu, diff_se, diff_t, diff_p = nw_stats((al["f75"] - al["b35"]).values, nw_lag)

            seed_means_35 = [float(pd.concat(seed_ics["base35"][i]).mean()) for i in range(len(SEEDS))]
            seed_means_75 = [float(pd.concat(seed_ics["full75"][i]).mean()) for i in range(len(SEEDS))]
            y_cat = np.concatenate(y_all_te)
            auc35 = float(roc_auc_score(y_cat, np.concatenate(p_base_te)))
            auc75 = float(roc_auc_score(y_cat, np.concatenate(p_full_te)))

            records.append({
                "horizon": int(h),
                "target": target_tag,
                "n_days": int(len(al)),
                "nw_lag": nw_lag,
                "ic_base35": round(ic35, 5),
                "nw_t_base35": round(t35, 3),
                "seed_std_base35": round(float(np.std(seed_means_35, ddof=1)), 5),
                "auc_base35": round(auc35, 4),
                "ic_full75": round(ic75, 5),
                "nw_t_full75": round(t75, 3),
                "seed_std_full75": round(float(np.std(seed_means_75, ddof=1)), 5),
                "auc_full75": round(auc75, 4),
                "diff_75_minus_35": round(diff_mu, 5),
                "diff_nw_se": round(diff_se, 5),
                "diff_nw_t": round(diff_t, 3),
                "diff_nw_p": round(diff_p, 4),
            })
            logger.info(
                "  h=%2dd %-6s | Base35=%+.4f (t=%+.2f) | Full75=%+.4f (t=%+.2f) | Δ(75-35)=%+.4f (p=%.4f) | n=%d",
                h, target_tag, ic35, t35, ic75, t75, diff_mu, diff_p, len(al),
            )

    out_df = pd.DataFrame(records)
    out_df["diff_bh_q_8"] = np.round(bh_fdr(out_df["diff_nw_p"].values), 4)
    out_df["diff_bonf_8"] = np.round(np.minimum(1.0, out_df["diff_nw_p"].values * len(out_df)), 4)
    out_df.to_csv(OUT_ABL, index=False)
    n_bh = int((out_df["diff_bh_q_8"] < 0.05).sum())
    logger.info("Saved %s (%d rows | BH-FDR q<0.05: %d/%d) in %.1fs", OUT_ABL, len(out_df), n_bh, len(out_df), time.time() - t0)


if __name__ == "__main__":
    main()
