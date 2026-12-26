"""Automated verification suite for targets, feature causality, validation boundaries,
prediction alignment, transaction costs, turnover, portfolio math, and statistical outputs.

Runs cleanly on GitHub Actions CI without large gitignored prediction CSVs; local runs
automatically execute the full artifact-alignment checks when prediction CSVs exist.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from feature_engineering import build_features
from target_engineering import add_excess_targets, compute_forward_returns
from v2_comprehensive_analysis import (
    bh_fdr,
    compute_cashflow_o2o_returns,
    compute_historical_leg_rates,
    expected_max_sr,
    load_nsei_with_muhurat_patch,
    moving_block_bootstrap_mean_se,
    newey_west_stats,
    psr,
    simulate_cost_size_path,
    simulate_weights,
    topk_weights_tie_fair,
)
from walk_forward_validation import WalkForwardSplitter, audit_split_for_leakage


def _make_synthetic_panel(n_days: int = 320, n_stocks: int = 6, seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    frames = []
    tickers = [f"STK{i}.NS" for i in range(n_stocks)] + ["^NSEI"]
    for tkr in tickers:
        rets = rng.normal(0.0005, 0.015, size=n_days)
        close = 100.0 * np.cumprod(1.0 + rets)
        adj = close * (1.0 + 0.00005 * np.arange(n_days))  # mild dividend ratio drift
        open_p = close * (1.0 + rng.normal(0.0, 0.004, size=n_days))
        high = np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(0.0, 0.006, size=n_days)))
        low = np.minimum(open_p, close) * (1.0 - np.abs(rng.normal(0.0, 0.006, size=n_days)))
        vol = rng.integers(100_000, 1_000_000, size=n_days).astype(float)
        if tkr == "^NSEI":
            adj = close.copy()
        frames.append(
            pd.DataFrame(
                {
                    "Date": dates,
                    "Ticker": tkr,
                    "Open": open_p,
                    "High": high,
                    "Low": low,
                    "Close": close,
                    "Adj Close": adj,
                    "Volume": vol,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


# ── 1. Target Construction ────────────────────────────────────────────────────
def test_target_construction_and_trailing_nans():
    panel = _make_synthetic_panel(n_days=80, n_stocks=4)
    stocks = panel[panel["Ticker"] != "^NSEI"].copy()
    bench = panel[panel["Ticker"] == "^NSEI"].copy()
    out = compute_forward_returns(stocks, horizons=[1, 5, 10, 20], price_col="Adj Close")
    out = add_excess_targets(out, bench, horizons=[1, 5, 10, 20], price_col="Adj Close")

    for h in [1, 5, 10, 20]:
        for tkr, g in out.groupby("Ticker"):
            g = g.sort_values("Date").reset_index(drop=True)
            # Trailing h rows must be strictly NaN (never coded as 0.0)
            assert g[f"fwd_return_{h}d"].iloc[-h:].isna().all()
            assert g[f"fwd_label_{h}d"].iloc[-h:].isna().all()
            assert g[f"fwd_cs_excess_{h}d"].iloc[-h:].isna().all()
            # First valid return matches P_{t+h} / P_t - 1 exactly
            exp0 = g["Adj Close"].iloc[h] / g["Adj Close"].iloc[0] - 1.0
            assert np.isclose(g[f"fwd_return_{h}d"].iloc[0], exp0, atol=1e-12)
        # Cross-sectional excess averages to 0 on every valid date
        cs_means = out.dropna(subset=[f"fwd_cs_excess_{h}d"]).groupby("Date")[f"fwd_cs_excess_{h}d"].mean()
        assert np.allclose(cs_means.values, 0.0, atol=1e-12)


# ── 2. Strict Feature Causality (Truncation Invariance) ───────────────────────
def test_all_75_features_no_future_leakage():
    panel_base = _make_synthetic_panel(n_days=340, n_stocks=5, seed=7)
    cutoff_date = pd.bdate_range("2020-01-01", periods=340)[280]

    # Mutate ALL rows strictly AFTER cutoff_date with extreme shocks
    panel_shock = panel_base.copy()
    fut = panel_shock["Date"] > cutoff_date
    for col in ["Open", "High", "Low", "Close", "Adj Close"]:
        panel_shock.loc[fut, col] = panel_shock.loc[fut, col] * 4.5
    panel_shock.loc[fut, "Volume"] = panel_shock.loc[fut, "Volume"] * 99.0

    # Add dummy targets required by build_features? None needed; works directly on OHLCV
    feat_a, cols_a = build_features(panel_base)
    feat_b, cols_b = build_features(panel_shock)
    assert cols_a == cols_b
    assert len(cols_a) == 75
    assert not any(c.startswith("fwd_") for c in cols_a)

    # Compare every feature on all dates <= cutoff_date
    sub_a = feat_a[(feat_a["Ticker"] != "^NSEI") & (feat_a["Date"] <= cutoff_date)].sort_values(["Date", "Ticker"]).reset_index(drop=True)
    sub_b = feat_b[(feat_b["Ticker"] != "^NSEI") & (feat_b["Date"] <= cutoff_date)].sort_values(["Date", "Ticker"]).reset_index(drop=True)
    for col in cols_a:
        va = sub_a[col].to_numpy(dtype=np.float64)
        vb = sub_b[col].to_numpy(dtype=np.float64)
        np.testing.assert_allclose(va, vb, rtol=0.0, atol=1e-12, equal_nan=True, err_msg=f"Future leak detected in {col}!")


# ── 3. Walk-Forward Purge & Embargo Boundaries ────────────────────────────────
def test_walk_forward_purge_embargo_synthetic():
    dates = pd.bdate_range("2018-01-01", periods=900)
    rows = []
    for tkr in ["A.NS", "B.NS", "C.NS"]:
        for d in dates:
            rows.append({"Date": d, "Ticker": tkr, "f1": 1.0, "fwd_label_1d": 1.0, "fwd_label_5d": 1.0, "fwd_label_10d": 1.0, "fwd_label_20d": 1.0})
    df = pd.DataFrame(rows)
    splits_cfg = [
        {"train_start": "2018-01-01", "train_end": "2019-12-31", "test_start": "2020-01-01", "test_end": "2020-12-31", "label": "s1"},
        {"train_start": "2018-01-01", "train_end": "2020-12-31", "test_start": "2021-01-01", "test_end": "2021-06-30", "label": "s2"},
    ]
    splitter = WalkForwardSplitter(df, ["f1"], [1, 5, 10, 20], splits_cfg, embargo_days=5)
    all_d = np.sort(df["Date"].unique())
    count = 0
    for h, sp in splitter.generate_splits():
        res = audit_split_for_leakage(df, sp)
        assert res["passed"], f"Failed split {sp.label} h={h}: {res['issues']}"
        gap = int(np.searchsorted(all_d, pd.Timestamp(res["test_date_min"])) - np.searchsorted(all_d, pd.Timestamp(res["train_date_max"])))
        assert gap >= h + 1 + 5
        count += 1
    assert count == 8


@pytest.mark.skipif(not (ROOT / "data/processed/features_targets.csv").is_file(), reason="Processed dataset not present")
def test_walk_forward_24_real_data():
    cfg = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text(encoding="utf-8"))
    ft = pd.read_csv(ROOT / "data/processed/features_targets.csv", parse_dates=["Date"])
    feats = [l.strip() for l in (ROOT / "data/processed/feature_list.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    stk = ft[ft["Ticker"] != cfg["data"]["benchmark"]].copy()
    assert len(feats) == 75
    splitter = WalkForwardSplitter(stk, feats, cfg["horizons"], cfg["walk_forward"]["splits"], embargo_days=5)
    all_d = np.sort(stk["Date"].unique())
    n_pass = 0
    for h, sp in splitter.generate_splits():
        res = audit_split_for_leakage(stk, sp)
        assert res["passed"], f"Split {sp.label} h={h} failed: {res['issues']}"
        gap = int(np.searchsorted(all_d, pd.Timestamp(res["test_date_min"])) - np.searchsorted(all_d, pd.Timestamp(res["train_date_max"])))
        assert gap == h + 1 + 5, f"Unexpected gap {gap} for h={h}"
        n_pass += 1
    assert n_pass == 24


# ── 4. Prediction Alignment (Local Runs With Gitignored CSVs) ─────────────────
NB04_CSV = ROOT / "artifacts/upgraded_models/notebook-4/predictions_all_splits (1).csv"
NB05_CSV = ROOT / "artifacts/upgraded_models/predictions_all_splits.csv"
NB06_CSV = ROOT / "artifacts/upgraded_models/notebook-6/predictions_all_splits.csv"


@pytest.mark.skipif(not (NB04_CSV.is_file() and NB05_CSV.is_file() and NB06_CSV.is_file()), reason="Gitignored prediction CSVs absent")
def test_track_a_prediction_alignment():
    keys = []
    for p in (NB04_CSV, NB05_CSV, NB06_CSV):
        d = pd.read_csv(p, usecols=["Date", "Ticker", "horizon", "model", "signal_score"], parse_dates=["Date"])
        assert d.duplicated(["Date", "Ticker", "horizon", "model"]).sum() == 0
        assert d["signal_score"].isna().sum() == 0
        assert np.isfinite(d["signal_score"].to_numpy(dtype=float)).all()
        k = set(zip(d["Date"], d["Ticker"], d["horizon"]))
        assert len(k) == 81060
        keys.append(k)
    assert keys[0] == keys[1] == keys[2]


# ── 5. NSE Statutory Costs, Circulars, Capped Brokerage & DP Charge ───────────
def test_nse_cost_schedule_and_dp_drag():
    cfg = yaml.safe_load((ROOT / "configs/costs.yaml").read_text(encoding="utf-8"))
    c = cfg["costs"]
    taxable = c["exchange_charge_pct"] + c["ipft_charge_pct"] + c["sebi_fee_pct"]
    buy_bps = (c["stt_buy_pct"] + c["stamp_duty_pct"] + taxable * (1.0 + c["gst_rate"])) * 10000.0
    sell_bps = (c["stt_sell_pct"] + taxable * (1.0 + c["gst_rate"])) * 10000.0
    rt_bps = buy_bps + sell_bps
    assert np.isclose(rt_bps, 22.2481, atol=0.005)
    assert cfg["statutory_rt_cost_bps"] == 23
    assert cfg["effective_rt_cost_bps"] == 28
    assert np.isclose(c["dp_charge_incl_gst_inr"], 15.34, atol=0.01)
    assert np.isclose(c["dp_charge_legacy_incl_gst_inr"], 15.93, atol=0.01)

    dates = pd.DatetimeIndex(["2020-03-15", "2020-09-15", "2021-06-15", "2023-06-15", "2024-06-15", "2025-01-15"])
    b, s, dp = compute_historical_leg_rates(dates, cfg)
    rt_hist_bps = (b + s) * 10000.0
    # Pre-Jul 2020 Maharashtra (0.01% each side) > post-Jul 2020 uniform (0.015% buy only)
    assert rt_hist_bps[0] > 22.70
    # Post-Jul 2020 rates all stay tightly within [22.24, 22.36] bps
    assert np.all((rt_hist_bps[1:] >= 22.24) & (rt_hist_bps[1:] <= 22.36))
    assert dp[0] == 15.93 and dp[-1] == 15.34

    # DP drag strictly decreases with portfolio size for identical trading path
    idx = pd.bdate_range("2025-01-01", periods=60)
    w = pd.DataFrame(0.0, index=idx, columns=["A", "B", "C", "D"])
    w.iloc[::2, [0, 1]] = 0.5
    w.iloc[1::2, [2, 3]] = 0.5
    r1 = pd.DataFrame(0.0, index=idx, columns=["A", "B", "C", "D"])
    m_small = simulate_cost_size_path(w, r1, np.full(60, 0.00115), np.full(60, 0.00115), np.full(60, 15.34), 5.0, "zero_delivery", 100_000.0)
    m_large = simulate_cost_size_path(w, r1, np.full(60, 0.00115), np.full(60, 0.00115), np.full(60, 15.34), 5.0, "zero_delivery", 10_000_000.0)
    assert m_small["dp_drag_pp_yr"] > m_large["dp_drag_pp_yr"] * 50.0
    assert m_small["net_cagr_pct"] < m_large["net_cagr_pct"]

    # Retail capped brokerage strictly lowers net CAGR vs zero brokerage
    m_brok = simulate_cost_size_path(w, r1, np.full(60, 0.00115), np.full(60, 0.00115), np.zeros(60), 5.0, "retail_003pct_cap20", 1_000_000.0)
    m_zero = simulate_cost_size_path(w, r1, np.full(60, 0.00115), np.full(60, 0.00115), np.zeros(60), 5.0, "zero_delivery", 1_000_000.0)
    assert m_brok["brok_drag_pp_yr"] > 0.0
    assert m_brok["net_cagr_pct"] < m_zero["net_cagr_pct"]


# ── 6. Turnover & Tie-Fair Top-k Permutation Invariance ───────────────────────
def test_turnover_and_tie_fair_weights():
    scores = pd.DataFrame(
        [[1.0, 0.5, 0.5, 0.5, 0.1], [0.2, 0.2, 0.2, 0.2, 0.2]],
        index=pd.bdate_range("2024-01-01", periods=2),
        columns=["S1", "S2", "S3", "S4", "S5"],
    )
    w = topk_weights_tie_fair(scores, k=2)
    assert np.allclose(w.sum(axis=1).values, 1.0, atol=1e-12)
    # Row 0: S1 gets 1/2, S2/S3/S4 split remaining 1/2 equally = 1/6 each
    assert np.isclose(w.iloc[0, 0], 0.5)
    assert np.allclose(w.iloc[0, 1:4].values, 1.0 / 6.0)
    # Column permutation invariance
    perm = ["S4", "S2", "S5", "S1", "S3"]
    w_perm = topk_weights_tie_fair(scores[perm], k=2)[scores.columns]
    np.testing.assert_allclose(w.values, w_perm.values, atol=1e-12)

    # Exact turnover & cost arithmetic
    r1 = pd.DataFrame(0.01, index=scores.index, columns=scores.columns)
    net, two_way = simulate_weights(w, r1, rt_bps=28.0, cash_ann=0.0)
    assert np.isclose(0.5 * two_way.iloc[0], 0.5, atol=1e-12)  # 0 -> 1.0 gross = 0.5 one-way entry
    assert np.isclose(net.iloc[0], 0.01 - 0.5 * 0.0028, atol=1e-12)


# ── 7. Portfolio, HAC, MBB, BH-FDR & DSR Math ─────────────────────────────────
def test_hac_mbb_fdr_dsr_math():
    # Positively autocorrelated AR(1) series must have HAC SE & MBB SE > IID SE
    rng = np.random.default_rng(42)
    n = 1000
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = 0.6 * x[t - 1] + rng.normal(0.0, 0.01)
    se_iid = float(np.std(x, ddof=1) / np.sqrt(n))
    _, se_nw, _, _, _ = newey_west_stats(x, max_lag=20)
    _, se_mbb, _, _ = moving_block_bootstrap_mean_se(x, block_len=20, n_boot=1000, seed=42)
    assert se_nw > 1.5 * se_iid
    assert se_mbb > 1.5 * se_iid

    # BH-FDR monotonicity & bounds
    p = np.array([0.001, 0.02, 0.03, 0.5, 0.9])
    q = bh_fdr(p)
    assert np.all((q >= 0.0) & (q <= 1.0))
    assert np.all(np.diff(q[np.argsort(p)]) >= -1e-12)

    # DSR < 0.5 when observed SR < expected max SR under null
    sr_star = expected_max_sr(24, (0.5 / np.sqrt(252)) ** 2)
    assert psr(0.0, sr_star, 1000, 0.0, 3.0) < 0.05


# ── 8. Saved Results Consistency ──────────────────────────────────────────────
def test_saved_tables_internal_consistency():
    fdr = pd.read_csv(ROOT / "results/tables/v2_ic_stats_hac_fdr.csv")
    assert len(fdr) == 96
    assert int(fdr[fdr["horizon"] == 1]["pass_bh_05"].sum()) == 18
    assert int(fdr["pass_bh_05"].sum()) == 20
    assert int(fdr["pass_bonf_05"].sum()) == 10

    pw = json.loads((ROOT / "results/tables/v2_power_analysis.json").read_text(encoding="utf-8"))
    assert "newey_west_L20" in pw["by_method"]
    assert "mbb_bl20" in pw["by_method"]
    assert "iid_legacy" in pw["by_method"]

    inv = pd.read_csv(ROOT / "results/tables/v2_model_ensemble_inventory.csv")
    assert int((inv["role"] == "base").sum()) == 24
    assert int((inv["role"] == "constant_baseline").sum()) == 1
    assert int(inv["role"].isin(["in_notebook_ensemble", "in_notebook_stack", "cross_family_blend", "mega_ensemble", "causal_oos_stack"]).sum()) == 16

    cs = pd.read_csv(ROOT / "results/tables/v2_cost_size_sensitivity.csv")
    assert set(cs["brokerage_mode"].unique()) == {"zero_delivery", "retail_003pct_cap20"}
    assert set(cs["portfolio_size_inr"].unique()) == {100000, 500000, 2500000, 10000000}


def test_o2o_by_fdr_neff_and_data_funnel():
    # BY-FDR dependence-robust multiplicity
    ic_by = pd.read_csv(ROOT / "results/tables/v2_ic_stats_by_fdr.csv")
    assert len(ic_by) == 96
    assert int(ic_by["pass_bh_05"].sum()) == 20
    assert int(ic_by["pass_by_05"].sum()) == 15
    assert int(ic_by[ic_by["horizon"] == 1]["pass_by_05"].sum()) == 15

    reg_by = pd.read_csv(ROOT / "results/tables/v2_regime_analysis_by_fdr.csv")
    assert int((reg_by["het_by_q_60"] < 0.05).sum()) == 0
    assert int((reg_by["boot_wald_by_q_60"] < 0.05).sum()) == 0

    # Primary executable O2O audit & power
    o2o = pd.read_csv(ROOT / "results/tables/v2_o2o_primary_audit.csv")
    ew = o2o[o2o["strategy"] == "BENCH_EW15_TR_O2O"].iloc[0]
    assert int(ew["n_days"]) == 1358
    pw = json.loads((ROOT / "results/tables/v2_o2o_power_analysis.json").read_text(encoding="utf-8"))
    assert pw["by_method"]["newey_west_L20"]["mde_ann_alpha_80pct_pp"] > 5.0
    assert pw["by_method"]["mbb_bl20"]["mde_ann_alpha_80pct_pp"] > 5.0

    # DSR N_eff strictly bounded in [1, N_nominal]
    dp = json.loads((ROOT / "results/tables/v2_dsr_pools_neff.json").read_text(encoding="utf-8"))
    for k in ("pool_24_1d_top5tr20_o2o", "pool_96_all_base_top5tr20_o2o", "pool_294_nb05_grid_o2o"):
        assert 1.0 <= dp[k]["N_eff_participation"] <= dp[k]["N_nominal"]

    # Data funnel & ^NSEI 8 missing dates (bfill confined to 2015-01-01 train row 0)
    fun = json.loads((ROOT / "results/tables/v2_data_funnel_and_nsei_audit.json").read_text(encoding="utf-8"))
    assert fun["nsei_missing_dates_count"] == 8
    assert fun["bfill_2015_01_01_oos_leak"] is False

    # O2O cost/size sensitivity clean & DP drag exact
    cs_o2o = pd.read_csv(ROOT / "results/tables/v2_o2o_cost_size_sensitivity.csv")
    assert cs_o2o["net_cagr_pct"].isna().sum() == 0
    xgb_1l = cs_o2o[
        (cs_o2o["strategy"] == "20d_XGB_Cls_Base36_Top5Tr20")
        & (cs_o2o["statutory_model"] == "date_dependent_hist_plus_DP")
        & (cs_o2o["brokerage_mode"] == "zero_delivery")
        & (cs_o2o["slippage_rt_bps"] == 5)
        & (cs_o2o["portfolio_size_inr"] == 100000)
    ].iloc[0]
    assert xgb_1l["dp_cagr_diff_pp"] > xgb_1l["dp_drag_sum_pp_yr"]
    assert xgb_1l["sell_scrip_days_yr"] > 1000.0


# ── 9. V3 Cash-Flow O2O Timing, Corporate Actions, Muhurat, 510 DSR & Paper Tables ──
def test_cashflow_o2o_timing_and_corporate_actions():
    """Verify (O[t+2]+D[t+2])/O[t+1]-1 separates ex-dividend cash flows from split-adj Opens."""
    dates = pd.bdate_range("2024-01-01", periods=6)
    # Stock pays ₹10 cash dividend on day 3 (close drops 100 -> 90; adj_ratio jumps 100/90)
    df = pd.DataFrame({
        "Date": dates,
        "Ticker": ["DIV.NS"] * 6,
        "Open": [100.0, 100.0, 91.0, 92.0, 93.0, 94.0],
        "High": [101.0, 101.0, 92.0, 93.0, 94.0, 95.0],
        "Low": [99.0, 99.0, 90.0, 91.0, 92.0, 93.0],
        "Close": [100.0, 100.0, 90.0, 92.0, 93.0, 94.0],
        "Adj Close": [90.0, 90.0, 90.0, 92.0, 93.0, 94.0],
        "Volume": [1000.0] * 6,
    })
    r1_o2o_tr, r1_o2o_pr, r1_c2c_tr, _, div_df = compute_cashflow_o2o_returns(df)
    # Day 2 (ex-date) implied dividend must be exactly ₹10.00
    assert np.isclose(div_df.loc[dates[2], "DIV.NS"], 10.0, atol=1e-9)
    # Signal at day 0 close -> enter Open[1]=100, exit Open[2]=91 + Div[2]=10 => +1.0% TR vs -9.0% PR
    assert np.isclose(r1_o2o_tr.loc[dates[0], "DIV.NS"], (91.0 + 10.0) / 100.0 - 1.0, atol=1e-12)
    assert np.isclose(r1_o2o_pr.loc[dates[0], "DIV.NS"], 91.0 / 100.0 - 1.0, atol=1e-12)
    # Trailing two dates must be excluded (never 0.0-filled) for O2O (no t+2 open)
    assert dates[-1] not in r1_o2o_tr.index or pd.isna(r1_o2o_tr.loc[dates[-1], "DIV.NS"])
    assert dates[-2] not in r1_o2o_tr.index or pd.isna(r1_o2o_tr.loc[dates[-2], "DIV.NS"])
    # Trailing one date must be excluded (never 0.0-filled) for C2C
    assert dates[-1] not in r1_c2c_tr.index or pd.isna(r1_c2c_tr.loc[dates[-1], "DIV.NS"])

    # Real data check: 0 downward adjustment anomalies & ITC 2020-07-06 implied div ≈ ₹10.15
    raw_path = ROOT / "data/processed/all_stocks_ohlcv.csv"
    if raw_path.is_file():
        raw = pd.read_csv(raw_path, parse_dates=["Date"])
        _, _, _, _, d_real = compute_cashflow_o2o_returns(raw)
        assert np.isclose(d_real.loc[pd.Timestamp("2020-07-06"), "ITC.NS"], 10.15, atol=0.02)
        assert (d_real.fillna(0.0).values >= -1e-12).all()


def test_muhurat_2020_11_14_patch_and_no_silent_zero_fill():
    patch_path = ROOT / "configs/nsei_muhurat_2020_11_14_patch.json"
    assert patch_path.is_file()
    pcfg = json.loads(patch_path.read_text(encoding="utf-8"))
    assert pcfg["date"] == "2020-11-14"
    assert pcfg["ohlc"]["Open"] == 12823.35
    assert pcfg["ohlc"]["Close"] == 12780.25
    assert pcfg["ohlc"]["Volume"] is None

    raw_path = ROOT / "data/processed/all_stocks_ohlcv.csv"
    if raw_path.is_file():
        raw = pd.read_csv(raw_path, parse_dates=["Date"])
        # Without patch: affected transitions MUST be NaN (never silent 0.0%)
        b_o2o_unp, b_c2c_unp = load_nsei_with_muhurat_patch(raw, patch_path=None)
        assert pd.isna(b_o2o_unp.loc[pd.Timestamp("2020-11-12")])
        assert pd.isna(b_o2o_unp.loc[pd.Timestamp("2020-11-13")])
        assert pd.isna(b_c2c_unp.loc[pd.Timestamp("2020-11-13")])
        # With verified Muhurat patch: all OOS ^NSEI returns present & exact!
        b_o2o_pat, b_c2c_pat = load_nsei_with_muhurat_patch(raw, patch_path=patch_path)
        assert b_o2o_pat.loc["2020-01-01":"2025-06-25"].isna().sum() == 0
        assert np.isclose(b_c2c_pat.loc[pd.Timestamp("2020-11-13")], 12780.25 / 12719.950195 - 1.0, atol=1e-6)


def test_v3_o2o_510_dsr_pool_and_paper_table_consistency():
    # Consistent 510/510 O2O pool & bounded N_eff
    p510 = pd.read_csv(ROOT / "results/tables/v3_pool_510_o2o.csv")
    assert len(p510) == 510
    assert p510["ir_daily"].isna().sum() == 0

    dp = json.loads((ROOT / "results/tables/v3_dsr_pools_o2o.json").read_text(encoding="utf-8"))
    for key in ("pool_24_1d_o2o", "pool_96_all_base_o2o", "pool_294_nb05_o2o", "pool_510_all_grids_o2o"):
        assert 1.0 <= dp[key]["N_eff_participation"] <= dp[key]["N_nominal"]
        assert -1.0 <= dp[key]["mean_pairwise_corr"] <= 1.0
    assert "c2c_510_sensitivity_ref_only" in dp

    # Separate C2C vs O2O predictive target table
    icx = pd.read_csv(ROOT / "results/tables/v3_c2c_vs_o2o_ic_96.csv")
    assert len(icx) == 96
    assert int(icx[icx["horizon"] == 1]["pass_bh_c2c"].sum()) == 18
    assert int(icx[icx["horizon"] == 1]["pass_by_c2c"].sum()) == 15
    assert int(icx[icx["horizon"] == 1]["pass_bh_o2o"].sum()) == 15
    assert int(icx[icx["horizon"] == 1]["pass_by_o2o"].sum()) == 5

    # Verify generated LaTeX paper tables match v3 saved CSV/JSON outputs verbatim
    o2o = pd.read_csv(ROOT / "results/tables/v3_o2o_primary_audit.csv").set_index("strategy")
    tab_p = (ROOT / "my_rp/ieee_paper_final/tables_8p/tab_m_o2o_portfolio.tex").read_text(encoding="utf-8")
    assert f"{o2o.loc['BENCH_EW15_TR_O2O', 'cagr_pct']:.2f}\\%" in tab_p
    assert f"{o2o.loc['BENCH_NSEI_PR_O2O_PATCHED', 'cagr_pct']:.2f}\\%" in tab_p
    assert f"{o2o.loc['20d_XGB_Cls_Base36_Top5Tr20', 'cagr_pct']:.2f}\\%" in tab_p

    pw = json.loads((ROOT / "results/tables/v3_o2o_power_analysis.json").read_text(encoding="utf-8"))
    tab_pw = (ROOT / "my_rp/ieee_paper_final/tables_8p/tab_m_power.tex").read_text(encoding="utf-8")
    assert f"{pw['by_method']['newey_west_L20']['mde_ann_alpha_80pct_pp']:.2f}" in tab_pw
    assert f"{pw['by_method']['mbb_bl20']['mde_ann_alpha_80pct_pp']:.2f}" in tab_pw

    # Verify key reproducibility files actually exist on disk
    assert (ROOT / ".github/workflows/ci.yml").is_file()
    assert (ROOT / "results/tables/provenance_manifest.json").is_file()
    assert (ROOT / "my_rp/ieee_paper_final/supplementary.pdf").is_file()
    assert (ROOT / "my_rp/ieee_paper_final/research_paper_final.pdf").is_file()


