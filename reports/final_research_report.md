# Horizon- and Regime-Specific ML for Stock Return Prediction (NSE)
## Audited Research Report

**Market**: National Stock Exchange of India (NSE) — 15 Large-Cap Equities + `^NSEI` (Nifty 50 Price-Return Index)  
**Period**: 2015-01-01 to 2025-06-27 (OOS evaluation: 2020-01-01 to 2025-06-26)  
**Report Generated**: 2026-12-20 *(100% programmatically from verified CSV/JSON outputs — zero hardcoded headline stats)*  
**Cost Basis**: Zero-brokerage NSE equity delivery **23 bps statutory RT** (0.10% STT on *both* buy and sell legs + 0.015% stamp duty buy + 0.00297% Oct-2024 exchange + 0.0001% SEBI + 0.0001% IPFT + 18% GST = ~22.25 bps rounded conservatively to 23 bps) + **5 bps slippage = 28 bps effective RT** (sensitivity: 0–50 bps; futures-proxy L/S: 10 bps RT). Zerodha CDSL DP charge (`INR 13.50 + 18% GST = INR 15.93`/scrip/sell-day) noted as a small-account drag.  
**Turnover Convention**: Standard **one-way turnover** (`0.5 × Σ|w_t − w_{t−1}|`). Two-way gross traded notional is `2×` one-way. Cost = `one_way_turn × RT_bps = two_way_turn × RT_bps / 2`.  
**Excess-Return Risk-Free Rate**: `rf = 6.0%` annualized (approximate Indian T-bill/overnight cash proxy)  

---

## 1. Executive Summary & Honest Publication Verdict

This report separates two distinct experimental tracks to preserve full provenance and prevent mixing legacy and upgraded results:

1. **Track B (Unpurged Legacy 44-Feature Baseline, `artifacts/kaggle/`)**: Original 5-model suite (`Naive`, `LogReg`, `RF`, `XGB`, `LSTM`) evaluated at `1d`/`5d` horizons. **Disclosure**: saved Kaggle artifacts used **zero purge and zero embargo** (`split_1` `train_rows = 18,435` for both `1d` and `5d`); current patched `notebooks/01–03` cannot reproduce those legacy CSVs verbatim. Re-evaluated locally with full non-overlapping 5d windows (dropping trailing NaN & incomplete stub windows and phantom missing-return dates), exact `28 bps` RT costs, and proper probabilistic calibration metrics (`Brier`, `LogLoss`, `Brier_Skill`, 10-bin `ECE`).
2. **Track A (Upgraded v2 75-Feature Cross-Sectional Suite, `artifacts/upgraded_models/`)**: Adjusted, scale-invariant 75-feature pipeline across 4 horizons (`1d`, `5d`, `10d`, `20d`) with strict `h + 1` unique-date label purging + 5-day embargo (**24/24 audits PASSED**), NB05 re-run locally from patched `src/train_upgraded_models.py` (`artifacts/upgraded_models/predictions_all_splits.csv` — zero `inner_va`/test scaler leak, causal per-date `y_pred_dir`), 3-way exact key alignment (**81,060 / 81,060 keys** across NB04/05/06; **0 NaN/Inf/duplicates**), Newey–West HAC inference, BH-FDR correction across **96 base model × horizon tests** (plus zero-fill collapse sensitivity), collapse-free fixed-tree `75 vs 35` XGB feature ablation (3 seeds), tie-fair portfolio execution, dividend-vs-price benchmark decomposition, internal style-factor proxy regressions, multi-pool DSR (full grid, `Top5Tr20`-only, unified `24×4`, and NW-adjusted), `2025-03-18` stale-bar sensitivity, statistical power analysis, and a decoupled **5-protocol** RQ4 leakage ablation.

**Bottom Line:** Short-horizon **1-day** cross-sectional predictability survives Newey–West HAC and BH-FDR correction (**20/96** tests pass `q < 0.05`: `1d: 18`, `10d: 1`, `20d: 1`; zero-fill collapse sensitivity: **20/96**: `1d: 18`, `10d: 1`, `20d: 1`; top `1d` model **`ElasticNet_CS`** = `+0.0346`, `NW t = +4.01`, `q = 1.16e-03`; `XGB_Rank_CS` = `+0.0272`, `NW t = +3.41`). Note that `XGB_Cls_Raw` (`5d`/`10d`/`20d`) and `XGB_Cls_Base36` exhibit constant cross-section early-stopping days (marked `†` in Section 7; full counts in `results/tables/v2_collapse_diagnostics.csv`). **Zero** trading strategies achieve statistically significant post-cost alpha over date-matched `EW-15 (TR)` at `28 bps` RT (best `NW t = +1.36`, `style_α NW t ≤ +1.34`, `DSR ≤ 0.007` at `N=24` and **`≤ 0.000`** at `N=294` on the full grid, **`≤ 0.295`** on the tie-fair `Top5Tr20`-only pool, `≤ 0.398` on the unified `24×4` pool).

---

## 2. Data Audit, Stale-Bar Sensitivity & Benchmark Decomposition

- **Dataset**: `41,416 × 114` (`38,835` stock rows across 15 NSE large-caps + `2,581` `^NSEI` rows; `2,589` trading dates).
- **Known Data Anomalies**: `8` dates absent from `^NSEI` (`max |Close − Adj Close| = 0.0000`) and `15` zero-volume stock rows (`MARUTI.NS` `2015-08-12` + a **Yahoo Finance stale-bar glitch on `2025-03-18`** affecting 14/15 tickers except `ITC.NS`), creating all `910` OOS NaN feature cells (`280` rows, `20` dates: `2025-03-18` to `2025-04-17`). Excluding those `20` trading days changes pooled CS-IC by at most **`0.00501`** (`10d Ridge_CS`; `results/tables/v2_stale_bar_sensitivity.csv`).
- **PR vs TR Benchmark Decomposition (`2020-01-01` to `2025-06-26`, `n = 1,359` days = `5.39` yrs)**:
  - `^NSEI Nifty 50` (**Price Return**, Yahoo `Adj Close == Close`, ex-dividends): **14.79%** CAGR | Sharpe(rf=0) `0.83` | Sharpe(rf=6%) `0.51` | Max DD `-38.44%`
  - `EW-15 Close` (**Price Return**, ex-dividends — apples-to-apples vs `^NSEI`): **16.83%** CAGR | Sharpe(rf=0) `0.91` | Sharpe(rf=6%) `0.60` | Max DD `-37.64%`
  - `EW-15 Adj Close` (**Total Return**, incl. reinvested dividends): **18.29%** CAGR | Sharpe(rf=0) `0.97` | Sharpe(rf=6%) `0.66` | Max DD `-37.60%`
  - `EW-15 + VolTg` (**TR, 0 bps, 6% cash**, causal vol-target control): **17.09%** CAGR | Sharpe(rf=0) `1.16` | Sharpe(rf=6%) `0.75` | Max DD `-23.40%`
  - **Exact Decomposition of `+3.49 pp/yr` Total Gap**: **`+1.46 pp/yr` dividends** (~42%) + **`+2.03 pp/yr` pure price survivorship/concentration/equal-weight**.
- **Statistical Power (`80%` power, `α = 0.05` two-sided; ref `20d_XGB_Cls_Base36_Top5Tr20`, `n = 1,340` days = `5.32` yrs vs `1d` OOS `1,359` days = `5.39` yrs)**: Annualized tracking error `4.44%` → SE(α) = **`1.93 pp/yr`**, MDE(α) = **`5.40 pp/yr`** (`17.2` OOS years needed to detect a `3 pp/yr` alpha).

---

## 3. Validation Protocol & Reproducibility Patches

| Split | Train Window | Test Period | Stock Low/Med/High % | Mkt Low/Med/High % |
|-------|--------------|-------------|----------------------|--------------------|
| `split_1` | 2015–2019 | 2020 | 12.7/20.8/66.6% | 1.6/15.5/82.9% |
| `split_2` | 2015–2020 | 2021 | 31.3/35.4/33.3% | 34.3/19.4/46.4% |
| `split_3` | 2015–2021 | 2022 | 28.2/43.2/28.7% | 19.4/19.4/61.3% |
| `split_4` | 2015–2022 | 2023 | 77.6/18.8/3.7% | 72.2/27.8/0.0% |
| `split_5` | 2015–2023 | 2024 | 38.1/41.2/20.7% | 37.4/40.2/22.4% |
| `split_6_final` | 2015–2024 | 2025 H1 | 38.8/36.0/25.1% | 14.9/51.2/33.9% |

- **Purge & Embargo (Track A)**: `h + 1` unique trading dates purged + 5 trading-day embargo (`min gap_trading_days =` `1d: 7`, `5d: 11`, `10d: 16`, `20d: 26`). Track B legacy Kaggle archives (`artifacts/kaggle/`) used **zero purge/embargo** (`split_1` `train_rows = 18,435`).
- **Validation Imputation Fix**: `src/walk_forward_validation.py` imputes `NaN`/`Inf` with training-fold medians (`train_medians`), matching `scaler.fit()`. Note disclosure: archived Kaggle `notebooks/04_upgraded_lstm_gru_kaggle.ipynb` used zero imputation (`clean(X)`) prior to scaling.
- **Re-run Locally (`src/train_upgraded_models.py`)**: All 15 NB05 tabular models regenerated locally with `inner_tr`-only median imputation/scaling and causal per-date `XGB_Rank_CS` binarization. Note: `XGB_Cls_Base36` trains on **35** scale-invariant features (`day_of_week` replaced by `dow_sin`/`dow_cos`); legacy key retained for cross-archive continuity.
- **Tie-Fair Everywhere**: Alphabetical `method="first"` eliminated in `strategy_optimizer.py`, `cross_family_ensemble.py`, `mega_ensemble_stacking.py`, and `notebooks/06_ann_deep_ensemble_kaggle.ipynb`. *(Disclosure: Kaggle's exported `artifacts/upgraded_models/notebook-6/__notebook_source__.ipynb` is plain Python text and used `method="first"` for an unused `top5_bot5_bps` diagnostic; final tables recompute everything tie-fairly from `predictions_all_splits.csv`.)*

---

## 4. Track B: Predictive Performance & Calibration (Unpurged Legacy 44-Feat Baseline)

### 1-day Horizon

| Horizon   | Model   |   Accuracy |   ROC-AUC | Gross CAGR   | Net CAGR   |   Gross Sharpe | Max DD   | Cost Drag   |   Brier |   LogLoss |   Brier_Skill |    ECE |
|:----------|:--------|-----------:|----------:|:-------------|:-----------|---------------:|:---------|:------------|--------:|----------:|--------------:|-------:|
| 1d        | Naive   |     0.5132 |    0.5    | 18.5%        | 18.3%      |           1.19 | -14.2%   | 0.2 pp      |  0.4861 |   16.789  |       -0.9461 | 0.4861 |
| 1d        | LogReg  |     0.4993 |    0.506  | 13.9%        | -14.1%     |           0.85 | -15.3%   | 27.9 pp     |  0.2507 |    0.6945 |       -0.0037 | 0.0219 |
| 1d        | RF      |     0.5077 |    0.5138 | 24.6%        | -8.8%      |           1.33 | -16.4%   | 33.4 pp     |  0.2502 |    0.6935 |       -0.0016 | 0.019  |
| 1d        | XGB     |     0.5125 |    0.5174 | 26.4%        | -6.6%      |           1.44 | -14.9%   | 32.9 pp     |  0.2522 |    0.6978 |       -0.0098 | 0.0381 |
| 1d        | LSTM    |     0.5052 |    0.5019 | 15.8%        | 9.7%       |           1.02 | -16.3%   | 6.2 pp      |  0.2503 |    0.6937 |       -0.002  | 0.0176 |

### 5-day Horizon

| Horizon   | Model   |   Accuracy |   ROC-AUC | Gross CAGR   | Net CAGR   |   Gross Sharpe | Max DD   | Cost Drag   |   Brier |   LogLoss |   Brier_Skill |    ECE |
|:----------|:--------|-----------:|----------:|:-------------|:-----------|---------------:|:---------|:------------|--------:|----------:|--------------:|-------:|
| 5d        | Naive   |     0.5358 |    0.5    | 17.6%        | 17.4%      |           1.17 | -11.4%   | 0.2 pp      |  0.4606 |   15.908  |       -0.8546 | 0.4606 |
| 5d        | LogReg  |     0.4929 |    0.4955 | 8.0%         | 1.2%       |           0.62 | -13.9%   | 6.9 pp      |  0.2517 |    0.6967 |       -0.0138 | 0.0527 |
| 5d        | RF      |     0.5044 |    0.5118 | 12.0%        | 4.4%       |           0.94 | -14.8%   | 7.5 pp      |  0.2508 |    0.6948 |       -0.0101 | 0.0501 |
| 5d        | XGB     |     0.5192 |    0.5176 | 17.7%        | 12.0%      |           1.17 | -13.8%   | 5.7 pp      |  0.2543 |    0.7027 |       -0.0242 | 0.0596 |
| 5d        | LSTM    |     0.525  |    0.4892 | 18.0%        | 15.8%      |           1.17 | -11.3%   | 2.2 pp      |  0.2506 |    0.6944 |       -0.0091 | 0.0251 |

### Probabilistic Calibration (Replacing Legacy Return-Scale Proxy Metrics)

> Legacy `MAE`/`MSE`/`RMSE`/`MAPE`/`R2` computed on `y_prob - 0.5` vs continuous returns are retained in `results/tables/regression_metrics.csv` as deprecated proxies only; classifiers should be judged on **proper scoring rules** (`Brier`, `Brier_Skill`, `LogLoss`, `LogLoss_Skill`, and 10-bin `ECE`).

|   Horizon | Model   |   BaseRate |   Brier |   Brier_Skill |   LogLoss |   LogLoss_Skill |    ECE |
|----------:|:--------|-----------:|--------:|--------------:|----------:|----------------:|-------:|
|         1 | Naive   |     0.5139 |  0.4861 |       -0.9461 |   16.789  |        -23.2374 | 0.4861 |
|         1 | LogReg  |     0.5139 |  0.2507 |       -0.0037 |    0.6945 |         -0.0027 | 0.0219 |
|         1 | RF      |     0.5139 |  0.2502 |       -0.0016 |    0.6935 |         -0.0012 | 0.019  |
|         1 | XGB     |     0.5139 |  0.2522 |       -0.0098 |    0.6978 |         -0.0074 | 0.0381 |
|         1 | LSTM    |     0.5139 |  0.2503 |       -0.002  |    0.6937 |         -0.0014 | 0.0176 |
|         5 | Naive   |     0.5394 |  0.4606 |       -0.8546 |   15.908  |        -22.0613 | 0.4606 |
|         5 | LogReg  |     0.5394 |  0.2517 |       -0.0138 |    0.6967 |         -0.0101 | 0.0527 |
|         5 | RF      |     0.5394 |  0.2508 |       -0.0101 |    0.6948 |         -0.0073 | 0.0501 |
|         5 | XGB     |     0.5394 |  0.2543 |       -0.0242 |    0.7027 |         -0.0188 | 0.0596 |
|         5 | LSTM    |     0.5394 |  0.2506 |       -0.0091 |    0.6944 |         -0.0067 | 0.0251 |

---

## 5. Track B: Trading Performance & Cost Sensitivity (28 bps Effective RT)

Re-evaluated on legacy `artifacts/kaggle/` predictions with full non-overlapping 5d windows (dropping trailing all-NaN & `<5`-day stub windows and missing-return dates such as `2025-06-27`), exact **one-way turnover** convention, and **28 bps RT** (`23 bps` statutory + `5 bps` slippage). Mean `BuyAndHold` CAGR across 6 splits: **18.49%**.

### Transaction Cost Sweep (Mean Net CAGR across 6 Splits)

|   horizon | model   | 0 bps   | 23 bps   | 28 bps   | 50 bps   |
|----------:|:--------|:--------|:---------|:---------|:---------|
|         1 | LSTM    | 15.83%  | 10.74%   | 9.67%    | 5.07%    |
|         1 | LogReg  | 13.85%  | -9.66%   | -14.08%  | -31.04%  |
|         1 | Naive   | 18.49%  | 18.32%   | 18.29%   | 18.14%   |
|         1 | RF      | 24.57%  | -3.62%   | -8.84%   | -28.68%  |
|         1 | XGB     | 26.38%  | -1.39%   | -6.56%   | -26.26%  |
|         5 | LSTM    | 17.97%  | 16.16%   | 15.77%   | 14.07%   |
|         5 | LogReg  | 8.01%   | 2.34%    | 1.16%    | -3.93%   |
|         5 | Naive   | 17.57%  | 17.41%   | 17.38%   | 17.22%   |
|         5 | RF      | 11.96%  | 5.73%    | 4.42%    | -1.14%   |
|         5 | XGB     | 17.71%  | 12.97%   | 11.97%   | 7.66%    |

### Track B Ranking Stability & Regime-Conditional Routing

- **Model Accuracy Ranking Stability (Kendall's W, 6 splits)**: `1d W = 0.2778 (p = 0.1546)`, `5d W = 0.3444 (p = 0.0823)` (weak agreement).
- **Date-Level Modal Regime Routing (28 bps RT, splits 2–6)**: mean conditional CAGR **`5.14%`** vs global XGB **`-9.36%`** (`+14.49 pp`) vs global Naive **`17.64%`** (`-12.50 pp`).

---

## 6. Reproducible Feature Importance (SHAP, 75 Features, Fixed 150 Trees)

Computed via `TreeExplainer` on the **exact 75-feature `feature_list.txt`** using train-median imputation, strict `h + 1 + 5` purging, and **tie-corrected average-rank Kendall's `W`** (`results/tables/explainability_summary.json`). Fixed 150-tree conservative XGBoost prevents early-stopping split collapse (early-stopped comparison also saved in `shap_diagnostics.csv`: max 5d split mass share dropped from **34.9%** under early stopping to **21.9%** under fixed 150 trees).

### A. Raw Direction Target (`fwd_label_{h}d`) — Top 5 Features

**1-day Horizon**

| feature             |   mean_abs_shap |
|:--------------------|----------------:|
| mkt_return_1d       |        0.039987 |
| close_loc_value     |        0.028998 |
| mkt_sma_20_50_ratio |        0.024452 |
| cs_z_return_2d      |        0.023693 |
| overnight_gap_1d    |        0.016244 |

**5-day Horizon**

| feature                |   mean_abs_shap |
|:-----------------------|----------------:|
| mkt_sma_20_50_ratio    |        0.069413 |
| mkt_vol_20d            |        0.062826 |
| mkt_return_5d          |        0.058082 |
| mkt_return_20d         |        0.031685 |
| mkt_price_sma_ratio_50 |        0.025738 |

- **Cross-Split Stability (Raw-Dir Fixed-150, tie-corr `W`, 6 splits)**: `1d W = 0.7468` (`r = 0.6961`), `5d W = 0.7573` (`r = 0.7088`), `10d W = 0.8033`, `20d W = 0.8385`.
- **Early-Stopped Diagnostic (tie-corr `W`, 6 splits)**: `1d W = 0.5147` (`r = 0.4109`), `5d W = 0.5697` (`r = 0.4864`), `10d W = 0.6245`, `20d W = 0.5840`.
- **Cross-Regime Spearman Correlation (Raw-Dir Fixed-150)**: `1d` (High vs Low: 0.9579, High vs Medium: 0.9905, Low vs Medium: 0.9728) · `5d` (High vs Low: 0.9733, High vs Medium: 0.9854, Low vs Medium: 0.9904).

### B. Cross-Sectional Excess Target (`fwd_cs_label_{h}d`) — Top 5 Features

> Because raw direction (`> 0%`) is dominated by market-wide drift, raw-dir SHAP naturally ranks market-level `mkt_*` features highest. Computing SHAP on the **cross-sectional excess target (`> cross-sectional mean`)** isolates stock-selection drivers (`results/tables/feature_rankings_cs.csv`, `shap_stability_cs.csv`).

**1-day Horizon (CS Excess)**

| feature              |   mean_abs_shap |
|:---------------------|----------------:|
| close_loc_value      |        0.02507  |
| cs_rank_return_2d    |        0.019619 |
| intraday_ret_5d_mean |        0.012573 |
| volatility_10d       |        0.011735 |
| cs_z_return_2d       |        0.011107 |

**5-day Horizon (CS Excess)**

| feature                 |   mean_abs_shap |
|:------------------------|----------------:|
| cs_z_amihud_20d         |        0.034611 |
| volatility_20d          |        0.027487 |
| cs_rank_rsi_14          |        0.027261 |
| vol_ratio_vs_mkt_20d    |        0.021096 |
| cs_rank_close_loc_value |        0.020701 |

- **Cross-Split Stability (CS-Excess Fixed-150, tie-corr `W`, 6 splits)**: `1d W = 0.7244` (`r = 0.6693`), `5d W = 0.8253` (`r = 0.7903`), `10d W = 0.8199`, `20d W = 0.8485`.
- **Cross-Regime Spearman Correlation (CS-Excess Fixed-150)**: `1d` (Low vs Medium: 0.9398, High vs Low: 0.8800, High vs Medium: 0.9772) · `5d` (Low vs Medium: 0.9797, High vs Low: 0.9519, High vs Medium: 0.9818).

---

## 7. Track A (v2): Cross-Sectional Predictive Evaluation (24 Base Models, 96 Tests)

Using **Newey–West HAC** standard errors (`nw_lag = {1: 7, 5: 7, 10: 12, 20: 22}`) and **Benjamini–Hochberg FDR** across all `96` base `model × horizon` tests:
- Pass `nw_p < 0.05`: **34/96**
- Pass **BH-FDR `q < 0.05`**: **20/96** (`1d: 18`, `10d: 1`, `20d: 1`)
- Pass **BH-FDR `q < 0.05` (zero-filled constant days)**: **20/96** (`1d: 18`, `10d: 1`, `20d: 1`)
- Pass **Bonferroni `p < 0.05/96`**: **10/96**

### Top 5 Base Models per Horizon (`results/tables/v2_ic_stats_hac_fdr.csv`)

*(† denotes partial early-stop collapse with constant cross-section days; exact count shown in parentheses.)*

| Horizon   | Model               |   CS-IC (All) | NW 95% CI          |   NW t |   BH q (96) | FDR<0.05   |   2025 H1 IC | Splits>0   |
|:----------|:--------------------|--------------:|:-------------------|-------:|------------:|:-----------|-------------:|:-----------|
| 1d        | ElasticNet_CS       |        0.0346 | [+0.0177, +0.0515] |   4.01 |   0.001162  | Yes        |       0.0123 | 6/6        |
| 1d        | LogReg_CS           |        0.0339 | [+0.0183, +0.0495] |   4.25 |   0.0009999 | Yes        |       0.032  | 6/6        |
| 1d        | RF_Raw              |        0.0328 | [+0.0174, +0.0483] |   4.16 |   0.0009999 | Yes        |       0.0426 | 6/6        |
| 1d        | CatBoost_Rank_CS    |        0.0327 | [+0.0174, +0.0481] |   4.17 |   0.0009999 | Yes        |       0.0514 | 6/6        |
| 1d        | LGBM_Cls_CS         |        0.0321 | [+0.0164, +0.0477] |   4.01 |   0.001162  | Yes        |       0.0604 | 6/6        |
| 5d        | RF_Raw              |        0.0312 | [+0.0065, +0.0558] |   2.48 |   0.05722   | No         |       0.0835 | 6/6        |
| 5d        | CatBoost_Cls_CS     |        0.0305 | [+0.0058, +0.0551] |   2.42 |   0.06456   | No         |       0.0302 | 6/6        |
| 5d        | LGBM_Huber_CS       |        0.03   | [+0.0051, +0.0548] |   2.36 |   0.06965   | No         |       0.0147 | 6/6        |
| 5d        | ExtraTrees_CS       |        0.0299 | [+0.0035, +0.0562] |   2.22 |   0.09022   | No         |       0.0039 | 6/6        |
| 5d        | ANN_RankMLP_CS      |        0.029  | [+0.0031, +0.0549] |   2.2  |   0.09146   | No         |       0.0032 | 6/6        |
| 10d       | XGB_Cls_Base36†(51) |        0.039  | [+0.0119, +0.0662] |   2.82 |   0.02592   | Yes        |      -0.0275 | 5/6        |
| 10d       | ANN_RankMLP_CS      |        0.0307 | [-0.0027, +0.0642] |   1.8  |   0.1868    | No         |      -0.0093 | 4/6        |
| 10d       | ExtraTrees_CS       |        0.0251 | [-0.0109, +0.0611] |   1.37 |   0.2994    | No         |      -0.0348 | 4/6        |
| 10d       | ANN_ResMLP_CS       |        0.0233 | [-0.0086, +0.0553] |   1.43 |   0.283     | No         |      -0.0083 | 4/6        |
| 10d       | CatBoost_Huber_CS   |        0.0224 | [-0.0087, +0.0535] |   1.41 |   0.2869    | No         |       0.0403 | 4/6        |
| 20d       | XGB_Cls_Base36†(8)  |        0.0592 | [+0.0223, +0.0960] |   3.15 |   0.009827  | Yes        |       0.01   | 6/6        |
| 20d       | XGB_Huber_CS†(18)   |        0.0426 | [-0.0024, +0.0875] |   1.85 |   0.1744    | No         |      -0.0258 | 4/6        |
| 20d       | LGBM_Huber_CS       |        0.034  | [-0.0127, +0.0808] |   1.43 |   0.283     | No         |      -0.1053 | 5/6        |
| 20d       | LGBM_Cls_CS         |        0.0333 | [-0.0071, +0.0738] |   1.61 |   0.2552    | No         |      -0.0594 | 5/6        |
| 20d       | CatBoost_Cls_CS     |        0.0312 | [-0.0082, +0.0706] |   1.55 |   0.2632    | No         |      -0.0702 | 5/6        |

### Early-Stop Collapse Diagnostics (`results/tables/v2_collapse_diagnostics.csv`)

|   horizon | model          |   n_dates |   n_const_days |   n_valid_days |   min_split_uniq |
|----------:|:---------------|----------:|---------------:|---------------:|-----------------:|
|         1 | XGB_Cls_Base36 |      1359 |              2 |           1357 |                6 |
|         5 | XGB_Cls_Base36 |      1355 |              8 |           1347 |                8 |
|         5 | XGB_Cls_CS     |      1355 |             10 |           1345 |                6 |
|         5 | XGB_Cls_Raw    |      1355 |            379 |            976 |                6 |
|        10 | XGB_Cls_Base36 |      1350 |             51 |           1299 |                7 |
|        10 | XGB_Cls_Raw    |      1350 |            345 |           1005 |                6 |
|        10 | XGB_Huber_CS   |      1350 |              1 |           1349 |                7 |
|        20 | XGB_Cls_Base36 |      1340 |              8 |           1332 |                8 |
|        20 | XGB_Cls_Raw    |      1340 |            413 |            927 |                6 |
|        20 | XGB_Huber_CS   |      1340 |             18 |           1322 |                7 |

### Paired Newey–West HAC Difference Tests (`results/tables/v2_paired_tests.csv`)

| comparison                                       | horizon   |   diff_ic | 95% CI             |   nw_t |   nw_p |
|:-------------------------------------------------|:----------|----------:|:-------------------|-------:|-------:|
| XGB_Cls_Raw vs XGB_Cls_Base36 (75 vs 35 feat)    | 1d        |   -0.0018 | [-0.0156, +0.0121] |  -0.25 | 0.8044 |
| XGB_Cls_Raw vs XGB_Cls_Base36 (75 vs 35 feat)    | 5d        |    0.0037 | [-0.0215, +0.0289] |   0.28 | 0.7754 |
| XGB_Cls_Raw vs XGB_Cls_Base36 (75 vs 35 feat)    | 10d       |   -0.0441 | [-0.0737, -0.0145] |  -2.92 | 0.0035 |
| XGB_Cls_Raw vs XGB_Cls_Base36 (75 vs 35 feat)    | 20d       |   -0.0435 | [-0.0925, +0.0056] |  -1.74 | 0.0825 |
| ANN_RankMLP_CS vs ANN_ResMLP_CS (IC+LN vs Huber) | 1d        |    0.0031 | [-0.0041, +0.0102] |   0.84 | 0.4025 |
| ANN_RankMLP_CS vs ANN_ResMLP_CS (IC+LN vs Huber) | 5d        |    0.0103 | [+0.0012, +0.0195] |   2.21 | 0.0273 |
| ANN_RankMLP_CS vs ANN_ResMLP_CS (IC+LN vs Huber) | 10d       |    0.0074 | [-0.0046, +0.0194] |   1.21 | 0.2283 |
| ANN_RankMLP_CS vs ANN_ResMLP_CS (IC+LN vs Huber) | 20d       |   -0.0112 | [-0.0293, +0.0069] |  -1.21 | 0.2269 |
| XGB_Rank_CS vs Reversal2d                        | 1d        |    0.0089 | [-0.0054, +0.0232] |   1.22 | 0.2219 |
| XGB_Rank_CS vs Reversal2d                        | 5d        |    0.004  | [-0.0183, +0.0262] |   0.35 | 0.7273 |
| XGB_Rank_CS vs Reversal2d                        | 10d       |   -0.0042 | [-0.0383, +0.0300] |  -0.24 | 0.812  |
| XGB_Rank_CS vs Reversal2d                        | 20d       |    0.015  | [-0.0188, +0.0489] |   0.87 | 0.3836 |
| RF_Raw vs Reversal2d                             | 1d        |    0.0145 | [+0.0028, +0.0262] |   2.43 | 0.0151 |
| RF_Raw vs Reversal2d                             | 5d        |    0.0097 | [-0.0134, +0.0328] |   0.82 | 0.4095 |
| RF_Raw vs Reversal2d                             | 10d       |    0.0017 | [-0.0321, +0.0355] |   0.1  | 0.9222 |
| RF_Raw vs Reversal2d                             | 20d       |    0.021  | [-0.0118, +0.0537] |   1.26 | 0.209  |
| XGB_Rank_CS vs Ridge_CS                          | 1d        |   -0.0024 | [-0.0175, +0.0127] |  -0.31 | 0.7591 |
| XGB_Rank_CS vs Ridge_CS                          | 5d        |    0.0115 | [-0.0098, +0.0329] |   1.06 | 0.289  |
| XGB_Rank_CS vs Ridge_CS                          | 10d       |    0.0044 | [-0.0234, +0.0322] |   0.31 | 0.7553 |
| XGB_Rank_CS vs Ridge_CS                          | 20d       |    0.0089 | [-0.0252, +0.0430] |   0.51 | 0.609  |
| CS_Transformer vs GRU_Huber_CS (uncontrolled)    | 1d        |    0.0083 | [-0.0052, +0.0218] |   1.21 | 0.2275 |
| CS_Transformer vs GRU_Huber_CS (uncontrolled)    | 5d        |   -0.0043 | [-0.0267, +0.0181] |  -0.38 | 0.7056 |
| CS_Transformer vs GRU_Huber_CS (uncontrolled)    | 10d       |    0.0045 | [-0.0286, +0.0377] |   0.27 | 0.7883 |
| CS_Transformer vs GRU_Huber_CS (uncontrolled)    | 20d       |   -0.0065 | [-0.0493, +0.0362] |  -0.3  | 0.7654 |
| CS_Transformer vs LSTM_Huber_CS (uncontrolled)   | 1d        |    0.017  | [-0.0001, +0.0342] |   1.95 | 0.0516 |
| CS_Transformer vs LSTM_Huber_CS (uncontrolled)   | 5d        |    0.0101 | [-0.0175, +0.0377] |   0.72 | 0.4717 |
| CS_Transformer vs LSTM_Huber_CS (uncontrolled)   | 10d       |   -0.0019 | [-0.0396, +0.0358] |  -0.1  | 0.9196 |
| CS_Transformer vs LSTM_Huber_CS (uncontrolled)   | 20d       |   -0.0032 | [-0.0453, +0.0390] |  -0.15 | 0.8836 |
| SuperEns_Core3 vs SuperEns_TabTop (+GRU)         | 1d        |   -0.0032 | [-0.0087, +0.0022] |  -1.17 | 0.2412 |
| SuperEns_Core3 vs SuperEns_TabTop (+GRU)         | 5d        |    0.004  | [-0.0064, +0.0145] |   0.76 | 0.4461 |
| SuperEns_Core3 vs SuperEns_TabTop (+GRU)         | 10d       |   -0.0083 | [-0.0218, +0.0052] |  -1.21 | 0.2274 |
| SuperEns_Core3 vs SuperEns_TabTop (+GRU)         | 20d       |   -0.0016 | [-0.0187, +0.0156] |  -0.18 | 0.8582 |

### Collapse-Free Fixed-Tree XGB Feature Ablation (`75 vs 35`, 3 Seeds, `results/tables/v2_xgb_feature_ablation_fixed.csv`)

> Eliminates early-stopping collapse (`n_estimators = 150, max_depth = 3, lr = 0.03, min_child_weight = 80, reg_alpha = 0.5, reg_lambda = 5.0`, averaged across seeds `[42, 101, 202]`).

| horizon   | target   |   n_days |   ic_base35 |   seed_std_base35 |   ic_full75 |   seed_std_full75 |   diff_75_minus_35 |   diff_nw_t |   diff_nw_p |
|:----------|:---------|---------:|------------:|------------------:|------------:|------------------:|-------------------:|------------:|------------:|
| 1d        | RawDir   |     1359 |      0.0297 |            0.002  |      0.0323 |            0.0018 |             0.0026 |        0.4  |      0.6917 |
| 1d        | CSDir    |     1359 |      0.0262 |            0.0034 |      0.0366 |            0.0021 |             0.0103 |        1.98 |      0.0479 |
| 5d        | RawDir   |     1355 |      0.0078 |            0.0041 |      0.0203 |            0.0016 |             0.0124 |        1.06 |      0.2881 |
| 5d        | CSDir    |     1355 |      0.0218 |            0.0042 |      0.0313 |            0.0014 |             0.0095 |        1.04 |      0.2979 |
| 10d       | RawDir   |     1350 |      0.0265 |            0.0027 |      0.0319 |            0.0056 |             0.0054 |        0.31 |      0.7558 |
| 10d       | CSDir    |     1350 |      0.0155 |            0.0033 |      0.019  |            0.001  |             0.0034 |        0.25 |      0.8022 |
| 20d       | RawDir   |     1340 |      0.049  |            0.0011 |      0.0476 |            0.0064 |            -0.0013 |       -0.06 |      0.9547 |
| 20d       | CSDir    |     1340 |      0.0313 |            0.0022 |      0.0208 |            0.0003 |            -0.0105 |       -0.52 |      0.6062 |

---

## 8. Track A (v2): Post-Cost Trading Audit (28 bps RT, One-Way Turnover, Dynamic Multi-Pool DSR)

Evaluated with tie-fair top-5 allocation, **one-way turnover** (`0.5 × Σ|w_t − w_{t−1}|`; `CoreTilt_Tr20` range: `1.90–2.90×/yr`, median `2.70×/yr`), date-matched `EW-15 (TR)` benchmarks, `EW-15 (PR)` vs `^NSEI (PR)` decomposition, open-to-open (`t+1` open → `t+2` open) execution check (`max |O2O − C2C| = 0.22 pp`), static average-weight hindsight test (`dynamic_add_pp = +0.01` to `+6.74 pp`), internal 5-factor style regression, and dynamic DSR across **four pools** (zero hardcoding):
- Full NB05 28 bps grid (`n = 294`, `std_ann = 0.849`, `E[max IR|24] = 1.681`, `E[max IR|294] = 2.453`) → **`DSR ≤ 0.007`** (`≤ 0.000` at `N=294`, `≤ 0.000` at `N=124`)
- Tie-fair `Top5Tr20`-only subset (`n = 56`, `std_ann = 0.430`, `E[max IR|24] = 0.851`) → **`DSR ≤ 0.295`** (`0.191` at `N=56`; `0.123` at `N=124`)
- Unified `24×4` NB04+05+06 `Top5Tr20` pool (`n = 96`, `std_ann = 0.369`, `E[max IR|24] = 0.731`) → **`DSR ≤ 0.398`** (`0.237` at `N=96`)
- Autocorrelation-adjusted NW-HAC excess-IR DSR (`Top5Tr20`, `N=24`) → **`DSR ≤ 0.272`**

| strategy                    |   cagr_pct |   sharpe_rf0 |   sharpe_rf6 |   max_dd_pct |   turn_x_yr |   alpha_vs_ew_pct | alpha_vs_ew_nw_t   | style_alpha_ann_pct   | style_alpha_nw_t   | dynamic_add_pp   | dsr_full_N24   | dsr_t20_N24   |   tie_days_pct |
|:----------------------------|-----------:|-------------:|-------------:|-------------:|------------:|------------------:|:-------------------|:----------------------|:-------------------|:-----------------|:---------------|:--------------|---------------:|
| BENCH_NSEI_Nifty50_PR       |      14.79 |         0.83 |         0.51 |       -38.44 |         0   |             -3.08 | —                  | —                     | —                  | —                | —              | —             |            0   |
| BENCH_EW15_Close_PR         |      16.83 |         0.91 |         0.6  |       -37.64 |         0   |             -1.24 | —                  | —                     | —                  | —                | —              | —             |            0   |
| BENCH_EW15_AdjClose_TR      |      18.29 |         0.97 |         0.66 |       -37.6  |         0   |              0    | —                  | —                     | —                  | —                | —              | —             |            0   |
| BENCH_EW15_VolTg6_TR        |      17.09 |         1.16 |         0.75 |       -23.4  |         0   |             -1.83 | —                  | —                     | —                  | —                | —              | —             |            0   |
| 1d_XGB_Rank_CS_Top5Tr20     |      15.06 |         0.83 |         0.52 |       -39    |         8.3 |             -2.77 | -2.08              | -3.47                 | -3.22              | 0.01             | 0.0            | 0.0           |           38.5 |
| 1d_SuperEns_TabTop_Top5Tr20 |      15.04 |         0.82 |         0.51 |       -40.17 |         8.3 |             -2.73 | -1.75              | -3.33                 | -2.84              | 0.11             | 0.0            | 0.0           |           84.9 |
| 5d_XGB_Rank_CS_Top5Tr20     |      19.99 |         1.03 |         0.72 |       -37.13 |         7.9 |              1.86 | 1.05               | 1.66                  | 1.04               | 4.94             | 0.002          | 0.167         |           21.2 |
| 5d_SuperEns_Core3_Top5Tr20  |      19.64 |         1.01 |         0.71 |       -37.56 |         8   |              1.57 | 0.82               | 1.04                  | 0.63               | 5.08             | 0.001          | 0.106         |           85.3 |
| 10d_RF_Raw_Top5Tr20         |      17.22 |         0.91 |         0.6  |       -40.75 |         7.7 |             -0.58 | -0.25              | -1.08                 | -0.52              | 2.52             | 0.0            | 0.013         |            0   |
| 10d_LSTM_Huber_CS_Top5Tr20  |      21.15 |         1.07 |         0.77 |       -36.81 |         8.1 |              2.73 | 1.14               | 2.37                  | 1.02               | 6.18             | 0.003          | 0.191         |            0   |
| 10d_ANN_RankMLP_CS_Top5Tr20 |      19.3  |         0.99 |         0.68 |       -39.27 |         7.5 |              1.26 | 0.58               | 0.26                  | 0.15               | 4.71             | 0.0            | 0.073         |            0   |
| 20d_RF_Raw_Top5Tr20         |      17.11 |         0.9  |         0.6  |       -39.66 |         7.9 |             -0.53 | -0.21              | -1.21                 | -0.56              | 2.76             | 0.0            | 0.015         |            0   |
| 20d_XGB_Cls_Base36_Top5Tr20 |      21.16 |         1.1  |         0.79 |       -37.12 |         8.1 |              2.74 | 1.36               | 1.94                  | 1.03               | 6.74             | 0.007          | 0.295         |           41   |
| 10d_LSTM_Huber_CS_VolTg6    |      19.9  |         1.29 |         0.89 |       -22.5  |         8.1 |              2.69 | 1.29               | 3.68                  | 1.34               | 5.82             | 0.004          | 0.233         |            0   |
| 10d_RF_Raw_VolTg6           |      16.05 |         1.1  |         0.68 |       -26.1  |         7.8 |             -0.62 | -0.29              | 0.22                  | 0.09               | 2.22             | 0.0            | 0.011         |            0   |
| 20d_XGB_Cls_Base36_VolTg6   |      19.4  |         1.3  |         0.89 |       -22.86 |         8.1 |              2.28 | 1.22               | 2.93                  | 1.15               | 5.78             | 0.005          | 0.249         |           41   |

**Highlights:**
- Top `28 bps` net performers: **`10d LSTM_Huber_CS Top5Tr20`** (`21.15%`, `Sh6 = 0.77`, `NW t = +1.14`), **`10d RF_Raw Top5Tr20`** (`17.22%`, `NW t = -0.25`), **`20d XGB_Cls_Base36 Top5Tr20`** (`21.16%`, `NW t = +1.36`), and **`10d LSTM_Huber_CS VolTg6`** (`19.90%`, `DD = -22.50%`, `style_α NW t = +1.34` vs `EW-15 + VolTg6` benchmark `17.09%`, `DD = -23.40%`).
- **Daily turnover destruction**: `1d Ensemble_CS EW_Pos` (`86.1×/yr` one-way) yields **`-4.31%`** (`NW t = -7.91`, `DD = -44.45%`), whereas 20-day tranche smoothing on `1d XGB_Rank_CS Top5Tr20` (`8.3×/yr` one-way) retains **`15.06%`**.
- **None** beat `EW-15 (TR)` significantly after NW-HAC (`max t = +1.36`), style factors (`max t = +1.34`), or DSR (`≤ 0.295` tie-fair `Top5Tr20`; `≤ 0.000` full pool).

---

## 9. Regime, Horizon & Decoupled 5-Protocol RQ4 Leakage Ablation

### Volatility-Regime Distribution & Calendar-Year Confounding

| split         |   n_rows |   n_dates |   low_pct |   med_pct |   high_pct |   mkt_low_pct |   mkt_med_pct |   mkt_high_pct |
|:--------------|---------:|----------:|----------:|----------:|-----------:|--------------:|--------------:|---------------:|
| split_1       |     3765 |       251 |      12.7 |      20.8 |       66.6 |           1.6 |          15.5 |           82.9 |
| split_2       |     3720 |       248 |      31.3 |      35.4 |       33.3 |          34.3 |          19.4 |           46.4 |
| split_3       |     3720 |       248 |      28.2 |      43.2 |       28.7 |          19.4 |          19.4 |           61.3 |
| split_4       |     3675 |       245 |      77.6 |      18.8 |        3.7 |          72.2 |          27.8 |            0   |
| split_5       |     3690 |       246 |      38.1 |      41.2 |       20.7 |          37.4 |          40.2 |           22.4 |
| split_6_final |     1815 |       121 |      38.8 |      36   |       25.1 |          14.9 |          51.2 |           33.9 |

- **v2 Regime Heterogeneity (Cochran Q across Low/Med/High vol)**: **`2/60`** tests pass `p < 0.05` (caveat: regime-filtered series contain non-contiguous gaps — max `n_gaps`: Low `32`, Med `47`, High `16` in `v2_regime_analysis.csv` — and overlapping horizons violate independence across regimes).

### v2 Causal Regime-Conditional Routing (`28 bps` RT, splits 2–6)

|   horizon |   routed_cagr_pct |   routed_sharpe_rf6 |   global_rf_cagr_pct |   ew_bh_cagr_pct |   vs_global_rf_pp |   vs_ew_pp |   alpha_nw_t |
|----------:|------------------:|--------------------:|---------------------:|-----------------:|------------------:|-----------:|-------------:|
|         1 |             13.95 |                0.55 |                13.62 |            17.53 |              0.33 |      -3.57 |        -1.77 |
|         5 |             19.38 |                0.86 |                17.83 |            17.03 |              1.54 |       2.35 |         1.03 |
|        10 |             18.54 |                0.81 |                16.91 |            17.16 |              1.63 |       1.38 |         0.56 |
|        20 |             17.67 |                0.74 |                16.43 |            16.99 |              1.23 |       0.67 |         0.3  |

### v2 Horizon Ranking Concordance (Unrounded ICs, All 24 vs Sensitivity Subsets)

| comparison                    |   n_models |   stat | chi2   |   p_value |
|:------------------------------|-----------:|-------:|:-------|----------:|
| ALL_4_HORIZONS_KENDALL_W      |         24 | 0.4565 | 42.0   |    0.0091 |
| EX_COLLAPSED_XGB_22_KENDALL_W |         22 | 0.4787 | 40.21  |    0.007  |
| ML_ONLY_22_KENDALL_W          |         22 | 0.3866 | 32.48  |    0.0523 |
| Spearman_1d_vs_5d             |         24 | 0.3757 | —      |    0.0705 |
| Spearman_1d_vs_10d            |         24 | 0.0461 | —      |    0.8307 |
| Spearman_1d_vs_20d            |         24 | 0.3322 | —      |    0.1128 |
| Spearman_5d_vs_10d            |         24 | 0.3087 | —      |    0.1422 |
| Spearman_5d_vs_20d            |         24 | 0.4035 | —      |    0.0506 |
| Spearman_10d_vs_20d           |         24 | 0.1861 | —      |    0.384  |

- **All 24 models**: **`Kendall's W = 0.4565 (χ² = 42.00, p = 0.0091)`** (`5d vs 10d ρ = +0.309`, `5d vs 20d ρ = +0.404`, `1d vs 10d ρ = +0.046`).
- **Sensitivity**: Excluding collapsed `XGB_Cls_Base36 & Raw` (`n = 22`): `W = 0.4787 (p = 0.0070)`. **Excluding naive baselines `Reversal2d & Mom20d` (`n = 22` ML only)**: `W = 0.3866 (p = 0.0523)` — concordance across horizons weakens once the two deterministic benchmarks are removed.

### Decoupled 5-Protocol RQ4 Leakage Ablation (ROC-AUC, 75 Features, Fixed Trees)

|   horizon | model       |   Random_5Fold_CV |   Random_5Fold_Matched_OOS |   Unpurged_WF_ScalerLeak |   Unpurged_WF_CleanScaler |   Purged_Embargo_WF |   Rand-Clean |   RandOOS-Clean |   ScLk-Clean |   PurePurge |
|----------:|:------------|------------------:|---------------------------:|-------------------------:|--------------------------:|--------------------:|-------------:|----------------:|-------------:|------------:|
|         1 | LogReg_Raw  |            0.5227 |                     0.5226 |                   0.5093 |                    0.5097 |              0.5098 |       0.0129 |          0.0128 |      -0.0005 |     -0.0001 |
|         1 | RF_Raw      |            0.5412 |                     0.5568 |                   0.5163 |                    0.5163 |              0.5157 |       0.0255 |          0.0411 |       0.0006 |      0.0006 |
|         1 | XGB_Cls_Raw |            0.5598 |                     0.5863 |                   0.5186 |                    0.5193 |              0.5208 |       0.039  |          0.0655 |      -0.0022 |     -0.0015 |
|         5 | LogReg_Raw  |            0.5368 |                     0.5361 |                   0.5008 |                    0.5004 |              0.5009 |       0.0359 |          0.0352 |      -0.0001 |     -0.0005 |
|         5 | RF_Raw      |            0.5898 |                     0.6249 |                   0.5157 |                    0.5155 |              0.5133 |       0.0765 |          0.1116 |       0.0024 |      0.0022 |
|         5 | XGB_Cls_Raw |            0.6177 |                     0.6446 |                   0.5208 |                    0.5203 |              0.5217 |       0.096  |          0.1229 |      -0.0009 |     -0.0014 |
|        10 | LogReg_Raw  |            0.5566 |                     0.5697 |                   0.5077 |                    0.5073 |              0.5094 |       0.0472 |          0.0603 |      -0.0017 |     -0.0021 |
|        10 | RF_Raw      |            0.6169 |                     0.6539 |                   0.5178 |                    0.5177 |              0.5157 |       0.1012 |          0.1382 |       0.0021 |      0.002  |
|        10 | XGB_Cls_Raw |            0.6464 |                     0.6753 |                   0.5262 |                    0.5251 |              0.5251 |       0.1213 |          0.1502 |       0.0011 |      0      |
|        20 | LogReg_Raw  |            0.5756 |                     0.5983 |                   0.5227 |                    0.5258 |              0.53   |       0.0456 |          0.0683 |      -0.0073 |     -0.0042 |
|        20 | RF_Raw      |            0.6386 |                     0.6728 |                   0.5205 |                    0.5209 |              0.5181 |       0.1205 |          0.1547 |       0.0024 |      0.0028 |
|        20 | XGB_Cls_Raw |            0.6642 |                     0.7085 |                   0.5362 |                    0.5347 |              0.5268 |       0.1374 |          0.1817 |       0.0094 |      0.0079 |

Across **all 12 `(horizon, model)` pairs** (exact unrounded stats from `results/tables/rq4_summary.json`, zero cherry-picking):
- **`Random_5Fold_CV − Clean` (full 2015–2025)**: AUC mean **`+0.0716`** (range `[+0.0129, +0.1374]`); CS-IC mean **`+0.0412`** (range `[+0.0010, +0.0886]`).
- **`Random_5Fold_Matched_OOS − Clean` (strictly 2020–2025 H1, removing date-range confound)**: AUC mean **`+0.0952`** (range `[+0.0127, +0.1817]`); CS-IC mean **`+0.0425`** (range `[-0.0308, +0.1189]`).
- **`Unpurged_WF_ScalerLeak − Clean`**: AUC mean **`+0.0004`** (median `+0.0003`, negative in `6/12`, range `[-0.0073, +0.0094]`); CS-IC mean **`+0.0010`** (negative in `4/12`).
- **`Unpurged_WF_CleanScaler − Clean` (pure purge/embargo)**: AUC mean **`+0.0005`** (median `-0.0001`, negative in `7/12`, range `[-0.0042, +0.0079]`); CS-IC mean **`-0.0002`** (negative in `4/12`).

---

## 10. Revised Research Question & Hypothesis Verdicts

| RQ / H | Question | Verdict | Key Empirical Evidence |
|--------|----------|---------|------------------------|
| **RQ1 / H1** | Performance differs across regimes? | **Not Confirmed (Weak / Confounded)** | v2 Cochran Q `p < 0.05`: `2/60`; severe year confounding |
| **RQ2 / H2** | Ranking changes across horizons? | **Partially Confirmed** | All 24 `W = 0.4565 (p = 0.0091)`; ML-only 22 `W = 0.3866 (p = 0.0523)`; `1d vs 10d ρ = +0.046` |
| **RQ3 / H3** | Regime-conditional routing beats global? | **Mixed / Inconclusive** | Never exceeds `NW t = +1.03` vs `EW-15 (TR)` |
| **RQ4 / H5** | Leakage control changes estimates? | **Confirmed (Random CV Severe; Boundary Modest)** | Full Random CV `+0.0129` to `+0.1374` AUC (matched-OOS `+0.0127` to `+0.1817`); pure purge avg `+0.0005` (`7/12` neg) |
| **RQ5 / H4** | Predictive skill ≠ trading superiority? | **Strongly Confirmed** | `1d` has `18/24` FDR ICs, yet daily `1d Ensemble_CS EW_Pos` yields `-4.31%` (`86.1×/yr` 1-way), and even `1d XGB_Rank_CS Top5Tr20` (`15.06%`, `8.3×/yr` 1-way) trails `EW-15 TR` (`18.29%`); zero strategy passes DSR |
| **RQ6** | Feature importance stable across splits/regimes? | **Moderately Confirmed (Fixed Trees)** | Fixed-150 75-feat SHAP (tie-corr): Raw-dir `1d W = 0.7468`, `5d W = 0.7573`; CS-excess `1d W = 0.7244`, `5d W = 0.8253` |

---

## 11. Disclosures & External Requirements Remaining for Top-Tier Journal Submission

### Methodological & Artifact Disclosures
- **NB04 Preprocessing**: `notebooks/04_upgraded_lstm_gru_kaggle.ipynb` applies zero imputation (`clean(X)`) prior to `StandardScaler` rather than median imputation (used in NB05/NB06/SHAP/RQ4).
- **Kaggle Export Format**: `artifacts/upgraded_models/notebook-6/__notebook_source__.ipynb` is plain Python text (not valid JSON) and used alphabetical `method="first"` for its unused `top5_bot5_bps` log column; final evaluation tables recompute everything tie-fairly from `predictions_all_splits.csv`.

### External Requirements Remaining for Peer-Reviewed Submission
1. **Point-in-Time Survivorship-Free Universe & Total-Return Benchmark**: Upgrade from `N = 15` large-cap survivors to Nifty 100/200 (incl. delisted constituents) and download official Nifty 50 TRI (`^NSEI TRI`).
2. **External Factor Benchmarks**: Replace internal long-short proxies with the official IIMA Indian four-factor series (Agarwalla, Jacob, & Varma, 2013).
3. **Orthogonal Non-OHLCV Feeds**: Add `^INDIAVIX`, delivery %, FII/DII flows, sector indices, and global/FX cues.
4. **Unified-Framework Neural Ablation & Untouched Post-2025 H2 Holdout**: Re-run RNN/TCN/ResMLP/Transformer/CatBoost inside one framework (`tensorflow` & `catboost` not installed in local CPU audit environment) and evaluate on untouched post-2025 H2+ data.
5. **Real-World Execution & Taxes**: Include flat DP charge (`INR 15.93`/scrip/sell-day), lot sizes, market impact, shorting constraints, and STCG/LTCG taxes.
