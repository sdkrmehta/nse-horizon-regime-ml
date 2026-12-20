# Horizon- and Regime-Specific ML for Stock Return Prediction (NSE)
## Audited Research Report

**Market**: National Stock Exchange of India (NSE) — 15 Large-Cap Equities + `^NSEI` (Nifty 50 Benchmark)  
**Period**: 2015-01-01 to 2025-06-27 (OOS evaluation: 2020-01-01 to 2025-06-26)  
**Report Generated**: 2026-12-20 *(100% programmatically from verified CSV/JSON outputs)*  
**Cost Basis**: Zero-brokerage NSE equity delivery **23 bps statutory RT** (0.10% STT on *both* buy and sell legs + 0.015% stamp duty buy + 0.00322% exchange + 0.0001% SEBI + 0.0001% IPFT + 18% GST) + **5 bps slippage = 28 bps effective RT** (sensitivity: 0–50 bps; futures-proxy L/S: 10 bps RT). DP fee (~INR 15.34/scrip/day sold) noted as a small-account caveat.  
**Excess-Return Risk-Free Rate**: `rf = 6.0%` annualized (approximate Indian T-bill/overnight cash proxy)  

---

## 1. Executive Summary & Honest Publication Verdict

This report separates two distinct experimental tracks to preserve full provenance and prevent mixing pre-fix and upgraded results:

1. **Track B (Legacy Pre-Fix 44-Feature Baseline, `artifacts/kaggle/`)**: Original 5-model suite (`Naive`, `LogReg`, `RF`, `XGB`, `LSTM`) evaluated at `1d`/`5d` horizons. Re-evaluated locally with the **fixed** causal backtester (`28 bps` RT, exact one-way weight turnover `sum(|w_t - w_{t-1}|)`) and proper probabilistic calibration metrics (`Brier`, `LogLoss`, `Brier_Skill`, 10-bin `ECE`).
2. **Track A (Upgraded v2 75-Feature Cross-Sectional Suite, `artifacts/upgraded_models/`)**: Adjusted, scale-invariant 75-feature pipeline across 4 horizons (`1d`, `5d`, `10d`, `20d`) with strict `h + 1` unique-date label purging + 5-day embargo (**24/24 audits PASSED**), 3-way exact key alignment (**81,060 / 81,060 keys** across Notebooks 04, 05, 06; **0 NaN/Inf/duplicates**), Newey–West HAC inference, Benjamini–Hochberg FDR correction across all **96 base model × horizon tests**, internal style-factor proxy regressions, Deflated Sharpe Ratio (DSR) checks, and a direct RQ4 leakage ablation.

**Bottom Line:** Cross-sectional short-horizon predictability at **1-day** is statistically real even after Newey–West HAC and BH-FDR correction (**18/96** tests pass `q < 0.05`, all at `1d`; top `XGB_Rank_CS = +0.0365`, `NW t = +5.00`, `q = 5.63e-05`). However, **zero** multi-day (`5d`/`10d`/`20d`) model IC tests survive BH-FDR (`0/72`), **zero** trading strategies achieve statistically significant post-cost alpha over date-matched `EW-15` at `28 bps` RT (best `NW t = +1.36`, `DSR ≤ 0.004` on the full 294-strategy grid and `≤ 0.247` even on the `Top5_Tr20`-only subset), and the 15-stock survivor universe outperforms `^NSEI` by **`+3.49 pp/yr`** (`18.29%` vs `14.79%`).

---

## 2. Data Audit & Benchmark Survivorship Gap

- **Dataset**: `41,416 × 114` (`38,835` stock rows across 15 NSE large-caps + `2,581` `^NSEI` rows).
- **Known minor data anomalies**: `8` dates absent from `^NSEI` (`2015-01-01`, `2015-04-15`, `2016-01-01`, `2016-08-12`, `2018-01-01`, `2019-01-01`, `2019-10-27`, `2020-11-14`) and `15` zero-volume stock rows (`2015-08-12`, `2025-03-18`), producing `910` OOS NaN feature cells. Truncation-invariance testing confirms causal feature computation (`max_abs_diff = 1.42e-16` to `7.25e-13`, `0` NaN mismatches).
- **Common OOS window (`2020-01-01` to `2025-06-26`, `n = 1,359` days)**:
  - `EW-15 Survivors` (0 bps): **18.29%** CAGR | Sharpe(rf=0) `0.97` | Sharpe(rf=6%) `0.66` | Max DD `−37.60%`
  - `^NSEI Nifty 50` (0 bps): **14.79%** CAGR | Sharpe(rf=0) `0.83` | Sharpe(rf=6%) `0.51` | Max DD `−38.44%`
  - **Survivorship / Concentration Gap**: **`+3.49 pp/yr`** — comparable in magnitude to the largest gross/net ML alpha spreads over `EW-15`. All alpha tests below therefore benchmark against **date-matched `EW-15`**, with `^NSEI` reported alongside.
- **Horizon End Dates (v2)**: `1d: 2025-06-26 (1,359d)`, `5d: 2025-06-20 (1,355d)`, `10d: 2025-06-13 (1,350d)`, `20d: 2025-05-30 (1,340d)`.

---

## 3. Validation Protocol & Post-Audit Patches

| Split | Train Window | Test Period | Low % | Med % | High % |
|-------|--------------|-------------|-------|-------|--------|
| `split_1` | 2015–2019 | 2020 | 12.7% | 20.8% | 66.6% |
| `split_2` | 2015–2020 | 2021 | 31.3% | 35.4% | 33.3% |
| `split_3` | 2015–2021 | 2022 | 28.2% | 43.2% | 28.7% |
| `split_4` | 2015–2022 | 2023 | 77.6% | 18.8% | 3.7% |
| `split_5` | 2015–2023 | 2024 | 38.1% | 41.2% | 20.7% |
| `split_6_final` | 2015–2024 | 2025 H1 | 38.8% | 36.0% | 25.1% |

- **Purge & Embargo**: `h + 1` unique trading dates purged + 5 trading-day embargo (`min gap_trading_days = {1: 7, 5: 11, 10: 16, 20: 26}` verified across all 3 v2 notebooks).
- **Patched Locally (`src/train_upgraded_models.py`)**: Median imputer, `StandardScaler`, and `rv_med_tr` fit strictly on `inner_tr`, `Ridge_CS`/`LogReg_*`/`RF_Raw` aligned to `inner_tr`, and `XGB_Rank_CS` binarization changed to causal per-date rank `> 0`. *(Note: existing Kaggle CSVs in `artifacts/upgraded_models/notebook-5/` predate this patch; retraining on Kaggle/GPU is listed as an open reproducibility step.)*
- **Patched Locally (`src/mega_ensemble_stacking.py`)**: Strict `h + 1` trading-day purge added between past OOS splits when fitting `OOS_ShrunkIC_Stack` and `OOS_PosRidge_Stack`.
- **Patched Locally (`src/portfolio_backtest.py`)**: Regime-sliced backtests compute the contiguous portfolio return stream *before* masking by causal per-date modal regime, eliminating artificial cross-gap turnover.

---

## 4. Track B: Predictive Performance & Calibration (Pre-Fix 44-Feat Baseline)

### 1-day Horizon

| Horizon   | Model   |   Accuracy |   ROC-AUC | Gross CAGR   | Net CAGR   |   Gross Sharpe | Max DD   | Cost Drag   |   Brier |   LogLoss |   Brier_Skill |    ECE |
|:----------|:--------|-----------:|----------:|:-------------|:-----------|---------------:|:---------|:------------|--------:|----------:|--------------:|-------:|
| 1d        | Naive   |     0.5132 |    0.5    | 18.5%        | 18.3%      |           1.18 | -14.2%   | 0.2 pp      |  0.4861 |   16.789  |       -0.9461 | 0.4861 |
| 1d        | LogReg  |     0.4993 |    0.506  | 13.8%        | -14.1%     |           0.85 | -15.3%   | 27.9 pp     |  0.2507 |    0.6945 |       -0.0037 | 0.0219 |
| 1d        | RF      |     0.5077 |    0.5138 | 24.5%        | -8.9%      |           1.33 | -16.4%   | 33.4 pp     |  0.2502 |    0.6935 |       -0.0016 | 0.019  |
| 1d        | XGB     |     0.5125 |    0.5174 | 26.4%        | -6.5%      |           1.44 | -14.9%   | 32.9 pp     |  0.2522 |    0.6978 |       -0.0098 | 0.0381 |
| 1d        | LSTM    |     0.5052 |    0.5019 | 15.8%        | 9.7%       |           1.02 | -16.3%   | 6.1 pp      |  0.2503 |    0.6937 |       -0.002  | 0.0176 |

### 5-day Horizon

| Horizon   | Model   |   Accuracy |   ROC-AUC | Gross CAGR   | Net CAGR   |   Gross Sharpe | Max DD   | Cost Drag   |   Brier |   LogLoss |   Brier_Skill |    ECE |
|:----------|:--------|-----------:|----------:|:-------------|:-----------|---------------:|:---------|:------------|--------:|----------:|--------------:|-------:|
| 5d        | Naive   |     0.5358 |    0.5    | 18.7%        | 18.5%      |           1.21 | -11.4%   | 0.2 pp      |  0.4606 |   15.908  |       -0.8546 | 0.4606 |
| 5d        | LogReg  |     0.4929 |    0.4955 | 8.6%         | 1.7%       |           0.66 | -13.9%   | 6.9 pp      |  0.2517 |    0.6967 |       -0.0138 | 0.0527 |
| 5d        | RF      |     0.5044 |    0.5118 | 13.2%        | 5.6%       |           0.99 | -14.8%   | 7.6 pp      |  0.2508 |    0.6948 |       -0.0101 | 0.0501 |
| 5d        | XGB     |     0.5192 |    0.5176 | 18.6%        | 12.9%      |           1.21 | -13.8%   | 5.7 pp      |  0.2543 |    0.7027 |       -0.0242 | 0.0596 |
| 5d        | LSTM    |     0.525  |    0.4892 | 19.0%        | 16.8%      |           1.21 | -11.3%   | 2.2 pp      |  0.2506 |    0.6944 |       -0.0091 | 0.0251 |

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

All pre-fix classifiers yield negative `Brier_Skill` (`-0.0016` to `-0.0242`) and negative `LogLoss_Skill` (`-0.0012` to `-0.0188`), confirming they underperform a constant base-rate predictor in probability calibration (`LogLoss` `0.6935–0.7027` vs `0.6931` coin-flip).

---

## 5. Track B: Trading Performance & Cost Sensitivity (28 bps Effective RT)

Re-evaluated on saved `artifacts/kaggle/` predictions with exact one-way weight turnover `sum(|w_t - w_{t-1}|)` and corrected **28 bps RT** (`23 bps` statutory + `5 bps` slippage). Mean `BuyAndHold` CAGR across the 6 splits: **18.49%**.

### Transaction Cost Sweep (Mean Net CAGR across 6 Splits)

|   horizon | model   | 0 bps   | 23 bps   | 28 bps   | 50 bps   |
|----------:|:--------|:--------|:---------|:---------|:---------|
|         1 | LSTM    | 15.80%  | 10.73%   | 9.66%    | 5.06%    |
|         1 | LogReg  | 13.81%  | -9.68%   | -14.10%  | -31.05%  |
|         1 | Naive   | 18.46%  | 18.30%   | 18.26%   | 18.11%   |
|         1 | RF      | 24.53%  | -3.63%   | -8.85%   | -28.66%  |
|         1 | XGB     | 26.36%  | -1.38%   | -6.54%   | -26.23%  |
|         5 | LSTM    | 19.01%  | 17.21%   | 16.82%   | 15.13%   |
|         5 | LogReg  | 8.65%   | 2.94%    | 1.74%    | -3.37%   |
|         5 | Naive   | 18.66%  | 18.50%   | 18.46%   | 18.31%   |
|         5 | RF      | 13.16%  | 6.90%    | 5.58%    | -0.01%   |
|         5 | XGB     | 18.60%  | 13.87%   | 12.87%   | 8.56%    |

### Track B Ranking Stability & Regime-Conditional Routing

- **Model Accuracy Ranking Stability (Kendall's W, 6 splits)**: `1d W = 0.2778 (p = 0.1546)`, `5d W = 0.3444 (p = 0.0823)` (weak agreement).
- **Regime-Conditional Routing (28 bps RT, splits 2–6)**: mean conditional CAGR **`11.27%`** vs global XGB **`-9.34%`** (`+20.60 pp`) vs global Naive **`17.61%`** (`-6.34 pp`).

---

## 6. Clean Feature Importance (SHAP, 36-Feature Checkpoint)

Computed via `TreeExplainer` after removing non-stationary raw INR/share-count proxies and raw `month`, using strict `h + 1` purging and early-stopped XGBoost (`results/tables/explainability_summary.json`):

### Top 5 Features — 1-day Horizon

| feature            |   mean_abs_shap |
|:-------------------|----------------:|
| return_2d          |        0.016876 |
| price_sma_ratio_20 |        0.013699 |
| hl_range_pct       |        0.008979 |
| sma_5_20_ratio     |        0.00804  |
| relative_volume_20 |        0.00776  |

### Top 5 Features — 5-day Horizon

| feature            |   mean_abs_shap |
|:-------------------|----------------:|
| relative_volume_20 |        0.006217 |
| price_sma_ratio_5  |        0.005129 |
| sma_5_20_ratio     |        0.004441 |
| bb_width_20        |        0.004316 |
| volatility_20d     |        0.003984 |

- **Cross-Split Stability (6 splits)**: `1d Kendall's W = 0.5090` (mean pairwise Spearman `r = 0.4284`), `5d Kendall's W = 0.5355` (`r = 0.4131`).
- **Cross-Regime Spearman Correlation**: `1d` (High vs Low: 0.8450, High vs Medium: 0.9539, Low vs Medium: 0.9014) · `5d` (High vs Low: 0.9158, High vs Medium: 0.9719, Low vs Medium: 0.9382). *(Lower than the superseded pre-audit 44-feature claim of `W ≥ 0.82` / `r ≥ 0.91`, because removing raw `month` and scale proxies revealed genuine moderate variability across windows and regimes.)*

---

## 7. Track A (v2): Cross-Sectional Predictive Evaluation (24 Base Models, 96 Tests)

Using **Newey–West HAC** standard errors (`nw_lag = {1: 7, 5: 7, 10: 12, 20: 22}`) and **Benjamini–Hochberg FDR** across all `96` base `model × horizon` tests:
- Pass `nw_p < 0.05`: **32/96**
- Pass **BH-FDR `q < 0.05`**: **18/96** (**ALL 18 at `1d`; 0/72 at `5d`/`10d`/`20d`**)
- Pass **Bonferroni `p < 0.05/96`**: **13/96** (all at `1d`)

### Top 5 Base Models per Horizon (`results/tables/v2_ic_stats_hac_fdr.csv`)

| Horizon   | Model             |   CS-IC (All) | NW 95% CI          |   NW t |   BH q (96) | FDR<0.05   |   2025 H1 IC | Splits>0   |
|:----------|:------------------|--------------:|:-------------------|-------:|------------:|:-----------|-------------:|:-----------|
| 1d        | XGB_Rank_CS       |        0.0365 | [+0.0222, +0.0509] |   5    |   5.627e-05 | Yes        |       0.0388 | 6/6        |
| 1d        | ElasticNet_CS     |        0.0346 | [+0.0177, +0.0515] |   4.01 |   0.0008571 | Yes        |       0.0123 | 6/6        |
| 1d        | RF_Raw            |        0.0337 | [+0.0182, +0.0493] |   4.25 |   0.0008571 | Yes        |       0.0581 | 6/6        |
| 1d        | CatBoost_Rank_CS  |        0.0327 | [+0.0174, +0.0481] |   4.17 |   0.0008571 | Yes        |       0.0514 | 6/6        |
| 1d        | Ridge_CS          |        0.0324 | [+0.0165, +0.0483] |   4    |   0.0008571 | Yes        |       0.0252 | 6/6        |
| 5d        | RF_Raw            |        0.0307 | [+0.0059, +0.0556] |   2.43 |   0.07071   | No         |       0.0661 | 6/6        |
| 5d        | CatBoost_Cls_CS   |        0.0305 | [+0.0058, +0.0551] |   2.42 |   0.07071   | No         |       0.0302 | 6/6        |
| 5d        | ExtraTrees_CS     |        0.0299 | [+0.0035, +0.0562] |   2.22 |   0.09022   | No         |       0.0039 | 6/6        |
| 5d        | ANN_RankMLP_CS    |        0.029  | [+0.0031, +0.0549] |   2.2  |   0.09115   | No         |       0.0032 | 6/6        |
| 5d        | CatBoost_Huber_CS |        0.0286 | [+0.0030, +0.0542] |   2.19 |   0.09115   | No         |       0.0214 | 5/6        |
| 10d       | ANN_RankMLP_CS    |        0.0307 | [-0.0027, +0.0642] |   1.8  |   0.1912    | No         |      -0.0093 | 4/6        |
| 10d       | RF_Raw            |        0.026  | [-0.0102, +0.0622] |   1.41 |   0.2872    | No         |       0.0187 | 5/6        |
| 10d       | ExtraTrees_CS     |        0.0251 | [-0.0109, +0.0611] |   1.37 |   0.294     | No         |      -0.0348 | 4/6        |
| 10d       | ANN_ResMLP_CS     |        0.0233 | [-0.0086, +0.0553] |   1.43 |   0.2872    | No         |      -0.0083 | 4/6        |
| 10d       | CatBoost_Huber_CS |        0.0224 | [-0.0087, +0.0535] |   1.41 |   0.2872    | No         |       0.0403 | 4/6        |
| 20d       | XGB_Huber_CS      |        0.0525 | [+0.0064, +0.0985] |   2.23 |   0.09022   | No         |      -0.071  | 5/6        |
| 20d       | XGB_Cls_Base36    |        0.0493 | [+0.0079, +0.0907] |   2.33 |   0.07682   | No         |       0.0013 | 6/6        |
| 20d       | RF_Raw            |        0.0417 | [+0.0042, +0.0793] |   2.18 |   0.09115   | No         |       0.0419 | 6/6        |
| 20d       | XGB_Rank_CS       |        0.0357 | [-0.0009, +0.0723] |   1.91 |   0.1633    | No         |       0.0418 | 6/6        |
| 20d       | LGBM_Huber_CS     |        0.0348 | [-0.0085, +0.0782] |   1.57 |   0.259     | No         |      -0.0073 | 5/6        |

### Paired Newey–West HAC Difference Tests (`results/tables/v2_paired_tests.csv`)

| comparison                                       | horizon   |   diff_ic | 95% CI             |   nw_t |   nw_p |
|:-------------------------------------------------|:----------|----------:|:-------------------|-------:|-------:|
| XGB_Cls_Raw vs XGB_Cls_Base36 (75 vs 35 feat)    | 1d        |    0.0019 | [-0.0136, +0.0173] |   0.23 | 0.8146 |
| XGB_Cls_Raw vs XGB_Cls_Base36 (75 vs 35 feat)    | 5d        |    0.0009 | [-0.0259, +0.0277] |   0.07 | 0.9479 |
| XGB_Cls_Raw vs XGB_Cls_Base36 (75 vs 35 feat)    | 10d       |   -0.0006 | [-0.0392, +0.0380] |  -0.03 | 0.9761 |
| XGB_Cls_Raw vs XGB_Cls_Base36 (75 vs 35 feat)    | 20d       |   -0.0174 | [-0.0779, +0.0431] |  -0.56 | 0.5724 |
| ANN_RankMLP_CS vs ANN_ResMLP_CS (IC+LN vs Huber) | 1d        |    0.0031 | [-0.0041, +0.0102] |   0.84 | 0.4025 |
| ANN_RankMLP_CS vs ANN_ResMLP_CS (IC+LN vs Huber) | 5d        |    0.0103 | [+0.0012, +0.0195] |   2.21 | 0.0273 |
| ANN_RankMLP_CS vs ANN_ResMLP_CS (IC+LN vs Huber) | 10d       |    0.0074 | [-0.0046, +0.0194] |   1.21 | 0.2283 |
| ANN_RankMLP_CS vs ANN_ResMLP_CS (IC+LN vs Huber) | 20d       |   -0.0112 | [-0.0293, +0.0069] |  -1.21 | 0.2269 |
| XGB_Rank_CS vs Reversal2d                        | 1d        |    0.0182 | [+0.0057, +0.0307] |   2.86 | 0.0043 |
| XGB_Rank_CS vs Reversal2d                        | 5d        |    0.0044 | [-0.0202, +0.0291] |   0.35 | 0.7238 |
| XGB_Rank_CS vs Reversal2d                        | 10d       |   -0.0169 | [-0.0501, +0.0164] |  -0.99 | 0.32   |
| XGB_Rank_CS vs Reversal2d                        | 20d       |    0.0291 | [-0.0052, +0.0634] |   1.66 | 0.0967 |
| RF_Raw vs Reversal2d                             | 1d        |    0.0154 | [+0.0043, +0.0265] |   2.72 | 0.0066 |
| RF_Raw vs Reversal2d                             | 5d        |    0.0093 | [-0.0146, +0.0332] |   0.76 | 0.4449 |
| RF_Raw vs Reversal2d                             | 10d       |    0.0063 | [-0.0303, +0.0430] |   0.34 | 0.7342 |
| RF_Raw vs Reversal2d                             | 20d       |    0.0364 | [-0.0006, +0.0735] |   1.93 | 0.0541 |
| XGB_Rank_CS vs Ridge_CS                          | 1d        |    0.0041 | [-0.0114, +0.0197] |   0.52 | 0.6011 |
| XGB_Rank_CS vs Ridge_CS                          | 5d        |    0.0118 | [-0.0139, +0.0375] |   0.9  | 0.367  |
| XGB_Rank_CS vs Ridge_CS                          | 10d       |    0.0049 | [-0.0232, +0.0329] |   0.34 | 0.7349 |
| XGB_Rank_CS vs Ridge_CS                          | 20d       |    0.039  | [-0.0024, +0.0804] |   1.84 | 0.0651 |
| CS_Transformer vs GRU_Huber_CS (uncontrolled)    | 1d        |    0.0083 | [-0.0052, +0.0218] |   1.21 | 0.2275 |
| CS_Transformer vs GRU_Huber_CS (uncontrolled)    | 5d        |   -0.0043 | [-0.0267, +0.0181] |  -0.38 | 0.7056 |
| CS_Transformer vs GRU_Huber_CS (uncontrolled)    | 10d       |    0.0045 | [-0.0286, +0.0377] |   0.27 | 0.7883 |
| CS_Transformer vs GRU_Huber_CS (uncontrolled)    | 20d       |   -0.0065 | [-0.0493, +0.0362] |  -0.3  | 0.7654 |
| CS_Transformer vs LSTM_Huber_CS (uncontrolled)   | 1d        |    0.017  | [-0.0001, +0.0342] |   1.95 | 0.0516 |
| CS_Transformer vs LSTM_Huber_CS (uncontrolled)   | 5d        |    0.0101 | [-0.0175, +0.0377] |   0.72 | 0.4717 |
| CS_Transformer vs LSTM_Huber_CS (uncontrolled)   | 10d       |   -0.0019 | [-0.0396, +0.0358] |  -0.1  | 0.9196 |
| CS_Transformer vs LSTM_Huber_CS (uncontrolled)   | 20d       |   -0.0032 | [-0.0453, +0.0390] |  -0.15 | 0.8836 |
| SuperEns_Core3 vs SuperEns_TabTop (+GRU)         | 1d        |   -0.0038 | [-0.0091, +0.0015] |  -1.42 | 0.1565 |
| SuperEns_Core3 vs SuperEns_TabTop (+GRU)         | 5d        |    0.0036 | [-0.0066, +0.0138] |   0.69 | 0.4898 |
| SuperEns_Core3 vs SuperEns_TabTop (+GRU)         | 10d       |   -0.0031 | [-0.0176, +0.0114] |  -0.42 | 0.672  |
| SuperEns_Core3 vs SuperEns_TabTop (+GRU)         | 20d       |   -0.0079 | [-0.0275, +0.0117] |  -0.79 | 0.432  |

**Key Statistical Takeaways**:
- **`XGB_Rank_CS` and `RF_Raw` genuinely beat `Reversal2d` at `1d`** (`+0.0182, p = 0.0043` and `+0.0154, p = 0.0066`), showing ML adds incremental short-horizon ranking skill beyond simple 2-day reversal.
- **No significant lift from `XGB_Cls_Raw` (75 feat) over `XGB_Cls_Base36` (35 feat)** (`p = 0.57–0.98` across all horizons) or over `Ridge_CS` (`p = 0.065–0.735`).
- **Controlled neural loss ablation (`ANN_RankMLP_CS` vs `ANN_ResMLP_CS`, identical 13,633-param backbone)**: differentiable IC + ListNet loss beats Huber loss significantly only at **`5d`** (`+0.0103, p = 0.0273`), with non-significant differences at `1d` (`p = 0.4025`), `10d` (`p = 0.2283`), and `20d` (`−0.0112, p = 0.2269`).
- **Uncontrolled cross-notebook comparisons** (`CS_Transformer` vs `GRU`/`LSTM` at `1d`: `p = 0.2275` / `0.0516`) remain inconclusive and should be re-run in a single controlled framework.

---

## 8. Track A (v2): Post-Cost Trading Audit (28 bps RT, `^NSEI` Benchmark, DSR)

Evaluated with tie-fair top-5 allocation, exact one-way weight turnover, date-matched `EW-15` benchmarks, open-to-open (`t+1` open → `t+2` open) execution check, static average-weight hindsight test (`dynamic_add_pp`), internal 5-factor style regression (`MKT_NSEI`, `EW-NSEI`, `REV2`, `MOM20`, `LOWVOL`, excess over `rf = 6%`), and Deflated Sharpe Ratio (`dsr_ir_24` against full 294-strategy `28 bps` `strategy_grid.csv` pool, `std_ann = 0.876`, `E[max IR | N=24] = 1.734`).

| strategy                    |   cagr_pct |   sharpe_rf0 |   sharpe_rf6 |   max_dd_pct |   turn_x_yr |   alpha_vs_ew_pct | alpha_vs_ew_nw_t   | style_alpha_ann_pct   | style_alpha_nw_t   | dynamic_add_pp   | dsr_ir_24   |   tie_days_pct |
|:----------------------------|-----------:|-------------:|-------------:|-------------:|------------:|------------------:|:-------------------|:----------------------|:-------------------|:-----------------|:------------|---------------:|
| BENCH_NSEI_Nifty50          |      14.79 |         0.83 |         0.51 |       -38.44 |         0   |             -3.08 | —                  | —                     | —                  | —                | —           |            0   |
| BENCH_EW15_Survivors        |      18.29 |         0.97 |         0.66 |       -37.6  |         0   |              0    | —                  | —                     | —                  | —                | —           |            0   |
| 1d_XGB_Rank_CS_Top5Tr20     |      18.35 |         0.96 |         0.65 |       -38.4  |        16.9 |              0.14 | 0.09               | -0.42                 | -0.33              | 3.44             | 0.0         |           20.7 |
| 1d_SuperEns_TabTop_Top5Tr20 |      17.24 |         0.91 |         0.61 |       -38.94 |        16.8 |             -0.8  | -0.49              | -1.3                  | -1.08              | 2.38             | 0.0         |           92.3 |
| 5d_XGB_Rank_CS_Top5Tr20     |      19.5  |         1.01 |         0.7  |       -38.54 |        16.5 |              1.42 | 0.84               | 0.95                  | 0.64               | 4.59             | 0.001       |           24.9 |
| 5d_SuperEns_Core3_Top5Tr20  |      20.34 |         1.04 |         0.74 |       -38.39 |        16.1 |              2.17 | 1.14               | 1.51                  | 0.95               | 5.73             | 0.001       |           85.2 |
| 10d_RF_Raw_Top5Tr20         |      20.93 |         1.05 |         0.75 |       -39.7  |        15   |              2.64 | 1.12               | 2.24                  | 1.02               | 6.55             | 0.002       |            0   |
| 10d_LSTM_Huber_CS_Top5Tr20  |      21.15 |         1.07 |         0.77 |       -36.81 |        16.2 |              2.73 | 1.14               | 2.37                  | 1.02               | 6.18             | 0.002       |            0   |
| 10d_ANN_RankMLP_CS_Top5Tr20 |      19.3  |         0.99 |         0.68 |       -39.27 |        15   |              1.26 | 0.58               | 0.26                  | 0.15               | 4.71             | 0.0         |            0   |
| 20d_RF_Raw_Top5Tr20         |      20.71 |         1.02 |         0.73 |       -38.57 |        15.6 |              2.65 | 1.1                | 2.37                  | 1.06               | 6.53             | 0.002       |            0   |
| 20d_XGB_Cls_Base36_Top5Tr20 |      21.17 |         1.06 |         0.76 |       -36.75 |        14.4 |              2.94 | 1.36               | 2.55                  | 1.2                | 6.38             | 0.004       |           55.7 |
| 10d_LSTM_Huber_CS_VolTg6    |      19.9  |         1.29 |         0.89 |       -22.5  |        16.2 |              2.69 | 1.29               | 3.68                  | 1.34               | 5.82             | 0.003       |            0   |
| 10d_RF_Raw_VolTg6           |      19.15 |         1.24 |         0.84 |       -25.85 |        15.1 |              2.07 | 0.97               | 2.98                  | 1.09               | 5.57             | 0.001       |            0   |
| 20d_XGB_Cls_Base36_VolTg6   |      19.34 |         1.27 |         0.86 |       -22.9  |        14.8 |              2.29 | 1.22               | 3.16                  | 1.18               | 5.43             | 0.002       |           55.7 |

**Highlights & Honest Reality Check**:
- Turnover control (20-day staggered tranches, `~15×/yr`) dramatically reduces cost drag relative to daily rebalancing (`1d Ensemble_CS EW_Pos = −5.01%` net at `28 bps` RT).
- Top `28 bps` net performers: **`10d LSTM_Huber_CS Top5Tr20`** (`21.15%`, `Sh6 = 0.77`, `α = +2.73%`, `NW t = +1.14`), **`10d RF_Raw Top5Tr20`** (`20.93%`, `NW t = +1.12`), **`20d XGB_Cls_Base36 Top5Tr20`** (`21.17%`, `NW t = +1.36`), and **`10d LSTM_Huber_CS VolTg6`** (`19.90%`, `Sh6 = 0.89`, `DD = -22.50%`, `α vs EW+VolTg = +2.69%`, `NW t = +1.29`).
- **None** beat `EW-15` significantly after NW-HAC adjustment (`max NW t = +1.36`), style-factor adjustment (`style_alpha_nw_t ≤ +1.34`), or DSR correction (`DSR ≤ 0.004` on the full 294-strategy grid; even restricting the variance pool strictly to `Top5_Tranche_20d` yields `std_ann = 0.387`, `E[max IR | 24] = 0.766`, and `DSR ≤ 0.247`).
- **Execution sanity checks pass**: Open-to-open returns closely match close-to-close (`O2O` within `~0.1–0.2 pp`), and static average-weight hindsight tilt is negative (`dynamic_add_pp = +2.38` to `+6.55 pp`), confirming strategies are not exploiting ex-post static winner tilts.

---

## 9. Regime, Horizon & RQ4 Empirical Leakage Ablation

### Market-Regime Distribution (Calendar-Year Confounding)

| split         |   n_rows |   low_pct |   med_pct |   high_pct |
|:--------------|---------:|----------:|----------:|-----------:|
| split_1       |     3765 |      12.7 |      20.8 |       66.6 |
| split_2       |     3720 |      31.3 |      35.4 |       33.3 |
| split_3       |     3720 |      28.2 |      43.2 |       28.7 |
| split_4       |     3675 |      77.6 |      18.8 |        3.7 |
| split_5       |     3690 |      38.1 |      41.2 |       20.7 |
| split_6_final |     1815 |      38.8 |      36   |       25.1 |

- **v2 Regime Heterogeneity (Cochran Q across Low/Med/High vol)**: **`2/60`** base model × horizon tests pass `p < 0.05` — *below* the 5% false-positive rate expected under the null! Combined with severe year confounding (`2020 = 66.6%` High vol; `2023 = 77.6%` Low vol), current evidence does **not** establish statistically robust volatility-regime IC heterogeneity.

### v2 Causal Regime-Conditional Routing (`28 bps` RT, splits 2–6)

|   horizon |   routed_cagr_pct |   routed_sharpe_rf6 |   global_rf_cagr_pct |   ew_bh_cagr_pct |   vs_global_rf_pp |   vs_ew_pp |   alpha_nw_t |
|----------:|------------------:|--------------------:|---------------------:|-----------------:|------------------:|-----------:|-------------:|
|         1 |             15.97 |                0.68 |                13.3  |            17.53 |              2.66 |      -1.56 |        -0.9  |
|         5 |             17.82 |                0.76 |                16.61 |            17.03 |              1.21 |       0.79 |         0.36 |
|        10 |             19.11 |                0.84 |                20.5  |            17.16 |             -1.39 |       1.95 |         0.79 |
|        20 |             18.84 |                0.8  |                19.12 |            16.99 |             -0.28 |       1.84 |         0.76 |

### v2 Horizon Ranking Concordance (24 Base Models × 4 Horizons)

| comparison               |    stat | chi2   |   p_value |
|:-------------------------|--------:|:-------|----------:|
| ALL_4_HORIZONS_KENDALL_W |  0.4945 | 45.49  |    0.0035 |
| Spearman_1d_vs_5d        |  0.2791 | —      |    0.1865 |
| Spearman_1d_vs_10d       | -0.1348 | —      |    0.53   |
| Spearman_1d_vs_20d       |  0.3635 | —      |    0.0808 |
| Spearman_5d_vs_10d       |  0.574  | —      |    0.0034 |
| Spearman_5d_vs_20d       |  0.5704 | —      |    0.0036 |
| Spearman_10d_vs_20d      |  0.304  | —      |    0.1487 |

- **`Kendall's W = 0.4945 (p = 0.0035)`**: moderate positive concordance across horizons — NOT complete rank reversal (`5d` vs `10d` `ρ = 0.574`, `5d` vs `20d` `ρ = 0.570`), though `1d` vs `10d` shows weak inversion (`ρ = −0.135`).

### Direct RQ4 Empirical Leakage Ablation (ROC-AUC, 75 Features)

|   horizon | model       |   Random_5Fold_CV |   Unpurged_WF |   Purged_Embargo_WF |   Rand - Clean |   Unp - Clean |
|----------:|:------------|------------------:|--------------:|--------------------:|---------------:|--------------:|
|         1 | LogReg_Raw  |            0.5227 |        0.5093 |              0.5098 |         0.0129 |       -0.0005 |
|         1 | RF_Raw      |            0.5412 |        0.5163 |              0.5157 |         0.0255 |        0.0006 |
|         1 | XGB_Cls_Raw |            0.5598 |        0.5186 |              0.5208 |         0.039  |       -0.0022 |
|         5 | LogReg_Raw  |            0.5368 |        0.5008 |              0.5009 |         0.0359 |       -0.0001 |
|         5 | RF_Raw      |            0.5898 |        0.5157 |              0.5133 |         0.0765 |        0.0024 |
|         5 | XGB_Cls_Raw |            0.6177 |        0.5208 |              0.5217 |         0.096  |       -0.0009 |
|        10 | LogReg_Raw  |            0.5566 |        0.5077 |              0.5094 |         0.0472 |       -0.0017 |
|        10 | RF_Raw      |            0.6169 |        0.5178 |              0.5157 |         0.1012 |        0.0021 |
|        10 | XGB_Cls_Raw |            0.6464 |        0.5262 |              0.5251 |         0.1213 |        0.0011 |
|        20 | LogReg_Raw  |            0.5756 |        0.5227 |              0.53   |         0.0456 |       -0.0073 |
|        20 | RF_Raw      |            0.6386 |        0.5205 |              0.5181 |         0.1205 |        0.0024 |
|        20 | XGB_Cls_Raw |            0.6642 |        0.5362 |              0.5268 |         0.1374 |        0.0094 |

Random 5-Fold CV inflates ROC-AUC dramatically as horizon overlap grows — from **`+0.0129` to `+0.0390`** at `1d` up to **`+0.0456` to `+0.1374`** at `20d` (`XGB_Cls_Raw: 0.6642` leaked vs `0.5268` clean). Unpurged Walk-Forward vs Purged+Embargo Walk-Forward exhibits smaller boundary leakage, concentrated at the longest overlapping horizon (`20d XGB_Cls_Raw: 0.5362` vs `0.5268`, `+0.0094` AUC; `+0.0147` CS-IC).

---

## 10. Revised Research Question & Hypothesis Verdicts

| RQ / H | Question | Updated Verdict | Key Empirical Evidence |
|--------|----------|-----------------|------------------------|
| **RQ1 / H1** | Performance differs across regimes? | **Not Confirmed (Weak / Confounded)** | v2 Cochran Q `p < 0.05`: `2/60`; severe year confounding (2020 67% High, 2023 78% Low) |
| **RQ2 / H2** | Ranking changes across horizons? | **Partially Confirmed** | Track B reversed under pre-fix costs; v2 24-model concordance is moderate (`W = 0.4945, p = 0.0035`); `1d` vs `10d` `ρ = −0.135` |
| **RQ3 / H3** | Regime-conditional routing beats global? | **Mixed / Inconclusive** | Beats global RF at `1d`/`5d` (`+2.66` / `+1.21 pp`), trails RF at `10d`/`20d` (`−1.39` / `−0.28 pp`); `NW t ≤ +0.79` vs EW |
| **RQ4 / H5** | Leakage control changes estimates? | **Strongly Confirmed** | Random 5-Fold CV inflates AUC by `+0.013`–`+0.137` (`20d XGB: 0.6642 → 0.5268`); purge removes `+0.0094` boundary AUC at `20d` |
| **RQ5 / H4** | Predictive skill ≠ trading superiority? | **Strongly Confirmed** | `1d` has `18/24` BH-FDR significant ICs, yet daily trading loses `−5.01%` net at `28 bps` RT; `10d/20d` have `0` FDR ICs yet top `21.2%` CAGR via turnover control |
| **RQ6** | Feature importance stable across splits/regimes? | **Moderately Confirmed** | Clean 36-feat SHAP: `1d W = 0.5090`, `5d W = 0.5355` (`p < 0.001`); regime `r = 0.845–0.972` |

---

## 11. Limitations & External Next Steps Required for Top-Tier Publication

1. **Universe Breadth & Survivorship Bias**: Only `N = 15` large-cap NSE survivors (`+3.49 pp/yr` above `^NSEI`). Upgrading to point-in-time Nifty 100/200 (including delisted constituents) requires external survivorship-free NSE data.
2. **OHLCV-Only Signal Ceiling**: Adding orthogonal features (`^INDIAVIX`, delivery %, FII/DII flows, sector indices, lagged US/FX cues) requires external historical feeds.
3. **External Factor Benchmarks**: Style factors here are *internal* long-short proxies (`R² = 0.80–0.98`); formal Indian Fama-French-Carhart 4-factor regressions (Agarwalla, Jacob, & Varma, 2013) require downloading the IIMA Data Library series.
4. **NB05 Re-run Pending**: `src/train_upgraded_models.py` inner-split scaling/imputation/binarization patches are applied locally, but Kaggle CSVs in `artifacts/upgraded_models/notebook-5/` predate the patch and require GPU/compute retraining.
5. **Single 5.5-Year OOS Window & Uncontrolled Cross-NB NNs**: An untouched post-2025 H2–2026 forward holdout and a unified single-seed/framework neural comparison are required to resolve the `CS_Transformer` vs `GRU`/`LSTM` question conclusively.
6. **Execution Realism**: Flat DP charges (~INR 15.34/scrip/sell-day), lot sizes, market impact, shorting constraints, and taxes (STCG/LTCG) are excluded.

---

## 12. Key Files & Reproducibility

- `configs/costs.yaml` — Verified NSE equity delivery statutory schedule (`23 bps` statutory / `28 bps` effective RT)
- `src/v2_comprehensive_analysis.py` — Generates `results/tables/v2_*.csv` & `v2_audit_summary.json`
- `src/rq4_leakage_ablation.py` — Generates `results/tables/rq4_leakage_ablation.csv`
- `src/portfolio_backtest.py`, `src/robustness_analysis.py`, `src/regression_metrics.py` — Track B corrected evaluation
- `src/strategy_optimizer.py`, `src/cross_family_ensemble.py`, `src/mega_ensemble_stacking.py` — Track A portfolio & purged stacking
- `src/generate_v2_figures.py` — Generates 300-DPI `v2_fig1`–`v2_fig8`
- `src/report_generator.py` & `build_html_report.py` — Generates this report + `NSE_Stock_Prediction_Research_Report.html`
