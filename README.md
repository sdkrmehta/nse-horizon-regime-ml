# Horizon- and Regime-Specific ML for Stock Return Prediction

> A leakage-controlled evaluation of predictive and trading performance across forecast horizons (`1d`, `5d`, `10d`, `20d`) and market regimes on the **Indian equity market (NSE)**, including a post-audit bug-fix pass and upgraded cross-sectional ML/ranking pipeline.

## Overview
This repository contains the experimental code, data pipelines, and reproducibility artifacts for a research study on **Indian stock market prediction**. The core question: **Does the best machine-learning model for stock-return prediction change depending on the forecast horizon and the prevailing market regime, and do apparent predictive gains survive leakage-controlled validation and realistic trading costs?**

We evaluate two research tracks on **top liquid NSE-listed Indian large-cap stocks** (15 equities + Nifty 50 benchmark `^NSEI`, 2015–2025 H1):
- **Track B (Original 5-Model Baseline — Audited & Fixed)**: Naive Baseline, Logistic Regression, Random Forest, XGBoost, and a small LSTM across `1d`/`5d` horizons and 3 volatility regimes with walk-forward validation, strict purging/embargo, and post-cost backtesting.
- **Track A (Upgraded Cross-Sectional Pipeline — `v2`)**: 75 adjusted, scale-invariant stationary features (adding `^NSEI` market/beta/residuals, overnight gap vs intraday return, close-location value, 52-week high proximity, and same-day cross-sectional ranks/z-scores), excess-return targets (`fwd_cs_excess_{h}d`), 4 horizons (`1d`, `5d`, `10d`, `20d`), 15 tabular/ranking/Huber models ([05_upgraded_tabular_kaggle.ipynb](notebooks/05_upgraded_tabular_kaggle.ipynb) — **complete**), 3-seed LSTM + GRU ([04_upgraded_lstm_gru_kaggle.ipynb](notebooks/04_upgraded_lstm_gru_kaggle.ipynb) — **complete**), 5-seed ANN/ResMLP + RankMLP + TCN + Cross-Stock Transformer + CatBoost/ExtraTrees/ElasticNet ([06_ann_deep_ensemble_kaggle.ipynb](notebooks/06_ann_deep_ensemble_kaggle.ipynb) — **complete**), cross-family ensembles ([src/cross_family_ensemble.py](src/cross_family_ensemble.py), [src/mega_ensemble_stacking.py](src/mega_ensemble_stacking.py) — **complete**), and turnover-controlled execution ([src/strategy_optimizer.py](src/strategy_optimizer.py)).

## Key Features
- **Horizon-specific evaluation**: 1d, 5d, 10d, and 20d return and cross-sectional excess-return prediction
- **Regime-aware analysis**: Low, medium, and high volatility market states (training-only quantile thresholds)
- **Strict leakage-controlled validation**: Walk-forward with `h + 1` unique-date label purging and 5-day embargo (**24/24 audits PASSED**)
- **Adjusted, stationary feature engineering**: Split/dividend-adjusted OHLC indicators, normalized MA/MACD/ATR ratios, bounded log volume changes, `^NSEI` context, rolling beta, microstructure, and cross-sectional ranks/z-scores
- **Economic evaluation**: Exact daily mark-to-market returns, exact one-way weight turnover `sum(|w_t - w_{t-1}|)`, staggered tranches, `CoreTilt`, volatility targeting, **verified NSE delivery costs (`23 bps` statutory both-side STT / `28 bps` primary effective RT / `35 bps` conservative / `10 bps` L/S)**, `rf = 6%` excess Sharpe, `^NSEI` benchmark comparison, Newey–West HAC, BH-FDR (`M = 96`), and Deflated Sharpe Ratio (DSR)
- **Feature stability analysis**: SHAP-based importance across regimes and retraining windows
- **Full reproducibility**: Frozen configs, logged seeds, Kaggle notebooks (`01`–`06`)

## Research Questions
| ID | Question |
|----|----------|
| RQ1 | Does model performance differ significantly across market regimes? |
| RQ2 | Does model ranking change between 1-day and 5-day horizons? |
| RQ3 | Does regime-conditional model choice outperform a single global model? |
| RQ4 | How much does leakage-controlled validation change estimated performance? |
| RQ5 | Does predictive superiority translate into superior trading performance after costs? |
| RQ6 | Are important features stable across regimes and retraining windows? |

## Project Architecture

The system is organized into a modular 6-layer architecture designed to enforce strict time-series leakage isolation, reproducibility, and rigorous economic evaluation.

```mermaid
flowchart TD
    subgraph Layer1 ["1. Data Acquisition & Provenance Layer"]
        A["Yahoo Finance API: 15 Liquid NSE Stocks + Nifty 50"] --> B["src/data_loader.py"]
        B --> C["data/raw/*.csv & data/processed/all_stocks_ohlcv.csv"]
        B --> D["reports/data_audit_report.md"]
    end

    subgraph Layer2 ["2. Target & Feature Engineering Layer"]
        C --> E["src/target_engineering.py: 1d and 5d Forward Return Targets"]
        C --> F["src/feature_engineering.py: 44 Leakage-Safe Features"]
        E --> G["data/processed/features_targets.csv"]
        F --> G
    end

    subgraph Layer3 ["3. Regime Detection & Walk-Forward Validation"]
        G --> H["src/regime_detection.py: 3 Realized Volatility Regimes"]
        G --> I["src/walk_forward_validation.py: 6 Expanding Splits with Purge and Embargo"]
        H --> J["data/processed/regime_info.json"]
        I --> K["data/processed/validation_split_summary.csv"]
    end

    subgraph Layer4 ["4. Predictive Modeling & Out-of-Sample Inference"]
        K --> L["notebooks/01_tabular_ml_training.ipynb: Naive, LogReg, RF, XGBoost"]
        K --> M["notebooks/02_lstm_sequence_training.ipynb: 20-Day Lookback 2-Layer LSTM"]
        L --> N["artifacts/kaggle/tabular_ml_models/"]
        M --> O["artifacts/kaggle/lstm_sequence_models/"]
    end

    subgraph Layer5 ["5. Economic Backtesting, Robustness & Explainability"]
        N --> P["src/portfolio_backtest.py: Long-Only Equal-Weight + 28 bps Effective RT"]
        O --> P
        N --> Q["src/robustness_analysis.py: Cost Sweeps 0-50 bps and Kendalls W"]
        O --> Q
        N --> R["src/shap_explainability.py: TreeExplainer Feature Importance and Stability"]
        N --> S["src/regression_metrics.py: Centered Continuous Metrics: MAE, RMSE, R2"]
        O --> S
        P --> T["results/tables/*.csv & results/figures/*.png"]
        Q --> T
        R --> T
        S --> T
    end

    subgraph Layer6 ["6. Synthesis & Automated Reporting Layer"]
        T --> U["src/report_generator.py: Synthesize Summary Tables and Figures"]
        U --> V["reports/final_research_report.md"]
        V --> W["build_html_report.py: Self-Contained Visual Compiler"]
        W --> X["NSE_Stock_Prediction_Research_Report.html"]
    end
```

### Architectural Layer Breakdown

1. **Data Ingestion & Provenance Layer (`src/data_loader.py`)**:
   - Ingests daily OHLCV data for 15 top-liquid large-cap NSE equities and the Nifty 50 benchmark (`^NSEI`) across a 10-year span (2015–2025).
   - Generates provenance logs (`download_metadata.json`) and automated quality audits (`reports/data_audit_report.md`) verifying zero missing bars, duplicates, or negative prices.

2. **Target & Feature Engineering Layer (`src/target_engineering.py`, `src/feature_engineering.py`)**:
   - **Target Construction**: Computes strictly forward-looking returns $R_{t, t+h} = (P_{t+h} / P_t) - 1$ for 1-day and 5-day horizons before binary discretization.
   - **Feature Computation**: Constructs 44 technical indicators spanning 6 families (Returns, Trend, Momentum, Volatility, Volume, and Calendar Seasonality). All rolling calculations terminate at time $t$ to strictly prevent look-ahead bias.

3. **Regime Detection & Validation Layer (`src/regime_detection.py`, `src/walk_forward_validation.py`)**:
   - **Regime Identification**: Computes 20-day rolling realized volatility and partitions market states into Low, Medium, and High regimes using training-window quantile thresholds (33rd and 67th percentiles).
   - **Leakage-Safe Validation**: Implements 6 chronological expanding walk-forward splits (2020 through 2025 H1). Removes overlapping label windows via **horizon purging** and inserts a **5-day embargo** gap before out-of-sample evaluation.

4. **Predictive Modeling Layer (`notebooks/`)**:
   - Trains and evaluates five distinct model paradigms under frozen hyperparameter constraints (`configs/models.yaml`): Naive Majority Baseline, Regularized Logistic Regression, Shallow Random Forest, Gradient Boosted Trees (XGBoost), and a 20-day sequence LSTM.
   - Produces 204,000 out-of-sample prediction rows across splits and horizons stored under `artifacts/kaggle/`.

5. **Economic Evaluation & Explainability Layer (`src/portfolio_backtest.py`, `src/robustness_analysis.py`, `src/shap_explainability.py`, `src/regression_metrics.py`)**:
   - Evaluates a realistic long-only trading portfolio subjected to **23 bps statutory NSE delivery RT (both-side STT) + 5 bps slippage = 28 bps effective RT**.
   - Conducts cost sensitivity sweeps (0 to 50 bps), ranking concordance tests (Kendall's $W$), TreeExplainer SHAP feature hierarchies, and centered regression error assessments.

6. **Reporting & Publication Layer (`src/report_generator.py`, `build_html_report.py`)**:
   - Consolidates master summary tables and generates 8 publication figures.
   - Compiles both a comprehensive 12-section markdown monograph (`reports/final_research_report.md`) and a standalone interactive HTML deliverable (`NSE_Stock_Prediction_Research_Report.html`) with embedded visual artifacts.

## Repository Structure
```
Project/
├── README.md              # Project overview & quickstart
├── RESULTS.md             # Empirical results, metrics & insights across all project phases
├── requirements.txt       # Python dependencies
├── configs/               # Frozen experiment configurations (costs, models, universe)
├── data/
│   ├── raw/               # Downloaded raw stock OHLCV CSVs
│   ├── interim/           # Intermediate transformations
│   └── processed/         # Feature matrices, targets, and regime data
├── src/                   # Pipeline source code modules
│   ├── pipeline.py        # Master pipeline orchestrator
│   ├── data_loader.py     # Data acquisition & audit
│   ├── target_engineering.py # 1d, 5d, 10d, 20d raw + excess targets
│   ├── feature_engineering.py # 75 adjusted, stationary, CS & benchmark features
│   ├── regime_detection.py # Realized volatility regime detection
│   ├── walk_forward_validation.py # Strict purge (h+1) & 5d embargo splitter
│   ├── train_upgraded_models.py # Local mirror of Notebook 05 (15 models)
│   ├── cross_family_ensemble.py # Combines Notebook 05 (Tabular) + 04 (GRU/LSTM)
│   ├── mega_ensemble_stacking.py # Combines NB 04 + 05 + 06 & causal OOS stacking
│   ├── generate_v2_figures.py # Generates 300-DPI v2_fig1–v2_fig6 publication plots
│   ├── portfolio_backtest.py # Fixed causal backtest & exact weight turnover
│   ├── strategy_optimizer.py # Staggered tranches, CoreTilt, VolTgt & L/S grid
│   ├── robustness_analysis.py # Cost sweeps (0–50 bps) & ranking concordance
│   ├── shap_explainability.py # SHAP TreeExplainer feature importance (early-stopped)
│   ├── regression_metrics.py # Brier, LogLoss & return-space diagnostics
│   └── report_generator.py   # Final report and figures generator
├── notebooks/             # Kaggle training notebooks (ML, LSTM/GRU, SHAP)
│   ├── 01_tabular_ml_training.ipynb      # Baseline tabular (fixed purge + ES)
│   ├── 02_lstm_sequence_training.ipynb   # Baseline LSTM (fixed seq + date val)
│   ├── 03_shap_explainability_analysis.ipynb # SHAP (fixed purge + ES)
│   ├── 04_upgraded_lstm_gru_kaggle.ipynb # Upgraded 3-seed LSTM+GRU (Huber CS)
│   ├── 05_upgraded_tabular_kaggle.ipynb  # Upgraded 15-model suite & ablation
│   └── 06_ann_deep_ensemble_kaggle.ipynb # 5-seed ANN/TCN/Stockformer/CatBoost
├── results/
│   ├── tables/            # Output tables (CSV & JSON summaries)
│   ├── figures/           # v1 fig1–8 (PNG) + v2_fig1–6 (NB 04+05+06 PNGs)
│   ├── predictions/       # Out-of-sample prediction storage
│   └── experiment_log/    # Per-run experiment logs
├── reports/               # Research reports (regimes, final report)
└── artifacts/
    ├── kaggle/            # Baseline prediction artifacts from Kaggle (pre-fix)
    └── upgraded_models/   # Notebook 04, 05, 06 outputs, cross-family & mega grids
```

## Models
| Model | Role | Type |
|-------|------|------|
| Naive Baseline | Lower bound | Deterministic |
| Logistic Regression | Linear reference | Classification |
| Random Forest | Nonlinear tree baseline | Ensemble |
| XGBoost | Strong tabular benchmark | Gradient Boosting |
| Small LSTM | Sequence model | Deep Learning |

## Getting Started

### Prerequisites
- Python 3.10+
- pip or conda

### Installation
```bash
git clone https://github.com/sdkrmehta/horizon-regime-stock-prediction.git
cd horizon-regime-stock-prediction
pip install -r requirements.txt
```

### Research Pipeline & Execution Stages

| Stage | Name | Script / Notebook | Description |
|:---:|:---|:---|:---|
| **Stage 1** | Data Acquisition & Audit | `src/data_loader.py` | Automated Yahoo Finance download for 15 NSE stocks + Nifty 50; zero-leakage data audit |
| **Stage 2** | Target Construction | `src/target_engineering.py` | 1-day and 5-day forward return target generation (strictly forward-looking) |
| **Stage 3** | Feature Engineering | `src/feature_engineering.py` | 44 leakage-free technical, momentum, volatility, and calendar features |
| **Stage 4** | Market Regime Detection | `src/regime_detection.py` | 3-state realized volatility regime classification (Low / Medium / High) |
| **Stage 5** | Walk-Forward Validation Setup | `src/walk_forward_validation.py` | 6 expanding splits (2020–2025) with horizon label purging and 5-day embargo |
| **Stage 6** | Tabular Model Training | `notebooks/01_tabular_ml_training.ipynb` | Walk-forward training for Naive, LogReg, Random Forest, and XGBoost |
| **Stage 7** | Sequence Model Training | `notebooks/02_lstm_sequence_training.ipynb` | 20-day lookback 2-layer LSTM deep sequence model training |
| **Stage 8** | Portfolio Backtesting & Costs | `src/portfolio_backtest.py` | Long-only equal-weight portfolio backtest with 23 bps statutory RT + 5 bps slippage (28 bps effective) |
| **Stage 9** | Robustness & Sensitivity | `src/robustness_analysis.py` | Cost sweeps (0–50 bps), Kendall's $W$ concordance, and regime-conditional routing |
| **Stage 10** | SHAP Feature Explainability | `src/shap_explainability.py` | TreeExplainer SHAP importance, regime shifts, and cross-split stability |
| **Stage 11** | Regression Metrics | `src/regression_metrics.py` | Centered MAE, MSE, RMSE, MAPE, and $R^2$ evaluations across all horizons |
| **Stage 12** | Research Reporting | `src/report_generator.py` | Synthesis of all 8 publication figures, summary tables, and research report |

### Quick Start
To execute the local stages sequentially:
1. **Stage 1 — Data Acquisition & Audit**: `python src/data_loader.py`
2. **Stage 2 & 3 — Targets & Features**: `python src/target_engineering.py && python src/feature_engineering.py`
3. **Stage 4 & 5 — Regimes & Validation**: `python src/regime_detection.py && python src/walk_forward_validation.py`
4. **Stage 8, 9 & 10 — Backtesting, Robustness & Explainability**: `python src/portfolio_backtest.py && python src/robustness_analysis.py && python src/shap_explainability.py`
5. **Stage 11 & 12 — Regression Metrics & Final Report**: `python src/regression_metrics.py && python src/report_generator.py && python build_html_report.py`

*(Alternatively, execute the complete orchestrated pipeline via: `python src/pipeline.py`)*

## Data
- **Market**: Indian equity market exclusively (NSE — National Stock Exchange of India)
- **Source**: Yahoo Finance (via `yfinance`) — tickers use `.NS` suffix (e.g., `RELIANCE.NS`)
- **Universe**: Top 15 liquid large-cap NSE stocks:
  - `RELIANCE.NS`, `TCS.NS`, `HDFCBANK.NS`, `INFY.NS`, `ICICIBANK.NS`
  - `HINDUNILVR.NS`, `ITC.NS`, `SBIN.NS`, `BHARTIARTL.NS`, `LT.NS`
  - `KOTAKBANK.NS`, `AXISBANK.NS`, `BAJFINANCE.NS`, `MARUTI.NS`, `WIPRO.NS`
  - Benchmark Index: `^NSEI` (Nifty 50)
- **Observations**: 41,416 rows (2,589 trading days per stock from 2015-01-01 to 2025-06-27)
- **Currency & Timezone**: INR; IST (UTC+5:30); NSE trading hours 09:15 – 15:30
- **Validation**: 6-fold expanding walk-forward with horizon-length label purging and 5-day embargo

## Experimental Results

> **Post-Audit Update (2026-12):** All costs have been corrected to include **0.10% STT on BOTH buy and sell legs** (`23 bps` statutory RT + `5 bps` slippage = **`28 bps` effective RT**; `rf = 6%` excess Sharpe). Legacy `artifacts/kaggle/` predictions (**Track B**) are preserved intact and re-evaluated with exact turnover and proper probabilistic calibration (`Brier`, `LogLoss`, `Brier_Skill`, 10-bin `ECE`). **Track A (v2)** (`artifacts/upgraded_models/`, Notebooks 04–06, `81,060 / 81,060` aligned keys, **24/24 strict leakage audits PASSED**) has been re-evaluated with Newey–West HAC, BH-FDR (`M = 96`), paired tests, internal style-factor proxies, DSR, `^NSEI` survivorship benchmark, v2 regime/horizon tests, and a direct RQ4 leakage ablation (`src/rq4_leakage_ablation.py`). *Note: `src/train_upgraded_models.py` and `notebooks/05_upgraded_tabular_kaggle.ipynb` carry inner-split scaling/imputation/binarization patches; existing `notebook-5` CSVs predate the patch and should be regenerated on Kaggle GPU.*

### 1. Track B — Pre-Fix Baseline Re-Evaluated (`28 bps` Effective RT, Exact Turnover)

| Horizon | Model | Gross (0 bps) | Net (23 bps) | **Net (28 bps)** | Gross Sharpe | Max DD | LogLoss | Brier Skill |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **1d** | **Naive** | 18.46% | 18.30% | **18.26%** | 1.18 | −14.25% | 16.7890 | −0.9461 |
| 1d | Small LSTM | 15.80% | 10.73% | **9.66%** | 1.02 | −16.25% | 0.6937 | −0.0020 |
| 1d | XGBoost | 26.36% | −1.38% | **−6.54%** | 1.44 | −14.87% | 0.6978 | −0.0098 |
| 1d | Random Forest | 24.53% | −3.63% | **−8.85%** | 1.33 | −16.44% | 0.6935 | −0.0016 |
| 1d | Logistic Regression | 13.81% | −9.68% | **−14.10%** | 0.85 | −15.32% | 0.6945 | −0.0037 |
| **5d** | **Naive** | 18.66% | 18.50% | **18.46%** | 1.21 | −11.43% | 15.9080 | −0.8546 |
| 5d | Small LSTM | 19.01% | 17.21% | **16.82%** | 1.21 | −11.26% | 0.6944 | −0.0091 |
| 5d | XGBoost | 18.60% | 13.87% | **12.87%** | 1.21 | −13.80% | 0.7027 | −0.0242 |
| 5d | Random Forest | 13.16% | 6.90% | **5.58%** | 0.99 | −14.84% | 0.6948 | −0.0101 |
| 5d | Logistic Regression | 8.65% | 2.94% | **1.74%** | 0.66 | −13.94% | 0.6967 | −0.0138 |

### 2. Track A (v2) — Cross-Sectional IC, BH-FDR (`M = 96`) & `28 bps` RT Trading Audit

- **Benchmarks (`2020-01-01` to `2025-06-26`, `n = 1,359`):** `EW-15 Survivors` **`18.29%`** (`Sh0 = 0.97`, `Sh6 = 0.66`, `DD = −37.60%`) vs **`^NSEI` Nifty 50** **`14.79%`** (`Sh0 = 0.83`, `Sh6 = 0.51`, `DD = −38.44%`) → **`+3.49 pp/yr` survivorship gap**.
- **IC Multiple Testing (`24` base models × `4` horizons = `96` NW-HAC tests):** `32/96` pass `nw_p < 0.05`, **`18/96` pass BH-FDR `q < 0.05` (all 18 at `1d`, `0/72` at `5d/10d/20d`)**, `13/96` pass Bonferroni.
- **Top `1d`:** `XGB_Rank_CS = +0.0365` (`NW t = +5.00`, `q = 5.6e-5`, beats `Reversal2d` by `+0.0182, p = 0.0043`); `RF_Raw = +0.0337` (`NW t = +4.25`, beats `Reversal2d` by `+0.0154, p = 0.0066`).
- **Controlled neural A/B (`ANN_RankMLP_CS` vs `ANN_ResMLP_CS`, 13,633 params):** `IC+ListNet` beats Huber significantly only at `5d` (`+0.0103, p = 0.0273`).
- **No significant lift** from `XGB_Cls_Raw` (75 feat) over `XGB_Cls_Base36` (35 feat) (`p = 0.57–0.98`) or `XGB_Rank_CS` over `Ridge_CS` (`p = 0.065–0.735`).

| Strategy (`28 bps` RT, tie-fair, date-matched `EW-15`) | Net CAGR | `Sh0` | `Sh6` | Max DD | Turn/yr | `α` vs EW (`NW t`) | Style `α` (`t`) | `DSR_24` (full pool) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `10d LSTM_Huber_CS Top5Tr20` | **21.15%** | 1.07 | 0.77 | −36.81% | 16.2× | +2.73% (+1.14) | +2.37% (+1.02) | 0.002 |
| `10d RF_Raw Top5Tr20` | **20.93%** | 1.05 | 0.75 | −39.70% | 15.0× | +2.64% (+1.12) | +2.24% (+1.02) | 0.002 |
| `20d XGB_Cls_Base36 Top5Tr20` | **21.17%** | 1.06 | 0.76 | −36.75% | 14.4× | +2.94% (+1.36) | +2.55% (+1.20) | 0.004 |
| `5d SuperEns_Core3 Top5Tr20` | 20.34% | 1.04 | 0.74 | −38.39% | 16.1× | +2.17% (+1.14) | +1.51% (+0.95) | 0.001 |
| `10d LSTM_Huber_CS VolTg6` (6% cash) | 19.90% | **1.29** | **0.89** | **−22.50%** | 16.2× | +2.69% (+1.29) | +3.68% (+1.34) | 0.003 |
| `1d Ensemble_CS EW_Pos` *(daily)* | **−5.01%** | — | — | — | 173.2× | −21.60% (−9.66) | — | — |

*(Even restricting the DSR pool strictly to `Top5_Tranche_20d` (`n = 56`, `std_ann = 0.387`) gives `DSR ≤ 0.247` at `N=24`, `0.161` at `N=56`. Complete audit in `results/tables/v2_*.csv` and [RESULTS.md](RESULTS.md); figures in `results/figures/v2_fig1`–`v2_fig8`.)*

### 3. Direct RQ4 Empirical Leakage Ablation (`src/rq4_leakage_ablation.py`, 75 Features)

Random 5-fold CV inflates ROC-AUC over purged+embargoed walk-forward by **`+0.0129` to `+0.0390`** (`1d`), **`+0.0359` to `+0.0960`** (`5d`), **`+0.0472` to `+0.1213`** (`10d`), and **`+0.0456` to `+0.1374`** (`20d`: `XGB_Cls_Raw` `0.6642` leaked vs `0.5268` clean). Unpurged WF vs clean WF shows `+0.0094` boundary AUC inflation for `20d XGB_Cls_Raw` (`0.5362 → 0.5268`).

### Core Research Findings
1. **1d cross-sectional ranking skill is real:** `18/96` tests survive BH-FDR `q < 0.05` (all at `1d`), and `XGB_Rank_CS`/`RF_Raw` significantly beat `Reversal2d`.
2. **Multi-day signals do not survive FDR:** `0/72` tests at `5d/10d/20d` pass BH-FDR `q < 0.05`.
3. **Both-side STT delivery costs (`28 bps` RT) eliminate high-turnover returns:** Daily `EW_Pos` loses `−5.01%`, while 20-day tranches retain `20.3–21.2%` CAGR — yet zero strategies beat `EW-15` significantly (`max NW t = +1.36`, `DSR ≤ 0.004` full pool / `≤ 0.247` `Top5_Tr20`-only).
4. **Random CV creates massive illusory multi-day skill:** Up to `+0.1374` AUC inflation and `+0.0886` CS-IC inflation at `20d`.
5. **Survivorship & data breadth are the binding constraints:** `EW-15` beats `^NSEI` by `+3.49 pp/yr`. Next step for top-tier publication: point-in-time Nifty 100/200 (+ delisted), orthogonal feeds (`^INDIAVIX`, delivery %, FII/DII), IIMA 4-factor regressions, Kaggle retrain of patched NB05, and a fresh post-2025 H2 holdout.

### Research Questions & Hypothesis Verdicts (Post-Audit)

| Question / Hypothesis | Core Finding | Verdict |
|:---|:---|:---:|
| **RQ1 / H1**: Performance across regimes | v2 Cochran `Q` `p < 0.05`: `2/60` (below chance); year confounding (`2020` 67% High, `2023` 78% Low) | **Not Confirmed** |
| **RQ2 / H2**: Ranking across horizons | Moderate v2 concordance (`W = 0.4945, p = 0.0035`); `1d vs 10d ρ = −0.135`, `5d vs 10d/20d ρ ≈ 0.57` | **Partially Confirmed** |
| **RQ3 / H3**: Regime-conditional selection | v2 (`28 bps`): beats RF at `1d/5d` (`+2.66/+1.21 pp`), trails RF at `10d/20d` (`−1.39/−0.28 pp`) | **Mixed / Inconclusive** |
| **RQ4 / H5**: Leakage control impact | Random 5-Fold inflates AUC `+0.0129`–`+0.1374` (`20d XGB: 0.6642 → 0.5268`); purge cuts `+0.0094` | **Strongly Confirmed** |
| **RQ5 / H4**: Predictive vs trading edge | `1d`: `18/24` FDR ICs yet `−5.01%` daily net; Track B `1d XGB` drops `26.36% → −6.54%` at `28 bps` | **Strongly Confirmed** |
| **RQ6**: Feature importance stability | Clean 36-feat SHAP: `1d W = 0.5090`, `5d W = 0.5355` (`p < 0.001`); regime `r = 0.845–0.972` | **Moderately Confirmed** |

*For complete tables see [RESULTS.md](RESULTS.md), the auto-generated monograph [reports/final_research_report.md](reports/final_research_report.md), the standalone HTML report [NSE_Stock_Prediction_Research_Report.html](NSE_Stock_Prediction_Research_Report.html), and the LaTeX draft [paper/manuscript.tex](paper/manuscript.tex) (+ verified [paper/references.bib](paper/references.bib)).*

## Methodology
See [reports/final_research_report.md](reports/final_research_report.md) for detailed technical specifications including feature engineering, regime detection, validation protocol, economic evaluation, and regression metrics.

## Citation
```bibtex
@misc{horizon_regime_stock_prediction_2026,
  title={Horizon- and Regime-Specific Machine Learning for Stock Return Prediction: A Leakage-Controlled Evaluation},
  author={<Author Name>},
  year={2026},
  note={Repository: https://github.com/<username>/horizon-regime-stock-prediction}
}
```

## License
This project is for academic research purposes. License TBD.

## Acknowledgments
- Based on a literature-gap analysis of stock prediction research
- Heavy computation executed on Kaggle

---
*For details: See [reports/final_research_report.md](reports/final_research_report.md) and [RESULTS.md](RESULTS.md).*
