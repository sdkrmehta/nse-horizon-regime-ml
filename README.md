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
- **Economic evaluation**: Exact daily mark-to-market returns, exact one-way weight turnover `sum(|w_t - w_{t-1}|)`, staggered tranches, `CoreTilt`, volatility targeting, `25 / 13 / 10 bps` cost regimes, and `0%` vs `6%` cash yield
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
        N --> P["src/portfolio_backtest.py: Long-Only Equal-Weight + 20 bps Costs"]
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
   - Evaluates a realistic long-only trading portfolio subjected to **20 bps round-trip transaction costs + 5 bps slippage**.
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
| **Stage 8** | Portfolio Backtesting & Costs | `src/portfolio_backtest.py` | Long-only equal-weight portfolio backtest with 20 bps round-trip costs + 5 bps slippage |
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

> **Audit & Upgrade Note (2026-12):** A full audit fixed unadjusted `High`/`Low` mixing (`williams_r_14`), non-stationary INR/volume-level proxies and raw `month`, `ALL_DATES` purge bugs on `h≥5`, LSTM sequence off-by-one/ticker-split validation, `backtest_5d` look-ahead `mode()` and `r/5` scaling, and `backtest_1d` turnover undercounting. Legacy `artifacts/kaggle/` predictions are from the **pre-fix** run; **Notebooks 04, 05, and 06** (`artifacts/upgraded_models/`) are trained on the clean, rebuilt 75-feature, 4-horizon dataset (**24/24 strict leakage audits PASSED**, exact 3-way `81,060`-key alignment).

### 1. Pre-Fix Baseline — Corrected Evaluation (25 bps effective RT, exact weight turnover)

| Horizon | Model | Old Reported Net CAGR | **Corrected Net CAGR** | Gross CAGR | Gross Sharpe | Max DD |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| **1d** | **Naive Baseline** | 18.3% | **18.29%** | 18.46% | 1.18 | −14.25% |
| 1d | Small LSTM | 13.7% | 10.30% | 15.80% | 1.02 | −16.25% |
| 1d | XGBoost | 13.0% | −3.47% | 26.36% | 1.44 | −14.87% |
| 1d | Random Forest | 14.3% | −5.75% | 24.53% | 1.33 | −16.44% |
| 1d | Logistic Regression | 5.0% | −11.47% | 13.82% | 0.85 | −15.32% |
| **5d** | **Naive Baseline** | 19.8% *(Sh 2.71, DD −2.4%)* | **18.49%** | 18.66% | 1.21 | −11.43% |
| 5d | Small LSTM | 18.0% | 17.05% | 19.01% | 1.21 | −11.26% |
| 5d | XGBoost | 7.5% | 13.47% | 18.60% | 1.21 | −13.80% |
| 5d | Random Forest | −18.6% | 6.37% | 13.16% | 0.99 | −14.84% |
| 5d | Logistic Regression | −16.5% | 2.46% | 8.65% | 0.66 | −13.94% |

*(Pre-fix classifiers had `log_loss` 0.6935–0.7027 — worse than coin-flip `0.6931` — confirming the need for early stopping and feature cleanup.)*

### 2. Upgraded Tabular Models — Notebook 05 (`artifacts/upgraded_models/`, 75 Features, 4 Horizons)

Selected highlights from `model_summary.csv` (all 60 model × horizon rows in [RESULTS.md](RESULTS.md)):

| Horizon | Model | CS-IC (All) | Adj t-stat | 2020–24 IC | **2025 H1 IC** | Splits > 0 | AUC (cs) | LogLoss |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **1d** | **`XGB_Rank_CS`** | **`+0.0365`** | **`+4.54`** | `+0.0363` | **`+0.0388`** | **6/6** | 0.5170 | — |
| **1d** | **`Ensemble_CS`** | `+0.0355` | `+4.22` | `+0.0344` | **`+0.0470`** | **6/6** | **0.5189** | — |
| **1d** | **`RF_Raw`** | `+0.0337` | `+3.95` | `+0.0314` | **`+0.0581`** | **6/6** | 0.5155 | **0.6928** |
| **1d** | `XGB_Cls_Raw` *(75 feat)* | `+0.0296` | `+3.65` | `+0.0290` | `+0.0352` | 6/6 | 0.5118 | 0.6935 |
| **1d** | `XGB_Cls_Base36` *(35 feat)* | `+0.0277` | `+3.43` | `+0.0266` | `+0.0394` | 6/6 | 0.5122 | **0.6929** |
| **1d** | `Reversal2d` *(benchmark)* | `+0.0183` | `+2.13` | `+0.0184` | `+0.0177` | 5/6 | 0.5093 | — |
| **5d** | **`RF_Raw`** | **`+0.0307`** | `+1.66` | `+0.0274` | **`+0.0661`** | **6/6** | 0.5144 | **0.6914** |
| **5d** | `XGB_Rank_CS` | `+0.0259` | `+1.46` | `+0.0230` | **`+0.0567`** | 5/6 | 0.5149 | — |
| **10d** | **`RF_Raw`** | **`+0.0260`** | `+0.99` | `+0.0267` | **`+0.0187`** | 5/6 | 0.5105 | **0.6879** |
| **20d** | `XGB_Huber_CS` | **`+0.0525`** | `+1.47` | `+0.0627` | `−0.0710` | 5/6 | 0.5124 | — |
| **20d** | `XGB_Cls_Base36` | `+0.0493` | `+1.34` | `+0.0536` | `+0.0013` | **6/6** | **0.5302** | **0.6781** |
| **20d** | **`RF_Raw`** | `+0.0417` | `+1.22` | `+0.0417` | **`+0.0419`** | **6/6** | 0.5115 | **0.6817** |
| **20d** | **`XGB_Rank_CS`** | `+0.0357` | `+1.04` | `+0.0352` | **`+0.0418`** | **6/6** | 0.5144 | — |

### 3. Turnover-Controlled Post-Cost Trading Results (`src/strategy_optimizer.py`)

Continuous OOS equity evaluation (`2020–2025 H1`, exact daily MTM, exact weight turnover). **Benchmarks:** EW Buy-and-Hold `18.29%` CAGR / Sharpe `0.97` / Max DD `−37.60%`; EW B&H + Vol-Targeting (`0%` cash) `16.52%` CAGR / Sharpe `1.13` / Max DD `−23.52%`.

| Horizon | Model | Execution Rule | Costs / Cash | Net CAGR | Sharpe | Max DD | Turn/yr | Alpha vs B&H (`t`) | **2025 H1** |
|:---:|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **10d** | **`RF_Raw`** | `Top5_Tranche_20d` | 13 bps / 0% | **`22.29%`** | 1.10 | −39.59% | 15.0× | +3.76% (+1.54) | **29.84%** |
| **20d** | **`RF_Raw`** | `Top5_Tranche_20d` | 13 bps / 0% | **`22.13%`** | 1.08 | −38.45% | 15.6× | +3.82% (+1.54) | **24.64%** |
| **20d** | `XGB_Cls_Base36` | `Top5_Tranche_20d` | 13 bps / 0% | `22.04%` | 1.04 | −39.47% | 14.4× | +3.90% (+1.40) | 13.90% |
| **5d** | **`XGB_Rank_CS`** | `Top5_Tranche_20d` | 13 bps / 0% | `21.06%` | 1.08 | −38.47% | 16.5× | +2.72% (+1.59) | 12.18% |
| **10d** | `RF_Raw` | `CoreTilt_Tr20` | 13 bps / 0% | `19.44%` | 1.01 | −38.23% | **5.3×** | +1.26% (+1.58) | 16.92% |
| **20d** | **`XGB_Cls_Base36`** | `Top5_Tr20_VolTg` | 13 bps / 6% | `21.04%` | **1.32** | **−24.10%** | 14.9× | +1.98% (+0.54) | 11.01% |
| **10d** | **`RF_Raw`** | `Top5_Tr20_VolTg` | 13 bps / 6% | `20.51%` | **1.32** | −25.69% | 15.1× | +1.37% (+0.36) | **24.65%** |
| **20d** | **`RF_Raw`** | `Top5_Tr20_VolTg` | 13 bps / 6% | `20.66%` | **1.31** | **−24.06%** | 15.7× | +1.63% (+0.44) | **20.87%** |
| **1d** | `Ensemble_CS` | `EW_Pos` *(high turnover)* | 13 bps / 0% | `8.17%` | 0.48 | −42.18% | 173.2× | −8.60% (−3.15) | 9.30% |

### 4. Notebook 04 (LSTM + GRU) & Cross-Family Ensemble (`src/cross_family_ensemble.py`)

Both sequence models improved sharply over the pre-fix LSTM (`5d AUC = 0.4892` → **`GRU_Huber_CS 5d CS-IC = +0.0245`**, **`AUC_cs = 0.5107`**, low rank correlation `0.22–0.48` vs trees), adding genuine diversity to the ensemble:

| Horizon | Model | CS-IC (All) | Adj t-stat | **2025 H1 IC** | Splits > 0 | `Top5_Tr20` (13 bps) | `Top5_Tr20_VolTg` (13 bps, 6%) |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **1d** | **`SuperEns_TabTop`** *(RF + XGB Rank)* | **`+0.0376`** | **`+4.51`** | **`+0.0605`** | **6/6** | — | — |
| **5d** | **`SuperEns_Core3`** *(RF + XGB Rank + GRU)* | **`+0.0358`** | **`+1.94`** | **`+0.0542`** | 5/6 | **`21.87%` / Sh `1.10` (`t=+1.62`)** | `20.09%` / Sh `1.31` |
| **5d** | `SuperEns_TabTop` *(control, no GRU)* | `+0.0322` | `+1.77` | `+0.0685` | 5/6 | `19.85%` / Sh `1.03` (`t=+0.89`) | — |
| **5d** | `GRU_Huber_CS` *(3-seed)* | `+0.0245` | `+1.36` | `+0.0195` | 4/6 | `21.15%` / Sh `1.05` (`t=+1.25`) | — |
| **10d** | **`LSTM_Huber_CS`** *(3-seed)* | `+0.0115` | `+0.46` | **`+0.0771`** | 5/6 | **`22.63%` / Sh `1.14` (`t=+1.58`)** | **`21.36%` / Sh `1.37` (DD `−22.4%`)** |
| **20d** | **`RF_Raw`** / `SuperEns_TabTop` | **`+0.0417`** / `+0.0413` | `+1.22` / `+1.24` | `+0.0419` / **`+0.0474`** | **6/6** | `22.13%` / `21.42%` | `20.66%` / `20.30%` |

*(Adding `GRU_Huber_CS` to `RF_Raw + XGB_Rank_CS` at 5d improved IC by `+0.0036`, CAGR by `+2.02 pp`, Sharpe by `+0.07`, and `alpha_t` from `+0.89` → **`+1.62`**. Full correlation and strategy tables in [RESULTS.md](RESULTS.md).)*

### 5. Notebook 06 (ANN, TCN, Stockformer, CatBoost) & Mega OOS Stacking (`src/mega_ensemble_stacking.py`)

Exact 3-way alignment (`81,060 / 81,060` keys across NB 04, 05, 06; **0 NaNs, 0 Infs, 0 duplicates**). Selected highlights from `notebook-6/model_summary.csv` and `mega_ensemble/mega_summary.csv`:

| Horizon | Model | CS-IC (All) | Adj t-stat | **2025 H1 IC** | Splits > 0 | AUC (cs) | Acc (cs) | Key Takeaway |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **1d** | `ElasticNet_CS` | **`+0.0346`** | **`+4.08`** | `+0.0123` | **6/6** | 0.5118 | 0.5100 | Beats `Ridge_CS` (`+0.0324`); low corr (`0.41–0.48`) |
| **1d** | `CatBoost_Rank_CS` | `+0.0327` | `+3.86` | **`+0.0514`** | **6/6** | **0.5147** | 0.5070 | Strongest 2025 H1 holdout among NB06 models |
| **1d** | `CS_Transformer` | **`+0.0264`** | **`+3.13`** | `+0.0250` | 5/6 | 0.5108 | 0.5063 | Beats `GRU` (`+0.0181`), `LSTM` (`+0.0093`), `TCN` (`+0.0103`) |
| **1d** | `Mega_TabOnly` *(NB05+06)* | `+0.0359` | `+4.18` | `+0.0438` | **6/6** | **0.5173** | 0.5091 | Beats `Mega_AllCore` (`+0.0298`) & `OOS_PosRidge` (`+0.0288`) |
| **5d** | `CatBoost_Cls_CS` | **`+0.0305`** | `+1.63` | **`+0.0302`** | **6/6** | 0.5091 | **0.5097** | Ties `RF_Raw` (`+0.0307`) with `6/6` positive splits |
| **5d** | `ANN_RankMLP_CS` | `+0.0290` | `+1.50` | `+0.0032` | **6/6** | **0.5108** | 0.5039 | Beats `ANN_ResMLP_CS` Huber (`+0.0187`) on same backbone |
| **10d** | **`ANN_RankMLP_CS`** | **`+0.0307`** | **`+1.19`** | `−0.0093` | 4/6 | **0.5137** | 0.5075 | **#1 overall on `10d` IC** across NB 04+05+06 (`+22.16 bps`) |
| **20d** | `CatBoost_Cls_CS` | **`+0.0312`** | `+0.88` | `−0.0702` | 5/6 | **0.5130** | 0.5021 | Top NB06 `20d` model; trails `RF_Raw` (`+0.0417`) |

*(Newey-West HAC `alpha_nw_t` peaks at **`+1.70`** for `10d RF_Raw CoreTilt_Tr20` and **`+1.65`** for `10d LSTM_Huber_CS Top5_Tranche_20d`. Complete Phase 14 tables in [RESULTS.md](RESULTS.md); 300-DPI plots in `results/figures/v2_fig1`–`v2_fig6` via [generate_v2_figures.py](src/generate_v2_figures.py).)*

### Core Research Findings
1. **Cross-Sectional Signal Is Real and Upgraded**: Removing raw price/volume proxies, adding `^NSEI`/microstructure/cross-sectional features, and switching to pairwise ranking pushed 1d IC from `+0.0317 (t=+4.01)` to **`+0.0365 (t=+4.54)`** (`XGB_Rank_CS`) and **`+0.0376`** (`SuperEns_TabTop`, 6/6 splits positive — 2× `Reversal2d`).
2. **Ranking Loss & Cross-Stock Attention Help Neural Models**: Controlled A/B testing proved differentiable IC + ListNet loss beat Huber loss on the same MLP backbone across `1d`/`5d`/`10d` (`ANN_RankMLP_CS` reached **#1 overall on `10d` IC `+0.0307`**). On `1d`, `CS_Transformer` (`+0.0264`, `t=+3.13`) outperformed `GRU`, `LSTM`, and `TCN`.
3. **Broad Ensembling & Causal OOS Stacking Have Diminishing Returns**: Adding NB06 neural models (`0.42–0.65` rank correlation with trees) to broad equal-weight or expanding-OOS stacks diluted peak `XGB_Rank_CS` / `RF_Raw` signals (`1d Mega_AllCore = +0.0298`, `OOS_PosRidge_Stack = +0.0288`), whereas selective low-correlation pairing worked best (`5d SuperEns_Core3`, `10d LSTM_Huber_CS` Sharpe `1.37` with vol-targeting).
4. **Probability Calibration Fixed**: Early stopping + shallow regularization brought `log_loss` below `0.6931` (`0.6781–0.6929`).
5. **Turnover Control Unlocks Profit**: Switching from daily `EW_Pos` (`173×/yr` → `8.17%` net) to 20-day staggered tranches (`15×/yr`) lifted top models to **`21.9–22.6%` net CAGR** at 13 bps delivery RT; adding vol-targeting lifted Sharpe to **`1.31–1.37`** and cut Max DD from `−37.6%` to `−22.4%`.
6. **Data Ceiling Confirmed**: Across 31+ model configurations (linear, bagging, GBDT, CatBoost, RNN, ResMLP, TCN, Cross-Stock Transformer), excess alpha Newey-West t-stats plateau at **`+1.65`–`+1.70`** (below `t = 2.0`). Expanding breadth (Nifty 100/200) and adding orthogonal non-OHLCV data (`^INDIAVIX`, delivery %, sectors, lagged global/FX cues, FII/DII) is now the clear highest-leverage next step.

### Research Questions & Hypothesis Verdicts

| Question / Hypothesis | Core Finding | Verdict |
|:---|:---|:---:|
| **RQ1 / H1**: Performance across regimes | High vol favors trend/momentum; Low vol favors mean-reversion | **Confirmed** |
| **RQ2 / H2**: Ranking across horizons | Full rank reversal (RF competitive at 1d, negative at 5d) | **Confirmed** |
| **RQ3 / H3**: Regime-conditional selection | Beats global XGBoost by +5.5 pp; trails Naive by -1.5 pp | **Partially Confirmed** |
| **RQ4 / H5**: Leakage control impact | High-variance models exhibit wide cross-split CV (~6%) | **Confirmed** |
| **RQ5 / H4**: Predictive vs trading edge | Highest AUC model (XGB) finishes #4 net after trading costs | **Confirmed** |
| **RQ6**: Feature importance stability | Strong concordance across all splits (W ≥ 0.82, p < 0.001) | **Confirmed** |

*For complete split-by-split logs, pivots, and SHAP heatmaps, see [RESULTS.md](RESULTS.md). For methodology and validation proofs, see [reports/final_research_report.md](reports/final_research_report.md).*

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
