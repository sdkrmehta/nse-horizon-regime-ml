# Horizon- and Regime-Specific ML for Stock Return Prediction

> A leakage-controlled evaluation of predictive and trading performance across forecast horizons (`1d`, `5d`, `10d`, `20d`) and market regimes on the **Indian equity market (NSE)**, including a post-audit verification and upgraded cross-sectional ML/ranking pipeline.

## Overview
This repository contains the experimental code, data pipelines, and reproducibility artifacts for a research study on **Indian stock market prediction**. The core question: **Does the best machine-learning model for stock-return prediction change depending on the forecast horizon and the prevailing market regime, and do apparent predictive gains survive leakage-controlled validation and realistic trading costs?**

We evaluate two clearly separated research tracks on **15 liquid NSE large-cap stocks + Nifty 50 (`^NSEI`)** (`2015-01-01` → `2025-06-27`, OOS `2020-01-01` → `2025-06-26`):
- **Track B (Unpurged Legacy 44-Feature Baseline, `artifacts/kaggle/`)**: Naive Baseline, Logistic Regression, Random Forest, XGBoost, and a small LSTM across `1d`/`5d` horizons. Preserved for provenance and re-evaluated locally with full non-overlapping `5d` windows, phantom missing-return date filtering, `28 bps` effective RT costs, and proper probabilistic calibration metrics (`Brier`, `LogLoss`, `Brier_Skill`, 10-bin `ECE`).
- **Track A (Upgraded Cross-Sectional Pipeline — `v2`, `artifacts/upgraded_models/`)**: 75 adjusted, scale-invariant stationary features (`^NSEI` market/beta/residuals, overnight gap vs intraday return, close-location value, 52-week high proximity, Amihud illiquidity, and same-day cross-sectional ranks/z-scores), excess-return targets (`fwd_cs_excess_{h}d`), 4 horizons (`1d`, `5d`, `10d`, `20d`), **24 unique base models** + cross-family ensembles across NB04 (`LSTM_Huber_CS`, `GRU_Huber_CS`), NB05 (local re-run via [src/train_upgraded_models.py](src/train_upgraded_models.py), 15 tabular/ranking/Huber models), and NB06 (`ElasticNet_CS`, `ExtraTrees_CS`, `CatBoost_*`, `ANN_ResMLP_CS`, `ANN_RankMLP_CS`, `TCN_CS`, `CS_Transformer`), plus collapse-free fixed-tree `75 vs 35` feature ablation with 8-test BH-FDR ([src/ablation_xgb_fixed.py](src/ablation_xgb_fixed.py)), 6-protocol RQ4 leakage ablation incl. `Date_GroupKFold_OOS` and boundary-vs-interior test ([src/rq4_leakage_ablation.py](src/rq4_leakage_ablation.py)), tie-corrected raw+CS SHAP with `n`-weighted regime correlations ([src/shap_explainability.py](src/shap_explainability.py)), and comprehensive statistical audit with moving-block bootstrap joint Wald regime tests and pre-specified routing ([src/v2_comprehensive_analysis.py](src/v2_comprehensive_analysis.py)).

## Key Features
- **Horizon-specific evaluation**: `1d`, `5d`, `10d`, and `20d` raw and cross-sectional excess-return prediction
- **Regime-aware analysis**: Low, medium, and high realized-volatility market states (causal training-window quantile thresholds)
- **Strict leakage-controlled validation**: Expanding walk-forward with `h + 1` unique-date label purging and 5-day embargo (**24/24 audits PASSED**) + training-fold median imputation
- **Adjusted, stationary feature engineering**: 75 split/dividend-adjusted OHLC indicators, normalized MA/MACD/ATR ratios, `^NSEI` context, rolling beta, microstructure, and cross-sectional ranks/z-scores
- **Economic & statistical evaluation**: Exact daily mark-to-market returns, standard **one-way turnover** (`0.5 × Σ|w_t − w_{t−1}|`), tie-fair top-5 allocation, staggered tranches, `CoreTilt`, causal volatility targeting, **verified NSE delivery costs (`22.25 → 23 bps` statutory both-side STT + `5 bps` slippage = `28 bps` effective RT)**, `rf = 6%` excess Sharpe, PR-vs-TR benchmark decomposition, Newey–West HAC, BH-FDR (`M = 96` + zero-fill sensitivity), multi-pool dynamic DSR, and statistical power analysis
- **Feature stability analysis**: Tie-corrected Fixed-150 `TreeExplainer` SHAP for both raw-direction and CS-excess targets across 6 splits and 3 regimes (row-count `n`-weighted cross-regime Spearman)

## Project Architecture

```mermaid
flowchart TD
    subgraph Layer1 ["1. Data Acquisition & Audit"]
        A["Yahoo Finance API: 15 NSE Stocks + ^NSEI"] --> B["src/data_loader.py"]
        B --> C["data/raw/*.csv & all_stocks_ohlcv.csv"]
    end

    subgraph Layer2 ["2. Targets & 75 Stationary Features"]
        C --> E["src/target_engineering.py: 1d, 5d, 10d, 20d Raw + Excess"]
        C --> F["src/feature_engineering.py: 75 Leakage-Safe Features"]
        E --> G["data/processed/features_targets.csv"]
        F --> G
    end

    subgraph Layer3 ["3. Regimes & Purged Walk-Forward Validation"]
        G --> H["src/regime_detection.py"]
        G --> I["src/walk_forward_validation.py: h+1 Purge + 5d Embargo + Median Impute"]
    end

    subgraph Layer4 ["4. Modeling Tracks"]
        I --> L["Track B Legacy (NB01–02): artifacts/kaggle/ (unpurged, 44 feat)"]
        I --> M["Track A NB04 (Keras RNN) & NB06 (PyTorch/CatBoost): Kaggle artifacts"]
        I --> N["Track A NB05 (Local): src/train_upgraded_models.py (15 models)"]
    end

    subgraph Layer5 ["5. Auditing, Ablations & Explainability"]
        L --> P["portfolio_backtest.py, robustness_analysis.py, regression_metrics.py"]
        M --> Q["v2_comprehensive_analysis.py + cross_family_ensemble.py + mega_ensemble_stacking.py"]
        N --> Q
        I --> R["shap_explainability.py (Raw+CS) + ablation_xgb_fixed.py + rq4_leakage_ablation.py"]
    end

    subgraph Layer6 ["6. Figures & Automated Reporting"]
        P --> U["report_generator.py (fig1–8 + final_research_report.md)"]
        Q --> V["generate_v2_figures.py (v2_fig1–8)"]
        R --> V
        U --> W["build_html_report.py → NSE_Stock_Prediction_Research_Report.html (16 PNGs)"]
        V --> W
    end
```

## Repository Structure
```
nse-horizon-regime-ml/
├── README.md                        # Project overview & quickstart
├── RESULTS.md                       # Authoritative audited results summary
├── requirements.txt                 # Core + optional/Kaggle dependencies
├── requirements-lock-local.txt      # Exact local Python 3.14.7 CPU versions
├── build_html_report.py             # Self-contained HTML compiler (16/16 PNGs)
├── configs/                         # Frozen configs (costs.yaml, experiment.yaml, models.yaml)
├── data/                            # raw/, interim/, processed/ (features_targets.csv, feature_list.txt)
├── src/
│   ├── pipeline.py                  # 15-step local pipeline runner (+ optional --step train_upgraded_models)
│   ├── data_loader.py               # Yahoo Finance acquisition & data audit
│   ├── target_engineering.py        # 1d/5d/10d/20d raw, ^NSEI-excess, CS-excess targets
│   ├── feature_engineering.py       # 75 stationary, CS, microstructure & benchmark features
│   ├── regime_detection.py          # Training-only quantile volatility regimes
│   ├── walk_forward_validation.py   # Strict h+1 purge + 5d embargo + train-median imputer
│   ├── train_upgraded_models.py     # Local NB05 tabular suite (15 models)
│   ├── cross_family_ensemble.py     # NB04 + NB05 rank blends
│   ├── mega_ensemble_stacking.py    # NB04 + NB05 + NB06 blends & causal OOS stacking
│   ├── portfolio_backtest.py        # Track B backtest (28 bps RT, full 5d windows, skips missing-return dates)
│   ├── strategy_optimizer.py        # Track A tie-fair tranches, CoreTilt, VolTg & L/S grid
│   ├── robustness_analysis.py       # Track B cost sweep (0–50 bps), regime routing, Kendall's W
│   ├── regression_metrics.py        # Track B proper calibration (Brier, LogLoss, Skill, ECE)
│   ├── shap_explainability.py       # 75-feat Fixed-150 SHAP (Raw + CS-excess, tie-corrected W)
│   ├── ablation_xgb_fixed.py        # Collapse-free 3-seed 75 vs 35 XGB ablation + collapse diagnostics
│   ├── rq4_leakage_ablation.py      # 6-protocol decoupled RQ4 leakage ablation + boundary test
│   ├── v2_comprehensive_analysis.py # HAC IC, BH-FDR, MBB Wald regimes, prespec routing, multi-pool DSR
│   ├── generate_v2_figures.py       # 300-DPI v2_fig1–v2_fig8 generator
│   └── report_generator.py          # Track B fig1–8 + dynamic reports/final_research_report.md
├── notebooks/                       # Kaggle/reference notebooks (01–06)
├── results/
│   ├── tables/                      # All audited CSV & JSON summary tables
│   └── figures/                     # 16 PNGs (fig1–8 Track B/SHAP + v2_fig1–8 Track A)
├── reports/
│   ├── final_research_report.md     # Dynamically generated monograph
│   ├── legacy_results_archive.md    # Archived superseded Phases 1–14 from RESULTS.md
│   ├── data_audit_report.md         # Data quality audit
│   └── market_regime_report.md      # Market regime diagnostics
└── artifacts/
    ├── kaggle/                      # Unpurged legacy Track B predictions (read-only provenance)
    └── upgraded_models/             # Track A NB04/05/06 predictions & ensemble grids
```

## Models Covered
| Track | Family | Models |
| :--- | :--- | :--- |
| **Track B (Legacy, `1d/5d`)** | Baseline / Tabular / RNN | `Naive`, `LogReg`, `RF`, `XGB`, `LSTM` |
| **Track A (NB05 Local, `1d–20d`)** | Benchmarks / Linear / Trees | `Reversal2d`, `Mom20d`, `Ridge_CS`, `LogReg_Raw`, `LogReg_CS`, `RF_Raw`, `XGB_Cls_Base36` *(35 feat)*, `XGB_Cls_Raw`, `XGB_Cls_CS`, `XGB_Huber_CS`, `XGB_Rank_CS`, `LGBM_Cls_CS`, `LGBM_Huber_CS` |
| **Track A (NB04 Kaggle, `1d–20d`)** | Keras Sequence RNNs | `LSTM_Huber_CS`, `GRU_Huber_CS` *(3 seeds)* |
| **Track A (NB06 Kaggle, `1d–20d`)** | Linear / Trees / PyTorch DL | `ElasticNet_CS`, `ExtraTrees_CS`, `CatBoost_Huber_CS`, `CatBoost_Cls_CS`, `CatBoost_Rank_CS`, `ANN_ResMLP_CS`, `ANN_RankMLP_CS`, `TCN_CS`, `CS_Transformer` *(5 neural seeds)* |

## Getting Started

### Prerequisites & Installation
- Python `3.10+` (locally verified on Python `3.14.7`, see [requirements-lock-local.txt](requirements-lock-local.txt)).
- Note: `tensorflow` (`notebooks/02`, `04`) and `catboost` (`notebooks/06`) are optional/Kaggle dependencies not installed in the local CPU environment.

```bash
git clone https://github.com/sdkrmehta/horizon-regime-stock-prediction.git
cd horizon-regime-stock-prediction
pip install -r requirements.txt
```

### Running the Pipeline
Run the orchestrated 15-step local pipeline:
```bash
python src/pipeline.py
```
Or run individual stages via `--step`:
```bash
python src/pipeline.py --step walk_forward_validation
python src/pipeline.py --step portfolio_backtest
python src/pipeline.py --step robustness_analysis
python src/pipeline.py --step shap_explainability
python src/pipeline.py --step ablation_xgb_fixed
python src/pipeline.py --step rq4_leakage_ablation
python src/pipeline.py --step v2_comprehensive_analysis
python src/pipeline.py --step generate_v2_figures
python src/pipeline.py --step report_generator
python src/pipeline.py --step build_html_report
# Optional local NB05 retraining:
python src/pipeline.py --step train_upgraded_models
```

## Data
- **Market**: Indian equity market exclusively (NSE — Yahoo Finance via `yfinance`, INR, IST `09:15–15:30`)
- **Universe**: 15 liquid large-cap NSE stocks (`RELIANCE.NS`, `TCS.NS`, `HDFCBANK.NS`, `INFY.NS`, `ICICIBANK.NS`, `HINDUNILVR.NS`, `ITC.NS`, `SBIN.NS`, `BHARTIARTL.NS`, `LT.NS`, `KOTAKBANK.NS`, `AXISBANK.NS`, `BAJFINANCE.NS`, `MARUTI.NS`, `WIPRO.NS`) + benchmark `^NSEI` (Nifty 50 price-return index)
- **Observations**: `41,416 × 114` (`38,835` stock rows + `2,581` `^NSEI` rows; `2,589` trading dates from `2015-01-01` to `2025-06-27`)
- **Known anomalies**: `8` dates absent from `^NSEI` and `15` zero-volume stock rows (`MARUTI.NS` `2015-08-12` + `14/15` stocks on `2025-03-18` Yahoo stale-bar glitch, producing all `910` OOS NaN feature cells across `20` dates `2025-03-18`–`2025-04-17`; `max|ΔIC| = 0.00501` excluding those dates)

## Audited Headline Results (`2026-12-20`)

### 1. Track B — Unpurged Legacy Baseline (`28 bps` RT, Full `5d` Windows)
| Horizon | Model | Gross (0 bps) | Net (23 bps) | **Net (28 bps)** | `Net Sh0` | `Net Sh6` | `Gross DD (avg)` | `Net DD (avg)` | **`Net DD (cont)`** | LogLoss | Brier Skill |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1d** | **Naive** | 18.49% | 18.32% | **18.29%** | 1.18 | 0.78 | −14.25% | −14.25% | **−37.60%** | 16.7890 | −0.9461 |
| 1d | LSTM | 15.83% | 10.74% | **9.67%** | 0.69 | 0.32 | −16.25% | −17.20% | **−39.84%** | 0.6937 | −0.0020 |
| 1d | XGB | 26.38% | −1.39% | **−6.56%** | −0.38 | −0.76 | −14.87% | −20.20% | **−41.21%** | 0.6978 | −0.0098 |
| 1d | RF | 24.57% | −3.62% | **−8.84%** | −0.48 | −0.83 | −16.43% | −22.99% | **−51.93%** | 0.6935 | −0.0016 |
| 1d | LogReg | 13.85% | −9.66% | **−14.08%** | −0.75 | −1.09 | −15.32% | −21.98% | **−60.52%** | 0.6945 | −0.0037 |
| **5d** | **Naive** | 17.57% | 17.41% | **17.38%** | 1.15 | 0.75 | −11.43% | −11.43% | **−28.39%** | 15.9080 | −0.8546 |
| 5d | LSTM | 17.97% | 16.16% | **15.77%** | 1.04 | 0.64 | −11.26% | −11.64% | **−29.10%** | 0.6944 | −0.0091 |
| 5d | XGB | 17.71% | 12.97% | **11.97%** | 0.86 | 0.49 | −13.80% | −14.87% | **−38.69%** | 0.7027 | −0.0242 |
| 5d | RF | 11.96% | 5.73% | **4.42%** | 0.50 | 0.13 | −14.84% | −16.02% | **−37.04%** | 0.6948 | −0.0101 |
| 5d | LogReg | 8.01% | 2.34% | **1.16%** | 0.21 | −0.16 | −13.94% | −15.24% | **−39.61%** | 0.6967 | −0.0138 |

*Note: `Net DD (cont)` compounds daily net returns continuously across `2020–2025 H1` (capturing the 2020 COVID-19 crash). `Naive LogLoss` reflects `1e-15` clipping on hard `0/1` predictions.*

### 2. Track A (v2) — Predictive & Post-Cost Highlights (`28 bps` RT, One-Way Turnover)
- **PR vs TR Benchmark Decomposition (`n = 1,359` days = `5.39` yrs)**: `^NSEI PR = 14.79%` | `EW-15 PR = 16.83%` (`+2.03 pp/yr`) | `EW-15 TR = 18.29%` (`+1.46 pp/yr` dividends; total `+3.49 pp/yr`) | `EW-15 + VolTg6 (0 bps, 6% cash) = 17.09% (DD −23.40%)`. Constituent dispersion: `BHARTIARTL.NS +32.34% PR` vs `HINDUNILVR.NS +3.08% PR`; largest dividend gap `ITC.NS +5.50 pp`.
- **Multiple Testing (`M = 96`)**: `34/96` `nw_p < 0.05`, **`20/96` BH-FDR `q < 0.05`** (`1d: 18, 10d: 1, 20d: 1`; zero-fill collapse sensitivity also **`20/96`**), `10/96` Bonferroni.
- **Collapse-Free Fixed-Tree `75 vs 35` XGB Ablation (3 seeds, `0/8` pass BH-FDR `q < 0.05`)**: On `1d` cross-sectional excess (`CSDir`), `Full75 = +0.0366` vs `Base35 = +0.0262` (`Δ = +0.0103, NW t = +1.98, p = 0.0479`, **`BH q_8 = 0.3832`**) — **nominal/exploratory only**; does not survive multiplicity correction.
- **Top `28 bps` strategies**: `20d XGB_Cls_Base36†(8) Top5Tr20` (`21.16%, NW t = +1.36`), `10d LSTM_Huber_CS Top5Tr20` (`21.15%, NW t = +1.14`), `10d LSTM_Huber_CS VolTg6` (`19.90%, DD = −22.50%, style_α t = +1.34`). Daily `1d Ensemble_CS EW_Pos` loses **`−4.31%`** (`86.1×/yr` 1-way), while `1d XGB_Rank_CS Top5Tr20` (`8.3×/yr`) yields `15.06%`. `CoreTilt_Tr20` spans `1.90–2.90×/yr` (median `2.70×/yr`).
- **Multi-pool DSR**: Full NB05 `294`-strategy grid **`≤ 0.007`** (`N=24`), **`≤ 0.000`** (`N=294`); full 3-grid search space (`510` unique `28 bps / 0% cash` configs, `1,896` total grid rows) **`≤ 0.000`**; tie-fair `Top5Tr20` (`n = 56, std = 0.429`) **`≤ 0.296`** (`N=24`), `0.192` (`N=56`), `0.124` (`N=124`); unified `24×4` `Top5Tr20` (`n = 96`) **`≤ 0.398`**; **scale-consistent NW-HAC `Top5Tr20` (`N=24, std = 0.459`) `≤ 0.231`** (legacy mixed-scale `0.273`).
- **Statistical power (`ref 20d_XGB_Cls_Base36_Top5Tr20`, `n = 1,340 = 5.32` yrs vs `1d = 5.39` yrs)**: `TE = 4.44%`, `SE(α) = 1.93 pp/yr`, 80%-power MDE = **`5.40 pp/yr`** (`17.2` yrs for `3 pp/yr` alpha).

### 3. Research Question & Hypothesis Verdicts
| Question / Hypothesis | Core Finding | Verdict |
| :--- | :--- | :---: |
| **RQ1 / H1**: Performance across regimes | Cochran `Q`: `2/60 p < 0.05` (**`0/60 q < 0.05`**); MBB joint Wald: `3/60 p < 0.05` (**`0/60 q < 0.05`**); year confounding (`2020 = 82.9%` High, `2023 = 72.2%` Low) | **Not Confirmed** |
| **RQ2 / H2**: Ranking across horizons | All 24 `W = 0.4565 (p = 0.0091)`; ML-only 22 `W = 0.3866 (p = 0.0523)`; `1d vs 10d ρ = +0.046` | **Partially Confirmed** |
| **RQ3 / H3**: Regime-conditional routing | `post_hoc_6`: `+0.33` to `+1.63 pp` vs global RF (max `NW t = +1.03`); `prespec_all_22_ml`: `−0.76` to `+1.31 pp` (loses at `10d`/`20d`, max `NW t = +0.89`) | **Mixed / Inconclusive** |
| **RQ4 / H5**: Leakage control impact | Full Random 5-Fold `+0.0129`–`+0.1374` AUC; matched-OOS mean `+0.0952` (`1d` CS-IC collapses to `0.0033–0.0076`); `Date_GroupKFold_OOS` mean `+0.0656` AUC / `+0.0530` IC; pure purge avg `+0.0005` (`7/12` neg, concentrated in `boundary_first_h`) | **Confirmed (Random CV Severe)** |
| **RQ5 / H4**: Predictive vs trading edge | `1d`: `18/24` FDR ICs yet `−4.31%` daily net; `1d XGB_Rank_CS Top5Tr20 = 15.06%`; zero strategy passes DSR (`≤ 0.231` NW-cons, `≤ 0.000` all-grid) | **Strongly Confirmed** |
| **RQ6**: Feature importance stability | Tie-corr Fixed-150 SHAP (`n`-weighted regime): Raw-dir `1d W = 0.7468`, `5d W = 0.7573` (`High_vs_Low = 0.8624`); CS-excess `1d W = 0.7244`, `5d W = 0.8253` (`High_vs_Low = 0.7997`) | **Moderately Confirmed (Fixed Trees)** |

### Reports & Manuscript Status
- Complete tables: [RESULTS.md](RESULTS.md) and `results/tables/v2_*.csv`
- Dynamic monograph: [reports/final_research_report.md](reports/final_research_report.md)
- Standalone visual report: [NSE_Stock_Prediction_Research_Report.html](NSE_Stock_Prediction_Research_Report.html)
- Historical archive: [reports/legacy_results_archive.md](reports/legacy_results_archive.md)
- *Disclosures & manuscript status*: Oct-2024 statutory delivery rates (`23 bps`) are applied retroactively with flat `rf = 6.0%`; OHLCV derives solely from Yahoo Finance without official NSE bhavcopy verification; Track A compares models across 3 distinct notebooks (`NB04`–`NB06`); `NB04` and `NB06` were patched post-audit (`artifacts/upgraded_models/notebook-4/` and `notebook-6/` CSVs predate those patches and were not retrained locally); no untouched post-2025 H2 holdout exists yet. The LaTeX manuscript folder (`paper/`) has been removed by the author and will be written separately once external peer-review extensions (Nifty 100/200 survivorship-free universe, official Nifty 50 TRI, IIMA 4-factor series, orthogonal non-OHLCV feeds, and post-2025 H2 holdout) are added.*

## Citation
```bibtex
@misc{horizon_regime_stock_prediction_2026,
  title={Horizon- and Regime-Specific Machine Learning for Stock Return Prediction: A Leakage-Controlled Evaluation},
  author={<Author Name>},
  year={2026},
  note={Repository: https://github.com/sdkrmehta/horizon-regime-stock-prediction}
}
```

## License
This project is for academic research purposes. License TBD.
