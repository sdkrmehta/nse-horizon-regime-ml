# Horizon- and Regime-Specific ML for Stock Return Prediction (NSE)

> A leakage-controlled empirical audit of cross-sectional stock-return forecasting across four horizons (`1d`, `5d`, `10d`, `20d`) and volatility regimes on the **National Stock Exchange (NSE) of India**, with statistical multiplicity control, realistic two-sided Indian statutory transaction costs, sensitivity testing, and automated verification.

## Overview
This repository implements the data pipeline, models, statistical audits, cost-sensitivity analyses, automated tests, and manuscript tables for studying **horizon- and regime-specific machine learning on liquid Indian equities**. The central question is whether machine-learning rankings remain statistically reliable across horizons and market regimes after leakage control, multiple-testing correction, and statutory equity-delivery transaction frictions.

All experiments cover **15 liquid NSE large-cap stocks plus Nifty 50 (`^NSEI`)** from `2015-01-01` through `2025-06-27` (`38,835` stock-days + `2,581` `^NSEI` sessions = `41,416` raw rows; out-of-sample `2020-01-01` to `2025-06-26`, `1,359` predictive C2C sessions / **`1,358` executable O2O sessions** at `1d`, `1,340` at `20d`). Two distinct tracks are maintained:

- **Track A (Upgraded Cross-Sectional Pipeline — `v2`, primary):** 75 adjusted, strictly causal trailing features (returns, normalized trend/oscillators, volatility, volume, microstructure, `^NSEI` context, rolling beta/residuals, and daily cross-sectional ranks/z-scores), raw and cross-sectionally demeaned forward excess-return targets across `1d`, `5d`, `10d`, and `20d`, six purged and embargoed expanding walk-forward splits (`24/24` audits passing), **24 unique base models**, **1 constant baseline (`Naive`)**, and **16 derived combiners** (**13 fixed ensembles/blends + 3 stacks**).
- **Track B (Legacy Unpurged 44-Feature Baseline, `artifacts/kaggle/`):** Preserved read-only for provenance (`Naive`, `LogReg`, `RF`, `XGB`, `LSTM` on `1d`/`5d` raw direction with zero purge/embargo). Re-evaluated locally using non-overlapping `5d` windows, missing-return date filtering, `28 bps` effective RT costs, and proper scoring rules (`Brier`, `LogLoss`, `Brier_Skill`, 10-bin `ECE`).

## Quickstart & Installation

### Local CPU Environment (Python 3.10+; verified on Python 3.14.7, Windows)
```bash
git clone https://github.com/sdkrmehta/horizon-regime-stock-prediction.git
cd horizon-regime-stock-prediction
pip install -r requirements-lock-local.txt
```
`tensorflow` (`NB02`, `NB04`), `catboost` (`NB06`), and `statsmodels` (DLL blocked by local OS policy) are not usable in the local Windows Python 3.14 CPU environment; statistical inference uses `numpy`/`scipy`/`scikit-learn` directly.

### Kaggle GPU Environment (`NB04`, `NB06`)
To retrain Keras sequence models (`NB04`) or CatBoost + PyTorch models (`NB06`) from scratch on Kaggle (Python 3.10/3.11 GPU):
```bash
pip install -r requirements-kaggle.txt
```

## Reproducing Experiments, Tables, and Verification

### 1. Run automated tests (no large prediction CSVs required for core suite)
```bash
pytest tests/ -v
```
Tests verify target construction and trailing NaNs, **strict truncation invariance (no future leakage) across all 75 features**, synthetic and real `24/24` walk-forward purge/embargo boundaries, prediction-key alignment (when local CSVs exist), historical NSE statutory cost math and CDSL DP drag, tie-fair permutation-invariant top-*k* weights, turnover math, Newey–West HAC / moving-block bootstrap / BH-FDR / DSR logic, and internal consistency of saved tables.

### 2. Run the local pipeline or individual stages
```bash
python src/pipeline.py                          # Full 15-step local pipeline
python src/pipeline.py --step v2_audit          # Statistical, DSR, power, & cost/size sensitivity
python src/pipeline.py --step rq4               # 6-protocol decoupled leakage ablation
python src/pipeline.py --step ablation          # Collapse-free 3-seed fixed-150 XGB ablation
python src/pipeline.py --step explainability    # 75-feat Fixed-150 TreeSHAP (Raw + CS-excess)
python src/pipeline.py --step v2_figures        # Track A 300-DPI figures
python src/pipeline.py --step train_upgraded_models  # Optional local NB05 retraining (15 models)
```

### 3. Run the final cash-flow O2O / Muhurat / 510-pool DSR revision, tables, figures, and manifest
```bash
python scripts/run_final_o2o_audit.py           # Cash-flow O2O, Muhurat patch, C2C vs O2O IC, 510-O2O DSR, DP drag
python src/v2_comprehensive_analysis.py         # Core v2 audit (now natively O2O for primary trading & routing)
python scripts/generate_8p_figures.py           # Vector PDFs for strict <=8-page manuscript
python scripts/generate_8p_tables.py            # Auto-generated main & supplementary LaTeX tables
python scripts/build_provenance_manifest.py     # SHA-256 checksums, versions, seeds, branch & git HEAD
```

> **Large Prediction CSV Note:** Full prediction archives (`artifacts/upgraded_models/**/predictions_all_splits*.csv`, 20–107 MB each) are gitignored due to GitHub file-size limits. A fresh clone can run the core unit tests and regenerate NB05 locally (`src/train_upgraded_models.py`), but reproducing `v2_comprehensive_analysis.py` across all 24 base models requires either running patched `NB04`/`NB06` on Kaggle GPU or obtaining the archived prediction CSVs matching the SHA-256 hashes in [results/tables/provenance_manifest.json](results/tables/provenance_manifest.json).

## Model & Combiner Inventory (Track A, Reconciled)
Source: [results/tables/v2_model_ensemble_inventory.csv](results/tables/v2_model_ensemble_inventory.csv).

| Source | Base Models | Constant | Derived Combiners (Ensembles / Stacks) |
| :--- | :--- | :---: | :--- |
| **NB04 (Keras RNN)** | `GRU_Huber_CS`, `LSTM_Huber_CS` (2) | — | `SeqBlend_CS` (1) |
| **NB05 (Local Tabular)** | `Reversal2d`, `Mom20d`, `Ridge_CS`, `LogReg_Raw`, `LogReg_CS`, `RF_Raw`, `XGB_Cls_Base36` *(35 feat)*, `XGB_Cls_Raw`, `XGB_Cls_CS`, `XGB_Huber_CS`, `XGB_Rank_CS`, `LGBM_Cls_CS`, `LGBM_Huber_CS` (13) | `Naive` (1) | `Ensemble_CS` (1) |
| **NB06 (PyTorch / CatBoost)** | `ElasticNet_CS`, `ExtraTrees_CS`, `CatBoost_Cls_CS`, `CatBoost_Huber_CS`, `CatBoost_Rank_CS`, `ANN_ResMLP_CS`, `ANN_RankMLP_CS`, `TCN_CS`, `CS_Transformer` (9) | — | `Ens_NN_Only`, `Ens_Nb06_AllFam`, `Ens_TabNew_Only`, `Stack_Meta_Ridge` (3 ens. + 1 stack) |
| **`cross_family_ensemble.py`** | — | — | `SuperEns_TabTop`, `SuperEns_Core3`, `SuperEns_Tab_Seq`, `SuperEns_AllFam` (4 blends) |
| **`mega_ensemble_stacking.py`** | — | — | `Mega_TabOnly`, `Mega_NNOnly`, `Mega_BestOfEach`, `Mega_AllCore` + `OOS_ShrunkIC_Stack`, `OOS_PosRidge_Stack` (4 ens. + 2 OOS stacks) |
| **Total Track A** | **24 base models** | **1** | **16 combiners (13 ensembles/blends + 3 stacks)** |

## Transaction Cost Basis ([configs/costs.yaml](configs/costs.yaml))
- **23 bps RT (standardized statutory cost scenario):** Rounded conservatively from the Oct 2024 NSE equity-delivery statutory schedule (`22.25 bps`: `0.10%` STT on **both** buy and sell legs, `0.015%` buy stamp duty, `0.00297%` NSE exchange per leg, `0.0001%` SEBI, `0.0001%` IPFT, `18%` GST; ex-DP, ex-slippage).
- **28 bps RT (primary effective cost scenario):** `23 bps` statutory scenario + `5 bps` assumed round-trip mid-to-fill slippage.
- **Historical date-dependent circulars (`2020–2025 H1`):** Modeled separately in [results/tables/v2_cost_size_sensitivity.csv](results/tables/v2_cost_size_sensitivity.csv) using `NSE/FA/46730` (Jan 2021, `0.00345%`), `NSE/FA/56129` (Apr 2023, `0.00325%` + `₹10/cr` IPFT), `NSE/FA/61137` (Apr 2024, `0.00322%`), and `NSE/FA/64232` (Oct 2024, `0.00297%` flat true-to-label per `SEBI/HO/MRD/TPD-1/P/CIR/2024/92`). Post-July 2020 statutory RT spanned only `22.25–22.34 bps`.
- **Zerodha CDSL DP charge:** Revised from `₹15.93` (`₹13.50 + GST`) to **`₹15.34`** (`₹13.00 + GST`; female primary holder `₹15.05`) per scrip sold per day effective Oct 1, 2024. Omitted from percentage-only primary backtests and quantified explicitly across `₹1L–₹1Cr` portfolios in `v3_o2o_cost_size_sensitivity.csv` (for `20d XGB_Cls_Base36 Top5Tr20` at `₹1L` cash-flow O2O: `5,721` sell scrip-days, `99.8% < ₹2,000`, `₹90,816.34` DP paid, **`17.94 pp/yr` annualized `Σ(DP/NAV)`**, **`19.90 pp/yr` compounded CAGR drop** from `21.23% → 1.33%`; `0.42%` w/ capped brok.; vs. `0.12 pp/yr` sum / `0.14 pp` ΔCAGR at `₹1Cr`).

## Key Verified Results (Cash-Flow O2O Basis, Branch `revision/8page-audit`)

- **C2C vs. executable O2O predictive-target IC (`96` NW-HAC tests):**
  - **C2C targets (ref.):** `34/96` nominal `p < 0.05`, **`20/96` BH-FDR** (`18/24` 1d, `0/24` 5d, `1/24` 10d, `1/24` 20d), **`15/96` BY-FDR** (`15/24` 1d, `0/24` beyond 1d).
  - **Executable cash-flow O2O targets (`Open[t+1]→Open[t+1+h]` + separated dividends):** **`17/96` BH-FDR** (`15/24` 1d, `0/24` 5d, `1/24` 10d, `1/24` 20d) and **`5/96` BY-FDR / Bonferroni** (`CatBoost_Rank_CS‡`, `LGBM_Cls_CS`, `RF_Raw`, `LogReg_CS`, `ExtraTrees_CS‡`; all 1d, two pre-patch NB06). Linear models (`Ridge_CS`, `ElasticNet_CS‡`) drop out because they load heavily on the untradable overnight gap (`C[t]→O[t+1]` IC `+0.0732` / `+0.0639`).
- **Benchmark decomposition & Nov. 14, 2020 Muhurat fix (`1,358` O2O sessions, 0 bps):** Cross-verified `2020-11-14` `^NSEI` bar (`O=12,823.35, H=12,828.70, L=12,749.45, C=12,780.25, Vol=null`) stored in `configs/nsei_muhurat_2020_11_14_patch.json`. `Nifty 50 PR O2O` **`14.73%`** patched (`14.30%` if 2 Muhurat transitions excluded as `NaN`; C2C `14.79%` patched vs `14.56%` excl.), `EW-15 PR O2O` **`16.94%`** (`+2.21 pp/yr`), `EW-15 TR O2O` **`18.40%`** (`+1.46 pp/yr` dividends; `218` events, total **`+3.67 pp/yr`**).
- **Primary executable cash-flow O2O trading (`(O[t+2]+D[t+2])/O[t+1]-1`, `28 bps` RT, tie-fair):** Daily `1d Ensemble_CS EW_Pos` loses **`−4.87%`** (C2C `−4.31%`, `86.1×/yr`, `α = −21.50%`, `NW t_7/t_20 = −7.26/−6.86`). Best 20d-tranched portfolios (`20d XGB_Cls_Base36†`: **`21.17%`**, `t = +1.32/+1.36`; `10d LSTM_Huber_CS*`: **`21.28%`**, `t = +1.15/+1.30`) remain statistically indistinguishable from `EW-15 TR O2O`.
- **Consistent O2O DSR & `N_eff` (zero C2C mixing; separate from power):** All **`510/510`** unique strategies across NB05, cross-family, and mega-ensemble grids recomputed strictly on cash-flow O2O (`IR SD = 0.654`, `N_eff = 4.27 → 4`, `ρ̄ = 0.352`). Max O2O DSR (`20d XGB_Cls_Base36`): **`0.371`** (`N = 24`, 96-pool), **`0.732`** (`96`-pool `N_eff = 2.76 → 3`), **`0.402`** (`510`-O2O `N_eff = 4`), and **`<0.001`** (`0.0005`, nominal `N = 510` O2O). C2C `510`-pool (`SD = 0.725`) kept solely as supplement sensitivity. None clears `0.95`.
- **O2O statistical power (separate from DSR; ref `20d XGB_Cls_Base36 Top5Tr20`, `5.32` yrs, TE `4.59%`):** IID `5.58 pp/yr` (`18.4` yrs); **NW-HAC (`L = 20`)**: **`5.50 pp/yr` (`17.9` yrs)**; NW-auto (`L = 7`): `5.67 pp/yr` (`19.0` yrs); **MBB (`b = 20, B = 2000`)**: **`5.55 pp/yr` (`18.2` yrs)**, 95% CI `[−1.03, +6.54] pp/yr`.
- **RQ verdicts:**
  - **RQ1 (Regimes):** Not confirmed (`0/60` BH- and BY-FDR for Cochran `Q` and MBB Wald; `2020 = 82.9%` High vs `2023 = 0.0%` High).
  - **RQ2 (Horizon ranking):** Partial (C2C all-24 `W = 0.4565, p = 0.009`; ML-22 `W = 0.3866, p = 0.052`; `1d` vs `10d` `ρ = 0.046`).
  - **RQ3 (Regime routing, O2O):** Inconclusive (`post_hoc_6` max `NW t = +0.91`; `prespec_all_22_ml` loses at `10d: −0.33 pp` and `20d: −0.65 pp`).
  - **RQ4 (Leakage):** Confirmed — random 5-fold matched-OOS `ΔAUC = +0.0952` (collapses `1d` CS-IC to `0.003–0.008`); **date-grouped 5-fold CV** `ΔAUC = +0.0656, ΔIC = +0.0530`; unpurged WF mean `ΔAUC = +0.0004–+0.0005`.
  - **RQ5 (Predictive vs. trading edge):** Strongly confirmed (BY-FDR `15 → 5/24` on `1d` O2O; `−4.87%` daily O2O net; zero DSR pass on consistent O2O `510`-pool).
  - **RQ6 (SHAP & collapse):** Moderate once fixed at 150 trees (Raw `W = 0.7468–0.8385`, CS `W = 0.7244–0.8485`; fixed-tree `75 vs 35` ablation `0/8` BH-FDR).

## Repository Layout & Provenance Disclosures
- `configs/` — Frozen experiment, model, historical NSE cost YAML files, and verified Nov. 14, 2020 Muhurat `^NSEI` patch JSON
- `src/` — Core Python pipeline (`v2_comprehensive_analysis.py` now natively computes cash-flow O2O TR returns, Muhurat-patched benchmarks, O2O routing, O2O strategy audit, O2O power, and O2O cost sensitivity)
- `scripts/` — `run_final_o2o_audit.py`, `run_revision_o2o_and_stats.py` (prior v2 snapshot), `generate_8p_figures.py`, `generate_8p_tables.py`, `build_provenance_manifest.py`, `generate_paper_tables.py`
- `tests/` — Automated verification suite (`test_audit_suite.py`, **13/13 passing**) + `.github/workflows/ci.yml`
- `results/tables/` — Audited `v3_*` & synchronized `v2_*` CSV/JSON outputs + `provenance_manifest.json` (pre-revision snapshots preserved in `results/archive_pre_revision_20261226/`)
- `my_rp/ieee_paper_final/` — Strict ≤8-page IEEE manuscript (**`research_paper_final.pdf`, 7 pages**, `paper_8p.tex`), accompanying **`supplementary.pdf` (10 pages)** (`supplementary.tex`), `references.bib`, auto-generated `tables_8p/*.tex` / `tables_supp/*.tex`, vector `figures_8p/*.pdf`, and correction reports (`reports/final_v3_o2o_correction_report.md`)
- **Important disclosures:** (1) The 15-stock universe applies surviving 2025 constituents retrospectively (survivorship bias). (2) `notebooks/04` (inner-train median imputation + `rv_med_tr`) and `notebooks/06` (`scipy.stats.rankdata` tie-fair Spearman) were patched in source during this revision; **archived Kaggle prediction CSVs under `artifacts/upgraded_models/notebook-4/` and `notebook-6/` predate those patches** and were not retrained locally. (3) Track B CSVs under `artifacts/kaggle/` are legacy unpurged outputs that patched `notebooks/01–03` cannot reproduce verbatim. (4) No untouched post-2025 H2 holdout exists yet.

## License
Academic research repository. License TBD.
