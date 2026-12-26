# Phase 2: Comprehensive Project Technical Audit Report

**Project Root:** `C:\Projects\nse-horizon-regime-ml`  
**Audit Policy:** Strictly read-only. No source datasets, configs, scripts, notebooks, experiment outputs, or original template files were modified.

---

## 1. Research Objective & Dual-Track Architecture

*NSE Horizon Regime ML* evaluates daily horizon- and regime-specific equity return predictability on the National Stock Exchange (NSE) of India using two preserved tracks:
- **Track B (Legacy Provenance Baseline):** 5 models (`Naive`, `LogReg`, `RF`, `XGB`, `LSTM`) predicting raw binary direction at `h ∈ {1, 5}` (`artifacts/kaggle/`, `results/tables/final_summary_table.csv`, `regression_metrics_pooled.csv`, `cost_sensitivity.csv`).
- **Track A (Upgraded Multi-Family Audit):** 24 base models across 7 families (`Reversal2d`, `Mom20d`, 4 linear, 2 bagged trees, 10 gradient-boosted trees, 2 Keras RNNs from NB04, 4 PyTorch deep panel models from NB06) plus 6 cross-family ensembles/stacks (`Mega_TabOnly`, `Mega_NNOnly`, `Mega_BestOfEach`, `Mega_AllCore`, `OOS_ShrunkIC_Stack`, `OOS_PosRidge_Stack`) and 2 tabular reference blends (`SuperEns_TabTop`, `SuperEns_Core3`) across `h ∈ {1, 5, 10, 20}` (`artifacts/upgraded_models/`, `results/tables/v2_*.csv`).

---

## 2. Dataset, Schema & Data-Quality Audit

- **Source & Library:** Yahoo Finance via `yfinance 1.7.0` (`data/raw/download_metadata.json`, `configs/experiment.yaml`).
- **Universe (15 liquid NSE large-caps + 1 benchmark):** `RELIANCE.NS`, `TCS.NS`, `HDFCBANK.NS`, `INFY.NS`, `ICICIBANK.NS`, `HINDUNILVR.NS`, `ITC.NS`, `SBIN.NS`, `BHARTIARTL.NS`, `LT.NS`, `KOTAKBANK.NS`, `AXISBANK.NS`, `BAJFINANCE.NS`, `MARUTI.NS`, `WIPRO.NS`, plus `^NSEI`.
- **Date Range & Row Counts:** Nominal `2015-01-01` to `2025-06-30`; actual last downloaded session **`2025-06-27`**.
  - Stocks: `2,589` sessions × `15` stocks = **`38,835` rows**.
  - `^NSEI`: `2015-01-02` to `2025-06-27` = **`2,581` rows** (`8` missing dates: `2015-01-01`, `2015-04-15`, `2016-01-01`, `2016-08-12`, `2018-01-01`, `2019-01-01`, `2019-10-27`, `2020-11-14`; handled by forward-fill + single-session `bfill()` on `2015-01-01` in `src/target_engineering.py:126`).
  - Combined raw rows: **`41,416`**.
- **Anomalies Discovered:**
  - Duplicate dates: `0`; raw NaN price cells: `0`.
  - **Zero-volume stale bars (`15` stock-days):** `MARUTI.NS` on `2015-08-12`, and **14 stocks (all except `ITC.NS`) on `2025-03-18`**.
  - **Propagated OOS NaN feature cells:** **`910` cells** across `280` stock-days spanning `20` sessions (`2025-03-18` to `2025-04-17`) in 8 columns (`relative_volume_20`: 280, `cs_rank_relative_volume_20`: 280, `relative_volume_10`: 140, `volume_trend_5d`: 84, `relative_volume_5`: 70, `volume_change_1d`: 28, `close_loc_value`: 14, `cs_rank_close_loc_value`: 14).
  - **Sensitivity (`v2_stale_bar_sensitivity.csv`):** Excluding all 20 affected sessions yields max `|ΔIC| = 0.00501` (`Ridge_CS` at 10d) with zero change in BH-FDR conclusions.

---

## 3. Feature Engineering, Target Formulation & Leakage Checks

- **Adjusted Basis:** OHLC prices scaled by `Adj Close / Close` prior to feature computation.
- **75 Causal Features (`data/processed/feature_list.txt`):** Returns/trend/oscillators (23), volatility/range (7), volume/microstructure/calendar (16 incl. `dow_sin`, `dow_cos`), `^NSEI` context + `beta_60d`/residuals (15), daily cross-sectional ranks (10) & z-scores (4 incl. `cs_z_amihud_20d`). Automated `assert` forbids `fwd_` prefixes.
- **Config Naming Quirk:** The legacy `base36` subset actually contains **35 features** (integer `day_of_week` replaced by `dow_sin`/`dow_cos`).
- **Linear Target-Leakage Sanity Check:** Max `|corr(feat, fwd_return_h)|` is `dist_52w_high`: `−0.02647` (1d), `−0.05584` (5d), `−0.07892` (10d), `−0.11778` (20d).
- **Target Panel Stats (Full 2015–2025 H1):**
  - `1d` (`n=38,820`): 51.05% up, mean +7.35 bps, raw SD 177.10 bps, CS SD 141.34 bps.
  - `5d` (`n=38,760`): 53.78% up, mean +36.46 bps, raw SD 390.03 bps, CS SD 310.97 bps.
  - `10d` (`n=38,685`): 55.53% up, mean +72.39 bps, raw SD 544.70 bps, CS SD 430.84 bps.
  - `20d` (`n=38,535`): 57.73% up, mean +142.54 bps, raw SD 766.34 bps, CS SD 602.73 bps.
- **Purged & Embargoed Walk-Forward Splits (`data/processed/validation_split_summary.csv`):** 6 expanding splits (`split_1` 2020 to `split_6_final` 2025 H1). Purge = `h+1` trading days; Embargo = `5` trading days; `min_gap_by_horizon`: `1d=7, 5d=11, 10d=16, 20d=26`. **`24/24` audits PASS**. Chronological purged inner val = `15%` (`≥60` days). Exact OOS key alignment across NB04, NB05, NB06: **`81,060` keys** each (`20,385 + 20,325 + 20,250 + 20,100`).

---

## 4. Models, Hyperparameters & Implementation Asymmetries

- **Track B (`configs/models.yaml`, single seed 42):** `LogReg(C=0.1)`, `RF(300, max_depth=6, min_samples_leaf=50)`, `XGB(400, max_depth=4, lr=0.05, ES=30)`, `LSTM`, `Naive(most_frequent)`.
- **NB04 Sequence Models (Keras/TensorFlow, 3 seeds `[42,101,202]`):** `LSTM_Huber_CS`, `GRU_Huber_CS` (`SEQ_LEN=20`, `RNN(48)→RNN(24)`, `Adam(5e-4, clipnorm=1)`, `Huber(δ=1.0)`). **Asymmetry:** uses legacy **zero imputation** `clean(X)` prior to `StandardScaler`.
- **NB05 Tabular Models (`src/train_upgraded_models.py`):** Median imputer + `StandardScaler` fit strictly on `inner_tr`. Includes `Reversal2d`, `Mom20d`, `LogReg_{Raw,CS}`, `Ridge_CS`, `RF_Raw`, `XGB_Cls_{Raw,CS,Base36}`, `XGB_{Huber,Rank}_CS`, `LGBM_{Cls,Huber}_CS`.
- **NB06 Deep Panel & CatBoost (PyTorch + CatBoost, 5 seeds `[42,101,202,303,404]`):** Median imputer + `StandardScaler` on `inner_tr`. `BATCH_DATES=64`, `MAX_EPOCHS=35`, `PATIENCE=8`, `LR=3e-4`, `WEIGHT_DECAY=2e-2`, `DROPOUT=0.35`, `INPUT_NOISE=0.08`, `CLIP_Z=5.0`. `ANN_ResMLP_CS` / `ANN_RankMLP_CS` (`13,633` params), `TCN_CS` (`48` ch), `CS_Transformer` (`GRU(d=48)` + skip + `2×MHA(4 heads)` + peer-demeaned head). Optimizes `hybrid_cs_ranking_loss` (`0.55×(-IC) + 0.30×Huber(1.0) + 0.15×ListNet`).
- **Fixed-150 Controls:**
  - `src/ablation_xgb_fixed.py`: `n_estimators=150, max_depth=3, lr=0.03, subsample=0.75, colsample=0.7, mcw=80, reg_alpha=0.5, reg_lambda=5.0`, seeds `[42,101,202]`, no early stopping.
  - `src/shap_explainability.py`: `n_estimators=150, max_depth=3, lr=0.03, subsample=0.8, colsample=0.8, mcw=80, reg_alpha=0.1, reg_lambda=5.0`, seed `42`, no early stopping.
- **Cost Schedule (`configs/costs.yaml`, Post-Audit):** Two-sided STT `10+10 bps`, stamp duty `1.50 bps`, exchange `0.297×2`, SEBI+IPFT `0.02×2`, GST `0.057×2` → `22.25 bps → 23 bps` statutory RT + `5 bps` slippage = **`28 bps` base case**. Omits flat DP charge (`INR 15.93`/scrip/day sold).

---

## 5. Independently Identified Project Limitations

1. **Survivorship bias:** Universe consists of 15 large-caps surviving as of 2025 (indirectly visible in `EW-15 PR` vs `^NSEI PR` gap = `+2.03 pp/yr`).
2. **Third-party data defect:** Yahoo Finance stale bar on `2025-03-18` (14 stocks; 910 NaN cells over 20 sessions; max `|ΔIC|=0.00501`).
3. **Narrow cross-section & tie frequency:** Only 15 stocks (1/15 Spearman resolution); tree models exhibit 38.5%–85.3% tied days (`20d XGB_Cls_Base36`: 41.0% tied days, `−1.15 pp` tie-first CAGR drop).
4. **Low statistical power:** 5.39 OOS years (`5.32` at 20d) gives `MDE = 5.40 pp/yr` (80% power, α=0.05), requiring `17.2` OOS years for `3.0 pp/yr` alpha.
5. **Early-stopping collapse:** Archived `XGB_Cls_Raw` collapses on `379/1355` (5d), `345/1350` (10d), and `413/1340` (20d) days; fixed-150 ablation was run for XGBoost only (not LightGBM/CatBoost).
6. **Implementation asymmetries:** NB04 zero imputation vs NB05/NB06 median imputation; Track B single seed and 15/75 trailing NaNs coded as `0.0` in CSV; `base36` holds 35 features.
7. **Market-structure omissions:** Omitted INR 15.93 DP fee; L/S proxy (10 bps futures) omits roll/margin/SLB borrow costs; no fundamental, order-book, options, or timestamped news inputs.
8. **External validity:** Conclusions cover daily liquid NSE large-caps (2020–2025 H1) only.
