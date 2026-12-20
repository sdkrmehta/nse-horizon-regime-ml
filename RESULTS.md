# Results & Insights Log (Authoritative Audited Edition)

> **Status**: Post-Audit Authoritative Summary (updated `2026-12-20`)  
> **Historical Archive**: Superseded pre-audit Phases 1–14 (legacy `20/25/13 bps` sell-side-only STT costs, unpurged 5d stubs, phantom `2025-06-27` day, `method="first"` tie-breaking, unit-mismatched return proxies, early-stopped 36-feat SHAP, old `NB05_kaggle` predictions, and rounded RQ4 counts) are preserved verbatim in [reports/legacy_results_archive.md](reports/legacy_results_archive.md).  
> **Auto-Generated Monograph**: [reports/final_research_report.md](reports/final_research_report.md) and standalone [NSE_Stock_Prediction_Research_Report.html](NSE_Stock_Prediction_Research_Report.html) (16 embedded 300-DPI figures).  
> **Market**: National Stock Exchange of India (NSE) | **Universe**: 15 Top Large Caps + Nifty 50 (`^NSEI`) | **Period**: `2015-01-01` → `2025-06-27` (OOS `2020-01-01` → `2025-06-26`)

---

## 1. Data Audit & Cost Basis

### Data Provenance & Anomalies (`data/processed/features_targets.csv`, `v2_audit_summary.json`)
- **Shape**: `41,416 × 114` (`38,835` stock rows across 15 NSE large-caps + `2,581` `^NSEI` rows; `2,589` trading dates).
- **Known anomalies**:
  - `8` trading dates absent from `^NSEI`; Yahoo `^NSEI` `max |Close − Adj Close| = 0.0000` (price-return index, ex-dividends).
  - `15` zero-volume stock rows: `MARUTI.NS` (`2015-08-12`) + Yahoo Finance stale-bar glitch on `2025-03-18` affecting 14/15 tickers (all except `ITC.NS`).
  - That stale bar generates all `910` OOS NaN feature cells (`280` rows across `20` trading dates: `2025-03-18` to `2025-04-17`). Excluding those `20` dates shifts pooled CS-IC by at most **`0.00501`** (`10d Ridge_CS`; [v2_stale_bar_sensitivity.csv](results/tables/v2_stale_bar_sensitivity.csv)).
- **3-Way Exact Key Alignment (Track A)**: `NB04 = NB05_local = NB06 = 81,060 / 81,060` `(Date, Ticker, horizon)` keys, `0` NaN/Inf/duplicates.
- **Validation Audits**: `24/24` PASSED (`h + 1` unique-date purge + `5`-day embargo; `min gap_trading_days = {1d: 7, 5d: 11, 10d: 16, 20d: 26}`).
- **Row-Count Reconciliation (`split_6_final`) & Regime Bias**: [reports/market_regime_report.md](reports/market_regime_report.md) counts `1,830` raw rows (`122` dates through `2025-06-27`), whereas evaluation tables drop `2025-06-27` (`fwd_return_1d = NaN`), leaving `1,815` rows (`121` dates through `2025-06-26`). Pooled cross-stock `realized_vol` thresholds systematically label high-beta names `High`-vol (`BAJFINANCE.NS 56.7%` vs `HINDUNILVR.NS 17.4%` in `2020–2024` under `split_1` thresholds); Track A uses date-level `mkt_vol_20d -> mkt_regime`.
- **Constituent Dispersion (`2020–2025 H1`)**: Highest PR `BHARTIARTL.NS +32.34%` vs lowest PR `HINDUNILVR.NS +3.08%`; largest dividend gap `ITC.NS +5.50 pp` (`TR 17.40%` vs `PR 11.90%`).

### Verified NSE Equity Delivery Cost Basis ([configs/costs.yaml](configs/costs.yaml))
- **Statutory RT (`22.2481 bps` → conservative `23 bps`)**: STT `0.10%` on **both** buy and sell legs (`20.0 bps`), stamp duty `0.015%` buy (`1.50 bps`), NSE exchange `0.00297%` per leg (Oct 2024 true-to-label, applied retroactively to `2020–2024`), SEBI `0.0001%` per leg, IPFT `0.0001%` per leg, `18%` GST on taxable fees. Zerodha CDSL DP charge (`INR 13.50 + 18% GST = INR 15.93`/scrip/sell-day) noted as small-account drag.
- **Primary effective RT**: `23 bps` statutory + `5 bps` slippage = **`28 bps` RT** (`rf = 6.0%` p.a. flat proxy, not historical RBI T-bill curve; sensitivity `0–50 bps`; futures-proxy L/S `10 bps` RT).
- **Turnover convention**: Standard **one-way turnover** (`0.5 × Σ|w_t − w_{t−1}|`; two-way gross notional = `2×`).

---

## 2. Track B — Unpurged Legacy 44-Feature Baseline Re-Evaluated (`28 bps` RT)

> Legacy `artifacts/kaggle/` predictions used **zero purge and zero embargo** (`split_1` `train_rows = 18,435` for both `1d` and `5d`); current patched `notebooks/01–03` cannot reproduce them verbatim. Re-evaluated locally after dropping incomplete `<5`-day trailing windows and missing-return dates (e.g., phantom `2025-06-27` zero-return row), with `prev_weights = 0` reset at each split boundary. Sample-weighted pooled calibration is saved in [regression_metrics_pooled.csv](results/tables/regression_metrics_pooled.csv). Note: `Naive` emits hard `0/1` predictions, creating `1e-15` clipping artifacts in `LogLoss` (~16–17).

| Horizon | Model | Accuracy | ROC-AUC | Gross (0 bps) | Net (23 bps) | **Net (28 bps)** | `Net Sh0` | `Net Sh6` | `Gross DD (avg)` | `Net DD (avg)` | **`Net DD (cont)`** | Brier | LogLoss | Brier Skill | 10-bin ECE |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1d** | **Naive** | 0.5132 | 0.5000 | 18.49% | 18.32% | **18.29%** | 1.18 | 0.78 | −14.25% | −14.25% | **−37.60%** | 0.4861 | 16.7890 | −0.9461 | 0.4861 |
| 1d | LogReg | 0.4993 | 0.5060 | 13.85% | −9.66% | **−14.08%** | −0.75 | −1.09 | −15.32% | −21.98% | **−60.52%** | 0.2507 | 0.6945 | −0.0037 | 0.0219 |
| 1d | RF | 0.5077 | 0.5138 | 24.57% | −3.62% | **−8.84%** | −0.48 | −0.83 | −16.43% | −22.99% | **−51.93%** | 0.2502 | 0.6935 | −0.0016 | 0.0190 |
| 1d | XGB | 0.5125 | 0.5174 | 26.38% | −1.39% | **−6.56%** | −0.38 | −0.76 | −14.87% | −20.20% | **−41.21%** | 0.2522 | 0.6978 | −0.0098 | 0.0381 |
| 1d | LSTM | 0.5052 | 0.5019 | 15.83% | 10.74% | **9.67%** | 0.69 | 0.32 | −16.25% | −17.20% | **−39.84%** | 0.2503 | 0.6937 | −0.0020 | 0.0176 |
| **5d** | **Naive** | 0.5358 | 0.5000 | 17.57% | 17.41% | **17.38%** | 1.15 | 0.75 | −11.43% | −11.43% | **−28.39%** | 0.4606 | 15.9080 | −0.8546 | 0.4606 |
| 5d | LogReg | 0.4929 | 0.4955 | 8.01% | 2.34% | **1.16%** | 0.21 | −0.16 | −13.94% | −15.24% | **−39.61%** | 0.2517 | 0.6967 | −0.0138 | 0.0527 |
| 5d | RF | 0.5044 | 0.5118 | 11.96% | 5.73% | **4.42%** | 0.50 | 0.13 | −14.84% | −16.02% | **−37.04%** | 0.2508 | 0.6948 | −0.0101 | 0.0501 |
| 5d | XGB | 0.5192 | 0.5176 | 17.71% | 12.97% | **11.97%** | 0.86 | 0.49 | −13.80% | −14.87% | **−38.69%** | 0.2543 | 0.7027 | −0.0242 | 0.0596 |
| 5d | LSTM | 0.5250 | 0.4892 | 17.97% | 16.16% | **15.77%** | 1.04 | 0.64 | −11.26% | −11.64% | **−29.10%** | 0.2506 | 0.6944 | −0.0091 | 0.0251 |

- Mean `BuyAndHold` CAGR across 6 splits: **`18.49%`** ([backtest_results.csv](results/tables/backtest_results.csv), [cost_sensitivity.csv](results/tables/cost_sensitivity.csv)).
- Accuracy ranking stability across 6 splits: `1d W = 0.2778 (p = 0.1546)`, `5d W = 0.3444 (p = 0.0823)`.
- Date-level modal regime routing (`28 bps`, splits 2–6): mean **`5.14%`** (`+14.49 pp` vs global XGB `−9.36%`, `−12.50 pp` vs global Naive `17.64%`). *(Caveat: `regime_conditional.csv` excludes `LSTM` and picks per-regime winners by validation accuracy rather than net Sharpe/CAGR.)*

---

## 3. Reproducible Feature Importance (75 Features, Fixed-150 SHAP, Tie-Corrected `W`)

Computed via `TreeExplainer` on `feature_list.txt` (75 features) with train-median imputation, `h + 1 + 5` purge/embargo, `configs/models.yaml -> fixed_xgb_shap` (`n_estimators = 150, max_depth = 3, lr = 0.03, subsample = 0.8, colsample_bytree = 0.8, reg_alpha = 0.1, reg_lambda = 5.0, min_child_weight = 80`), **exact tie-corrected average-rank Kendall's `W`**, and **row-count (`n`)-weighted cross-regime Spearman correlations** ([explainability_summary.json](results/tables/explainability_summary.json)).

### A. Raw Direction Target (`fwd_label_{h}d`)
- **Top 5 (`1d`)**: `mkt_return_1d` (`0.0400`), `close_loc_value` (`0.0290`), `mkt_sma_20_50_ratio` (`0.0245`), `cs_z_return_2d` (`0.0237`), `overnight_gap_1d` (`0.0162`).
- **Top 5 (`5d`)**: `mkt_sma_20_50_ratio` (`0.0694`), `mkt_vol_20d` (`0.0628`), `mkt_return_5d` (`0.0581`), `mkt_return_20d` (`0.0317`), `mkt_price_sma_ratio_50` (`0.0257`) — market-drift features dominate raw direction.
- **Cross-split stability (Fixed-150, tie-corr `W`)**: `1d W = 0.7468 (r = 0.6961)`, `5d W = 0.7573 (r = 0.7088)`, `10d W = 0.8033`, `20d W = 0.8385`.
- **Early-stopped diagnostic (collapsed, tie-corr `W`)**: `1d W = 0.5147 (r = 0.4109)`, `5d W = 0.5697 (r = 0.4864)`, `10d W = 0.6245`, `20d W = 0.5840`; max 5d split mass dropped from `34.9%` (ES) → `21.9%` (Fixed-150).
- **Cross-regime Spearman `r` (`n`-weighted)**: `1d` `0.8624–0.9463` (`High_vs_Low = 0.8624`), `5d` `0.9182–0.9806` (`High_vs_Low = 0.9182`).

### B. Cross-Sectional Excess Target (`fwd_cs_label_{h}d`)
- **Top 5 (`1d`)**: `close_loc_value` (`0.0251`), `cs_rank_return_2d` (`0.0196`), `intraday_ret_5d_mean` (`0.0126`), `volatility_10d` (`0.0117`), `cs_z_return_2d` (`0.0111`).
- **Top 5 (`5d`)**: `cs_z_amihud_20d` (`0.0346`), `volatility_20d` (`0.0275`), `cs_rank_rsi_14` (`0.0273`), `vol_ratio_vs_mkt_20d` (`0.0211`), `cs_rank_close_loc_value` (`0.0207`) — pure stock-selection/liquidity/microstructure features replace `mkt_*`.
- **Cross-split stability (CS-excess Fixed-150, tie-corr `W`)**: `1d W = 0.7244 (r = 0.6693)`, `5d W = 0.8253 (r = 0.7903)`, `10d W = 0.8199`, `20d W = 0.8485`.
- **Cross-regime Spearman `r` (`n`-weighted)**: `1d` `0.7997–0.9326` (`High_vs_Low = 0.7997`), `5d` `0.9183–0.9723` (`High_vs_Low = 0.9183`).

---

## 4. Track A (v2) — Cross-Sectional IC, Collapse Diagnostics & Fixed-Tree Ablation

- **Multiple Testing (`24` base models × `4` horizons = `96` NW-HAC tests, [v2_ic_stats_hac_fdr.csv](results/tables/v2_ic_stats_hac_fdr.csv))**:
  - `nw_p < 0.05`: **`34/96`**
  - **BH-FDR `q < 0.05`**: **`20/96`** (`1d: 18`, `10d: 1`, `20d: 1`)
  - **BH-FDR `q < 0.05` (zero-filled constant days)**: **`20/96`** (`1d: 18`, `10d: 1`, `20d: 1`)
  - Bonferroni `p < 0.05/96`: **`10/96`**
- **Top `1d` models**: `ElasticNet_CS = +0.0346 (NW t = +4.01, q = 1.16e-3)`, `LogReg_CS = +0.0339 (+4.25)`, `RF_Raw = +0.0328 (+4.16, beats Reversal2d by +0.0145, p = 0.0151)`, `CatBoost_Rank_CS = +0.0327 (+4.17)`, `LGBM_Cls_CS = +0.0321 (+4.01)`; `XGB_Rank_CS = +0.0272 (+3.41)`.
- **Controlled Neural A/B (`ANN_RankMLP_CS` vs `ANN_ResMLP_CS`, identical `13,633`-param backbone)**: `IC+ListNet` beats Huber significantly only at `5d` (`+0.0103, p = 0.0273`).
- **Early-Stop Collapse Diagnostics ([v2_collapse_diagnostics.csv](results/tables/v2_collapse_diagnostics.csv))**: `XGB_Cls_Raw` emitted constant cross-sections on `379/1,355` (`5d`), `345/1,350` (`10d`), and `413/1,340` (`20d`) days; `XGB_Cls_Base36` (35 features, legacy key) had `2/1,359` (`1d`), `8/1,355` (`5d`), `51/1,350` (`10d`), and `8/1,340` (`20d`) constant days, passing FDR at `10d` (`+0.0390, q = 0.0259`) and `20d` (`+0.0592, q = 0.0098`).
- **Collapse-Free Fixed-Tree XGB Feature Ablation (`75 vs 35`, 3 seeds `[42, 101, 202]`, `configs/models.yaml -> fixed_xgb_ablation`: `subsample=0.75, colsample_bytree=0.7, reg_alpha=0.5, reg_lambda=5.0`, [v2_xgb_feature_ablation_fixed.csv](results/tables/v2_xgb_feature_ablation_fixed.csv))**:

| Horizon | Target | Days | Base35 IC (`seed sd`) | Full75 IC (`seed sd`) | `Δ(75 − 35)` | `NW t` | `NW p` | `BH q_8` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1d** | **RawDir** | 1,359 | +0.0297 (`0.0020`) | +0.0323 (`0.0018`) | +0.0026 | +0.40 | 0.6917 | 0.9168 |
| **1d** | **CSDir** | 1,359 | +0.0262 (`0.0034`) | +0.0366 (`0.0021`) | +0.0103 | +1.98 | 0.0479 | **0.3832** |
| 5d | RawDir | 1,355 | +0.0078 (`0.0041`) | +0.0203 (`0.0016`) | +0.0124 | +1.06 | 0.2881 | 0.7944 |
| 5d | CSDir | 1,355 | +0.0218 (`0.0042`) | +0.0313 (`0.0014`) | +0.0095 | +1.04 | 0.2979 | 0.7944 |
| 10d | RawDir | 1,350 | +0.0265 (`0.0027`) | +0.0319 (`0.0056`) | +0.0054 | +0.31 | 0.7558 | 0.9168 |
| 10d | CSDir | 1,350 | +0.0155 (`0.0033`) | +0.0190 (`0.0010`) | +0.0034 | +0.25 | 0.8022 | 0.9168 |
| 20d | RawDir | 1,340 | +0.0490 (`0.0011`) | +0.0476 (`0.0064`) | −0.0013 | −0.06 | 0.9547 | 0.9547 |
| 20d | CSDir | 1,340 | +0.0313 (`0.0022`) | +0.0208 (`0.0003`) | −0.0105 | −0.52 | 0.6062 | 0.9168 |

> Eliminating early-stopping collapse yields **0 constant days** everywhere, but **`0/8` tests survive BH-FDR `q < 0.05`**. The `1d CSDir` difference (`Δ = +0.0103, NW t = +1.98, p = 0.0479`, **`BH q_8 = 0.3832`**) is **nominal/exploratory only**. *(4-decimal table values match Python round-half-to-even formatting of exact 5-decimal CSV values `0.02625, 0.01245, 0.00345, 0.04765`.)*

---

## 5. Track A (v2) — Post-Cost Trading Audit, Benchmarks & Multi-Pool DSR (`28 bps` RT)

- **PR vs TR Benchmark Decomposition (`2020-01-01` → `2025-06-26`, `n = 1,359` = `5.39` yrs)**:
  - `^NSEI PR` (ex-dividends): **`14.79%`** (`Sh0 = 0.83, Sh6 = 0.51, DD = −38.44%`)
  - `EW-15 PR` (`Close`, ex-dividends): **`16.83%`** (`Sh0 = 0.91, Sh6 = 0.60, DD = −37.64%`; `+2.03 pp/yr` price/EW/survivorship)
  - `EW-15 TR` (`Adj Close`, incl. dividends): **`18.29%`** (`Sh0 = 0.97, Sh6 = 0.66, DD = −37.60%`; `+1.46 pp/yr` dividends; total `+3.49 pp/yr`)
  - `EW-15 + VolTg6` (TR, `0 bps`, `6%` cash): **`17.09%`** (`Sh0 = 1.16, Sh6 = 0.75, DD = −23.40%`)
- **Power Analysis (`v2_power_analysis.json`)**: ref `20d_XGB_Cls_Base36_Top5Tr20` (`n = 1,340` days = `5.32` yrs vs `1d` OOS `1,359` days = `5.39` yrs), `TE = 4.44%`, `SE(α) = 1.93 pp/yr`, 80%-power MDE = **`5.40 pp/yr`** (`17.2` yrs for `3 pp/yr` alpha).
- **Execution Checks**: `max |O2O − C2C| = 0.22 pp`; `dynamic_add_pp = +0.01` to `+6.74 pp`; `CoreTilt_Tr20` 1-way turnover `1.90–2.90×/yr` (median `2.70×/yr`).
- **Dynamic Multi-Pool DSR (`28 bps` RT, tie-fair, one-way turnover)**:
  - Full NB05 grid (`n = 294`, `std = 0.849`, `E[max IR|24] = 1.681`, `E[max IR|294] = 2.453`): **`DSR ≤ 0.007`** (`N=24`), **`≤ 0.000`** (`N=124` and `N=294`).
  - Full 3-grid search space (`510` unique `(h, model, rule)` at `28 bps / 0% cash`; `1,896` total `(h, model, rule, rt_bps, cash_pct)` rows): **`DSR ≤ 0.000`** (`N=510`).
  - Tie-fair NB05 `Top5Tr20` subset (`n = 56`, unrounded `std = 0.429`): **`DSR ≤ 0.296`** (`N=24`), `0.192` (`N=56`), `0.124` (`N=124`).
  - Unified `24×4` NB04+05+06 `Top5Tr20` pool (`n = 96`, `std = 0.369`): **`DSR ≤ 0.398`** (`N=24`), `0.237` (`N=96`).
  - **Scale-consistent NW-HAC `Top5Tr20` (`N=24`, NW-adjusted pool `std = 0.459`)**: **`DSR ≤ 0.231`** *(legacy mixed-scale `dsr_t20_nw_N24 ≤ 0.273` retained in CSV only)*.

| Strategy (`28 bps` RT, tie-fair, one-way) | Net CAGR | `Sh0` | `Sh6` | Max DD | 1-Way/yr | `α` vs EW (`NW t`) | Style `α` (`t`) | `DSR_full(24)` | `DSR_T20(24)` | `DSR_T20_NWc(24)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `10d LSTM_Huber_CS Top5Tr20` | **21.15%** | 1.07 | 0.77 | −36.81% | 8.1× | +2.73% (+1.14) | +2.37% (+1.02) | 0.003 | 0.191 | 0.169 |
| `20d XGB_Cls_Base36†(8) Top5Tr20` | **21.16%** | 1.10 | 0.79 | −37.12% | 8.1× | +2.74% (+1.36) | +1.94% (+1.03) | 0.007 | 0.296 | 0.231 |
| `5d XGB_Rank_CS Top5Tr20` | 19.99% | 1.03 | 0.72 | −37.13% | 7.9× | +1.86% (+1.05) | +1.66% (+1.04) | 0.002 | 0.168 | 0.145 |
| `5d SuperEns_Core3 Top5Tr20` | 19.64% | 1.01 | 0.71 | −37.56% | 8.0× | +1.57% (+0.82) | +1.04% (+0.63) | 0.001 | 0.107 | 0.099 |
| `10d RF_Raw Top5Tr20` | 17.22% | 0.91 | 0.60 | −40.75% | 7.7× | −0.58% (−0.25) | −1.08% (−0.52) | 0.000 | 0.013 | 0.009 |
| `10d LSTM_Huber_CS VolTg6` (6% cash) | 19.90% | 1.29 | 0.89 | −22.50% | 8.1× | +2.69% (+1.29) | +3.68% (+1.34) | 0.004 | 0.234 | 0.207 |
| `1d XGB_Rank_CS Top5Tr20` | 15.06% | 0.83 | 0.52 | −39.00% | 8.3× | −2.77% (−2.08) | −3.47% (−3.22) | 0.000 | 0.000 | 0.000 |
| `1d Ensemble_CS EW_Pos` *(daily)* | **−4.31%** | −0.11 | −0.39 | −44.45% | 86.1× | −20.87% (−7.91) | — | — | — | — |

---

## 6. Regime, Horizon & 6-Protocol RQ4 Leakage Ablation

- **Regime Heterogeneity ([v2_regime_analysis.csv](results/tables/v2_regime_analysis.csv))**:
  - **Cochran `Q` (naive)**: `2/60` pass `p < 0.05`, **`0/60` survive BH-FDR `q < 0.05` (`min q = 0.7130`)**.
  - **Moving-Block Bootstrap joint Wald** (`B = 1,000`, `block_len = max(h + 2, 10)`): `3/60` pass `p < 0.05`, **`0/60` survive BH-FDR `q < 0.05` (`min q = 0.7200`)**.
  - Severe year confounding (`2020 = 82.9%` High vol, `2023 = 72.2%` Low vol / `0.0%` High vol); max non-contiguous gaps: Low `32`, Med `47`, High `16`.
- **v2 Causal Regime-Conditional Routing (`28 bps`, splits 2–6, [v2_regime_conditional_routing.csv](results/tables/v2_regime_conditional_routing.csv))**:
  - **`post_hoc_6`** (6 family winners): beats global `RF_Raw` by `+0.33` to `+1.63 pp`, max `NW t = +1.03` vs `EW-15 (TR)`.
  - **`prespec_all_22_ml`** (pre-specified all 22 ML models, excl. `Reversal2d`/`Mom20d`): `+1.31 pp` (`1d`, `NW t = −1.32` vs EW), `+1.11 pp` (`5d`, `NW t = +0.89`), **`−0.21 pp` (`10d`, `NW t = −0.17`)**, **`−0.76 pp` (`20d`, `NW t = −0.44`)** — removing ex-post pool selection eliminates gains at longer horizons.
- **Horizon Ranking Concordance ([v2_horizon_ranking.csv](results/tables/v2_horizon_ranking.csv), unrounded ICs)**:
  - All 24 models: **`W = 0.4565 (χ² = 42.00, p = 0.0091)`** (`1d vs 10d ρ = +0.046`, `5d vs 20d ρ = +0.404`).
  - Excl. collapsed `XGB_Cls_Base36 & Raw` (`n = 22`): `W = 0.4787 (p = 0.0070)`.
  - **ML-only** (excl. `Reversal2d & Mom20d`, `n = 22`): **`W = 0.3866 (p = 0.0523)`** (borderline non-significant).
- **6-Protocol Decoupled RQ4 Leakage Ablation ([rq4_leakage_ablation.csv](results/tables/rq4_leakage_ablation.csv), [rq4_boundary_effect.csv](results/tables/rq4_boundary_effect.csv), [rq4_summary.json](results/tables/rq4_summary.json), exact unrounded stats across all 12 `(horizon, model)` pairs)**:
  - `Random_5Fold_CV − Clean` (`2015–2025`): AUC mean **`+0.0716`** (`[+0.0129, +0.1374]`), IC mean **`+0.0412`** (`[+0.0010, +0.0886]`).
  - `Random_5Fold_Matched_OOS − Clean` (`2020–2025 H1`, removes date-range confound): AUC mean **`+0.0952`** (`[+0.0127, +0.1817]`), IC mean **`+0.0425`** (`[−0.0308, +0.1189]`). On `1d`, cross-sectional IC collapses to **`0.0033–0.0076`** vs clean **`0.0298–0.0341`** because same-date cross-stock `mkt_*` leakage memorizes aggregate market drift while corrupting relative stock ranking.
  - `Date_GroupKFold_OOS − Clean` (shuffled date-grouped 5-fold CV on `2020–2025 H1`, blocking same-date cross-stock `mkt_*` leakage): AUC mean **`+0.0656`** (`[−0.0060, +0.1611]`), IC mean **`+0.0530`** (`[−0.0277, +0.1507]`).
  - `Unpurged_WF_ScalerLeak − Clean`: AUC mean **`+0.0004`** (median `+0.0003`, **`6/12` neg**, `[−0.0073, +0.0094]`), IC mean `+0.0010` (`4/12` neg).
  - `Unpurged_WF_CleanScaler − Clean` (pure purge/embargo): AUC mean **`+0.0005`** (median `−0.0001`, **`7/12` neg**, `[−0.0042, +0.0079]`), IC mean `−0.0002` (`4/12` neg).
  - **Boundary-vs-Interior (`rq4_boundary_effect.csv`)**: Unpurged leakage concentrates in the first `h` leaked boundary sessions (`boundary_first_h`) at `5d` (`+0.0239` to `+0.0518` AUC) and `20d` (`+0.0138` to `+0.0179` AUC) while remaining near zero on `interior_rest` (`−0.0074` to `+0.0046` AUC).

---

## 7. Authoritative Research Question & Hypothesis Verdicts

| RQ / H | Verdict | Key Verified Evidence |
| :--- | :---: | :--- |
| **RQ1 / H1**: Performance across regimes | **Not Confirmed (Weak / Confounded)** | Cochran `Q`: `2/60 p<0.05` (**`0/60 q<0.05`**); MBB joint Wald: `3/60 p<0.05` (**`0/60 q<0.05`**); `2020 = 82.9%` High, `2023 = 72.2%` Low |
| **RQ2 / H2**: Ranking across horizons | **Partially Confirmed** | All 24 `W = 0.4565 (p = 0.0091)`; ML-only 22 `W = 0.3866 (p = 0.0523)`; `1d vs 10d ρ = +0.046` |
| **RQ3 / H3**: Regime-conditional routing | **Mixed / Inconclusive** | `post_hoc_6` `+0.33` to `+1.63 pp` vs global RF (max `NW t = +1.03`); `prespec_all_22_ml` loses at `10d`/`20d` (max `NW t = +0.89`) |
| **RQ4 / H5**: Leakage control impact | **Confirmed (Random CV Severe; Boundary Modest)** | Full Random CV `+0.0129`–`+0.1374` AUC (matched-OOS `+0.0127`–`+0.1817`, `1d` CS-IC `0.0033–0.0076`); `Date_GroupKFold_OOS` `+0.0656` AUC / `+0.0530` IC; pure purge avg `+0.0005` (`7/12` neg; concentrated in `boundary_first_h`) |
| **RQ5 / H4**: Predictive vs trading edge | **Strongly Confirmed** | `1d`: `18/24` FDR ICs yet `1d Ensemble_CS EW_Pos = −4.31%` (`86.1×/yr`), `1d XGB_Rank_CS Top5Tr20 = 15.06%`; zero strategy passes DSR (`≤ 0.231` NW-cons, `≤ 0.000` all-grid) |
| **RQ6**: Feature importance stability | **Moderately Confirmed (Fixed Trees)** | Tie-corr Fixed-150 SHAP (`n`-weighted regime): Raw-dir `1d W = 0.7468`, `5d W = 0.7573`; CS-excess `1d W = 0.7244`, `5d W = 0.8253` |

---

## 8. Disclosures & Remaining External Requirements

- **Disclosures**:
  - Oct-2024 statutory delivery rates (`23 bps` RT) are applied retroactively to `2020–2024`, and `rf = 6.0%` p.a. is a constant proxy (not historical RBI T-bill yields).
  - OHLCV/corporate actions derive solely from Yahoo Finance without official NSE bhavcopy cross-checking (beyond detecting the `2025-03-18` stale-bar glitch).
  - Track A compares model families trained across three distinct notebooks (`NB04`, `NB05`, `NB06`) — architectural comparisons are not strictly single-pipeline ablations.
  - Post-audit (`2026-12-20`), `notebooks/04_upgraded_lstm_gru_kaggle.ipynb` (`inner_tr` median imputation + `rv_med_tr` fallback), `notebooks/05_upgraded_tabular_kaggle.ipynb` (`35`-feature wording), and `notebooks/06_ann_deep_ensemble_kaggle.ipynb` (`scipy.stats.rankdata` Spearman fix) were patched; **saved CSVs under `artifacts/upgraded_models/notebook-4/` and `notebook-6/` predate those patches** and were not retrained locally (`tensorflow` & `catboost` unavailable).
  - Kaggle's exported `artifacts/upgraded_models/notebook-6/__notebook_source__.ipynb` is plain Python text (non-JSON), left untouched as read-only provenance; final tables recompute everything tie-fairly from `predictions_all_splits.csv`.
  - Saved Track B CSVs under `artifacts/kaggle/` used zero purge/embargo and cannot be reproduced verbatim by patched `notebooks/01–03`.
  - No untouched post-2025 H2 holdout or standalone LaTeX/DOCX manuscript (`paper/`) currently exists in the repository.
- **External work needed before peer-reviewed journal submission**: Point-in-time Nifty 100/200 (incl. delisted constituents) + official Nifty 50 TRI, official NSE bhavcopy & historical fee/T-bill series, IIMA 4-factor series, orthogonal non-OHLCV feeds (`^INDIAVIX`, delivery %, FII/DII, sectors, global/FX cues), unified-framework neural/CatBoost retraining (incl. patched `NB04`/`NB06` on GPU), untouched post-2025 H2 holdout, DP/tax/impact modeling, and manuscript drafting.
