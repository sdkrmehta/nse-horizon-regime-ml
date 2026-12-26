# Phase 3: Research Gap and Contribution Assessment Report

## 1. What Has Already Been Researched (Corpus Baseline)
Across the 20 audited studies (2020–2026), equity ML research concentrates heavily on:
- Univariate/OHLCV price-level regression (`R²` / RMSE / MAE / MAPE) using LSTM, GRU, CNN-LSTM, SVR, Random Forest, XGBoost, and hybrid decompositions (VMD, HP/FMHP filters).
- Binary directional classification on single-market samples without cross-sectional peer demeaning.
- Four Indian equity papers (`singh2022`, `barua2024`, `kallimath2025`, `kulkarni2025`) examining Nifty 50 or unnamed BSE data, yet none combine purged walk-forward splits, cross-sectional ranking, multiplicity control, SHAP stability, and NSE statutory transaction costs.
- Only two studies (`prata2024`, `chen2026`) approach modern empirical benchmarking rigor (multi-seed, pairwise/DM testing, candid negative/mixed findings).

---

## 2. Research-Gap-to-Contribution Mapping Table

| Existing Research Limitation | Project's Approach | Supporting Implementation | Verified Evidence | Remaining Gap |
|---|---|---|---|---|
| 0/20 papers use purged/embargoed walk-forward CV; random `k`-fold or look-ahead common (`singh2022`, `shrivastav2022`, `zhang2025`) | 6 expanding WF splits (`h+1` purge + 5d embargo) + decoupled 6-protocol ablation isolating shuffling, date grouping, boundary overlap & scaler leakage | `src/walk_forward_validation.py`, `src/rq4_leakage_ablation.py`, `validation_split_summary.csv` | `24/24` gap audits PASS; `Random_5Fold_Matched_OOS` ΔAUC `+0.0952` (up to `+0.1817`) vs `Unpurged_WF_CleanScaler` `+0.0005` | Single 15-stock large-cap NSE sample; `5.39` OOS years |
| 0/20 use cross-sectional ranking targets, NW-HAC SEs, or BH-FDR multiplicity control; price-level `R²` inflated | Cross-sectional excess target (`r_i - mean(r)`), 24 base models across 7 families, 6 ensembles/stacks, NW-HAC + BH-FDR (96 tests) | `src/target_engineering.py`, NB04–06, `src/v2_comprehensive_analysis.py`, `v2_ic_stats_hac_fdr.csv` | `20/96` BH-FDR `q<0.05` (`18` at 1d, `0` at 5d, `1` at 10d, `1` at 20d); linear/bag lead 1d over DL; ensembles fail to beat best single model net of costs | Neural hyperparams not pre-registered via nested tuning; narrow 15-stock breadth (ties 38.5%–85.3%) |
| 1/20 conditions on regimes (`parker2025`), without year-confounding checks, MBB Wald, or multiplicity control | Date-level `^NSEI` 20d vol tertiles, year-confounding audit, MBB Wald (60 tests), causal regime routing vs global `RF_Raw` | `src/regime_detection.py`, `v2_regime_year_confounding.csv`, `v2_regime_analysis.csv`, `v2_regime_conditional_routing.csv` | `2020=82.9%` High-vol vs `2023=0.0%` High-vol; `0/60` BH-FDR (`min q=0.720`); routing NW `t ≤ 1.03` | Needs ≥18 yr multi-cycle panel to separate macro regimes from single years |
| 0/20 audit early-stopping tree collapse or SHAP stability (`0/20` SHAP) | Collapse diagnostics (`n_const_days`) + fixed-150-tree 3-seed feature ablation + TreeSHAP stability across splits/regimes | `src/ablation_xgb_fixed.py`, `src/shap_explainability.py`, `v2_collapse_diagnostics.csv`, `explainability_summary.json` | Spurious `−0.04406 (p=0.0035)` gap eliminated → `0/8` BH-FDR (`min q=0.3832`); SHAP `W` rises from `0.51–0.62` to `0.75–0.84` (Raw) and `0.72–0.85` (CS) | Fixed-tree collapse check run on XGBoost only (not LightGBM/CatBoost) |
| 0/20 model India's two-sided statutory STT equity-delivery schedule, EW-TR decomposition, DSR, or alpha power | Exact `23 bps` statutory / `28 bps` effective RT cost schedule, `^NSEI`→`EW-15 PR`→`EW-15 TR` decomp., DSR across 5 trial pools, analytical MDE | `configs/costs.yaml`, `src/portfolio_backtest.py`, `v2_strategy_audit.csv`, `v2_power_analysis.json` | `+3.49 pp` benchmark gap (`+2.03` EW/surv + `+1.46` div); 1d `EW_Pos −4.31%`; max DSR `0.398` (`0.000` full); MDE `5.40 pp/yr` (`17.2` yrs needed) | Flat INR `15.93`/scrip/day DP fee omitted; L/S uses indicative `10 bps` futures proxy |

---

## 3. Honest Novelty Verdict

**Is the contribution genuinely novel and meaningful for an IEEE publication?**
- **NO** if framed as a novel deep learning architecture or a profitable automated trading system. Neither claim is supported by the evidence (`CS_Transformer` trails `ElasticNet_CS`/`LogReg_CS`/`RF_Raw` at 1d; zero strategies clear `DSR ≥ 0.95` or `NW t ≥ 1.96`).
- **YES** if framed (as done in `my_rp/ieee_paper_final/main.tex`) as a **rigorous empirical benchmark, leakage-mechanism ablation, and negative-results audit** targeting IEEE conferences/workshops on computational finance, applied ML reproducibility, or emerging-market data science. It provides rare, verifiable negative results and methodological corrections directly addressing documented flaws in prior Indian equity ML studies.

---

## 4. Claims Requiring Additional Experiments (Not Performed Here)

1. Point-in-time Nifty 200 / Nifty 500 historical constituent panel sourced from official NSE bhavcopies (resolves survivorship bias and 15-stock tie rate).
2. Longer out-of-sample horizon (≥17–18 years, or pooled multi-market emerging equity panel) to overcome the `5.40 pp/yr` MDE.
3. Multi-seed NB04 rerun replacing legacy zero imputation with inner-train median imputation for strict parity with NB05/NB06.
4. Fixed-iteration ablation controls for LightGBM and CatBoost (paralleling `ablation_xgb_fixed.py`).
5. Official corporate-action-adjusted price verification replacing the Yahoo Finance `2025-03-18` stale bar.
6. Explicit modeling of flat DP charges (INR `15.93`/scrip/day), SLB/futures margin & roll costs, and turnover-penalized portfolio optimization.
