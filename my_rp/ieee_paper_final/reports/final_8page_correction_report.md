# Final 8-Page Audit & Correction Report (`revision/8page-audit`)

**Date:** 2026-12-26  
**Branch:** `revision/8page-audit` (branched from `main` at `ac5a8a9`; `main` history preserved untouched)  
**Source manuscript audited:** `my_rp/ieee_paper_final/main.pdf` (13 pages, compiled `2026-12-26 21:29:09`; note: `main(1).pdf` was not present on disk)  
**Final deliverables:**
- Main manuscript (strictly ≤ 8 pages): `my_rp/ieee_paper_final/research_paper_final.pdf` (**8 pages**, `668,417` bytes, unmodified 10pt IEEEtran Times template, 0 errors, 0 undefined refs, 0 Overfull `\hbox`)
- LaTeX source & bibliography: `my_rp/ieee_paper_final/paper_8p.tex`, `references.bib`, `tables_8p/*.tex`, `figures_8p/*.pdf`
- Supplementary material: `my_rp/ieee_paper_final/supplementary.pdf` (`supplementary.tex`, `tables_supp/*.tex`, full 20-paper matrix, missing `^NSEI` log, historical NSE circulars, Track B, DSR pools, complete 96-row IC table, extended figures S2–S7, Kaggle GPU instructions)
- Updated experiment outputs: `results/tables/v2_o2o_*`, `v2_ic_stats_by_fdr.csv`, `v2_regime_analysis_by_fdr.csv`, `v2_dsr_pools_neff.json`, `v2_data_funnel_and_nsei_audit.json`, `provenance_manifest.json`
- Automated verification: `tests/test_audit_suite.py` (**10/10 passing**), `.github/workflows/ci.yml`

---

## 1. Issue-by-Issue Resolution Summary

| # | Audit Area | Issue Identified | Exact Fix Implemented | Status |
|---|---|---|---|---|
| 1 | **Strict 8-page limit** | Prior draft `main.pdf` was 13 pages | Re-architected into `paper_8p.tex` using unmodified 10pt IEEEtran conference margins/spacing/font, 4 compact vector figures (`figures_8p/`), 8 concise tables (incl. Data Funnel + RQ1–RQ6 Verdict), and offloaded extended material to `supplementary.pdf`. Rendered PDF verified visually page-by-page (Pages 1–8). | **Resolved (8 pages)** |
| 2 | **NB04 / NB06 patches vs. archived predictions** | Source code patched (`fit_median_imputer` + `rv_med_tr` in NB04; tie-fair `scipy.stats.rankdata` in NB06), but archived Kaggle CSVs predate patches | Audited local environment (`Python 3.14.7`, `torch 2.14.0+cpu`, `cuda: False`, `tensorflow`: missing, `catboost`: missing). Refused to mix partial CPU PyTorch outputs with archived CatBoost outputs. Disclosed explicitly in Abstract/Sec. IV/Sec. VI/README and added atomic Kaggle GPU retraining instructions in `supplementary.tex` Section S6. | **Blocked locally (disclosed + turnkey Kaggle guide)** |
| 3 | **Signal timing & executable fills** | Date-`t` features use 15:30 IST close/volume; entering at `AdjClose[t]` assumes zero-latency fill | Implemented primary **Open-to-Open (O2O)** backtest (`AdjOpen[t+2]/AdjOpen[t+1] - 1`) in `scripts/run_revision_o2o_and_stats.py`. Zero non-positive/missing OOS opens. Retained C2C strictly as theoretical reference (`≤0.56 pp` difference). Recomputed benchmarks, turnover, NW `t`, DSR, power, and DP drag on O2O. | **Resolved & verified** |
| 4 | **Multiplicity & dependence robustness** | Confirmatory vs. exploratory split not formal; only BH-FDR reported | Added **Benjamini–Yekutieli (BY-FDR)** across all 96 IC tests and 60 regime tests (`v2_ic_stats_by_fdr.csv`, `v2_regime_analysis_by_fdr.csv`). Result: IC `34/96` nominal, `20/96` BH-FDR (`18/24` 1d, `0/24` 5d, `1/24` 10d, `1/24` 20d), **`15/96` BY-FDR (`15/24` 1d, `0/24` beyond 1d)**, `10/96` Bonferroni. Regime: **`0/60`** under both BH and BY. Labeled pairwise/loss/6-model routing tests as *exploratory*. | **Resolved & verified** |
| 5 | **DSR pools & effective trial counts (`N_eff`)** | `0.000` display precision; correlation among trials ignored | Replaced `0.000` with **`<0.001`**. Computed eigenvalue participation-ratio `N_eff = (tr R)² / tr(R²)`: `N=24 → 2.08` (`ρ̄=0.577`), `N=96 → 2.76` (`ρ̄=0.485`, rounded `3`), `N=294 → 5.80` (`ρ̄=0.258`). Reported nominal & `N_eff` DSR pools (`v2_dsr_pools_neff.json`): max O2O DSR = `0.371` (`N=24`), **`0.732`** (`N_eff=3`), `<0.001` (`N=510` C2C ref). Distinguished DSR from statistical power throughout. | **Resolved & verified** |
| 6 | **O2O power analysis** | Earlier power used C2C returns | Recomputed O2O HAC/MBB power (`20d XGB_Cls_Base36`, `1,340d = 5.32y`, `TE = 4.59%`, `|ACF| ≤ 0.0307`): IID `5.58 pp/yr` (`18.4y`), NW-auto `L=7` `5.67 pp/yr` (`19.0y`), **NW `L=20` `5.50 pp/yr` (`17.9y`)**, **MBB `b=20` `5.55 pp/yr` (`18.2y`, 95% CI `[−1.03, +6.54]`)**, MBB `b=40` `5.45 pp/yr` (`17.5y`). | **Resolved & verified** |
| 7 | **Transaction costs & CDSL DP drag explanation** | Need exact derivation of ₹1L DP drag & clear standardized vs. historical distinction | Verified NSE circulars (`NSE/FA/46730`, `56129`, `61137`, `64232`, `SEBI/HO/MRD/TPD-1/P/CIR/2024/92`, post-sample `NSE/FA/73061`) & Zerodha CDSL DP (`₹15.93 → ₹15.34` Oct 1, 2024; female `₹15.05`) in `configs/costs.yaml`. Decomposed `20d XGB_Cls_Base36 Top5Tr20` O2O at `₹1L`: **`5,721` sell scrip-days** (`1,075.9/yr`, `4.27/day`; max 1/scrip/day), `99.8%` tickets `< ₹2,000` (median `₹934`, mean `₹736`), total DP **`₹90,816.34`** (avg `₹15.87`), yearly `Σ(DP/NAV)` `29.01/13.53/22.52/12.75/12.40/5.14%` = **`17.93 pp/yr`**, compounded CAGR `21.24% → 1.35%` (**`19.89 pp/yr`** loss; `0.43%` w/ capped brokerage). Fixed NaN ruin clamp (`1d Ens ₹1L → −100.00%`, 0 NaNs across 504 rows). | **Resolved & verified** |
| 8 | **Data funnel, `^NSEI` bfill/ffill, & survivorship** | Incomplete reconciliation of 8 missing `^NSEI` dates and raw→O2O counts | Generated `v2_data_funnel_and_nsei_audit.json`, main **Table I** (Data Funnel), and **Table S2**. Confirmed `2015-01-01` `bfill` is row 0 (longest window 252d ⇒ zero 2020–2025 OOS impact); only `2020-11-14` (Diwali Muhurat Saturday) is missing in OOS (`ffill` for features, `0.0%` benchmark return). Explicitly disclosed survivorship bias and missing official Nifty 50 TRI. | **Resolved & verified** |
| 9 | **Literature-review provenance & DOIs** | Needed transparent search protocol and verified references | Disclosed honestly that no live database API query ran during manuscript prep; corpus = 20 user-provided PDFs (162,403 body words, 2020–2026) + 6 foundational refs audited against 9 explicit criteria (Sec. S1, Table S1). Verified DOIs for `chakravorty2025` (`10.1109/ICMI65310.2025.11141127`, IEEE 4th ICMI 2025) and `chen2026` (`10.1007/s42521-026-00176-5`, *Digital Finance* 8(2):1–28, 2026). | **Resolved & verified** |
| 10 | **Figure/LaTeX quality fixes** | `fig_8p_2` shrunk horizontally by legend bbox, `eq:o2o` overfull 5.49 pt, `supplementary.tex` 6 overfulls + `Float too large` + `hyperref` warnings | Replaced `tight_layout` with explicit `subplots_adjust` + `fig.legend` in `fig_8p_2_regime_leakage.pdf`; wrapped `eq:o2o` in `align`; converted `tab_s_ic96.tex` to `longtable`; wrapped `tab_costs.tex` in `\resizebox{\textwidth}{!}`; added `\texorpdfstring`, `\sloppypar`, `\path{}` in `supplementary.tex`; added `\thetable`/`\thefigure` = `S#` and `\clearpage` before S6. | **Resolved & visually verified** |
| 11 | **Provenance, tests & git hygiene** | Need updated checks & branch isolation | Extended `tests/test_audit_suite.py` (10 tests: truncation invariance, 24/24 boundary gaps, 81,060-key alignment, cost/DP math, BY-FDR, `N_eff`, O2O, data funnel). Updated `scripts/build_provenance_manifest.py` (v1.1: branch + HEAD + 41 SHA-256 checksums). Preserved pre-revision results in `results/archive_pre_revision_20261226/`. | **Resolved & verified** |

---

## 2. Unresolved Items & External Blockers (Disclosed Honestly)

1. **Patched NB04 (Keras RNN) and NB06 (CatBoost + PyTorch) retraining:** Requires GPU + `tensorflow` + `catboost` (absent on local Windows Python 3.14.7 CPU). Turnkey atomic Kaggle GPU instructions are provided in `supplementary.tex` Section S6.
2. **Track B legacy CSV provenance (`artifacts/kaggle/`):** Unpurged legacy predictions cannot be reproduced verbatim by patched `notebooks/01–03`.
3. **Point-in-time historical Nifty constituents & official Nifty 50 TRI:** Not hosted by Yahoo Finance; retrospective 15-stock selection carries survivorship bias.
4. **Statistical power horizon:** Over 5.32 OOS years, alphas below 5.50 pp/yr are undetectable at 80% power (~18 years required for 3 pp/yr alpha).
5. **External/post-sample data:** No NSE bhavcopy cross-check for the March 18, 2025 Yahoo Finance stale bar, no post-June 2025 holdout, and no capital-gains tax / SLB / market-impact model.
6. **Author metadata:** Left intentionally as clearly marked placeholders (`[1st Author Full Name]`, etc.) per user instruction; no funding footnote, Acknowledgment, or invented AI-use disclosure included.

---

## 3. Exact Verified Headline Numbers (`paper_8p.tex` ↔ `results/tables/`)

- Raw → O2O funnel: `38,835` stock + `2,581` `^NSEI` = `41,416` raw → `20,400` OOS raw → `20,385/20,325/20,250/20,100` valid targets (`81,060` keys) → `20,370` (`1,358`d) valid `1d` O2O.
- Confirmatory IC (`96` tests): `34/96` nominal, `20/96` BH-FDR (`18/24` 1d, `0/24` 5d, `1/24` 10d, `1/24` 20d), **`15/96` BY-FDR** (`15/24` 1d, `0/24` 5/10/20d), `10/96` Bonferroni.
- Regime (`60` tests): **`0/60`** BH- and BY-FDR (Cochran `Q` and MBB Wald).
- O2O Benchmarks (`1,358`d, 0 bps): Nifty 50 PR **`14.73%`**, EW-15 PR **`16.94%`**, EW-15 TR **`18.40%`** (`+3.67 pp/yr`).
- O2O Key Strategies (`28 bps` RT): `1d Ens EW_Pos` **`−4.87%`** (`t = −7.27/−6.86`), `10d LSTM_Huber_CS*` **`21.29%`** (`+1.15/+1.30`), `20d XGB_Cls_Base36†` **`21.18%`** (`+1.32/+1.36`).
- Max DSR (`20d XGB O2O`): `0.371` (`N=24`), **`0.732`** (`N_eff=2.8 → 3`), `<0.001` (`N=510` C2C ref).
- O2O 80%-Power MDE (`5.32y`, TE `4.59%`): **`5.50 pp/yr`** (NW `L=20`), **`5.55 pp/yr`** (MBB `b=20`).
- `₹1L` O2O DP drag (`20d XGB`): **`17.93 pp/yr`** sum / **`19.89 pp/yr`** ΔCAGR (`21.24% → 1.35%`; `0.43%` w/ capped brok.).
