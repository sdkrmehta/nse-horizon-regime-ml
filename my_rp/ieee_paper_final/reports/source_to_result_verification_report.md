# Phase 2.D: Source-to-Result Independent Verification Report

**Verification Script:** `scratch/independent_verify.py` (Exit Code 0)  
**Verification Output:** `scratch/independent_verification.json`  
**Policy:** Every numerical claim reported in `my_rp/ieee_paper_final/main.tex` was traced to its source artifact on disk and independently recalculated where predictions/returns were available. Zero numbers were fabricated, modified, or selectively omitted.

---

## 1. Data & Feature Audit Reconciliation

| Claim in Paper | Source File / Script | Independent Recalculation | Match / Status |
|---|---|---|---|
| 15 stocks + `^NSEI` = 16 raw CSVs | `data/raw/*.csv`, `download_metadata.json` | `raw_csv_count = 16` | EXACT |
| 38,835 stock rows (`2015-01-01` to `2025-06-27`) | `data/raw/*.csv` | `stock_rows_total = 38835` | EXACT |
| 2,581 `^NSEI` rows (`2015-01-02` to `2025-06-27`), 8 missing dates | `data/raw/^NSEI.csv` | `nsei_rows = 2581`, 8 dates listed | EXACT |
| 15 zero-vol / flat-OHLC rows (`2015-08-12`, `2025-03-18`) | `data/raw/*.csv` | `zero_vol_stock_rows = 15`, `flat_ohlc_stock_rows = 15` | EXACT |
| 910 OOS NaN feature cells, 280 rows, 20 dates (`2025-03-18`–`04-17`) | Processed feature matrix | Exact counts across 8 columns sum to `910` | EXACT |
| 75 features; `base36` subset actually 35 features | `data/processed/feature_list.txt` | `n_features_txt = 75`, `n_base35_actual = 35` | EXACT (naming quirk documented) |
| Max `|corr(feat, fwd_return_h)|` = `dist_52w_high` | Processed feature matrix + targets | `−0.02647` (1d), `−0.05584` (5d), `−0.07892` (10d), `−0.11778` (20d) | EXACT |
| 81,060 aligned keys in NB04, NB05, NB06 | `v2_audit_summary.json` | `nb04=nb05=nb06=intersection=81060` | EXACT |
| 24/24 split-horizon purge/embargo audits PASS | `data/processed/validation_split_summary.csv` | Verified all 24 rows = `PASS` | EXACT |

---

## 2. Track A Cross-Sectional IC & Hypothesis Tests (96 Combos)

| Metric | Source File | Independent Recalculation (`independent_verification.json`) | Max Abs Diff |
|---|---|---|---|
| Daily Spearman CS-IC across 96 `(h, model)` pairs | `results/tables/v2_ic_stats_hac_fdr.csv` | Recomputed across all 96 pairs | **`5e-6`** |
| Newey–West HAC `t`-statistics | `results/tables/v2_ic_stats_hac_fdr.csv` | Recomputed Bartlett kernel `L=max(7, h+2)` | **`0.0005`** |
| Pooled `auc_raw` / `auc_cs` | `results/tables/v2_ic_stats_hac_fdr.csv` | Recomputed via `roc_auc_score` | **`5e-5` / `4.9e-5`** |
| Pass counts: nominal `p<0.05` / BH-FDR `q<0.05` / Bonf. | `v2_audit_summary.json` | `34 / 20 / 10` (18 at 1d, 0 at 5d, 1 at 10d, 1 at 20d) | EXACT |

---

## 3. Track B Legacy Provenance Verification & Discrepancies Found

| Horizon & Model | `n_rows` in CSV | Reported Split-Mean Acc | Recalc Split-Mean Acc | Pooled Acc | Reported Split-Mean Brier | Recalc Split-Mean Brier | Pooled Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1d `Naive` | 20,400 | 0.5132 | 0.5132 | 0.5143 | 0.4861 | 0.4868 | 0.4857 |
| 1d `LogReg` | 20,400 | 0.4993 | 0.4993 | 0.4988 | 0.2507 | 0.2507 | 0.2508 |
| 1d `RF` | 20,400 | 0.5077 | 0.5077 | 0.5060 | 0.2502 | 0.2502 | 0.2503 |
| 1d `XGB` | 20,400 | 0.5125 | 0.5125 | 0.5125 | 0.2522 | 0.2523 | 0.2525 |
| 1d `LSTM` | 20,400 | 0.5052 | 0.5052 | 0.5051 | 0.2503 | 0.2503 | 0.2503 |
| 5d `Naive` | 20,400 | 0.5358 | 0.5358 | 0.5384 | 0.4606 | 0.4642 | 0.4616 |
| 5d `LogReg` | 20,400 | 0.4929 | 0.4929 | 0.4893 | 0.2517 | 0.2517 | 0.2520 |
| 5d `RF` | 20,400 | 0.5044 | 0.5044 | 0.5001 | 0.2508 | 0.2509 | 0.2511 |
| 5d `XGB` | 20,400 | 0.5192 | 0.5192 | 0.5192 | 0.2543 | 0.2549 | 0.2550 |
| 5d `LSTM` | 20,400 | 0.5250 | 0.5250 | 0.5260 | 0.2506 | 0.2511 | 0.2509 |

### Discrepancies Logged Explicitly
1. **Track B trailing NaN labels:** `artifacts/kaggle/*/predictions_all_splits.csv` encoded trailing NaN forward returns as `fwd_label=0.0` (15 rows at 1d, 75 rows at 5d → `20,400` rows vs `20,385`/`20,325` after `dropna()` in `regression_metrics.py`). Disclosed transparently in Section V-A of `main.tex`.
2. **Legacy `CoreTilt_Tr20` turnover range:** `v2_audit_summary.json` records `1.9–2.9×/yr` across NB05, whereas `mega_strategy_grid.csv` plotted in Fig. 8(b) spans `2.5–2.9×/yr`. Both ranges are stated explicitly in `main.tex` Fig. 8 caption.
3. **Legacy `regime_spearman` unweighted vs weighted:** `explainability_summary.json` preserves unweighted legacy values (`0.880–0.9935`) alongside corrected row-count-weighted values (`0.7997–0.9825`); `main.tex` reports corrected weighted values and notes the legacy difference.
4. **Early-stopping `XGB_Cls_Raw` vs `Base36`:** Paired IC difference `−0.04406 (p=0.0035)` at 10d is verified to stem from collapse (`345/1350` constant days) rather than feature harm; fixed-150 ablation yields `0/8` BH-FDR.
5. **Caption mismatches caught during visual review (FIXED prior to final PDF):** Draft Fig. 4 caption described a `−log10(p)` panel instead of the plotted IC-by-regime bar chart; draft Fig. 5 caption said "XGBoost only" instead of "averaged across LogReg, RF, XGB." Both were corrected in `main.tex` and verified visually.
6. **Legacy `base36` key name:** Refers to **35 features** (not 36) because `day_of_week` became `dow_sin`/`dow_cos`. Disclosed in Section III-C and VI-C.

---

## 4. Benchmarks & 28 bps RT Portfolio Verification

| Strategy / Benchmark | Reported CAGR | Recalc CAGR | Diff (pp) | Sh0 / Sh6 | MaxDD | Turn (`×/yr`) |
|---|---:|---:|---:|---:|---:|---:|
| `^NSEI` Nifty 50 PR (`n=1,359`) | 14.79% | 14.79% | 0.0000 | 0.83 / 0.51 | −38.44% | 0.0 |
| `EW-15` Close PR (`n=1,359`) | 16.83% | 16.83% | 0.0000 | 0.91 / 0.60 | −37.64% | 0.0 |
| `EW-15` AdjClose TR (`n=1,359`) | 18.29% | 18.29% | 0.0000 | 0.97 / 0.66 | −37.60% | 0.0 |
| `1d XGB_Rank_CS Top5Tr20` | 15.06% | 15.06% | +0.0030 | 0.83 / 0.52 | −39.00% | 8.3 |
| `5d XGB_Rank_CS Top5Tr20` | 19.99% | 19.99% | −0.0004 | 1.03 / 0.72 | −37.13% | 7.9 |
| `10d LSTM_Huber_CS Top5Tr20` | 21.15% | 21.15% | +0.0004 | 1.07 / 0.77 | −36.81% | 8.1 |
| `10d LSTM_Huber_CS VolTg6` | 19.90% | 19.90% | −0.0034 | 1.29 / 0.89 | −22.50% | 8.1 |
| `20d XGB_Cls_Base36 Top5Tr20` | 21.16% | 21.16% | +0.0011 | 1.10 / 0.79 | −37.12% | 8.1 |
| `20d XGB_Cls_Base36 VolTg6` | 19.40% | 19.40% | +0.0008 | 1.30 / 0.89 | −22.86% | 8.1 |
| `10d RF_Raw Top5Tr20` | 17.22% | 17.22% | −0.0030 | 0.91 / 0.60 | −40.75% | 7.7 |
| `20d RF_Raw Top5Tr20` | 17.11% | 17.11% | +0.0003 | 0.90 / 0.60 | −39.66% | 7.9 |

**Max CAGR diff across all 8 checked strategies:** `0.0034 pp` (rounding-level exact match).

---

## 5. RQ4 Leakage Ablation, DSR & Power Reconciliation

- **RQ4 (`rq4_summary.json` vs `rq4_recalc`):** Exact match across all 5 protocols vs `Purged_Embargo_WF`: `Random_5Fold_CV` ΔAUC `+0.0716`, ΔIC `+0.0412`; `Random_5Fold_Matched_OOS` ΔAUC `+0.0952`, ΔIC `+0.0425`; `Date_GroupKFold_OOS` ΔAUC `+0.0656`, ΔIC `+0.0530`; `Unpurged_WF_ScalerLeak` ΔAUC `+0.0004`, ΔIC `+0.0010`; `Unpurged_WF_CleanScaler` ΔAUC `+0.0005`, ΔIC `−0.0002`.
- **Mega/NB05 Grid Ranges (28 bps RT):** NB05 `Top5Tr20` (`n=56`): `11.45%` (`20d Mom20d`) to `21.16%` (`20d XGB_Cls_Base36`), median `17.085%` (`17.09%`). Mega `Top5Tr20` (`n=64`): `14.39%` (`1d RF_Raw`) to `21.16%`, median `17.23%`. Mega ensembles/stacks alone (`24` rows): `15.32%–19.12%`. `LS_Top5Bot5_Tr20` (10 bps futures proxy, `n=64`): `−0.80%` to `+4.55%`.
- **DSR (`v2_audit_summary.json`):** `dsr_full_N24 = 0.007`, `dsr_full_Npool = 0.0`, `dsr_t20_N24 = 0.296`, `dsr_t20_Npool = 0.192`, `dsr_uni96_N24 = 0.398`, `dsr_uni96_N96 = 0.237`, `dsr_t20_nw_consistent_N24 = 0.231`.
- **Power (`v2_power_analysis.json`):** `5.32` yrs (`n=1,340`), TE `4.44%`, SE `1.93 pp/yr`, MDE `5.40 pp/yr`, `17.2` yrs for `3.0 pp/yr` alpha; IC MDEs: `1d=0.02236, 5d=0.03634, 10d=0.04822, 20d=0.05937`.
