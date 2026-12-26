# Phase 7: Final Independent IEEE Peer-Review Audit

**Reviewer Persona:** Strict IEEE Transactions / Conference Referee  
**Manuscript Audited:** `my_rp/ieee_paper_final/main.pdf` (**9 pages**, 1.10 MB, IEEEtran conference format, 26 verified references, 8 vector PDF figures, 10 tables; 0 errors, 0 overfull boxes, 0 undefined refs)  
**Overall Recommendation:** **Ready for Submission Once Author Metadata Is Filled** (Publishable as Empirical Benchmark / Negative-Results Audit Paper; now fits strict 8–10 page IEEE conference limits with zero removed scientific content).  
**Critical Issues Remaining:** **0** (`M-1` page-length issue is now **CLOSED** at 9 balanced pages).

---

## 1. Comprehensive 13-Area Verification Matrix

| Area | Status | Verdict |
|---|---|---|
| Research novelty | Pass (with honest framing) | Defensible strictly as a leakage-controlled NSE empirical benchmark & negative-results audit; no unsupported alpha/architecture claims |
| Literature review | Pass | All 20 provided papers synthesized thematically + Table I comparison matrix; 6 foundational methodological refs verified; zero uncited or fabricated entries |
| Methodology | Pass (with noted asymmetries) | Equations (1)–(5), `hybrid_cs_ranking_loss`, `CrossSectionalStockformer`, NW-HAC, BH-FDR, MBB Wald, DSR, and MDE match source code; NB04 zero-fill and `base36`=35 disclosed |
| Dataset | Pass (with minor caveat) | Exact counts (`38,835` stock rows, `2,581` `^NSEI`, `2025-06-27` end), 8 missing `^NSEI` dates, `2025-03-18` Yahoo stale bar (`910` NaN cells, max `|ΔIC|=0.00501`) accurately documented |
| Results | Pass | Every reported value traced to disk CSV/JSON and checked via `scratch/independent_verify.py` (IC ≤`5e-6`, CAGR ≤`0.0034 pp`) |
| Metrics | Pass | Relevant metrics only (`CS-IC`, `NW t`, `BH-FDR q`, `AUC`, `Brier/BSS`, `LogLoss`, `CAGR`, `Sh0/Sh6`, `MaxDD`, `Turn`, `α`, `DSR`, `MDE`); negative results reported honestly |
| Figures | Pass | All 8 vector PDFs generated directly from real project data; visual audit verified Fig. 4(b) and Fig. 5 captions corrected to match plotted axes exactly |
| Tables | Pass | All 10 tables fit column/page width with 0 overfull `\hbox` and properly wrapped `\minipage` footnotes below rules |
| Equations | Pass | Verified against `src/target_engineering.py`, `notebooks/06`, `src/v2_comprehensive_analysis.py`, Newey–West (1987), and Bailey–López de Prado (2014) |
| References | Pass | 26/26 cited, 0 BibTeX warnings, zero fabricated DOIs (arXiv preprints accurately cited as `@misc`); `kallimath2025` header-year quirk noted |
| Writing | Pass | Formal, concise, original academic prose; zero AI filler; transparent AI-assistance disclosure in Acknowledgment |
| Reproducibility | Pass (pending public repo URL) | Exact configs, filenames, split bounds, seeds, library version (`yfinance 1.7.0`), and cost components given; public code URL placeholder needed before submission |
| IEEE formatting | Pass | Uses supplied `IEEEtran.cls` / `IEEEtran.bst` verbatim with unmodified margins, column widths, line spacing, and 10pt body font; 0 errors, 0 overfulls, 0 undefined refs; **9 balanced pages** incl. all 26 refs |

---

## 2. Detailed Issue Log (Severity, Location, Explanation, Evidence, Correction)

| ID | Severity | Exact Location | Explanation | Evidence | Recommended Correction |
|---|---|---|---|---|---|
| **M-1** | **CLOSED** | Document length (`main.pdf`, 14 → **9 pages**) | Previously exceeded the 8–10 page IEEE target. Compacted prose repetition only, paired Tables II+III, IV+V, and VII+VIII side-by-side inside `table*` minipages, and regenerated compact full-width (`7.16"`) vector PDFs without removing any figure, table, equation, RQ, finding, or citation. | Compiled `main.pdf` = **9 balanced pages** (p. 9 ends with Table X + Ack + ALL 26 References `[1]–[26]` balanced evenly). | None — meets 8–9 page target cleanly. |
| **M-2** | **Major** | Title block & Acknowledgment (`main.tex` lines 21–36, 553) | Author names, affiliations, emails/ORCIDs, funding footnote, and advisor/compute acknowledgments contain explicit placeholders. | `[1st Author Full Name]`, `[Department Name]`, `[Funding / Grant Placeholder]`, etc. | User must replace all placeholder fields prior to submission (full checklist provided in final response). |
| **m-1** | **Minor** | Section III-D & VI-C (`NB04` zero imputation) | Archived NB04 Keras sequence models (`LSTM_Huber_CS`, `GRU_Huber_CS`) used zero imputation prior to scaling, unlike inner-train median imputation in NB05/NB06. | `configs/models.yaml:116`, NB04 audit. | Disclosed honestly; rerun NB04 with inner-train median imputation only if revising experimentally for a journal submission. |
| **m-2** | **Minor** | Section V-A (`Track B` CSV trailing NaNs) | Legacy Track B CSV encoded 15 (1d) and 75 (5d) trailing NaN returns as `fwd_label=0.0` (`20,400` rows vs `20,385`/`20,325` after `dropna()`). | `regression_metrics_pooled.csv` vs `final_summary_table.csv`; `independent_verification.json`. | Already disclosed transparently in Section V-A; affects Brier by ≤`0.0004`. |
| **m-3** | **Minor** | Section V-B (`XGB_Cls_Base36` ties) | The sole 10d/20d BH-FDR survivor exhibits 51/8 constant-prediction days and 41.0% tied days at 20d (`−1.15 pp` tie-first CAGR drop). | `v2_ic_stats_hac_fdr.csv`, `v2_strategy_audit.csv`. | Disclosed in Table VI, Table IX, and Section V-G; keep caveat prominent in any presentation. |
| **m-4** | **Minor** | Section IV-D (`configs/costs.yaml`) | Flat CDSL DP fee (INR `15.93`/scrip/day sold, incl. GST) is omitted from the percentage RT cost model, which slightly understates drag for very small retail ticket sizes. | `configs/costs.yaml:50–51`. | Already disclosed in Table IV and Section VI-C; add ticket-size sensitivity table if targeting retail execution venues. |
| **m-5** | **Minor** | Section VI-C (`yfinance` stale bar & survivorship) | `2025-03-18` Yahoo stale bar propagates 910 NaN cells (max `|ΔIC|=0.00501`); 15-stock universe reflects 2025 survivors. | `v2_stale_bar_sensitivity.csv`, `independent_verification.json`. | Disclosed explicitly; replace with official NSE bhavcopy + point-in-time Nifty 200/500 constituents in future follow-up work. |
| **m-6** | **Minor** | Section III-C (`base36` naming) | Legacy config identifier `base36` holds **35** features (not 36). | `data/processed/feature_list.txt`, `configs/models.yaml:80`. | Disclosed in Section III-C and VI-C. |
| **m-7** | **Minor** | Data/Code Availability | Paper omits a public GitHub/Zenodo archive URL and commit hash for full artifact replication. | Not present in local workspace. | Add a brief Data & Code Availability statement with your Zenodo/GitHub DOI or repository URL if making code public. |
| **m-8** | **Minor** | Section V-F (`shap_explainability.py` vs `ablation_xgb_fixed.py`) | Minor hyperparameter mismatch between the two fixed-150 XGB scripts (`subsample/colsample/reg_alpha`: `0.75/0.7/0.5` in ablation vs `0.8/0.8/0.1` in SHAP). | `configs/models.yaml:83–106`. | Documented in `project_audit_report.md`; harmonize if re-running future experiments. |

---

## 3. Issues Caught & Fixed During Drafting (Closed)

1. **[CLOSED — Critical]** Stray unescaped `%` in `tab:lit_matrix` (`Demirel et al.`) commented out row break and caused `Extra alignment tab`. Fixed (`\%`).
2. **[CLOSED — Critical]** 28 Markdown backticks inside `main.tex` rendered incorrectly; converted all to `\texttt{...}`.
3. **[CLOSED — Critical]** Unescaped `&` in `tab:gap_map` (`ablation & TreeSHAP`); fixed (`\&`).
4. **[CLOSED — Major]** `[City, Country]` after `\\` in `\author` triggered 18 `\maketitle` errors; fixed (`{[}...{]}`).
5. **[CLOSED — Major]** Table footnotes placed inline after `\end{tabular}` without `\par` sat beside Table II, III, V, and IX; wrapped all inside `\noindent\begin{minipage}...`.
6. **[CLOSED — Major]** **Caption factual mismatches** caught by visual PDF inspection: Fig. 4(b) caption described `−log10(p)` instead of the plotted IC-by-regime bar chart, and Fig. 5 caption claimed XGBoost-only instead of the 3-model average (`LogReg, RF, XGB`). Both corrected and re-verified visually.
7. **[CLOSED — Minor]** `Overfull \hbox` warnings reduced from 18 → 3 → 1 → **0** (`main.log`: zero errors, zero warnings, zero overfull boxes).
8. **[CLOSED — Minor]** Table X moved from top of p. 14 onto top of p. 13 so References [1]–[26] stay cleanly grouped together on p. 14.

---

## 4. Final Readiness Determination

- **Scientifically accurate & internally verified?** **Yes** (0 Critical issues remaining).
- **Ready to submit immediately to an 8–10 page IEEE conference?** **Yes, as soon as** the user replaces the placeholder metadata (**M-2**).
