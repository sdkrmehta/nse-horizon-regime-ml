# Phase 1: Literature Analysis Report (20 Audited Papers)

**Source Directory:** `C:\Projects\nse-horizon-regime-ml\research_papers`  
**Total Papers Reviewed (Start-to-Finish):** 20 / 20 PDFs (full body text, tables, figures, equations, limitations, and references; `frai-05-837596.pdf` read visually/OCR across all 16 pages after text-stream anomaly).  
**Total Body Words (Excl. References):** 162,403 words.  
**Foundational Methodological References Verified Externally (6):** Newey & West (1987), Benjamini & Hochberg (1995), Bailey & López de Prado (2014), López de Prado (2018), Lundberg & Lee (2017), Kendall & Babington Smith (1939).

---

## 1. Quantitative Academic Writing Style & Figure Quality Audit

Corpus-wide automated measurements from `scratch/papers_summary.json` and `scratch/pdf_visual_audit.json` (mean across 20 papers):
- **Mean sentence length:** 24.39 words (SD: 14.57 words)
- **Sentence-length distribution:** Short (<15 w) = 24.9%, Medium (15–25 w) = 40.1%, Long (>25 w) = 35.0%
- **Mean paragraph block length:** 79.6 words
- **Voice & tone:** 30.0 passive constructions per 100 sentences; first-person plural (`we/our/us`) = 5.85 per 1,000 words (ranging from 0.00 in `2502.08728v2`, `IJETT`, `s41599` to 22.06 in `frai-05-837596`).
- **Captions & inline references:** Mean figure caption = 34.1 words; mean table caption = 46.9 words; inline mentions across corpus: Figures = 484, Tables = 372, Equations = 53.
- **Visual quality (DPI):** Springer titles (`s10462`, `s40537`, `s40854`, `s41599`, `s42979`, `s43069`) consistently ship 300–600 DPI raster graphics (0 images <150 DPI). `2508.04975v2.pdf` achieves 433.8 median DPI (0 <150 DPI). `2202.09359v1.pdf` (`singh2022`) contains **8 raster images <150 DPI** (min 94.6 DPI, Orange GUI screenshots). `ISMLA+7481.pdf` (`kallimath2025`) stores *all* experimental results inside figure images with zero numeric tables.

### Per-Paper Style & Visual Audit Table

| File | Pages | Body Words | Sents | Avg Sent ± SD (w) | S/M/L (%) | Para (w) | Passive /100s | `we/our` /1k w | Fig Cap (w) | Tab Cap (w) | Med DPI | <150 DPI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `10.35378-gujs.679103-941566.pdf` | 20 | 5,647 | 204 | 27.0 ± 15.5 | 22/31/47 | 90.2 | 46.6 | 5.67 | 24.7 | 45.1 | 185.0 | 1 |
| `2202.09359v1.pdf` | 11 | 5,315 | 249 | 25.2 ± 18.9 | 27/40/33 | 117.2 | 37.8 | 0.19 | 43.0 | 49.6 | 157.2 | 8 |
| `2502.08728v2.pdf` | 5 | 2,860 | 127 | 23.1 ± 10.1 | 14/55/31 | 86.2 | 39.4 | 0.00 | 50.0 | 0.0 | 203.8 | 1 |
| `2508.04975v2.pdf` | 23 | 8,160 | 372 | 20.7 ± 12.2 | 30/51/20 | 60.0 | 26.1 | 3.68 | 35.0 | 44.5 | 433.8 | 0 |
| `2f771c89080cbee985271e1e9a66c95d4fc4.pdf` | 19 | 7,005 | 325 | 20.6 ± 11.0 | 30/45/25 | 74.3 | 28.6 | 0.14 | 18.8 | 44.2 | 327.3 | 0 |
| `411-Article-776-1-10-20200702.pdf` | 16 | 4,332 | 249 | 19.2 ± 12.1 | 44/36/20 | 69.0 | 39.0 | 6.69 | 43.2 | 48.0 | 196.8 | 1 |
| `electronics-11-03588.pdf` | 21 | 7,849 | 388 | 21.2 ± 14.0 | 33/46/21 | 117.0 | 27.1 | 10.19 | 45.1 | 60.5 | 261.2 | 2 |
| `fintech-03-00029.pdf` | 18 | 6,875 | 269 | 26.5 ± 13.0 | 14/39/47 | 92.4 | 17.1 | 1.60 | 43.0 | 43.8 | 245.2 | 0 |
| `frai-05-837596.pdf` | 16 | 7,617 | 223 | 34.3 ± 19.9 | 13/25/62 | 55.2 | 28.7 | 22.06 | 52.3 | 47.0 | 300.0 | 0 |
| `IJETT-V71I6P215.pdf` | 8 | 3,926 | 163 | 24.7 ± 13.1 | 14/49/37 | 69.5 | 30.7 | 0.00 | 43.2 | 45.2 | 199.7 | 0 |
| `ijfs-13-00201.pdf` | 23 | 7,659 | 347 | 23.7 ± 14.8 | 27/35/38 | 62.0 | 23.1 | 4.57 | 39.1 | 46.4 | 220.6 | 0 |
| `ISMLA+7481.pdf` | 13 | 7,892 | 302 | 26.2 ± 15.7 | 18/44/37 | 65.5 | 15.6 | 2.15 | 45.5 | 0.0 | 353.1 | 1 |
| `s10462-024-10715-4.pdf` | 45 | 14,404 | 611 | 24.4 ± 14.3 | 22/43/35 | 77.9 | 22.1 | 14.79 | 23.6 | 53.6 | 300.1 | 0 |
| `s40537-020-00333-6.pdf` | 33 | 12,807 | 529 | 23.3 ± 12.6 | 26/39/35 | 84.8 | 16.4 | 18.51 | 19.4 | 48.2 | 300.1 | 0 |
| `s40537-025-01127-4.pdf` | 22 | 7,327 | 226 | 32.5 ± 20.4 | 16/28/56 | 83.5 | 35.0 | 2.05 | 11.9 | 44.5 | 300.1 | 0 |
| `s40854-021-00243-3.pdf` | 24 | 9,240 | 385 | 23.9 ± 13.8 | 20/49/31 | 85.5 | 54.8 | 2.16 | 14.7 | 43.4 | 300.1 | 0 |
| `s40854-023-00519-w.pdf` | 50 | 13,735 | 465 | 25.9 ± 15.8 | 20/40/39 | 81.5 | 35.5 | 10.05 | 24.4 | 51.0 | 300.1 | 0 |
| `s41599-024-02807-x.pdf` | 18 | 6,188 | 285 | 22.4 ± 15.5 | 34/33/33 | 73.5 | 21.4 | 0.00 | 42.0 | 50.5 | 300.0 | 0 |
| `s42979-025-03848-y.pdf` | 24 | 13,988 | 790 | 16.8 ± 11.6 | 52/35/14 | 68.2 | 9.9 | 4.15 | 32.6 | 40.0 | 300.0 | 0 |
| `s43069-021-00071-2.pdf` | 30 | 9,577 | 358 | 26.1 ± 17.4 | 23/39/38 | 77.8 | 45.0 | 8.35 | 29.6 | 39.2 | 300.1 | 0 |

### Structural & Writing Patterns Learned (Not Imitated Verbatim)
- Strongest exemplars for **structure, statistical candor, and academic precision** are `prata2024` (*Artif. Intell. Rev.* 57:116) and `chen2026` (arXiv:2508.04975v2), followed by `staffini2022` (*Front. Artif. Intell.* 5:837596). They lead with clear research questions, isolate evaluation protocols before reporting model rankings, place vector/high-DPI figures close to their analytical prose, report negative/mixed findings explicitly (e.g., negative Pearson ICs, ensemble failure, split sensitivity), and accompany comparisons with formal hypothesis tests.
- Weak papers exhibit common editorial defects: mixing abstract claims with conflicting tables (`shrivastav2022`, `parker2025`, `singh2022`, `kulkarni2025`), citing retracted papers (`kallimath2025`), copy-paste text artifacts (`ilyas2022`), broken equations (`demirel2021`, `chen2020jmo`, `zhang2025`, `parker2025`), or missing reproducibility metadata.

---

## 2. Quantified Corpus-Wide Safeguard Gaps (Word-Boundary Body Audit)

Excluding reference lists, strict `\b...\b` counts across all 20 PDF bodies show:

| Safeguard / Concept | Papers Mentioning (out of 20) | Exact Papers |
|---|---:|---|
| `cross-sectional` | 0 / 20 | None |
| `walk-forward` / `expanding window` | 0 / 20 | None |
| `rolling window` | 1 / 20 | `ijfs-13-00201` (`parker2025`) |
| `purging` / `embargo` / `survivorship` | 0 / 20 | None |
| `shap` | 0 / 20 | None |
| `newey-west` | 0 / 20 | None |
| `diebold-mariano` (ASCII hyphen) | 0 / 20 | Note: `2508.04975v2` (`chen2026`) uses **en-dash** `Diebold–Mariano` (1/20 manually verified); `frai-05-837596` (`staffini2022`) also uses DM tests |
| `benjamini` / `multiple testing` / `false discovery` | 0 / 20 | None |
| `look-ahead` | 0 / 20 | None |
| `data leakage` | 1 / 20 | `2508.04975v2` (`chen2026`) |
| `leakage` | 3 / 20 | `2508.04975v2`, `fintech-03-00029`, `ISMLA+7481` |
| `information coefficient` | 1 / 20 | `2508.04975v2` (`chen2026`, Pearson IC) |
| `rank ic` / `spearman` | 0 / 20 | None |
| `regime` | 1 / 20 | `ijfs-13-00201` (`parker2025`) |
| `transaction cost(s)` | 2 / 20 | `gujs` (`demirel2021`), `s10462` (`prata2024`); 0/20 apply statutory equity-delivery schedules |
| `sharpe` | 3 / 20 | `gujs`, `ijfs`, `s43069` (note: `s40854-023` misspells as `sharp ratio`/`share ratio`/`ASR`) |
| `nifty` / `nse` / `bse` / `india` / `indian` | 6 / 2 / 2 / 5 / 4 | `singh2022`, `barua2024`, `kallimath2025`, `kulkarni2025` are primary Indian-equity studies |

---

## 3. Complete 20-Paper Literature Comparison & Bibliographic Record

| BibTeX Key | Authors (Year) | Title & Venue | DOI / Identifier | Dataset & Scope | Models | Author-Reported Headline Results | Independently Audited Limitations |
|---|---|---|---|---|---|---|---|
| `demirel2021` | Demirel, Cam, Unlu (2021) | *Gazi Univ. J. Sci.* 34(1):63–82 | `10.35378/gujs.679103` | 42 BIST-100, 2010–2019 (2,249 d/firm) | MLP, SVM, LSTM | Close R²: MLP 0.977674, LSTM 0.978206, SVM 0.580348; Open: MLP 0.831719 | No naive baseline; invalid averaged p-values (`%` typo); zero hyperparams; GARAN/GSDHO dup; lag mismatch; Table 1 R² formula error |
| `singh2022` | G. Singh (2022) | *IJITEE* 11(3):18–28 (`2202.09359v1.pdf`) | `10.35940/ijitee.C9733.0111322` | NSE Nifty 50, 1996–2021 (6,220 d) | 8 ML models (Orange GUI) | DS-4 RMSE/R²: LR 36.865/0.999, ANN 36.865/0.999, RF 2290.890/−0.952, DT 2319.354/−1.001 | Severe same-day OHL→Close leakage; repeated k-fold CV; mislabels tree non-extrapolation as overfitting; abstract vs body split mismatch |
| `chakravorty2025` | Chakravorty & Elsayed (2025) | arXiv preprint (`2502.08728v2.pdf`, Jul. 2025) | `arXiv:2502.08728v2` (no journal DOI) | TSLA insider trades, 2020–2023 (1,997 rows) | SVM, RF, XGB, KNN, DT, K-Means | SVM-RBF 88% (28 min) to DT 68% (1 min); K-Means 73% | Undefined target/accuracy; global RFE; `Dollar Volume` leaks `Price`; `transactionDate` vs `filingDate` look-ahead; broken refs `[?]` |
| `chen2026` | Chen & Kawashima (2026) | arXiv preprint (`2508.04975v2.pdf`, Mar. 2026) | `arXiv:2508.04975v2` (no journal DOI) | 5 global large-caps, 2016–2024 + news/LLM alphas | Transformer, LSTM, RF | MSE: Transformer 0.0001–0.0004 vs LSTM 0.0009–0.0030; Pearson IC −0.0419 to +0.0551 | Level MSE w/o persistence baseline; full-dataset NER look-ahead; no raw-feature ablation; no stat test on Table 9; Alg 1 `t-1→t+1`; no costs/Sharpe |
| `shrivastav2022` | Shrivastav & Kumar (2022) | *JITR* 15(1):1–19 | `10.4018/JITR.2022010102` | NYSE KO 1-min, 2000–2008 (872,435 rows) | H2O DL, GBM, DRF, Ensemble | Table 3 DRF RMSE 0.0574 / R² 0.9999 vs Ensemble 0.1758 / 0.9992 | Catastrophic leakage: random 80/20 on `Minute→Close`; abstract falsely claims Ensemble wins |
| `chen2020jmo` | L.-P. Chen (2020) | *J. Model. Optim.* 12(2):84–99 | `10.32732/jmo.2020.12.2.84` | 4 US stocks, 2002–2020 | SVR, CNN-LSTM, LSTM | SVR MAPE 0.085–0.86; CNN-LSTM 0.55–4.17; LSTM 1.34–19.64 | Unfair feature sets (SVR 30d OHLCV vs LSTM 180d AdjC); ambiguous split; missing scaler/units/persistence; garbled Eq. (8) |
| `ilyas2022` | Ilyas et al. (2022) | *Electronics* 11(21):3588 | `10.3390/electronics11213588` | AAPL, 2021 (~251 d) + Twitter | RNN, GRU, FMHP | RNN+GRU+FMHP+Sent acc 70.88%, MAPE 0.1, RMSE 0.04 | Two-sided HP/FMHP pre-split look-ahead; tiny 1-yr sample; broken metric scales; copy-paste "depressed individuals" text |
| `barua2024` | Barua et al. (2024) | *FinTech* 3(4):551–568 | `10.3390/fintech3040029` | HDFC, TCS, ICICI, Reliance, Nifty 50 (2016–2021) | 5 DL models | Negative R² on all 5 models for TCS (−1.79 to −0.05) and Nifty 50 (−1.94 to −0.04) | Future-using linear interpolation; pre-split scaling; identical RNN/LSTM rows in Tables 3 & 4; copied MAPEs; missing lookback/horizon |
| `staffini2022` | Staffini (2022) | *Front. Artif. Intell.* 5:837596 | `10.3389/frai.2022.837596` | 10 FTSE MIB, 2005–2021 (4,149 d/stock) | WGAN-GP DCGAN, baselines | 1d MAPE 1.55–2.69%; 5d 2.28–5.88%; DM rejected 40/40 (1d), 38/40 (5d) | No persistence baseline; 80/20 chosen via EXO test set (60/40 collapses to 54.73% MAPE); unconfirmed train-only scaling; `sgn` zero-gradient |
| `naufal2023` | Naufal & Wibowo (2023) | *IJETT* 71(6):126–133 | `10.14445/22315381/IJETT-V71I6P215` | TSLA, GOOG, TWTR, 2017–2022 (1,258 d) | CNN-LSTM-GRU | 1d avg MAE 4.528 USD vs 30d 5.717 USD | No persistence baseline; `kernel=1` Conv1D + MaxPool; contradictory 72/8/20 vs 70/20/10 split; TSLA scale dominates mean |
| `parker2025` | Parker, Ghahremani, Shiaeles (2025) | *Int. J. Financial Stud.* 13(4):201 | `10.3390/ijfs13040201` | 5 indices + AMZN, 2017–2022 (1,510 d) | ARIMA+RF+LSTM+GRU+Xfm → XGB | Table 5 R² 0.9632–0.9874, DA 0.84–0.92, TPA 0.68–0.87 | Abstract vs Table 5 R² mismatch (`0.9735–0.9905`); no OOF stack; removing ARIMA raises R² on 4/6; Table 1 DJI dup DAX; Eq. 17 bug |
| `kallimath2025` | Kallimath, Darapaneni, Paduri (2025; hdr 2024) | *EAI Endorsed Trans. ISMLA* 1:7481 | `10.4108/eetismla.7481` | NSE Nifty 50 Kaggle options + spot | DL (sparse details) | Image-only Figs. 6–15 (zero numeric tables) | Zero numbers in text/tables; contemporaneous options→spot parity risk; cites retracted paper `[1]`; missing dates/hyperparams |
| `prata2024` | Prata et al. (2024) | *Artif. Intell. Rev.* 57:116 | `10.1007/s10462-024-10715-4` | FI-2010, LOB-2021/2022 (`LOBCAST`) | 15 DL + 2 Ens. + RF/XGB | BINCTABL F1: 87.7% (FI-2010) → 63.5% (LOB-2021) → 60.4% (LOB-2022); ensembles fail | Minor train+val z-score fit, 10-day windows, `METALOB` split on test set, zero fees |
| `shen2020` | Shen & Shafiq (2020) | *J. Big Data* 7:66 | `10.1186/s40537-020-00333-6` | 3,558 China A-shares, 2018 → Q1 2019 | LR, SVM, RF, LSTM + FE/RFE/PCA | 93.25% acc (even LR/SVM ≈90%) | Massive overlap leakage (`close(t) vs close(t-10)` from `t-1` oscillators); `TPR+FPR=1.00` bug; invalid R²-as-acc Table 8 |
| `zhang2025` | Zhang et al. (2025) | *J. Big Data* 12:74 | `10.1186/s40537-025-01127-4` | 5 SSE stocks (1998–2024) | VMD + TMFG + LSTM | R² 0.9780–0.9966 | Severe look-ahead: full-series VMD pre-split + 5-neighbor bidir. imputation; unstated TMFG split; winner typo; broken Eq. 10 |
| `gunduz2021` | Gunduz (2021) | *Financial Innovation* 7:28 | `10.1186/s40854-021-00243-3` | 8 BIST-30 banks hourly, 2011–2015 | VAE + RFE + LSTM-attn | `allstock_own` acc 0.685, `allstock_VAE` 0.676, F1 0.585 | 30 vs 188 = 84% fewer (claims 16.67%); unstated scaling/VAE/RFE fit scope; non-chrono k-fold tuning; no costs |
| `long2024` | Long et al. (2024) | *Financial Innovation* 10:48 | `10.1186/s40854-023-00519-w` | 37 SSE-50 (2018–2020) + 496k news | MVL-SVM (MKL) | 87.9% acc; Sharpe 10.43 (zero costs) | Global χ², TF-IDF & max-abs scaling; zero-latency close-to-close execution; Table 2 mean < min; Table 19 AV=AR copy bug |
| `phuoc2024` | Phuoc et al. (2024) | *Humanit. Soc. Sci. Commun.* 11:393 | `10.1057/s41599-024-02807-x` | VN-Index + 30 VN-30 (to Apr 2021) | 4-layer LSTM | PNJ 97.7%, NVL 78.9% vs broken 93% limit baseline | MAE formula mislabeled accuracy; `EarlyStopping` on train loss; survivorship bias; mismatched glaucoma citation |
| `kulkarni2025` | Kulkarni et al. (2025) | *SN Comput. Sci.* 6:335 | `10.1007/s42979-025-03848-y` | BSE India (unnamed ticker), 2010–2021 | TS, MLP, LSTM, SVR, RF, XGB | Table 11 RMSE 0.6–2.8 vs 14.5–249.7 | Scale mismatch across model families; MLP vs XGB winner contradiction; fractional lags 0.5/1.5; no multi-horizon tests |
| `namdari2021` | Namdari & Durrani (2021) | *Oper. Res. Forum* 2:38 | `10.1007/s43069-021-00071-2` | 578 NASDAQ tech + `^IXIC` (1992–2018) | NARX-MLP | Dir acc 70.36%, R = 0.99708 | Severe look-ahead: FY2017 ratios applied to 2013–2018 test set; misreads ACF decay as stationarity; unsupported B&H claims |

### Bibliographic Verification Notes
- No DOIs were fabricated. The two arXiv preprints (`chakravorty2025`, `chen2026`) have no peer-reviewed journal DOI and are cited accurately as `@misc` with arXiv identifiers and URLs.
- `kallimath2025` carries a volume header dated 2024 in the PDF while published February 2025; both are noted in `references.bib`.
- All 26 entries in `my_rp/ieee_paper_final/references.bib` are cited in `main.tex` with zero BibTeX warnings.
