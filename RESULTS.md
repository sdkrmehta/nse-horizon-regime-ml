# Results & Insights Log

> Comprehensive experimental results, validation audits, economic backtests, and feature explainability logs across all 11 research phases.  
> **Status**: Phases 1–11 (Legacy Pre-Fix Archive) + **Phases 12–14 (Upgraded v2 Suite)** + **Phase 15 (Post-Audit Re-Evaluation: Corrected 28 bps Costs, BH-FDR, DSR, `^NSEI` Survivorship Gap, v2 Regime/Horizon & RQ4 Ablation — Authoritative!)**  
> **Market**: National Stock Exchange of India (NSE) | **Universe**: 15 Top Large Caps + Nifty 50 (`^NSEI`)

> [!IMPORTANT]
> **Audit Notice (2026-12):** Phases 5–11 below preserve the original **pre-fix** 44-feature logs (`artifacts/kaggle/`), and Phases 12–14 initially quoted `13/25 bps` zero-brokerage costs *before* correcting NSE equity delivery STT to **both buy and sell legs (`0.10%` each = `20 bps` RT STT alone)**. See **[Phase 15](#phase-15-post-audit-re-evaluation-corrected-28-bps-costs-bh-fdr-dsr--rq4-ablation)** and the updated Key Insights / RQ / Hypothesis verdicts at the bottom for the **authoritative, verified numbers** (`23 bps` statutory / **`28 bps` effective RT**, `rf = 6%`, BH-FDR across 96 tests, DSR, `^NSEI` benchmark, and direct RQ4 leakage ablation).

---

## Table of Contents
- [Phase 1: Data Audit Results](#phase-1-data-audit-results)
- [Phase 2: Feature & Target Audit](#phase-2-feature--target-audit)
- [Phase 3: Regime Analysis](#phase-3-regime-analysis)
- [Phase 4: Validation Framework Audit](#phase-4-validation-framework-audit)
- [Phase 5: ML Model Results](#phase-5-ml-model-results)
- [Phase 6: LSTM Results](#phase-6-lstm-results)
- [Phase 7: Trading & Backtest Results](#phase-7-trading--backtest-results)
- [Phase 8: Robustness & Sensitivity](#phase-8-robustness--sensitivity)
- [Phase 9: Feature Importance & Stability](#phase-9-feature-importance--stability)
- [Phase 10: Final Summary](#phase-10-final-summary)
  - [Figures Gallery](#figures-generated-resultsfigures)
- [Phase 11: Regression Metrics](#phase-11-regression-metrics)
- [Phase 12: Audit Fixes, Upgraded 75-Feature Pipeline & Notebook 05 Results](#phase-12-audit-fixes-upgraded-75-feature-pipeline--notebook-05-results)
- [Phase 13: Notebook 04 Neural Sequence Models & Cross-Family Ensemble](#phase-13-notebook-04-neural-sequence-models--cross-family-ensemble)
- [Key Insights](#key-insights)
- [Research Question Answers](#research-question-answers)
- [Hypothesis Test Results](#hypothesis-test-results)

---

## Phase 1: Data Audit Results

| Item | Value |
|------|-------|
| Data source | Yahoo Finance (yfinance) |
| Market | Indian Equity — NSE exclusively |
| Universe | 15 large-cap NSE stocks + Nifty 50 index |
| Date range | 2015-01-01 → 2025-06-27 |
| Total trading days per stock | 2,589 (index: 2,581) |
| Total rows (combined) | 41,416 |
| Currency | INR |
| Timezone | IST (UTC+5:30) |
| Missing sessions | 0 |
| Duplicates found | 0 |
| NaN values | 0 |
| Negative prices | 0 |
| Zero-volume days | 15 stock rows (`MARUTI.NS` `2015-08-12` + 14/15 stocks on `2025-03-18` Yahoo Finance stale-bar glitch, excl. `ITC.NS`); 28 for index (expected) |
| Corporate action signals | Varies: INFY(12), ITC(16), LT(10), SBIN(6), HDFCBANK(4) — all expected dividends/splits |
| Data quality verdict | **Superseded by Phase 15 audit** — Yahoo `2025-03-18` stale-bar glitch creates 910 OOS NaN volume-feature cells (`max|ΔIC| = 0.00501` excl. glitch) |

### Stock Universe

| Ticker | Company | Sector | Close Range (₹) |
|--------|---------|--------|-----------------|
| RELIANCE.NS | Reliance Industries | Energy | 185 – 1,601 |
| TCS.NS | Tata Consultancy Services | IT | 1,051 – 4,554 |
| HDFCBANK.NS | HDFC Bank | Banking | 236 – 1,011 |
| INFY.NS | Infosys | IT | 437 – 2,000 |
| ICICIBANK.NS | ICICI Bank | Banking | 166 – 1,462 |
| HINDUNILVR.NS | Hindustan Unilever | FMCG | 756 – 3,029 |
| ITC.NS | ITC Limited | FMCG | 142 – 503 |
| SBIN.NS | State Bank of India | Banking (PSU) | 151 – 906 |
| BHARTIARTL.NS | Bharti Airtel | Telecom | 257 – 2,027 |
| LT.NS | Larsen & Toubro | Engineering | 702 – 3,947 |
| KOTAKBANK.NS | Kotak Mahindra Bank | Banking | 120 – 454 |
| AXISBANK.NS | Axis Bank | Banking | 303 – 1,317 |
| BAJFINANCE.NS | Bajaj Finance | NBFC | 34 – 961 |
| MARUTI.NS | Maruti Suzuki | Automobile | 3,237 – 13,496 |
| WIPRO.NS | Wipro | IT | 81 – 361 |
| ^NSEI | Nifty 50 Index | Benchmark | 6,971 – 26,216 |

---

## Phase 2: Feature & Target Audit
*Status: Completed*

### Target Construction

| Item | Value |
|------|-------|
| Price column used | Adj Close (split/dividend adjusted) |
| Classification threshold | 0 (fixed before experimentation) |

| Target | Valid Samples | % Up | % Down | Mean Return | Std |
|--------|--------------|------|--------|-------------|-----|
| fwd_return_1d | 38,820 | 51.1% | 49.0% | 0.0007 | 0.0177 |
| fwd_return_5d | 38,760 | 53.8% | 46.3% | 0.0036 | 0.0390 |

**Validation**: All spot checks passed  | Label distribution balanced 

### Feature Engineering

| Item | Value |
|------|-------|
| Total features | 44 |
| Feature families | 6 (Returns, Trend, Momentum, Volatility, Volume, Calendar) |
| Leakage audit | **PASSED**  — no feature correlated >0.90 with target |
| Warm-up NaN rows | 787 (~49 per stock, due to 50-day SMA window) |
| Output dataset | 41,416 rows × 56 columns |

| Family | Count | Features |
|--------|-------|----------|
| Returns | 5 | return_1d, return_2d, return_5d, return_10d, return_20d |
| Trend | 14 | SMA/EMA (5,10,20,50), price/SMA ratios, SMA crossovers |
| Momentum | 8 | RSI-14, ROC (5,10,20), Williams %R, MACD line/signal/histogram |
| Volatility | 7 | Rolling std (5,10,20d), realized vol, ATR-14, BB width, HL range |
| Volume | 8 | Volume change, SMA (5,10,20), relative volume, volume trend |
| Calendar | 2 | Day of week, month |

---

## Phase 3: Regime Analysis
*Status: Completed*

**Method**: 20-day rolling realized volatility → 33rd/67th percentile quantile thresholds (training data only)

### Thresholds Per Split (Training-Window Only)

| Split | Training Period | Low Threshold | High Threshold |
|-------|----------------|---------------|----------------|
| split_1 | 2015–2019 | 0.1993 | 0.2676 |
| split_2 | 2015–2020 | 0.2052 | 0.2839 |
| split_3 | 2015–2021 | 0.2056 | 0.2840 |
| split_4 | 2015–2022 | 0.2067 | 0.2828 |
| split_5 | 2015–2023 | 0.1982 | 0.2726 |
| split_6 | 2015–2024 | 0.1973 | 0.2689 |

> Thresholds are stable across splits (low: 0.197–0.207, high: 0.268–0.284) ✓

### Test Period Regime Distribution

| Split | Test Year | Low % | Medium % | High % | Key Observation |
|-------|-----------|-------|----------|--------|-----------------|
| 1 | 2020 | 12.7% | 20.8% | **66.6%** | COVID crash → dominated by high vol |
| 2 | 2021 | 31.3% | 35.4% | 33.3% | Balanced — post-COVID recovery |
| 3 | 2022 | 28.2% | **43.2%** | 28.7% | Medium-dominated — rate hike uncertainty |
| 4 | 2023 | **77.6%** | 18.8% | 3.7% | Very calm year for Indian market |
| 5 | 2024 | 38.1% | **41.2%** | 20.7% | Mixed — election year volatility |
| 6 | 2025 (H1) | 39.3% | 35.8% | 24.9% | Moderate conditions |

---

## Phase 4: Validation Framework Audit
*Status: Completed*

| Item | Value |
|------|-------|
| Window strategy | Expanding (2015 always included in training) |
| Split × horizon combinations | 12 (6 splits × 2 horizons) |
| Purge method | Remove training rows whose h-day label window overlaps test period |
| Embargo | 5 trading days beyond purge cutoff (pre-specified) |
| Scaler | StandardScaler — fit on training data only |
| Inf/NaN handling | Replaced at feature source, then fillna(0) for scaler |
| Leakage audit | **12/12 PASSED ✓** |

### Per-Split Training / Test Sizes

> **Note (2026-12-20 Audit):** The table below reflects the *patched* `src/walk_forward_validation.py` specification; the saved legacy Track B Kaggle archives (`artifacts/kaggle/`) actually had **zero purge and zero embargo** (`split_1` `train_rows = 18,435` for both `1d` and `5d`). See **Phase 15** for authoritative audited figures.

| Split | Horizon | Train Rows | Purged | Embargo | Test Rows | Test % Up |
|-------|---------|-----------|--------|---------|-----------|-----------|
| split_1 | 1d | 18,390 | 0 | 0 | 3,765 | 52.7% |
| split_1 | 5d | 18,375 | 75 | 75 | 3,765 | 54.4% |
| split_2 | 1d | 22,200 | 0 | 0 | 3,720 | 51.3% |
| split_2 | 5d | 22,140 | 60 | 60 | 3,720 | 53.7% |
| split_3 | 1d | 25,920 | 0 | 0 | 3,720 | 51.8% |
| split_3 | 5d | 25,860 | 60 | 60 | 3,720 | 53.0% |
| split_4 | 1d | 29,640 | 0 | 0 | 3,675 | 52.0% |
| split_4 | 5d | 29,580 | 60 | 60 | 3,675 | 56.3% |
| split_5 | 1d | 33,315 | 0 | 0 | 3,690 | 50.7% |
| split_5 | 5d | 33,255 | 60 | 60 | 3,690 | 53.3% |
| split_6 | 1d | 37,005 | 0 | 0 | 1,830 | 50.2% |
| split_6 | 5d | 36,945 | 60 | 60 | 1,830 | 50.8% |

> Purge is 0 for 1-day horizon because a 1-day label window never crosses into test. For 5-day horizon, ~60 rows (~4 trading days × 15 stocks) are purged per split — exactly as expected.

---

## Phase 5: ML Model Results
*Status: Completed — Artifacts in `artifacts/kaggle/tabular_ml_models/`*

### Mean Accuracy (averaged over 6 splits)

| Model | 1-day | 5-day | vs Naive (1d) | vs Naive (5d) |
|-------|-------|-------|--------------|--------------|
| **Naive Baseline** | 0.5132 | 0.5358 | — | — |
| Logistic Regression | 0.4993 | 0.4929 | -0.0139 | -0.0429 |
| Random Forest | 0.5077 | 0.5044 | -0.0055 | -0.0314 |
| **XGBoost** | **0.5125** | **0.5192** | **-0.0007** | **-0.0166** |

> **Key finding**: No ML model consistently beats the Naive baseline on raw accuracy. XGBoost is closest. This is consistent with the efficient market hypothesis for liquid Indian large-caps. *(Supports H4 — predictive superiority ≠ trading superiority)*

### Mean ROC-AUC (averaged over 6 splits)

| Model | 1-day | 5-day |
|-------|-------|-------|
| Naive | 0.5000 | 0.5000 |
| Logistic Regression | 0.5060 | 0.4955 |
| Random Forest | 0.5138 | 0.5118 |
| **XGBoost** | **0.5174** | **0.5176** |

> XGBoost has the best AUC on both horizons — meaning it produces better **probability rankings** even if raw accuracy is close to Naive.

### Per-Split Model Ranking (by accuracy)

| Split | Test Year | 1-day Winner | 5-day Winner |
|-------|-----------|-------------|-------------|
| split_1 | 2020 (COVID) | Naive | Naive |
| split_2 | 2021 | Naive | Naive |
| split_3 | 2022 | Naive | Naive |
| split_4 | 2023 | **XGB** (0.5263) | Naive |
| split_5 | 2024 | RF (0.5103) | Naive |
| split_6 | 2025 H1 | **RF** (0.5246) | **RF** (0.5497) |

> Model ranking shifts across test periods — supports **H2** (ranking changes across time) and **RQ2**. RF improves in later splits as training data grows.

### Per-Regime Accuracy — XGBoost (mean across splits)

| Regime | 1-day | 5-day | Best Model (1d) | Best Model (5d) |
|--------|-------|-------|----------------|----------------|
| Low vol | 0.5075 | 0.5070 | RF (0.5112) | Naive (0.5270) |
| Medium vol | **0.5170** | **0.5134** | XGB (0.5170) | XGB (0.5135) |
| High vol | 0.5101 | 0.5037 | Naive (0.5271) | Naive (0.5392) |

> In **high volatility** (COVID etc.), Naive dominates — market is directionally trending. In **medium volatility**, XGB is most competitive. This supports **RQ1** (performance differs across regimes).

### Interpretation Notes
- All models are near 50% accuracy — Indian large-cap stocks are highly efficient
- XGBoost shows strongest **probability calibration** (AUC) — useful for portfolio sizing in Phase 7 (Trading)
- RF improves in later splits (more training data) — supports expanding-window design choice
- LogReg underperforms even Naive — linear relationships are not predictive here

---

## Phase 6: LSTM Results
*Status: Completed — Artifacts in `artifacts/kaggle/lstm_sequence_models/`*

**Architecture**: LSTM(64) → Dropout(0.3) → LSTM(32) → Dropout(0.2) → Dense(16, relu) → Dense(1, sigmoid)  
**Sequence**: 20-day lookback | Epochs: 8–17 (early stopping, patience=7) | Batch: 256

### All 5 Models — Mean Accuracy (averaged over 6 splits)

| Model | 1-day | 5-day | Rank 1d | Rank 5d |
|-------|-------|-------|---------|---------|
| **Naive Baseline** | **0.5132** | **0.5358** | 1 | 1 |
| XGBoost | 0.5125 | 0.5192 | 2 | 2 |
| **LSTM** | **0.5052** | **0.5250** | 4 | 3 |
| Random Forest | 0.5077 | 0.5044 | 3 | 4 |
| Logistic Regression | 0.4993 | 0.4929 | 5 | 5 |

### All 5 Models — Mean ROC-AUC

| Model | 1-day | 5-day |
|-------|-------|-------|
| XGBoost | **0.5174** | **0.5176** |
| Random Forest | 0.5138 | 0.5118 |
| Logistic Regression | 0.5060 | 0.4955 |
| Naive | 0.5000 | 0.5000 |
| **LSTM** | 0.5019 | 0.4892 |

> **Key finding**: LSTM AUC is weakest of all models — below even Naive on 5-day horizon. Despite good recall, LSTM is heavily biased toward predicting UP (recall ~0.65–0.98, precision ~0.50–0.56), which inflates accuracy without genuine skill.

### LSTM Per-Split Detail

| Split | Test Year | h=1d Acc | h=1d AUC | h=5d Acc | h=5d AUC | Epochs (1d/5d) |
|-------|-----------|---------|---------|---------|---------|----------------|
| split_1 | 2020 | 0.5020 | 0.5003 | 0.5299 | 0.4738 | 11 / 10 |
| split_2 | 2021 | 0.5022 | 0.4974 | 0.5202 | 0.4621 | 15 / 11 |
| split_3 | 2022 | 0.5169 | 0.5058 | 0.5091 | 0.4885 | 8 / 10 |
| split_4 | 2023 | 0.5140 | 0.5241 | 0.5467 | 0.4923 | 17 / 12 |
| split_5 | 2024 | 0.4897 | 0.4811 | 0.5306 | 0.4993 | 12 / 8 |
| split_6 | 2025 H1 | 0.5066 | 0.5028 | 0.5137 | 0.5189 | 16 / 15 |

### LSTM Per-Regime Accuracy (mean across splits)

| Regime | 1-day | 5-day |
|--------|-------|-------|
| Low vol | 0.5026 | 0.5208 |
| Medium vol | 0.4978 | 0.5053 |
| High vol | 0.5077 | **0.5272** |

> LSTM performs relatively better in **high volatility** regimes — this may reflect the LSTM's ability to capture trend momentum during extreme market moves.

### Interpretation Notes
- LSTM recall is very high (0.65–0.98) but precision is low (~0.50–0.56) → model is bullishly biased — predicts UP far more than DOWN
- This UP-bias is common in small LSTMs trained on bull-market-dominated data (2015–2025 NSE was largely bullish)
- For **trading** (Phase 7), a bullish-biased model is not necessarily bad — needs evaluation with actual returns
- Early stopping fired early (8–17 epochs out of 50 max) — model converges fast but doesn't overfit meaningfully
- val_loss stuck near 0.69 across all splits (close to binary cross-entropy for random predictions) — confirms limited predictive signal

---


## Phase 7: Trading & Backtest Results
*Status: Completed — Implementation in `src/portfolio_backtest.py` (Long-only equal-weight, 20 bps RT + 5 bps slippage)*

### Buy-and-Hold Benchmark (equal-weight NSE universe)

| Test Year | CAGR | Sharpe | Max DD |
|-----------|------|--------|--------|
| 2020 (COVID) | 21.70% | 0.77 | -37.60% |
| 2021 | 30.74% | 1.76 | -9.29% |
| 2022 | 7.69% | 0.51 | -14.90% |
| 2023 | 19.89% | 1.90 | -6.64% |
| 2024 | 12.71% | 0.94 | -9.45% |
| 2025 H1 | 18.19% | 1.23 | -7.61% |
| **Mean** | **18.49%** | **1.19** | **-14.25%** | *(Corrected 2026-12-20: prior `-15.91%` was an arithmetic error.)*

### Gross & Net CAGR — 1-day Horizon (mean across 6 splits)

| Model | Gross CAGR | Net CAGR | Gross Sharpe | Max DD | Cost Drag |
|-------|-----------|---------|-------------|--------|-----------|
| XGB | 26.36% | 13.03% | 1.44 | -14.87% | 13.34 pp |
| RF | 24.53% | 14.27% | 1.33 | -16.44% | 10.26 pp |
| **Naive** | **18.46%** | **18.29%** | **1.18** | **-14.25%** | 0.17 pp |
| LSTM | 15.80% | 13.68% | 1.02 | -16.25% | 2.12 pp |
| LogReg | 13.82% | 5.04% | 0.85 | -15.32% | 8.77 pp |

> **Key finding (H4 confirmed)**: XGB has highest gross return (26.4%) but after 13.3 pp cost drag its **net CAGR (13%) falls below Naive (18.3%)**. High signal frequency = high turnover = transaction costs destroy apparent alpha.

### Gross & Net CAGR — 5-day Horizon (mean across 6 splits)

| Model | Gross CAGR | Net CAGR | Gross Sharpe | Max DD | Cost Drag |
|-------|-----------|---------|-------------|--------|-----------|
| **Naive** | **20.02%** | **19.85%** | **2.71** | **-2.40%** | 0.17 pp |
| LSTM | 19.09% | 18.01% | 2.56 | -2.40% | 1.08 pp |
| XGB | 9.20% | 7.53% | 1.50 | -3.29% | 1.68 pp |
| LogReg | -14.94% | -16.52% | -1.98 | -4.55% | 1.58 pp |
| RF | -17.31% | -18.55% | -2.24 | -5.82% | 1.24 pp |

> On 5-day horizon LSTM (18% net) nearly matches Naive (19.9%). RF and LogReg are deeply negative — their 5-day predictions systematically fade momentum.

### Times a Model Beats B&H (net CAGR across 6 splits)

| Model | 1-day | 5-day |
|-------|-------|-------|
| Naive | 0 / 6 | 5 / 6 |
| LSTM | 1 / 6 | 4 / 6 |
| RF | 2 / 6 | 0 / 6 |
| XGB | 1 / 6 | 1 / 6 |
| LogReg | 0 / 6 | 0 / 6 |

### Per-Split Winner — 1-day Net CAGR

| Split | Winner | Net CAGR | vs B&H |
|-------|--------|---------|--------|
| 2020 (COVID) | RF | +37.95% | +16.25 pp  |
| 2021 | LSTM | +30.85% | +0.11 pp  |
| 2022 | Naive | +7.56% | -0.13 pp  |
| 2023 | RF | +24.10% | +4.21 pp  |
| 2024 | Naive | +12.57% | -0.14 pp  |
| 2025 H1 | Naive | +17.73% | -0.46 pp  |

### Hypothesis Verdicts from Backtest

| Hypothesis | Evidence | Verdict |
|-----------|---------|---------|
| **H4**: Best predictive ≠ best trading | XGB best AUC but #4 net CAGR on 1d; Naive wins net despite worst AUC |  Confirmed |
| **RQ5**: Predictive superiority → trading superiority? | No — high-turnover models eaten by 20 bps costs |  Answered: No |
| **H2**: Ranking changes by horizon | RF best 1d gross but worst 5d; rank reversal confirmed |  Confirmed |
| AUC rank (1d): XGB>RF>LR>LSTM>Naive | Net CAGR rank (1d): Naive>RF>LSTM>XGB>LR | Full rank reversal |

- 5-day horizon is far more cost-efficient (drag ~1 pp vs 8-13 pp) due to fewer rebalances
- High vol regime (COVID 2020): RF outperforms dramatically — trending markets reward momentum trees
- LSTM UP-bias becomes an accidental advantage on 5-day horizon (rides NSE bullish drift)

---

## Phase 8: Robustness & Sensitivity
*Status: Completed — Implementation in `src/robustness_analysis.py`*

### A. Transaction Cost Sensitivity — Mean Net CAGR by RT Cost (bps)

**1-day horizon:**

| Model | 0 bps | 5 bps | 10 bps | 20 bps (base) | 30 bps | 50 bps |
|-------|-------|-------|--------|----------------|--------|--------|
| XGB | 26.4% | 23.6% | 20.8% | 15.6% | 10.5% | **1.1%** |
| RF | 24.5% | 22.4% | 20.3% | 16.2% | 12.2% | 4.7% |
| **Naive** | **18.5%** | **18.4%** | **18.4%** | **18.3%** | **18.3%** | **18.1%** |
| LSTM | 15.8% | 15.4% | 14.9% | 14.1% | 13.3% | 11.6% |
| LogReg | 13.8% | 12.0% | 10.2% | 6.6% | 3.2% | -3.3% |

**5-day horizon:**

| Model | 0 bps | 5 bps | 10 bps | 20 bps (base) | 30 bps | 50 bps |
|-------|-------|-------|--------|----------------|--------|--------|
| **Naive** | **20.0%** | **19.9%** | **19.7%** | **19.3%** | **19.0%** | **18.3%** |
| LSTM | 19.1% | 18.0% | 16.9% | 14.8% | 12.8% | 8.8% |
| XGB | 9.2% | 7.5% | 5.9% | 2.6% | -0.5% | -6.5% |
| RF | -17.3% | -18.6% | -19.8% | -22.2% | -24.6% | -29.0% |
| LogReg | -14.9% | -16.5% | -18.1% | -21.1% | -24.0% | -29.6% |

> **Key finding**: Naive is essentially **cost-immune** (only 0.17 pp drag at 20 bps) because it rarely changes positions. XGB breaks even at ~48 bps on 5d, ~52 bps on 1d. LogReg turns negative even at 30 bps (1d).

### B. Regime-Conditional Model Selection vs Global (RQ3 / H3)

Strategy: pick the model with best historical training-regime accuracy for each test-day regime.

| Split | Conditional CAGR | XGB Global | Naive Global | vs XGB | vs Naive |
|-------|----------------|-----------|-------------|--------|----------|
| 2021 | 25.5% | 15.6% | 30.6% | +9.9 pp | -5.1 pp |
| 2022 | 7.6% | 4.1% | 7.6% | +3.5 pp | ±0.0 pp |
| 2023 | 19.5% | 20.7% | 19.8% | -1.2 pp | -0.3 pp |
| 2024 | 11.3% | 12.9% | 12.6% | -1.6 pp | -1.3 pp |
| 2025 H1 | 16.9% | 0.2% | 17.8% | +16.7 pp | -0.9 pp |
| **Mean** | **16.2%** | **10.7%** | **17.7%** | **+5.5 pp** | **-1.5 pp** |

> **Regime routing mostly selected Naive** (Low/High vol) and XGB/RF (Medium vol), resulting in conditional CAGR close to Naive. H3 is **partially supported**: regime-conditional beats XGB global (+5.5 pp) but falls slightly short of Naive (-1.5 pp). Naive's low turnover makes it hard to beat economically.

### C. Prediction Stability Across Splits (all 10 model × horizon)

| Model | h | Acc Mean | Acc Std | CV% | Acc Min | Acc Max | AUC Mean | AUC Std |
|-------|---|---------|--------|-----|---------|---------|---------|--------|
| **XGB** | **1** | **0.5125** | **0.0075** | **1.46%** | 0.5054 | 0.5263 | **0.5174** | **0.0053** |
| Naive | 1 | 0.5132 | 0.0077 | 1.50% | 0.5016 | 0.5206 | 0.5000 | 0.0000 |
| LogReg | 1 | 0.4993 | 0.0075 | 1.51% | 0.4882 | 0.5089 | 0.5060 | 0.0112 |
| RF | 1 | 0.5077 | 0.0123 | 2.42% | 0.4932 | 0.5246 | 0.5138 | 0.0149 |
| LSTM | 1 | 0.5052 | 0.0098 | 1.93% | 0.4897 | 0.5169 | 0.5019 | 0.0139 |
| XGB | 5 | 0.5192 | 0.0124 | 2.38% | 0.5000 | 0.5347 | 0.5176 | 0.0083 |
| Naive | 5 | 0.5358 | 0.0180 | 3.36% | 0.5077 | 0.5627 | 0.5000 | 0.0000 |
| LSTM | 5 | 0.5250 | 0.0136 | 2.60% | 0.5091 | 0.5467 | 0.4892 | 0.0198 |
| RF | 5 | 0.5044 | 0.0306 | 6.08% | 0.4693 | 0.5497 | 0.5118 | 0.0337 |
| **LogReg** | **5** | **0.4929** | **0.0320** | **6.48%** | 0.4558 | 0.5312 | 0.4955 | 0.0389 |

> XGB is the **most stable on 1d** (CV 1.46%). LogReg and RF on 5d horizon are most volatile (CV ~6%). High CV confirms near-random models produce noisy estimates that change materially across time periods — supporting H5.



### D. Model Ranking Stability — Kendall's W

| Horizon | Kendall's W | chi² | p-value | Interpretation |
|---------|------------|------|---------|----------------|
| 1-day | 0.2778 | 6.67 | 0.155 | **Weak agreement** (ranking unstable) |
| 5-day | 0.3444 | 8.27 | 0.082 | **Weak agreement** (near-significant) |

> Kendall's W < 0.5 for both horizons → **model ranking is unstable across splits** (not significant at p<0.05). No single model dominates consistently — confirms H2 and raises caution about any single-period "winner."

### Summary of Robustness Findings

| Question | Finding |
|---------|---------|
| Is Naive's lead robust to costs? |  Yes — insensitive from 0 to 50 bps |
| Does XGB survive higher costs? |  No — breaks even at ~50 bps (1d), negative at 30 bps (5d) |
| Does regime-routing beat Naive? |  Partially — beats XGB global, misses Naive by ~1.5 pp |
| Are model rankings stable? |  No — W=0.28/0.34, p>0.08, weak concordance |
| Most stable predictor? | XGB (CV 1.5%) — but also most cost-sensitive |

---


## Phase 9: Feature Importance & Stability
*Status: Completed — Implementation in `src/shap_explainability.py` (TreeExplainer on 12 XGBoost models)*

> **Deviation from protocol**: SHAP run locally (not Kaggle). Dataset fits in memory and training is fast (~68s total for 12 models). Assumption logged in src/shap_explainability.py docstring.

### Top-15 Features — 1-day Horizon (mean |SHAP| across 6 splits)

| Rank | Feature | Mean \|SHAP\| | Family |
|------|---------|---------------|--------|
| 1 | **return_2d** | 0.06467 | Returns |
| 2 | **hl_range_pct** | 0.05091 | Volatility |
| 3 | **month** | 0.04979 | Calendar |
| 4 | return_1d | 0.03779 | Returns |
| 5 | return_20d | 0.03703 | Returns |
| 6 | sma_5_20_ratio | 0.03424 | Trend |
| 7 | price_sma_ratio_20 | 0.03257 | Trend |
| 8 | price_sma_ratio_10 | 0.03249 | Trend |
| 9 | price_sma_ratio_5 | 0.03133 | Trend |
| 10 | relative_volume_10 | 0.02940 | Volume |
| 11 | macd_signal | 0.02923 | Momentum |
| 12 | macd_histogram | 0.02865 | Momentum |
| 13 | return_5d | 0.02642 | Returns |
| 14 | atr_14 | 0.02546 | Volatility |
| 15 | volume_change_1d | 0.02539 | Volume |

### Top-15 Features — 5-day Horizon (mean |SHAP| across 6 splits)

| Rank | Feature | Mean \|SHAP\| | Family |
|------|---------|---------------|--------|
| 1 | **month** | 0.11424 | Calendar |
| 2 | **atr_14** | 0.06065 | Volatility |
| 3 | volume_sma_20 | 0.04764 | Volume |
| 4 | macd_histogram | 0.04653 | Momentum |
| 5 | volatility_10d | 0.04459 | Volatility |
| 6 | volatility_20d | 0.04333 | Volatility |
| 7 | volume_sma_10 | 0.04331 | Volume |
| 8 | sma_5_20_ratio | 0.04292 | Trend |
| 9 | macd_signal | 0.04104 | Momentum |
| 10 | williams_r_14 | 0.04019 | Momentum |
| 11 | price_sma_ratio_20 | 0.03926 | Trend |
| 12 | sma_50 | 0.03821 | Trend |
| 13 | price_sma_ratio_50 | 0.03646 | Trend |
| 14 | bb_width_20 | 0.03482 | Volatility |
| 15 | return_20d | 0.03466 | Returns |

### Feature Ranking Stability Across Splits

| Horizon | Mean Pairwise Spearman r | Kendall's W | chi² | p-value | Interpretation |
|---------|------------------------|------------|------|---------|----------------|
| **1-day** | **0.8247** | **0.8601** | 221.91 | **< 0.001** | **Strong stability** |
| **5-day** | **0.7816** | **0.8242** | 212.65 | **< 0.001** | **Strong stability** |

> **RQ6 answered**: Feature rankings are **highly stable** across all 6 retraining windows (W ≈ 0.82–0.86, p < 0.001). This is a strongly positive finding — the XGBoost model learns consistent signals regardless of the training period.

#### Pairwise Spearman r — 1-day Horizon (all 15 split pairs)

| Split A | Split B | Spearman r |
|---------|---------|-----------|
| split_1 | split_2 | 0.7655 |
| split_1 | split_3 | 0.7419 |
| split_1 | split_4 | 0.7336 |
| split_1 | split_5 | 0.7325 |
| split_1 | split_6 | 0.7432 |
| split_2 | split_3 | **0.8764** |
| split_2 | split_4 | 0.8080 |
| split_2 | split_5 | 0.8259 |
| split_2 | split_6 | 0.8276 |
| split_3 | split_4 | **0.8994** |
| split_3 | split_5 | 0.8307 |
| split_3 | split_6 | 0.8483 |
| split_4 | split_5 | **0.9192** |
| split_4 | split_6 | **0.8826** |
| split_5 | split_6 | **0.9352** |
| **ALL** | **Kendall W** | **0.8601 (p < 0.001)** |

#### Pairwise Spearman r — 5-day Horizon (all 15 split pairs)

| Split A | Split B | Spearman r |
|---------|---------|-----------|
| split_1 | split_2 | **0.8763** |
| split_1 | split_3 | 0.7015 |
| split_1 | split_4 | 0.7133 |
| split_1 | split_5 | 0.7436 |
| split_1 | split_6 | 0.7129 |
| split_2 | split_3 | 0.7607 |
| split_2 | split_4 | 0.7525 |
| split_2 | split_5 | 0.7987 |
| split_2 | split_6 | 0.6867 |
| split_3 | split_4 | 0.8161 |
| split_3 | split_5 | 0.8078 |
| split_3 | split_6 | 0.7876 |
| split_4 | split_5 | **0.8527** |
| split_4 | split_6 | 0.8080 |
| split_5 | split_6 | **0.9058** |
| **ALL** | **Kendall W** | **0.8242 (p < 0.001)** |

> Later splits show higher pairwise correlations (r > 0.88 for split_5↔split_6), suggesting the feature landscape converges as training data grows — fully consistent with the expanding-window design.



### Feature Stability Across Regimes (1-day horizon)

| Regime pair | Spearman r | Interpretation |
|------------|-----------|----------------|
| Low vs Medium | **0.9369** | Near-identical feature ordering |
| Low vs High | **0.9126** | Near-identical feature ordering |
| Medium vs High | **0.9517** | Near-identical feature ordering |

> Feature importance rankings are **essentially identical across regimes** (all r > 0.91). The model uses the same signals in all market conditions — volatility regime changes the *magnitude* of each feature's SHAP but not the *ranking order*. This partially contradicts RQ6 (features are stable even across regimes), and argues against regime-specific feature engineering.

### Horizon Contrast

| Feature | 1d rank | 5d rank | Interpretation |
|---------|---------|---------|----------------|
| month (calendar) | #3 | **#1 by far** | Seasonal patterns dominate 5d prediction |
| return_2d (recent return) | **#1** | ~#15 | Short-term mean-reversion matters for 1d |
| atr_14 (volatility) | #14 | **#2** | Intraday range predicts 5d moves better |
| hl_range_pct (daily range) | **#2** | ~#18 | Day-level range matters for next-day only |

> Features shift meaningfully between 1d and 5d horizons — **calendar effects dominate 5d** while **recent returns dominate 1d**. This supports H2 (horizon changes model behaviour) at the feature level.

### Hypothesis Verdicts from Phase 9

| Question | Finding | Verdict |
|---------|---------|---------|
| RQ6: Features stable across windows? | Kendall's W ≥ 0.82, p < 0.001 | Yes — strongly stable |
| RQ6: Features stable across regimes? | Spearman r ≥ 0.91 for all regime pairs | Yes — stable |
| H2: Horizon changes rankings? | Top features completely different 1d vs 5d | Confirmed at feature level |

---

---

## Phase 10: Final Tables, Figures & Report
*Status: Completed — Implementation in `src/report_generator.py`*

#### Figures Generated (`results/figures/`)

| Figure | Description |
|--------|-------------|
| `fig1_model_accuracy_auc.png` | 2×2 panel: Accuracy & ROC-AUC per model × horizon (bar charts with std error bars) |
| `fig2_net_cagr_comparison.png` | Gross vs Net CAGR per model × horizon (paired bars + B&H benchmark line) |
| `fig3_cost_sensitivity.png` | Net CAGR vs RT cost (0–50 bps) — line chart per model × horizon |
| `fig4_shap_importance_1d.png` | Top-20 SHAP features (1-day horizon) coloured by feature family |
| `fig5_shap_importance_5d.png` | Top-20 SHAP features (5-day horizon) coloured by feature family |
| `fig6_feature_stability.png` | 6×6 heatmap of pairwise Spearman r of feature rankings across splits |
| `fig7_equity_curves.png` | Net portfolio equity curves for all models across 6 test periods |
| `fig8_regression_metrics.png` | 2×5 bar chart grid: MAE/MSE/RMSE/MAPE/R² per model × horizon (added Phase 11) |

### Final Summary Table (`results/tables/final_summary_table.csv`)

Updated in Phase 11 to include regression metric columns (MAE, MSE, RMSE, MAPE, R²). All values are means across 6 walk-forward splits.

| Horizon | Model | Accuracy | ROC-AUC | Gross CAGR | Net CAGR | Gross Sharpe | Max DD | Cost Drag | MAE | MSE | RMSE | MAPE | R² |
|---------|-------|---------|--------|-----------|---------|-------------|--------|-----------|----|-----|------|------|-----|
| 1d | **Naive** | 0.5132 | 0.5000 | 18.5% | **18.3%** | 1.18 | -14.2% | 0.2 pp | 0.4993 | 0.2496 | 0.4996 | 16,172 | -1024.5 |
| 1d | LogReg | 0.4993 | 0.5060 | 13.8% | 5.0% | 0.85 | -15.3% | 8.8 pp | 0.0239 | 0.0012 | 0.0321 | 604 | -2.41 |
| 1d | RF | 0.5077 | 0.5138 | 24.5% | 14.3% | 1.33 | -16.4% | 10.3 pp | 0.0207 | 0.0009 | 0.0287 | 494 | -1.70 |
| 1d | **XGB** | 0.5125 | **0.5174** | **26.4%** | 13.0% | **1.44** | -14.9% | 13.3 pp | 0.0523 | 0.0047 | 0.0674 | 1,639 | -15.74 |
| 1d | LSTM | 0.5052 | 0.5019 | 15.8% | 13.7% | 1.02 | -16.3% | 2.1 pp | 0.0236 | 0.0010 | 0.0303 | 629 | -2.38 |
| 5d | **Naive** | **0.5358** | 0.5000 | 20.0% | **19.8%** | **2.71** | **-2.4%** | 0.2 pp | 0.4964 | 0.2480 | 0.4980 | 7,971 | -202.9 |
| 5d | LogReg | 0.4929 | 0.4955 | -14.9% | -16.5% | -1.98 | -4.6% | 1.6 pp | 0.0383 | 0.0029 | 0.0506 | 367 | -0.71 |
| 5d | **RF** | 0.5044 | 0.5118 | -17.3% | -18.6% | -2.24 | -5.8% | 1.2 pp | **0.0368** | **0.0027** | **0.0504** | **355** | **-0.86** |
| 5d | XGB | 0.5192 | **0.5176** | 9.2% | 7.5% | 1.50 | -3.3% | 1.7 pp | 0.0827 | 0.0110 | 0.1039 | 1,273 | -7.08 |
| 5d | LSTM | 0.5250 | 0.4892 | 19.1% | 18.0% | 2.56 | -2.4% | 1.1 pp | 0.0550 | 0.0048 | 0.0689 | 796 | -2.72 |

> **Note on regression metrics (post-audit corrected, 2026-09-30)**: y_true = actual forward return; y_pred = y_prob − 0.5 (centred directional signal). All R² are deeply negative because direction-classifiers carry no linear information about return magnitude. MAPE remains large because daily returns are often < 1%. See Phase 11 for the full audit narrative.

### Final Report
`reports/final_research_report.md` — 12-section structured research report covering: motivation, data, protocol, predictive performance (classification + regression), regime analysis, horizon comparison, trading results, robustness, SHAP, conclusions, limitations, and reproducibility. Section 4b (Regression Metrics) added in Phase 11.

---

## Phase 11: Regression Metrics
*Status: Completed — Implementation in `src/regression_metrics.py` (Centered: $y_{pred} = y_{prob} - 0.5$)*

### Audit Finding & Fix

**Bug found (2026-09-30)**: Original implementation used `y_pred = y_prob` (probability in [0,1]) vs `y_true = fwd_return` (return in [−0.28, +0.39]). These are on different scales by a factor of ~500×, causing structurally inflated MAPE (~42,000%) and deeply negative R² (~−4000) that were not informative.

**Root cause**: `y_prob ≈ 0.5` for classifiers; `fwd_return ≈ 0.001`. So `|y_prob − fwd_return| ≈ 0.5` while `|fwd_return| ≈ 0.001` → MAPE = 50,000%. The mismatch is in the units, not the data.

**Fix**: Centre y_prob → `y_pred = y_prob − 0.5`. This maps the probability to a directional signal in return-space: positive = bullish, 0 = neutral, negative = bearish. Both `y_pred` and `fwd_return` are now centred near 0. No existing classification, trading, or feature metrics were touched.

**MAPE zero-handling rule (pre-specified, not tuned)**: Exclude rows where `|y_true| < 1e-4` (returns < 0.01%). Prior threshold was 1e-10 (too lenient — left near-zero returns in that still generate extreme MAPE). This rule is documented in the module docstring.

---

**Method**: y_true = actual forward return; y_pred = y_prob − 0.5 (centred directional signal)  
**Implementation**: Pure numpy — no sklearn/scipy dependency  
**Data**: 203,550 valid non-NaN rows (163,200 ML + 40,800 LSTM = 204,000 raw, minus 450 NaN-target rows); 6 walk-forward splits per model × horizon

### Aggregated Metrics — 1-day Horizon (mean ± std across 6 splits)

| Model | MAE Mean ± Std | MSE Mean ± Std | RMSE Mean ± Std | MAPE Mean ± Std (%) | R² Mean ± Std |
|:---|:---:|:---:|:---:|:---:|:---:|
| Naive | 0.499264 ± 0.000285 | 0.249594 ± 0.000282 | 0.499594 ± 0.000283 | 16,171.53 ± 3,005.14 | -1024.54 ± 492.97 |
| LogReg | 0.023909 ± 0.008610 | 0.001160 ± 0.001025 | 0.032114 ± 0.012420 | 604.09 ± 77.63 | -2.41 ± 0.43 |
| RF | 0.020667 ± 0.007532 | 0.000935 ± 0.000860 | 0.028675 ± 0.011632 | 494.15 ± 63.15 | -1.70 ± 0.43 |
| XGB | 0.052345 ± 0.009284 | 0.004676 ± 0.001908 | 0.067367 ± 0.012872 | 1,638.93 ± 138.57 | -15.74 ± 5.70 |
| LSTM | 0.023550 ± 0.006171 | 0.000972 ± 0.000590 | 0.030264 ± 0.008173 | 628.61 ± 145.99 | -2.38 ± 1.58 |

### Aggregated Metrics — 5-day Horizon (mean ± std across 6 splits)

| Model | MAE Mean ± Std | MSE Mean ± Std | RMSE Mean ± Std | MAPE Mean ± Std (%) | R² Mean ± Std |
|:---|:---:|:---:|:---:|:---:|:---:|
| Naive | 0.496410 ± 0.001614 | 0.248016 ± 0.001476 | 0.498011 ± 0.001482 | 7,971.14 ± 1,347.43 | -202.95 ± 90.92 |
| **LogReg** | **0.038283 ± 0.015628** | **0.002928 ± 0.002792** | **0.050597 ± 0.021021** | **366.94 ± 93.45** | **-0.71 ± 0.30** |
| **RF** | **0.036796 ± 0.009571** | **0.002675 ± 0.001506** | **0.050370 ± 0.012840** | **355.34 ± 30.99** | **-0.86 ± 0.65** |
| XGB | 0.082716 ± 0.012138 | 0.010985 ± 0.003242 | 0.103916 ± 0.014964 | 1,272.99 ± 188.71 | -7.08 ± 2.02 |
| LSTM | 0.055007 ± 0.007357 | 0.004830 ± 0.001358 | 0.068936 ± 0.009675 | 795.92 ± 241.30 | -2.72 ± 1.57 |

### Key Observations from Corrected Regression Metrics

1. **Naive still has the highest errors on both horizons** — because `y_prob = 1.0` always → `y_pred = 0.5` always, a large constant positive bias vs tiny actual returns. This is structurally correct: Naive has no regression skill.

2. **LogReg and RF have the lowest MAE/MSE on 5-day** (MAE ≈ 0.037–0.038). These models output probabilities closest to 0.5 (narrow range: 0.23–0.78), so their centred predictions are small and close to actual return magnitudes.

3. **XGB has the highest errors among non-Naive classifiers** on both horizons — its wider probability spread (0.15–0.86 on 5d) means larger centred predictions that overshoot the small actual returns.

4. **All R² remain negative** (range: −0.71 to −1024). R² < 0 means even a constant-mean baseline outperforms the model for return-magnitude prediction. This is correct: classifiers optimised for direction do not predict return magnitude.

5. **R² for LogReg/RF on 5d is close to −1** (−0.71, −0.86). This is much more informative than the original −202: it confirms near-zero regression skill, but the models are not catastrophically off-scale.

6. **MAPE remains large** (355%–16,172%) because many daily returns are still < 1% — even a correct directional prediction of ±1% has large percentage error vs a 0.1% actual return. MAPE is not a meaningful metric for this data regardless of `y_pred` definition. Reported for completeness only.

7. **No classification or trading metric was changed**. Accuracy, AUC, CAGR, Sharpe, Max DD, Cost Drag are all identical to pre-audit values.

### Files Generated / Updated
| File | Change |
|------|--------|
| `src/regression_metrics.py` | Fixed: `y_pred = y_prob − 0.5`; MAPE threshold 1e-4; added `mape_excluded` column |
| `results/tables/regression_metrics.csv` | Regenerated with corrected values |
| `results/tables/regression_metrics_by_split.csv` | Regenerated with corrected values + `mape_excluded` column |
| `results/figures/fig8_regression_metrics.png` | Regenerated |
| `results/tables/final_summary_table.csv` | Regression columns updated with corrected values |
| `reports/final_research_report.md` | Section 4b regenerated |

### Per-Split Regression Metrics — R² by Split (1-day horizon)

| Split | Test Year | Naive R² | LogReg R² | RF R² | XGB R² | LSTM R² |
|-------|-----------|---------|---------|------|--------|--------|
| split_1 | 2020 | -296.5 | -2.84 | -2.17 | -8.92 | -1.56 |
| split_2 | 2021 | -858.8 | -2.41 | -1.48 | -14.27 | -1.86 |
| split_3 | 2022 | -930.9 | -2.15 | -2.01 | -17.10 | -1.20 |
| split_4 | 2023 | -1817.9 | -3.02 | -2.07 | -25.73 | -5.53 |
| split_5 | 2024 | -1104.4 | -2.08 | -1.23 | -16.12 | -2.10 |
| split_6 | 2025 H1 | -1138.9 | -1.97 | -1.26 | -12.33 | -2.02 |
| **Mean** | — | **-1024.5** | **-2.41** | **-1.70** | **-15.74** | **-2.38** |

### Per-Split Regression Metrics — R² by Split (5-day horizon)

| Split | Test Year | Naive R² | LogReg R² | RF R² | XGB R² | LSTM R² |
|-------|-----------|---------|---------|------|--------|--------|
| split_1 | 2020 | -63.2 | -1.21 | -0.46 | -3.31 | -0.77 |
| split_2 | 2021 | -165.2 | -0.66 | -0.40 | -7.00 | -1.78 |
| split_3 | 2022 | -183.9 | -0.45 | -0.98 | -7.34 | -2.50 |
| split_4 | 2023 | -337.3 | -0.91 | -2.10 | -9.07 | -4.63 |
| split_5 | 2024 | -238.0 | -0.55 | -0.77 | -8.56 | -2.06 |
| split_6 | 2025 H1 | -230.0 | -0.47 | -0.45 | -7.20 | -4.57 |
| **Mean** | — | **-202.9** | **-0.71** | **-0.86** | **-7.08** | **-2.72** |

> XGB R² is consistently the most negative among non-Naive classifiers (−8 to −26 on 1d) due to its wider probability spread causing larger centred predictions that overshoot tiny actual returns.






## Phase 12: Audit Fixes, Upgraded 75-Feature Pipeline & Notebook 05 Results
*Status: Completed (Notebook 05 Kaggle run + local strategy evaluation) | Notebook 04 (multi-seed LSTM + GRU) pending Kaggle completion*

### A. Corrected Pre-Fix Baseline Backtest (`25 bps` effective RT, exact weight turnover)

Re-running the fixed `src/portfolio_backtest.py` and `src/robustness_analysis.py` on the original saved `artifacts/kaggle/` predictions (exact match to 4 decimal places at 25 bps effective RT):

| Horizon | Model | Old Reported Net CAGR | Corrected Net CAGR (25 bps RT) | Gross CAGR | Gross Sharpe | Gross Max DD |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **1d** | **Naive** | 18.3% | **18.29%** | 18.46% | 1.18 | −14.25% |
| 1d | LSTM | 13.7% | 10.30% | 15.80% | 1.02 | −16.25% |
| 1d | XGB | 13.0% | −3.47% | 26.36% | 1.44 | −14.87% |
| 1d | RF | 14.3% | −5.75% | 24.53% | 1.33 | −16.44% |
| 1d | LogReg | 5.0% | −11.47% | 13.82% | 0.85 | −15.32% |
| **5d** | **Naive** | 19.8% *(Sh 2.71, DD −2.4%)* | **18.49%** | 18.66% | 1.21 | −11.43% |
| 5d | LSTM | 18.0% | 17.05% | 19.01% | 1.21 | −11.26% |
| 5d | XGB | 7.5% | 13.47% | 18.60% | 1.21 | −13.80% |
| 5d | RF | −18.6% | 6.37% | 13.16% | 0.99 | −14.84% |
| 5d | LogReg | −16.5% | 2.46% | 8.65% | 0.66 | −13.94% |

- Updated proper probabilistic scores (`src/regression_metrics.py`, pre-fix preds): `1d` LogLoss = `0.6935` (RF), `0.6937` (LSTM), `0.6945` (LogReg), `0.6978` (XGB); `5d` LogLoss = `0.6944` (LSTM), `0.6948` (RF), `0.6967` (LogReg), `0.7027` (XGB).
- Re-run regime-conditional routing (`25 bps` RT, exact weight turnover): mean `cond_cagr = 12.12%` (`vs_xgb = +18.61 pp`, `vs_naive = −5.51 pp`).

### B. Rebuilt Dataset & Strict Validation (`data/processed/`)

- **Rows**: `41,416 × 114` (`38,835` stock rows across 15 stocks + `2,581` `^NSEI` rows)
- **Features**: `75` adjusted, scale-invariant stationary features (`feature_list.txt`): zero forbidden columns, zero `inf`, zero `|val| > 100`, `williams_r_14` in `[-99.50, -0.43]`, `close_loc_value` in `[0.02, 1.00]`, `beta_60d` in `[-0.26, 2.99]`.
- **Targets**: `horizons = [1, 5, 10, 20]` — raw (`fwd_return_*`, `fwd_label_*`), benchmark-excess (`fwd_excess_*` vs `^NSEI`), and cross-sectional excess (`fwd_cs_excess_*`, `fwd_cs_label_*`).
- **Leakage audit**: **24/24 PASSED** (strict `h + 1` unique-date purge + 5-day embargo; `purge_count = 15 / 75 / 150 / 300`, `embargo_count = 75`).
- **SHAP re-run (36-feature clean checkpoint with XGB early stopping)**: top 1d features `return_2d (0.0169)`, `price_sma_ratio_20 (0.0137)`, `hl_range_pct (0.0090)`, `sma_5_20_ratio (0.0080)`, `relative_volume_20 (0.0078)` — Kendall's `W = 0.5090` (1d), `0.5355` (5d), `p < 0.0001` (raw `month`, `atr_14`, `volume_sma_20` removed).

### C. Upgraded Tabular Models — Notebook 05 (`artifacts/upgraded_models/upgraded_tabular_models_artifacts/model_summary.csv`)

| Horizon | Model | CS-IC (All) | Adj t-stat | CS-IC 2020–24 | **CS-IC 2025 H1** | Splits > 0 | AUC (raw) | AUC (cs) | Acc (raw) | LogLoss |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1d** | **`XGB_Rank_CS`** | **`0.0365`** | **`4.54`** | `0.0363` | **`0.0388`** | **6/6** | 0.5130 | 0.5170 | 0.5106 | — |
| 1d | **`Ensemble_CS`** | `0.0355` | `4.22` | `0.0344` | **`0.0470`** | **6/6** | 0.5154 | **0.5189** | 0.5103 | — |
| 1d | **`RF_Raw`** | `0.0337` | `3.95` | `0.0314` | **`0.0581`** | **6/6** | **0.5172** | 0.5155 | 0.5111 | **0.6928** |
| 1d | `Ridge_CS` | `0.0324` | `3.87` | `0.0331` | `0.0252` | 6/6 | 0.5116 | 0.5124 | 0.5084 | — |
| 1d | `LGBM_Cls_CS` | `0.0319` | `3.84` | `0.0300` | `0.0511` | 6/6 | 0.5164 | 0.5167 | 0.4921 | **0.6920** |
| 1d | `LGBM_Huber_CS` | `0.0307` | `3.67` | `0.0313` | `0.0238` | 6/6 | 0.5139 | 0.5167 | 0.5032 | — |
| 1d | `XGB_Cls_CS` | `0.0303` | `3.63` | `0.0293` | `0.0408` | 6/6 | 0.5145 | 0.5146 | 0.4912 | 0.6921 |
| 1d | `LogReg_CS` | `0.0298` | `3.59` | `0.0285` | `0.0430` | 5/6 | 0.5121 | 0.5167 | 0.4989 | 0.6930 |
| 1d | `XGB_Cls_Raw` | `0.0296` | `3.65` | `0.0290` | `0.0352` | 6/6 | 0.5079 | 0.5118 | 0.5066 | 0.6935 |
| 1d | `XGB_Cls_Base36` | `0.0277` | `3.43` | `0.0266` | `0.0394` | 6/6 | 0.5124 | 0.5122 | 0.5130 | 0.6929 |
| 1d | `XGB_Huber_CS` | `0.0275` | `3.31` | `0.0256` | `0.0464` | 6/6 | 0.5113 | 0.5150 | 0.4924 | — |
| 1d | `LogReg_Raw` | `0.0248` | `3.04` | `0.0237` | `0.0370` | 6/6 | 0.5046 | 0.5121 | 0.5040 | 0.6950 |
| 1d | `Reversal2d` | `0.0183` | `2.13` | `0.0184` | `0.0177` | 5/6 | 0.5113 | 0.5093 | 0.5084 | — |
| 1d | `Mom20d` | `−0.0134` | `−1.57` | `−0.0149` | `0.0018` | 1/6 | 0.4969 | 0.4983 | 0.5007 | — |
| 1d | `Naive` | — | — | — | — | 0/6 | 0.5000 | 0.5000 | 0.5139 | — |
| **5d** | **`RF_Raw`** | **`0.0307`** | `1.66` | `0.0274` | **`0.0661`** | **6/6** | 0.5157 | 0.5144 | 0.5326 | **0.6914** |
| 5d | `XGB_Huber_CS` | `0.0280` | `1.55` | `0.0331` | `−0.0269` | 5/6 | 0.5109 | 0.5103 | 0.4775 | — |
| 5d | `Ensemble_CS` | `0.0265` | `1.43` | `0.0316` | `−0.0268` | 5/6 | 0.5104 | 0.5078 | 0.5162 | — |
| 5d | `XGB_Rank_CS` | `0.0259` | `1.46` | `0.0230` | **`0.0567`** | 5/6 | 0.5141 | **0.5149** | 0.5063 | — |
| 5d | `LGBM_Huber_CS` | `0.0227` | `1.25` | `0.0285` | `−0.0388` | 4/6 | 0.5132 | 0.5043 | 0.4928 | — |
| 5d | `XGB_Cls_Raw` | `0.0221` | `1.07` | `0.0195` | `0.0444` | 5/6 | **0.5228** | 0.5070 | **0.5400** | 0.6899 |
| 5d | `XGB_Cls_Base36` | `0.0220` | `1.20` | `0.0218` | `0.0244` | 5/6 | 0.5122 | 0.5105 | 0.5394 | **0.6897** |
| 5d | `Reversal2d` | `0.0214` | `1.10` | `0.0221` | `0.0141` | 6/6 | 0.5063 | 0.5052 | 0.5027 | — |
| **10d** | **`RF_Raw`** | **`0.0260`** | `0.99` | `0.0267` | **`0.0187`** | 5/6 | 0.5181 | **0.5105** | 0.5534 | 0.6879 |
| 10d | `Reversal2d` | `0.0197` | `0.74` | `0.0210` | `0.0052` | 6/6 | 0.5054 | 0.5010 | 0.5029 | — |
| 10d | `XGB_Cls_Base36` | `0.0160` | `0.63` | `0.0247` | `−0.0699` | 3/6 | 0.5053 | 0.5060 | 0.5555 | **0.6874** |
| 10d | `XGB_Cls_Raw` | `−0.0096` | `−0.30` | `−0.0090` | `−0.0139` | 3/6 | 0.5069 | 0.4984 | 0.5583 | 0.6875 |
| **20d** | **`XGB_Huber_CS`** | **`0.0525`** | `1.47` | **`0.0627`** | `−0.0710` | 5/6 | 0.5077 | 0.5124 | 0.4623 | — |
| 20d | `XGB_Cls_Base36` | `0.0493` | `1.34` | `0.0536` | `0.0013` | **6/6** | **0.5409** | **0.5302** | 0.5809 | **0.6781** |
| 20d | **`RF_Raw`** | `0.0417` | `1.22` | `0.0417` | **`0.0419`** | **6/6** | 0.5170 | 0.5115 | **0.5820** | 0.6817 |
| 20d | **`XGB_Rank_CS`** | `0.0357` | `1.04` | `0.0352` | **`0.0418`** | **6/6** | 0.5018 | 0.5144 | 0.4940 | — |
| 20d | `LGBM_Huber_CS` | `0.0348` | `0.98` | `0.0383` | `−0.0073` | 5/6 | 0.4951 | 0.5166 | 0.5257 | — |
| 20d | `Mom20d` | `−0.0211` | `−0.58` | `−0.0311` | **`0.1007`** | 2/6 | 0.4999 | 0.4912 | 0.5135 | — |

*(Complete 60-row table in `artifacts/upgraded_models/upgraded_tabular_models_artifacts/model_summary.csv`.)*

### D. Turnover-Controlled Post-Cost Backtest (`src/strategy_optimizer.py`, `artifacts/upgraded_models/strategy_grid.csv`)

- **EW Buy-and-Hold** (`2020–2025 H1`): `18.29%` CAGR | Sharpe `0.97` | Max DD `−37.60%` (`2020–24`: `18.30%`, `2025 H1`: `18.19%`)
- **EW B&H + Vol-Targeting** (`0%` cash): `16.52%` CAGR | Sharpe `1.13` | Max DD `−23.52%` (`6%` cash: `17.09%`, Sharpe `1.16`, Max DD `−23.40%`)

**Pure ML Stock Selection (`13 bps` zero-brokerage delivery RT, `0%` cash yield, no vol-targeting):**

| Horizon | Model | Rule | Net CAGR | Sharpe | Max DD | Turn/yr | Ann Alpha | `alpha_t` | 2020–24 | **2025 H1** |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **10d** | **`RF_Raw`** | `Top5_Tranche_20d` | **`22.29%`** | **1.10** | −39.59% | 15.0× | **+3.76%** | +1.54 | 21.63% | **29.84%** |
| **20d** | **`RF_Raw`** | `Top5_Tranche_20d` | **`22.13%`** | **1.08** | −38.45% | 15.6× | **+3.82%** | +1.54 | 21.93% | **24.64%** |
| **20d** | `XGB_Cls_Base36` | `Top5_Tranche_20d` | `22.04%` | 1.04 | −39.47% | 14.4× | +3.90% | +1.40 | 22.73% | 13.90% |
| **5d** | **`XGB_Rank_CS`** | `Top5_Tranche_20d` | `21.06%` | **1.08** | −38.47% | 16.5× | +2.72% | **+1.59** | 21.93% | 12.18% |
| **10d** | `RF_Raw` | `CoreTilt_Tr20` | `19.44%` | 1.01 | −38.23% | **5.3×** | +1.26% | +1.58 | 19.67% | 16.92% |
| **1d** | `Ensemble_CS` | `EW_Pos` | `8.17%` | 0.48 | −42.18% | 173.2× | −8.60% | −3.15 | 8.06% | 9.30% |

**Combined ML + Vol-Targeting (`Top5_Tr20_VolTg`, `13 bps` RT, `6%` LIQUIDBEES cash yield):**
- `XGB_Cls_Base36 (20d)`: **`21.04%` CAGR**, Sharpe **`1.32`**, Max DD **`−24.10%`**, `alpha_t = +0.54` (`25 bps / 0% cash`: `19.37%`, Sharpe `1.23`)
- `RF_Raw (10d)`: **`20.51%` CAGR**, Sharpe **`1.32`**, Max DD **`−25.69%`**, `2025 H1 = 24.65%` (`25 bps / 0% cash`: `18.83%`, Sharpe `1.23`)
- `RF_Raw (20d)`: **`20.66%` CAGR**, Sharpe **`1.31`**, Max DD **`−24.06%`**, `2025 H1 = 20.87%` (`25 bps / 0% cash`: `18.94%`, Sharpe `1.22`)
- `XGB_Rank_CS (5d)`: **`19.68%` CAGR**, Sharpe **`1.30`**, Max DD **`−23.72%`** (`25 bps / 0% cash`: `17.91%`, Sharpe `1.20`)

**Market-Neutral L/S (`LS_Top5Bot5_Tr20`, futures proxy `10 bps` RT):**
- Top models: `XGB_Cls_Base36 (20d)` `3.73%` CAGR (Sharpe `0.75`, DD `−8.65%`), `RF_Raw (10d)` `3.67%` (Sharpe `0.68`, DD `−6.56%`, `2025 H1 = 7.56%`), `XGB_Rank_CS (5d)` `2.59%` (Sharpe `0.67`, DD `−4.28%`).

### E. Honest Statistical Assessment
- Fixing features, purging, and early stopping produced genuine gains in calibration (`log_loss < 0.6931`) and 1d cross-sectional ranking (`IC = +0.0365, t = +4.54`, 6/6 splits positive).
- Staggered 20-day tranches reduced turnover from `~173×/yr` to `~15×/yr`, turning losing daily rebalancing into `19–22%+` net CAGR.
- Roughly half the Sharpe lift (`0.97 → 1.13`) comes from vol-targeting alone and half (`1.13 → 1.32`, plus `+3.8 pp` extra CAGR) from ML stock selection.
- Excess alpha `t`-stats vs Buy-and-Hold remain **`+1.54` to `+1.59`** (below `t = 2.0`), and screening `938` grid combinations introduces multiple-testing risk — validate selected models further on future unseen data.

---

## Phase 13: Notebook 04 Neural Sequence Models & Cross-Family Ensemble
*Status: Completed (`artifacts/upgraded_models/notebook-4/` + `src/cross_family_ensemble.py`)*

### A. Artifact Verification
- File: `artifacts/upgraded_models/notebook-4/predictions_all_splits (1).csv` (`243,180` rows, `20.54 MB`) + `results_all_splits (1).csv` (`72` rows).
- Integrity: **0 NaNs**, **0 Infs**, **0 duplicate keys**; exact `(Date, Ticker, horizon)` alignment with Notebook 05 (**`81,060 / 81,060`** keys matched).
- *Note*: Unweighted mean-of-6-splits IC in `results_all_splits (1).csv` (`GRU 5d: 0.0239`, `LSTM 10d: 0.0175`) differs slightly from pooled-over-all-days IC below (`GRU 5d: 0.0245`, `LSTM 10d: 0.0115`) because `split_6_final` (2025 H1) covers half a year.

### B. Tabular vs Neural Prediction Diversity (Per-Date Cross-Sectional Rank Correlation)

| Tabular Model | 1d GRU | 1d LSTM | 5d GRU | 5d LSTM | 10d GRU | 10d LSTM | 20d GRU | 20d LSTM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Ensemble_CS` | 0.623 | 0.334 | 0.519 | 0.398 | 0.470 | 0.410 | 0.468 | 0.390 |
| `RF_Raw` | 0.594 | **0.289** | 0.433 | 0.321 | 0.356 | **0.287** | 0.354 | **0.274** |
| `Ridge_CS` | 0.579 | 0.493 | 0.469 | 0.367 | 0.428 | 0.359 | 0.363 | 0.291 |
| `XGB_Rank_CS` | 0.476 | **0.225** | 0.401 | **0.291** | 0.415 | 0.362 | 0.408 | 0.338 |

> Low rank correlations (`0.225–0.493` for LSTM, `0.354–0.594` for GRU) confirm genuine error diversity between sequence RNNs and tabular models.

### C. Cross-Family Predictive Comparison (`artifacts/upgraded_models/cross_family_summary.csv`)

Equal-weight per-date rank averages (zero learned weights, zero test tuning):
- `SuperEns_TabTop`: `RF_Raw + XGB_Rank_CS` (pure tabular control)
- `SuperEns_Core3`: `RF_Raw + XGB_Rank_CS + GRU_Huber_CS` (bagging + ranker + neural GRU)
- `SuperEns_Tab_Seq`: `05 Ensemble_CS + 04 SeqBlend_CS` (50/50 blend)
- `SuperEns_AllFam`: `Ridge_CS + RF_Raw + XGB_Rank_CS + LGBM_Cls_CS + GRU_Huber_CS + LSTM_Huber_CS`

| Horizon | Model | CS-IC (All) | Adj t-stat | CS-IC 2020–24 | **CS-IC 2025 H1** | Splits > 0 | AUC (cs) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1d** | **`SuperEns_TabTop`** | **`0.0376`** | `4.51` | `0.0354` | **`0.0605`** | **6/6** | 0.5164 |
| 1d | `XGB_Rank_CS` | `0.0365` | **`4.54`** | `0.0363` | `0.0388` | **6/6** | 0.5152 |
| 1d | `Ensemble_CS` | `0.0355` | `4.22` | `0.0344` | `0.0470` | **6/6** | **0.5176** |
| 1d | `SuperEns_Core3` | `0.0338` | `3.90` | `0.0330` | `0.0421` | **6/6** | 0.5137 |
| 1d | `GRU_Huber_CS` | `0.0181` | `2.05` | `0.0190` | `0.0084` | **6/6** | 0.5031 |
| 1d | `LSTM_Huber_CS` | `0.0093` | `1.11` | `0.0133` | `−0.0309` | 5/6 | 0.4986 |
| **5d** | **`SuperEns_Core3`** | **`0.0358`** | **`1.94`** | **`0.0340`** | **`0.0542`** | 5/6 | **0.5142** |
| 5d | `SuperEns_TabTop` | `0.0322` | `1.77` | `0.0288` | `0.0685` | 5/6 | 0.5120 |
| 5d | `SuperEns_AllFam` | `0.0314` | `1.69` | `0.0327` | `0.0172` | 5/6 | 0.5105 |
| 5d | `RF_Raw` | `0.0307` | `1.66` | `0.0274` | `0.0661` | **6/6** | 0.5109 |
| 5d | `GRU_Huber_CS` | `0.0245` | `1.36` | `0.0250` | `0.0195` | 4/6 | 0.5107 |
| 5d | `LSTM_Huber_CS` | `0.0101` | `0.57` | `0.0112` | `−0.0023` | 3/6 | 0.5027 |
| **10d** | **`RF_Raw`** | **`0.0260`** | **`0.99`** | `0.0267` | `0.0187` | 5/6 | **0.5083** |
| 10d | `SuperEns_TabTop` | `0.0209` | `0.82` | `0.0259` | `−0.0350` | 4/6 | 0.5034 |
| 10d | `SuperEns_Core3` | `0.0177` | `0.71` | `0.0233` | `−0.0436` | 3/6 | 0.5030 |
| 10d | `LSTM_Huber_CS` | `0.0115` | `0.46` | `0.0056` | **`0.0771`** | 5/6 | 0.5027 |
| 10d | `GRU_Huber_CS` | `0.0050` | `0.20` | `0.0069` | `−0.0156` | 4/6 | 0.4996 |
| **20d** | **`RF_Raw`** | **`0.0417`** | `1.22` | `0.0417` | `0.0419` | **6/6** | 0.5058 |
| 20d | `SuperEns_TabTop` | `0.0413` | **`1.24`** | `0.0407` | **`0.0474`** | **6/6** | **0.5165** |
| 20d | `XGB_Rank_CS` | `0.0357` | `1.04` | `0.0352` | `0.0418` | **6/6** | 0.5094 |
| 20d | `SuperEns_Core3` | `0.0334` | `0.99` | `0.0333` | `0.0341` | **6/6** | 0.5145 |
| 20d | `GRU_Huber_CS` | `0.0162` | `0.45` | `0.0180` | `−0.0056` | 3/6 | 0.5073 |
| 20d | `LSTM_Huber_CS` | `0.0128` | `0.36` | `0.0149` | `−0.0119` | 4/6 | 0.5016 |

### D. Cross-Family Post-Cost Portfolio Highlights (`artifacts/upgraded_models/cross_family_strategy_grid.csv`)

**Pure stock selection — `Top5_Tranche_20d` (`13 bps` RT, `0%` cash yield, no vol-targeting):**

| Horizon | Model | Net CAGR | Sharpe | Max DD | Turn/yr | Ann Alpha | `alpha_t` | 2020–24 | **2025 H1** |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **10d** | **`LSTM_Huber_CS`** | **`22.63%`** | **`1.14`** | **−36.73%** | 16.2× | **+3.94%** | +1.58 | 23.24% | 16.01% |
| **1d** | `LSTM_Huber_CS` | `22.30%` | `1.11` | **−35.77%** | 14.4× | +3.48% | +1.20 | 23.97% | 6.43% |
| **5d** | **`SuperEns_Core3`** | `21.87%` | `1.10` | −38.32% | 16.1× | +3.44% | **`+1.62`** | 22.94% | 11.16% |
| **10d** | **`RF_Raw`** | `22.29%` | `1.10` | −39.59% | 15.0× | +3.76% | +1.54 | 21.63% | **29.84%** |
| **5d** | `XGB_Rank_CS` | `21.06%` | `1.08` | −38.47% | 16.5× | +2.72% | +1.59 | 21.93% | 12.18% |
| **5d** | `SuperEns_TabTop` *(no GRU)* | `19.85%` | `1.03` | −39.21% | 16.3× | +1.71% | +0.89 | 20.19% | 16.24% |
| **20d** | `SuperEns_TabTop` | `21.42%` | `1.05` | −38.20% | 15.9× | +3.23% | +1.28 | 21.41% | **21.49%** |

**With vol-targeting — `Top5_Tr20_VolTg` (`13 bps` RT, `6%` cash yield):**
- `10d LSTM_Huber_CS`: **`21.36%` CAGR**, Sharpe **`1.37`**, Max DD **`−22.39%`** *(vs EW B&H + VolTgt `17.09% / 1.16 / −23.40%`)*
- `1d LSTM_Huber_CS`: `20.78%` CAGR, Sharpe `1.34`, Max DD `−22.80%`
- `10d RF_Raw`: `20.51%` CAGR, Sharpe `1.32`, Max DD `−25.69%`, `2025 H1 = 24.65%`
- `5d SuperEns_Core3`: `20.09%` CAGR, Sharpe `1.31`, Max DD `−24.29%`

**Low-turnover core tilt — `CoreTilt_Tr20` (`13 bps` RT, `0%` cash):**
- `1d LSTM_Huber_CS`: **`19.38%` CAGR**, Sharpe **`1.02`**, Max DD `−36.95%`, turnover **`5.0×/yr`**
- `10d RF_Raw`: `19.44%` CAGR, Sharpe `1.01`, `alpha_t = +1.58`, turnover **`5.3×/yr`**

**Market-neutral L/S — `LS_Top5Bot5_Tr20` (futures proxy, `10 bps` RT):**
- `10d RF_Raw`: `3.67%` (Sharpe `0.68`, DD `−6.56%`), `5d XGB_Rank_CS`: `2.59%` (`0.67`), `5d SuperEns_Core3`: `2.96%` (`0.62`, DD `−6.40%`), `5d SeqBlend_CS`: `3.23%` (`0.60`).

### E. Honest Verdict on Cross-Family Ensembling
- **Where neural diversity genuinely worked (`5d`):** Adding `GRU_Huber_CS` to `RF_Raw + XGB_Rank_CS` (`SuperEns_Core3`) beat every individual member and the pure-tabular control (`IC +0.0322 → +0.0358`, `CAGR 19.85% → 21.87%`, `Sharpe 1.03 → 1.10`, `alpha_t +0.89 → +1.62`).
- **Low-correlation equity bonus (`10d`):** Despite lower standalone IC (`+0.0115`), `LSTM_Huber_CS` had very low correlation with trees (`0.225–0.362`) and achieved the top risk-adjusted equity return (`21.36% / Sh 1.37 / DD −22.39%` with vol-targeting).
- **Still not proven past `t = 2.0`:** Best excess alpha `t`-stat vs Buy-and-Hold is **`+1.62`** over 5.5 years. Expanding the universe (Nifty 100/200) and adding orthogonal data (`^INDIAVIX`, delivery %, FII/DII, sectors, global cues) remains the highest-leverage next step.

---

## Phase 14: Notebook 06 (ANN, TCN, Cross-Stock Transformer, CatBoost) & Mega OOS Stacking
*Status: Completed (`artifacts/upgraded_models/notebook-6/` + `src/mega_ensemble_stacking.py` → `artifacts/upgraded_models/mega_ensemble/`)*

### A. Artifact Verification
- Files in `artifacts/upgraded_models/notebook-6/`: `predictions_all_splits.csv` (`1,053,780` rows × `10` cols, `92.97 MB`), `results_all_splits.csv` (`312` rows × `14` cols), `model_summary.csv` (`52` rows), `meta_weights_inner_va.csv` (`24` rows).
- Duplicate copy check: root CSVs and extracted `upgraded_ann_deep_ensemble_artifacts/` CSVs are **byte-for-byte identical** (MD5 verified on all 4 files).
- Integrity: **0 NaNs** (`signal_score`, `fwd_return`, `fwd_cs_excess`), **0 Infs**, **0 duplicate `(Date, Ticker, horizon, model)` keys**; minimum `gap_trading_days` by horizon `{1: 7, 5: 11, 10: 16, 20: 26}` (strict `h + 1 + 5` purge/embargo verified).
- **3-way exact key alignment** across Notebooks 04, 05, and 06: **`81,060 / 81,060`** `(Date, Ticker, horizon)` keys matched (`0` missing in any notebook).

### B. Notebook 06 Standalone Results (`artifacts/upgraded_models/notebook-6/model_summary.csv`)

13 models (5 new tabular + 4 PyTorch 5-seed neural models + 4 ensembles; early-stopped on inner-val Spearman CS-IC):

| Horizon | Model | CS-IC (All) | Adj t-stat | CS-IC 2020–24 | **CS-IC 2025 H1** | Splits > 0 | AUC (cs) | Acc (cs) | Acc (raw) | Top5–Bot5 (bps) | LogLoss (cs) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1d** | **`ElasticNet_CS`** | **`0.0346`** | **`4.08`** | **`0.0368`** | `0.0123` | **6/6** | 0.5118 | 0.5100 | 0.5088 | **+5.24** | — |
| 1d | **`CatBoost_Rank_CS`** | `0.0327` | `3.86` | `0.0309` | **`0.0514`** | **6/6** | **0.5147** | 0.5070 | 0.5092 | +4.48 | — |
| 1d | `Ens_TabNew_Only` | `0.0315` | `3.65` | `0.0314` | `0.0336` | **6/6** | **0.5150** | 0.5100 | 0.5066 | +3.19 | — |
| 1d | `Stack_Meta_Ridge` *(inner-va)* | `0.0296` | `3.42` | `0.0298` | `0.0275` | **6/6** | 0.5134 | 0.5072 | 0.5087 | +4.19 | — |
| 1d | `ExtraTrees_CS` | `0.0294` | `3.41` | `0.0291` | `0.0326` | **6/6** | 0.5142 | 0.5216 | 0.4934 | +4.47 | **0.6919** |
| 1d | `CatBoost_Cls_CS` | `0.0275` | `3.23` | `0.0265` | `0.0384` | **6/6** | 0.5147 | **0.5218** | 0.4988 | +2.83 | 0.6922 |
| 1d | **`CS_Transformer`** | **`0.0264`** | **`3.13`** | `0.0265` | `0.0250` | 5/6 | 0.5108 | 0.5063 | 0.5031 | +4.10 | — |
| 1d | `ANN_RankMLP_CS` *(IC+ListNet)* | `0.0240` | `2.82` | `0.0226` | `0.0386` | **6/6** | 0.5101 | 0.5067 | 0.5093 | +4.69 | — |
| 1d | `ANN_ResMLP_CS` *(Huber ctrl)* | `0.0210` | `2.44` | `0.0192` | `0.0397` | 4/6 | 0.5103 | 0.5115 | 0.5040 | +4.22 | — |
| 1d | `TCN_CS` | `0.0103` | `1.23` | `0.0144` | `−0.0312` | 4/6 | 0.5022 | 0.5042 | 0.4994 | −0.42 | — |
| **5d** | **`CatBoost_Cls_CS`** | **`0.0305`** | **`1.63`** | `0.0305` | **`0.0302`** | **6/6** | 0.5091 | **0.5097** | 0.4929 | +14.40 | 0.6929 |
| 5d | `ExtraTrees_CS` | `0.0299` | `1.53` | **`0.0323`** | `0.0038` | **6/6** | 0.5098 | 0.5091 | 0.4842 | **+15.83** | **0.6925** |
| 5d | `Ens_TabNew_Only` | `0.0299` | `1.55` | `0.0314` | `0.0133` | **6/6** | 0.5097 | 0.5042 | 0.5132 | +14.86 | — |
| 5d | **`ANN_RankMLP_CS`** *(IC+ListNet)* | `0.0290` | `1.50` | `0.0315` | `0.0032` | **6/6** | **0.5108** | 0.5039 | 0.5124 | +15.37 | — |
| 5d | `CatBoost_Huber_CS` | `0.0286` | `1.50` | `0.0293` | `0.0214` | 5/6 | 0.5063 | 0.5045 | 0.4890 | +15.26 | — |
| 5d | `CS_Transformer` | `0.0202` | `1.07` | `0.0211` | `0.0103` | **6/6** | 0.5079 | 0.5049 | 0.5058 | +8.41 | — |
| 5d | `ANN_ResMLP_CS` *(Huber ctrl)* | `0.0187` | `1.00` | `0.0177` | `0.0286` | 5/6 | 0.5062 | 0.5066 | 0.5005 | +7.32 | — |
| **10d** | **`ANN_RankMLP_CS`** *(IC+ListNet)* | **`0.0307`** | **`1.19`** | **`0.0344`** | `−0.0093` | 4/6 | **0.5102** | 0.5063 | 0.5091 | **+22.16** | — |
| 10d | `ExtraTrees_CS` | `0.0251` | `0.95` | `0.0305` | `−0.0348` | 4/6 | 0.5046 | 0.5024 | 0.4752 | +4.77 | 0.6934 |
| 10d | `ANN_ResMLP_CS` *(Huber ctrl)* | `0.0233` | `0.92` | `0.0262` | `−0.0083` | 4/6 | 0.5093 | 0.5078 | 0.5013 | +13.24 | — |
| 10d | `CatBoost_Huber_CS` | `0.0224` | `0.91` | `0.0208` | **`0.0403`** | 4/6 | 0.5090 | **0.5086** | 0.4996 | +9.37 | — |
| **20d** | **`CatBoost_Cls_CS`** | **`0.0312`** | **`0.88`** | **`0.0395`** | `−0.0702` | 5/6 | **0.5130** | 0.5021 | 0.4745 | **+16.48** | **0.6927** |
| 20d | `CatBoost_Rank_CS` | `0.0239` | `0.67` | `0.0343` | `−0.1025` | 4/6 | 0.5086 | **0.5125** | 0.4989 | −7.18 | — |
| 20d | `ExtraTrees_CS` | `0.0229` | `0.62` | `0.0328` | `−0.0970` | 4/6 | **0.5134** | 0.5026 | 0.4615 | −9.20 | 0.6931 |

*(Complete 52-row table in `artifacts/upgraded_models/notebook-6/model_summary.csv`. Note `acc_raw` vs `acc_cs`: because `raw_UP = 51.1%–57.7%` while `cs_beat_mean = 48.0%–48.5%`, CS models appear below `0.50` on `acc_raw` even when `acc_cs` reaches `0.51–0.52`.)*

### C. Controlled Ablations & Neural Diversity (`artifacts/upgraded_models/mega_ensemble/mega_rank_corr.csv`)
- **Controlled loss A/B test (`ANN_ResMLP_CS` Huber vs `ANN_RankMLP_CS` IC+ListNet+Huber, identical 13,633-param backbone)**:
  - Ranking loss beat Huber loss on **`1d` (`+0.0210 → +0.0240`, `4/6 → 6/6`)**, **`5d` (`+0.0187 → +0.0290`, `5/6 → 6/6`)**, and **`10d` (`+0.0233 → +0.0307`, #1 overall across all 3 notebooks)**, while Huber won on overlapping `20d` (`+0.0165` vs `+0.0054`).
- **Cross-stock attention vs single-stock RNNs (`1d`)**: `CS_Transformer` (`+0.0264`, `adj_t = +3.13`) outperformed `GRU_Huber_CS` (`+0.0181`), `LSTM_Huber_CS` (`+0.0093`), and `TCN_CS` (`+0.0103`), though `GRU`/`ANN_RankMLP_CS` beat it at multi-day horizons.
- **1d rank correlation vs trees**: New Notebook 06 neural models were moderately correlated with trees (`RF_Raw`: `0.547–0.639`, `XGB_Rank_CS`: `0.422–0.557`, `CatBoost_Rank_CS`: `0.531–0.653`) — substantially **higher** correlation than NB04's `LSTM_Huber_CS` (`0.225–0.289`). Meanwhile `ElasticNet_CS` had notably lower tree correlation (`0.414` vs `XGB_Rank_CS`, `0.478` vs `RF_Raw`).

### D. Mega Cross-Family Ensembles & Strict Causal OOS Stacking (`src/mega_ensemble_stacking.py`)

Merges 16 base models across Notebooks 04 + 05 + 06 (`OOS_ShrunkIC_Stack` & `OOS_PosRidge_Stack` fit split `k` weights strictly on realized OOS splits `1..k-1`, with equal weights on split 1 — zero leakage):

| Horizon | Model | CS-IC (All) | Adj t-stat | CS-IC 2020–24 | **CS-IC 2025 H1** | Splits > 0 | AUC (cs) | Acc (cs) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1d** | **`XGB_Rank_CS`** | **`0.0365`** | **`4.54`** | **`0.0363`** | `0.0388` | **6/6** | 0.5152 | **0.5116** |
| 1d | **`Mega_TabOnly`** | `0.0359` | `4.18` | `0.0352` | `0.0438` | **6/6** | **0.5173** | 0.5091 |
| 1d | `RF_Raw` | `0.0337` | `3.95` | `0.0314` | **`0.0581`** | **6/6** | 0.5136 | 0.4997 |
| 1d | `Mega_BestOfEach` | `0.0318` | `3.67` | `0.0325` | `0.0245` | **6/6** | 0.5126 | 0.5048 |
| 1d | `Mega_AllCore` | `0.0298` | `3.42` | `0.0304` | `0.0230` | **6/6** | 0.5132 | 0.5061 |
| 1d | `OOS_PosRidge_Stack` | `0.0288` | `3.32` | `0.0291` | `0.0259` | **6/6** | 0.5135 | 0.5048 |
| 1d | `OOS_ShrunkIC_Stack` | `0.0287` | `3.30` | `0.0290` | `0.0253` | **6/6** | 0.5136 | 0.5046 |
| **5d** | **`RF_Raw`** | **`0.0307`** | **`1.66`** | `0.0274` | **`0.0661`** | **6/6** | 0.5109 | 0.4846 |
| 5d | `ANN_RankMLP_CS` | `0.0290` | `1.50` | **`0.0315`** | `0.0032` | **6/6** | 0.5098 | 0.5047 |
| 5d | `Mega_TabOnly` | `0.0273` | `1.43` | `0.0290` | `0.0097` | **6/6** | 0.5098 | 0.5038 |
| 5d | `OOS_ShrunkIC_Stack` | `0.0270` | `1.41` | `0.0295` | `0.0008` | 5/6 | 0.5103 | 0.5063 |
| **10d** | **`ANN_RankMLP_CS`** | **`0.0307`** | **`1.19`** | **`0.0344`** | `−0.0093` | 4/6 | **0.5137** | 0.5075 |
| 10d | `RF_Raw` | `0.0260` | `0.99` | `0.0267` | `0.0187` | 5/6 | 0.5083 | 0.4797 |
| 10d | `Mega_AllCore` | `0.0140` | `0.55` | `0.0205` | `−0.0578` | 3/6 | 0.5018 | 0.5000 |
| **20d** | **`RF_Raw`** | **`0.0417`** | **`1.22`** | **`0.0417`** | **`0.0419`** | **6/6** | 0.5058 | 0.4836 |
| 20d | `XGB_Rank_CS` | `0.0357` | `1.04` | `0.0352` | `0.0418` | **6/6** | 0.5094 | 0.5097 |
| 20d | `Mega_BestOfEach` | `0.0251` | `0.73` | `0.0343` | `−0.0864` | 5/6 | 0.5095 | 0.4981 |

**Post-cost portfolio highlights with Newey-West HAC `alpha_nw_t` (`artifacts/upgraded_models/mega_ensemble/mega_strategy_grid.csv`):**
- **`Top5_Tranche_20d` (13 bps RT, 0% cash):** `10d LSTM_Huber_CS` **`22.63%`** CAGR (Sh `1.14`, **`alpha_nw_t = +1.65`**) · `10d RF_Raw` **`22.29%`** (Sh `1.10`, `alpha_nw_t = +1.59`, `2025 H1 = 29.84%`) · `20d RF_Raw` **`22.13%`** (Sh `1.08`, `alpha_nw_t = +1.59`) · `5d XGB_Rank_CS` `21.06%` (Sh `1.08`, `alpha_nw_t = +1.62`) · `10d ANN_RankMLP_CS` `20.65%` (Sh `1.04`, `alpha_nw_t = +1.09`) · `10d OOS_ShrunkIC_Stack` `20.64%` (Sh `1.04`, `alpha_nw_t = +0.93`).
- **`CoreTilt_Tr20` (13 bps, 5.3×/yr turnover):** `10d RF_Raw` **`19.44%`** CAGR, Sharpe `1.01`, **`alpha_nw_t = +1.70`** *(highest HAC t-stat across all tested strategies)*.
- **`Top5_Tr20_VolTg` (13 bps, 6% cash):** `10d LSTM_Huber_CS` **`21.36%`** CAGR, Sharpe **`1.37`**, Max DD **`−22.39%`**, `alpha_nw_t = +0.59`.

### E. Honest Verdict After Testing 31+ Model Configurations (Notebooks 04 + 05 + 06)
- **Upgrading neural losses & architecture worked as designed:** Differentiable IC + ListNet loss consistently beat Huber loss on the same MLP backbone (`1d/5d/10d`, making `ANN_RankMLP_CS` the #1 model on `10d` IC), and `CS_Transformer` clearly beat `LSTM`, `GRU`, and `TCN` on `1d` (`+0.0264`, `adj_t = +3.13`).
- **Broad 16-model ensembles & causal OOS stacking did NOT beat top selective models:** Because Notebook 06's neural models correlate more tightly with trees (`0.42–0.65` on `1d`) than NB04's `LSTM` (`0.22–0.29`), equal-weight blending and expanding-OOS stacking diluted peak `XGB_Rank_CS` / `RF_Raw` signal (`1d Mega_AllCore = 0.0298`, `OOS_PosRidge_Stack = 0.0288`).
- **Binding constraint identified:** Across linear, bagging, GBDT, CatBoost, RNN, ResMLP, TCN, and Cross-Stock Transformer, excess alpha Newey-West t-stats plateau at **`+1.65`–`+1.70`** (below `t = 2.0`). Further architectural complexity on the same `15`-stock OHLCV+`^NSEI` panel has diminishing returns — **universe expansion (Nifty 100/200) and orthogonal non-OHLCV data (`^INDIAVIX`, delivery %, sectors, lagged global/FX cues, FII/DII)** is now conclusively the highest-leverage next step.

### F. Generated v2 Publication Figures (`src/generate_v2_figures.py` → `results/figures/`)

*(Track B pre-fix `fig1`–`fig8` remain intact so `build_html_report.py` is unaffected.)*

| Figure | Description |
| :--- | :--- |
| `v2_fig1_cs_ic_comparison.png` | 2×2 panel: pooled `CS-IC` across `1d/5d/10d/20d` for all model families (color-coded, splits positive annotated) |
| `v2_fig2_nn_loss_ablation.png` | Neural architecture comparison (`LSTM`, `GRU`, `TCN`, `CS_Transformer`, `ResMLP`) + controlled A/B delta (Ranking loss − Huber loss on identical `13,633`-param backbone) |
| `v2_fig3_cross_family_corr.png` | 1×2 heatmap: Tabular vs Neural Spearman prediction rank correlation (`1d` and `10d`) |
| `v2_fig4_acc_cs_vs_raw.png` | Target base-rate skew (`raw_UP` vs `cs_beat_mean`) and `20d` `acc_raw` vs `acc_cs` side-by-side |
| `v2_fig5_equity_curves_v2.png` | Exact daily MTM post-cost equity curves & underwater drawdowns (`2020–2025 H1`, `2025 H1` holdout shaded) |
| `v2_fig6_strategy_risk_return.png` | Net CAGR vs Max Drawdown frontier across all NB 04+05+06 models & turnover drag reversal bar chart |

---

## Phase 15: Audited Re-Evaluation (Reproduced NB05, Tie-Fair, PR-vs-TR, Dynamic DSR & 4-Protocol RQ4)
*Status: Completed (2026-12-20) — Authoritative tables in `results/tables/v2_*.csv`, `rq4_leakage_ablation.csv`, `backtest_results.csv`, `cost_sensitivity.csv`, `regression_metrics.csv`, `explainability_summary.json`; 300-DPI plots in `results/figures/` (`fig1`–`fig8`, `v2_fig1`–`v2_fig8`). Earlier Phases 7–14 contain superseded pre-audit numbers (`13/25 bps`, `938` grid, unpurged 5d stubs, collapsed 36-feat SHAP); **Phase 15 supersedes them completely.***

### A. Verified NSE Equity Delivery Cost Basis (`configs/costs.yaml`, synced to `data/configs/costs.yaml` & `data.zip`)
- **Statutory delivery RT (`22.25 bps` → conservative `23 bps`):** STT `0.10%` **both** buy & sell (`20.0 bps` RT), stamp duty `0.015%` buy (`1.50 bps`), NSE exchange `0.00297%` per side (Oct 2024 true-to-label), SEBI `0.0001%` per side, IPFT `0.0001%` per side, GST `18%` on taxable fees. Flat DP fee (Zerodha CDSL: `INR 13.50 + 18% GST = INR 15.93`/scrip/sell-day) noted as small-account caveat.
- **Primary effective RT:** `23 bps` statutory + `5 bps` slippage = **`28 bps` RT** (`rf = 6.0%`). Turnover uses standard **one-way turnover** (`0.5 × Σ|w_t − w_{t−1}|`; two-way = `2×`).

### B. Track B (Unpurged Legacy Kaggle Archive) Re-Evaluated at `28 bps` RT, Full 5d Windows
*(Legacy `artifacts/kaggle/` used zero purge/embargo: `split_1` `train_rows = 18,435` for both `1d` and `5d`.)*

| Horizon | Model | Gross (0 bps) | Net (23 bps) | **Net (28 bps)** | Net (50 bps) | LogLoss | Brier Skill | 10-bin ECE |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1d | Naive | 18.46% | 18.30% | **18.26%** | 18.11% | 16.7890 | −0.9461 | 0.4861 |
| 1d | LogReg | 13.81% | −9.68% | **−14.10%** | −31.05% | 0.6945 | −0.0037 | 0.0219 |
| 1d | RF | 24.53% | −3.63% | **−8.85%** | −28.66% | 0.6935 | −0.0016 | 0.0190 |
| 1d | XGB | 26.36% | −1.38% | **−6.54%** | −26.23% | 0.6978 | −0.0098 | 0.0381 |
| 1d | LSTM | 15.80% | 10.73% | **9.66%** | 5.06% | 0.6937 | −0.0020 | 0.0176 |
| 5d | Naive | 17.57% | 17.41% | **17.38%** | 17.22% | 15.9080 | −0.8546 | 0.4606 |
| 5d | LogReg | 8.01% | 2.34% | **1.16%** | −3.93% | 0.6967 | −0.0138 | 0.0527 |
| 5d | RF | 11.96% | 5.73% | **4.42%** | −1.14% | 0.6948 | −0.0101 | 0.0501 |
| 5d | XGB | 17.71% | 12.97% | **11.97%** | 7.66% | 0.7027 | −0.0242 | 0.0596 |
| 5d | LSTM | 17.97% | 16.16% | **15.77%** | 14.07% | 0.6944 | −0.0091 | 0.0251 |

- Track B date-level modal regime routing (`28 bps`, splits 2–6): mean `cond_cagr = 5.15%` (`+14.48 pp` vs global XGB, `−12.46 pp` vs global Naive).
- Reproducible **75-feature Fixed-150 SHAP** (`results/tables/explainability_summary.json`, median-imputed): `1d W = 0.7489 (r = 0.6961)`, `5d W = 0.7605 (r = 0.7088)`, max 5d split mass `21.9%`, regime `r = 0.9579–0.9935`. Early-stopped diagnostic collapsed (`5d S2: 3 trees, S4: 2 trees`, `W = 0.5392 / 0.5526`, max 5d mass `34.9%`).

### C. Track A (v2) — Reproduced NB05 + Tie-Fair Audit (`results/tables/v2_*.csv`)
- **NB05 reproduced locally** (`artifacts/upgraded_models/predictions_all_splits.csv`): exact `81,060 / 81,060` 3-way alignment with NB04/06, `0` NaN/Inf, causal `XGB_Rank_CS y_pred_dir` (`split_median` match dropped from `1.0000` leaked → `0.7363`).
- **PR vs TR Benchmark Decomposition (`n = 1,359`):** `^NSEI PR = 14.79%`, `EW-15 PR (Close) = 16.83%` (`+2.03 pp/yr` price/EW/survivorship), `EW-15 TR (Adj Close) = 18.29%` (`+1.46 pp/yr` dividends; total `+3.49 pp/yr`).
- **IC Multiple Testing (`96` NW-HAC tests):** `34/96` `nw_p < 0.05`, **`20/96` BH-FDR `q < 0.05` (`1d: 18, 10d: 1, 20d: 1`)**, `10/96` Bonferroni. Top `1d`: `ElasticNet_CS +0.0346 (NW t=+4.01)`, `LogReg_CS +0.0339 (+4.25)`, `RF_Raw +0.0328 (+4.16, beats Reversal2d p=0.0151)`, `CatBoost_Rank_CS +0.0327 (+4.17)`. `XGB_Cls_Base36` (35 features, legacy key) passes FDR at `10d (+0.0390, q=0.0259, n=1,299)` & `20d (+0.0592, q=0.0098, n=1,332)`.
- **Dynamic Multi-Pool DSR (`28 bps`, tie-fair, one-way turnover):**
  - Full NB05 294-strategy grid (`std = 0.849, E[max IR|24] = 1.681`) → **`DSR ≤ 0.007`**
  - NB05 `Top5Tr20`-only (`n = 56, std = 0.430, E[max IR|24] = 0.851`) → **`DSR ≤ 0.295`** (`0.191` at `N=56`, `0.123` at `N=124`)
  - Unified `24×4` NB04+05+06 `Top5Tr20` (`n = 96, std = 0.369, E[max IR|24] = 0.731`) → **`DSR ≤ 0.398`** (`0.237` at `N=96`)
  - NW-HAC autocorrelation-adjusted `Top5Tr20` (`N=24`) → **`DSR ≤ 0.272`**
- **Power Analysis (`v2_power_analysis.json`):** `TE = 4.44%`, `SE(α) = 1.93 pp/yr`, 80%-power MDE = **`5.40 pp/yr`** (`17.2` yrs for `3 pp/yr` alpha).
- **Stale-Bar Sensitivity (`2025-03-18`–`2025-04-17`):** `max|ΔIC| = 0.00501` (`10d Ridge_CS`).
- **Horizon Concordance (unrounded ICs):** **`Kendall's W = 0.4565 (χ² = 42.00, p = 0.0091)`**.
- **Regime Heterogeneity:** Cochran `Q` `p < 0.05`: **`2/60`**; `mkt_regime` confounding: `2020 = 82.9%` High, `2023 = 72.2%` Low (`0.0%` High).
- **Decoupled 4-Protocol RQ4 (`rq4_leakage_ablation.csv`):** Random 5-Fold inflates AUC `+0.0129`–`+0.1374`. Pure boundary purge (`Unp+CleanSc − Clean`) across all 12 pairs averages **`+0.0005` AUC** (median `−0.0001`, `6/12` negative) and **`−0.0002` CS-IC** (`4/12` negative); `Unp+ScLk − Clean` averages **`+0.0004` AUC** (`6/12` negative).

### D. Authoritative Research Question & Hypothesis Verdicts (2026-12-20)

| RQ / H | Verdict | Verified Evidence |
|---|---|---|
| **RQ1 / H1** | **Not Confirmed (Weak / Confounded)** | v2 Cochran `Q p < 0.05`: `2/60`; `2020 = 82.9%` High, `2023 = 72.2%` Low |
| **RQ2 / H2** | **Partially Confirmed** | Unrounded `W = 0.4565 (p = 0.0091)`; `1d vs 10d ρ = +0.046`, `5d vs 20d ρ = +0.404` |
| **RQ3 / H3** | **Mixed / Inconclusive** | Beats global RF `+0.33` to `+1.63 pp`, max `NW t = +1.03` vs `EW-15 TR` |
| **RQ4 / H5** | **Confirmed (Random CV Severe; Boundary Modest)** | Random 5-Fold `+0.0129`–`+0.1374` AUC; pure expanding-WF purge `+0.0005` AUC avg |
| **RQ5 / H4** | **Strongly Confirmed** | `1d`: `18/24` FDR ICs yet `−4.31%` daily net (`86.1×/yr` 1-way); zero strategy passes DSR |
| **RQ6** | **Confirmed (Fixed Trees)** | 75-feat Fixed-150 SHAP: `1d W = 0.7489`, `5d W = 0.7605`; regime `r = 0.958–0.994` |

---