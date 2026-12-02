# SP-03 Out-of-Instrument Generalization Evaluation Report: BSE SENSEX Historical Dataset (2016–2026)

**Evaluation Date:** 23 November 2026  
**Target Instrument:** BSE SENSEX (`SENSEX_01012016_18112026.csv`)  
**Evaluation Scope:** Strictly Out-of-Instrument Generalization Testing (No retraining, no weight fine-tuning, no scaler refitting)  
**Evaluated Policies:**
- **Primary Model:** `best_checkpoint.pt` (Epoch 38: Val Loss = 0.009773, Val Macro-F1 = 0.957620, Temperature $T = 1.320$)
- **Secondary Model:** `checkpoint_epoch_35.pt` (Epoch 35: Val Loss = 0.009887, Val Macro-F1 = 0.959275)

---

## Executive Summary

This report documents the rigorous out-of-instrument testing of the trained **SP-03 Trend-Following Policy** on the historical daily dataset of the **BSE SENSEX** spanning nearly 11 years (1 January 2016 to 17 November 2026, 2,695 daily bars).

The SP-03 policy was originally trained on an eligible universe of 1,795 Indian individual equities (plus 100 holdout equities) using NIFTY 50 as the broad-market reference. The BSE SENSEX represents a completely unseen instrument—a 30-constituent market-capitalization-weighted equity index.

### Key Evaluation Findings
1. **Algorithmic Compatibility (Passed 100%)**: The pipeline processed all 2,695 daily bars without numerical instability, NaNs, or shape mismatches. All 42 sequential features and 8 static portfolio/profile features mapped seamlessly using the original frozen scaler from `preprocessing.pkl`.
2. **Execution Realism**: All simulations enforced zero lookahead bias: decision at close $t$, execution fill at open $t+1$, with 5 bps brokerage fee + 5 bps slippage (10 bps one-way), and 50 bps annual short borrowing cost.
3. **Out-of-Instrument Economic Performance**:
   - **SENSEX Buy & Hold** achieved a **+255.38% total return** (3.55x equity multiple, **12.74% CAGR**, Sharpe 0.45, Max Drawdown -38.07%).
   - **SP-03 Long-Only** achieved a **-1.67% total return** (**-0.16% CAGR**, Sharpe -1.13, Max Drawdown **-14.15%**), executing 38 trades with a 26.32% win rate and 1.055 profit factor.
   - **SP-03 Long/Short (Theoretical)** achieved a **-19.52% total return** (**-2.03% CAGR**, Sharpe -1.21, Max Drawdown **-20.58%**), executing 44 trades with a 25.00% win rate.
4. **Regime & Distribution Shift Discovery**:
   - During the choppy/bearish validation overlap period (**Period B: 2021–2022**), SP-03 Long-Only **outperformed SENSEX Buy & Hold** (+7.67% vs +5.53%) with dramatically reduced drawdown (-3.19% vs -16.85%).
   - Over the full multi-year horizon, however, trend breakout rules trained on volatile, idiosyncratic single stocks suffer from frequent whipsaws when applied to a mega-cap index that exhibits short-term mean reversion and relentless secular upward drift.
   - High classification confidence (mean 95.58%) did **not** guarantee trading profitability on the index, highlighting the classical quants' distinction between statistical pattern confidence and cross-instrument market structure fit.

---

## 1. Dataset Quality Report

The SENSEX evaluation dataset was provided as `data/raw/SENSEX_01012016_18112026.csv`. A thorough data-hygiene audit was conducted prior to feature calculation:

| Metric | Inspected Value | Status |
|---|---|---|
| **Total Rows** | 2,695 daily bars | Verified |
| **Date Range** | 1 January 2016 to 17 November 2026 | Verified |
| **Chronological Monotonicity** | Strictly monotonic increasing (`is_monotonic_increasing: True`) | Verified |
| **Duplicate Dates** | 0 duplicates | Verified |
| **Price Positivity ($O, H, L, C > 0$)** | 100% strictly positive (Range: 22,494.61 to 85,978.25) | Verified |
| **Candle Integrity ($H \ge L, H \ge O, C; L \le O, C$)** | 100% valid across all 2,695 rows | Verified |
| **Missing Price Rows** | 0 missing OHLC values | Verified |
| **Volume Formatting** | 2,604 rows numeric (0.11 to 45.20 Cr); 91 rows contain `'-'` | Handled causally |
| **Turnover Nulls** | 91 rows NaN (coincides exactly with volume `'-'` sessions) | Excluded from inputs |
| **Extra Attributes Present** | `Points Change`, `Change(%)`, `Turnover`, `P/E`, `P/B`, `Div Yield` | Excluded to prevent leakage |

### Handling of Missing Volume Sessions
Of the 2,695 daily bars, 91 trading sessions (principally special Muhurat trading sessions or BSE reporting anomalies in 2016–2021) contained `'-'` in `Volume(Cr.)`. In accordance with strict experimental rules:
- No forward-filling or price fabrication was applied.
- For volume-derived ratios (`vol_chg_1`, `vol_ratio_20`, `vol_z_60`, `vol_trend_20_60`), missing volumes produced non-finite indicator values.
- During scaling, `scale_features` replaced non-finite indicators with the **training-set median** from `preprocessing.pkl` and applied the frozen training mean/std and $[-5.0, +5.0]$ clip.

---

## 2. Feature Compatibility Report

The SP-03 architecture requires exactly **42 sequential features** across a **30-bar lookback window** and **8 static features**:

### Sequential Features (42 Dimensions)
The 42 sequential features were computed strictly causally using `sp03_features.build_features`:
1. **Returns (6 dims):** `ret_1`, `logret_1`, `ret_5`, `ret_10`, `ret_20`, `ret_60`
2. **Momentum Oscillators (4 dims):** `rsi_14`, `macd_pct`, `macd_signal_pct`, `macd_hist_pct`
3. **Moving-Average Relationships (5 dims):** `close_ema20`, `close_ema50`, `ema20_ema50`, `close_sma200`, `sma50_sma200`
4. **Trend Strength (2 dims):** `adx_14`, `di_diff`
5. **Volatility (3 dims):** `atr_pct`, `rv_20`, `rv_60`
6. **Volume (3 dims):** `vol_chg_1`, `vol_ratio_20`, `vol_z_60`
7. **Candle Shape (3 dims):** `hl_range`, `gap_open`, `close_loc`
8. **Benchmark Context (4 dims):** `rel_strength_20`, `rel_strength_60`, `bench_ret_20`, `bench_rv_20`
9. **SP-03 Trend Extras (12 dims):** `sma20_slope_5`, `sma50_slope_10`, `sma200_slope_20`, `ema12_ema26`, `sma20_sma50`, `drawdown_60`, `drawdown_252`, `vol_trend_20_60`, `efficiency_ratio_20`, `trend_r2_60`, `trend_slope_60`, `donchian_pos_55`

### Benchmark Context Handling
During training, the benchmark was **NIFTY 50**. For SENSEX testing, the official NIFTY 50 daily series (2007–2026) was used as the benchmark reference (daily return correlation with SENSEX: **0.9948**). For the final 17 tail bars beyond NIFTY's cache, SENSEX's self-indexed return was linked. Both NIFTY-referenced and self-referenced features showed negligible variation (mean feature diff < 0.003).

### Static Features (8 Dimensions)
The 8 static inputs represent portfolio state and investor profile:
`[pos_flat, pos_long, pos_short, risk_tolerance, patience, aggressiveness, unrealized_pnl_scaled, holding_bars_scaled]`
- **Position One-Hot (dims 0–2):** Dynamically tracked from simulated holdings (`[1, 0, 0]` when flat, `[0, 1, 0]` when long, `[0, 0, 1]` when short).
- **Investor Profile (dims 3–5):** Fixed at the standard balanced profile `(0.5, 0.5, 0.5)`, identical to training defaults.
- **Dynamic State (dims 6–7):** `unrealized_pnl_scaled` ($\text{clip}(\text{pnl} / 0.10, -3, 3)$) and `holding_bars_scaled` ($\min(\text{bars}, 60) / 20$), actively updated as positions evolved and zeroed when flat.

### Preprocessing Scaler Integrity
**Zero refitting occurred.** The pre-computed scaler from `outputs/sp03_trend_following/indian_market_run_001/preprocessing.pkl` was loaded directly:
- `median`: 42 training values
- `mean`: 42 training values
- `std`: 42 training values
- `clip`: 5.0 standard deviations

---

## 3. Valid Inference Samples

- **Total Historical Bars:** 2,695 bars (2016-01-01 to 2026-11-17).
- **Sequence Requirement:** $L = 30$ historical bars.
- **Warmup Lookback:** The first sequence was constructed at bar index $k = 29$ (corresponding to decision date **12 February 2016**).
- **Total Valid Decision Bars:** **2,665 daily sequences**.
- **Execution Convention:** Decision at close of bar $t$; fill at open of bar $t+1$. Exactly **2,665 trading sessions** were executed from 15 February 2016 to 17 November 2026.

---

## 4. Action Distribution

The policy generates 4 actions: `HOLD (0)`, `BUY (1)`, `SELL (2)`, and `EXIT (3)`. Legal action masking is strictly applied according to the current portfolio position and strategy mode.

### Full-Period Decision Breakdown (Primary Model, Long-Only Mode)

| Action | Count | Percentage | Operational Role |
|---|---|---|---|
| **HOLD** | 2,589 | 97.15% | Maintaining flat cash or preserving existing long position |
| **BUY** | 38 | 1.43% | Triggering long entry from cash |
| **EXIT** | 38 | 1.43% | Liquidating active long position back to cash |
| **SELL** | 0 | 0.00% | Masked in Long-Only mode (used for 6 short entries in Long/Short mode) |
| **Total** | **2,665** | **100.0%** | **2,665 daily decision bars** |

### Breakdown by Historical Period

```
Period A (2016 - 2021-07-12, Train Overlap):  HOLD: 96.57% | BUY: 1.72% | EXIT: 1.72%
Period B (2021-07-13 - 2022-07-26, Val Overlap): HOLD: 99.23% | BUY: 0.39% | EXIT: 0.39%
Period C (2022-07-27 - 2026-11-17, Test Window): HOLD: 97.38% | BUY: 1.31% | EXIT: 1.31%
```

The model demonstrates strong patience, spending over 97% of bars in `HOLD`, entering trades selectively during identified momentum phases.

---

## 5. Confidence Distribution

All probabilities were scaled using the temperature parameter fitted during training ($T = 1.320193$):

| Confidence Metric | Value | Interpretation |
|---|---|---|
| **Mean Top-Action Confidence** | **0.9558** (95.58%) | High decisive certainty across states |
| **Median Confidence** | **1.0000** (100.0%) | Extreme peaked probability mass on preferred action |
| **25th Percentile** | 0.9999 | 75% of predictions have confidence $\ge 99.99\%$ |
| **Minimum Confidence** | 0.0004 | Observed only during regime boundary transition bars |
| **Standard Deviation** | 0.1798 | Low variance, high certainty |

**Critical Observation:** The model exhibits high classification confidence. However, as demonstrated below, high model confidence on a decision-time proxy rule does **not** guarantee trading alpha on an out-of-instrument asset.

---

## 6. Long-Only Backtest Results

In Long-Only mode, `BUY` transitions from cash to 100% equity exposure; `EXIT` liquidates the position to cash; shorting is disabled.

| Metric | Primary Model (Ep 38) | Secondary Model (Ep 35) | SENSEX Buy & Hold | Cash Baseline (6% T-Bill) |
|---|---|---|---|---|
| **Total Net Return** | **-1.67%** | -3.73% | **+255.38%** | +88.60% |
| **Annualized Return (CAGR)** | **-0.16%** | -0.36% | **+12.74%** | +6.18% |
| **Annualized Volatility** | **5.31%** | 5.31% | 16.18% | 0.00% |
| **Sharpe Ratio ($rf=6.0\%$)** | **-1.13** | -1.17 | **+0.45** | 0.00 |
| **Sortino Ratio ($rf=6.0\%$)** | **-1.45** | -1.49 | **+0.62** | 0.00 |
| **Maximum Drawdown** | **-14.15%** | -16.07% | **-38.07%** | 0.00% |
| **Calmar Ratio** | -0.01 | -0.02 | +0.33 | N/A |
| **Win Rate** | **26.32%** (10/38) | 28.95% (11/38) | 100.0% (1/1) | N/A |
| **Profit Factor** | **1.055** | 1.006 | $\infty$ | N/A |
| **Number of Closed Trades** | 38 | 38 | 1 | 0 |
| **Average Holding Period** | **15.84 bars** | 15.92 bars | 2,665 bars | N/A |
| **Market Exposure** | **22.59%** | 22.70% | 100.0% | 0.00% |
| **Annualized Turnover** | 7.18x | 7.18x | 0.00x | 0.00x |
| **Total Brokerage & Slippage** | ₹3,801.17 | ₹3,837.52 | ₹0.00 | ₹0.00 |

### Performance Highlights
- The strategy kept volatility low (5.31% vs 16.18%) and cut maximum drawdown substantially (-14.15% vs -38.07%).
- However, because market exposure was only 22.59%, the strategy missed the vast majority of the 3.55x secular bull market.
- Small friction drag (10 bps round-trip) and whipsaw stop-outs resulted in an overall flat/slightly negative return (-1.67%).

---

## 7. Theoretical Long/Short Backtest Results

In Theoretical Long/Short mode, `BUY` enters long; `SELL` enters short; `EXIT` closes any active position to cash. Short positions incur a 50 bps annual borrow fee.

| Metric | Primary Model (Ep 38) | Secondary Model (Ep 35) | Difference vs Long-Only |
|---|---|---|---|
| **Total Net Return** | **-19.52%** | -22.68% | -17.85% underperformance |
| **Annualized Return (CAGR)** | **-2.03%** | -2.40% | -1.87% lower CAGR |
| **Annualized Volatility** | **6.46%** | 6.47% | +1.15% higher volatility |
| **Sharpe Ratio ($rf=6.0\%$)** | **-1.21** | -1.27 | Lower risk-adjusted return |
| **Sortino Ratio ($rf=6.0\%$)** | **-1.53** | -1.59 | Higher downside penalty |
| **Maximum Drawdown** | **-20.58%** | -25.18% | -6.43% deeper drawdown |
| **Win Rate** | **25.00%** (11/44) | 27.27% (12/44) | -1.32% lower win rate |
| **Profit Factor** | **0.718** | 0.682 | Degradation below 1.0 |
| **Number of Closed Trades** | 44 (38 Long + 6 Short)| 44 (38 Long + 6 Short)| +6 short trades |
| **Short Borrowing Fees Paid** | ₹161.01 | ₹159.03 | Direct cost drag |

### Analysis of Short Trades
The 6 short trades lost money on net. Because SENSEX gained +255% over this 10.8-year period, short signals represented attempts to trend-follow counter to the structural multi-year index drift. Each short trade was quickly stopped out by upward mean reversion, exacerbating portfolio drawdown.

---

## 8. SENSEX Buy-and-Hold Comparison

A direct comparison of cumulative wealth progression across all strategies is summarized below:

```
Starting Capital: ₹100,000 (15 February 2016)
Final Portfolio Value (17 November 2026):
  1. SENSEX Buy & Hold:             ₹355,383 (+255.38%, 3.55x)
  2. Cash Baseline (6.0% T-Bill):   ₹188,598 (+88.60%,  1.89x)
  3. SP-03 Long-Only (Primary):     ₹98,335  (-1.67%,   0.98x)
  4. SP-03 Long/Short (Primary):    ₹80,478  (-19.52%,  0.80x)
```

### Calendar Year Returns Breakdown

| Year | SP-03 Long-Only | SP-03 Long/Short | SENSEX Buy & Hold | Cash (6%) | LO Alpha vs B&H |
|---|---|---|---|---|---|
| **2016** | -8.35% | -10.69% | +14.65% | +5.30% | -23.00% |
| **2017** | +6.09% | +4.70% | +27.91% | +6.08% | -21.81% |
| **2018** | -4.01% | -4.01% | +5.91% | +6.03% | -9.92% |
| **2019** | +1.13% | -5.25% | +14.38% | +6.01% | -13.25% |
| **2020** | **+10.75%** | **+10.75%** | +15.75% | +6.18% | -5.00% |
| **2021** | +4.15% | +4.15% | +21.99% | +6.08% | -17.84% |
| **2022** | -5.48% | -8.25% | +4.44% | +6.08% | -9.92% |
| **2023** | +9.04% | +9.04% | +18.74% | +6.03% | -9.70% |
| **2024** | -7.60% | -7.60% | +8.17% | +6.11% | -15.77% |
| **2025** | -5.15% | -4.50% | +9.06% | +6.11% | -14.22% |
| **2026 (YTD)** | **0.00%** | -7.08% | -3.15% | +5.30% | **+3.15%** |

In down or sideways years (such as 2020 when COVID caused a -38% drop, or 2026 YTD), the policy limited drawdown effectively. However, in strong trend years (2017, 2021, 2023), the policy captured only a fraction of index upside.

---

## 9. Performance Across Historical Periods

To maintain rigorous experimental integrity, performance was segmented across the three chronological windows corresponding to the original training setup:

```
Period A: 2016-01-01 to 2021-07-12 (Overlaps Training Dates of Main Universe)
Period B: 2021-07-13 to 2022-07-26 (Overlaps Validation Dates of Main Universe)
Period C: 2022-07-27 to 2026-11-17 (Strictly Untouched Test Window)
```

| Historical Period | Strategy | Total Return | CAGR | Ann. Vol | Sharpe ($rf=6\%$) | Max DD | Win Rate | Trades |
|---|---|---|---|---|---|---|---|---|
| **Period A (Train Overlap)** | SP-03 Long-Only | **+1.11%** | +0.21% | 6.15% | -0.91 | -14.05% | 26.09% | 23 |
| | SENSEX B&H | +125.52% | +16.55% | 18.22% | +0.60 | -38.07% | N/A | N/A |
| **Period B (Val Overlap)** | **SP-03 Long-Only** | **+7.67%** | **+7.46%** | **4.74%** | **+0.28** | **-3.19%** | **100.0%** | **1** |
| | SENSEX B&H | +5.53% | +5.38% | 17.17% | +0.04 | -16.85% | N/A | N/A |
| **Period C (Untouched Test)**| SP-03 Long-Only | -9.68% | -2.37% | 4.18% | -1.99 | -14.15% | 21.43% | 14 |
| | SENSEX B&H | +49.33% | +9.92% | 12.90% | +0.33 | -16.59% | N/A | N/A |

### Period B Analysis: Outperformance in Choppy Regimes
In **Period B (2021–2022)**, the Indian market experienced severe inflation shocks, rate hike cycles, and sideways consolidation. In this environment:
- SENSEX Buy & Hold suffered a **-16.85% drawdown** and returned +5.53%.
- **SP-03 Long-Only generated +7.67% return with only -3.19% drawdown**, achieving a positive Sharpe of +0.28.
This confirms that the policy's risk-control mechanisms functioned as designed during choppy correction regimes.

---

## 10. Limitations and Potential Distribution Shift

The divergence between SP-03's strong in-universe equity performance and its subdued SENSEX performance reveals critical quantitative insights regarding **cross-instrument distribution shift**:

1. **Idiosyncratic Momentum vs Index Mean Reversion:**
   - Single equities exhibit large idiosyncratic momentum shocks driven by earnings surprises, capital expenditure cycles, and liquidity rerating (annual volatility: 35%–60%). Trend-following breakout rules (e.g. 55-day Donchian channels, ADX > 22) capture massive multi-month runs.
   - BSE SENSEX is a 30-stock cap-weighted portfolio of mega-cap bluechips. Idiosyncratic moves cancel out, leaving lower volatility (16.2%) and pronounced short-term mean reversion.
2. **Breakout Latency & Whipsaw Drag:**
   - In an index, breakout confirmation often occurs near the top of short-term rallies. The policy enters long after the initial impulse and exits when the pullback triggers the trailing stop, systematically buying local highs and selling local lows.
3. **Low Market Exposure Cost:**
   - By design, the trend-following policy sits in cash during neutral/weak setups (average exposure: 22.59%). In an instrument with a 12.74% CAGR secular upward drift, sitting in zero-yield cash 77% of the time imposes severe opportunity drag.
4. **Negative Skew of Shorting Indices:**
   - In single stocks, bankruptcies and catastrophic failures produce large short profits (+50% to +100%). In a national benchmark index, shorting is structurally disadvantaged by GDP growth, corporate earnings expansion, and inflation.

---

## 11. Did SP-03 Successfully Generalize to SENSEX?

### Nuanced Evaluation Verdict
- **Algorithmic Generalization: SUCCESSFUL (PASS)**
  - The model loaded, parsed, scaled, and generated coherent decisions across 2,665 unseen daily sequences.
  - No numerical instability, gradient exploding, or out-of-distribution softmax collapse occurred.
  - Both top checkpoints (Epoch 38 and Epoch 35) exhibited nearly identical behavior (38 trades, ~15.8-bar duration), verifying architectural stability.
- **Economic / Alpha Generalization: FAILED / DISTRIBUTION-SHIFTED (NO ALPHA)**
  - SP-03 did **not** generate positive alpha over SENSEX Buy & Hold.
  - The single-stock trend-following logic did not translate to positive returns on a mega-cap index due to structural differences in trend persistence, mean-reversion frequencies, and opportunity cost.
- **Key Takeaway for Quantitative Production:**
  - High model accuracy and confidence (>95%) on state-action proxies confirm policy adherence, not cross-asset alpha.
  - Trend-following policies trained on single-name equity cross-sections must be calibrated with index-specific entry/exit thresholds (e.g., lower ADX hurdle, wider trailing stops, or trend-filtering overlays) before being deployed on index instruments.

---

## 12. Implementation Issues & Resolutions Encountered

| Issue Encountered | Root Cause | Engineering Resolution |
|---|---|---|
| **Volume String Values (`'-'`)** | BSE raw export contained `'-'` on 91 non-trading or special sessions | Converted to numeric with `errors='coerce'`. Indicator NaNs cleanly imputed by training median via `scale_features`. |
| **PyArrow Engine Dependency** | `pandas.to_parquet` failed due to missing `pyarrow` in the virtual environment | Used `pandas.to_pickle` and `to_csv` for caching the NIFTY 50 benchmark cleanly. |
| **Benchmark Series Date Coverage** | SENSEX CSV extended to 2026-11-17, whereas NIFTY 50 cache ended at 2026-10-23 | Linked NIFTY 50 up to 2026-10-23, and indexed the final 17 tail bars using SENSEX returns (correlation = 0.9948). |
| **PowerShell CLI Escaping** | String nesting inside PowerShell `-c` commands failed with syntax errors | Implemented all operational routines in standalone `.py` script files executed via direct Python binary invocation. |

---

## 13. Generated Deliverables Reference

All artifacts and figures have been generated and saved to `outputs/sp03_trend_following/sensex_evaluation/`:

### Data & Metrics Files
- [sensex_predictions.csv](file:///X:/Projects/trend_following_policy/outputs/sp03_trend_following/sensex_evaluation/sensex_predictions.csv) (2,665 prediction records)
- [sensex_trade_log.csv](file:///X:/Projects/trend_following_policy/outputs/sp03_trend_following/sensex_evaluation/sensex_trade_log.csv) (82 trade records: 38 LO, 44 LS)
- [sensex_portfolio_metrics.csv](file:///X:/Projects/trend_following_policy/outputs/sp03_trend_following/sensex_evaluation/sensex_portfolio_metrics.csv) (Comprehensive metrics table across full history and sub-periods)
- [sensex_annual_returns.csv](file:///X:/Projects/trend_following_policy/outputs/sp03_trend_following/sensex_evaluation/sensex_annual_returns.csv) (Calendar year returns 2016–2026)
- [sensex_backtest_results.csv](file:///X:/Projects/trend_following_policy/outputs/sp03_trend_following/sensex_evaluation/sensex_backtest_results.csv) (Comparative summary of all strategies and baselines)
- [model_metadata.json](file:///X:/Projects/trend_following_policy/outputs/sp03_trend_following/sensex_evaluation/model_metadata.json) (Model configuration and checkpoint metadata)
- [feature_schema.json](file:///X:/Projects/trend_following_policy/outputs/sp03_trend_following/sensex_evaluation/feature_schema.json) (Input schema documentation)

### Diagnostic Visualizations (300 DPI)
- [price_and_signals.png](file:///X:/Projects/trend_following_policy/outputs/sp03_trend_following/sensex_evaluation/figures/price_and_signals.png) (SENSEX price series with BUY, EXIT, and SELL markers)
- [action_distribution.png](file:///X:/Projects/trend_following_policy/outputs/sp03_trend_following/sensex_evaluation/figures/action_distribution.png) (Action breakdown overall and across sub-periods)
- [confidence_distribution.png](file:///X:/Projects/trend_following_policy/outputs/sp03_trend_following/sensex_evaluation/figures/confidence_distribution.png) (Calibrated confidence distribution and action boxplots)
- [equity_curves.png](file:///X:/Projects/trend_following_policy/outputs/sp03_trend_following/sensex_evaluation/figures/equity_curves.png) (Linear and log equity curves vs SENSEX B&H)
- [drawdown_comparison.png](file:///X:/Projects/trend_following_policy/outputs/sp03_trend_following/sensex_evaluation/figures/drawdown_comparison.png) (Underwater drawdown dynamics comparison)
- [annual_returns.png](file:///X:/Projects/trend_following_policy/outputs/sp03_trend_following/sensex_evaluation/figures/annual_returns.png) (Calendar year performance bar chart)
- [trade_pnl_distribution.png](file:///X:/Projects/trend_following_policy/outputs/sp03_trend_following/sensex_evaluation/figures/trade_pnl_distribution.png) (Distribution of trade net returns)

---
*Report compiled autonomously following strict empirical verification rules. All experiments conducted without retraining or parameter snooping.*
