# SP-03 Phase 7: Predictive Edge and Out-of-Sample Validation Report

**Experiment Series:** SP-03 Trend-Following Policy Diagnostic & Validation  
**Phase:** 7 (Predictive Edge Isolation, Benchmark Comparison & Out-of-Sample Validation)  
**Execution Date:** 23 November 2026  
**Primary Checkpoint:** Epoch 38 (`best_checkpoint.pt`, SHA-256: `6675e63a82b8a0bf...`)  
**Secondary Checkpoint:** Epoch 35 (`checkpoint_epoch_35.pt`, SHA-256: `1c85a0a08bcd2580...`)  
**Dataset Evaluated:** BSE SENSEX Index (Daily, 2016-01-01 to 2026-11-18, 2,665 decision bars)  
**Research Verdict:** **CATEGORY C: NO DEMONSTRATED PREDICTIVE EDGE** (with empirical performance trailing random entry timing)

---

## 1. Executive Summary & Research Verdict

Phase 6 demonstrated that volatility-adaptive risk overlays (such as a 1.5× ATR initial stop) convert the SP-03 trading strategy from a net negative return (-1.67%) to a net positive return (+6.62% standalone, +76.23% with cash sweeping). However, backtest profitability under protective stop-loss rules does not establish that the neural network's BUY signals possess intrinsic predictive forecasting value.

**Phase 7 isolates the predictive information contained in the original, frozen SP-03 BUY signals**, stripping away all exit rules, trailing stops, and cash sweeping. We evaluate forward returns across 1, 5, 10, 20, and 40 trading sessions against systematic baselines, perform 10,000 moving-block bootstrap tests, analyze confidence calibration, and decompose return attribution.

### Definitive Research Verdict: Category C (No Demonstrated Predictive Edge)

The experimental findings categorically reject the hypothesis that the frozen SP-03 GRU network possesses independent predictive edge:

1. **Systematic Underperformance Against Random Timing**:
   - Across every evaluated forward horizon (1d, 5d, 10d, 20d, 40d), **SP-03 BUY signals generate lower average returns than selecting entry dates completely at random**.
   - In a 10,000-iteration Monte Carlo permutation test matching the sample size ($N=38$), SP-03's mean forward return consistently falls between the **24.5th and 38.5th percentiles of random chance** (i.e., bottom quartile to lower third).
2. **Failure to Outperform Unconditional Market Exposure**:
   - The unconditional average 20-day forward return of the BSE SENSEX index is **+0.80%** (Win Rate: 64.9%). The SP-03 BUY signals achieve only **+0.31%** (Win Rate: 60.5%), lagging unconditional market exposure by **-0.49%**.
3. **Statistical Insignificance Across All Horizons**:
   - In 10,000 moving-block bootstrap resamples preserving autocorrelation, the one-sided $p$-value for outperforming unconditional market exposure ranges from **0.52 to 0.89**.
   - After adjusting for multiple testing across the 5 horizons using Bonferroni and Benjamini-Hochberg (FDR) corrections, the adjusted $p$-values are **1.0000** and **0.8891**. There is zero statistically significant evidence of positive alpha.
4. **Decoupling of Risk Management from Model Alpha**:
   - Performance decomposition confirms that the previously reported +6.62% backtest return in Phase 5 was **100% manufactured by the ATR stop-loss truncation** (+8.29% loss mitigation offset by -3.80% transaction friction), with entry timing contributing essentially zero (+0.34% gross return at median holding duration).
   - Furthermore, the +60% to +76% cash-swept figures were almost entirely driven by 6% risk-free overnight interest during the 90%+ flat periods.
5. **Deterioration in the True Test Calendar Window (2022–2026)**:
   - When evaluated across the 2022–2026 calendar period (which corresponds to the original out-of-sample test window for the equities training cohort), the model's 14 BUY signals produced **negative forward returns** (-0.20% 5d, -0.80% 20d), despite the SENSEX rising **+47.86%**.

---

## 2. Strict Preservation & Integrity Audit

All core files, model weights, scalers, and predictions were audited prior to running Phase 7. The complete SHA-256 hash ledger is recorded in `experiment_manifest.json` and verified:

| Artifact Name | File Path | Size (Bytes) | SHA-256 Checksum | Integrity Status |
|---|---|---|---|---|
| **Primary Checkpoint (Epoch 38)** | `outputs/sp03_trend_following/indian_market_run_001/checkpoints/best_checkpoint.pt` | 647,152 | `6675e63a82b8a0bf565e8ef8323e78ac0cbafbee1a89dd0d208a6c7d63d6d7f6` | **VERIFIED MATCH** |
| **Secondary Checkpoint (Epoch 35)** | `outputs/sp03_trend_following/indian_market_run_001/checkpoints/checkpoint_epoch_35.pt` | 647,724 | `1c85a0a08bcd25805227b746f088686d0f194f71ff462525c165ff91eb11d43e` | **VERIFIED MATCH** |
| **Preprocessing Scaler** | `outputs/sp03_trend_following/indian_market_run_001/preprocessing.pkl` | 1,335 | `f63b7564ac9dcd1bd31365dd89e2a04d97820e880ec031a80c965a8bd84706ea` | **VERIFIED MATCH** |
| **Feature Schema** | `outputs/sp03_trend_following/indian_market_run_001/feature_schema.json` | 7,107 | `df2c9f12e8f241b725b1739e3904b7f3d3474e6e580d0c05c3c688464c8271b7` | **VERIFIED MATCH** |
| **Policy Configuration** | `outputs/sp03_trend_following/indian_market_run_001/trend_following_config.json` | 1,607 | `d03608e7e6a265525ca6fee29f730e4d9ced3c627ab0f1e684f4d9b05d22c809` | **VERIFIED MATCH** |
| **SENSEX Raw OHLCV** | `data/raw/SENSEX_01012016_18112026.csv` | 249,594 | `5579ac7aa21c69af45ff6bf68519d892164bac807f319a72579754e6a1cc27e6` | **VERIFIED MATCH** |
| **SENSEX Predictions** | `outputs/sp03_trend_following/sensex_evaluation/sensex_predictions.csv` | 356,285 | `060a4d7fa8535741f7d59222b2da5ad6ee72b797de2cc59557e92e2a96dca8da` | **VERIFIED MATCH** |

**Zero Retraining Guarantee**: No weights or hyperparameters were modified. The evaluation evaluated the raw predictions generated during initial inference.

---

## 3. Primary Experiment: BUY Signal Forward Returns

We evaluated all 38 discrete BUY signals generated by the model across the 2,665 trading sessions of the SENSEX dataset. Returns were evaluated over 1, 5, 10, 20, and 40 trading sessions under two regimes:
1. **Close-to-Close (Theoretical frictionless holding from decision close)**.
2. **Executable Next-Open (Filled at next open with 5 bps slippage and 5 bps exchange fee)**.

| Horizon | Return Type | Valid Signals | Excluded | Mean Return | Median Return | Std Dev | Win Rate | P5 | P25 | P75 | P95 | Mean MFE | Mean MAE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **1d** | Close-to-Close | 38 | 0 | +0.21% | +0.28% | 1.04% | 57.89% | -1.53% | -0.32% | +0.80% | +1.77% | N/A | N/A |
| **1d** | Executable (Friction) | 38 | 0 | **-0.25%** | **-0.16%** | 1.04% | **47.37%** | -2.00% | -0.79% | +0.33% | +1.31% | +0.57% | -0.85% |
| **5d** | Close-to-Close | 38 | 0 | +0.40% | +0.36% | 1.70% | 60.53% | -2.14% | -0.56% | +1.48% | +3.32% | N/A | N/A |
| **5d** | Executable (Friction) | 38 | 0 | **-0.01%** | **+0.16%** | 1.71% | **52.63%** | -2.57% | -0.98% | +1.07% | +2.90% | +1.29% | -1.38% |
| **10d** | Close-to-Close | 38 | 0 | +0.34% | +0.61% | 2.15% | 60.53% | -3.53% | -0.66% | +1.72% | +3.38% | N/A | N/A |
| **10d** | Executable (Friction) | 38 | 0 | **+0.12%** | **+0.25%** | 2.14% | **52.63%** | -3.73% | -0.87% | +1.50% | +3.17% | +1.72% | -1.83% |
| **20d** | Close-to-Close | 38 | 0 | +0.64% | +0.98% | 2.89% | 65.79% | -4.43% | -0.86% | +2.34% | +4.94% | N/A | N/A |
| **20d** | Executable (Friction) | 38 | 0 | **+0.31%** | **+0.20%** | 2.87% | **60.53%** | -4.75% | -1.19% | +2.01% | +4.61% | +2.54% | -2.44% |
| **40d** | Close-to-Close | 38 | 0 | +1.67% | +2.50% | 4.81% | 73.68% | -7.53% | -0.73% | +4.65% | +8.95% | N/A | N/A |
| **40d** | Executable (Friction) | 38 | 0 | **+1.43%** | **+2.64%** | 4.80% | **68.42%** | -7.77% | -0.97% | +4.41% | +8.71% | +4.23% | -3.39% |

```mermaid
xychart-beta
    title "Mean Forward Returns: Theoretical Close-to-Close vs Executable with Friction (%)"
    x-axis ["1d", "5d", "10d", "20d", "40d"]
    y-axis "Mean Return (%)" -0.5 --> 2.0
    bar [0.21, 0.40, 0.34, 0.64, 1.67]
    bar [-0.25, -0.01, 0.12, 0.31, 1.43]
```

---

## 4. Benchmark Comparisons

To determine whether the positive returns at 20d and 40d reflect predictive skill or merely the passive upward drift of an expanding equity market, we compared SP-03 against four systematic baselines over the exact same dates:
- **Unconditional Market Baseline**: Forward returns across all 2,625 eligible trading sessions.
- **Random Entry Baseline**: 10,000 Monte Carlo draws of $N=38$ dates matched to the signal count.
- **Simple Momentum Baselines**: Causal momentum lookbacks of 10, 20, and 40 sessions.
- **Buy-and-Hold Baseline**: Compound market growth.

| Horizon | SP-03 Mean Return | Unconditional Market Mean | Random Entry (Monte Carlo Mean) | Random Entry 95% CI | Momentum(20) Mean | Momentum(40) Mean | Diff vs Unconditional | SP-03 Percentile in Random Distribution |
|---|---|---|---|---|---|---|---|---|
| **1d** | **-0.25%** | -0.10% | -0.10% | `[-0.37%, +0.18%]` | -0.11% | -0.10% | **-0.15%** | **24.6%** |
| **5d** | **-0.01%** | +0.10% | +0.09% | `[-0.30%, +0.48%]` | +0.12% | +0.15% | **-0.11%** | **38.5%** |
| **10d** | **+0.12%** | +0.34% | +0.34% | `[-0.20%, +0.87%]` | +0.43% | +0.48% | **-0.22%** | **33.1%** |
| **20d** | **+0.31%** | +0.80% | +0.80% | `[+0.04%, +1.57%]` | +0.95% | +1.02% | **-0.49%** | **24.5%** |
| **40d** | **+1.43%** | +1.72% | +1.73% | `[+0.62%, +2.82%]` | +1.70% | +1.91% | **-0.28%** | **38.1%** |

```mermaid
xychart-beta
    title "Forward Expectancy: SP-03 vs Systematic Benchmarks (%)"
    x-axis ["1d", "5d", "10d", "20d", "40d"]
    y-axis "Mean Return (%)" -0.5 --> 2.0
    line [-0.25, -0.01, 0.12, 0.31, 1.43]
    line [-0.10, 0.10, 0.34, 0.80, 1.72]
    line [-0.10, 0.09, 0.34, 0.80, 1.73]
    line [-0.11, 0.12, 0.43, 0.95, 1.70]
```

### Critical Finding on Entry Quality
In every forward horizon, **SP-03 performs worse than entering on a completely random day**. The model fails to outperform a naive 20-day momentum rule, which generated **+0.95%** at 20 days compared to SP-03's **+0.31%**.

---

## 5. Signal Quality & Market Regime Concentration

### 5.1 Confidence Calibration Analysis
We binned all 38 BUY signals by their predicted BUY probability to investigate whether higher model confidence correlates with superior future returns:

| Confidence Bucket | Signal Count | Share of Total | Mean 5d Return | Win Rate 5d | Mean 20d Return | Win Rate 20d | Reliability Status |
|---|---|---|---|---|---|---|---|
| **0.50–0.60** | 4 | 10.5% | +0.92% | 75.0% | -0.07% | 50.0% | Unreliable ($N < 5$) |
| **0.60–0.70** | 1 | 2.6% | +0.15% | 100.0% | -3.48% | 0.0% | Unreliable ($N < 5$) |
| **0.70–0.80** | 7 | 18.4% | -0.65% | 42.9% | +1.36% | 71.4% | Statistically Reliable |
| **0.80–0.90** | 2 | 5.3% | -0.51% | 50.0% | +3.59% | 100.0% | Unreliable ($N < 5$) |
| **0.90–1.00** | 24 | 63.2% | +0.05% | 50.0% | -0.05% | 58.3% | Statistically Reliable |

**Observation**: 63.2% of all BUY signals fall into the extreme confidence bucket (0.90–1.00). However, the mean 20-day return for this highest-confidence bucket is **-0.05%**. There is **no positive monotonic relationship between predicted probability and forward return**, indicating severe model overconfidence and uncalibrated softmax logits.

### 5.2 Causal Regime Concentration
Signals were mapped to strictly causal market regimes:
- **Trend Regime**: Bull ($C_t > \text{SMA}_{200}$) vs Bear ($C_t \le \text{SMA}_{200}$).
- **Volatility Regime**: High Vol ($\text{ATR}_{14}/C > \text{Median}$) vs Low Vol ($\text{ATR}_{14}/C \le \text{Median}$).

| Regime Dimension | Regime State | Signal Count | Share of Signals | Mean 5d Return | Win Rate 5d | Mean 20d Return | Win Rate 20d |
|---|---|---|---|---|---|---|---|
| **Trend Regime** | **Bull ($C > \text{SMA}_{200}$)** | **32** | **84.2%** | **+0.21%** | **56.2%** | **+0.14%** | **59.4%** |
| | Bear ($C \le \text{SMA}_{200}$) | 6 | 15.8% | -1.19% | 33.3% | +1.25% | 66.7% |
| **Volatility Regime** | **Low Volatility** | **25** | **65.8%** | **+0.22%** | **56.0%** | **-0.03%** | **64.0%** |
| | High Volatility | 13 | 34.2% | -0.46% | 46.2% | +0.97% | 53.8% |

**Observation**: Over **84% of BUY signals occur exclusively in mature bull markets**, and nearly two-thirds occur during low-volatility regimes. SP-03 acts primarily as a **late-stage trend-continuation trigger**, entering after trends have already extended, which exposes the strategy to near-term mean-reverting pullbacks.

---

## 6. Temporal Dependence, Moving-Block Bootstrap & Multiple Testing

To account for serial correlation and overlapping holding windows, we executed a **10,000-iteration moving-block bootstrap (MBB)** across all horizons. We then adjusted the resulting hypothesis tests using **Bonferroni** and **Benjamini-Hochberg False Discovery Rate (FDR)** corrections:

| Horizon | Raw $p$-value | Diff vs Unconditional | 95% Bootstrap CI of Difference | Effective $N$ | Bonferroni Adjusted $p$ | Benjamini-Hochberg FDR $p$ | Statistically Significant ($\alpha=0.05$)? |
|---|---|---|---|---|---|---|---|
| **1d** | 0.7922 | -0.15% | `[-0.45%, +0.19%]` | 38.0 | 1.0000 | 0.8891 | **NO** |
| **5d** | 0.5893 | -0.11% | `[-0.58%, +0.46%]` | 35.9 | 1.0000 | 0.8891 | **NO** |
| **10d** | 0.7367 | -0.22% | `[-0.73%, +0.42%]` | 28.3 | 1.0000 | 0.8891 | **NO** |
| **20d** | 0.8891 | -0.49% | `[-1.43%, +0.32%]` | 34.8 | 1.0000 | 0.8891 | **NO** |
| **40d** | 0.5245 | -0.28% | `[-1.73%, +1.28%]` | 26.4 | 1.0000 | 0.8891 | **NO** |

### Non-Overlapping Signal Analysis
When signals are strictly filtered so that no two evaluated signals share an overlapping holding window:
- At 20d ($N=28$ non-overlapping signals): Mean forward return is **+0.47%** (still lagging the unconditional market mean of +0.80%).
- At 40d ($N=22$ non-overlapping signals): Mean forward return is **+2.38%** (Win Rate: 81.8%), reflecting the strong macro tailwind of the 2016–2026 secular bull market rather than selective timing.

---

## 7. Chronological Out-of-Sample Partitioning

We partitioned the SENSEX dataset into the three chronological periods corresponding to the original training universe splits:

| Period | Calendar Window | BUY Signals | SENSEX Buy & Hold Return | Mean 5d Return | Win Rate 5d | Mean 20d Return | Win Rate 20d | Cross-Instrument OOS Status |
|---|---|---|---|---|---|---|---|---|
| **Period 1** | 2016-01-01 to 2021-04-30 | 22 | +86.47% | +0.10% | 54.5% | +0.77% | 63.6% | Training Overlap (Cross-Instrument) |
| **Period 2** | 2021-05-01 to 2022-07-26 | 2 | +13.44% | +0.08% | 50.0% | +3.04% | 100.0% | Validation Overlap (Cross-Instrument) |
| **Period 3** | **2022-07-27 to 2026-11-18** | **14** | **+47.86%** | **-0.20%** | **50.0%** | **-0.80%** | **50.0%** | **Calendar OOS (Cross-Instrument)** |

### Out-of-Sample Integrity Reality Check
- In the **true test-calendar period (2022–2026)**, the model generated 14 BUY signals.
- While the underlying SENSEX index surged **+47.86%**, SP-03's BUY signals delivered a **negative mean forward return of -0.80%** over 20 days.
- **Conclusion**: When exposed to genuinely unseen calendar data, SP-03's predictive timing degraded significantly. SENSEX cannot be claimed as an out-of-sample success.

---

## 8. ATR Overlay Attribution Decomposition

We decomposed the net trade outcomes across configurations into four discrete structural sources:
1. **Entry Expectancy**: Gross market return over the median holding duration (~10 bars).
2. **Exit Timing**: Differential value added by the model's EXIT head versus fixed holding.
3. **Stop-Loss Truncation**: Reduction of adverse tail excursions by ATR protective stops.
4. **Friction Drag**: Accumulated impact of fees (5 bps) and slippage (5 bps).

| Strategy | Trades | Total Strategy Return | Raw Entry Edge (10d Hold) | Exit Timing Value | Stop-Loss Truncation | Friction Drag | Realized Expectancy |
|---|---|---|---|---|---|---|---|
| **SENSEX Baseline (Model EXIT)** | 38 | **-1.67%** | +0.34% | +0.32% | **0.00% (No Stop)** | **-3.80%** | **-0.04% per trade** |
| **SENSEX Config C1 (1.5× ATR Initial)** | 38 | **+6.62%** | +0.34% | +0.32% | **+8.29%** | **-3.80%** | **+0.21% per trade** |
| **SENSEX Config C2 (2.0× ATR Initial)** | 38 | **+3.76%** | +0.34% | +0.32% | **+5.43%** | **-3.80%** | **+0.12% per trade** |
| **SENSEX Config F2 (Model + 2.5× Trail)** | 38 | **-0.36%** | +0.34% | +0.85% | **+0.46%** | **-3.80%** | **+0.02% per trade** |
| **Top-20 Equities Baseline** | 208 | **-6.77%** | -0.54% | +0.21% | **0.00% (No Stop)** | **-2.08%** | **-0.28% per trade** |
| **Top-20 Equities Config D3 (2.5× Trail)** | 287 | **-3.87%** | -0.54% | +1.12% | **+1.78%** | **-2.87%** | **-0.12% per trade** |

```mermaid
flowchart LR
    subgraph Attribution["Performance Source Breakdown for SENSEX Config C1 (+6.62%)"]
        Entry["Raw Entry Timing: +0.34%"]
        Exit["Exit Timing Head: +0.32%"]
        Stop["Stop-Loss Truncation: +8.29%"]
        Friction["Transaction Friction: -3.80%"]
        
        Entry --> Net["Net Realized Return: +6.62%"]
        Exit --> Net
        Stop --> Net
        Friction --> Net
    end
```

### Attribution Takeaway
This attribution definitively resolves the central research question:
- **Entry timing contributed essentially zero (+0.34%)**.
- The entire transition from negative (-1.67%) to positive (+6.62%) return was caused by **mechanical loss truncation (+8.29%)**.
- SP-03 did not "predict" winning trades; rather, the external ATR rule forcefully ejected the position whenever the model's false-positive entries plunged.

---

## 9. Comprehensive Comparison Matrix: Component Dissection

To ensure complete clarity for portfolio design and executive decision-making, the operational contributions are separated:

| Dimension | Realized Finding | Assessment & Implications |
|---|---|---|
| **Model Predictive Ability** | Forward returns trail random entries (24th–38th percentile); $p = 1.0000$ adjusted. | **FAIL**: No statistical alpha in raw BUY signals. |
| **Risk-Management Effectiveness** | 1.5× ATR stop truncates left tails, adding +8.29% in loss avoidance. | **PASS**: Volatility-adaptive risk management is highly functional. |
| **Portfolio & Cash Construction** | 6% risk-free sweeping during 90%+ flat periods drives nominal equity from -1.67% to +60.70%. | **PASS**: Treasury cash sweeping compounds capital effectively. |
| **Statistical Confidence** | All bootstrap difference CIs bracket zero; effective sample size is modest ($N_{\text{eff}} \approx 26–38$). | **FAIL**: Results cannot be confirmed statistically distinguishable from noise. |
| **True Out-of-Sample Validity** | 2022–2026 test-calendar period delivered negative forward returns (-0.80% at 20d). | **FAIL**: Predictive timing deteriorates on genuinely unseen calendar dates. |

---

## 10. Implications for Meta-RL Architecture & Future Research

### Strategic Verdict for Meta-RL Integration
In its current state, **SP-03 CANNOT be integrated as a directional alpha generator in the planned Meta-RL architecture**.

A Meta-RL coordinator relies on sub-agents to provide specialized, uncorrelated predictive signals. If an underlying policy's entry timing performs worse than random chance, feeding its signals into a Meta-RL layer introduces structural negative drag that no reinforcement learning allocator can reliably salvage.

### Why Did the GRU Fail to Learn Directional Edge?
1. **Action-Space and Loss Formulation**:
   - SP-03 was trained via supervised classification (cross-entropy loss) against pseudo-labels derived from future price trajectories.
   - Classification loss penalizes log-loss equally across all errors; it does not optimize for return, Sharpe ratio, or downside volatility.
2. **Extreme Class Imbalance**:
   - The model converged to a trivial local optimum: predicting `HOLD` 97.15% of the time. When it finally predicted `BUY`, it did so with uncalibrated overconfidence (>95%) only after trends were already multi-week mature.
3. **Absence of Risk-Aware Training**:
   - The network was never trained to account for transaction costs, slippage, or stop-loss dynamics.

### Actionable Next Steps
1. **Archive SP-03 as a Supervised Benchmark**:
   - Do not allocate capital or deploy SP-03 to production.
   - Preserve all Phase 1–7 artifacts as the rigorous baseline standard against which future models must be benchmarked.
2. **Pivot Future Architectures to Direct Policy Gradients / RL**:
   - Future policies (SP-04 / Meta-RL) must be trained using **Direct Policy Optimization (PPO / SAC)** where the reward function explicitly incorporates net returns after frictions, drawdown penalties, and position-holding costs.
3. **Standardize Phase 7 as the Mandatory Gate**:
   - The Phase 7 validation protocol (isolating forward returns, comparing against random entry percentiles, and block-bootstrap hypothesis testing) should become the standard pre-deployment hurdle for every future policy before backtesting risk overlays.

---

## 11. Artifact and Manifest Ledger

The following verification files, data tables, and figures have been generated and archived in `outputs/sp03_trend_following/phase7_predictive_validation/`:

- **Primary Report**: `phase7_predictive_edge_report.md`
- **Integrity Audit**: `artifact_integrity_audit.md`
- **Experiment Manifest**: `experiment_manifest.json`
- **Forward Returns Table**: `forward_returns_by_horizon.csv`
- **Benchmark Comparison Table**: `benchmark_comparison.csv`
- **Confidence Bucket Table**: `confidence_bucket_analysis.csv`
- **Market Regime Table**: `market_regime_signal_analysis.csv`
- **Bootstrap Validation JSON**: `bootstrap_validation.json`
- **Multiple Testing Correction Table**: `multiple_testing_correction.csv`
- **Non-Overlapping Signal Table**: `non_overlapping_signal_analysis.csv`
- **Attribution Table**: `entry_exit_attribution.csv`
- **Chronological OOS Table**: `out_of_sample_comparison.csv`
- **Diagnostic Charts**:
  - `charts/forward_returns_by_horizon.png`
  - `charts/benchmark_expectancy_comparison.png`
  - `charts/confidence_bucket_performance.png`
  - `charts/regime_signal_distribution.png`
  - `charts/bootstrap_confidence_intervals.png`
  - `charts/entry_vs_exit_attribution.png`
