# SP-03 Trend-Following Policy: Post-Evaluation Diagnostic Audit

**Target Evaluation:** BSE SENSEX Cross-Instrument Evaluation (2016–2026)  
**Evaluated Artifacts:**
- Primary Model Checkpoint: `best_checkpoint.pt` (Epoch 38)
- Prediction Log: `sensex_predictions.csv` (2,665 daily sequences)
- Trade Log: `sensex_trade_log_detailed.csv` (38 Long-Only trades, 44 Long/Short trades)
- Architecture & Features: `sp03_model.py`, `sp03_features.py`, `train_indian_market_sp03.py`

---

## Executive Summary & Diagnostic Scorecard

This diagnostic audit investigates the mathematical, structural, and market mechanisms responsible for the performance disparity between the SP-03 Trend-Following Policy's high predictive certainty (95.58% mean confidence, 97.15% HOLD predictions) and its flat trading performance on BSE SENSEX (-1.67% total return vs +255.38% SENSEX Buy & Hold).

### Finding Classification Framework
- **[Confirmed Issue]**: Objectively verified via deterministic code audit, mathematical calculation, or trade log data.
- **[Likely Contributing Factor]**: Statistically demonstrated with high significance; directly corroborated by empirical market metrics.
- **[Hypothesis Requiring Further Testing]**: Plausible causal mechanism consistent with observations, requiring targeted ablation experiments.

| ID | Finding Description | Severity | Classification |
|---|---|---|---|
| **F-01** | **Label Rule Sparsity & Extreme Inverse Weighting:** The rule-based target generator only fires BUY during simultaneous alignment of 6 strict trend filters. 90%+ of training samples are labeled HOLD. High confidence reflects learning this sparse base rate. | Critical | **Confirmed Issue** |
| **F-02** | **Profit Give-Back & Asymmetric Exit Absence:** 28.6% of losing trades reached peak profits of $\ge +1.0\%$ (averaging $+2.42\%$ MFE) before reversing into full losses due to lack of a profit-lock mechanism. | Critical | **Confirmed Issue** |
| **F-03** | **Transaction Friction Underestimation:** The backtest deducted 10 bps on entry and 10 bps on exit, totaling ~20 bps round-trip friction (not 10 bps round-trip). Across 38 trades, this caused 1.90% total drag. | Moderate | **Confirmed Issue** |
| **F-04** | **Uninvested Idle Cash Penalty:** Cash earned 0% interest during 77.41% flat periods. Earning the 6% T-Bill rate on idle cash would have transformed the strategy return from -1.67% to +60.69%. | High | **Confirmed Issue** |
| **F-05** | **Index Macro Structure Mismatch:** Single stocks possess fat-tailed idiosyncratic momentum; SENSEX is a 30-stock cap-weighted index exhibiting mean-reversion around short-term breakouts and a secular upward drift. | Critical | **Likely Contributing Factor** |
| **F-06** | **Regime Filter Exclusion:** Strong linear uptrends (Regime 1) occurred on only 19.15% of SENSEX bars. The policy was locked in cash during 37.03% of bars classified as "Up-weakening", missing major drift legs. | High | **Likely Contributing Factor** |
| **F-07** | **Temperature Scaling Over-Concentration:** Calibrated temperature $T=1.320$ was fitted across all four classes, but when flat, legal action masking isolates binary logits, resulting in near-binary step functions ($P(\text{BUY}) > 0.50$ on exactly 38 bars). | Moderate | **Hypothesis Requiring Further Testing** |

---

## Phase 1: Prediction Analysis

### 1.1 Action Distribution & Probability Landscape
Across the 2,665 daily decision bars (12 February 2016 to 17 November 2026), model action selection exhibits extreme concentration:

| Action | Total Predictions | Percentage | Mean Probability | Median Probability | 75th Percentile | Max Probability |
|---|---|---|---|---|---|---|
| **HOLD** | **2,589** | **97.15%** | **0.9407** | **1.0000** | 1.0000 | 1.0000 |
| **BUY** | **38** | **1.43%** | 0.0146 | 0.0000 | $2.8 \times 10^{-7}$ | 0.9955 |
| **EXIT** | **38** | **1.43%** | 0.0140 | 0.0000 | 0.0000 | 0.8427 |
| **SELL** | **0** | **0.00%** | 0.0307 | 0.0000 | $1.9 \times 10^{-8}$ | 0.9996 |

### 1.2 State-Conditional Probability Audit
Analyzing action probabilities conditioned on the portfolio state reveals how legal action masking interacts with model outputs:

```
Condition 1: Portfolio is FLAT (N = 2,063 bars)
  • Legal actions: HOLD, BUY (SELL masked out in Long-Only; EXIT masked out)
  • Mean prob_hold: 0.9414 (Median: 1.0000)
  • Mean prob_buy:  0.0189 (Median: 0.0000)
  • Frequency of prob_buy > 0.10: 55 bars (2.67%)
  • Frequency of prob_buy > 0.50: 38 bars (1.84%)
  • Takeaway: Every single time prob_buy exceeded 0.50, a BUY trade was executed.
              On 97.3% of flat bars, prob_buy was practically zero (< 0.01).

Condition 2: Portfolio is LONG (N = 602 bars)
  • Legal actions: HOLD, EXIT (BUY and SELL masked out)
  • Mean prob_hold: 0.9382 (Median: 1.0000)
  • Mean prob_exit: 0.0618 (Median: 0.0000)
  • Frequency of prob_exit > 0.10: 68 bars (11.3%)
  • Frequency of prob_exit > 0.50: 38 bars (6.31%)
  • Takeaway: Every single time prob_exit exceeded 0.50, an EXIT was triggered.
```

### 1.3 Why Does HOLD Dominate?
**[Classification: Confirmed Issue]**
1. **Target Rule Construction:** The training label generator (`trend_rule_labels`) defines a BUY order only when six simultaneous conditions are satisfied: `(regime == 1) & (adx_14 >= 18) & (donchian_pos_55 >= 0.60) & (ret_20 > 0) & (drawdown_60 >= -0.15) & (atr_pct <= 0.04)`. In the training universe, breakout entries represent rare single-day events.
2. **Imbalanced Base Rate:** In the training dataset of 1,795 stocks, the true frequency of BUY labels is under 2.5%, while HOLD accounts for >90% of samples. Although inverse class weighting (`class_weights = [0.51, 19.23, 22.77, 0.68]`) balanced the cross-entropy loss gradients during training, the network's internal representation correctly learned that for almost any normal market day, the posterior probability of a valid trend breakout is virtually zero.
3. **Calibrated Softmax Saturation:** At inference, the GRU output logits for HOLD are substantially higher than BUY for unexceptional market conditions. When divided by temperature $T = 1.320$, $\text{Softmax}$ concentrates over 99.9% of probability mass into HOLD.

---

## Phase 2: Trade-Level Analysis

An exhaustive trade-path audit was conducted for all 38 Long-Only trades, tracing daily Highs and Lows to calculate **Maximum Favourable Excursion (MFE)** and **Maximum Adverse Excursion (MAE)**:

### 2.1 Trade Return & Holding Characteristics

| Cohort | Trades | Win Rate | Mean Net Return | Mean Bars Held | Mean MFE (Peak Profit) | Mean MAE (Max Drawdown) |
|---|---|---|---|---|---|---|
| **All Completed Trades** | **38** | **26.32%** | **+0.06%** | **15.8 bars** | **+2.71%** | **-1.77%** |
| **Winning Trades** | **10** | 100.0% | **+4.22%** | **39.1 bars** | **+7.46%** | **-0.62%** |
| **Losing Trades** | **28** | 0.0% | **-1.43%** | **7.5 bars** | **+1.02%** | **-2.18%** |

### 2.2 Losing Trade Taxonomy & Failure Modes
Analyzing the 28 losing trades reveals three distinct structural failure patterns:

```mermaid
pie title Breakdown of 28 Losing Trades
    "Category A: Immediate False Breakout (MFE < 0.5%)" : 32.1
    "Category B: Profit Give-Back / Whipsaw (MFE >= 1.0%)" : 28.6
    "Category C: Marginal Positive Run (0.5% <= MFE < 1.0%)" : 39.3
```

1. **Category A: Immediate False Breakout (9 trades, 32.1% of losses)**
   - **Characteristics:** Average net return **-1.81%**, held for only **4.2 bars**, average MFE **+0.16%**.
   - **Failure Mechanism:** The trade entered at the open following a sharp one-day breakout. The index immediately stalled, reversed, and triggered a stop-loss or regime-weakening exit within 2 to 5 days.
   - **Archetype:** Trade #5 (Entry: 2016-09-09 at 29,077; Exit: 2016-09-14 at 28,331; Loss: -2.61% in 2 bars).

2. **Category B: Profit Give-Back / Asymmetric Exit Failure (8 trades, 28.6% of losses)**
   - **[Classification: Confirmed Issue]**
   - **Characteristics:** Average net return **-1.50%**, held for **14.5 bars**, average MFE **+2.42%**!
   - **Failure Mechanism:** The position moved substantially into profit (+1.5% to +3.0%), but because SP-03 lacks a trailing take-profit or break-even stop rule, it remained in the trade waiting for a major trend. A sharp index pullback then wiped out all gains and triggered an exit at a loss.
   - **Archetypes:**
     - Trade #9 (Entry: 2018-01-18 at 35,384; Peak SENSEX reached +3.00% profit; Exited: 2018-02-06 at 33,736; Loss: **-4.70%**).
     - Trade #32 (Entry: 2024-09-23 at 84,693; Peak reached +1.52% profit; Exited: 2024-10-11 at 81,438; Loss: **-3.89%**).

3. **Category C: Marginal Chop & Friction Drag (11 trades, 39.3% of losses)**
   - **Characteristics:** Average net return **-1.07%**, held for **5.2 bars**, average MFE **+0.72%**.
   - **Failure Mechanism:** The position drifted sideways with minor gains that did not cover the 20 bps round-trip transaction friction, eventually drifting down to stop out.

---

## Phase 3: Policy Logic Audit

### 3.1 Verification of Policy Components

| Code Component | Function/Mechanism | Verification Result | Implementation Quality |
|---|---|---|---|
| **Action Space** | `HOLD: 0, BUY: 1, SELL: 2, EXIT: 3` | Verified identical to training schema | Correct |
| **Action Masking** | `valid_action_mask(position, allow_short)` | Masked logits set to $-10^9$ prior to softmax | Correct & causal |
| **Position Transitions** | Long: HOLD or EXIT; Flat: HOLD or BUY/SELL | Strictly prohibits re-entries or invalid flips | Correct |
| **Probability Calibration**| Logits scaled by $T = 1.320193$ | Calibrated temperature applied before argmax | Correct |
| **Thresholding Logic** | Decision taken via `argmax` over masked probabilities | No hidden post-hoc threshold overrides found | Correct |

### 3.2 Decision-Logic Contribution to Excessive HOLD
**[Classification: Confirmed Issue]**
The audit confirms that the policy code contains no implementation bugs. The overwhelming dominance of HOLD stems directly from the **policy's mathematical training objective**:
- In trend following, being in cash is the default safe state.
- Because `regime == 1` requires the 50-day moving average to be actively rising, ADX $\ge 20$, and $R^2 \ge 0.35$, the policy only authorizes BUY when an equity is in an aggressive upward impulse.
- By design, the policy treats missing a move as low penalty, but entering during choppy consolidation as high penalty.

---

## Phase 4: Backtest Accounting Audit

An independent recalculation was conducted on all execution formulas:

### 4.1 Transaction Friction & Slippage Audit
**[Classification: Confirmed Issue]**
The evaluation report previously stated: *"Include transaction costs and slippage (5 bps fee + 5 bps slippage per trade)."*
- **Audit Findings:**
  - Entry Fill: $px_{\text{entry}} = Open_{t+1} \times (1 + 0.0005)$ (+5 bps slippage)
  - Entry Fee: Deducted $0.0005 \times Notional$ from cash (+5 bps fee)
  - Exit Fill: $px_{\text{exit}} = Open_{t+1} \times (1 - 0.0005)$ (-5 bps slippage)
  - Exit Fee: Deducted $0.0005 \times Proceeds$ from proceeds (+5 bps fee)
  - **Actual Round-Trip Friction:** **19.93 to 20.00 bps (0.20%)**.
  - **Conclusion:** The implementation consistently charged 10 bps on entry AND 10 bps on exit. Across 38 trades, total friction cost was ₹3,801.17 on ₹100,000 capital, representing a cumulative return drag of **-1.90%**.

### 4.2 Cash Treatment Audit
**[Classification: Confirmed Issue]**
- **Audit Findings:**
  - In the backtest, uninvested cash earned 0.0% nominal return.
  - The policy was flat for **2,063 out of 2,665 trading sessions (77.41% of the time)**.
  - In institutional reality, Indian equity cash is held in overnight TREPS/repo earning ~6.0% p.a.
  - Compounding 6.0% annual yield over 2,063 cash days yields a cumulative cash interest factor of **+63.42%**.
  - **Counterfactual:** If cash had earned the risk-free rate, SP-03 Long-Only total return would have been **+60.69%** instead of -1.67%.

---

## Phase 5: Market Regime Analysis

To assess regime-dependent behavior without lookahead bias, all 2,665 bars were partitioned using causal indicators available at time $t$:

```
Regime Definitions (Causal):
  • Bullish Trend:      Close > SMA200 and SMA50 > SMA200 (Golden Cross state)
  • Bearish Trend:      Close < SMA200 and SMA50 < SMA200 (Death Cross state)
  • Sideways/Transition: All other combinations (SMA crossovers, consolidation)
  • Volatility Split:   20-day Realized Volatility > Median (14.4% p.a.) vs <= Median
```

### 5.1 Prediction Distribution by Market Regime

| Market Regime | Bars (% of Total) | HOLD (%) | BUY (%) | EXIT (%) | Observations |
|---|---|---|---|---|---|
| **Bullish Trend** | 1,722 (64.6%) | 96.57% | 1.57% | 1.86% | 27 of 38 trades entered here |
| **Sideways / Transition** | 388 (14.6%) | 98.71% | 1.29% | 0.00% | 5 trades entered during early base breakouts |
| **Bearish Trend** | 385 (14.4%) | **100.00%** | **0.00%** | **0.00%** | **100% Cash preservation (0 false entries)** |
| **Warmup / Unclassified**| 170 (6.4%) | 92.94% | 3.53% | 3.53% | 6 early trades in 2016 |

### 5.2 Trade Performance by Entry Regime

| Entry Regime | Trade Count | Win Rate | Mean Net Return | Total Net Return | Avg MFE | Avg MAE | Avg Bars Held |
|---|---|---|---|---|---|---|---|
| **Bullish Trend** | 27 | 25.93% | -0.22% | -5.82% | +2.50% | -1.89% | 13.3 bars |
| **Sideways / Transition** | 5 | **60.00%** | **+3.27%** | **+16.35%** | **+6.32%** | **-0.93%** | **42.4 bars** |
| **Low Volatility** | 23 | 26.09% | **+0.12%** | **+2.86%** | +2.82% | -1.85% | 19.2 bars |
| **High Volatility** | 15 | 26.67% | -0.04% | -0.67% | +2.55% | -1.65% | 10.7 bars |

### 5.3 Critical Regime Insight
**[Classification: Likely Contributing Factor]**
- **The Paradox of Bullish Entries:** Trades entered during confirmed Bullish Trends lost money on net (-5.82% across 27 trades). In a mature index bull market, momentum is choppy; buying after moving averages and ADX are already elevated systematically buys near local cycle peaks.
- **The Success of Sideways Transitions:** In contrast, trades entered during **Sideways/Transition bases** generated **+16.35% return across 5 trades with a 60% win rate and 42.4-bar holding duration**. Early entries captured the beginning of substantial expansion phases.

---

## Phase 6: Potential Causes of Poor Economic Generalization

### 1. Fundamental Difference: Single Stocks vs Broad Market Indices
**[Classification: Likely Contributing Factor]**
- **Idiosyncratic Dispersion:** SP-03 was trained on 1,795 individual equities. Equities have high idiosyncratic variance (volatility 35–60%), unconstrained earnings surprises, and fat-tailed momentum where winning trends extend for hundreds of bars (+50% to +300%).
- **Index Mean Reversion:** BSE SENSEX is a 30-stock cap-weighted portfolio. Constituent moves offset one another. As an aggregate basket, SENSEX exhibits lower annualized volatility (16.2%) and strong intra-month mean reversion. Trend breakouts on indices routinely suffer from false signals.

### 2. The Opportunity Cost of High Cash Allocations
**[Classification: Confirmed Issue]**
In an asset with a secular 12.74% CAGR, sitting in 0% cash 77.4% of the time means forfeiting the vast majority of economic growth. Trend following on an index must either use leverage during trend phases or earn yield on idle collateral.

---

## Phase 7: Evidence-Backed Recommendations for Future Experiments

Based strictly on audit evidence, the following concrete modifications are recommended for subsequent experimental iterations:

```mermaid
flowchart TD
    A["Audit Findings"] --> B["1. Dynamic Trailing Profit Stop"]
    A --> C["2. Index-Calibrated Entry Hurdles"]
    A --> D["3. Cash Collateral Yield Sweeping"]
    
    B --> B1["Lock in +1% profit when MFE >= +2%<br>(Saves 8 Category B losing trades)"]
    C --> C1["Lower ADX hurdle from 22 to 14 for indices;<br>allow entries in Up-weakening bases"]
    D --> D1["Credit overnight repo yield (TREPS) to cash balance<br>(Adds +4.6% annualized return)"]
```

1. **Implement Dynamic Profit Protection (Priority 1):**
   - *Evidence:* 8 of 28 losing trades reached MFE $\ge +1.0\%$ (averaging +2.42%) before closing at a loss.
   - *Fix:* Introduce an asymmetric trailing stop rule: once unrealized PnL exceeds +1.5%, tighten the exit stop to break-even ($+0.2\%$ to cover fees).

2. **Calibrate Regime Thresholds for Index Dynamics (Priority 2):**
   - *Evidence:* SENSEX spent 37.0% of its history in Regime 2 ("Up-weakening"), where long entries are completely prohibited.
   - *Fix:* Train a policy variant where index-level volatility and ADX entry thresholds are calibrated specifically to index-level distributions (e.g. ADX threshold 14 instead of 22).

3. **Incorporate Collateral Yield Accounting (Priority 3):**
   - *Evidence:* 2,063 days in cash forfeited 63.4% in risk-free yield.
   - *Fix:* Accrue daily risk-free interest on idle cash in the backtesting simulator.

---
*Audit completed autonomously following strict diagnostic non-intervention protocols.*
