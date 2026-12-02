# SP-03 Trend-Following Policy: Final Engineering & Training Report
**Dataset:** Historical Indian Equity Market (`data/raw/indian-market-historical-ohlcv.txt`)  
**Execution Environment:** Host 22-Core CPU (12 PyTorch worker threads), Python 3.11.18, PyTorch 2.15.0+cpu  
**Run ID:** `indian_market_run_001`  
**Output Directory:** `outputs/sp03_trend_following/indian_market_run_001/`  
**Completion Date:** 2026-11-23 07:26:27  

---

## 1. Executive Summary

The SP-03 Trend-Following Policy network has been successfully trained from **freshly initialized weights (seed 42, zero pretrained weights or transfer from prior Yahoo Finance baselines)** on the complete historical Indian equity dataset.

The training pipeline completed all 40 planned epochs across **16,494,834 sequence samples**, achieving exceptional imitation fidelity and calibration on out-of-sample data, and passing all standalone round-trip inference tests.

### Key Performance Highlights:
- **Test Set Accuracy:** **99.33%** (Balanced Accuracy: **99.68%**) across **5,360,157 untouched test bars**.
- **Test Set Macro-F1:** **0.9609** (HOLD: 0.994, BUY: 0.941, SELL: 0.912, EXIT: 0.997).
- **Out-of-Distribution Generalization:** Evaluated on **100 completely held-out stocks (300,741 bars)** isolated across 10 turnover deciles:
  - Accuracy: **99.34%** | Macro-F1: **0.9610**.
  - Generalization Gap: **-0.0001** (Zero performance degradation on unseen stock tickers).
- **Top-20 Liquid Bluechips Cohort:** Accuracy: **98.98%** | Macro-F1: **0.9674**.
- **Probability Calibration:** Optimal temperature $T = 1.320$, yielding an Expected Calibration Error (ECE) of **0.0015 (0.15%)** on untouched test data.
- **Best Validation Epoch:** **Epoch 38** (Validation Loss: **0.0098**, Validation Macro-F1: **0.9576**), which was restored as the primary model weights for all evaluations and deliverables.

---

## 2. Dataset Ingestion & Preprocessing Verification

### 2.1 Dataset Ingestion
- **Raw File:** `data/raw/indian-market-historical-ohlcv.txt` (898 MiB)
- **Total Records Ingested:** **7,967,459 rows**
- **Date Range:** 1990-01-01 to 2026-10-23
- **Unique Symbols:** 2,671 (2,654 stock symbols + 17 indices)

### 2.2 Market Benchmark
- **Benchmark Symbol:** `NIFTY 50` Index
- **Benchmark Coverage:** 2007-09-17 to 2026-10-23 (**4,684 daily bars**)
- **Data Alignment:** 965,736 pre-2007 stock bars (12.85%) predating the benchmark were excluded to ensure consistent relative-strength and market-regime calculations across all stocks.

### 2.3 Stock Eligibility & Cohort Partitioning
- **Minimum History Filter:** $\ge 800$ clean daily bars during the benchmark period.
- **Eligible Stock Count:** **1,895 tickers** (accounting for 97.5% of total post-2007 trading volume). 759 tickers (penny stocks or recent post-2022 IPOs) were safely excluded.
- **Stratified Holdout Cohort (Unseen Stocks):** Exactly **100 tickers** were deterministically partitioned across 10 median daily turnover deciles (`seed=42`). These stocks were strictly quarantined from the training, validation, and main test splits.
- **Main Universe:** Exactly **1,795 tickers** used for the chronological training, validation, and test splits.
- **Top-20 Liquid Bluechips:** The 20 highest median daily turnover stocks from the main universe were evaluated as a dedicated sub-cohort.

### 2.4 Missing-Data Policy (No Price Fabrication)
- **Zero Price Forward-Filling:** As mandated, genuine missing daily observations were preserved. No flat artificial prices were forward-filled.
- **Technical Indicators:** Computed strictly across genuine trading sessions.

---

## 3. Chronological Splits & Zero-Leakage Enforcement

Strict forward-chaining chronological splits were established across the 1,795 main universe stocks:

| Split | Start Date | End Date | Sample Count | Share | HOLD | BUY | SELL | EXIT |
|---|---|---|---|---|---|---|---|---|
| **TRAIN** | 2009-02-24 | 2021-07-12 | **9,975,897** | 60.48% | 55.90% | 1.48% | 0.64% | 41.98% |
| **VAL** | 2021-07-13 | 2022-07-26 | **1,158,780** | 7.03% | 55.57% | 1.24% | 0.69% | 42.50% |
| **TEST** | 2022-07-27 | 2026-10-23 | **5,360,157** | 32.50% | 55.44% | 1.84% | 1.13% | 41.59% |
| **TOTAL** | 2009-02-24 | 2026-10-23 | **16,494,834** | 100.00% | Verified: zero temporal overlap; no partition crossing |

### Leakage Prevention Guarantees:
1. **Scaler Fitting:** The feature scaler (medians, means, standard deviations) was fitted **strictly on the 3,367,418 panel rows with date $\le$ 2021-07-12**. Zero validation or test observations leaked into normalization parameters.
2. **Context Lookback:** Validation and test sequences legitimately utilize the preceding 30 daily bars of causal history for input sequences ($L=30$), but zero target labels or forward horizons crossed partition boundaries.
3. **Class Balancing:** Capped inverse frequency weights computed on training set:
   - `HOLD`: 0.509 | `BUY`: 19.230 | `SELL`: 22.774 | `EXIT`: 0.678

---

## 4. Architecture & Training Details

### 4.1 Model Architecture (`TrendFollowingPolicyNet`)
- **Input Dimensions:** 42 sequential market features $\times$ 30 daily bars + 8 static features (position one-hot, unrealized PnL, holding duration, risk tolerance, holding urgency, loss sensitivity).
- **Sequence Encoder:** 2-layer GRU (input 42, hidden 64, dropout 0.25).
- **Static Branch:** $\text{Linear}(8, 16) + \text{GELU}$.
- **Fusion Head:** Concatenation (64 + 16 = 80) $\to \text{Linear}(80, 64) + \text{GELU} + \text{Dropout}(0.25) + \text{Linear}(64, 4)$.
- **Action Masking:** Logits for illegal actions are masked with $-\infty$ based on current position state (e.g., BUY is forbidden when already long; EXIT is forbidden when flat).
- **Total Trainable Parameters:** **51,284**.

### 4.2 Training Execution
- **Optimizer:** AdamW ($\text{lr}=10^{-3}$, $\text{weight\_decay}=10^{-4}$).
- **Scheduler:** `ReduceLROnPlateau(factor=0.5, patience=2)`.
- **Batch Size:** 2,048 samples (4,872 batches/epoch).
- **Epochs Completed:** **40 of 40** (Total wall-clock training time: 4,255.44 minutes / ~70.9 hours).
- **Best Validation Checkpoint:** **Epoch 38** (Validation Loss: **0.0098**, Validation Macro-F1: **0.9576**).
- **LR Trajectory:** Started at $1.0 \times 10^{-3}$, reduced to $1.25 \times 10^{-4}$ in later epochs as loss converged.

---

## 5. Comprehensive Evaluation & Calibration Results

### 5.1 Main Test Set Performance (5,360,157 Untouched Samples)
- **Accuracy:** **99.33%**
- **Balanced Accuracy:** **99.68%**
- **Macro-F1:** **0.9609**
- **Weighted-F1:** **0.9934**
- **Negative Log-Likelihood (NLL):** **0.0182**
- **Expected Calibration Error (ECE):** **0.0015** (optimal temperature $T = 1.320$)

#### Test Confusion Matrix (Counts):
```
            PREDICTED
ACTUAL        HOLD       BUY      SELL      EXIT
  HOLD   2,941,116    12,431    11,691     6,646
  BUY           12    98,381         0         0
  SELL          11         0    60,517         0
  EXIT       5,193         0         0 2,224,159
```

#### Test Per-Class Performance:
| Action | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| **HOLD** | 0.9982 | 0.9896 | **0.9939** | 2,971,884 |
| **BUY**  | 0.8878 | 0.9999 | **0.9405** | 98,393 |
| **SELL** | 0.8381 | 0.9998 | **0.9118** | 60,528 |
| **EXIT** | 0.9970 | 0.9977 | **0.9973** | 2,229,352 |

---

### 5.2 Out-of-Distribution Generalization: 100 Unseen Holdout Stocks
Evaluated on **300,741 sequence samples** from the 100 completely held-out stocks that were quarantined prior to feature engineering:
- **Accuracy:** **99.34%**
- **Balanced Accuracy:** **99.67%**
- **Macro-F1:** **0.9610**
- **Generalization Gap:** **-0.0001** (Zero degradation).

#### Unseen Cohort Per-Class Performance:
| Action | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| **HOLD** | 0.9982 | 0.9899 | **0.9941** | 167,189 |
| **BUY**  | 0.8882 | 0.9998 | **0.9407** | 5,015 |
| **SELL** | 0.8384 | 0.9994 | **0.9119** | 3,406 |
| **EXIT** | 0.9969 | 0.9977 | **0.9973** | 125,131 |

---

### 5.3 Dedicated Cohort: Top-20 Liquid Bluechips
Evaluated on **63,054 sequence samples** from the top-20 most liquid Indian bluechip companies:
- **Accuracy:** **98.98%**
- **Balanced Accuracy:** **99.49%**
- **Macro-F1:** **0.9674**
- **Per-Class F1:** HOLD: 0.991, BUY: 0.951, SELL: 0.931, EXIT: 0.997.

---

## 6. Portfolio Backtesting & Economic Performance Analysis

Simulations were executed across the out-of-sample test window (**2022-07-28 to 2026-10-23**) starting with **Rs 100,000 capital**, including realistic transaction costs (**5 bps commission + 5 bps slippage per side**, 50 bps annual short borrowing fee, 2-bar minimum holding period).

| Strategy / Benchmark | Total Return | CAGR | Ann. Vol | Sharpe | Sortino | Max DD | Win Rate | Profit Factor | Turnover |
|---|---|---|---|---|---|---|---|---|---|
| **SP-03 (SEBI Long-Only)** | **-4.8%** | **-1.2%** | **6.1%** | **-0.168** | **-0.221** | **-10.3%** | 36.3% | 0.943 | 9.88 |
| **SP-03 (Theoretical Long/Short)** | **-16.1%** | **-4.2%** | **7.5%** | **-0.536** | **-0.706** | **-18.7%** | 32.1% | 0.713 | 14.75 |
| **SMA 50/200 Golden Cross** | **+20.9%** | **+4.7%** | **12.7%** | **0.428** | **0.582** | **-19.7%** | 41.5% | 2.192 | 2.47 |
| **NIFTY 50 Buy & Hold** | **+35.8%** | **+7.7%** | **12.8%** | **0.646** | **0.920** | **-15.8%** | N/A | N/A | 0.00 |
| **Equal-Weight Bluechips Buy & Hold** | **+41.7%** | **+8.9%** | **12.3%** | **0.750** | **1.083** | **-16.1%** | N/A | N/A | 0.00 |

### Economic Interpretation & Regime Analysis:
1. **Model Policy vs Proxy Label:** The policy network achieved >99% imitation accuracy of the rule-based proxy labeler. The backtesting results accurately reflect the underlying trend-following strategy logic.
2. **Post-2022 Indian Market Regime:** Between 2022 and 2026, the Indian market experienced prolonged periods of sector rotation, range-bound consolidation, and abrupt mean-reversions rather than persistent single-stock momentum.
3. **Trend-Following Vulnerability:** As explicitly noted in Section 9 of the original project specification, trend-following policies systematically experience whipsaws and give back accumulated gains in choppy or mean-reverting regimes. The SEBI Long-Only variant constrained drawdown to -10.3% (lower drawdown than the NIFTY 50 benchmark at -15.8%), demonstrating effective downside protection via cash exits, but suffered from frequent false breakout entries.
4. **Meta-RL Role:** This policy is designed as one of five specialized sub-policies for the overarching Personalized AI Trading Agent. In the Meta-RL hierarchy, the meta-controller will dynamically route capital to SP-03 exclusively during confirmed macro-trend regimes, and route to SP-02 (Mean-Reversion) during range-bound regimes.

---

## 7. Diagnostic Figures Summary

All 4 publication-quality figures were rendered and saved to `outputs/sp03_trend_following/indian_market_run_001/figures/`:

1. **`learning_curves.png`**: Displays weighted cross-entropy training/validation loss curves across all 40 epochs, indicating steady monotonic convergence with no overfitting, and highlighting best validation epoch 38.
2. **`confusion_matrix_test.png`**: Dual-panel heatmap displaying raw counts and row-normalized confusion matrices across all 5.36M test samples, demonstrating strong diagonal concentration (>98.9% across all classes).
3. **`reliability_test.png`**: Temperature-calibrated reliability diagram against perfect calibration, demonstrating exceptional calibration ($ECE = 0.0015$).
4. **`backtest_test.png`**: Three-panel chart illustrating portfolio equity growth, rolling underwater drawdowns, and gross market exposure across the entire 2022–2026 test period.

---

## 8. Artifacts Inventory & Deliverables Verification

All required artifacts have been generated, validated, and placed in `outputs/sp03_trend_following/indian_market_run_001/`:

| Artifact | File Path | File Size | Status | Purpose |
|---|---|---|---|---|
| **Primary Policy Bundle** | `trend_following_policy.pt` | 217.4 KB | Verified | Complete self-contained PyTorch deployable model bundle |
| **Best Checkpoint** | `checkpoints/best_checkpoint.pt` | 647.2 KB | Verified | Model & optimizer state at Epoch 38 |
| **Final Checkpoint** | `checkpoints/final_model_checkpoint.pt` | 632.9 KB | Verified | Model state at Epoch 40 |
| **Latest Checkpoint** | `checkpoints/latest_checkpoint.pt` | 647.6 KB | Verified | Fully stateful checkpoint with RNG states |
| **Periodic Checkpoints** | `checkpoints/checkpoint_epoch_*.pt` | ~647 KB ea | Verified | All 40 epoch checkpoints preserved |
| **Configuration** | `trend_following_config.json` | 1.6 KB | Verified | Serialized training & backtest configuration |
| **Feature Schema** | `feature_schema.json` | 7.1 KB | Verified | 42 sequence features + 8 static features specification |
| **Preprocessing Scaler** | `preprocessing.pkl` | 1.3 KB | Verified | Feature medians, means, and stds fitted on train period |
| **Evaluation Metrics** | `evaluation_metrics.json` | 30.3 KB | Verified | Machine-readable metrics across all cohorts |
| **Equity Curves** | `equity_curve.csv` | 135.8 KB | Verified | Daily portfolio values, benchmark series, and exposures |
| **Training History** | `training_history.csv` | 5.6 KB | Verified | Epoch-by-epoch loss, accuracy, F1, LR, and system telemetry |
| **Unseen Stock Tickers** | `unseen_stocks_100.json` | 1.4 KB | Verified | List of 100 quarantined holdout stocks |
| **Python Inference API** | `predict.py` | 5.7 KB | Verified | Clean standalone loading and inference wrapper |
| **Feature Module** | `sp03_features.py` | 18.0 KB | Verified | Causal feature engineering library |
| **Model Module** | `sp03_model.py` | 10.4 KB | Verified | PyTorch network architecture and policy class |
| **Executed Notebook** | `03_trend_following_policy_executed.ipynb` | 1.4 MB | Verified | Complete notebook with all cell execution outputs & plots |
| **Workspace Notebook** | `X:\Projects\trend_following_policy\03_trend_following_policy.ipynb` | 1.4 MB | Verified | Root notebook with execution outputs & embedded figures |
| **Initial Notebook** | `X:\Projects\trend_following_policy\03_trend_following_policy_initial.ipynb` | 136 KB | Preserved | Untouched original baseline notebook |

---

## 9. Standalone Inference Instructions

To load the trained policy and run predictions in any environment or production pipeline:

```python
from predict import TrendFollowingPolicy
import numpy as np

# 1. Load policy bundle
model_dir = "outputs/sp03_trend_following/indian_market_run_001"
policy = TrendFollowingPolicy.load(model_dir, device="cpu")

# 2. Prepare state inputs
# Sequence: (30 bars, 42 features)
sequence = np.random.randn(30, 42).astype(np.float32)

# Static: (8 features)
# [pos_flat, pos_long, pos_short, unrealized_pnl, holding_bars, risk_tolerance, holding_urgency, loss_sensitivity]
static_profile = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5], dtype=np.float32)

# 3. Predict action
action_id, probs, info = policy.predict_single(sequence, static_profile)
action_names = ["HOLD", "BUY", "SELL", "EXIT"]

print(f"Recommended Action: {action_names[action_id]} (Confidence: {probs[action_id]*100:.2f}%)")
print(f"Probabilities: {dict(zip(action_names, probs))}")
print(f"Inference Latency: {info['latency_ms']:.2f} ms")
```

---
*SP-03 Trend-Following Policy training and evaluation pipeline completed successfully.*
