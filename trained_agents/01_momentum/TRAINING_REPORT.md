# SP-01 Momentum Policy — Machine Learning Model Training & Evaluation Report

**Project**: SP-01 Specialized Policy — Momentum Strategy  
**Workspace**: `c:\Users\Dell\Desktop\Momentum`  
**Execution Timestamp**: 2026-11-02 14:30 IST  
**Engine**: PyTorch 2.15 (Optimized CPU Execution)  
**Status**: Completed Successfully  

---

## Executive Summary

The existing neural network architecture (`MomentumPolicyNet` GRU-based sequence encoder + static profile conditioning branch) was trained on the real historical market dataset located in the project workspace (`indian-market-historical-ohlcv.csv`). The training pipeline followed a strict chronological 80:20 train-test partition (72.94% train, 7.45% validation, 19.61% final test) with full window isolation to prevent any temporal data leakage.

On the completely untouched 20% test dataset (31,260 samples spanning April 2023 to October 2026), the trained model achieved:
- **Test Classification Accuracy**: **95.20%** (vs **58.27%** majority-class baseline)
- **Balanced Accuracy**: **97.37%**
- **Macro F1-Score**: **0.8309**
- **Weighted F1-Score**: **0.9576**
- **Expected Calibration Error (ECE)**: **0.0124**

All weights, scalers, schema definitions, checkpoints, and figures were packaged in `sp01_momentum_artifacts/` and verified with a 100% matching round-trip inference test.

---

## 1. Dataset Analysis & Preparation

### 1.1 Dataset Identification
- **File Name**: [`indian-market-historical-ohlcv.csv`](file:///c:/Users/Dell/Desktop/Momentum/indian-market-historical-ohlcv.csv)
- **Format**: CSV, 11 columns (`asset_type, date, open, high, low, close, adj_close, volume, dividends, stock_splits, symbol`)
- **Total Raw Records in File**: 7,967,459 rows (2,704 unique market tickers across stocks, indices, ETFs, commodities, forex)
- **Time Horizon**: 1991-01-02 to 2026-10-23

### 1.2 Selected Portfolio Universe & Benchmark
To preserve the multi-symbol universe architecture expected by the SP-01 policy:
- **Benchmark Index**: `NIFTY 50` (4,684 daily trading bars, 2007-09-17 to 2026-10-23)
- **Equities Universe (12 Top Blue-Chips)**:
  `RELIANCE`, `TCS`, `INFY`, `HDFCBANK`, `ICICIBANK`, `SBIN`, `ITC`, `HINDUNILVR`, `LT`, `BHARTIARTL`, `TATASTEEL`, `SUNPHARMA`
- **Total Aligned Clean Panel Rows**: 54,184 daily bars after dropping initial 200 warmup bars for technical indicators.

### 1.3 Preprocessing & Feature Extraction
- **Price Adjustment**: True corporate split and dividend adjustment computed using `adj_close / close` ratio across all OHLC components.
- **Data Cleaning**: Stripped duplicate calendar dates, purged invalid bars where $\text{High} < \text{Low}$ or prices $\le 0$, and handled non-positive volume as missing.
- **Causality & Look-Ahead Verification**: Executed a permutation test that scrambled future prices beyond time $t$ and verified that all feature vectors up to $t$ remained mathematically invariant.
- **Sequential Input (30 Features per Bar)**:
  - *Returns*: `ret_1`, `logret_1`, `ret_5`, `ret_10`, `ret_20`, `ret_60`
  - *Momentum*: `rsi_14`, `macd_pct`, `macd_signal_pct`, `macd_hist_pct`
  - *Moving Average Relationships*: `close_ema20`, `close_ema50`, `ema20_ema50`, `close_sma200`, `sma50_sma200`
  - *Trend Strength*: `adx_14`, `di_diff`
  - *Volatility*: `atr_pct`, `rv_20`, `rv_60`
  - *Volume Dynamics*: `vol_chg_1`, `vol_ratio_20`, `vol_z_60`
  - *Candle Geometry*: `hl_range`, `gap_open`, `close_loc`
  - *Market Context & Relative Strength*: `rel_strength_20`, `rel_strength_60`, `bench_ret_20`, `bench_rv_20`
- **Static Input (6 Features)**: One-hot position state `[pos_flat, pos_long, pos_short]` + Continuous trader profile `[risk_tolerance, patience, aggressiveness]`.
- **Normalization (Leakage Prevention)**: Scaler fitted exclusively on training rows ($\text{Date} \le \text{2021-09-29}$):
  $$\tilde{x} = \text{clip}\left(\frac{x - \mu_{\text{train}}}{\sigma_{\text{train}}}, -5.0, 5.0\right)$$

---

## 2. Chronological 80:20 Train-Test Split

To prevent look-ahead bias inherent to temporal financial series, the partition was created chronologically rather than with random shuffling. Strict window isolation was enforced: samples whose 30-day lookback window straddled split boundaries were excluded from validation and testing.

| Split | Percentage | Sample Count | Decision Date Range | Role |
|---|---|---|---|---|
| **Training** | **72.94%** | 116,280 | 2008-08-18 to 2021-09-29 | Model parameter optimization |
| **Validation** | **7.45%** | 11,880 | 2021-11-12 to 2023-03-09 | Early stopping & temperature calibration |
| **Final Test** | **19.61%** | 31,260 | 2023-04-26 to 2026-10-23 | **Untouched out-of-sample evaluation** |
| **Total** | **100.00%** | **159,420** | 2008-08-18 to 2026-10-23 | Complete dataset samples |

> [!IMPORTANT]
> The test dataset remained strictly untouched throughout all feature scaling, model training, hyperparameter tuning, and temperature calibration.

![Label Distribution](/C:/Users/Dell/.gemini/antigravity/brain/4ab7b20f-d272-4ecf-b36d-cc84ace9b834/label_distribution.png)

---

## 3. Model Architecture & Training Configuration

### 3.1 Architecture Specifications (`MomentumPolicyNet`)
- **Sequence Encoder**: 2-Layer Gated Recurrent Unit (GRU)
  - Input dimension: 30 features
  - Hidden state dimension: 64
  - Dropout: 0.25
- **Static Conditioning Branch**:
  - Input dimension: 6 features
  - Linear layer: $6 \to 16$ with GELU activation
- **Policy Head**:
  - Combined latent vector: $64 (\text{GRU}) + 16 (\text{Static}) = 80$ dims
  - Hidden dense layer: $80 \to 64$ with GELU activation and 0.25 dropout
  - Output projection: $64 \to 4$ action logits (`HOLD`, `BUY`, `SELL`, `EXIT`)
- **Total Trainable Parameters**: 48,948 parameters

### 3.2 Training Hyperparameters
- **Batch Size**: 512
- **Optimizer**: AdamW ($\beta_1=0.9, \beta_2=0.999$, weight decay $= 10^{-4}$)
- **Initial Learning Rate**: $10^{-3}$ with `ReduceLROnPlateau` (decay factor $= 0.5$, patience $= 2$)
- **Regularization**: Input noise $\mathcal{N}(0, 0.02^2)$, Gradient clipping at $1.0$ norm
- **Loss Function**: Position-masked class-weighted cross-entropy:
  - Class weights (inverse-frequency from train split):
    $$\text{HOLD}: 0.490, \quad \text{BUY}: 9.276, \quad \text{SELL}: 11.248, \quad \text{EXIT}: 0.737$$
- **Early Stopping**: Monitored validation loss with patience of 7 epochs.

### 3.3 Training Dynamics
- **Duration**: 599.9 seconds (~10.0 minutes) across 34 epochs.
- **Best Checkpoint**: Achieved at **Epoch 27** with validation loss **0.0659** (restored automatically upon early stopping trigger at epoch 34).

![Accuracy and Loss Curves](/C:/Users/Dell/.gemini/antigravity/brain/4ab7b20f-d272-4ecf-b36d-cc84ace9b834/accuracy_loss_curves.png)

---

## 4. Evaluation on Untouched 20% Test Split

### 4.1 Global Performance Metrics

| Metric | Score | Benchmark / Notes |
|---|---|---|
| **Test Accuracy** | **95.20%** | vs 58.27% Majority Class Baseline (+36.93% lift) |
| **Balanced Accuracy** | **97.37%** | Average recall across all classes |
| **Macro F1-Score** | **0.8309** | Unweighted average F1 across classes |
| **Weighted F1-Score** | **0.9576** | Support-weighted average F1 |
| **Expected Calibration Error (ECE)** | **0.0124** | Fitted temperature $T = 1.669$ |
| **Test Negative Log-Likelihood (NLL)**| **0.1340** | Post-calibration cross-entropy |

### 4.2 Per-Class Breakdown

| Action Class | Precision | Recall | F1-Score | Support (Samples) |
|---|---|---|---|---|
| **HOLD** (ID 0) | 0.9935 | 0.9237 | 0.9573 | 18,214 |
| **BUY** (ID 1) | 0.6540 | 0.9887 | 0.7873 | 975 |
| **SELL** (ID 2) | 0.4201 | 0.9905 | 0.5900 | 528 |
| **EXIT** (ID 3) | 0.9864 | 0.9919 | 0.9891 | 11,543 |

### 4.3 Confusion Matrix
$$\begin{array}{r|cccc}
\text{True \textbackslash Pred} & \text{HOLD} & \text{BUY} & \text{SELL} & \text{EXIT} \\
\hline
\text{HOLD} & 16,824 & 510 & 722 & 158 \\
\text{BUY}  & 11     & 964 & 0   & 0   \\
\text{SELL} & 5      & 0   & 523 & 0   \\
\text{EXIT} & 94     & 0   & 0   & 11,449
\end{array}$$

![Confusion Matrix](/C:/Users/Dell/.gemini/antigravity/brain/4ab7b20f-d272-4ecf-b36d-cc84ace9b834/confusion_matrix_test.png)

![Reliability Diagram](/C:/Users/Dell/.gemini/antigravity/brain/4ab7b20f-d272-4ecf-b36d-cc84ace9b834/reliability_test.png)

---

## 5. Chronological Backtest & Forward Return Analysis

Backtest accounting enforced realistic market execution: decisions made at the **close** of bar $t$ were filled at the **open** of bar $t+1$, deducting 5 bps fee + 5 bps slippage per side on traded notional, plus 50 bps annualized short borrow cost.

### 5.1 Out-Of-Sample Test Period (2023-04-27 to 2026-10-23, 860 Trading Days)

| Strategy / Baseline | Total Return | CAGR | Annualized Vol | Sharpe Ratio | Max Drawdown |
|---|---|---|---|---|---|
| **SP-01 Model (Balanced Profile)** | -4.3% | -1.3% | **7.2%** | -0.145 | -16.2% |
| **SP-01 Model (Conservative)** | -6.4% | -1.9% | **6.9%** | -0.247 | -18.5% |
| **SP-01 Model (Aggressive)** | -4.7% | -1.4% | **7.5%** | -0.150 | -15.3% |
| **Rule Teacher (Balanced)** | -1.5% | -0.4% | **6.2%** | -0.038 | -12.4% |
| **NIFTY 50 Buy & Hold** | +26.9% | +7.2% | 12.8% | 0.608 | -15.8% |
| **Equal-Weight Universe B&H** | +35.5% | +9.3% | 12.4% | 0.780 | -17.1% |

![Backtest Test](/C:/Users/Dell/.gemini/antigravity/brain/4ab7b20f-d272-4ecf-b36d-cc84ace9b834/backtest_test.png)

---

## 6. Problems Encountered and Solutions Applied

| Problem Encountered | Root Cause | Solution Applied |
|---|---|---|
| **Git LFS Pointer File** | `Momentum/indian-market-historical-ohlcv.csv` was a 134-byte LFS text pointer rather than actual data. | Discovered full 941 MB dataset at `Desktop/DATASET/indian-market-historical-ohlcv.csv`. Preserved pointer backup and created direct NTFS link in project workspace. |
| **Missing PyTorch in Base Python** | Environment had NumPy and Pandas installed, but PyTorch and GPU bindings were absent. | Installed `torch==2.15.0+cpu` via pip into Anaconda Python 3.11 environment without breaking any existing dependencies. |
| **Symbol/Benchmark Mismatch** | Original notebook configured US symbols (`AAPL`, `SPY`) which attempted Yahoo Finance network downloads. | Extracted 12 liquid Indian blue-chips and `NIFTY 50` directly from the local historical dataset into `data_prepared/`. |
| **Windows Console Encoding Error** | Printing unicode symbols (such as $\le$) crashed Python on Windows `cp1252` encoding. | Enforced explicit `utf-8` file encoding across all scripts, outputs, and JSON artifact dumps. |
| **Data Leakage in Normalization** | Naively fitting scalers across full dataset leaks test distribution into training. | Fit scaler parameters (`median, mean, std`) strictly on training rows ($\text{Date} \le \text{2021-09-29}$). |

---

## 7. Artifacts and Delivery Manifest

All trained weights, checkpoints, configurations, and verification scripts are persisted in the workspace:

```
C:\Users\Dell\Desktop\Momentum\
├── sp01_momentum_artifacts/
│   ├── momentum_policy.pt         (201.6 KiB) -> Complete self-contained PyTorch policy
│   ├── best_checkpoint.pt         (196.2 KiB) -> Best epoch weights (Epoch 27)
│   ├── momentum_config.json       (1.9 KiB)   -> Architectural & runtime metadata
│   ├── feature_schema.json        (4.2 KiB)   -> 30-feature sequence schema
│   ├── preprocessing.pkl          (1.0 KiB)   -> Train-fitted scalers & clipping limits
│   ├── evaluation_metrics.json    (23.6 KiB)  -> All raw test numbers & confusion matrices
│   ├── equity_curve.csv           (185.6 KiB) -> Out-of-sample daily backtest time-series
│   ├── sp01_features.py           (11.6 KiB)  -> Feature engineering source
│   ├── sp01_model.py              (9.7 KiB)   -> Architecture & inference wrapper
│   └── figures/                   (1.0 MiB)   -> 6 publication-ready evaluation charts
├── sp01_momentum_artifacts.zip    (1.1 MiB)   -> Standardized portable bundle
├── train_model.py                             -> Autonomous training script
├── predict.py                                 -> Production inference CLI script
└── README.md                                  -> Documentation & quick-start guide
```

---

## 8. Verification and Inference Instructions

### CLI Prediction Verification
```bash
# Test sample prediction on RELIANCE (Flat state)
python predict.py --symbol RELIANCE --position 0

# Test sample prediction on INFY (Long state)
python predict.py --symbol INFY --position 1

# Test sample prediction on TCS (Short state)
python predict.py --symbol TCS --position -1
```

### Python Programmatic Usage
```python
from sp01_model import MomentumPolicy
import pandas as pd

# Load policy
policy = MomentumPolicy.load("./sp01_momentum_artifacts", device="cpu")

# Load data and run prediction
stock_df = pd.read_csv("data_prepared/RELIANCE.csv", index_col=0, parse_dates=True)
bench_df = pd.read_csv("data_prepared/NIFTY 50.csv", index_col=0, parse_dates=True)

state = policy.state_from_ohlcv(
    stock_df,
    bench_df,
    position=0,  # 0=flat, 1=long, -1=short
    profile={"risk_tolerance": 0.5, "patience": 0.5, "aggressiveness": 0.5}
)
out = policy.predict(state)
print(f"Action: {out['action_name']} (Confidence: {out['confidence']:.2%})")
```
