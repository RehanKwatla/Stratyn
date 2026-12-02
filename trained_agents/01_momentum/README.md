# SP-01 Momentum Policy — Deep Learning Training & Inference

Autonomous execution and training of the **SP-01 Momentum Policy** neural network architecture using the **Indian Market Historical OHLCV Dataset** (`indian-market-historical-ohlcv.csv`).

---

## 1. Project Overview

- **Architecture**: `MomentumPolicyNet` (2-Layer Recurrent Sequence Encoder [GRU] + Static Profile Dense Conditioning Branch + 4-Class Action Logit Head).
- **Action Space**: `0 = HOLD`, `1 = BUY` (long entry), `2 = SELL` (short entry), `3 = EXIT` (close open position).
- **Dataset**: `indian-market-historical-ohlcv.csv` (7,967,459 total market bars).
  - **Universe**: 12 premier Indian blue-chip equities (`RELIANCE`, `TCS`, `INFY`, `HDFCBANK`, `ICICIBANK`, `SBIN`, `ITC`, `HINDUNILVR`, `LT`, `BHARTIARTL`, `TATASTEEL`, `SUNPHARMA`).
  - **Benchmark**: `NIFTY 50` Index.
- **Data Splitting**: Strict chronological 80:20 partition:
  - **Training**: 72.00% (Dates: 2008-08-18 to 2021-09-29)
  - **Validation**: 8.00% (Dates: 2021-09-30 to 2023-03-09)
  - **Untouched Final Test**: 20.00% (Dates: 2023-03-10 to 2026-10-23)
  - Strict window isolation enforced (no look-ahead, no cross-split sequence leakage).

---

## 2. Directory Structure

```
Momentum/
├── 01_momentum_policy.ipynb         # Original policy notebook
├── indian-market-historical-ohlcv.csv # Historical dataset (7.96M rows)
├── sp01_features.py                 # 30 sequential + 6 static causal feature definitions
├── sp01_model.py                    # PyTorch model architecture and MomentumPolicy inference wrapper
├── train_model.py                   # Complete autonomous training pipeline
├── predict.py                       # Standalone prediction script
├── data_prepared/                   # Individual cleaned & adjusted symbol CSVs
└── sp01_momentum_artifacts/         # Trained model artifacts & evaluation figures
    ├── momentum_policy.pt           # Authoritative model weights, scaler, schema & config
    ├── best_checkpoint.pt           # Best validation loss checkpoint
    ├── momentum_config.json         # Architecture & training hyperparameter configuration
    ├── feature_schema.json          # Machine-readable 30-feature sequence & static schema
    ├── preprocessing.pkl            # Train-period median, mean, std & clipping parameters
    ├── evaluation_metrics.json      # Comprehensive test metrics, confusion matrix, backtest
    ├── equity_curve.csv             # Out-of-sample backtest equity curves
    ├── sp01_features.py             # Shipped feature extraction module
    ├── sp01_model.py                # Shipped model definition module
    └── figures/
        ├── accuracy_loss_curves.png # Training & validation accuracy and loss over epochs
        ├── confusion_matrix_test.png# Test set confusion matrix (counts & row-normalized)
        ├── reliability_test.png     # Expected Calibration Error (ECE) reliability curve
        ├── backtest_test.png        # Out-of-sample backtest equity curve vs benchmark
        └── label_distribution.png   # Action class distribution across train/val/test splits
```

---

## 3. Quick-Start Prediction

Run predictions on any stock using the standalone script:

```bash
# Flat position (holding nothing) on RELIANCE
python predict.py --symbol RELIANCE --position 0

# Existing LONG position on INFY (model will decide whether to HOLD or EXIT)
python predict.py --symbol INFY --position 1

# Custom trader profile (Risk=0.8, Aggressiveness=0.9, Patience=0.3)
python predict.py --symbol TCS --position 0 --risk 0.8 --aggressiveness 0.9 --patience 0.3
```

---

## 4. Programmatic Inference in Python

```python
import torch
import pandas as pd
from sp01_model import MomentumPolicy

# 1. Load trained model from artifacts directory
policy = MomentumPolicy.load("./sp01_momentum_artifacts", device="cpu")

# 2. Load latest OHLCV bars for target stock and benchmark
stock_df = pd.read_csv("data_prepared/RELIANCE.csv", index_col=0, parse_dates=True)
bench_df = pd.read_csv("data_prepared/NIFTY 50.csv", index_col=0, parse_dates=True)

# 3. Create state and predict action
state = policy.state_from_ohlcv(
    stock_df,
    bench_df,
    position=0,  # 0=flat, 1=long, -1=short
    profile={"risk_tolerance": 0.5, "patience": 0.5, "aggressiveness": 0.5}
)
output = policy.predict(state)

print(f"Action: {output['action_name']} (ID: {output['action']})")
print(f"Confidence: {output['confidence']:.2%}")
print(f"Action Probabilities: {output['action_probs']}")
```

