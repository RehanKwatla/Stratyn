# SP-03: Trend-Following Policy for Indian Financial Markets

A research-grade deep recurrent trend-following policy trained on historical Indian equity markets (1,795 stocks, 2016–2026) and comprehensively evaluated across seven rigorous experimental phases.

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Architecture Overview

The **SP-03 Trend-Following Policy** maps sequential multi-scale market features and account state vectors into discrete trading decisions:

```mermaid
flowchart TD
    subgraph MarketInput["Market Sequential Features (30 bars x 42 features)"]
        Ret["Multi-Horizon Returns (1, 5, 10, 20, 60 bars)"]
        Osc["Momentum Oscillators (RSI-14, MACD, MACD Signal & Hist)"]
        MA["Moving Average Crosses (EMA20/50, SMA200, Closes)"]
        Vol["Volatility & Trend (Wilder's ATR, Realized Vol, ADX, DI)"]
        Volume["Volume Dynamics (Volume Ratio, Volume Z-Score)"]
        Context["Market & Benchmark Context (Relative Strength vs NIFTY 50)"]
    end

    subgraph StaticInput["Account State (8 static features)"]
        Pos["Position State (One-Hot: Flat, Long, Short)"]
        Profile["Trader Profile (Risk Tolerance, Patience, Aggressiveness)"]
        PnL["Unrealized PnL & Holding Duration"]
    end

    MarketInput --> GRU["2-Layer GRU Encoder (Hidden Size: 64, Dropout: 0.25)"]
    StaticInput --> StaticMLP["Static Dense Layer (Linear 8 -> 16 + GELU)"]
    
    GRU --> Concat["Concatenation Layer (80 dims)"]
    StaticMLP --> Concat
    
    Concat --> Head["Action Head (Dense 80 -> 64 -> 4 Actions + GELU/Dropout)"]
    Head --> Actions["Action Logits: HOLD (0), BUY (1), SELL (2), EXIT (3)"]
```

---

## Project Structure

```
trend_following_policy/
├── sp03_model.py                     # PyTorch GRU architecture & TrendFollowingPolicy wrapper
├── sp03_features.py                    # Causal feature engineering (42 seq + 8 static dims)
├── train_indian_market_sp03.py        # Complete 40-epoch training pipeline (1,795 stocks)
├── predict.py                         # Single-file inference & prediction CLI
├── run_dynamic_protection_ablation.py # Phase 4 controlled exit ablation
├── run_bluechips_ablation.py          # Phase 4 multi-asset equities ablation
├── run_volatility_adaptive_experiments.py # Phase 5 ATR risk management simulations
├── run_phase6_verification.py         # Phase 6 independent reproduction & bootstrap audit
├── run_phase7_predictive_validation.py # Phase 7 predictive edge isolation engine
├── 03_trend_following_policy.ipynb    # Executed end-to-end reproducible research notebook
├── outputs/
│   └── sp03_trend_following/
│       ├── indian_market_run_001/     # Checkpoints, scalers, schema, and training logs
│       │   ├── checkpoints/           # best_checkpoint.pt (Epoch 38), checkpoint_epoch_35.pt
│       │   ├── trend_following_policy.pt # Complete deployment policy bundle
│       │   ├── preprocessing.pkl      # RobustScaler artifact
│       │   ├── feature_schema.json    # Exact feature definitions and sequence orders
│       │   └── training_history.csv   # 40-epoch training metrics
│       ├── sensex_evaluation/         # Phase 3 cross-instrument BSE SENSEX results
│       ├── controlled_ablation/       # Phase 4 exit ablation and bluechips analysis
│       ├── volatility_adaptive_risk/  # Phase 5 volatility-adaptive overlays & cash audit
│       ├── independent_verification/  # Phase 6 reproduction & bootstrap verification
│       └── phase7_predictive_validation/ # Phase 7 predictive edge validation & charts
└── README.md
```

---

## Experimental Phases Summary

The project was evaluated through seven strictly reproducible experimental phases:

### Phase 1–2: Training on Indian Equities
- **Universe**: 1,795 eligible NSE/BSE stocks with a 100-stock unseen holdout cohort.
- **Dataset**: Historical daily OHLCV from local Indian market feeds (2016–2026).
- **Split**: 63% Chronological Train, 7% Validation, 30% Test.
- **Outcome**: 40 epochs completed. **Epoch 38** selected as Primary Checkpoint (Best Validation Loss); **Epoch 35** preserved as Secondary Checkpoint (Best Macro-F1).

### Phase 3: Out-of-Instrument Testing (BSE SENSEX 2016–2026)
- Evaluated on 10.88 years of daily BSE SENSEX data.
- **Result**: Baseline standalone return was **-1.67%** (Max Drawdown: -14.15%) with 38 trades.
- Model predicted `HOLD` 97.15% of the time, demonstrating strong conservatism but severe profit give-back on trades held until model `EXIT`.

### Phase 4: Controlled Exit Ablation & Cross-Universe Evaluation
- Discovered that single equities possess **2.5× to 4.0× higher idiosyncratic noise** than market indices.
- While a fixed +1.5% break-even stop improved the index, on equities it caused catastrophic trade churn (trades surged from 208 to 503, loss of -41.64%).

### Phase 5: Volatility-Adaptive Risk Management
- Scaled stops dynamically using **Wilder's ATR(14)**.
- **SENSEX**: Config C1 (1.5× ATR Initial Stop) flipped standalone return from **-1.67% to +6.62%** (Profit Factor 1.242). With 6% cash sweeping, total return reached **+76.23%**.
- **Top-20 Equities**: Config D3 (2.5× ATR Trailing Stop) reduced equity drawdowns from -10.97% to **-9.02%**, lifting return from -6.77% to **-3.87%** (with cash sweeping: **+8.47%**).
- **Accounting Audit**: Resolved the negative Sharpe ratio puzzle on cash-swept portfolios (explained by the 6.0% hurdle rate excess return convention).

### Phase 6: Independent Backtest Verification
- 100% exact numerical reproduction across all target configurations with verified SHA-256 hashes.
- 10,000-iteration bootstrap hypothesis testing confirmed that initial ATR protection shifts the probability of positive expectancy on SENSEX from 48.15% to 64.60%.

### Phase 7: Predictive Edge & Out-of-Sample Validation
- **Central Question**: *Does SP-03 identify positive price movements better than random chance or simple momentum?*
- **Final Verdict: CATEGORY C (No Demonstrated Predictive Edge)**.
- Forward return analysis across 1, 5, 10, 20, and 40 sessions revealed that SP-03 BUY signals deliver **lower returns than random calendar entry dates** (ranking in the 24th–38th percentile of random chance).
- Performance attribution proved that the Phase 5 backtest gains were **100% generated by the mechanical ATR stop-loss truncation** (+8.29% loss mitigation), while raw model entry contributed essentially zero (+0.34%).

---

## Key Model Checkpoints & Policy Bundle

| Checkpoint | Path | Size | Description |
|---|---|---|---|
| **Primary Model (Epoch 38)** | `outputs/sp03_trend_following/indian_market_run_001/checkpoints/best_checkpoint.pt` | 632 KB | Best Validation Loss checkpoint |
| **Secondary Model (Epoch 35)** | `outputs/sp03_trend_following/indian_market_run_001/checkpoints/checkpoint_epoch_35.pt` | 632 KB | Best Validation Macro-F1 checkpoint |
| **Policy Deployment Bundle** | `outputs/sp03_trend_following/indian_market_run_001/trend_following_policy.pt` | 212 KB | Standalone TorchScript/inference model |
| **Preprocessing Scaler** | `outputs/sp03_trend_following/indian_market_run_001/preprocessing.pkl` | 1.3 KB | Fitted scikit-learn RobustScaler |
| **Feature Schema** | `outputs/sp03_trend_following/indian_market_run_001/feature_schema.json` | 7.1 KB | JSON schema defining input vectors |

---

## Quickstart

### Inference
```python
from sp03_model import TrendFollowingPolicy

# Load the trained policy
policy = TrendFollowingPolicy.load("outputs/sp03_trend_following/indian_market_run_001", device="cpu")

# Predict action for a market state dictionary
# state = {'sequence': np.ndarray (30, 42), 'position': int, 'profile': [0.5, 0.5, 0.5], ...}
result = policy.predict(state)
print("Action:", result["action_name"])
print("Probabilities:", result["action_probs"])
```

### Reproducing Experiments
```bash
# Run Phase 5 Volatility-Adaptive Risk Simulations
python run_volatility_adaptive_experiments.py

# Run Phase 6 Independent Verification and Bootstrap Audit
python run_phase6_verification.py

# Run Phase 7 Predictive Edge and Benchmark Validation
python run_phase7_predictive_validation.py
```

---

## License

This repository is licensed under the MIT License.
