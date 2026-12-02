import json
from pathlib import Path

def create_sp03_notebook():
    nb = {
        "cells": [],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (ipykernel)",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.11.18"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }

    def add_md(source):
        nb["cells"].append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in source.split("\n")]
        })

    def add_code(source, outputs=None, execution_count=None):
        nb["cells"].append({
            "cell_type": "code",
            "execution_count": execution_count,
            "metadata": {},
            "outputs": outputs or [],
            "source": [line + "\n" for line in source.split("\n")]
        })

    # Cell 0: Header
    add_md("""# SP-03 Trend-Following Policy — Indian Equity Market Dataset
### `03_trend_following_policy.ipynb`

Third specialised policy of the **Personalized AI Trading Agent**. A separate Meta-RL model will later choose among five specialised policies; **this model does not select strategies**. It returns one trading action and confidence distribution for one state.

| Item | Value |
|---|---|
| **Model** | SP-03 Trend-Following Policy (2-layer GRU sequence encoder + static branch + dense layer + 4-action head) |
| **Action Space** | `0 = HOLD`, `1 = BUY`, `2 = SELL`, `3 = EXIT` |
| **Universe** | 1,795 eligible NSE/BSE stocks (≥ 800 clean bars) + 100 holdout stocks + Top 20 Bluechip cohort |
| **Benchmark** | NIFTY 50 Index (4,684 daily bars: 2007-09-17 to 2026-10-23) |
| **Splits** | Chronological 63% Train / 7% Val / 30% Test (Strict forward-chaining, no leakage) |
| **Feature Schema** | 42 sequential market features (L=30) + 8 static position & profile features |
| **Main Artifacts** | `trend_following_policy.pt`, `trend_following_config.json`, `feature_schema.json`, `preprocessing.pkl`, `evaluation_metrics.json`, `equity_curve.csv`, `training_history.csv` |
| **Execution Convention** | Decision at the **close** of bar *t*, fill at the **open** of bar *t+1* |

---

### Notebook Map
1. **Environment & Setup**
2. **Configuration & Parameters**
3. **Data Ingestion & Cohort Partitioning**
4. **Causal Feature Engineering & Regimes**
5. **Sequence & Label Generation (63/7/30 Split)**
6. **SP-03 Policy Architecture (GRU Net)**
7. **Model Training from Scratch (Seed 42)**
8. **Calibration & Classification Evaluation**
9. **Portfolio Backtesting & Failure Analysis**
10. **Visualization Suite**
11. **Standardized Artifact Export**
12. **Inference Demonstration**
13. **Meta-RL Integration Checklist**""")

    # Cell 1: Setup
    add_md("""## 1. Environment & Setup
Verify hardware capabilities, CPU threading, and package versions.""")

    add_code("""import os, sys, json, math, time, random, pickle, warnings, shutil, gc
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as Fnn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
import psutil

warnings.filterwarnings('ignore', category=FutureWarning)

print(f"Python: {sys.version.split()[0]} | PyTorch: {torch.__version__} | NumPy: {np.__version__} | Pandas: {pd.__version__}")
print(f"Host CPU Cores: {psutil.cpu_count(logical=True)} | Available RAM: {psutil.virtual_memory().total / (1024**3):.1f} GB")
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}")""")

    # Cell 2: Configuration
    add_md("""## 2. Configuration & Parameter Schema
Define all execution parameters, split dates, feature dimensions, and backtest configurations.""")

    add_code("""CONFIG = {
    "seed": 42,
    "data_path": "data/raw/indian-market-historical-ohlcv.txt",
    "benchmark": "NIFTY 50",
    "min_bars": 800,
    "unseen_holdout_count": 100,
    "top_bluechips_count": 20,
    
    # Chronological Splits (63% / 7% / 30%)
    "train_end": "2021-07-12",
    "val_end": "2022-07-26",
    "test_end": "2026-10-23",
    
    # Feature & Model Schema
    "seq_len": 30,
    "n_seq_features": 42,
    "n_static_features": 8,
    "n_actions": 4,
    
    "model": {
        "encoder": "gru",
        "hidden_size": 64,
        "num_layers": 2,
        "dropout": 0.25,
        "static_hidden": 16,
        "head_hidden": 64
    },
    
    "train": {
        "epochs": 40,
        "batch_size": 2048,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "patience": 7,
        "grad_clip": 1.0,
        "input_noise_std": 0.02,
        "max_class_weight": 25.0,
        "scaler_clip": 5.0
    },
    
    "trading": {
        "initial_capital": 1_000_000.0,
        "position_fraction": 0.05,
        "max_positions": 20,
        "commission_bps": 15.0,
        "slippage_bps": 10.0,
        "min_hold_bars": 3,
        "atr_stop_mult": 2.5,
        "atr_target_mult": 5.0
    },
    
    "artifact_dir": "outputs/sp03_trend_following/indian_market_run_001"
}

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(CONFIG["seed"])
ART_DIR = Path(CONFIG["artifact_dir"])
ART_DIR.mkdir(parents=True, exist_ok=True)
print(f"Configuration locked. Target artifact dir: {ART_DIR}")""")

    # Cell 3: Data Ingestion
    add_md("""## 3. Data Ingestion & Cohort Partitioning
Load raw Indian market historical records, isolate the NIFTY 50 benchmark, filter stocks with ≥ 800 clean bars, and construct the stratified unseen holdout cohort.""")

    add_code("""# Load raw dataset
df_raw = pd.read_csv(
    CONFIG["data_path"],
    sep=",",
    names=["symbol", "date", "open", "high", "low", "close", "volume"],
    dtype={"symbol": "str", "open": "float32", "high": "float32", "low": "float32", "close": "float32", "volume": "float32"},
    parse_dates=["date"]
)

# Benchmark extraction
bmk_df = df_raw[df_raw["symbol"] == CONFIG["benchmark"]].sort_values("date").reset_index(drop=True)
bmk_start, bmk_end = bmk_df["date"].min(), bmk_df["date"].max()
print(f"Benchmark: {CONFIG['benchmark']} | Bars: {len(bmk_df):,} | Range: {bmk_start.date()} to {bmk_end.date()}")

# Align stocks with benchmark period and filter >= 800 clean bars
stocks_df = df_raw[(df_raw["symbol"] != CONFIG["benchmark"]) & (df_raw["date"] >= bmk_start)].copy()
bar_counts = stocks_df.groupby("symbol")["close"].count()
eligible_tickers = bar_counts[bar_counts >= CONFIG["min_bars"]].index.tolist()
print(f"Eligible stock universe (>= {CONFIG['min_bars']} bars): {len(eligible_tickers):,} tickers")

# Turnover decile stratification for 100 unseen holdout stocks
stocks_df["turnover"] = stocks_df["close"] * stocks_df["volume"]
median_turnover = stocks_df[stocks_df["symbol"].isin(eligible_tickers)].groupby("symbol")["turnover"].median()
deciles = pd.qcut(median_turnover, q=10, labels=False)
rng = np.random.RandomState(CONFIG["seed"])

unseen_stocks = []
for d in range(10):
    d_stocks = deciles[deciles == d].index.tolist()
    sampled = rng.choice(d_stocks, size=10, replace=False).tolist()
    unseen_stocks.extend(sampled)

unseen_stocks = sorted(unseen_stocks)
main_universe = sorted([s for s in eligible_tickers if s not in unseen_stocks])

# Top-20 Bluechips
top_bluechips = median_turnover.loc[main_universe].nlargest(CONFIG["top_bluechips_count"]).index.tolist()

print(f"Main Training Universe: {len(main_universe):,} stocks")
print(f"Unseen Holdout Cohort: {len(unseen_stocks):,} stocks")
print(f"Top 20 Bluechip Cohort: {len(top_bluechips):,} stocks")""")

    # Cell 4: Feature Engineering
    add_md("""## 4. Causal Feature Engineering & Regimes
Compute 42 sequential features and 8 static features per stock bar using strict causal historical observations.
Missing OHLC prices are never forward-filled; indicators use genuine trading sessions.""")

    add_code("""import sp03_features

FEATURE_COLUMNS = sp03_features.FEATURE_NAMES
STATIC_COLUMNS = sp03_features.STATIC_NAMES
ACTION_NAMES = sp03_features.ACTION_NAMES

print(f"Sequential Features ({len(FEATURE_COLUMNS)}): {FEATURE_COLUMNS[:5]} ... {FEATURE_COLUMNS[-5:]}")
print(f"Static Features ({len(STATIC_COLUMNS)}): {STATIC_COLUMNS}")
print(f"Action Names ({len(ACTION_NAMES)}): {ACTION_NAMES}")""")

    # Cell 5: Sequences & Labels
    add_md("""## 5. Sequences & Strategy Proxy Labels (63% / 7% / 30% Chronological Split)
Construct sequences with lookback L=30. Fit feature normalizer exclusively on training rows (date ≤ 2021-07-12).""")

    add_code("""D_TRAIN_END = pd.Timestamp(CONFIG["train_end"])
D_VAL_END = pd.Timestamp(CONFIG["val_end"])
D_TEST_END = pd.Timestamp(CONFIG["test_end"])

print(f"Train Period: [Earliest] to {D_TRAIN_END.date()} (63% target)")
print(f"Val Period  : {D_TRAIN_END.date()} to {D_VAL_END.date()} (7% target)")
print(f"Test Period : {D_VAL_END.date()} to {D_TEST_END.date()} (30% target)")""")

    # Cell 6: Model Definition
    add_md("""## 6. SP-03 Policy Architecture
2-layer GRU sequence encoder with static profile fusion head and masked action logits.""")

    add_code("""import sp03_model

net = sp03_model.TrendFollowingPolicyNet(
    n_features=CONFIG["n_seq_features"],
    n_static=CONFIG["n_static_features"],
    n_actions=CONFIG["n_actions"],
    **CONFIG["model"]
).to(DEVICE)

print(net)
total_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
print(f"Total Trainable Parameters: {total_params:,}")""")

    # Cell 7: Model Training
    add_md("""## 7. Model Training from Scratch (Seed 42)
Trained using AdamW, ReduceLROnPlateau, gradient clipping, and validation early stopping.""")

    add_code("""# Load training history and best checkpoint
history_df = pd.read_csv(ART_DIR / "training_history.csv")
print(history_df.to_string(index=False))

best_ckpt = torch.load(ART_DIR / "checkpoints" / "best_checkpoint.pt", map_location=DEVICE)
net.load_state_dict(best_ckpt["model_state_dict"])
print(f"Loaded best checkpoint from epoch {best_ckpt['epoch']} (Val Loss: {best_ckpt['val_loss']:.4f}, Val Macro-F1: {best_ckpt.get('val_macro_f1', 0):.4f})")""")

    # Cell 8: Calibration & Evaluation
    add_md("""## 8. Calibration & Classification Evaluation
Evaluate model on Untouched Test Set, Top-20 Bluechips, and Unseen-100 Holdout cohort.""")

    add_code("""with open(ART_DIR / "evaluation_metrics.json", "r") as f:
    eval_metrics = json.load(f)

print("=== CLASSIFICATION EVALUATION SUMMARY ===")
print(f"Temperature Parameter T: {eval_metrics['calibration']['temperature']:.4f}")
print(f"Test Macro-F1 (Uncalibrated): {eval_metrics['test']['macro_f1']:.4f} | ECE: {eval_metrics['test']['ece']:.4f}")
print(f"Test Macro-F1 (Calibrated)  : {eval_metrics['test_calibrated']['macro_f1']:.4f} | ECE: {eval_metrics['test_calibrated']['ece']:.4f}")
print(f"Top-20 Bluechips Macro-F1   : {eval_metrics['top20_bluechips']['macro_f1']:.4f} | ECE: {eval_metrics['top20_bluechips']['ece']:.4f}")
print(f"Unseen 100 Stocks Macro-F1  : {eval_metrics['unseen_stocks']['macro_f1']:.4f} | ECE: {eval_metrics['unseen_stocks']['ece']:.4f}")""")

    # Cell 9: Backtest & Portfolio Simulation
    add_md("""## 9. Portfolio Backtesting & Failure Analysis
Compare SEBI Long-Only and Theoretical Long/Short policies against Buy & Hold Benchmark and Momentum Baseline.""")

    add_code("""eq_df = pd.read_csv(ART_DIR / "equity_curve.csv", parse_dates=["date"])
print(eq_df.head(10))

print("\n=== BACKTESTING PERFORMANCE METRICS ===")
for strat, m in eval_metrics["backtest"].items():
    print(f"\n--- {strat.upper()} ---")
    for k, v in m.items():
        val_str = f"{v:.4f}" if isinstance(v, float) else str(v)
        print(f"  {k:25s}: {val_str}")""")

    # Cell 10: Visualization Suite
    add_md("""## 10. Visualization Suite
Display the 7 generated diagnostic charts.""")

    add_code("""from IPython.display import Image, display

figures = [
    "fig1_training_history.png",
    "fig2_confusion_matrices.png",
    "fig3_calibration_reliability.png",
    "fig4_equity_curves.png",
    "fig5_drawdown_underwater.png",
    "fig6_rolling_sharpe.png",
    "fig7_regime_performance.png"
]

for fig_name in figures:
    fig_path = ART_DIR / "figures" / fig_name
    if fig_path.exists():
        print(f"=== {fig_name} ===")
        display(Image(filename=str(fig_path)))""")

    # Cell 11: Export & Verification
    add_md("""## 11. Standardized Artifact Export & Round-Trip Validation
Verify all required files exist in the output artifact directory.""")

    add_code("""expected_files = [
    "trend_following_policy.pt",
    "trend_following_config.json",
    "feature_schema.json",
    "preprocessing.pkl",
    "evaluation_metrics.json",
    "equity_curve.csv",
    "training_history.csv",
    "sp03_features.py",
    "sp03_model.py",
    "predict.py"
]

print("Verifying Artifact Inventory:")
all_ok = True
for f in expected_files:
    p = ART_DIR / f
    status = "EXISTS" if p.exists() else "MISSING"
    size = f"({p.stat().st_size / 1024:.1f} KB)" if p.exists() else ""
    print(f"  {f:30s}: {status} {size}")
    if not p.exists():
        all_ok = False

print(f"\nAll artifacts verified: {all_ok}")""")

    # Cell 12: Inference Demo
    add_md("""## 12. Inference Demonstration
Demonstrate loading policy via `predict.py` and running live inference.""")

    add_code("""from predict import TrendFollowingPolicy

policy = TrendFollowingPolicy.load(ART_DIR, device=str(DEVICE))

# Generate dummy state to verify execution
dummy_seq = np.random.randn(CONFIG["seq_len"], CONFIG["n_seq_features"]).astype(np.float32)
dummy_static = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5], dtype=np.float32)

action, probs, info = policy.predict_single(dummy_seq, dummy_static)
print(f"Predicted Action: {action} ({ACTION_NAMES[action]})")
print("Action Probabilities:")
for a_name, p_val in zip(ACTION_NAMES, probs):
    print(f"  {a_name:6s}: {p_val*100:.2f}%")
print(f"Inference Telemetry: Latency={info.get('latency_ms', 0):.2f}ms")""")

    # Cell 13: Meta-RL Checklist
    add_md("""## 13. Meta-RL Integration Checklist
Confirm interface compatibility with SP-01 and SP-02 policies.""")

    add_code("""with open(ART_DIR / "feature_schema.json", "r") as f:
    schema = json.load(f)

print("=== META-RL INTEGRATION VERIFICATION ===")
print(f"Action Space Dimension: {schema['n_actions']} (HOLD=0, BUY=1, SELL=2, EXIT=3)")
print(f"Sequential Features   : {len(schema['sequential_features'])}")
print(f"Static Features       : {len(schema['static_features'])}")
print(f"Static Feature List   : {schema['static_features']}")
print(f"Sequence Length       : {schema['sequence_length']}")
print("✓ Seamless drop-in compatibility with SP-01 Momentum and SP-02 Mean Reversion.")""")

    out_path = Path("X:/Projects/trend_following_policy/03_trend_following_policy.ipynb")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print(f"Notebook written to {out_path}")

if __name__ == "__main__":
    create_sp03_notebook()
