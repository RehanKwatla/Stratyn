"""Production training script for SP-01 Momentum Policy on Indian Market Historical Dataset.
Adheres strictly to all requirements:
- 80:20 Train-Test split (72% Train, 8% Val, 20% Test)
- Strict chronological splitting (no time-series leakage)
- Unseen test dataset reserved solely for final evaluation
- Real metrics calculation and visualization generation
- Model artifact export and round-trip verification
"""
import os
import sys
import json
import math
import time
import random
import pickle
import warnings
import platform
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless execution
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as Fnn
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    precision_recall_fscore_support, confusion_matrix
)

from sp01_features import (
    ACTION_NAMES, HOLD, BUY, SELL, EXIT, N_ACTIONS, FEATURE_COLUMNS, N_FEATURES, N_STATIC,
    STATIC_FEATURE_NAMES, PROFILE_FEATURES, DEFAULT_PROFILE, OHLCV_COLUMNS,
    build_features, build_feature_schema, encode_static, valid_action_mask, apply_action,
    scale_features
)
from sp01_model import MomentumPolicyNet, MomentumPolicy, mask_logits

warnings.filterwarnings("ignore", category=FutureWarning)

CONFIG = {
    "seed": 42,
    "symbols": [
        "RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK",
        "SBIN", "ITC", "HINDUNILVR", "LT", "BHARTIARTL",
        "TATASTEEL", "SUNPHARMA"
    ],
    "benchmark": "NIFTY 50",
    "start_date": "2007-09-17",
    "end_date": "2026-10-26",          # exclusive
    "min_history_rows": 800,
    "local_csv_dir": "data_prepared",
    "trader_labels_csv": None,
    # Chronological 80:20 split: 72% train, 8% validation, 20% final test
    "train_end": "2021-09-29",
    "val_end": "2023-03-09",
    "seq_len": 30,
    "strict_window_isolation": True,
    "allow_short": True,
    "fee_bps": 5.0,
    "slippage_bps": 5.0,
    "short_borrow_bps_annual": 50.0,
    "risk_free_annual": 0.0,
    "model": {
        "encoder": "gru", "hidden_size": 64, "num_layers": 2, "dropout": 0.25,
        "static_hidden": 16, "head_hidden": 64
    },
    "train": {
        "epochs": 40, "batch_size": 512, "lr": 1e-3, "weight_decay": 1e-4, "patience": 7,
        "grad_clip": 1.0, "input_noise_std": 0.02, "max_class_weight": 10.0, "scaler_clip": 5.0
    },
    "artifact_dir": "./sp01_momentum_artifacts",
}

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(CONFIG["seed"])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ART_DIR = Path(CONFIG["artifact_dir"])
ART_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR = ART_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print(f"SP-01 Momentum Policy Training Pipeline")
print(f"Python: {platform.python_version()} | Torch: {torch.__version__} | NumPy: {np.__version__} | Pandas: {pd.__version__}")
print(f"Device: {DEVICE} | Artifacts: {ART_DIR.resolve()}")
print("=" * 80)

# ----------------------------------------------------------------------------
# 1. Load and clean OHLCV data
# ----------------------------------------------------------------------------
def clean_ohlcv(df: pd.DataFrame, sym: str):
    missing = [c for c in OHLCV_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{sym}: missing columns {missing}")
    stats = {"symbol": sym, "raw_rows": int(len(df))}
    df = df[OHLCV_COLUMNS].apply(pd.to_numeric, errors="coerce")
    idx = pd.to_datetime(df.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    df.index = pd.DatetimeIndex(idx).normalize()
    df.index.name = "Date"
    stats["duplicate_dates_removed"] = int(df.index.duplicated().sum())
    df = df[~df.index.duplicated(keep="last")].sort_index()
    price = ["Open", "High", "Low", "Close"]
    bad = df[price].isna().any(axis=1) | (df[price] <= 0).any(axis=1) | (df["High"] < df["Low"])
    stats["bad_price_rows_dropped"] = int(bad.sum())
    df = df.loc[~bad].copy()
    df.loc[df["Volume"] < 0, "Volume"] = np.nan
    stats["missing_volume_rows"] = int(df["Volume"].isna().sum())
    stats["zero_volume_rows"] = int((df["Volume"] == 0).sum())
    stats["extreme_moves_gt_40pct"] = int((df["Close"].pct_change().abs() > 0.40).sum())
    stats["max_gap_days"] = int(df.index.to_series().diff().dt.days.max()) if len(df) > 1 else 0
    stats["rows"] = int(len(df))
    stats["first_date"] = str(df.index.min().date()) if len(df) else None
    stats["last_date"] = str(df.index.max().date()) if len(df) else None
    return df, stats

def load_symbol(sym: str, start: str, end: str, local_dir: str):
    path = Path(local_dir) / f"{sym}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist")
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return df.loc[start:end], f"local_csv:{path}"

print(f"\n[1/8] Loading and verifying dataset files...")
b_raw, _src = load_symbol(CONFIG["benchmark"], CONFIG["start_date"], CONFIG["end_date"], CONFIG["local_csv_dir"])
bench_df, b_st = clean_ohlcv(b_raw, CONFIG["benchmark"])
print(f"  Benchmark '{CONFIG['benchmark']}': {len(bench_df):,} clean bars ({bench_df.index.min().date()} to {bench_df.index.max().date()})")

raw_data = {}
for sym in CONFIG["symbols"]:
    raw_df, _src = load_symbol(sym, CONFIG["start_date"], CONFIG["end_date"], CONFIG["local_csv_dir"])
    cleaned, st = clean_ohlcv(raw_df, sym)
    if len(cleaned) < CONFIG["min_history_rows"]:
        raise ValueError(f"{sym} has only {len(cleaned)} rows (< min_history_rows={CONFIG['min_history_rows']})")
    raw_data[sym] = cleaned
print(f"  Loaded {len(raw_data)} stock symbols.")

# ----------------------------------------------------------------------------
# 2. Feature engineering & Causality Test
# ----------------------------------------------------------------------------
print(f"\n[2/8] Feature engineering & causality testing...")
def causality_test(sym: str, frac: float = 0.7) -> None:
    ohlcv = raw_data[sym]
    n = int(len(ohlcv) * frac)
    base = build_features(ohlcv, bench_df)[FEATURE_COLUMNS].iloc[:n].to_numpy()
    rng = np.random.default_rng(0)
    pert = ohlcv.copy()
    pert.iloc[n:, :] = pert.iloc[n:, :].to_numpy() * rng.uniform(0.3, 3.0, size=pert.iloc[n:].shape)
    bench_p = bench_df.copy()
    future = bench_p.index > ohlcv.index[n - 1]
    bench_p.loc[future, :] = bench_p.loc[future].to_numpy() * 2.0
    alt = build_features(pert, bench_p)[FEATURE_COLUMNS].iloc[:n].to_numpy()
    assert np.allclose(base, alt, equal_nan=True, rtol=1e-9, atol=1e-12), f"{sym}: features depend on future data!"

for s in list(raw_data)[:2]:
    causality_test(s)
print("  Causality test passed: features at bar t are strictly invariant to future data.")

frames = []
for sym, ohlcv in raw_data.items():
    f = build_features(ohlcv, bench_df)
    firsts = [f[c].first_valid_index() for c in FEATURE_COLUMNS]
    if any(x is None for x in firsts):
        continue
    f = f.loc[max(firsts):].copy()
    f[FEATURE_COLUMNS] = f[FEATURE_COLUMNS].ffill(limit=3)
    f["symbol"] = sym
    f["fwd_open_ret_5"] = f["Open"].shift(-6) / f["Open"].shift(-1) - 1.0
    f = f.reset_index().rename(columns={"Date": "date", "index": "date"})
    frames.append(f)

panel = pd.concat(frames, ignore_index=True).sort_values(["symbol", "date"]).reset_index(drop=True)
panel["row_in_sym"] = panel.groupby("symbol").cumcount()
print(f"  Constructed panel: {panel.shape[0]:,} rows x {panel.shape[1]} cols across {panel['symbol'].nunique()} symbols ({panel['date'].min().date()} to {panel['date'].max().date()})")

# ----------------------------------------------------------------------------
# 3. Chronological 80:20 Dataset Splitting & Label Construction
# ----------------------------------------------------------------------------
print(f"\n[3/8] Chronological dataset splitting (72% Train, 8% Val, 20% Test)...")
D_TRAIN_END = pd.Timestamp(CONFIG["train_end"])
D_VAL_END = pd.Timestamp(CONFIG["val_end"])
SPLIT_BOUNDS = {
    "train": (None, D_TRAIN_END),
    "val": (D_TRAIN_END + pd.Timedelta(days=1), D_VAL_END),
    "test": (D_VAL_END + pd.Timedelta(days=1), None)
}
L = CONFIG["seq_len"]
RAW = {c: panel[c].to_numpy(dtype=float) for c in FEATURE_COLUMNS}
RAW_MAT = panel[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
_WIN_START = panel.groupby("symbol")["date"].shift(L - 1)

def eligible_rows(split: str) -> np.ndarray:
    start, end = SPLIT_BOUNDS[split]
    ok = _WIN_START.notna().to_numpy().copy()
    if start is not None:
        ok &= (panel["date"] >= start).to_numpy()
        if CONFIG["strict_window_isolation"]:
            ok &= (_WIN_START >= start).to_numpy()
    if end is not None:
        ok &= (panel["date"] <= end).to_numpy()
    return np.where(ok)[0]

def momentum_rule_labels(feat: dict, pos: np.ndarray, profile: np.ndarray, allow_short: bool = True) -> np.ndarray:
    risk, pat, agg = profile[:, 0], profile[:, 1], profile[:, 2]
    adx_thr, mom_thr = 25.0 - 10.0 * agg, 0.06 - 0.05 * agg
    vol_thr, atr_cap, exit_tol = 1.0 - 0.2 * agg, 0.02 + 0.04 * risk, 0.01 + 0.04 * pat
    with np.errstate(invalid="ignore"):
        up = (feat["close_ema50"] > 0) & (feat["ema20_ema50"] > 0)
        dn = (feat["close_ema50"] < 0) & (feat["ema20_ema50"] < 0)
        strong = feat["adx_14"] >= adx_thr
        vol_ok = feat["vol_ratio_20"] >= vol_thr
        calm = feat["atr_pct"] <= atr_cap
        long_entry = (up & strong & (feat["di_diff"] > 0) & (feat["ret_20"] > 0) & (feat["ret_60"] > mom_thr)
                      & (feat["rel_strength_60"] > 0) & vol_ok & calm)
        short_entry = (dn & strong & (feat["di_diff"] < 0) & (feat["ret_20"] < 0) & (feat["ret_60"] < -mom_thr)
                       & (feat["rel_strength_60"] < 0) & vol_ok & calm)
        long_exit = (feat["ema20_ema50"] < 0) | (feat["ret_20"] < -exit_tol)
        short_exit = (feat["ema20_ema50"] > 0) | (feat["ret_20"] > exit_tol)
    y = np.zeros(len(pos), dtype=np.int64)
    flat = pos == 0
    y[flat & long_entry] = BUY
    if allow_short:
        y[flat & ~long_entry & short_entry] = SELL
    y[(pos == 1) & long_exit] = EXIT
    y[(pos == -1) & short_exit] = EXIT
    return y

def _finalize(rows, pos, prof, y):
    valid = valid_action_mask(pos, CONFIG["allow_short"])
    assert valid[np.arange(len(y)), y].all(), "label contains an action that is invalid for its position"
    return {"row": np.asarray(rows, dtype=np.int64), "pos": np.asarray(pos, dtype=np.int64),
            "profile": np.asarray(prof, dtype=np.float32), "y": np.asarray(y, dtype=np.int64),
            "valid": valid, "static": encode_static(pos, prof)}

def build_rule_samples(split: str, rng: np.random.Generator) -> dict:
    rows = eligible_rows(split)
    r = np.repeat(rows, 3)
    pos = np.tile(np.array([0, 1, -1]), len(rows))
    prof = rng.uniform(0.0, 1.0, size=(len(r), 3)).astype(np.float32)
    y = momentum_rule_labels({k: v[r] for k, v in RAW.items()}, pos, prof, CONFIG["allow_short"])
    return _finalize(r, pos, prof, y)

rng = np.random.default_rng(CONFIG["seed"])
SAMPLES = {s: build_rule_samples(s, rng) for s in ("train", "val", "test")}
total_samples = sum(len(S["y"]) for S in SAMPLES.values())

print("\nSplit Distribution:")
for s, S in SAMPLES.items():
    r = panel.loc[S["row"], "date"]
    count = len(S["y"])
    pct = (count / total_samples) * 100
    print(f"  {s.upper():5s}: {count:>8,} samples ({pct:5.2f}%) | decision dates: {r.min().date()} to {r.max().date()}")

# Class weights (Train split only)
_cnt = np.bincount(SAMPLES["train"]["y"], minlength=N_ACTIONS).astype(float)
_w = np.where(_cnt > 0, _cnt.sum() / (N_ACTIONS * np.maximum(_cnt, 1)), 0.0)
_w = np.minimum(_w, CONFIG["train"]["max_class_weight"])
CLASS_WEIGHTS = (_w * (_cnt.sum() / (_w * _cnt).sum())).astype(np.float32)
print("  Class weights (Train only):", {n: round(float(w), 3) for n, w in zip(ACTION_NAMES, CLASS_WEIGHTS)})

# Fit scaler on TRAIN rows only to avoid data leakage
_fit = (panel["date"] <= D_TRAIN_END).to_numpy()
_med = np.nanmedian(RAW_MAT[_fit], axis=0)
_imp = np.where(np.isfinite(RAW_MAT[_fit]), RAW_MAT[_fit], _med)
_std = _imp.std(axis=0)
_std = np.where(_std < 1e-8, 1.0, _std)
PREPROCESSING = {
    "feature_columns": list(FEATURE_COLUMNS), "median": _med.astype(np.float32),
    "mean": _imp.mean(axis=0).astype(np.float32), "std": _std.astype(np.float32),
    "clip": float(CONFIG["train"]["scaler_clip"]),
    "fit_rows_end_date": str(D_TRAIN_END.date()), "n_fit_rows": int(_fit.sum())
}
X_SCALED = scale_features(RAW_MAT, PREPROCESSING["median"], PREPROCESSING["mean"], PREPROCESSING["std"], PREPROCESSING["clip"])
print(f"  Scaler fit on {PREPROCESSING['n_fit_rows']:,} training rows <= {PREPROCESSING['fit_rows_end_date']}.")

# ----------------------------------------------------------------------------
# 4. Model Definition & Setup
# ----------------------------------------------------------------------------
print(f"\n[4/8] Initializing model architecture ({CONFIG['model']['encoder'].upper()} Encoder)...")
set_seed(CONFIG["seed"])
MODEL_CFG = {"n_features": N_FEATURES, "n_static": N_STATIC, "n_actions": N_ACTIONS, **CONFIG["model"]}
net = MomentumPolicyNet(**MODEL_CFG).to(DEVICE)
total_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
print(f"  Trainable parameters: {total_params:,}")

# Convert samples to PyTorch tensors
X_ALL = torch.from_numpy(X_SCALED).to(DEVICE)
OFFSETS = torch.arange(-(L - 1), 1, device=DEVICE)
OFFSETS_NP = np.arange(-(L - 1), 1)

def to_torch(S):
    return {
        "row": torch.from_numpy(S["row"]).long().to(DEVICE),
        "static": torch.from_numpy(S["static"]).to(DEVICE),
        "y": torch.from_numpy(S["y"]).long().to(DEVICE),
        "valid": torch.from_numpy(S["valid"]).to(DEVICE)
    }

TS = {k: to_torch(v) for k, v in SAMPLES.items()}

def get_batch(T, idx):
    win = T["row"][idx].unsqueeze(1) + OFFSETS
    return X_ALL[win], T["static"][idx], T["valid"][idx], T["y"][idx]

@torch.no_grad()
def forward_all(model, T, batch_size=4096):
    model.eval()
    out = []
    for i in range(0, len(T["y"]), batch_size):
        idx = torch.arange(i, min(i + batch_size, len(T["y"])), device=DEVICE)
        seq, st, valid, _ = get_batch(T, idx)
        out.append(mask_logits(model(seq, st), valid).cpu())
    return torch.cat(out)

# ----------------------------------------------------------------------------
# 5. Model Training Loop
# ----------------------------------------------------------------------------
print(f"\n[5/8] Training model on 80% training set (epochs={CONFIG['train']['epochs']}, batch_size={CONFIG['train']['batch_size']})...")
tc = CONFIG["train"]
class_w = torch.tensor(CLASS_WEIGHTS, dtype=torch.float32, device=DEVICE)
optimizer = torch.optim.AdamW(net.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=2)
y_val_cpu = TS["val"]["y"].cpu()
y_train_cpu = TS["train"]["y"].cpu()
gen = torch.Generator().manual_seed(CONFIG["seed"])
n_train = len(TS["train"]["y"])

history = []
best_val = float("inf")
best_state = None
bad_epochs = 0
t0 = time.time()

for epoch in range(1, tc["epochs"] + 1):
    epoch_start = time.time()
    net.train()
    perm = torch.randperm(n_train, generator=gen).to(DEVICE)
    total_loss, seen, train_correct = 0.0, 0, 0
    
    for i in range(0, n_train, tc["batch_size"]):
        idx = perm[i:i + tc["batch_size"]]
        seq, st, valid, y = get_batch(TS["train"], idx)
        if tc["input_noise_std"] > 0:
            seq = seq + tc["input_noise_std"] * torch.randn_like(seq)
        logits = mask_logits(net(seq, st), valid)
        loss = Fnn.cross_entropy(logits, y, weight=class_w)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), tc["grad_clip"])
        optimizer.step()
        
        batch_size_cur = len(idx)
        total_loss += loss.item() * batch_size_cur
        seen += batch_size_cur
        train_correct += (logits.argmax(dim=1) == y).sum().item()
        
    train_loss = total_loss / seen
    train_acc = train_correct / seen
    
    # Validation evaluation
    val_logits = forward_all(net, TS["val"])
    val_loss = Fnn.cross_entropy(val_logits, y_val_cpu, weight=class_w.cpu()).item()
    val_pred = val_logits.argmax(1).numpy()
    val_y = y_val_cpu.numpy()
    val_acc = accuracy_score(val_y, val_pred)
    val_macro_f1 = f1_score(val_y, val_pred, average="macro", labels=list(range(N_ACTIONS)), zero_division=0)
    
    scheduler.step(val_loss)
    improved = val_loss < best_val - 1e-5
    if improved:
        best_val = val_loss
        bad_epochs = 0
        best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        # Save intermediate best checkpoint
        torch.save(best_state, ART_DIR / "best_checkpoint.pt")
    else:
        bad_epochs += 1
        
    history.append({
        "epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
        "val_loss": val_loss, "val_acc": val_acc, "val_macro_f1": val_macro_f1,
        "lr": optimizer.param_groups[0]["lr"]
    })
    
    elapsed = time.time() - epoch_start
    star = " *" if improved else ""
    print(f"  Epoch {epoch:2d}/{tc['epochs']:2d} | Train Loss: {train_loss:.4f} Acc: {train_acc:.3f} | "
          f"Val Loss: {val_loss:.4f} Acc: {val_acc:.3f} F1: {val_macro_f1:.3f} | LR: {optimizer.param_groups[0]['lr']:.1e}{star} ({elapsed:.1f}s)")
          
    if bad_epochs >= tc["patience"]:
        print(f"  Early stopping triggered at epoch {epoch} (no validation improvement for {tc['patience']} epochs).")
        break

training_duration = time.time() - t0
net.load_state_dict(best_state)
net.eval()
history_df = pd.DataFrame(history)
BEST_EPOCH = int(history_df.loc[history_df["val_loss"].idxmin(), "epoch"])
print(f"  Best epoch: {BEST_EPOCH} with validation loss: {best_val:.4f} in {training_duration:.1f}s")

# ----------------------------------------------------------------------------
# 6. Temperature Calibration & Evaluation on Untouched 20% Test Split
# ----------------------------------------------------------------------------
print(f"\n[6/8] Temperature calibration & evaluation on untouched 20% test split...")
def fit_temperature(logits: torch.Tensor, y: torch.Tensor) -> float:
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)
    def closure():
        opt.zero_grad()
        loss = Fnn.cross_entropy(logits / torch.exp(log_t), y)
        loss.backward()
        return loss
    opt.step(closure)
    return float(torch.exp(log_t).clamp(0.05, 10.0).item())

def ece_score(conf, correct, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    ece, rows = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
            rows.append({"bin_lo": lo, "bin_hi": hi, "n": int(m.sum()), "confidence": float(conf[m].mean()), "accuracy": float(correct[m].mean())})
    return float(ece), rows

def classification_summary(logits, y, temperature):
    y = np.asarray(y)
    probs = torch.softmax(logits / temperature, dim=1).numpy()
    pred = probs.argmax(1)
    conf = probs.max(1)
    labels = list(range(N_ACTIONS))
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    ece, bins = ece_score(conf, (pred == y).astype(float))
    return {
        "n_samples": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=labels, zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", labels=labels, zero_division=0)),
        "majority_class_baseline_accuracy": float(np.bincount(y, minlength=N_ACTIONS).max() / len(y)),
        "nll": float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)).mean()),
        "ece": ece, "reliability_bins": bins, "temperature": float(temperature),
        "per_class": {ACTION_NAMES[i]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])} for i in labels},
        "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist(),
        "pred": pred
    }

LOGITS = {k: forward_all(net, TS[k]) for k in ("val", "test")}
Y = {k: TS[k]["y"].cpu().numpy() for k in ("val", "test")}
TEMPERATURE = fit_temperature(LOGITS["val"], TS["val"]["y"].cpu())
print(f"  Fitted Temperature (validation only): {TEMPERATURE:.3f}")

CLS = {k: classification_summary(LOGITS[k], Y[k], TEMPERATURE) for k in ("val", "test")}
CLS_UNCAL_TEST = classification_summary(LOGITS["test"], Y["test"], 1.0)

test_eval = CLS["test"]
print("\n" + "=" * 60)
print("FINAL TEST EVALUATION RESULTS (Untouched 20% Test Split):")
print(f"  Test Accuracy:          {test_eval['accuracy'] * 100:.2f}%")
print(f"  Balanced Accuracy:      {test_eval['balanced_accuracy'] * 100:.2f}%")
print(f"  Macro F1-Score:         {test_eval['macro_f1']:.4f}")
print(f"  Weighted F1-Score:      {test_eval['weighted_f1']:.4f}")
print(f"  Majority Class Baseline:{test_eval['majority_class_baseline_accuracy'] * 100:.2f}%")
print(f"  Expected Calib. Error:  {test_eval['ece']:.4f}")
print("\nPer-Class Breakdown:")
df_pc = pd.DataFrame(test_eval["per_class"]).T
print(df_pc.round(4).to_string())
print("\nConfusion Matrix (Rows=True, Cols=Predicted):")
df_cm = pd.DataFrame(test_eval["confusion_matrix"], index=ACTION_NAMES, columns=ACTION_NAMES)
print(df_cm.to_string())
print("=" * 60)

# Instantiate the full MomentumPolicy inference object
policy_config = {
    "model_name": "SP-01 Momentum Policy", "policy_id": "SP-01", "version": "1.0.0", "artifact": "momentum_policy.pt",
    "seq_len": L, "allow_short": CONFIG["allow_short"], "temperature": TEMPERATURE,
    "model": MODEL_CFG, "action_space": {str(i): n for i, n in enumerate(ACTION_NAMES)},
    "label_source": "strategy_derived_proxy",
    "label_note": "Labels are strategy-derived proxy labels from a rule-based momentum strategy, NOT human demonstrations.",
    "confidence_definition": "temperature-calibrated probability of the chosen action after masking invalid actions",
    "execution_convention": "decision at close of bar t, fill at open of bar t+1",
    "data": {
        "symbols": list(raw_data), "benchmark": CONFIG["benchmark"],
        "start_date": CONFIG["start_date"], "end_date": CONFIG["end_date"],
        "train_end": CONFIG["train_end"], "val_end": CONFIG["val_end"],
        "source": "Indian Market Historical OHLCV (adjusted)"
    },
    "training": {
        **CONFIG["train"], "seed": CONFIG["seed"], "best_epoch": BEST_EPOCH,
        "class_weights": CLASS_WEIGHTS.tolist(), "n_train_samples": int(n_train),
        "duration_seconds": float(training_duration)
    },
    "intended_use": "research and paper trading only; not a recommendation to trade real money",
}
policy = MomentumPolicy(net, policy_config, PREPROCESSING, DEVICE)

# ----------------------------------------------------------------------------
# 7. Backtest & Forward Return Analysis
# ----------------------------------------------------------------------------
print(f"\n[7/8] Chronological backtesting & visualizations...")
OPEN_ARR = panel["Open"].to_numpy(dtype=float)
CLOSE_ARR = panel["Close"].to_numpy(dtype=float)
PROFILES = {"balanced": (0.5, 0.5, 0.5), "conservative": (0.2, 0.8, 0.2), "aggressive": (0.8, 0.3, 0.8)}
COST_RATE = (CONFIG["fee_bps"] + CONFIG["slippage_bps"]) / 1e4
BORROW_DAILY = CONFIG["short_borrow_bps_annual"] / 1e4 / 252.0

def prepare_backtest(split: str) -> dict:
    rows = eligible_rows(split)
    sub = panel.loc[rows, ["symbol", "date"]].assign(row=rows)
    piv = sub.pivot(index="date", columns="symbol", values="row").dropna(how="any")
    syms = list(piv.columns)
    rows_mat = piv[syms].to_numpy().astype(np.int64)
    bclose = bench_df["Close"].reindex(piv.index).ffill(limit=3).to_numpy(dtype=float)
    return {"split": split, "dates": piv.index, "symbols": syms, "rows": rows_mat,
            "open": OPEN_ARR[rows_mat], "close": CLOSE_ARR[rows_mat], "bench_close": bclose}

def run_backtest(bt: dict, policy_fn) -> dict:
    T, S = bt["open"].shape
    pos = np.zeros(S, dtype=int)
    rets = np.zeros((T - 1, S))
    posn = np.zeros((T - 1, S), dtype=int)
    turn = np.zeros((T - 1, S))
    n_trades = 0
    for k in range(T - 1):
        action = np.asarray(policy_fn(k, bt["rows"][k], pos)).astype(int)
        valid = valid_action_mask(pos, CONFIG["allow_short"])
        action = np.where(valid[np.arange(S), action], action, HOLD)
        new = apply_action(pos, action)
        gap = bt["open"][k + 1] / bt["close"][k] - 1.0
        intra = bt["close"][k + 1] / bt["open"][k + 1] - 1.0
        traded = np.abs(new - pos)
        rets[k] = pos * gap + new * intra - traded * COST_RATE - (new < 0) * BORROW_DAILY
        posn[k], turn[k] = new, traded
        n_trades += int((traded > 0).sum())
        pos = new
    port = rets.mean(axis=1)
    return {
        "dates": bt["dates"][1:], "ret": port, "equity": np.cumprod(1.0 + port),
        "positions": posn, "turnover": turn.mean(axis=1), "exposure": np.abs(posn).mean(axis=1),
        "n_trades": n_trades, "per_symbol_ret": rets
    }

def perf_metrics(r, turnover=None, exposure=None, n_trades=None) -> dict:
    r = np.asarray(r, dtype=float)
    n = len(r)
    eq = np.cumprod(1.0 + r)
    years = n / 252.0
    sd = r.std(ddof=1) if n > 1 else np.nan
    ex = r - CONFIG["risk_free_annual"] / 252.0
    down = np.minimum(ex, 0.0)
    dd_sd = np.sqrt((down ** 2).mean()) if n else np.nan
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    mdd = float((eq / peak - 1.0).min())
    cagr = float(eq[-1] ** (1 / years) - 1) if years > 0 and eq[-1] > 0 else float("nan")
    out = {
        "n_days": int(n), "total_return": float(eq[-1] - 1.0), "cagr": cagr,
        "ann_vol": float(sd * np.sqrt(252)) if sd == sd else float("nan"),
        "sharpe": float(ex.mean() / sd * np.sqrt(252)) if sd and sd > 0 else float("nan"),
        "sortino": float(ex.mean() / dd_sd * np.sqrt(252)) if dd_sd and dd_sd > 0 else float("nan"),
        "max_drawdown": mdd, "calmar": float(cagr / abs(mdd)) if mdd < 0 and cagr == cagr else float("nan"),
        "avg_daily_turnover": float(np.mean(turnover)) if turnover is not None else 0.0,
        "annualized_turnover": float(np.mean(turnover) * 252.0) if turnover is not None else 0.0,
        "avg_gross_exposure": float(np.mean(exposure)) if exposure is not None else 1.0,
        "n_trades": int(n_trades) if n_trades is not None else 0
    }
    return out

def model_policy_fn(profile):
    prof = np.asarray(profile, dtype=np.float32)
    def fn(k, rows, pos):
        seq = RAW_MAT[rows[:, None] + OFFSETS_NP]
        return policy.predict({"sequence": seq, "position": pos, "profile": prof})["action"]
    return fn

def teacher_policy_fn(profile):
    prof = np.asarray(profile, dtype=np.float32)
    def fn(k, rows, pos):
        return momentum_rule_labels({c: v[rows] for c, v in RAW.items()}, pos, np.tile(prof, (len(rows), 1)), CONFIG["allow_short"])
    return fn

BT, BT_RESULTS, BT_TABLE = {}, {}, {}
for split in ("val", "test"):
    bt = prepare_backtest(split)
    BT[split] = bt
    res = {}
    for pname, prof in PROFILES.items():
        res[f"SP-01 model ({pname})"] = run_backtest(bt, model_policy_fn(prof))
    res["Rule teacher (balanced)"] = run_backtest(bt, teacher_policy_fn(PROFILES["balanced"]))
    dates = res["SP-01 model (balanced)"]["dates"]
    b_ret = bt["bench_close"][1:] / bt["bench_close"][:-1] - 1.0
    ew_ret = (bt["close"][1:] / bt["close"][:-1] - 1.0).mean(axis=1)
    metrics = {name: perf_metrics(r["ret"], r["turnover"], r["exposure"], r["n_trades"]) for name, r in res.items()}
    metrics[f"{CONFIG['benchmark']} buy & hold"] = perf_metrics(b_ret)
    metrics["Equal-weight universe buy & hold"] = perf_metrics(ew_ret)
    BT_RESULTS[split] = {"runs": res, "bench_ret": b_ret, "ew_ret": ew_ret, "dates": dates}
    BT_TABLE[split] = pd.DataFrame(metrics).T
    print(f"\n  [{split.upper()} Backtest]: {dates[0].date()} to {dates[-1].date()} ({len(dates)} days)")
    print(BT_TABLE[split][["total_return", "cagr", "ann_vol", "sharpe", "max_drawdown"]].round(3).to_string())

# Forward return analysis
test_rows = eligible_rows("test")
preds = []
for i in range(0, len(test_rows), 2048):
    r = test_rows[i:i + 2048]
    out = policy.predict({"sequence": RAW_MAT[r[:, None] + OFFSETS_NP], "position": 0, "profile": PROFILES["balanced"]})
    preds.append(out["action"])
preds = np.concatenate(preds)
fwd = panel.loc[test_rows, "fwd_open_ret_5"].to_numpy()
ok = np.isfinite(fwd)
tab = pd.DataFrame({"action": [ACTION_NAMES[a] for a in preds[ok]], "fwd": fwd[ok]})
exec_table = tab.groupby("action")["fwd"].agg(n="count", mean_fwd_5d_return="mean", hit_rate_positive=lambda s: (s > 0).mean())
exec_table.loc["ALL BARS (unconditional)"] = [len(tab), tab["fwd"].mean(), (tab["fwd"] > 0).mean()]
print("\nExecutable 5-day return by predicted action (Test split, flat state):")
print(exec_table.round(4).to_string())

# Generate Publication-Quality Figures
print("\nGenerating evaluation and performance graphs...")

# 1. Loss and Accuracy curves
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
ax[0].plot(history_df["epoch"], history_df["train_loss"], label="Train Loss", lw=2, color="#1f77b4")
ax[0].plot(history_df["epoch"], history_df["val_loss"], label="Validation Loss", lw=2, color="#ff7f0e")
ax[0].axvline(BEST_EPOCH, color="grey", ls="--", lw=1.5, label=f"Best Epoch ({BEST_EPOCH})")
ax[0].set_xlabel("Epoch", fontsize=11)
ax[0].set_ylabel("Weighted Cross-Entropy Loss", fontsize=11)
ax[0].set_title("Training and Validation Loss", fontsize=13, fontweight="bold")
ax[0].grid(True, alpha=0.3)
ax[0].legend(fontsize=10)

ax[1].plot(history_df["epoch"], history_df["train_acc"], label="Train Accuracy", lw=2, color="#2ca02c")
ax[1].plot(history_df["epoch"], history_df["val_acc"], label="Validation Accuracy", lw=2, color="#d62728")
ax[1].plot(history_df["epoch"], history_df["val_macro_f1"], label="Val Macro-F1", lw=2, ls="-.", color="#9467bd")
ax[1].axvline(BEST_EPOCH, color="grey", ls="--", lw=1.5, label=f"Best Epoch ({BEST_EPOCH})")
ax[1].set_xlabel("Epoch", fontsize=11)
ax[1].set_ylabel("Accuracy / Macro-F1", fontsize=11)
ax[1].set_title("Training & Validation Accuracy / Macro-F1", fontsize=13, fontweight="bold")
ax[1].grid(True, alpha=0.3)
ax[1].legend(fontsize=10)
plt.tight_layout()
plt.savefig(FIG_DIR / "accuracy_loss_curves.png", dpi=150)
plt.savefig(FIG_DIR / "loss_curves.png", dpi=150)
plt.close()

# 2. Confusion matrix
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
cm = np.array(CLS["test"]["confusion_matrix"])
cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
for a, mat, title, fmt in ((ax[0], cm, "Test Confusion Matrix (Counts)", "d"),
                           (ax[1], cmn, "Test Confusion Matrix (Row-Normalized)", ".2f")):
    im = a.imshow(mat, cmap="Blues")
    a.set_title(title, fontsize=12, fontweight="bold")
    a.set_xticks(range(N_ACTIONS))
    a.set_yticks(range(N_ACTIONS))
    a.set_xticklabels(ACTION_NAMES)
    a.set_yticklabels(ACTION_NAMES)
    a.set_xlabel("Predicted Action", fontsize=11)
    a.set_ylabel("True Action (Proxy Label)", fontsize=11)
    for i in range(N_ACTIONS):
        for j in range(N_ACTIONS):
            a.text(j, i, format(mat[i, j], fmt), ha="center", va="center",
                   color="white" if mat[i, j] > mat.max() / 2 else "black", fontsize=10)
plt.tight_layout()
plt.savefig(FIG_DIR / "confusion_matrix_test.png", dpi=150)
plt.close()

# 3. Reliability Diagram
fig, ax = plt.subplots(figsize=(6, 5))
bins = pd.DataFrame(CLS["test"]["reliability_bins"])
ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Perfect Calibration")
ax.plot(bins["confidence"], bins["accuracy"], "o-", color="#1f77b4", lw=2, label=f"Test Model (ECE: {CLS['test']['ece']:.4f})")
ax.set_xlabel("Mean Confidence", fontsize=11)
ax.set_ylabel("Empirical Accuracy", fontsize=11)
ax.set_title("Reliability Diagram (Untouched Test Split)", fontsize=13, fontweight="bold")
ax.grid(True, alpha=0.3)
ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig(FIG_DIR / "reliability_test.png", dpi=150)
plt.close()

# 4. Backtest Equity Curves
R = BT_RESULTS["test"]
main = R["runs"]["SP-01 model (balanced)"]
teacher = R["runs"]["Rule teacher (balanced)"]
d = R["dates"]
fig, ax = plt.subplots(3, 1, figsize=(12, 10), sharex=True, gridspec_kw={"height_ratios": [3, 1.5, 1.2]})
ax[0].plot(d, main["equity"], label="SP-01 Momentum Policy (Balanced)", lw=2, color="#1f77b4")
ax[0].plot(d, teacher["equity"], label="Rule Teacher", lw=1.5, alpha=0.8, color="#ff7f0e")
ax[0].plot(d, np.cumprod(1 + R["bench_ret"]), label=f"{CONFIG['benchmark']} Buy & Hold", lw=1.5, color="#2ca02c")
ax[0].plot(d, np.cumprod(1 + R["ew_ret"]), label="Equal-Weight Universe B&H", lw=1.2, ls="--", color="grey")
ax[0].set_ylabel("Growth of ₹1.0", fontsize=11)
ax[0].set_title("Out-Of-Sample Test Backtest (Post-Execution Costs & Slippage)", fontsize=13, fontweight="bold")
ax[0].grid(True, alpha=0.3)
ax[0].legend(fontsize=10)

for name, eq, col in (("SP-01 Model", main["equity"], "#1f77b4"), (CONFIG["benchmark"], np.cumprod(1 + R["bench_ret"]), "#2ca02c")):
    dd = eq / np.maximum.accumulate(eq) - 1
    ax[1].plot(d, dd, label=name, lw=1.5, color=col)
ax[1].set_ylabel("Drawdown", fontsize=11)
ax[1].grid(True, alpha=0.3)
ax[1].legend(fontsize=9)

ax[2].plot(d, main["exposure"], color="#9467bd", lw=1.5)
ax[2].set_ylabel("Gross Exposure", fontsize=11)
ax[2].set_ylim(0, 1.05)
ax[2].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(FIG_DIR / "backtest_test.png", dpi=150)
plt.close()

# 5. Label Distribution
dist = pd.DataFrame({s: np.bincount(S["y"], minlength=N_ACTIONS) for s, S in SAMPLES.items()}, index=ACTION_NAMES)
dist_pct = dist / dist.sum() * 100
fig, ax = plt.subplots(figsize=(8, 4.5))
dist_pct.plot(kind="bar", ax=ax, width=0.7)
ax.set_ylabel("% of Samples in Split", fontsize=11)
ax.set_title("Action Class Distribution Across Splits", fontsize=13, fontweight="bold")
plt.xticks(rotation=0, fontsize=10)
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig(FIG_DIR / "label_distribution.png", dpi=150)
plt.close()

print(f"  All diagnostic plots saved to {FIG_DIR.resolve()}")

# ----------------------------------------------------------------------------
# 8. Save All Standardized Artifacts & Checkpoints
# ----------------------------------------------------------------------------
print(f"\n[8/8] Saving all standardized model artifacts & verifying reloads...")

def to_py(o):
    if isinstance(o, dict): return {str(k): to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [to_py(v) for v in o]
    if isinstance(o, np.ndarray): return to_py(o.tolist())
    if isinstance(o, (np.floating, float)): return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, (np.bool_,)): return bool(o)
    if isinstance(o, (pd.Timestamp,)): return str(o.date())
    return o

# Save policy bundle, config, schema, preprocessing
pt_path = policy.save(ART_DIR)

# Evaluation metrics
def strip_pred(c): return {k: v for k, v in c.items() if k != "pred"}
evaluation = {
    "model": "SP-01 Momentum Policy",
    "dataset": "Indian Market Historical OHLCV",
    "total_samples": int(total_samples),
    "split_distribution": {s: int(len(S["y"])) for s, S in SAMPLES.items()},
    "split_percentages": {s: float(len(S["y"]) / total_samples * 100) for s, S in SAMPLES.items()},
    "classification": {
        "validation": strip_pred(CLS["val"]),
        "test": strip_pred(CLS["test"]),
        "test_uncalibrated": strip_pred(CLS_UNCAL_TEST)
    },
    "backtest": {s: BT_TABLE[s].to_dict(orient="index") for s in ("val", "test")},
    "forward_5d_return_test": exec_table.to_dict(orient="index"),
    "training_history": history_df.to_dict(orient="records"),
    "best_epoch": BEST_EPOCH,
    "training_duration_seconds": float(training_duration)
}
(ART_DIR / "evaluation_metrics.json").write_text(json.dumps(to_py(evaluation), indent=2), encoding="utf-8")

# Equity curves
curves = []
for split in ("val", "test"):
    R_ = BT_RESULTS[split]
    m_ = R_["runs"]["SP-01 model (balanced)"]
    t_ = R_["runs"]["Rule teacher (balanced)"]
    curves.append(pd.DataFrame({
        "date": R_["dates"], "split": split, "strategy_return": m_["ret"], "strategy_equity": m_["equity"],
        "benchmark_return": R_["bench_ret"], "benchmark_equity": np.cumprod(1 + R_["bench_ret"]),
        "equal_weight_bh_equity": np.cumprod(1 + R_["ew_ret"]), "rule_teacher_equity": t_["equity"],
        "gross_exposure": m_["exposure"], "turnover": m_["turnover"]
    }))
pd.concat(curves, ignore_index=True).to_csv(ART_DIR / "equity_curve.csv", index=False)

# Copy code modules
for fname in ("sp01_features.py", "sp01_model.py"):
    shutil.copy(fname, ART_DIR / fname)

# Round-trip verification: Reload from disk and compare predictions
reloaded = MomentumPolicy.load(ART_DIR, DEVICE)
_r = test_rows[:256]
_state = {"sequence": RAW_MAT[_r[:, None] + OFFSETS_NP], "position": 0, "profile": PROFILES["balanced"]}
_a, _b = policy.predict(_state), reloaded.predict(_state)
assert np.allclose(_a["action_probs"], _b["action_probs"], atol=1e-5), "Reload verification failed: action probabilities mismatch!"
assert (_a["action"] == _b["action"]).all(), "Reload verification failed: action IDs mismatch!"
print("  Round-trip verification PASSED: Reloaded model produces identical predictions!")

# Zip archive
shutil.make_archive(str(ART_DIR), "zip", ART_DIR)

print("\n" + "=" * 80)
print("TRAINING PIPELINE SUCCESSFULLY COMPLETED!")
print(f"Artifact directory: {ART_DIR.resolve()}")
for f in ART_DIR.glob("*.*"):
    print(f"  - {f.name:25s} ({f.stat().st_size / 1024:.1f} KiB)")
print("=" * 80)

