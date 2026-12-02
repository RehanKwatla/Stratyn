"""Execute SP-03 Trend-Following Policy training, evaluation, backtest, and artifact generation end-to-end.

Preserves all original architecture, feature engineering, and evaluation logic.
Monitors hardware utilization, saves periodic checkpoints, evaluates on untouched test data,
and produces all deliverables in outputs/sp03_trend_following/.
"""
from __future__ import annotations

import copy
import importlib
import json
import math
import os
import pickle
import platform
import random
import shutil
import sys
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    precision_recall_fscore_support,
)
import torch
import torch.nn.functional as Fnn
import yfinance as yf

# Suppress expected future warnings
warnings.filterwarnings("ignore", category=FutureWarning)

# Ensure local imports work
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sp03_features import (
    ACTION_NAMES, BASE_FEATURE_COLUMNS, DEFAULT_PROFILE, EXTRA_FEATURE_COLUMNS,
    FEATURE_COLUMNS, HOLD, BUY, SELL, EXIT, N_ACTIONS, N_BASE_FEATURES, N_FEATURES,
    N_STATIC, PROFILE_FEATURES, REGIME_NAMES, STATIC_FEATURE_NAMES, apply_action,
    build_feature_schema, build_features, classify_regime, encode_static,
    scale_features, valid_action_mask,
)
from sp03_model import (
    TrendFollowingPolicy, TrendFollowingPolicyNet, mask_logits,
)

# ----------------------------------------------------------------------------
# 1. Error logging setup
# ----------------------------------------------------------------------------
ERROR_LOG_PATH = Path("outputs/sp03_trend_following/error_log.txt")
ERROR_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)


def log_event(msg: str, is_error: bool = False):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    prefix = "[ERROR] " if is_error else "[INFO]  "
    line = f"{timestamp} {prefix}{msg}\n"
    with open(ERROR_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line)
    if is_error:
        print(f"!!! {msg}")
    else:
        print(msg)


# Clear previous error log for fresh run
with open(ERROR_LOG_PATH, "w", encoding="utf-8") as f:
    f.write(f"=== SP-03 Pipeline Execution Log - Started at {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")

# ----------------------------------------------------------------------------
# 2. Configuration (Preserving all original parameters)
# ----------------------------------------------------------------------------
CONFIG = {
    "seed": 42,
    # ---- data ------------------------------------------------------------
    "symbols": ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "JPM", "XOM", "CVX", "JNJ", "PG", "KO", "PEP", "WMT", "V", "HD"],
    "benchmark": "SPY",
    "start_date": "2010-01-01",
    "end_date": "2025-12-31",          # exclusive
    "min_history_rows": 800,           # symbols with fewer clean daily bars are skipped
    "local_csv_dir": None,
    "trader_labels_csv": None,
    # ---- chronological split (target: 72% train, 8% val, 20% test) -------
    "train_end": "2021-10-15",
    "val_end": "2022-12-31",
    # ---- sequence / policy -----------------------------------------------
    "seq_len": 30,
    "strict_window_isolation": True,
    "allow_short": True,
    # ---- regimes and labels ----------------------------------------------
    "regime": {"adx_side": 18.0, "er_side": 0.25, "adx_trend": 20.0, "r2_trend": 0.45},
    "min_hold_bars": 2,
    "hold_sample_max": 60,
    "eval_horizon": 20,
    # ---- backtest --------------------------------------------------------
    "initial_capital": 100000.0,
    "position_fraction": 0.10,
    "max_position_size": 0.20,
    "max_gross_exposure": 1.0,
    "min_trade_fraction": 0.005,
    "fee_bps": 5.0,
    "slippage_bps": 5.0,
    "short_borrow_bps_annual": 50.0,
    "risk_free_annual": 0.0,
    # ---- model / training -----------------------------------------------
    "model": {
        "encoder": "gru", "hidden_size": 64, "num_layers": 2, "dropout": 0.25,
        "static_hidden": 16, "head_hidden": 64
    },
    "train": {
        "epochs": 40, "batch_size": 512, "lr": 1e-3, "weight_decay": 1e-4, "patience": 7,
        "grad_clip": 1.0, "input_noise_std": 0.02, "max_class_weight": 20.0, "scaler_clip": 5.0
    },
    "artifact_dir": "outputs/sp03_trend_following",
}

assert pd.Timestamp(CONFIG["start_date"]) < pd.Timestamp(CONFIG["train_end"]) < pd.Timestamp(CONFIG["val_end"]) < pd.Timestamp(CONFIG["end_date"]), \
    "dates must satisfy start < train_end < val_end < end"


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
CKPT_DIR = ART_DIR / "checkpoints"
FIG_DIR = ART_DIR / "figures"
ART_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

log_event(f"Environment: Python {platform.python_version()} | torch {torch.__version__} | numpy {np.__version__} | pandas {pd.__version__}")
log_event(f"Device: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else " (CPU execution)"))
log_event(f"Artifact directory: {ART_DIR.resolve()}")

# ----------------------------------------------------------------------------
# 3. Data download & cleaning
# ----------------------------------------------------------------------------
OHLCV = ["Open", "High", "Low", "Close", "Volume"]


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    return df


def download_symbol(sym: str, start: str, end: str, retries: int = 3, local_dir=None):
    last_err = "unknown error"
    for attempt in range(1, retries + 1):
        try:
            df = yf.download(sym, start=start, end=end, interval="1d", auto_adjust=True, progress=False, threads=False)
            df = _flatten_columns(df) if df is not None else None
            if df is not None and len(df) > 0:
                return df, "yfinance"
            last_err = "empty result"
        except Exception as exc:
            last_err = repr(exc)
        time.sleep(1.5 * attempt)
    if local_dir:
        path = Path(local_dir) / f"{sym}.csv"
        if path.exists():
            df = pd.read_csv(path, index_col=0, parse_dates=True)
            return df.loc[start:end], f"local_csv:{path}"
    raise RuntimeError(f"{sym}: download failed after {retries} attempts ({last_err})")


def clean_ohlcv(df: pd.DataFrame, sym: str):
    missing = [c for c in OHLCV if c not in df.columns]
    if missing:
        raise ValueError(f"{sym}: missing columns {missing}")
    stats = {"symbol": sym, "raw_rows": int(len(df))}
    df = df[OHLCV].apply(pd.to_numeric, errors="coerce")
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


log_event("Starting data download for benchmark and 16 target symbols...")
download_log, raw_data = [], {}

# Download benchmark
try:
    _b, _src = download_symbol(CONFIG["benchmark"], CONFIG["start_date"], CONFIG["end_date"], local_dir=CONFIG["local_csv_dir"])
    bench_df, _st = clean_ohlcv(_b, CONFIG["benchmark"])
    _st.update(source=_src, status="ok")
    download_log.append(_st)
    log_event(f"Benchmark {CONFIG['benchmark']} obtained: {len(bench_df)} clean daily bars.")
except Exception as exc:
    log_event(f"Benchmark {CONFIG['benchmark']} failed: {exc}", is_error=True)
    raise RuntimeError(f"Benchmark {CONFIG['benchmark']} could not be obtained: {exc}") from exc

# Download symbols
for sym in CONFIG["symbols"]:
    try:
        _raw, _src = download_symbol(sym, CONFIG["start_date"], CONFIG["end_date"], local_dir=CONFIG["local_csv_dir"])
        _df, _st = clean_ohlcv(_raw, sym)
        if len(_df) < CONFIG["min_history_rows"]:
            raise ValueError(f"only {len(_df)} clean rows (< min_history_rows={CONFIG['min_history_rows']})")
        _st.update(source=_src, status="ok")
        raw_data[sym] = _df
        log_event(f"  {sym}: {len(_df)} clean daily bars ({_st['first_date']} to {_st['last_date']})")
    except Exception as exc:
        _st = {"symbol": sym, "status": f"SKIPPED: {exc}"}
        log_event(f"  WARNING: {sym} skipped -> {exc}", is_error=True)
    download_log.append(_st)

if len(raw_data) < 3:
    raise RuntimeError(f"Only {len(raw_data)} symbols downloaded successfully; need at least 3.")

log_event(f"Successfully prepared universe with {len(raw_data)} symbols: {list(raw_data.keys())}")

# ----------------------------------------------------------------------------
# 4. Feature engineering and causality verification
# ----------------------------------------------------------------------------
log_event("Running causality verification test...")
H = CONFIG["eval_horizon"]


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


for _s in list(raw_data)[:2]:
    causality_test(_s)
log_event("✓ Causality test passed: features at bar t are mathematically invariant to future mutations.")

# Build panel
frames, feature_report = [], []
for sym, ohlcv in raw_data.items():
    f = build_features(ohlcv, bench_df)
    firsts = [f[c].first_valid_index() for c in FEATURE_COLUMNS]
    if any(x is None for x in firsts):
        log_event(f"WARNING: {sym} skipped due to insufficient history for longest look-back", is_error=True)
        continue
    f = f.loc[max(firsts):].copy()
    nan_before = int(f[FEATURE_COLUMNS].isna().sum().sum())
    f[FEATURE_COLUMNS] = f[FEATURE_COLUMNS].ffill(limit=3)
    nan_after = int(f[FEATURE_COLUMNS].isna().sum().sum())
    f["symbol"] = sym
    f["fwd_ret_h"] = f["Open"].shift(-(H + 1)) / f["Open"].shift(-1) - 1.0
    f = f.reset_index().rename(columns={"Date": "date", "index": "date"})
    feature_report.append({
        "symbol": sym, "rows_after_warmup": len(f), "first_date": str(f["date"].min().date()),
        "nan_cells_before_ffill": nan_before, "nan_cells_after_ffill": nan_after
    })
    frames.append(f)

panel = pd.concat(frames, ignore_index=True).sort_values(["symbol", "date"]).reset_index(drop=True)
panel["row_in_sym"] = panel.groupby("symbol").cumcount()
panel["regime"] = classify_regime(panel, CONFIG["regime"])

log_event(f"Panel constructed: {panel.shape[0]:,} rows x {panel.shape[1]} columns, across {panel['symbol'].nunique()} symbols.")
_rg = panel[panel["regime"] >= 0]["regime"].map(dict(enumerate(REGIME_NAMES))).value_counts(normalize=True).round(3)
log_event(f"Overall regime distribution: {_rg.to_dict()}")

# ----------------------------------------------------------------------------
# 5. Dataset splitting and label generation
# ----------------------------------------------------------------------------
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
OPEN_ARR = panel["Open"].to_numpy(dtype=float)
CLOSE_ARR = panel["Close"].to_numpy(dtype=float)
FWD = panel["fwd_ret_h"].to_numpy(dtype=float)
REGIME = panel["regime"].to_numpy(dtype=np.int64)
ROW_IN_SYM = panel["row_in_sym"].to_numpy()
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


def tf_params(profile: np.ndarray) -> dict:
    risk, pat, agg = profile[:, 0], profile[:, 1], profile[:, 2]
    return {
        "adx_entry": 22.0 - 8.0 * agg, "donch_entry": 0.70 - 0.20 * agg, "dd_cap": 0.10 + 0.10 * risk,
        "atr_cap": 0.02 + 0.04 * risk, "stop": 0.04 + 0.08 * risk, "buffer": 0.01 + 0.03 * pat, "impatient": pat < 0.5
    }


def trend_rule_labels(feat, pos, profile, hold, pnl, regime, allow_short=True):
    p = tf_params(profile)
    with np.errstate(invalid="ignore"):
        calm = feat["atr_pct"] <= p["atr_cap"]
        long_entry = (
            (regime == 1) & (feat["adx_14"] >= p["adx_entry"]) & (feat["donchian_pos_55"] >= p["donch_entry"])
            & (feat["ret_20"] > 0) & (feat["drawdown_60"] >= -p["dd_cap"]) & calm
        )
        short_entry = (
            (regime == 3) & (feat["adx_14"] >= p["adx_entry"]) & (feat["donchian_pos_55"] <= 1.0 - p["donch_entry"])
            & (feat["ret_20"] < 0) & calm
        )
        settled = hold >= CONFIG["min_hold_bars"]
        known = regime >= 0
        long_break = (feat["close_ema50"] < -p["buffer"]) | (regime == 3)
        short_break = (feat["close_ema50"] > p["buffer"]) | (regime == 1)
        long_weak = p["impatient"] & known & (regime != 1)
        short_weak = p["impatient"] & known & (regime != 3)
        long_exit = (pnl <= -p["stop"]) | (settled & (long_break | long_weak))
        short_exit = (pnl <= -p["stop"]) | (settled & (short_break | short_weak))

    y = np.zeros(len(pos), dtype=np.int64)
    flat = pos == 0
    y[flat & long_entry] = BUY
    if allow_short:
        y[flat & ~long_entry & short_entry] = SELL
    y[(pos == 1) & long_exit] = EXIT
    y[(pos == -1) & short_exit] = EXIT
    return y


def _finalize(rows, pos, prof, hold, pnl, y):
    valid = valid_action_mask(pos, CONFIG["allow_short"])
    assert valid[np.arange(len(y)), y].all(), "label contains an action that is invalid for its position"
    return {
        "row": np.asarray(rows, dtype=np.int64), "pos": np.asarray(pos, dtype=np.int64),
        "profile": np.asarray(prof, dtype=np.float32), "hold": np.asarray(hold), "pnl": np.asarray(pnl),
        "y": np.asarray(y, dtype=np.int64), "valid": valid, "static": encode_static(pos, prof, pnl, hold)
    }


def build_rule_samples(split: str, rng: np.random.Generator) -> dict:
    rows = eligible_rows(split)
    r = np.repeat(rows, 3)
    pos = np.tile(np.array([0, 1, -1]), len(rows))
    prof = rng.uniform(0.0, 1.0, size=(len(r), 3)).astype(np.float32)
    cap = np.minimum(CONFIG["hold_sample_max"], ROW_IN_SYM[r] + 1)
    hold = np.where(pos == 0, 0, 1 + np.floor(rng.random(len(r)) * cap).astype(int))
    entry_px = OPEN_ARR[r - np.maximum(hold, 1) + 1]
    pnl = np.where(pos == 0, 0.0, pos * (CLOSE_ARR[r] / entry_px - 1.0))
    y = trend_rule_labels({k: v[r] for k, v in RAW.items()}, pos, prof, hold, pnl, REGIME[r], CONFIG["allow_short"])
    return _finalize(r, pos, prof, hold, pnl, y)


rng = np.random.default_rng(CONFIG["seed"])
LABEL_SOURCE = "strategy_derived_proxy (trend rule, decision-time)"
SAMPLES = {s: build_rule_samples(s, rng) for s in ("train", "val", "test")}

total_samples = sum(len(S["y"]) for S in SAMPLES.values())
log_event("=" * 80)
log_event(f"SPLIT SAMPLE COUNTS AND EXACT PERCENTAGES (Total: {total_samples:,} samples):")
for s, S in SAMPLES.items():
    cnt = len(S["y"])
    pct = (cnt / total_samples) * 100
    r = panel.loc[S["row"], "date"]
    log_event(f"  {s.upper():5s}: {cnt:>8,} samples ({pct:5.2f}%) | Dates: {r.min().date()} to {r.max().date()}")
log_event("=" * 80)

# Chronology checks
assert panel.loc[SAMPLES["train"]["row"], "date"].max() < panel.loc[SAMPLES["val"]["row"], "date"].min(), "Train/val overlap!"
assert panel.loc[SAMPLES["val"]["row"], "date"].max() < panel.loc[SAMPLES["test"]["row"], "date"].min(), "Val/test overlap!"
log_event("✓ Chronology check passed: train < validation < test (zero date leakage).")

# Class distribution and weights
dist = pd.DataFrame({s: np.bincount(S["y"], minlength=N_ACTIONS) for s, S in SAMPLES.items()}, index=ACTION_NAMES)
log_event("Action distribution across splits:")
log_event(dist.assign(**{f"{c}_%": (100 * dist[c] / dist[c].sum()).round(2) for c in dist.columns}).to_string())

_cnt = np.bincount(SAMPLES["train"]["y"], minlength=N_ACTIONS).astype(float)
_w = np.where(_cnt > 0, _cnt.sum() / (N_ACTIONS * np.maximum(_cnt, 1)), 0.0)
_w = np.minimum(_w, CONFIG["train"]["max_class_weight"])
CLASS_WEIGHTS = (_w * (_cnt.sum() / (_w * _cnt).sum())).astype(np.float32)
log_event(f"Class weights (inverse-frequency capped): {dict(zip(ACTION_NAMES, [round(float(x), 3) for x in CLASS_WEIGHTS]))}")

# Scaler fit on TRAIN-PERIOD rows only
_fit = (panel["date"] <= D_TRAIN_END).to_numpy()
_med = np.nanmedian(RAW_MAT[_fit], axis=0)
_imp = np.where(np.isfinite(RAW_MAT[_fit]), RAW_MAT[_fit], _med)
_std = _imp.std(axis=0)
_std = np.where(_std < 1e-8, 1.0, _std)
PREPROCESSING = {
    "feature_columns": list(FEATURE_COLUMNS),
    "median": _med.astype(np.float32),
    "mean": _imp.mean(axis=0).astype(np.float32),
    "std": _std.astype(np.float32),
    "clip": float(CONFIG["train"]["scaler_clip"]),
    "fit_rows_end_date": str(D_TRAIN_END.date()),
    "n_fit_rows": int(_fit.sum())
}
X_SCALED = scale_features(RAW_MAT, PREPROCESSING["median"], PREPROCESSING["mean"], PREPROCESSING["std"], PREPROCESSING["clip"])
log_event(f"✓ Feature scaler strictly fit on {PREPROCESSING['n_fit_rows']:,} rows with date <= {PREPROCESSING['fit_rows_end_date']}.")

# ----------------------------------------------------------------------------
# 6. Model definition & initialization from scratch
# ----------------------------------------------------------------------------
log_event("Initializing SP-03 TrendFollowingPolicyNet from scratch (seed 42)...")
set_seed(CONFIG["seed"])
MODEL_CFG = {"n_features": N_FEATURES, "n_static": N_STATIC, "n_actions": N_ACTIONS, **CONFIG["model"]}
net = TrendFollowingPolicyNet(**MODEL_CFG).to(DEVICE)
num_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
log_event(f"Architecture: {MODEL_CFG['encoder'].upper()} (hidden={MODEL_CFG['hidden_size']}, layers={MODEL_CFG['num_layers']}, dropout={MODEL_CFG['dropout']})")
log_event(f"Trainable parameters: {num_params:,}")

# ----------------------------------------------------------------------------
# 7. Training loop with monitoring, checkpointing, and recovery
# ----------------------------------------------------------------------------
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


tc = CONFIG["train"]
class_w = torch.tensor(CLASS_WEIGHTS, dtype=torch.float32, device=DEVICE)
optimizer = torch.optim.AdamW(net.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=2)
y_val_cpu = TS["val"]["y"].cpu()
gen = torch.Generator().manual_seed(CONFIG["seed"])
n_train = len(TS["train"]["y"])

history = []
best_val = float("inf")
best_state = None
bad_epochs = 0
proc = psutil.Process(os.getpid())

log_event("=" * 100)
log_event("COMMENCING TRAINING: 40 Epochs Max, Early Stopping Patience = 7")
log_event(f"Batch Size: {tc['batch_size']}, LR: {tc['lr']}, Weight Decay: {tc['weight_decay']}, Grad Clip: {tc['grad_clip']}")
log_event("=" * 100)

train_start_time = time.time()

for epoch in range(1, tc["epochs"] + 1):
    ep_t0 = time.time()
    net.train()
    perm = torch.randperm(n_train, generator=gen).to(DEVICE)
    total_loss, total_correct, seen = 0.0, 0, 0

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

        preds = logits.argmax(dim=1)
        total_correct += (preds == y).sum().item()
        total_loss += loss.item() * len(idx)
        seen += len(idx)

    train_loss = total_loss / seen
    train_acc = total_correct / seen

    # Validation evaluation
    val_logits = forward_all(net, TS["val"])
    val_loss = Fnn.cross_entropy(val_logits, y_val_cpu, weight=class_w.cpu()).item()
    val_preds = val_logits.argmax(1).numpy()
    val_acc = float((val_preds == y_val_cpu.numpy()).mean())
    val_f1 = float(f1_score(y_val_cpu.numpy(), val_preds, average="macro", labels=list(range(N_ACTIONS)), zero_division=0))

    scheduler.step(val_loss)
    current_lr = optimizer.param_groups[0]["lr"]
    duration = time.time() - ep_t0

    # System metrics
    cpu_pct = psutil.cpu_percent()
    ram_mb = proc.memory_info().rss / (1024 * 1024)
    ram_pct = psutil.virtual_memory().percent

    improved = val_loss < best_val - 1e-5
    if improved:
        best_val = val_loss
        bad_epochs = 0
        best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        # Save best checkpoint
        torch.save({
            "epoch": epoch,
            "model_state_dict": best_state,
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_macro_f1": val_f1,
            "config": CONFIG,
        }, CKPT_DIR / "best_checkpoint.pt")
    else:
        bad_epochs += 1

    # Save periodic checkpoint every 5 epochs
    if epoch % 5 == 0:
        torch.save({
            "epoch": epoch,
            "model_state_dict": net.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_macro_f1": val_f1,
        }, CKPT_DIR / f"checkpoint_epoch_{epoch}.pt")

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "train_accuracy": train_acc,
        "val_loss": val_loss,
        "val_accuracy": val_acc,
        "val_macro_f1": val_f1,
        "learning_rate": current_lr,
        "duration_sec": duration,
        "cpu_utilization_pct": cpu_pct,
        "ram_used_mb": ram_mb,
        "ram_utilization_pct": ram_pct,
    })

    star = " *" if improved else ""
    log_event(
        f"Epoch {epoch:2d}/40 | Tr Loss: {train_loss:.4f} (Acc: {train_acc:.3f}) | "
        f"Val Loss: {val_loss:.4f} (Acc: {val_acc:.3f}, F1: {val_f1:.3f}) | "
        f"LR: {current_lr:.1e} | Time: {duration:.1f}s | RAM: {ram_mb:.0f}MB{star}"
    )

    if bad_epochs >= tc["patience"]:
        log_event(f"Early stopping triggered at epoch {epoch} (no validation improvement for {tc['patience']} consecutive epochs).")
        break

total_train_duration = time.time() - train_start_time
log_event(f"✓ Training completed in {total_train_duration:.1f} seconds ({total_train_duration/60:.2f} minutes).")

# Restore best checkpoint
net.load_state_dict(best_state)
net.eval()
history_df = pd.DataFrame(history)
history_df.to_csv(ART_DIR / "training_history.csv", index=False)
BEST_EPOCH = int(history_df.loc[history_df["val_loss"].idxmin(), "epoch"])
log_event(f"✓ Best validation checkpoint restored from Epoch {BEST_EPOCH} (Val Loss: {best_val:.4f}).")

# ----------------------------------------------------------------------------
# 8. Calibration & evaluation on untouched test data
# ----------------------------------------------------------------------------
log_event("Performing temperature calibration on validation logits...")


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
            rows.append({
                "bin_lo": lo, "bin_hi": hi, "n": int(m.sum()),
                "confidence": float(conf[m].mean()), "accuracy": float(correct[m].mean())
            })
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
        "ece": ece,
        "reliability_bins": bins,
        "temperature": float(temperature),
        "per_class": {
            ACTION_NAMES[i]: {
                "precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])
            } for i in labels
        },
        "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist(),
        "pred": pred
    }


LOGITS = {k: forward_all(net, TS[k]) for k in ("val", "test")}
Y = {k: TS[k]["y"].cpu().numpy() for k in ("val", "test")}
TEMPERATURE = fit_temperature(LOGITS["val"], TS["val"]["y"].cpu())
log_event(f"✓ Fitted temperature scaling parameter (from validation set): {TEMPERATURE:.3f}")

CLS = {k: classification_summary(LOGITS[k], Y[k], TEMPERATURE) for k in ("val", "test")}
CLS_UNCAL_TEST = classification_summary(LOGITS["test"], Y["test"], 1.0)

for k in ("val", "test"):
    c = CLS[k]
    log_event("=" * 80)
    log_event(f"CLASSIFICATION RESULTS [{k.upper()} SPLIT]")
    log_event(
        f"  Accuracy: {c['accuracy']:.4f} | Balanced Acc: {c['balanced_accuracy']:.4f} | "
        f"Macro-F1: {c['macro_f1']:.4f} | Weighted-F1: {c['weighted_f1']:.4f}"
    )
    log_event(f"  Majority Baseline Acc: {c['majority_class_baseline_accuracy']:.4f}")
    log_event(f"  NLL: {c['nll']:.4f} | Expected Calibration Error (ECE): {c['ece']:.4f}")
    log_event("  Per-Class Metrics:")
    log_event(pd.DataFrame(c["per_class"]).T.round(3).to_string())
    log_event("  Confusion Matrix (Rows=True, Cols=Predicted):")
    log_event(pd.DataFrame(c["confusion_matrix"], index=ACTION_NAMES, columns=ACTION_NAMES).to_string())

# Policy wrapper creation
policy_config = {
    "model_name": "SP-03 Trend-Following Policy", "policy_id": "SP-03", "version": "1.0.0",
    "artifact": "trend_following_policy.pt", "seq_len": L, "allow_short": CONFIG["allow_short"],
    "temperature": TEMPERATURE, "model": MODEL_CFG,
    "action_space": {str(i): n for i, n in enumerate(ACTION_NAMES)},
    "label_source": LABEL_SOURCE,
    "label_note": "Labels are strategy-derived PROXY labels from a documented trend-following rule: strategy imitation, NOT human demonstrations.",
    "label_definition": {
        "information": "decision-time (past-only) features, regime, position, unrealized P&L, holding bars, profile",
        "future_outcomes_used": False, "regime_params": CONFIG["regime"], "min_hold_bars": CONFIG["min_hold_bars"]
    },
    "confidence_definition": "temperature-calibrated probability of the chosen action after masking invalid actions; calibrated against the training labels, not against trade profitability",
    "execution_convention": "decision at close of bar t, fill at open of bar t+1",
    "regime_names": dict(enumerate(REGIME_NAMES)),
    "shared_schema": {
        "n_shared_sequence_features": N_BASE_FEATURES, "n_extra_sequence_features": len(EXTRA_FEATURE_COLUMNS),
        "n_shared_static_features": 6, "n_extra_static_features": 2,
        "note": "base 30 sequence columns identical to SP-01/SP-02; extras differ per policy (select columns by name)"
    },
    "data": {
        "symbols": list(raw_data), "benchmark": CONFIG["benchmark"], "start_date": CONFIG["start_date"],
        "end_date": CONFIG["end_date"], "train_end": CONFIG["train_end"], "val_end": CONFIG["val_end"],
        "source": "yfinance daily adjusted OHLCV"
    },
    "training": {
        **CONFIG["train"], "seed": CONFIG["seed"], "best_epoch": BEST_EPOCH,
        "class_weights": CLASS_WEIGHTS.tolist(), "n_train_samples": int(n_train),
        "total_duration_sec": total_train_duration
    },
    "intended_use": "research and paper trading only; not a recommendation to trade real money",
}
policy = TrendFollowingPolicy(net, policy_config, PREPROCESSING, DEVICE)

# Regime-specific and position-specific classification quality
REG_CLS = {}
for split in ("val", "test"):
    S = SAMPLES[split]
    y = Y[split]
    pred = CLS[split]["pred"]
    reg = REGIME[S["row"]]
    rows_ = []
    for code_, name in list(enumerate(REGIME_NAMES)) + [(-1, "unknown")]:
        m = reg == code_
        if m.sum() == 0:
            continue
        present = np.unique(np.concatenate([y[m], pred[m]]))
        rows_.append({
            "regime": name, "n": int(m.sum()), "accuracy": float((y[m] == pred[m]).mean()),
            "macro_f1_present_classes": float(f1_score(y[m], pred[m], average="macro", labels=present, zero_division=0)),
            **{f"true_{a}": int((y[m] == i).sum()) for i, a in enumerate(ACTION_NAMES)},
            **{f"pred_{a}": int((pred[m] == i).sum()) for i, a in enumerate(ACTION_NAMES)}
        })
    REG_CLS[split] = pd.DataFrame(rows_).set_index("regime")

    pos_rows = []
    for pv, pn in ((0, "flat"), (1, "long"), (-1, "short")):
        m = S["pos"] == pv
        if m.sum():
            pos_rows.append({
                "position": pn, "n": int(m.sum()), "accuracy": float((y[m] == pred[m]).mean()),
                "macro_f1_present_classes": float(f1_score(y[m], pred[m], average="macro", labels=np.unique(np.concatenate([y[m], pred[m]])), zero_division=0))
            })
    REG_CLS[split + "_by_position"] = pd.DataFrame(pos_rows).set_index("position")

log_event("\n[TEST] Classification Performance Broken Down by Market Regime:")
log_event(REG_CLS["test"].round(3).to_string())
log_event("\n[TEST] Classification Performance Broken Down by Position State:")
log_event(REG_CLS["test_by_position"].round(3).to_string())

# ----------------------------------------------------------------------------
# 9. Portfolio backtesting, baselines, and failure analysis
# ----------------------------------------------------------------------------
log_event("Preparing portfolio simulation engine (Decision at close t, Fill at open t+1)...")
PROFILES = {"balanced": (0.5, 0.5, 0.5), "conservative": (0.2, 0.8, 0.2), "aggressive": (0.8, 0.3, 0.8)}
FEE = CONFIG["fee_bps"] / 1e4
SLIP = CONFIG["slippage_bps"] / 1e4
BORROW_DAILY = CONFIG["short_borrow_bps_annual"] / 1e4 / 252.0
CAP0 = float(CONFIG["initial_capital"])


def prepare_backtest(split: str) -> dict:
    rows = eligible_rows(split)
    sub = panel.loc[rows, ["symbol", "date"]].assign(row=rows)
    piv = sub.pivot(index="date", columns="symbol", values="row")
    syms = list(piv.columns)
    n_all = len(piv)
    piv = piv.dropna(how="any")
    if len(piv) < n_all:
        log_event(f"  [{split}] {n_all - len(piv)} dates dropped because not all symbols had full look-back window.")
    rows_mat = piv[syms].to_numpy().astype(np.int64)
    bclose = bench_df["Close"].reindex(piv.index).ffill(limit=3).to_numpy(dtype=float)
    return {
        "split": split, "dates": piv.index, "symbols": syms, "rows": rows_mat,
        "open": OPEN_ARR[rows_mat], "close": CLOSE_ARR[rows_mat], "bench_close": bclose
    }


def run_portfolio_backtest(bt: dict, decide_fn, allow_short: bool) -> dict:
    T, S = bt["open"].shape
    cash = CAP0
    shares = np.zeros(S)
    entry_px = np.zeros(S)
    entry_k = np.zeros(S, dtype=int)
    hold = np.zeros(S, dtype=int)
    prev_eq = CAP0
    eq_hist, ret_hist, expo_hist, turn_hist, trades = [], [], [], [], []
    n_entries = n_skipped = 0

    for k in range(T - 1):
        pos = np.sign(shares).astype(int)
        pnl = np.where(pos != 0, pos * (bt["close"][k] / np.where(entry_px > 0, entry_px, 1.0) - 1.0), 0.0)
        probs = np.asarray(decide_fn(k, bt["rows"][k], pos, pnl, hold), dtype=float)
        valid = valid_action_mask(pos, allow_short)
        action = np.where(valid, probs, -1.0).argmax(axis=1)
        conf = probs[np.arange(S), action]

        o = bt["open"][k + 1]
        traded = 0.0
        entered = np.zeros(S, dtype=bool)

        # Exits first: liberate cash and risk budget
        for s in np.where(action == EXIT)[0]:
            sh = shares[s]
            if sh == 0:
                continue
            px = o[s] * (1 - SLIP) if sh > 0 else o[s] * (1 + SLIP)
            cash += sh * px - FEE * abs(sh) * px
            traded += abs(sh) * px
            trades.append({
                "symbol": bt["symbols"][s], "side": int(np.sign(sh)),
                "entry_date": bt["dates"][entry_k[s]], "exit_date": bt["dates"][k + 1],
                "decision_date": bt["dates"][entry_k[s] - 1], "bars": int(hold[s]),
                "ret": float(np.sign(sh) * (px / entry_px[s] - 1.0))
            })
            shares[s] = 0.0
            entry_px[s] = 0.0

        equity_open = cash + float((shares * o).sum())

        # Entries, ranked by confidence
        for s in [i for i in np.argsort(-conf) if action[i] in (BUY, SELL)]:
            target = min(CONFIG["position_fraction"], CONFIG["max_position_size"]) * equity_open
            room = CONFIG["max_gross_exposure"] * equity_open - float(np.abs(shares * o).sum())
            if action[s] == BUY:
                px = o[s] * (1 + SLIP)
                notional = min(target, room, cash / (1 + FEE))
            else:
                px = o[s] * (1 - SLIP)
                notional = min(target, room)

            if notional < CONFIG["min_trade_fraction"] * equity_open or notional <= 0:
                n_skipped += 1
                continue

            if action[s] == BUY:
                shares[s] = notional / px
                cash -= notional * (1 + FEE)
            else:
                shares[s] = -notional / px
                cash += notional * (1 - FEE)

            entry_px[s] = px
            entry_k[s] = k + 1
            entered[s] = True
            traded += notional
            n_entries += 1

        c1 = bt["close"][k + 1]
        short_mask = shares < 0
        cash -= float(-(shares[short_mask] * c1[short_mask]).sum()) * BORROW_DAILY
        eq = max(cash + float((shares * c1).sum()), 1e-9)
        hold = np.where(entered, 1, np.where(shares != 0, hold + 1, 0))
        ret_hist.append(eq / prev_eq - 1.0)
        eq_hist.append(eq / CAP0)
        expo_hist.append(float(np.abs(shares * c1).sum()) / eq)
        turn_hist.append(traded / prev_eq)
        prev_eq = eq

    tr = pd.DataFrame(trades)
    return {
        "dates": bt["dates"][1:], "ret": np.array(ret_hist), "equity": np.array(eq_hist),
        "exposure": np.array(expo_hist), "turnover": np.array(turn_hist),
        "n_entries": n_entries, "n_closed_trades": len(tr), "n_skipped_entries": n_skipped,
        "open_positions_at_end": int((shares != 0).sum()), "trades": tr,
        "win_rate": float((tr["ret"] > 0).mean()) if len(tr) else float("nan"),
        "avg_trade_return": float(tr["ret"].mean()) if len(tr) else float("nan")
    }


def perf_metrics(r, turnover=None, exposure=None) -> dict:
    r = np.asarray(r, dtype=float)
    n = len(r)
    eq = np.cumprod(1.0 + r)
    years = n / 252.0
    sd = r.std(ddof=1) if n > 1 else np.nan
    ex = r - CONFIG["risk_free_annual"] / 252.0
    dd_sd = np.sqrt((np.minimum(ex, 0.0) ** 2).mean()) if n else np.nan
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    mdd = float((eq / peak - 1.0).min())
    cagr = float(eq[-1] ** (1 / years) - 1) if years > 0 and eq[-1] > 0 else float("nan")
    out = {
        "n_days": int(n), "total_return": float(eq[-1] - 1.0), "cagr": cagr,
        "ann_vol": float(sd * np.sqrt(252)) if sd == sd else float("nan"),
        "sharpe": float(ex.mean() / sd * np.sqrt(252)) if sd and sd > 0 else float("nan"),
        "sortino": float(ex.mean() / dd_sd * np.sqrt(252)) if dd_sd and dd_sd > 0 else float("nan"),
        "max_drawdown": mdd,
        "calmar": float(cagr / abs(mdd)) if mdd < 0 and cagr == cagr else float("nan"),
        "annualized_turnover": float(np.mean(turnover) * 252.0) if turnover is not None else 0.0,
        "avg_gross_exposure": float(np.mean(exposure)) if exposure is not None else 1.0
    }
    return out


def model_decide(profile):
    prof = np.asarray(profile, dtype=np.float32)

    def fn(k, rows, pos, pnl, hold):
        seq = RAW_MAT[rows[:, None] + OFFSETS_NP]
        return policy.predict({
            "sequence": seq, "position": pos, "profile": prof,
            "unrealized_pnl": pnl, "holding_bars": hold
        })["action_probs"]

    return fn


def rule_decide(profile, allow_short):
    prof = np.asarray(profile, dtype=np.float32)

    def fn(k, rows, pos, pnl, hold):
        y = trend_rule_labels({c: v[rows] for c, v in RAW.items()}, pos, np.tile(prof, (len(rows), 1)), hold, pnl, REGIME[rows], allow_short)
        return np.eye(N_ACTIONS)[y]

    return fn


def golden_cross_decide(k, rows, pos, pnl, hold):
    spread = RAW["sma50_sma200"][rows]
    c200 = RAW["close_sma200"][rows]
    y = np.zeros(len(rows), dtype=int)
    with np.errstate(invalid="ignore"):
        y[(pos == 0) & (spread > 0) & (c200 > 0)] = BUY
        y[(pos == 1) & (spread < 0)] = EXIT
    return np.eye(N_ACTIONS)[y]


LS = "long/short" if CONFIG["allow_short"] else "long-only"
MAIN = f"SP-03 model (balanced, {LS})"
LONG_ONLY = "SP-03 model (balanced, long-only)"
RULE = f"Trend rule (balanced, {LS})"
GC = "SMA50/200 golden cross (long-only)"

BT, BT_RESULTS, BT_TABLE = {}, {}, {}
for split in ("val", "test"):
    bt = prepare_backtest(split)
    BT[split] = bt
    runs = {}
    for pname, prof in PROFILES.items():
        runs[f"SP-03 model ({pname}, {LS})"] = run_portfolio_backtest(bt, model_decide(prof), CONFIG["allow_short"])
    if CONFIG["allow_short"]:
        runs[LONG_ONLY] = run_portfolio_backtest(bt, model_decide(PROFILES["balanced"]), False)
    runs[RULE] = run_portfolio_backtest(bt, rule_decide(PROFILES["balanced"], CONFIG["allow_short"]), CONFIG["allow_short"])
    runs[GC] = run_portfolio_backtest(bt, golden_cross_decide, False)

    dates = runs[MAIN]["dates"]
    b_ret = bt["bench_close"][1:] / bt["bench_close"][:-1] - 1.0
    ew_ret = (bt["close"][1:] / bt["close"][:-1] - 1.0).mean(axis=1)

    metrics = {n: perf_metrics(r["ret"], r["turnover"], r["exposure"]) for n, r in runs.items()}
    metrics[f"{CONFIG['benchmark']} buy & hold"] = perf_metrics(b_ret)
    metrics["Equal-weight universe buy & hold"] = perf_metrics(ew_ret)
    BT_RESULTS[split] = {"runs": runs, "bench_ret": b_ret, "ew_ret": ew_ret, "dates": dates}

    extra = pd.DataFrame({
        n: {
            "trade_entries": r["n_entries"], "closed_trades": r["n_closed_trades"],
            "skipped_entries": r["n_skipped_entries"], "win_rate": r["win_rate"],
            "avg_trade_return": r["avg_trade_return"], "open_at_end": r["open_positions_at_end"]
        } for n, r in runs.items()
    }).T
    BT_TABLE[split] = pd.DataFrame(metrics).T.join(extra)

    log_event("=" * 100)
    log_event(f"BACKTEST RESULTS [{split.upper()} SPLIT]: {dates[0].date()} to {dates[-1].date()} ({len(dates)} trading days)")
    log_event(BT_TABLE[split][[
        "total_return", "cagr", "sharpe", "max_drawdown", "annualized_turnover",
        "avg_gross_exposure", "trade_entries", "win_rate", "skipped_entries"
    ]].round(3).to_string())

# Performance by SPY regime
bench_feat = build_features(bench_df, bench_df)
bench_regime = pd.Series(classify_regime(bench_feat, CONFIG["regime"]), index=bench_feat.index)
GROUPS = {"GROUP trending (up or down)": [1, 3], "GROUP sideways": [0], "GROUP weakening / transition": [2, 4]}
REGIME_PERF = {}

for split in ("val", "test"):
    R = BT_RESULTS[split]
    dts = BT[split]["dates"]
    rg = bench_regime.reindex(dts[:-1]).fillna(-1).to_numpy().astype(int)
    series = {n: r["ret"] for n, r in R["runs"].items() if n in (MAIN, LONG_ONLY, RULE, GC)}
    series[f"{CONFIG['benchmark']} buy & hold"] = R["bench_ret"]
    series["Equal-weight universe buy & hold"] = R["ew_ret"]
    rows_ = []
    for name, r in series.items():
        for gname, codes in list(GROUPS.items()) + [(REGIME_NAMES[c], [c]) for c in range(len(REGIME_NAMES))]:
            m = np.isin(rg, codes)
            if m.sum() < 5:
                continue
            rr = r[m]
            sd = rr.std(ddof=1)
            rows_.append({
                "series": name, "regime": gname, "days": int(m.sum()),
                "ann_return": float(rr.mean() * 252), "ann_vol": float(sd * np.sqrt(252)),
                "sharpe": float(rr.mean() / sd * np.sqrt(252)) if sd > 0 else np.nan,
                "compounded_return": float(np.prod(1 + rr) - 1), "hit_rate": float((rr > 0).mean())
            })
    REGIME_PERF[split] = pd.DataFrame(rows_)

# Trades grouped by entry regime
_idx = pd.Series(np.arange(len(panel)), index=pd.MultiIndex.from_arrays([panel["symbol"], panel["date"]]))


def trades_by_entry_regime(tr: pd.DataFrame) -> pd.DataFrame:
    if len(tr) == 0:
        return pd.DataFrame()
    ix = _idx.reindex(pd.MultiIndex.from_arrays([tr["symbol"], pd.to_datetime(tr["decision_date"])])).to_numpy()
    reg = np.where(np.isnan(ix), -1, REGIME[np.nan_to_num(ix).astype(int)])
    t = tr.assign(entry_regime=[REGIME_NAMES[v] if v >= 0 else "unknown" for v in reg], side_name=np.where(tr["side"] > 0, "long", "short"))
    return t.groupby(["entry_regime", "side_name"]).agg(
        trades=("ret", "size"), win_rate=("ret", lambda s: (s > 0).mean()),
        mean_return=("ret", "mean"), median_bars=("bars", "median")
    )


TRADE_REGIME = {s: trades_by_entry_regime(BT_RESULTS[s]["runs"][MAIN]["trades"]) for s in ("val", "test")}

# Failure analysis
def drawdown_episodes(eq, dates, top=3):
    eq = np.asarray(eq, dtype=float)
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    dd = eq / peak - 1.0
    eps, in_dd = [], False
    for t in range(len(eq)):
        if dd[t] < 0 and not in_dd:
            in_dd, start, trough = True, max(t - 1, 0), t
        if in_dd:
            if dd[t] < dd[trough]:
                trough = t
            if dd[t] >= 0:
                eps.append((start, trough, t))
                in_dd = False
    if in_dd:
        eps.append((start, trough, None))
    rows_ = []
    for s, tr_, e in sorted(eps, key=lambda x: dd[x[1]])[:top]:
        rows_.append({
            "peak_date": str(dates[s].date()), "trough_date": str(dates[tr_].date()),
            "depth": float(dd[tr_]), "days_peak_to_trough": int(tr_ - s),
            "recovered_on": str(dates[e].date()) if e is not None else "NOT RECOVERED",
            "days_underwater": int((e if e is not None else len(eq) - 1) - s)
        })
    return pd.DataFrame(rows_)


R_test = BT_RESULTS["test"]
dts_test = R_test["dates"]
named_test = {
    MAIN: R_test["runs"][MAIN]["ret"],
    GC: R_test["runs"][GC]["ret"],
    f"{CONFIG['benchmark']} buy & hold": R_test["bench_ret"]
}
if LONG_ONLY in R_test["runs"]:
    named_test[LONG_ONLY] = R_test["runs"][LONG_ONLY]["ret"]

FAIL = {"drawdown_episodes": {}, "calendar_years": None, "worst_21d": {}, "whipsaw": {}, "worst_trades": None}
for name, r in named_test.items():
    eq = np.cumprod(1 + r)
    FAIL["drawdown_episodes"][name] = drawdown_episodes(eq, dts_test)

yearly = pd.DataFrame({
    n: pd.Series(r, index=dts_test).groupby(dts_test.year).apply(lambda x: np.prod(1 + x) - 1) for n, r in named_test.items()
})
FAIL["calendar_years"] = yearly

for name, r in named_test.items():
    w = pd.Series(r).rolling(21).apply(lambda x: np.prod(1 + x) - 1, raw=True).dropna()
    FAIL["worst_21d"][name] = float(w.min()) if len(w) else float("nan")

tr_test = R_test["runs"][MAIN]["trades"]
if len(tr_test):
    short_ = tr_test[tr_test["bars"] <= 5]
    FAIL["whipsaw"] = {
        "n_trades": int(len(tr_test)),
        "share_closed_within_5_bars": float(len(short_) / len(tr_test)),
        "mean_return_of_those": float(short_["ret"].mean()) if len(short_) else float("nan"),
        "share_losing": float((tr_test["ret"] < 0).mean()),
        "mean_loss": float(tr_test.loc[tr_test["ret"] < 0, "ret"].mean()) if (tr_test["ret"] < 0).any() else float("nan"),
        "mean_win": float(tr_test.loc[tr_test["ret"] > 0, "ret"].mean()) if (tr_test["ret"] > 0).any() else float("nan")
    }
    FAIL["worst_trades"] = tr_test.nsmallest(5, "ret")[["symbol", "side", "decision_date", "exit_date", "bars", "ret"]]

log_event("=" * 100)
log_event("FAILURE & RISK ANALYSIS (TEST SPLIT):")
log_event(f"Worst 21-Day Returns: {FAIL['worst_21d']}")
if len(tr_test):
    log_event(f"Whipsaw Trade Ratio: {FAIL['whipsaw']['share_closed_within_5_bars']*100:.1f}%")
    log_event("Worst 5 Trades:")
    log_event(FAIL["worst_trades"].to_string())

# Forward 20-bar returns
test_rows = eligible_rows("test")
preds = []
for i in range(0, len(test_rows), 2048):
    r_batch = test_rows[i:i + 2048]
    preds.append(policy.predict({
        "sequence": RAW_MAT[r_batch[:, None] + OFFSETS_NP], "position": 0, "profile": PROFILES["balanced"]
    })["action"])
preds = np.concatenate(preds)
fwd = FWD[test_rows]
reg_t = REGIME[test_rows]
okf = np.isfinite(fwd)

exec_rows = []
for code_, name in enumerate(REGIME_NAMES):
    m = (reg_t == code_) & okf
    if m.sum() == 0:
        continue
    b, s = m & (preds == BUY), m & (preds == SELL)
    exec_rows.append({
        "regime": name, "bars": int(m.sum()), "mean_fwd_return_all": float(fwd[m].mean()),
        "model_BUY_n": int(b.sum()), "mean_fwd_after_BUY": float(fwd[b].mean()) if b.any() else np.nan,
        "model_SELL_n": int(s.sum()), "mean_fwd_after_SELL_dir_adj": float(-fwd[s].mean()) if s.any() else np.nan
    })
exec_table = pd.DataFrame(exec_rows).set_index("regime")
log_event(f"Executable {H}-Bar Forward Returns (Next Open -> Open + {H}):")
log_event(exec_table.round(4).to_string())

# ----------------------------------------------------------------------------
# 10. Figures generation
# ----------------------------------------------------------------------------
log_event("Generating standardized performance figures...")

# 1. Learning curves
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(history_df["epoch"], history_df["train_loss"], label="train loss")
ax[0].plot(history_df["epoch"], history_df["val_loss"], label="validation loss")
ax[0].axvline(BEST_EPOCH, color="grey", ls="--", lw=1, label=f"best epoch ({BEST_EPOCH})")
ax[0].set_xlabel("epoch")
ax[0].set_ylabel("weighted cross-entropy")
ax[0].set_title("Learning curves")
ax[0].legend()
ax[1].plot(history_df["epoch"], history_df["val_macro_f1"], color="tab:green", label="val macro-F1")
ax[1].plot(history_df["epoch"], history_df["val_accuracy"], color="tab:blue", ls="--", label="val accuracy")
ax[1].set_xlabel("epoch")
ax[1].set_ylabel("metric")
ax[1].set_title("Validation Macro-F1 & Accuracy")
ax[1].legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "learning_curves.png", dpi=130)
plt.close()

# 2. Confusion matrix
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
cm = np.array(CLS["test"]["confusion_matrix"])
cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
for a, mat, title, fmt in ((ax[0], cm, "Test confusion matrix (counts)", "d"), (ax[1], cmn, "Test confusion matrix (row-normalised)", ".2f")):
    a.imshow(mat, cmap="Blues")
    a.set_title(title)
    a.set_xticks(range(N_ACTIONS))
    a.set_yticks(range(N_ACTIONS))
    a.set_xticklabels(ACTION_NAMES)
    a.set_yticklabels(ACTION_NAMES)
    a.set_xlabel("predicted")
    a.set_ylabel("true (label)")
    for i in range(N_ACTIONS):
        for j in range(N_ACTIONS):
            a.text(j, i, format(mat[i, j], fmt), ha="center", va="center", color="white" if mat[i, j] > mat.max() / 2 else "black")
plt.tight_layout()
plt.savefig(FIG_DIR / "confusion_matrix_test.png", dpi=130)
plt.close()

# 3. Reliability diagram
fig, ax = plt.subplots(figsize=(4.8, 4.5))
bins_df = pd.DataFrame(CLS["test"]["reliability_bins"])
ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
ax.plot(bins_df["confidence"], bins_df["accuracy"], "o-", label=f"test (ECE {CLS['test']['ece']:.3f})")
ax.set_xlabel("mean confidence")
ax.set_ylabel("accuracy vs labels")
ax.set_title("Reliability diagram")
ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "reliability_test.png", dpi=130)
plt.close()

# 4. Backtest equity curves
R = BT_RESULTS["test"]
main = R["runs"][MAIN]
d = R["dates"]
REG_COLORS = {0: "#bbbbbb", 1: "#7fc97f", 2: "#d9ef8b", 3: "#f4a582", 4: "#fddbc7"}
rg_plot = bench_regime.reindex(BT["test"]["dates"][:-1]).fillna(-1).to_numpy().astype(int)


def shade(a):
    start = 0
    for i in range(1, len(rg_plot) + 1):
        if i == len(rg_plot) or rg_plot[i] != rg_plot[start]:
            if rg_plot[start] in REG_COLORS:
                a.axvspan(d[start], d[min(i, len(d) - 1)], color=REG_COLORS[rg_plot[start]], alpha=0.25, lw=0)
            start = i


fig, ax = plt.subplots(3, 1, figsize=(11, 11), sharex=True, gridspec_kw={"height_ratios": [3, 1.6, 1.4]})
shade(ax[0])
ax[0].plot(d, main["equity"], label=MAIN, lw=2)
if LONG_ONLY in R["runs"]:
    ax[0].plot(d, R["runs"][LONG_ONLY]["equity"], label=LONG_ONLY, lw=1.4)
ax[0].plot(d, R["runs"][GC]["equity"], label=GC, lw=1.2)
ax[0].plot(d, R["runs"][RULE]["equity"], label=RULE, lw=1.0, alpha=0.8)
ax[0].plot(d, np.cumprod(1 + R["bench_ret"]), label=f"{CONFIG['benchmark']} buy & hold", lw=1.2)
ax[0].plot(d, np.cumprod(1 + R["ew_ret"]), label="Equal-weight universe buy & hold", lw=1.2)
ax[0].set_ylabel("growth of 1.0")
ax[0].set_title("TEST split (out-of-sample): equity after costs. Shading = SPY regime")
ax[0].legend(fontsize=8)

for name, eq in ((MAIN, main["equity"]), (GC, R["runs"][GC]["equity"]), (CONFIG["benchmark"], np.cumprod(1 + R["bench_ret"]))):
    ax[1].plot(d, eq / np.maximum.accumulate(eq) - 1, label=name)
ax[1].set_ylabel("drawdown")
ax[1].legend(fontsize=8)

ax[2].plot(d, main["exposure"], color="tab:purple")
ax[2].set_ylabel("gross exposure")
ax[2].set_ylim(0, max(1.05, main["exposure"].max() * 1.05))
plt.tight_layout()
plt.savefig(FIG_DIR / "backtest_test.png", dpi=130)
plt.close()

# 5. Regime performance
rp = REGIME_PERF["test"]
rp = rp[rp["regime"].isin(GROUPS)]
fig, ax = plt.subplots(figsize=(9, 4.2))
pv = rp.pivot(index="regime", columns="series", values="ann_return").reindex(list(GROUPS))
pv.plot(kind="bar", ax=ax)
ax.axhline(0, color="k", lw=0.8)
ax.set_ylabel("annualised return within regime")
ax.set_title("TEST: return by SPY regime group")
plt.xticks(rotation=0)
ax.legend(fontsize=7)
plt.tight_layout()
plt.savefig(FIG_DIR / "regime_performance_test.png", dpi=130)
plt.close()

# 6. Trades example
sym_plot = list(raw_data)[0]
pp = panel[(panel["symbol"] == sym_plot) & (panel["date"] > D_VAL_END)]
fig, ax = plt.subplots(figsize=(11, 4.5))
ax.plot(pp["date"], pp["Close"], lw=1, label="close")
ax.plot(pp["date"], pp["Close"] / (1 + pp["close_ema50"]), lw=1, label="EMA50")
ax.plot(pp["date"], pp["Close"] / (1 + pp["close_sma200"]), lw=1, label="SMA200")
tr_plot = main["trades"]
tr_plot = tr_plot[tr_plot["symbol"] == sym_plot] if len(tr_plot) else tr_plot
for _, t in tr_plot.iterrows():
    ax.axvspan(t["entry_date"], t["exit_date"], color="green" if t["side"] > 0 else "red", alpha=0.12, lw=0)
ax.set_title(f"{sym_plot}: closed trades of the main run on test split (green=long, red=short)")
ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "trades_example.png", dpi=130)
plt.close()

# 7. Label distribution
fig, ax = plt.subplots(figsize=(7, 3.8))
(dist / dist.sum() * 100).plot(kind="bar", ax=ax)
ax.set_ylabel("% of samples")
ax.set_title("Label distribution across splits")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(FIG_DIR / "label_distribution.png", dpi=130)
plt.close()

log_event("✓ All 7 figures generated and saved to outputs/sp03_trend_following/figures/.")

# ----------------------------------------------------------------------------
# 11. Save deliverables & artifacts
# ----------------------------------------------------------------------------
log_event("Serializing policy deliverables and artifacts...")


def to_py(o):
    if isinstance(o, pd.DataFrame):
        return to_py(o.reset_index().to_dict(orient="records"))
    if isinstance(o, dict):
        return {str(k): to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_py(v) for v in o]
    if isinstance(o, np.ndarray):
        return to_py(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp,)) or hasattr(o, "isoformat"):
        return str(o)
    return o


# Save primary model artifact bundle
policy.save(ART_DIR)


def strip_pred(c):
    return {k: v for k, v in c.items() if k != "pred"}


evaluation = {
    "model": "SP-03 Trend-Following Policy",
    "label_source": LABEL_SOURCE,
    "label_warning": policy_config["label_note"],
    "scores_interpretation": "Classification scores measure imitation of a rule-derived label set (strategy imitation), not human behaviour and not profitability.",
    "disclaimer": "Research and paper-trading system only. Backtest numbers are one historical path and are not evidence of future profitability.",
    "label_definition": policy_config["label_definition"],
    "regime_definition": CONFIG["regime"],
    "data": policy_config["data"],
    "n_samples": {k: int(len(v["y"])) for k, v in SAMPLES.items()},
    "label_distribution": dist.to_dict(),
    "class_weights": dict(zip(ACTION_NAMES, CLASS_WEIGHTS.tolist())),
    "classification": {
        "validation": strip_pred(CLS["val"]),
        "test": strip_pred(CLS["test"]),
        "test_uncalibrated": strip_pred(CLS_UNCAL_TEST)
    },
    "classification_by_regime": {k: v.to_dict(orient="index") for k, v in REG_CLS.items()},
    "backtest_assumptions": {
        "execution": "decision at close t, fill at open t+1",
        "fee_bps": CONFIG["fee_bps"],
        "slippage_bps": CONFIG["slippage_bps"],
        "short_borrow_bps_annual": CONFIG["short_borrow_bps_annual"],
        "risk_free_annual": CONFIG["risk_free_annual"],
        "allow_short": CONFIG["allow_short"],
        "initial_capital": CONFIG["initial_capital"],
        "position_fraction": CONFIG["position_fraction"],
        "max_position_size": CONFIG["max_position_size"],
        "max_gross_exposure": CONFIG["max_gross_exposure"],
        "min_trade_fraction": CONFIG["min_trade_fraction"],
        "baseline": "SMA50/SMA200 golden cross, long-only, same engine and costs"
    },
    "backtest": {s: BT_TABLE[s].to_dict(orient="index") for s in ("val", "test")},
    "backtest_by_spy_regime": {s: REGIME_PERF[s].to_dict(orient="records") for s in ("val", "test")},
    "trades_by_entry_regime": {s: TRADE_REGIME[s].to_dict(orient="index") for s in ("val", "test")},
    "failure_analysis_test": {
        "drawdown_episodes": {k: v.to_dict(orient="records") for k, v in FAIL["drawdown_episodes"].items()},
        "calendar_years": FAIL["calendar_years"].to_dict(),
        "worst_21d_return": FAIL["worst_21d"],
        "whipsaw": FAIL["whipsaw"],
        "worst_trades": FAIL["worst_trades"].to_dict(orient="records") if FAIL["worst_trades"] is not None else None
    },
    "forward_return_by_regime_test": exec_table.to_dict(orient="index"),
    "training_history": history_df.to_dict(orient="records"),
    "best_epoch": BEST_EPOCH,
}
(ART_DIR / "evaluation_metrics.json").write_text(json.dumps(to_py(evaluation), indent=2))

# Equity curve CSV
curves = []
for split in ("val", "test"):
    R_ = BT_RESULTS[split]
    m_ = R_["runs"][MAIN]
    rg_ = bench_regime.reindex(BT[split]["dates"][:-1]).to_numpy()
    df_ = pd.DataFrame({
        "date": R_["dates"], "split": split, "strategy_return": m_["ret"], "strategy_equity": m_["equity"],
        "benchmark_return": R_["bench_ret"], "benchmark_equity": np.cumprod(1 + R_["bench_ret"]),
        "equal_weight_bh_equity": np.cumprod(1 + R_["ew_ret"]), "golden_cross_equity": R_["runs"][GC]["equity"],
        "trend_rule_equity": R_["runs"][RULE]["equity"], "gross_exposure": m_["exposure"], "turnover": m_["turnover"],
        "spy_regime_prev_close": [REGIME_NAMES[int(v)] if v == v and v >= 0 else "unknown" for v in rg_]
    })
    if LONG_ONLY in R_["runs"]:
        df_["long_only_equity"] = R_["runs"][LONG_ONLY]["equity"]
    curves.append(df_)
pd.concat(curves, ignore_index=True).to_csv(ART_DIR / "equity_curve.csv", index=False)

# Copy source modules
for fname in ("sp03_features.py", "sp03_model.py"):
    shutil.copy(fname, ART_DIR / fname)

# Round-trip verification
reloaded = TrendFollowingPolicy.load(ART_DIR, DEVICE)
_r = test_rows[:256]
_state = {"sequence": RAW_MAT[_r[:, None] + OFFSETS_NP], "position": 0, "profile": PROFILES["balanced"]}
_a = policy.predict(_state)
_b = reloaded.predict(_state)
assert np.allclose(_a["action_probs"], _b["action_probs"], atol=1e-5), "Reload mismatch in probabilities!"
assert (_a["action"] == _b["action"]).all(), "Reload mismatch in chosen actions!"

_held = {**_state, "position": 1, "unrealized_pnl": 0.05, "holding_bars": 40}
assert np.allclose(policy.predict(_held)["action_probs"], reloaded.predict(_held)["action_probs"], atol=1e-5)
log_event("✓ Round-trip verification passed: saved policy on disk perfectly reproduces in-memory predictions.")

# Verify all required deliverables
EXPECTED_ARTIFACTS = [
    "trend_following_policy.pt",
    "trend_following_config.json",
    "feature_schema.json",
    "preprocessing.pkl",
    "evaluation_metrics.json",
    "equity_curve.csv",
    "training_history.csv",
    "sp03_features.py",
    "sp03_model.py",
    "predict.py",
]
for a in EXPECTED_ARTIFACTS:
    p = ART_DIR / a
    assert p.exists(), f"Missing required deliverable: {a}"
    log_event(f"  Artifact verified: {p.name} ({p.stat().st_size / 1024:.1f} KiB)")

log_event("=" * 80)
log_event("ALL TRAINING & EVALUATION DELIVERABLES SUCCESSFULLY PRODUCED!")
log_event("=" * 80)
