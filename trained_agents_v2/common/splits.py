"""Stage 2 (Phase 5.2): Chronological Data Splitting, Sequence Isolation, Purging, Embargo & Leakage Validation."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_AUDIT_DIR = ROOT / "artifacts" / "ml" / "v2" / "data_audit"
DATASET_DIR = ROOT / "artifacts" / "ml" / "v2" / "datasets"

# Unified V2 Chronological Splits (strictly ordered, with 10-trading-day embargoes)
# Note on exposed period: 2025-10-21..2026-10-23 was previously exposed during Quant/Hybrid V1 audits
# and is explicitly labeled as "final_holdout_previously_exposed_quant_window" (untouched during V2 training/tuning).
V2_SPLIT_SPEC = {
    "version": "2.0.0",
    "max_horizon_bars": 20,      # Maximum forward label horizon across all 5 specialists
    "execution_entry_lag": 1,    # Trade executes at bar t+1 open after signal at bar t close
    "purge_bars": 21,            # H_max + execution_entry_lag = 21 trading bars
    "embargo_bars": 10,          # Explicit embargo gap between splits
    "seq_len": 30,               # Sequence length for sequence models (strictly inside each split)
    "boundaries": {
        "train_raw_start": "2008-01-01",
        "train_end": "2022-12-30",
        "val_raw_start": "2023-01-16",       # >10 trading days after train_end
        "val_end": "2024-09-30",
        "test_raw_start": "2024-10-15",      # >10 trading days after val_end
        "test_end": "2025-10-06",
        "holdout_raw_start": "2025-10-21",   # Previously exposed Quant window (untouched until final evaluation)
        "holdout_end": "2026-10-23",
    },
    # Walk-forward expanding folds for stability validation (using pre-holdout data only)
    "walk_forward_folds": [
        {"fold": 1, "train_end": "2020-12-31", "test_raw_start": "2021-01-18", "test_end": "2021-12-31"},
        {"fold": 2, "train_end": "2021-12-31", "test_raw_start": "2022-01-17", "test_end": "2022-12-30"},
        {"fold": 3, "train_end": "2022-12-30", "test_raw_start": "2023-01-16", "test_end": "2023-12-29"},
        {"fold": 4, "train_end": "2023-12-29", "test_raw_start": "2024-01-15", "test_end": "2024-12-31"},
        {"fold": 5, "train_end": "2024-09-30", "test_raw_start": "2024-10-15", "test_end": "2025-10-06"},
    ],
}


def assign_split_masks(
    dates: pd.Series | pd.DatetimeIndex,
    row_in_sym: pd.Series | np.ndarray,
    sym_dates_group_max_pos: np.ndarray | None = None,
    seq_len: int = 30,
    horizon_bars: int = 20,
    entry_lag: int = 1,
    boundaries: dict[str, str] | None = None,
) -> dict[str, np.ndarray]:
    """Return boolean masks for train / val / test / final_holdout with strict sequence isolation & outcome purging.

    Assumes rows are sorted by (symbol, date) and `row_in_sym` is 0..N_sym-1.
    For a bar at index t within a symbol:
      - Sequence window uses [t - seq_len + 1 .. t], so `seq_start_date` is date at `t - seq_len + 1`.
      - Forward outcome uses [t + entry_lag .. t + entry_lag + horizon_bars], so `outcome_end_date` is date at `t + entry_lag + horizon_bars`.
    Note: To vectorize cleanly across symbols without cross-symbol bleeding, callers should pass per-symbol arrays
    or use `compute_symbol_split_labels(df_sym, ...)`.
    """
    raise NotImplementedError("Use compute_symbol_split_labels(df_sym, ...) per symbol to guarantee zero cross-symbol bleeding.")


def compute_symbol_split_labels(
    dates: pd.Series | pd.DatetimeIndex,
    seq_len: int = 30,
    horizon_bars: int = 20,
    entry_lag: int = 1,
    boundaries: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Compute strictly isolated split assignment and boundary dates for a SINGLE symbol sorted chronologically.

    Returns DataFrame with columns:
      - date
      - seq_start_date: date of bar (t - seq_len + 1)
      - outcome_end_date: date of bar (t + entry_lag + horizon_bars)
      - split: one of {'train', 'val', 'test', 'final_holdout', 'excluded_boundary'}
      - is_previously_exposed_quant_window: bool
    """
    b = boundaries or V2_SPLIT_SPEC["boundaries"]
    dt = pd.DatetimeIndex(pd.to_datetime(dates)).normalize()
    n = len(dt)
    if not dt.is_monotonic_increasing:
        raise ValueError("dates for a symbol must be monotonically increasing")

    s_dt = dt.to_series().reset_index(drop=True)
    seq_start = s_dt.shift(seq_len - 1)
    out_end = s_dt.shift(-(entry_lag + horizon_bars))

    split = np.full(n, "excluded_boundary", dtype=object)

    tr_start = pd.Timestamp(b["train_raw_start"])
    tr_end = pd.Timestamp(b["train_end"])
    va_start = pd.Timestamp(b["val_raw_start"])
    va_end = pd.Timestamp(b["val_end"])
    te_start = pd.Timestamp(b["test_raw_start"])
    te_end = pd.Timestamp(b["test_end"])
    ho_start = pd.Timestamp(b["holdout_raw_start"])
    ho_end = pd.Timestamp(b["holdout_end"])

    # Strict isolation: seq_start >= split_raw_start AND decision_date <= split_end AND outcome_end <= split_end
    m_train = (seq_start >= tr_start) & (s_dt <= tr_end) & (out_end <= tr_end)
    m_val = (seq_start >= va_start) & (s_dt <= va_end) & (out_end <= va_end)
    m_test = (seq_start >= te_start) & (s_dt <= te_end) & (out_end <= te_end)
    # For final holdout (live-like OOS evaluation), outcome_end can extend up to holdout_end
    m_hold = (seq_start >= ho_start) & (s_dt <= ho_end) & (out_end <= ho_end)

    split[m_train.to_numpy()] = "train"
    split[m_val.to_numpy()] = "val"
    split[m_test.to_numpy()] = "test"
    split[m_hold.to_numpy()] = "final_holdout"

    return pd.DataFrame({
        "date": dt,
        "seq_start_date": seq_start.values,
        "outcome_end_date": out_end.values,
        "split": split,
        "is_previously_exposed_quant_window": (dt >= ho_start) & (dt <= ho_end),
    })


def fit_train_preprocessor(X_train: np.ndarray, feature_names: list[str], clip: float = 5.0) -> dict[str, Any]:
    """Fit median imputer and z-score scaler ONLY on training observations."""
    arr = np.asarray(X_train, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr.reshape(-1, arr.shape[-1])
    if arr.shape[1] != len(feature_names):
        raise ValueError(f"Expected {len(feature_names)} features, got {arr.shape[1]}")
    medians = np.nanmedian(arr, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    filled = np.where(np.isfinite(arr), arr, medians[None, :])
    means = np.mean(filled, axis=0)
    stds = np.std(filled, axis=0)
    stds = np.where((stds > 1e-8) & np.isfinite(stds), stds, 1.0)
    return {
        "feature_columns": list(feature_names),
        "median": medians.astype(np.float32).tolist(),
        "mean": means.astype(np.float32).tolist(),
        "std": stds.astype(np.float32).tolist(),
        "clip": float(clip),
        "fit_n_rows": int(arr.shape[0]),
    }


def apply_preprocessor(X: np.ndarray, pre: dict[str, Any]) -> np.ndarray:
    """Apply train-fitted median imputation, z-score scaling, and clipping."""
    arr = np.asarray(X, dtype=np.float32)
    med = np.asarray(pre["median"], dtype=np.float32)
    mean = np.asarray(pre["mean"], dtype=np.float32)
    std = np.asarray(pre["std"], dtype=np.float32)
    clip = float(pre["clip"])
    arr = np.where(np.isfinite(arr), arr, med)
    arr = (arr - mean) / std
    return np.clip(arr, -clip, clip).astype(np.float32)


def validate_splits_and_leakage() -> dict[str, Any]:
    """Run Phase 5.2 split generation & machine-verifiable leakage audit on adjusted_ohlcv_stocks.parquet."""
    DATA_AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(DATASET_DIR / "adjusted_ohlcv_stocks.parquet", columns=["symbol", "date"])
    univ = json.loads((DATA_AUDIT_DIR / "universe_manifest.json").read_text(encoding="utf-8"))
    bench = pd.read_parquet(DATASET_DIR / "benchmark_nifty50.parquet")

    train_syms = set(univ["liquid_nse_training_universe"])
    unseen_syms = set(univ["v1_unseen_cohort_100"])
    eval30_syms = set(univ["stratified_eval_30"])

    # Compute exact trading day gaps on benchmark calendar
    b_dates = pd.DatetimeIndex(bench.index).sort_values()
    b = V2_SPLIT_SPEC["boundaries"]

    def trading_days_between(d1_str: str, d2_str: str) -> int:
        d1, d2 = pd.Timestamp(d1_str), pd.Timestamp(d2_str)
        return int(((b_dates > d1) & (b_dates < d2)).sum())

    embargo_checks = {
        "train_to_val_trading_days": trading_days_between(b["train_end"], b["val_raw_start"]),
        "val_to_test_trading_days": trading_days_between(b["val_end"], b["test_raw_start"]),
        "test_to_holdout_trading_days": trading_days_between(b["test_end"], b["holdout_raw_start"]),
    }

    # Verify per-symbol split isolation across liquid training universe
    sub = panel[panel["symbol"].isin(train_syms)].sort_values(["symbol", "date"])
    split_frames = []
    for sym, grp in sub.groupby("symbol", sort=False):
        s_df = compute_symbol_split_labels(
            grp["date"],
            seq_len=V2_SPLIT_SPEC["seq_len"],
            horizon_bars=V2_SPLIT_SPEC["max_horizon_bars"],
            entry_lag=V2_SPLIT_SPEC["execution_entry_lag"],
            boundaries=b,
        )
        s_df["symbol"] = sym
        split_frames.append(s_df)
    all_s = pd.concat(split_frames, ignore_index=True)

    counts = all_s["split"].value_counts().to_dict()
    stats = {}
    for sp in ["train", "val", "test", "final_holdout", "excluded_boundary"]:
        part = all_s[all_s["split"] == sp]
        if len(part) > 0:
            stats[sp] = {
                "rows": int(len(part)),
                "symbols": int(part["symbol"].nunique()),
                "min_seq_start": str(pd.Timestamp(part["seq_start_date"].min()).date()) if part["seq_start_date"].notna().any() else None,
                "min_decision_date": str(pd.Timestamp(part["date"].min()).date()),
                "max_decision_date": str(pd.Timestamp(part["date"].max()).date()),
                "max_outcome_end": str(pd.Timestamp(part["outcome_end_date"].max()).date()) if part["outcome_end_date"].notna().any() else None,
            }
        else:
            stats[sp] = {"rows": 0}

    # Strict leakage checks
    checks = {}
    checks["train_outcome_before_val_seq"] = (
        stats["train"]["max_outcome_end"] < stats["val"]["min_seq_start"]
    )
    checks["val_outcome_before_test_seq"] = (
        stats["val"]["max_outcome_end"] < stats["test"]["min_seq_start"]
    )
    checks["test_outcome_before_holdout_seq"] = (
        stats["test"]["max_outcome_end"] < stats["holdout"]["min_seq_start"] if "holdout" in stats else
        stats["test"]["max_outcome_end"] < stats["final_holdout"]["min_seq_start"]
    )
    checks["embargo_min_5_days"] = all(v >= 5 for v in embargo_checks.values())
    checks["zero_overlap_train_vs_unseen_100"] = (len(train_syms.intersection(unseen_syms)) == 0)
    checks["sp03_29bar_overlap_eliminated"] = (
        stats["val"]["min_seq_start"] >= b["val_raw_start"] and
        stats["test"]["min_seq_start"] >= b["test_raw_start"] and
        stats["final_holdout"]["min_seq_start"] >= b["holdout_raw_start"]
    )

    all_passed = all(checks.values())

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "split_spec": V2_SPLIT_SPEC,
        "embargo_trading_days": embargo_checks,
        "split_statistics_liquid_universe": stats,
        "universe_counts": {
            "liquid_training_universe": len(train_syms),
            "unseen_cohort_100": len(unseen_syms),
            "stratified_eval_30": len(eval30_syms),
        },
        "exposed_window_disclosure": {
            "window": "2025-10-21 to 2026-10-23",
            "status": "final_holdout_previously_exposed_quant_window",
            "honest_labeling": "Previously inspected during Quant/Hybrid V1 audits; kept untouched during all V2 training, tuning, and calibration, and evaluated once at the end alongside strictly unexposed Test (2024-10-15..2025-10-06) and Unseen 100-stock cohort.",
        },
    }

    leakage = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "checks": checks,
        "all_passed": all_passed,
        "gate_5_2_status": "PASS" if all_passed else "FAIL",
    }

    (DATA_AUDIT_DIR / "chronological_split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (DATA_AUDIT_DIR / "leakage_validation.json").write_text(json.dumps(leakage, indent=2), encoding="utf-8")
    print("Phase 5.2 Leakage Audit:", json.dumps(leakage, indent=2))
    return leakage


if __name__ == "__main__":
    validate_splits_and_leakage()
