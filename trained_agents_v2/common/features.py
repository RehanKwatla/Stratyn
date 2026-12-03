"""Stage 4 (Phase 5.4): Causal V2 Feature Engineering, Specialist Views & Causality Audit.

All features use corporate-action-adjusted OHLCV (adj_open, adj_high, adj_low, adj_close, adj_volume)
and NIFTY 50 adjusted benchmark. Every feature at bar t depends ONLY on bars <= t.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / "artifacts" / "ml" / "v2" / "datasets"
FEAT_DIR = ROOT / "artifacts" / "ml" / "v2" / "feature_engineering"

SHARED_FEATURES = [
    # Returns
    "ret_1", "logret_1", "ret_3", "ret_5", "ret_10", "ret_20", "ret_60",
    # Oscillators
    "rsi_14", "macd_pct", "macd_hist_pct",
    # Moving averages
    "close_ema20", "close_ema50", "ema20_ema50", "close_sma200", "sma50_sma200",
    # Trend strength
    "adx_14", "di_diff",
    # Volatility
    "atr_pct", "rv_20", "rv_60",
    # Volume & Liquidity
    "vol_ratio_20", "vol_z_60", "log_turnover_20", "zero_vol_frac_20",
    # Candle structure
    "hl_range", "gap_open", "close_loc",
    # Benchmark & Relative Strength
    "rel_strength_5", "rel_strength_20", "rel_strength_60", "bench_ret_20", "bench_rv_20", "beta_60",
]

SP01_EXTRA = [
    "mom_accel_5_20", "mom_sharpe_20", "mom_sharpe_60", "up_days_frac_20",
    "dist_high_60", "vol_confirmed_mom", "bench_ret_60",
]

SP02_EXTRA = [
    "bb_pos_20", "bb_width_20", "zscore_10", "zscore_20", "zscore_60",
    "rsi_5", "atr_dislocation_20", "cum_ret_3_rev", "ac1_20",
]

SP03_EXTRA = [
    "sma20_slope_5", "sma50_slope_10", "sma200_slope_20", "drawdown_60", "drawdown_252",
    "efficiency_ratio_20", "trend_r2_60", "trend_slope_60", "donchian_pos_55", "vol_trend_20_60",
]

SP04_EXTRA = [
    "brk_dist_high_20_prev", "brk_dist_low_20_prev", "brk_dist_high_55_prev", "brk_dist_low_55_prev",
    "brk_range_width_20", "brk_range_width_55", "brk_compression_10_50", "brk_atr_ratio_5_20",
    "brk_bar_range_atr", "brk_vol_surge_20", "brk_vol_surge_50", "brk_up_flag_20", "brk_down_flag_20",
]

SP05_EXTRA = [
    "atr_pct_pctile_252", "rv20_pctile_252", "dd_from_high_60", "dd_from_high_252", "maxdd_60",
    "gap_abs_atr", "abnormal_ret_z", "range_z", "down_vol_20", "skew_20",
    "bench_dd_60", "bench_rv20_pctile_252",
]

SPECIALIST_FEATURES = {
    "SP-01": SHARED_FEATURES + SP01_EXTRA,
    "SP-02": SHARED_FEATURES + SP02_EXTRA,
    "SP-03": SHARED_FEATURES + SP03_EXTRA,
    "SP-04": SHARED_FEATURES + SP04_EXTRA,
    "SP-05": SHARED_FEATURES + SP05_EXTRA,
}

ALL_FEATURE_COLUMNS = sorted(set().union(*SPECIALIST_FEATURES.values()))
WARMUP_BARS = 280


def _wilder(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def _rsi(close: pd.Series, n: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    rs = _wilder(gain, n) / _wilder(loss, n).replace(0.0, np.nan)
    return 100.0 - 100.0 / (1.0 + rs)


def _true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev = close.shift(1)
    return pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)


def _adx_di(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14):
    up = high.diff()
    down = -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=high.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=high.index)
    atr = _wilder(_true_range(high, low, close), n).replace(0.0, np.nan)
    plus_di = 100.0 * _wilder(plus_dm, n) / atr
    minus_di = 100.0 * _wilder(minus_dm, n) / atr
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    return _wilder(dx, n), plus_di, minus_di


def _rolling_pctile_rank(s: pd.Series, n: int) -> pd.Series:
    arr = s.to_numpy(dtype=np.float64)
    out = np.full(len(arr), np.nan, dtype=np.float64)
    if len(arr) >= n:
        win = np.lib.stride_tricks.sliding_window_view(arr, n)
        valid = np.all(np.isfinite(win), axis=1)
        last = win[:, -1:]
        pct = np.mean(win <= last, axis=1)
        out[n - 1:] = np.where(valid, pct, np.nan)
    return pd.Series(out, index=s.index)


def _rolling_maxdd(c: pd.Series, n: int) -> pd.Series:
    arr = c.to_numpy(dtype=np.float64)
    out = np.full(len(arr), np.nan, dtype=np.float64)
    if len(arr) >= n:
        win = np.lib.stride_tricks.sliding_window_view(arr, n)
        run_max = np.maximum.accumulate(win, axis=1)
        dd = np.min(win / run_max - 1.0, axis=1)
        out[n - 1:] = dd
    return pd.Series(out, index=c.index)


def _rolling_linreg_slope_r2(log_c: pd.Series, n: int = 60):
    arr = log_c.to_numpy(dtype=np.float64)
    slope = np.full(len(arr), np.nan, dtype=np.float64)
    r2 = np.full(len(arr), np.nan, dtype=np.float64)
    if len(arr) >= n:
        x = np.arange(n, dtype=np.float64)
        xm = x - x.mean()
        x_ss = np.sum(xm ** 2)
        win = np.lib.stride_tricks.sliding_window_view(arr, n)
        ym = win - np.mean(win, axis=1, keepdims=True)
        y_ss = np.sum(ym ** 2, axis=1)
        xy = np.sum(ym * xm[None, :], axis=1)
        b = xy / x_ss
        slope[n - 1:] = b * 252.0
        with np.errstate(divide="ignore", invalid="ignore"):
            r2_vals = (xy ** 2) / (x_ss * np.where(y_ss > 1e-12, y_ss, np.nan))
        r2[n - 1:] = np.clip(np.where(np.isfinite(r2_vals), r2_vals, 0.0), 0.0, 1.0)
    return pd.Series(slope, index=log_c.index), pd.Series(r2, index=log_c.index)


def build_benchmark_context_features(bench_df: pd.DataFrame) -> pd.DataFrame:
    """Precompute causal benchmark features once across the benchmark calendar."""
    b = bench_df.sort_index().copy()
    bc = b["adj_close"].astype(float)
    bo = b["adj_open"].astype(float)
    logret = np.log(bc / bc.shift(1))
    bf = pd.DataFrame(index=b.index)
    bf["bench_close"] = bc
    bf["bench_open"] = bo
    bf["bench_logret_1"] = logret
    bf["bench_ret_5"] = bc / bc.shift(5) - 1.0
    bf["bench_ret_20"] = bc / bc.shift(20) - 1.0
    bf["bench_ret_60"] = bc / bc.shift(60) - 1.0
    bf["bench_rv_20"] = logret.rolling(20).std() * np.sqrt(252.0)
    bf["bench_dd_60"] = bc / bc.rolling(60).max() - 1.0
    bf["bench_rv20_pctile_252"] = _rolling_pctile_rank(bf["bench_rv_20"], 252)
    bf["bench_ema20"] = bc.ewm(span=20, adjust=False, min_periods=20).mean()
    bf["bench_ema50"] = bc.ewm(span=50, adjust=False, min_periods=50).mean()
    return bf


def build_all_v2_features(
    df_sym: pd.DataFrame,
    bench_feats: pd.DataFrame,
) -> pd.DataFrame:
    """Compute all causal V2 features for ONE symbol sorted chronologically by date.

    Requires columns: date, adj_open, adj_high, adj_low, adj_close, adj_volume, close, volume.
    """
    d = df_sym.sort_values("date").reset_index(drop=True)
    dt = pd.DatetimeIndex(pd.to_datetime(d["date"])).normalize()
    o = d["adj_open"].astype(float)
    h = d["adj_high"].astype(float)
    l = d["adj_low"].astype(float)
    c = d["adj_close"].astype(float)
    v = d["adj_volume"].astype(float)
    raw_c = d["close"].astype(float)

    f = pd.DataFrame({"date": d["date"]})
    log_c = np.log(c)
    lr1 = log_c.diff()
    ret1 = c / c.shift(1) - 1.0

    # Shared Base
    f["ret_1"] = ret1
    f["logret_1"] = lr1
    for n in (3, 5, 10, 20, 60):
        f[f"ret_{n}"] = c / c.shift(n) - 1.0

    f["rsi_14"] = _rsi(c, 14)
    ema12 = c.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = c.ewm(span=26, adjust=False, min_periods=26).mean()
    macd = ema12 - ema26
    macd_sig = macd.ewm(span=9, adjust=False, min_periods=9).mean()
    f["macd_pct"] = macd / c
    f["macd_hist_pct"] = (macd - macd_sig) / c

    ema20 = c.ewm(span=20, adjust=False, min_periods=20).mean()
    ema50 = c.ewm(span=50, adjust=False, min_periods=50).mean()
    sma20 = c.rolling(20).mean()
    sma50 = c.rolling(50).mean()
    sma200 = c.rolling(200).mean()
    f["close_ema20"] = c / ema20 - 1.0
    f["close_ema50"] = c / ema50 - 1.0
    f["ema20_ema50"] = ema20 / ema50 - 1.0
    f["close_sma200"] = c / sma200 - 1.0
    f["sma50_sma200"] = sma50 / sma200 - 1.0

    adx, plus_di, minus_di = _adx_di(h, l, c, 14)
    f["adx_14"] = adx
    f["di_diff"] = plus_di - minus_di

    tr = _true_range(h, l, c)
    atr14 = _wilder(tr, 14)
    atr5 = _wilder(tr, 5)
    atr20 = _wilder(tr, 20)
    f["atr_pct"] = atr14 / c
    f["rv_20"] = lr1.rolling(20).std() * np.sqrt(252.0)
    f["rv_60"] = lr1.rolling(60).std() * np.sqrt(252.0)

    vz = v.where(v > 0)
    f["vol_ratio_20"] = vz / vz.rolling(20).mean()
    f["vol_z_60"] = (vz - vz.rolling(60).mean()) / vz.rolling(60).std().replace(0.0, np.nan)
    turnover = (raw_c * v).clip(lower=0.0)
    f["log_turnover_20"] = np.log1p(turnover.rolling(20).median().fillna(0.0))
    f["zero_vol_frac_20"] = (v <= 0).astype(float).rolling(20).mean()

    f["hl_range"] = (h - l) / c
    f["gap_open"] = o / c.shift(1) - 1.0
    f["close_loc"] = (c - l) / (h - l).replace(0.0, np.nan)

    # Benchmark alignment (causal past-only ffill limit=3)
    bf_aligned = bench_feats.reindex(dt).ffill(limit=3).reset_index(drop=True)
    f["rel_strength_5"] = f["ret_5"] - bf_aligned["bench_ret_5"]
    f["rel_strength_20"] = f["ret_20"] - bf_aligned["bench_ret_20"]
    f["rel_strength_60"] = f["ret_60"] - bf_aligned["bench_ret_60"]
    f["bench_ret_20"] = bf_aligned["bench_ret_20"]
    f["bench_rv_20"] = bf_aligned["bench_rv_20"]
    f["bench_ret_60"] = bf_aligned["bench_ret_60"]

    b_lr = bf_aligned["bench_logret_1"]
    cov60 = lr1.rolling(60).cov(b_lr)
    bvar60 = b_lr.rolling(60).var().replace(0.0, np.nan)
    f["beta_60"] = (cov60 / bvar60).clip(-3.0, 5.0)

    # SP-01 Momentum extras
    f["mom_accel_5_20"] = f["ret_5"] - f["ret_20"] / 4.0
    f["mom_sharpe_20"] = (f["ret_20"] / (f["rv_20"] * np.sqrt(20.0 / 252.0)).clip(lower=0.015)).clip(-5.0, 5.0)
    f["mom_sharpe_60"] = (f["ret_60"] / (f["rv_60"] * np.sqrt(60.0 / 252.0)).clip(lower=0.025)).clip(-5.0, 5.0)
    f["up_days_frac_20"] = (ret1 > 0).astype(float).rolling(20).mean()
    f["dist_high_60"] = c / c.rolling(60).max() - 1.0
    f["vol_confirmed_mom"] = f["ret_10"] * f["vol_ratio_20"].clip(0.0, 3.0)

    # SP-02 Mean Reversion extras
    std20 = c.rolling(20).std().replace(0.0, np.nan)
    std10 = c.rolling(10).std().replace(0.0, np.nan)
    std60 = c.rolling(60).std().replace(0.0, np.nan)
    f["bb_pos_20"] = (c - sma20) / (2.0 * std20)
    f["bb_width_20"] = (4.0 * std20) / sma20
    f["zscore_10"] = (c - c.rolling(10).mean()) / std10
    f["zscore_20"] = (c - sma20) / std20
    f["zscore_60"] = (c - c.rolling(60).mean()) / std60
    f["rsi_5"] = _rsi(c, 5)
    f["atr_dislocation_20"] = (c - ema20) / atr14.replace(0.0, np.nan)
    f["cum_ret_3_rev"] = -f["ret_3"]
    f["ac1_20"] = ret1.rolling(20).corr(ret1.shift(1)).clip(-1.0, 1.0)

    # SP-03 Trend Following extras
    f["sma20_slope_5"] = sma20 / sma20.shift(5) - 1.0
    f["sma50_slope_10"] = sma50 / sma50.shift(10) - 1.0
    f["sma200_slope_20"] = sma200 / sma200.shift(20) - 1.0
    f["drawdown_60"] = f["dist_high_60"]
    f["drawdown_252"] = c / c.rolling(252).max() - 1.0
    net_move_20 = (c - c.shift(20)).abs()
    path_20 = c.diff().abs().rolling(20).sum().replace(0.0, np.nan)
    f["efficiency_ratio_20"] = (net_move_20 / path_20).clip(0.0, 1.0)
    slope60, r2_60 = _rolling_linreg_slope_r2(log_c, 60)
    f["trend_slope_60"] = slope60.clip(-5.0, 5.0)
    f["trend_r2_60"] = r2_60
    h55 = h.rolling(55).max()
    l55 = l.rolling(55).min()
    f["donchian_pos_55"] = ((c - l55) / (h55 - l55).replace(0.0, np.nan)).clip(0.0, 1.0)
    f["vol_trend_20_60"] = (f["rv_20"] / f["rv_60"].replace(0.0, np.nan)).clip(0.0, 5.0)

    # SP-04 Breakout extras (strictly prior reference range shift(1))
    h20_prev = h.shift(1).rolling(20).max()
    l20_prev = l.shift(1).rolling(20).min()
    h55_prev = h.shift(1).rolling(55).max()
    l55_prev = l.shift(1).rolling(55).min()
    f["brk_dist_high_20_prev"] = c / h20_prev - 1.0
    f["brk_dist_low_20_prev"] = c / l20_prev - 1.0
    f["brk_dist_high_55_prev"] = c / h55_prev - 1.0
    f["brk_dist_low_55_prev"] = c / l55_prev - 1.0
    f["brk_range_width_20"] = (h20_prev - l20_prev) / c
    f["brk_range_width_55"] = (h55_prev - l55_prev) / c
    rw10 = (h.shift(1).rolling(10).max() - l.shift(1).rolling(10).min()) / c
    rw50 = ((h.shift(1).rolling(50).max() - l.shift(1).rolling(50).min()) / c).replace(0.0, np.nan)
    f["brk_compression_10_50"] = (rw10 / rw50).clip(0.0, 2.0)
    f["brk_atr_ratio_5_20"] = (atr5 / atr20.replace(0.0, np.nan)).clip(0.0, 5.0)
    atr_prev = atr14.shift(1).replace(0.0, np.nan)
    f["brk_bar_range_atr"] = ((h - l) / atr_prev).clip(0.0, 20.0)
    f["brk_vol_surge_20"] = (vz / vz.shift(1).rolling(20).mean()).clip(0.0, 20.0)
    f["brk_vol_surge_50"] = (vz / vz.shift(1).rolling(50).mean()).clip(0.0, 20.0)
    f["brk_up_flag_20"] = (c > h20_prev).astype(float)
    f["brk_down_flag_20"] = (c < l20_prev).astype(float)

    # SP-05 Risk extras
    f["atr_pct_pctile_252"] = _rolling_pctile_rank(f["atr_pct"], 252)
    f["rv20_pctile_252"] = _rolling_pctile_rank(f["rv_20"], 252)
    f["dd_from_high_60"] = f["dist_high_60"]
    f["dd_from_high_252"] = f["drawdown_252"]
    f["maxdd_60"] = _rolling_maxdd(c, 60)
    f["gap_abs_atr"] = ((o - c.shift(1)).abs() / atr_prev).clip(0.0, 50.0)
    sd60_ret = ret1.shift(1).rolling(60).std().replace(0.0, np.nan)
    f["abnormal_ret_z"] = (ret1 / sd60_ret).clip(-25.0, 25.0)
    hl = (h - l) / c
    f["range_z"] = ((hl - hl.shift(1).rolling(60).mean()) / hl.shift(1).rolling(60).std().replace(0.0, np.nan)).clip(-25.0, 25.0)
    f["down_vol_20"] = np.sqrt((np.minimum(ret1, 0.0) ** 2).rolling(20).mean()) * np.sqrt(252.0)
    f["skew_20"] = ret1.rolling(20).skew().clip(-5.0, 5.0)
    f["bench_dd_60"] = bf_aligned["bench_dd_60"]
    f["bench_rv20_pctile_252"] = bf_aligned["bench_rv20_pctile_252"]

    # Attach causal benchmark regime helper columns (not in ALL_FEATURE_COLUMNS)
    f["regime_mkt_dir"] = np.where(
        (bf_aligned["bench_ret_20"] > 0.02) & (bf_aligned["bench_ret_60"] > 0.02) & (bf_aligned["bench_ema20"] > bf_aligned["bench_ema50"]),
        "Bullish",
        np.where(
            (bf_aligned["bench_ret_20"] < -0.02) & (bf_aligned["bench_ret_60"] < -0.02) & (bf_aligned["bench_ema20"] < bf_aligned["bench_ema50"]),
            "Bearish",
            np.where((bf_aligned["bench_ret_20"].abs() <= 0.02) & (bf_aligned["bench_ret_60"].abs() <= 0.04), "Sideways", "Transition"),
        ),
    )
    f["regime_vol"] = np.where(
        bf_aligned["bench_rv20_pctile_252"] < 0.33, "Low",
        np.where(bf_aligned["bench_rv20_pctile_252"] > 0.67, "High", "Medium"),
    )
    f["regime_trend"] = np.where(
        (f["adx_14"] >= 25) & (f["efficiency_ratio_20"] >= 0.35), "Strong trend",
        np.where((f["adx_14"] < 18) & (f["efficiency_ratio_20"] < 0.25), "No meaningful trend", "Weak trend"),
    )
    f["regime_behaviour"] = np.where(
        (f["brk_atr_ratio_5_20"] >= 1.20) & ((f["brk_up_flag_20"] > 0) | (f["brk_down_flag_20"] > 0)), "Breakout / expansion",
        np.where((f["ac1_20"] > 0.05) & (f["adx_14"] >= 22), "Trending",
                 np.where((f["ac1_20"] < -0.05) & (f["adx_14"] < 22), "Mean-reverting", "Unstable / transition")),
    )

    f[ALL_FEATURE_COLUMNS] = f[ALL_FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)
    return f


def run_feature_causality_audit() -> dict[str, Any]:
    """Verify strict feature causality via future-perturbation test and save feature_dictionary + audit."""
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(DATASET_DIR / "adjusted_ohlcv_stocks.parquet")
    bench = pd.read_parquet(DATASET_DIR / "benchmark_nifty50.parquet")
    bf = build_benchmark_context_features(bench)

    sym0 = "RELIANCE"
    g0 = panel[panel["symbol"] == sym0].sort_values("date").reset_index(drop=True)
    f0 = build_all_v2_features(g0, bf)

    # Perturb stock OHLCV AND benchmark from index `cut` onward
    cut = len(g0) // 2
    g_mod = g0.copy()
    g_mod.loc[cut:, ["adj_open", "adj_high", "adj_low", "adj_close", "close"]] *= 2.0
    g_mod.loc[cut:, ["adj_volume", "volume"]] *= 3.0
    cut_date = pd.Timestamp(g0.loc[cut, "date"])
    bench_mod = bench.copy()
    bench_mod.loc[bench_mod.index >= cut_date, ["adj_open", "adj_close"]] *= 1.5
    bf_mod = build_benchmark_context_features(bench_mod)

    f_mod = build_all_v2_features(g_mod, bf_mod)
    pre_slice = f0.loc[:cut - 1, ALL_FEATURE_COLUMNS]
    pre_mod = f_mod.loc[:cut - 1, ALL_FEATURE_COLUMNS]
    diff = (pre_slice - pre_mod).abs().max().max()
    max_abs_diff = float(0.0 if pd.isna(diff) else diff)
    # Also verify nan masks match identically before cut
    nan_mismatch = int((pre_slice.isna() != pre_mod.isna()).sum().sum())

    audit = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "test_symbol": sym0,
        "perturbation_cut_date": str(cut_date.date()),
        "total_unique_features": len(ALL_FEATURE_COLUMNS),
        "max_abs_diff_before_cut": max_abs_diff,
        "nan_mask_mismatches_before_cut": nan_mismatch,
        "passes_strict_causality": (max_abs_diff == 0.0 and nan_mismatch == 0),
        "gate_5_4_causality": "PASS" if (max_abs_diff == 0.0 and nan_mismatch == 0) else "FAIL",
    }

    fdict = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "shared_features": SHARED_FEATURES,
        "specialist_extras": {
            "SP-01": {"features": SP01_EXTRA, "rationale": "Momentum acceleration, risk-adjusted momentum, path smoothness, 60d high proximity, volume-confirmed momentum"},
            "SP-02": {"features": SP02_EXTRA, "rationale": "Bollinger dislocation, multi-window z-scores, short-term RSI-5, ATR stretch, short-term snapback, return autocorrelation"},
            "SP-03": {"features": SP03_EXTRA, "rationale": "Multi-horizon MA slopes, 60/252d drawdowns, Kaufman ER, 60d linear trend R^2 & slope, Donchian(55), vol regime stability"},
            "SP-04": {"features": SP04_EXTRA, "rationale": "Strictly prior (shift 1) 20/55d breakout levels, range width, 10/50 compression squeeze, ATR expansion, volume surge"},
            "SP-05": {"features": SP05_EXTRA, "rationale": "252d vol percentiles, drawdowns, gap shock, abnormal return/range z-scores, downside vol, skewness, NIFTY 50 stress"},
        },
        "specialist_feature_counts": {k: len(v) for k, v in SPECIALIST_FEATURES.items()},
        "specialist_feature_lists": SPECIALIST_FEATURES,
    }

    (FEAT_DIR / "feature_causality_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    (FEAT_DIR / "feature_dictionary.json").write_text(json.dumps(fdict, indent=2), encoding="utf-8")
    print("Phase 5.4 Feature Causality Audit:", json.dumps(audit, indent=2))
    return audit


if __name__ == "__main__":
    run_feature_causality_audit()
