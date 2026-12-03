"""Build and cache the clean, strictly causal V2 feature + economic target + split panel."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from trained_agents_v2.common.features import (
    ALL_FEATURE_COLUMNS,
    WARMUP_BARS,
    build_all_v2_features,
    build_benchmark_context_features,
)
from trained_agents_v2.common.splits import V2_SPLIT_SPEC, compute_symbol_split_labels
from trained_agents_v2.common.targets import compute_common_economic_outcomes

ROOT = Path(__file__).resolve().parents[2]
DATA_AUDIT_DIR = ROOT / "artifacts" / "ml" / "v2" / "data_audit"
DATASET_DIR = ROOT / "artifacts" / "ml" / "v2" / "datasets"


def build_v2_panel(n_train_syms: int = 300, seed: int = 42) -> Path:
    t0 = time.time()
    univ = json.loads((DATA_AUDIT_DIR / "universe_manifest.json").read_text(encoding="utf-8"))
    bench = pd.read_parquet(DATASET_DIR / "benchmark_nifty50.parquet")
    bf = build_benchmark_context_features(bench)

    unseen_100 = set(univ["v1_unseen_cohort_100"])
    blue12 = set(univ["bluechips_12"])
    top20 = set(univ["top20_bluechips"])
    p27_6 = set(univ["phase27_stocks_6"])
    eval30 = set(univ["stratified_eval_30"])
    liq_all = [s for s in univ["liquid_nse_training_universe"] if s not in unseen_100]

    # Deterministic stratified selection of n_train_syms from liquid_nse_training_universe
    # Always include top20 + p27_6 + (eval30 - unseen_100) in train_pool
    core_train = sorted((top20 | p27_6 | eval30) - unseen_100)
    rem_pool = [s for s in liq_all if s not in core_train]
    rng = np.random.default_rng(seed)
    need = max(0, n_train_syms - len(core_train))
    extra = sorted(rng.choice(rem_pool, size=min(need, len(rem_pool)), replace=False).tolist())
    train_pool = sorted(core_train + extra)
    train_pool_set = set(train_pool)

    all_syms = sorted(train_pool_set | unseen_100 | eval30 | p27_6)
    print(f"Building V2 panel for {len(all_syms)} symbols ({len(train_pool)} train pool, {len(unseen_100)} unseen_100)...", flush=True)

    raw_panel = pd.read_parquet(DATASET_DIR / "adjusted_ohlcv_stocks.parquet")
    raw_panel = raw_panel[raw_panel["symbol"].isin(all_syms)].sort_values(["symbol", "date"]).reset_index(drop=True)

    frames = []
    for idx, (sym, grp) in enumerate(raw_panel.groupby("symbol", sort=False), start=1):
        grp = grp.sort_values("date").reset_index(drop=True)
        if len(grp) <= WARMUP_BARS + 60:
            continue
        f = build_all_v2_features(grp, bf)
        t = compute_common_economic_outcomes(grp, bench)
        sp = compute_symbol_split_labels(
            grp["date"],
            seq_len=V2_SPLIT_SPEC["seq_len"],
            horizon_bars=V2_SPLIT_SPEC["max_horizon_bars"],
            entry_lag=V2_SPLIT_SPEC["execution_entry_lag"],
            boundaries=V2_SPLIT_SPEC["boundaries"],
        )

        # Merge cleanly on index (identical length & date order)
        df = pd.DataFrame({
            "symbol": sym,
            "date": pd.to_datetime(grp["date"]).dt.normalize(),
            "adj_open": grp["adj_open"].astype(np.float32),
            "adj_high": grp["adj_high"].astype(np.float32),
            "adj_low": grp["adj_low"].astype(np.float32),
            "adj_close": grp["adj_close"].astype(np.float32),
            "adj_volume": grp["adj_volume"].astype(np.float32),
            "is_zero_volume": grp["is_zero_volume"].astype(bool),
            "split": sp["split"].astype(str),
            "seq_start_date": sp["seq_start_date"],
            "outcome_end_date": sp["outcome_end_date"],
            "is_previously_exposed_quant_window": sp["is_previously_exposed_quant_window"].astype(bool),
            "in_train_pool": sym in train_pool_set,
            "in_unseen_100": sym in unseen_100,
            "in_eval_30": sym in eval30,
            "in_bluechips_12": sym in blue12,
            "in_phase27_6": sym in p27_6,
            "regime_mkt_dir": f["regime_mkt_dir"].astype(str),
            "regime_vol": f["regime_vol"].astype(str),
            "regime_trend": f["regime_trend"].astype(str),
            "regime_behaviour": f["regime_behaviour"].astype(str),
        })

        t_cols = [c for c in t.columns if c != "date"]
        df = pd.concat(
            [df, f[ALL_FEATURE_COLUMNS].astype(np.float32), t[t_cols].astype(np.float32)],
            axis=1,
        )

        # Drop only initial pre-2007-10-01 or pre-warmup rows before NIFTY 50 exists
        df = df[df["date"] >= pd.Timestamp("2007-11-01")].reset_index(drop=True)
        if len(df) > 100:
            frames.append(df)

        if idx % 100 == 0 or idx == len(all_syms):
            print(f"  Processed {idx}/{len(all_syms)} symbols ({time.time()-t0:.1f}s)", flush=True)

    panel = pd.concat(frames, ignore_index=True).sort_values(["symbol", "date"]).reset_index(drop=True)
    # Recompute liquidity tertile causally cross-sectionally per date on log_turnover_20
    panel["regime_liquidity"] = (
        panel.groupby("date")["log_turnover_20"]
        .transform(lambda x: pd.qcut(x.rank(method="first"), q=3, labels=["Low", "Medium", "High"]) if len(x) >= 6 else "Medium")
        .astype(str)
    )

    out_path = DATASET_DIR / "v2_panel_master.parquet"
    panel.to_parquet(out_path, index=False)

    # Save panel metadata
    meta = {
        "path": str(out_path.relative_to(ROOT)),
        "rows": int(len(panel)),
        "symbols": int(panel["symbol"].nunique()),
        "train_pool_symbols": len(train_pool),
        "unseen_100_symbols": int(panel[panel["in_unseen_100"]]["symbol"].nunique()),
        "eval_30_symbols": int(panel[panel["in_eval_30"]]["symbol"].nunique()),
        "split_counts_train_pool": panel[panel["in_train_pool"]]["split"].value_counts().to_dict(),
        "build_seconds": round(time.time() - t0, 2),
    }
    (DATASET_DIR / "v2_panel_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Saved v2_panel_master.parquet:", json.dumps(meta, indent=2), flush=True)
    return out_path


if __name__ == "__main__":
    build_v2_panel()
