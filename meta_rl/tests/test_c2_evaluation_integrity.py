"""Phase C2 Evaluation Integrity, Regime Causality, Cost & Benchmark Verification Tests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from meta_rl.environment.execution_engine import DeliveryExecutionEngine
from meta_rl.environment.portfolio_manager import PortfolioState
from trained_agents_v2.common.features import build_all_v2_features, build_benchmark_context_features

ROOT = Path(__file__).resolve().parents[2]


class TestC2EvaluationIntegrity:
    def test_chronological_splits_and_holdout_manifest(self):
        df = pd.read_parquet(ROOT / "Data" / "meta_rl" / "hybrid_experience_eval30.parquet")
        df["date"] = pd.to_datetime(df["date"])
        for col in ["split", "meta_split"]:
            tr_max = df.loc[df[col] == "train", "date"].max()
            va_min = df.loc[df[col] == "val", "date"].min()
            va_max = df.loc[df[col] == "val", "date"].max()
            te_min = df.loc[df[col] == "test", "date"].min()
            te_max = df.loc[df[col] == "test", "date"].max()
            ho_min = df.loc[df[col] == "final_holdout", "date"].min()
            assert tr_max < va_min
            assert va_max < te_min
            assert te_max < ho_min

    def test_universe_manifest_overlap_and_survivorship_flag(self):
        u = json.loads((ROOT / "artifacts" / "ml" / "v2" / "data_audit" / "universe_manifest.json").read_text(encoding="utf-8"))
        assert u["ended_before_2026_01_count"] == 0
        assert len(u["stratified_eval_30"]) == 30
        assert len(u["v1_unseen_cohort_100"]) == 100

    def test_regime_classifier_causality_to_future_perturbation(self):
        adj_df = pd.read_parquet(ROOT / "artifacts" / "ml" / "v2" / "datasets" / "adjusted_ohlcv_stocks.parquet")
        bench_df = pd.read_parquet(ROOT / "artifacts" / "ml" / "v2" / "datasets" / "benchmark_nifty50.parquet")
        if "date" not in bench_df.columns:
            bench_df = bench_df.reset_index()
        sdf = adj_df[adj_df["symbol"] == "RELIANCE"].sort_values("date").tail(400).reset_index(drop=True)
        bdf = bench_df.sort_values("date").tail(400).reset_index(drop=True)

        f1 = build_all_v2_features(sdf.copy(), build_benchmark_context_features(bdf.copy()))
        # Perturb future bars after index 350
        sdf_fut = sdf.copy()
        bdf_fut = bdf.copy()
        sdf_fut.loc[351:, ["open", "high", "low", "close"]] *= 2.0
        bdf_fut.loc[351:, ["open", "high", "low", "close"]] *= 2.0
        f2 = build_all_v2_features(sdf_fut, build_benchmark_context_features(bdf_fut))

        assert list(f1["regime_mkt_dir"].iloc[:351]) == list(f2["regime_mkt_dir"].iloc[:351])
        assert list(f1["regime_vol"].iloc[:351]) == list(f2["regime_vol"].iloc[:351])

    def test_execution_cost_monotonicity(self):
        costs = []
        for bps in [5.0, 15.0, 50.0]:
            eng = DeliveryExecutionEngine(oneway_cost_bps=bps)
            p = PortfolioState()
            res = eng.execute_target_weight(p, 0.5, 100.0)
            costs.append(res.cost_paid)
        assert costs[0] < costs[1] < costs[2]
        assert costs[1] == pytest.approx(50_000.0 * 0.0015)

    def test_benchmark_alignment_on_test_window(self):
        bench = pd.read_parquet(ROOT / "artifacts" / "ml" / "v2" / "datasets" / "benchmark_nifty50.parquet")
        if "date" in bench.columns:
            bench = bench.set_index(pd.to_datetime(bench["date"]))
        else:
            bench.index = pd.to_datetime(bench.index)
        sub = bench.loc["2024-10-15":"2025-10-06"]
        assert len(sub) >= 240
        assert np.all(np.isfinite(sub["close"].to_numpy()))
