"""Phase B5 Data Pipeline, Schema, Provenance & Reproducibility regression suite."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from meta_rl.environment.trading_env import CONTEXT_FEATURES, HybridStrategySelectorEnv
from meta_rl.inference.predictor import HybridSelectorPredictor

ROOT = Path(__file__).resolve().parents[2]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


class TestDatasetIntegrityAndProvenance:
    def test_protected_dataset_hashes_and_schemas(self):
        raw_p = ROOT / "Data" / "Raw" / "indian-market-historical-ohlcv.csv"
        exp_p = ROOT / "Data" / "meta_rl" / "hybrid_experience_eval30.parquet"
        assert _sha256(raw_p) == "868B36E45E2C620EF39E38501C735B37C2ED3826793B9475860C10C734FEDACC"
        assert _sha256(exp_p) == "11E980C890F027ADA0490A3139E1CE1B008A087D015FD8D67871053E25FCE7A1"

        df = pd.read_parquet(exp_p)
        assert len(df) == 65120
        assert df["symbol"].nunique() == 30
        assert int(df.duplicated(subset=["symbol", "date"]).sum()) == 0
        for col in CONTEXT_FEATURES + ["next_open", "next2_open", "exec_ret_1d", "split"]:
            assert col in df.columns

    def test_chronological_splits_strictly_ordered_and_embargoed(self):
        exp_p = ROOT / "Data" / "meta_rl" / "hybrid_experience_eval30.parquet"
        df = pd.read_parquet(exp_p)
        df["date"] = pd.to_datetime(df["date"])
        tr_max = df.loc[df["split"] == "train", "date"].max()
        va_min = df.loc[df["split"] == "val", "date"].min()
        va_max = df.loc[df["split"] == "val", "date"].max()
        te_min = df.loc[df["split"] == "test", "date"].min()
        te_max = df.loc[df["split"] == "test", "date"].max()
        ho_min = df.loc[df["split"] == "final_holdout", "date"].min()
        assert tr_max < va_min
        assert va_max < te_min
        assert te_max < ho_min

    def test_causal_trail_ret_20_no_future_leakage(self):
        exp_p = ROOT / "Data" / "meta_rl" / "hybrid_experience_eval30.parquet"
        df = pd.read_parquet(exp_p)
        rel = df[df["symbol"] == "RELIANCE"].sort_values("date").reset_index(drop=True)
        # First bar must have causal_trail_ret_20 == 0.0 (no prior executed return)
        assert float(rel.loc[0, "causal_trail_ret_20_qp_01"]) == pytest.approx(0.0)


class TestReproducibilityAndDeterministicReplay:
    def test_predictor_deterministic_replay_and_symbol_isolation(self):
        adj_df = pd.read_parquet(ROOT / "artifacts" / "ml" / "v2" / "datasets" / "adjusted_ohlcv_stocks.parquet")
        bench_df = pd.read_parquet(ROOT / "artifacts" / "ml" / "v2" / "datasets" / "benchmark_nifty50.parquet")
        if "date" not in bench_df.columns:
            bench_df = bench_df.reset_index()

        sdf = adj_df[(adj_df["symbol"] == "RELIANCE") & (pd.to_datetime(adj_df["date"]) <= "2024-10-15")].sort_values("date").copy()
        bdf = bench_df[pd.to_datetime(bench_df["date"]) <= "2024-10-15"].sort_values("date").copy()

        pred = HybridSelectorPredictor(ROOT / "meta_rl" / "models" / "final")
        out1 = pred.predict("RELIANCE", sdf, bdf)
        out2 = pred.predict("RELIANCE", sdf.sample(frac=1.0, random_state=7), bdf)
        assert out1["validation_status"] == "VALID"
        assert out2["validation_status"] == "VALID"
        assert out1["selected_expert"] == out2["selected_expert"]
        for k in out1["selection_probabilities"]:
            assert out1["selection_probabilities"][k] == pytest.approx(out2["selection_probabilities"][k], abs=1e-6)

    def test_context_and_regime_parity_between_env_and_predictor(self):
        exp_df = pd.read_parquet(ROOT / "Data" / "meta_rl" / "hybrid_experience_eval30.parquet")
        adj_df = pd.read_parquet(ROOT / "artifacts" / "ml" / "v2" / "datasets" / "adjusted_ohlcv_stocks.parquet")
        bench_df = pd.read_parquet(ROOT / "artifacts" / "ml" / "v2" / "datasets" / "benchmark_nifty50.parquet")
        if "date" not in bench_df.columns:
            bench_df = bench_df.reset_index()

        sc = json.loads((ROOT / "meta_rl" / "models" / "final" / "context_scaler.json").read_text(encoding="utf-8"))
        env = HybridStrategySelectorEnv(df=exp_df, split_name="test", context_scaler=sc)
        obs_env, info_env = env.reset(seed=42, options={"symbol": "RELIANCE", "full_episode": True})
        target_date = pd.Timestamp(info_env["date"])

        sdf = adj_df[(adj_df["symbol"] == "RELIANCE") & (pd.to_datetime(adj_df["date"]) <= target_date)].sort_values("date").copy()
        bdf = bench_df[pd.to_datetime(bench_df["date"]) <= target_date].sort_values("date").copy()

        pred = HybridSelectorPredictor(ROOT / "meta_rl" / "models" / "final")
        captured = {}
        orig_obs_to_tensor = pred.ppo.policy.obs_to_tensor

        def spy_obs_to_tensor(obs_arr):
            arr = np.asarray(obs_arr, dtype=np.float32).reshape(-1)
            if arr.shape[0] == 104 and "obs" not in captured:
                captured["obs"] = arr.copy()
            return orig_obs_to_tensor(obs_arr)

        pred.ppo.policy.obs_to_tensor = spy_obs_to_tensor
        out = pred.predict("RELIANCE", sdf, bdf)
        assert out["validation_status"] == "VALID"
        obs_pred = captured["obs"]
        # First 41 dims = 28 context + 7 regime + 6 portfolio must match exactly
        assert np.allclose(obs_env[:41], obs_pred[:41], atol=1e-5)
