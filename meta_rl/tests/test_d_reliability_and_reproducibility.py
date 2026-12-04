"""Phase D System Reliability, Failure Injection & Reproducibility verification suite."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sb3_contrib import MaskablePPO

from meta_rl.environment.execution_engine import DeliveryExecutionEngine
from meta_rl.environment.portfolio_manager import PortfolioState
from meta_rl.environment.trading_env import HybridStrategySelectorEnv
from meta_rl.experts.schemas import RiskSpecialistOutput
from meta_rl.inference.predictor import HybridSelectorPredictor

ROOT = Path(__file__).resolve().parents[2]


class TestPhaseDReliabilityAndFailureInjection:
    def test_missing_checkpoint_dir_raises_explicitly(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            HybridSelectorPredictor(tmp_path / "nonexistent_model_dir")

    def test_empty_and_nan_price_dataframe_fail_safely(self):
        pred = HybridSelectorPredictor(ROOT / "meta_rl" / "models" / "final")
        empty_df = pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
        out_empty = pred.predict("RELIANCE", empty_df, empty_df)
        assert out_empty["validation_status"] != "VALID"
        assert out_empty["final_action"] == "NO_NEW_ORDER"

        nan_df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=5, freq="D"),
            "open": [np.nan] * 5,
            "high": [100.0] * 5,
            "low": [99.0] * 5,
            "close": [100.0] * 5,
            "volume": [1000] * 5,
        })
        out_nan = pred.predict("RELIANCE", nan_df, nan_df)
        assert out_nan["validation_status"] != "VALID"
        assert out_nan["final_action"] == "NO_NEW_ORDER"

    def test_duplicate_timestamps_and_out_of_order_handling(self):
        adj_df = pd.read_parquet(ROOT / "artifacts" / "ml" / "v2" / "datasets" / "adjusted_ohlcv_stocks.parquet")
        bench_df = pd.read_parquet(ROOT / "artifacts" / "ml" / "v2" / "datasets" / "benchmark_nifty50.parquet")
        if "date" not in bench_df.columns:
            bench_df = bench_df.reset_index()
        sdf = adj_df[(adj_df["symbol"] == "RELIANCE") & (pd.to_datetime(adj_df["date"]) <= "2024-10-15")].sort_values("date").copy()
        bdf = bench_df[pd.to_datetime(bench_df["date"]) <= "2024-10-15"].sort_values("date").copy()

        # Inject duplicate rows and reverse order
        sdf_dup = pd.concat([sdf, sdf.tail(5)], ignore_index=True).iloc[::-1].copy()
        pred = HybridSelectorPredictor(ROOT / "meta_rl" / "models" / "final")
        out_clean = pred.predict("RELIANCE", sdf, bdf)
        out_dup = pred.predict("RELIANCE", sdf_dup, bdf)
        assert out_clean["validation_status"] == "VALID"
        assert out_dup["validation_status"] == "VALID"
        assert out_clean["selected_expert"] == out_dup["selected_expert"]
        for k in out_clean["selection_probabilities"]:
            assert out_clean["selection_probabilities"][k] == pytest.approx(out_dup["selection_probabilities"][k], abs=1e-6)

    def test_sp05_non_finite_validation_fails_closed(self):
        with pytest.raises(ValueError):
            RiskSpecialistOutput(volatility_forecast=float("nan")).validate()

    def test_e2e_portfolio_invariants_and_rejection_immutability(self):
        df = pd.read_parquet(ROOT / "Data" / "meta_rl" / "hybrid_experience_eval30.parquet")
        sc = json.loads((ROOT / "meta_rl" / "models" / "final" / "context_scaler.json").read_text(encoding="utf-8"))
        env = HybridStrategySelectorEnv(df=df, split_name="test", context_scaler=sc)
        assert env.observation_space.shape == (104,)
        assert env.action_space.n == 9

        model = MaskablePPO.load(str(ROOT / "meta_rl" / "models" / "final" / "ppo_selector_hybrid_final.zip"), env=env)
        obs, _ = env.reset(seed=777, options={"symbol": "RELIANCE", "full_episode": True})
        done = False
        while not done:
            prev_cash, prev_shares = env.portfolio.cash, env.portfolio.shares
            act, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
            obs, rew, term, trunc, info = env.step(int(act))
            done = term or trunc
            assert math.isfinite(rew)
            assert math.isfinite(info["equity"])
            assert env.portfolio.cash >= -1e-9
            assert -1e-9 <= info["pos_weight"] <= 1.0 + 1e-6
            if info["risk_action"] == "REJECTED":
                assert env.portfolio.cash == pytest.approx(prev_cash)
                assert env.portfolio.shares == pytest.approx(prev_shares)
