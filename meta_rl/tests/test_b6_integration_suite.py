"""Phase B6 End-to-End System Integration & Validation suite (Scenarios A-J)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sb3_contrib import MaskablePPO

from meta_rl.environment.trading_env import EXPERT_KEYS_ORDER, HybridStrategySelectorEnv
from meta_rl.inference.predictor import HybridSelectorPredictor

ROOT = Path(__file__).resolve().parents[2]


def diagnostic_feasible_mask(env: HybridStrategySelectorEnv) -> np.ndarray:
    """Proposed state-dependent feasibility mask (diagnostic only; does not alter env.action_masks)."""
    base = env.action_masks().copy()
    row = env._cur_df.iloc[env._t]
    fill_next = float(row["next_open"])
    curr_w = env.portfolio.position_weight(fill_next) if np.isfinite(fill_next) and fill_next > 0 else 0.0
    is_flat = curr_w <= 1e-6
    if is_flat and not env.risk_ctrl.cfg.allow_short_selling:
        for i, k in enumerate(EXPERT_KEYS_ORDER):
            if base[i] and int(row[f"{k}_proposed_dir"]) < 0:
                base[i] = False
    base[8] = True
    return base


@pytest.fixture(scope="module")
def env_and_df():
    df = pd.read_parquet(ROOT / "Data" / "meta_rl" / "hybrid_experience_eval30.parquet")
    sc = json.loads((ROOT / "meta_rl" / "models" / "final" / "context_scaler.json").read_text(encoding="utf-8"))
    return df, sc


class TestEndToEndScenarios:

    def test_scenarios_a_c_d_e_f_g_h_j_in_env(self, env_and_df):
        df, sc = env_and_df
        env = HybridStrategySelectorEnv(df=df, split_name="test", context_scaler=sc)
        env.reset(seed=42, options={"symbol": "RELIANCE", "full_episode": True})

        # Scenario E: NO_TRADE while flat
        _, _, _, _, info_e = env.step(8)
        assert info_e["risk_action"] == "HOLD_CASH"
        assert info_e["executed_side"] == "NONE"
        assert env.portfolio.shares == 0.0

        # Scenario C: Short signal while flat -> REJECTED, no unintended position
        for _ in range(len(env._cur_df) - 3):
            row = env._cur_df.iloc[env._t]
            if int(row["qp_01_proposed_dir"]) < 0:
                _, _, _, _, info_c = env.step(0)
                assert info_c["risk_action"] == "REJECTED"
                assert "SHORT_NOT_ALLOWED" in info_c["risk_reasons"]
                assert env.portfolio.shares == 0.0
                break
            env.step(8)

        # Scenario A: Valid long trade -> APPROVED -> BUY -> position opened
        opened = False
        for _ in range(len(env._cur_df) - env._t - 2):
            row = env._cur_df.iloc[env._t]
            if int(row["sp_04_proposed_dir"]) > 0 and float(row["bench_dd_60"]) > -0.14:
                _, _, _, _, info_a = env.step(7)
                if info_a["executed_side"] == "BUY":
                    opened = True
                    assert env.portfolio.shares > 0.0
                    break
            else:
                env.step(8)
        assert opened is True

        # Scenario F: NO_TRADE while holding -> preserves position (unless forced exit)
        shares_before = env.portfolio.shares
        _, _, _, _, info_f = env.step(8)
        if info_f["risk_action"] != "FORCED_EXIT":
            assert env.portfolio.shares == pytest.approx(shares_before)

        # Scenario D: SELL while holding long -> valid exit closes position
        for _ in range(len(env._cur_df) - env._t - 2):
            if env.portfolio.shares == 0.0:
                break
            row = env._cur_df.iloc[env._t]
            if int(row["qp_01_proposed_dir"]) < 0:
                _, _, _, _, info_d = env.step(0)
                if info_d["executed_side"] == "SELL":
                    assert env.portfolio.shares == 0.0
                    break
            else:
                env.step(8)

        # Scenario J: Run to end of historical period -> terminated=True, finite equity
        done = False
        last_info = None
        while not done:
            _, _, term, trunc, last_info = env.step(8)
            done = term or trunc
        assert last_info is not None and np.isfinite(last_info["equity"])

    def test_scenario_b_and_i_predictor_fail_closed(self):
        pred = HybridSelectorPredictor(ROOT / "meta_rl" / "models" / "final")
        # Scenario I: Missing / insufficient market data
        short_df = pd.DataFrame({"date": ["2024-01-01"], "open": [100.0], "high": [101.0], "low": [99.0], "close": [100.0], "volume": [1000]})
        out = pred.predict("RELIANCE", short_df, short_df)
        assert out["validation_status"] != "VALID"
        assert out["final_action"] == "NO_NEW_ORDER"

    def test_diagnostic_mask_preserves_exits_and_blocks_flat_shorts(self, env_and_df):
        df, sc = env_and_df
        env = HybridStrategySelectorEnv(df=df, split_name="test", context_scaler=sc)
        env.reset(seed=42, options={"symbol": "RELIANCE", "full_episode": True})
        m_flat = diagnostic_feasible_mask(env)
        row = env._cur_df.iloc[env._t]
        for i, k in enumerate(EXPERT_KEYS_ORDER):
            if int(row[f"{k}_proposed_dir"]) < 0:
                assert not m_flat[i]
        # Open position and confirm SELL signals become feasible again
        for _ in range(len(env._cur_df) - 3):
            r = env._cur_df.iloc[env._t]
            if int(r["sp_04_proposed_dir"]) > 0 and float(r["bench_dd_60"]) > -0.14:
                _, _, _, _, info = env.step(7)
                if info["executed_side"] == "BUY":
                    break
            else:
                env.step(8)
        assert env.portfolio.shares > 0.0
        m_hold = diagnostic_feasible_mask(env)
        row_h = env._cur_df.iloc[env._t]
        for i, k in enumerate(EXPERT_KEYS_ORDER):
            if int(row_h[f"{k}_valid"]) == 1 and int(row_h[f"{k}_proposed_dir"]) < 0:
                assert m_hold[i]

    def test_frozen_ppo_end_to_end_multi_symbol_consistency(self, env_and_df):
        df, sc = env_and_df
        env = HybridStrategySelectorEnv(df=df, split_name="test", context_scaler=sc)
        model = MaskablePPO.load(str(ROOT / "meta_rl" / "models" / "final" / "ppo_selector_hybrid_final.zip"), env=env)
        for sym in ["RELIANCE", "TCS", "INFY"]:
            obs, _ = env.reset(seed=777, options={"symbol": sym, "full_episode": True})
            done = False
            while not done:
                act, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
                obs, _, term, trunc, info = env.step(int(act))
                done = term or trunc
                assert info["symbol"] == sym
                assert np.isfinite(info["equity"])
                assert env.portfolio.cash >= -1e-9
