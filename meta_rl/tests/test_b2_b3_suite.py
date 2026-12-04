"""Phase B2 + B3 regression and integration test suite."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from meta_rl.environment.risk_controller import DeterministicRiskController, RiskConfig
from meta_rl.environment.trading_env import ACTION_SPACE_MAPPING, HybridStrategySelectorEnv
from meta_rl.inference.predictor import HybridSelectorPredictor

ROOT = Path(__file__).resolve().parents[2]


class TestRiskConfigAndProvenance:
    def test_default_risk_config_preserved(self):
        cfg = RiskConfig()
        assert cfg.max_position_weight == pytest.approx(0.95)
        assert cfg.position_stop_loss == pytest.approx(0.06)
        assert cfg.halt_drawdown == pytest.approx(0.12)
        assert cfg.flatten_drawdown == pytest.approx(0.20)
        assert cfg.market_stress_dd == pytest.approx(0.14)
        assert cfg.allow_short_selling is False

    def test_from_training_config_loads_documented_overrides(self):
        cfg_path = ROOT / "artifacts" / "meta_rl" / "configs" / "hybrid_training_config.json"
        cfg = RiskConfig.from_training_config(cfg_path)
        assert cfg.max_position_weight == pytest.approx(0.80)
        assert cfg.position_stop_loss == pytest.approx(0.05)
        assert cfg.halt_drawdown == pytest.approx(0.10)

    def test_real_strategy_signal_metadata_propagated_to_quant_rc(self):
        rc = DeterministicRiskController(RiskConfig())
        assert rc.using_authentic_quant_risk is True
        captured = {}
        orig_eval = rc._quant_rc.evaluate_order

        def spy_eval_order(**kwargs):
            captured.update(kwargs)
            return orig_eval(**kwargs)

        ts = datetime(2025, 1, 15, 9, 15, tzinfo=timezone.utc)
        with patch.object(rc._quant_rc, "evaluate_order", side_effect=spy_eval_order):
            dec = rc.evaluate(
                proposed_direction=1,
                proposed_weight=0.50,
                current_weight=0.0,
                unrealized_pnl_pct=0.0,
                holding_bars=0,
                portfolio_drawdown=0.01,
                market_bench_dd_60=-0.02,
                market_data_valid=True,
                symbol="RELIANCE.NS",
                strategy_id="SP-03",
                expected_return=0.025,
                estimated_risk=0.22,
                confidence=0.88,
                holding_period=7,
                daily_return=-0.01,
                signal_timestamp=ts,
            )

        assert dec.approved is True
        sig = captured["signal"]
        assert sig.symbol == "RELIANCE.NS"
        assert sig.strategy_id == "SP-03"
        assert sig.expected_return == pytest.approx(0.025)
        assert sig.estimated_risk == pytest.approx(0.22)
        assert sig.confidence == pytest.approx(0.88)
        assert sig.holding_period == 7
        assert sig.timestamp == ts
        assert captured["daily_return"] == pytest.approx(-0.01)


class TestFailClosedAndRiskEnforcement:
    @pytest.mark.parametrize(
        "bad_kwargs",
        [
            {"proposed_direction": 99},
            {"proposed_direction": -2},
            {"proposed_weight": float("nan")},
            {"proposed_weight": float("inf")},
            {"current_weight": float("nan")},
            {"unrealized_pnl_pct": float("nan")},
            {"portfolio_drawdown": float("nan")},
            {"market_bench_dd_60": float("nan")},
            {"expected_return": float("nan")},
            {"estimated_risk": float("nan")},
            {"estimated_risk": -0.05},
            {"confidence": float("nan")},
            {"confidence": 1.5},
            {"daily_return": float("nan")},
            {"market_data_valid": False},
        ],
    )
    def test_fail_closed_on_invalid_inputs(self, bad_kwargs):
        rc = DeterministicRiskController(RiskConfig())
        kwargs = dict(
            proposed_direction=1,
            proposed_weight=0.5,
            current_weight=0.0,
            unrealized_pnl_pct=0.0,
            holding_bars=0,
            portfolio_drawdown=0.0,
            market_bench_dd_60=0.0,
            market_data_valid=True,
        )
        kwargs.update(bad_kwargs)
        dec = rc.evaluate(**kwargs)
        assert dec.approved is False
        assert dec.action_taken == "REJECTED"
        assert "FAIL_CLOSED_INVALID_INPUT" in dec.reasons

    def test_short_not_allowed_when_flat_and_exit_allowed_when_holding(self):
        rc = DeterministicRiskController(RiskConfig())
        flat_dec = rc.evaluate(-1, 0.0, 0.0, 0.0, 0, 0.0, 0.0, True)
        assert flat_dec.approved is False
        assert flat_dec.action_taken == "REJECTED"
        assert "SHORT_NOT_ALLOWED" in flat_dec.reasons

        hold_dec = rc.evaluate(-1, 0.0, 0.5, 0.01, 3, 0.0, 0.0, True)
        assert hold_dec.approved is True
        assert hold_dec.action_taken == "APPROVED"
        assert hold_dec.approved_target_weight == pytest.approx(0.0)

    def test_forced_exits_override_no_trade(self):
        rc = DeterministicRiskController(RiskConfig())
        sl = rc.evaluate(0, 0.5, 0.5, -0.07, 5, 0.0, 0.0, True)
        assert sl.action_taken == "FORCED_EXIT"
        assert "FORCED_EXIT_STOP_LOSS" in sl.reasons
        assert sl.approved_target_weight == pytest.approx(0.0)

        mh = rc.evaluate(0, 0.5, 0.5, 0.01, 60, 0.0, 0.0, True)
        assert mh.action_taken == "FORCED_EXIT"
        assert "FORCED_EXIT_MAX_HOLDING" in mh.reasons

        dd = rc.evaluate(0, 0.5, 0.5, 0.01, 5, 0.21, 0.0, True)
        assert dd.action_taken == "FORCED_EXIT"
        assert "FORCED_EXIT_DRAWDOWN_FLATTEN" in dd.reasons

    def test_quant_rc_symbol_risk_and_daily_loss_circuit_breakers(self):
        rc = DeterministicRiskController(RiskConfig())
        high_risk = rc.evaluate(1, 0.5, 0.0, 0.0, 0, 0.0, 0.0, True, estimated_risk=0.75)
        assert high_risk.approved is False
        assert high_risk.action_taken == "REJECTED"
        assert any("symbol_risk_exceeds_limit" in r for r in high_risk.reasons)

        daily_loss = rc.evaluate(1, 0.5, 0.0, 0.0, 0, 0.0, 0.0, True, daily_return=-0.12)
        assert daily_loss.approved is False
        assert daily_loss.action_taken == "REJECTED"
        assert any("daily_loss_limit_breached" in r for r in daily_loss.reasons)


class TestEnvAndPredictorIntegration:
    def test_trading_env_forwards_symbol_and_strategy_id(self):
        exp_path = ROOT / "Data" / "meta_rl" / "hybrid_experience_eval30.parquet"
        df = pd.read_parquet(exp_path)
        env = HybridStrategySelectorEnv(df=df, split_name="test")
        obs, _ = env.reset(seed=42, options={"symbol": env.symbols[0], "full_episode": True})
        assert obs.shape == (104,)
        assert env.action_space.n == 9

        seen = {}
        orig_eval = env.risk_ctrl.evaluate

        def spy_eval(**kwargs):
            seen.update(kwargs)
            return orig_eval(**kwargs)

        with patch.object(env.risk_ctrl, "evaluate", side_effect=spy_eval):
            _, _, _, _, info = env.step(7)

        assert seen["symbol"] == env.symbols[0]
        assert seen["strategy_id"] == ACTION_SPACE_MAPPING[7]
        assert "risk_action" in info and "risk_reasons" in info

    def test_predictor_forwards_symbol_and_strategy_id(self):
        raw_df = pd.read_parquet(ROOT / "artifacts" / "ml" / "v2" / "datasets" / "adjusted_ohlcv_stocks.parquet")
        sym = "RELIANCE.NS"
        sdf = raw_df[raw_df["symbol"] == sym].tail(400).copy()
        if len(sdf) < 350:
            sym = raw_df["symbol"].iloc[0]
            sdf = raw_df[raw_df["symbol"] == sym].tail(400).copy()
        bdf = raw_df[raw_df["symbol"] == "^NSEI"].tail(400).copy()
        if len(bdf) < 350:
            bdf = sdf.copy()

        pred = HybridSelectorPredictor(ROOT / "meta_rl" / "models" / "final")
        seen = {}
        orig_eval = pred.risk_ctrl.evaluate

        def spy_eval(**kwargs):
            seen.update(kwargs)
            return orig_eval(**kwargs)

        with patch.object(pred.risk_ctrl, "evaluate", side_effect=spy_eval):
            out = pred.predict(sym, sdf, bdf)

        assert out["validation_status"] == "VALID"
        assert seen["symbol"] == sym
        assert seen["strategy_id"] == out["selected_expert"]
        assert isinstance(seen["signal_timestamp"], datetime)
