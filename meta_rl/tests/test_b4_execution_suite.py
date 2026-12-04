"""Phase B4 Execution Simulator & Portfolio Lifecycle regression suite."""
from __future__ import annotations

import math
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from meta_rl.environment.execution_engine import DeliveryExecutionEngine
from meta_rl.environment.portfolio_manager import PortfolioState
from meta_rl.environment.risk_controller import DeterministicRiskController, RiskConfig
from meta_rl.environment.trading_env import HybridStrategySelectorEnv


class TestExecutionLifecycleAndGuards:
    def test_normal_long_entry_cost_and_accounting_reconciliation(self):
        eng = DeliveryExecutionEngine(oneway_cost_bps=15.0, min_trade_notional=100.0)
        p = PortfolioState(initial_capital=100_000.0, cash=100_000.0, peak_equity=100_000.0, last_equity=100_000.0)
        res = eng.execute_target_weight(p, 0.50, 100.0)
        assert res.executed is True
        assert res.side == "BUY"
        assert res.notional == pytest.approx(50_000.0)
        assert res.cost_paid == pytest.approx(50_000.0 * 0.0015)
        assert p.shares == pytest.approx(500.0)
        assert p.cash == pytest.approx(100_000.0 - 50_000.0 - res.cost_paid)
        assert p.equity(100.0) == pytest.approx(p.cash + p.shares * 100.0)
        assert p.equity(100.0) == pytest.approx(100_000.0 - res.cost_paid)

    @pytest.mark.parametrize("bad_price", [0.0, -10.0, float("nan"), float("inf"), float("-inf")])
    def test_invalid_fill_price_rejected_without_state_corruption(self, bad_price):
        eng = DeliveryExecutionEngine()
        p = PortfolioState()
        res = eng.execute_target_weight(p, 0.5, bad_price)
        assert res.executed is False
        assert res.side == "NONE"
        assert res.reason == "INVALID_FILL_PRICE"
        assert p.cash == pytest.approx(100_000.0)
        assert p.shares == 0.0

    @pytest.mark.parametrize("bad_w", [float("nan"), float("inf"), float("-inf")])
    def test_invalid_target_weight_rejected_without_buy(self, bad_w):
        eng = DeliveryExecutionEngine()
        p = PortfolioState()
        res = eng.execute_target_weight(p, bad_w, 100.0)
        assert res.executed is False
        assert res.side == "NONE"
        assert res.reason == "INVALID_TARGET_WEIGHT"
        assert p.cash == pytest.approx(100_000.0)
        assert p.shares == 0.0

    def test_zero_volume_and_below_min_notional(self):
        eng = DeliveryExecutionEngine(min_trade_notional=100.0)
        p = PortfolioState()
        zv = eng.execute_target_weight(p, 0.5, 100.0, is_zero_volume=True)
        assert zv.executed is False and zv.reason == "ZERO_VOLUME_SUSPENDED"

        small = eng.execute_target_weight(p, 0.0005, 100.0)
        assert small.executed is False and small.reason == "BELOW_MIN_TRADE"

    def test_duplicate_target_weight_call_does_not_double_execute(self):
        eng = DeliveryExecutionEngine()
        p = PortfolioState()
        r1 = eng.execute_target_weight(p, 0.50, 100.0)
        assert r1.executed is True
        cash_after_r1, shares_after_r1 = p.cash, p.shares
        r2 = eng.execute_target_weight(p, 0.50, 100.0)
        assert r2.executed is False
        assert r2.reason == "BELOW_MIN_TRADE"
        assert p.cash == pytest.approx(cash_after_r1)
        assert p.shares == pytest.approx(shares_after_r1)

    def test_long_exit_and_realized_pnl_reconciliation(self):
        eng = DeliveryExecutionEngine(oneway_cost_bps=15.0)
        p = PortfolioState()
        r_buy = eng.execute_target_weight(p, 0.50, 100.0)
        r_sell = eng.execute_target_weight(p, 0.0, 110.0)
        assert r_sell.executed is True and r_sell.side == "SELL"
        assert p.shares == 0.0
        assert p.avg_entry_price == 0.0
        expected_realized = 500.0 * (110.0 - 100.0) - r_sell.cost_paid
        assert p.realized_pnl == pytest.approx(expected_realized)
        assert p.equity(110.0) == pytest.approx(100_000.0 + expected_realized - r_buy.cost_paid)

    def test_portfolio_update_mark_guards_nan(self):
        p = PortfolioState()
        eq = p.update_mark(float("nan"))
        assert math.isfinite(eq) and eq == pytest.approx(100_000.0)
        assert math.isfinite(p.last_equity)

    def test_specialist_switching_exit_and_risk_rejected_skips_executor(self):
        rc = DeterministicRiskController(RiskConfig())
        eng = DeliveryExecutionEngine()
        p = PortfolioState()
        # Specialist A opens long
        d_buy = rc.evaluate(1, 0.5, 0.0, 0.0, 0, 0.0, 0.0, True, strategy_id="SP-01")
        assert d_buy.approved
        eng.execute_target_weight(p, d_buy.approved_target_weight, 100.0)
        curr_w = p.position_weight(100.0)
        # Specialist B proposes SELL -> legitimate full exit of single-asset position
        d_sell = rc.evaluate(-1, 0.0, curr_w, 0.02, 1, 0.0, 0.0, True, strategy_id="QP-02")
        assert d_sell.approved and d_sell.approved_target_weight == pytest.approx(0.0)
        r_exit = eng.execute_target_weight(p, d_sell.approved_target_weight, 102.0)
        assert r_exit.executed and r_exit.side == "SELL"
        assert p.shares == 0.0

    def test_env_does_not_call_executor_when_risk_rejected(self):
        from pathlib import Path
        exp_path = Path(__file__).resolve().parents[2] / "Data" / "meta_rl" / "hybrid_experience_eval30.parquet"
        df = pd.read_parquet(exp_path)
        env = HybridStrategySelectorEnv(df=df, split_name="test")
        env.reset(seed=42, options={"symbol": "RELIANCE", "full_episode": True})
        # Find a step where action 0 proposes -1 while flat
        for _ in range(len(env._cur_df) - 3):
            row = env._cur_df.iloc[env._t]
            if int(row["qp_01_proposed_dir"]) < 0 and env.portfolio.shares == 0.0:
                with patch.object(env.executor, "execute_target_weight", wraps=env.executor.execute_target_weight) as spy_exec:
                    _, _, _, _, info = env.step(0)
                assert info["risk_action"] == "REJECTED"
                assert info["executed_side"] == "NONE"
                spy_exec.assert_not_called()
                return
            env.step(8)
        pytest.skip("No flat short proposal found in RELIANCE test episode")
