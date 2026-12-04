"""Phase C1 Action Feasibility & PPO Environment Alignment diagnostic test suite.

Tests the proposed causal state-dependent feasibility mask helper without altering
production HybridStrategySelectorEnv.action_masks().
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from meta_rl.environment.risk_controller import RiskConfig
from meta_rl.environment.trading_env import EXPERT_KEYS_ORDER, HybridStrategySelectorEnv

ROOT = Path(__file__).resolve().parents[2]


def compute_proposed_feasible_mask(env: HybridStrategySelectorEnv) -> np.ndarray:
    """Causal state-dependent feasibility mask (experimental diagnostic helper)."""
    row = env._cur_df.iloc[env._t]
    mask = env.action_masks().copy()

    price_t = float(row["adj_close"])
    if np.isfinite(price_t) and price_t > 0.0:
        curr_w = env.portfolio.position_weight(price_t)
    else:
        curr_w = 0.0 if env.portfolio.shares <= 1e-8 else 1.0
    is_flat = curr_w <= 1e-6

    if is_flat and not env.risk_ctrl.cfg.allow_short_selling:
        for idx, k in enumerate(EXPERT_KEYS_ORDER):
            if mask[idx]:
                pdir = row[f"{k}_proposed_dir"]
                if not np.isfinite(pdir) or int(pdir) not in (-1, 0, 1) or int(pdir) < 0:
                    mask[idx] = False

    if not np.any(mask):
        mask[8] = True
    return mask


def _make_synthetic_env(
    dirs: list[int],
    valids: list[int] | None = None,
    allow_short: bool = False,
    disable_no_trade: bool = False,
) -> HybridStrategySelectorEnv:
    valids = valids or [1] * 8
    rows = []
    for d_idx in range(25):
        rec = {
            "symbol": "TESTSYM",
            "date": pd.Timestamp("2024-10-01") + pd.Timedelta(days=d_idx),
            "meta_split": "test",
            "adj_close": 100.0,
            "adj_open": 100.0,
            "next_open": 100.0,
            "next2_open": 100.5,
            "exec_ret_1d": 0.005,
            "is_zero_volume": False,
            "bench_dd_60": -0.02,
            "regime_mkt_dir": "Sideways",
            "regime_vol": "Low",
            "sp_05_valid": 1,
            "sp_05_downside_risk": 0.02,
            "sp_05_volatility_forecast": 0.20,
            "sp_05_tail_loss_prob": 0.1,
            "sp_05_high_vol_prob": 0.1,
            "sp_05_uncertainty": 0.2,
            "sp_05_trade_suitability": 0.8,
        }
        from meta_rl.environment.trading_env import CONTEXT_FEATURES
        for c in CONTEXT_FEATURES:
            rec[c] = 0.0
        for i, k in enumerate(EXPERT_KEYS_ORDER):
            rec[f"{k}_valid"] = valids[i]
            rec[f"{k}_dir_score"] = float(dirs[i]) if np.isfinite(dirs[i]) else 0.0
            rec[f"{k}_expected_return"] = 0.01 * (float(dirs[i]) if np.isfinite(dirs[i]) else 0.0)
            rec[f"{k}_proposed_dir"] = dirs[i]
            rec[f"causal_trail_ret_20_{k}"] = 0.0
            rec[f"{k}_confidence"] = 0.8
            rec[f"{k}_uncertainty"] = 0.2
        rows.append(rec)
    df = pd.DataFrame(rows)
    return HybridStrategySelectorEnv(
        df=df,
        split_name="test",
        risk_config=RiskConfig(allow_short_selling=allow_short),
        disable_no_trade=disable_no_trade,
    )


class TestC1ActionFeasibility:
    def test_mask_shape_dtype_and_non_empty(self):
        env = _make_synthetic_env([-1] * 8, valids=[0] * 8, disable_no_trade=True)
        env.reset(seed=42, options={"symbol": "TESTSYM", "full_episode": True})
        m = compute_proposed_feasible_mask(env)
        assert m.shape == (9,)
        assert m.dtype == bool
        assert m.any()
        assert bool(m[8]) is True

    def test_flat_buy_hold_sell_and_no_trade(self):
        # 0: BUY(+1), 1: HOLD(0), 2: SELL(-1), 3..7: SELL(-1)
        env = _make_synthetic_env([1, 0, -1, -1, -1, -1, -1, -1], allow_short=False)
        env.reset(seed=42, options={"symbol": "TESTSYM", "full_episode": True})
        m = compute_proposed_feasible_mask(env)
        assert bool(m[0]) is True   # Flat + BUY -> available
        assert bool(m[1]) is True   # Flat + HOLD -> available
        assert bool(m[2]) is False  # Flat + SELL -> masked when shorting disabled
        assert bool(m[8]) is True   # Flat + NO_TRADE -> always available

    def test_long_buy_hold_sell_and_no_trade_preserves_exits(self):
        env = _make_synthetic_env([1, 0, -1, -1, -1, -1, -1, -1], allow_short=False)
        env.reset(seed=42, options={"symbol": "TESTSYM", "full_episode": True})
        env.portfolio.shares = 500.0
        env.portfolio.cash = 50_000.0
        env.portfolio.avg_entry_price = 100.0
        m = compute_proposed_feasible_mask(env)
        assert bool(m[0]) is True   # Long + BUY
        assert bool(m[1]) is True   # Long + HOLD
        assert bool(m[2]) is True   # Long + SELL -> MUST be preserved as valid exit!
        assert bool(m[8]) is True   # Long + NO_TRADE

    def test_small_residual_weight_treated_as_flat(self):
        env = _make_synthetic_env([-1] * 8, allow_short=False)
        env.reset(seed=42, options={"symbol": "TESTSYM", "full_episode": True})
        # 1e-9 shares at 100.0 = 1e-7 notional / 100_000 = 1e-12 <= 1e-6 -> treated as flat
        env.portfolio.shares = 1e-9
        m = compute_proposed_feasible_mask(env)
        assert not np.any(m[:8])
        assert bool(m[8]) is True

    def test_invalid_direction_and_missing_signal(self):
        env = _make_synthetic_env([99, 1, 0, -1, 1, 1, 1, 1], valids=[1, 0, 1, 1, 1, 1, 1, 1], allow_short=False)
        env.reset(seed=42, options={"symbol": "TESTSYM", "full_episode": True})
        m = compute_proposed_feasible_mask(env)
        assert bool(m[0]) is False  # Invalid direction 99 masked when flat
        assert bool(m[1]) is False  # Missing specialist signal (valid=0)
        assert bool(m[2]) is True   # Valid HOLD
        assert bool(m[3]) is False  # Flat SELL masked

    def test_short_selling_enabled_allows_flat_sell(self):
        env = _make_synthetic_env([-1] * 8, allow_short=True)
        env.reset(seed=42, options={"symbol": "TESTSYM", "full_episode": True})
        m = compute_proposed_feasible_mask(env)
        assert np.all(m[:8])
        assert bool(m[8]) is True

    def test_forced_exit_still_available_with_no_trade_or_sell(self):
        env = _make_synthetic_env([-1] * 8, allow_short=False)
        env.reset(seed=42, options={"symbol": "TESTSYM", "full_episode": True})
        env.portfolio.shares = 500.0
        env.portfolio.cash = 50_000.0
        env.portfolio.avg_entry_price = 120.0  # -16.7% unrealized -> triggers forced exit
        m = compute_proposed_feasible_mask(env)
        assert np.all(m)
        _, _, _, _, info = env.step(8)
        assert info["risk_action"] == "FORCED_EXIT"
        assert env.portfolio.shares == 0.0
