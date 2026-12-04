"""Phase 4/5: Discrete(9) Hybrid Strategy Selector Gymnasium Environment."""
from __future__ import annotations

from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd

from meta_rl.data.oof_experience_generator import CONTEXT_FEATURES
from meta_rl.environment.execution_engine import DeliveryExecutionEngine
from meta_rl.environment.portfolio_manager import PortfolioState
from meta_rl.environment.reward_function import RewardConfig, compute_step_reward
from meta_rl.environment.risk_controller import DeterministicRiskController, RiskConfig
from meta_rl.experts.schemas import ACTION_SPACE_MAPPING

EXPERT_KEYS_ORDER = ("qp_01", "qp_02", "qp_03", "qp_04", "sp_01", "sp_02", "sp_03", "sp_04")


def build_observation_schema(
    include_quant: bool = True,
    include_ml: bool = True,
    include_sp05: bool = True,
    include_regime: bool = True,
    include_portfolio: bool = True,
    include_confidence: bool = True,
    include_uncertainty: bool = True,
) -> list[str]:
    cols = list(CONTEXT_FEATURES)
    if include_regime:
        cols += ["reg_bull", "reg_bear", "reg_side", "reg_trans", "vol_low", "vol_med", "vol_high"]
    if include_portfolio:
        cols += ["pos_weight", "unrealized_pnl", "holding_bars_norm", "portfolio_dd", "cash_frac", "prev_action_norm"]
    for k in EXPERT_KEYS_ORDER:
        cols += [f"{k}_valid", f"{k}_dir_score", f"{k}_exp_ret", f"{k}_proposed_dir", f"{k}_trail_ret_20"]
        if include_confidence:
            cols.append(f"{k}_confidence")
        if include_uncertainty:
            cols.append(f"{k}_uncertainty")
    if include_sp05:
        cols += [
            "sp_05_valid", "sp_05_downside_risk", "sp_05_volatility_forecast",
            "sp_05_tail_loss_prob", "sp_05_high_vol_prob", "sp_05_uncertainty", "sp_05_trade_suitability",
        ]
    return cols


class HybridStrategySelectorEnv(gym.Env):
    """Single-symbol chronological episode Gymnasium environment for Discrete(9) strategy selection."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        df: pd.DataFrame,
        split_name: str = "train",
        episode_length: int = 120,
        initial_capital: float = 100_000.0,
        oneway_cost_bps: float = 15.0,
        risk_config: RiskConfig | None = None,
        reward_config: RewardConfig | None = None,
        ablation_flags: dict[str, bool] | None = None,
        disable_no_trade: bool = False,
        context_scaler: dict[str, Any] | None = None,
        fixed_symbol: str | None = None,
    ):
        super().__init__()
        self.split_name = split_name
        self.episode_length = int(episode_length)
        self.initial_capital = float(initial_capital)
        self.executor = DeliveryExecutionEngine(oneway_cost_bps=oneway_cost_bps)
        self.risk_ctrl = DeterministicRiskController(risk_config)
        self.reward_cfg = reward_config or RewardConfig()
        self.disable_no_trade = bool(disable_no_trade)
        self.ablation_flags = ablation_flags or {
            "include_quant": True,
            "include_ml": True,
            "include_sp05": True,
            "include_regime": True,
            "include_portfolio": True,
            "include_confidence": True,
            "include_uncertainty": True,
        }
        self.obs_schema = build_observation_schema(**self.ablation_flags)
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(len(self.obs_schema),), dtype=np.float32)
        self.action_space = spaces.Discrete(9)

        sub = df[df["meta_split"] == split_name].sort_values(["symbol", "date"]).copy()
        if fixed_symbol is not None:
            sub = sub[sub["symbol"] == fixed_symbol].copy()
        sub = sub.dropna(subset=["adj_open", "next_open", "exec_ret_1d"]).reset_index(drop=True)

        # Fit or apply scaler strictly on CONTEXT_FEATURES (train-only!)
        raw_ctx = sub[CONTEXT_FEATURES].to_numpy(dtype=np.float32)
        if context_scaler is None:
            med = np.nanmedian(raw_ctx, axis=0)
            med = np.where(np.isfinite(med), med, 0.0)
            filled = np.where(np.isfinite(raw_ctx), raw_ctx, med[None, :])
            mean = np.mean(filled, axis=0)
            std = np.std(filled, axis=0)
            std = np.where(std > 1e-6, std, 1.0)
            self.context_scaler = {"med": med.tolist(), "mean": mean.tolist(), "std": std.tolist()}
        else:
            self.context_scaler = context_scaler

        med_a = np.asarray(self.context_scaler["med"], dtype=np.float32)
        mean_a = np.asarray(self.context_scaler["mean"], dtype=np.float32)
        std_a = np.asarray(self.context_scaler["std"], dtype=np.float32)
        filled_ctx = np.where(np.isfinite(raw_ctx), raw_ctx, med_a[None, :])
        scaled_ctx = np.clip((filled_ctx - mean_a[None, :]) / std_a[None, :], -5.0, 5.0).astype(np.float32)
        for j, c in enumerate(CONTEXT_FEATURES):
            sub[c] = scaled_ctx[:, j]

        self.symbol_frames: dict[str, pd.DataFrame] = {
            sym: grp.reset_index(drop=True) for sym, grp in sub.groupby("symbol", sort=False)
            if len(grp) >= (self.episode_length + 5 if split_name == "train" else 20)
        }
        self.symbols = sorted(self.symbol_frames.keys())
        if not self.symbols:
            raise RuntimeError(f"No eligible symbol sequences for split={split_name}")

        # Episode state
        self._cur_sym: str = self.symbols[0]
        self._cur_df: pd.DataFrame = self.symbol_frames[self._cur_sym]
        self._start_idx: int = 0
        self._end_idx: int = 0
        self._t: int = 0
        self._prev_action: int = 8
        self.portfolio = PortfolioState(initial_capital=self.initial_capital, cash=self.initial_capital)
        self.episode_history: list[dict[str, Any]] = []

    def action_masks(self) -> np.ndarray:
        row = self._cur_df.iloc[self._t]
        mask = np.zeros(9, dtype=bool)
        for idx, k in enumerate(EXPERT_KEYS_ORDER):
            is_q = idx < 4
            if is_q and not self.ablation_flags.get("include_quant", True):
                mask[idx] = False
            elif (not is_q) and not self.ablation_flags.get("include_ml", True):
                mask[idx] = False
            else:
                mask[idx] = bool(row[f"{k}_valid"])
        mask[8] = not self.disable_no_trade
        if not np.any(mask):
            mask[8] = True
        return mask

    def _build_obs(self) -> np.ndarray:
        row = self._cur_df.iloc[self._t]
        price_t = float(row["adj_close"])
        vals: list[float] = [float(row[c]) for c in CONTEXT_FEATURES]

        if self.ablation_flags.get("include_regime", True):
            md = str(row["regime_mkt_dir"])
            vd = str(row["regime_vol"])
            vals += [
                float(md == "Bullish"), float(md == "Bearish"), float(md == "Sideways"), float(md == "Transition"),
                float(vd == "Low"), float(vd == "Medium"), float(vd == "High"),
            ]

        if self.ablation_flags.get("include_portfolio", True):
            vals += [
                float(self.portfolio.position_weight(price_t)),
                float(np.clip(self.portfolio.unrealized_pnl_pct(price_t) * 10.0, -5.0, 5.0)),
                float(min(self.portfolio.holding_bars, 60) / 60.0),
                float(np.clip(self.portfolio.drawdown(price_t) * 10.0, 0.0, 5.0)),
                float(self.portfolio.cash / max(self.portfolio.equity(price_t), 1e-6)),
                float(self._prev_action / 8.0),
            ]

        for idx, k in enumerate(EXPERT_KEYS_ORDER):
            active = bool(row[f"{k}_valid"]) and (
                (idx < 4 and self.ablation_flags.get("include_quant", True)) or
                (idx >= 4 and self.ablation_flags.get("include_ml", True))
            )
            if active:
                vals += [
                    1.0,
                    float(row[f"{k}_dir_score"]),
                    float(np.clip(row[f"{k}_expected_return"] * 10.0, -5.0, 5.0)),
                    float(row[f"{k}_proposed_dir"]),
                    float(np.clip(row.get(f"causal_trail_ret_20_{k}", 0.0) * 100.0, -5.0, 5.0)),
                ]
                if self.ablation_flags.get("include_confidence", True):
                    vals.append(float(row[f"{k}_confidence"]))
                if self.ablation_flags.get("include_uncertainty", True):
                    vals.append(float(row[f"{k}_uncertainty"]))
            else:
                vals += [0.0, 0.0, 0.0, 0.0, 0.0]
                if self.ablation_flags.get("include_confidence", True):
                    vals.append(0.0)
                if self.ablation_flags.get("include_uncertainty", True):
                    vals.append(1.0)

        if self.ablation_flags.get("include_sp05", True):
            sp5_ok = bool(row["sp_05_valid"])
            vals += [
                float(sp5_ok),
                float(np.clip(row["sp_05_downside_risk"] * 10.0, 0.0, 5.0)) if sp5_ok else 0.5,
                float(np.clip(row["sp_05_volatility_forecast"], 0.0, 3.0)) if sp5_ok else 0.25,
                float(row["sp_05_tail_loss_prob"]) if sp5_ok else 0.5,
                float(row["sp_05_high_vol_prob"]) if sp5_ok else 0.5,
                float(row["sp_05_uncertainty"]) if sp5_ok else 1.0,
                float(row["sp_05_trade_suitability"]) if sp5_ok else 0.5,
            ]

        arr = np.nan_to_num(np.asarray(vals, dtype=np.float32), nan=0.0, posinf=5.0, neginf=-5.0)
        return np.clip(arr, -10.0, 10.0)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        opts = options or {}
        if "symbol" in opts and opts["symbol"] in self.symbol_frames:
            self._cur_sym = opts["symbol"]
        else:
            self._cur_sym = self.symbols[int(self.np_random.integers(0, len(self.symbols)))]
        self._cur_df = self.symbol_frames[self._cur_sym]
        max_len = len(self._cur_df) - 2

        if self.split_name == "train" and not opts.get("full_episode", False):
            max_start = max(0, max_len - self.episode_length)
            self._start_idx = int(self.np_random.integers(0, max_start + 1)) if max_start > 0 else 0
            self._end_idx = min(max_len, self._start_idx + self.episode_length)
        else:
            self._start_idx = 0
            self._end_idx = max_len

        self._t = self._start_idx
        self._prev_action = 8
        self.portfolio = PortfolioState(
            initial_capital=self.initial_capital,
            cash=self.initial_capital,
            peak_equity=self.initial_capital,
            last_equity=self.initial_capital,
        )
        self.episode_history = []
        return self._build_obs(), {"symbol": self._cur_sym, "date": str(self._cur_df.iloc[self._t]["date"].date())}

    def step(self, action: int):
        action = int(action)
        masks = self.action_masks()
        invalid_chosen = (action < 0 or action > 8 or not masks[action])
        if invalid_chosen:
            action = 8  # Fail-safe fallback to NO_TRADE

        row = self._cur_df.iloc[self._t]
        mark_t = float(row["adj_close"])
        fill_next = float(row["next_open"])
        next2_open = float(row["next2_open"]) if np.isfinite(row["next2_open"]) else fill_next
        is_zero_vol = bool(row["is_zero_volume"])

        pre_eq = self.portfolio.equity(fill_next)
        pre_dd = self.portfolio.drawdown(fill_next)
        curr_w = self.portfolio.position_weight(fill_next)
        unr_pnl = self.portfolio.unrealized_pnl_pct(fill_next)

        # Retrieve selected expert's proposal (or 0 on NO_TRADE)
        if action == 8:
            prop_dir = 0
            prop_weight = curr_w
            prop_conf = 1.0
            prop_exp_ret = 0.0
        else:
            k = EXPERT_KEYS_ORDER[action]
            prop_dir = int(row[f"{k}_proposed_dir"])
            prop_conf = float(row[f"{k}_confidence"])
            prop_exp_ret = float(row[f"{k}_expected_return"])
            prop_weight = self.risk_ctrl.cfg.max_position_weight * max(0.35, prop_conf) if prop_dir > 0 else 0.0

        # Authoritative Deterministic RiskController Gate
        rdec = self.risk_ctrl.evaluate(
            proposed_direction=prop_dir,
            proposed_weight=prop_weight,
            current_weight=curr_w,
            unrealized_pnl_pct=unr_pnl,
            holding_bars=self.portfolio.holding_bars,
            portfolio_drawdown=pre_dd,
            market_bench_dd_60=float(row["bench_dd_60"]) if np.isfinite(row["bench_dd_60"]) else 0.0,
            market_data_valid=(fill_next > 0.0 and np.isfinite(fill_next)),
            symbol=self._cur_sym,
            strategy_id=ACTION_SPACE_MAPPING[action],
            expected_return=prop_exp_ret,
            confidence=prop_conf,
            signal_timestamp=pd.Timestamp(row["date"]).to_pydatetime(),
        )

        # Execute approved order at next_open (never execute risk-rejected decisions)
        if rdec.approved:
            exec_res = self.executor.execute_target_weight(
                self.portfolio, rdec.approved_target_weight, fill_next, is_zero_volume=is_zero_vol
            )
        else:
            from meta_rl.environment.execution_engine import ExecutionResult
            exec_res = ExecutionResult(False, "NONE", 0.0, fill_next, 0.0, 0.0, 0.0, "RISK_REJECTED")

        # Advance to next bar and mark portfolio to next2_open (exact 1-bar holding valuation)
        new_eq = self.portfolio.update_mark(next2_open)
        new_dd = self.portfolio.drawdown(next2_open)

        reward, r_comp = compute_step_reward(
            prev_equity=pre_eq,
            new_equity=new_eq,
            prev_drawdown=pre_dd,
            new_drawdown=new_dd,
            turnover=exec_res.turnover,
            risk_rejected=(rdec.action_taken == "REJECTED" or invalid_chosen),
            cfg=self.reward_cfg,
        )

        info = {
            "symbol": self._cur_sym,
            "date": str(row["date"].date()),
            "action": action,
            "selected_expert": ACTION_SPACE_MAPPING[action],
            "proposed_dir": prop_dir,
            "risk_action": rdec.action_taken,
            "risk_reasons": rdec.reasons,
            "executed_side": exec_res.side,
            "cost_paid": exec_res.cost_paid,
            "turnover": exec_res.turnover,
            "equity": new_eq,
            "drawdown": new_dd,
            "pos_weight": self.portfolio.position_weight(next2_open),
            "regime_mkt_dir": str(row["regime_mkt_dir"]),
            "regime_vol": str(row["regime_vol"]),
            **r_comp,
        }
        self.episode_history.append(info)

        self._prev_action = action
        self._t += 1
        terminated = self._t >= self._end_idx
        return self._build_obs(), reward, terminated, False, info
