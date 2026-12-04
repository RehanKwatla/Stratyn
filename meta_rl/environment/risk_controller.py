"""Independent Deterministic Fail-Closed Risk Controller (delegates to authentic Quant RiskController when present)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from meta_rl.experts.quant_adapters import load_authentic_quant_risk_controller


@dataclass
class RiskConfig:
    max_position_weight: float = 0.95       # single-asset episode max allocation (95% leaving 5% cash reserve)
    position_stop_loss: float = 0.06        # 6% hard stop loss -> forced EXIT
    max_holding_bars: int = 60              # max holding period -> forced EXIT
    halt_drawdown: float = 0.12             # 12% portfolio drawdown -> halt new entries
    flatten_drawdown: float = 0.20          # 20% portfolio drawdown -> forced EXIT
    market_stress_dd: float = 0.14          # NIFTY 60d DD <= -14% -> halt new entries
    allow_short_selling: bool = False       # Indian equity delivery: long-only

    @classmethod
    def from_training_config(cls, config_path: Path | str) -> "RiskConfig":
        """Load RiskConfig overrides from a hybrid_training_config.json file."""
        raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
        sec = raw.get("execution_and_risk", {})
        defaults = cls()
        return cls(
            max_position_weight=float(sec.get("max_position_weight", defaults.max_position_weight)),
            position_stop_loss=float(sec.get("position_stop_loss", defaults.position_stop_loss)),
            max_holding_bars=int(sec.get("max_holding_bars", defaults.max_holding_bars)),
            halt_drawdown=float(sec.get("halt_drawdown", defaults.halt_drawdown)),
            flatten_drawdown=float(sec.get("flatten_drawdown", defaults.flatten_drawdown)),
            market_stress_dd=float(sec.get("market_stress_dd", defaults.market_stress_dd)),
            allow_short_selling=bool(sec.get("allow_short_selling", defaults.allow_short_selling)),
        )


@dataclass
class RiskDecision:
    approved: bool
    approved_target_weight: float
    action_taken: str       # "APPROVED", "MODIFIED", "REJECTED", "FORCED_EXIT", "HOLD_CASH"
    reasons: list[str]


class DeterministicRiskController:
    """Fail-closed hard-risk authority delegating pre-trade checks to authentic Quant RiskController."""

    def __init__(self, cfg: RiskConfig | None = None):
        self.cfg = cfg or RiskConfig()
        self.using_authentic_quant_risk = False
        self._quant_rc = None
        self._SignalDirection = None
        self._StrategySignal = None

        ok, q_rc_cls, _ = load_authentic_quant_risk_controller()
        if ok and q_rc_cls is not None:
            try:
                from models.quant_engine.common.signal_schema import SignalDirection, StrategySignal  # type: ignore
                from models.quant_engine.portfolio_risk_quant.risk_controller import RiskLimitsConfig  # type: ignore

                limits = RiskLimitsConfig(
                    max_position_weight=self.cfg.max_position_weight,
                    max_portfolio_exposure=1.0,
                    min_cash_reserve=max(0.0, 1.0 - self.cfg.max_position_weight),
                    max_drawdown_limit=self.cfg.halt_drawdown,
                    daily_loss_limit=0.10,
                    allow_short_selling=self.cfg.allow_short_selling,
                )
                self._quant_rc = q_rc_cls(limits)
                self._SignalDirection = SignalDirection
                self._StrategySignal = StrategySignal
                self.using_authentic_quant_risk = True
            except Exception:
                self.using_authentic_quant_risk = False
                self._quant_rc = None

    def evaluate(
        self,
        proposed_direction: int,        # +1 (BUY), -1 (SELL/EXIT), 0 (HOLD/NO_TRADE)
        proposed_weight: float,
        current_weight: float,
        unrealized_pnl_pct: float,
        holding_bars: int,
        portfolio_drawdown: float,
        market_bench_dd_60: float,
        market_data_valid: bool = True,
        symbol: str = "SINGLE_ASSET",
        strategy_id: str = "meta_rl_selector",
        expected_return: float = 0.01,
        estimated_risk: float = 0.20,
        confidence: float = 0.80,
        holding_period: int = 5,
        daily_return: float = 0.0,
        signal_timestamp: datetime | None = None,
    ) -> RiskDecision:
        reasons: list[str] = []

        # 0. Fail closed on invalid / non-finite state or out-of-domain direction/metadata
        if (
            not market_data_valid
            or proposed_direction not in (-1, 0, 1)
            or not (
                np.isfinite(proposed_weight) and np.isfinite(current_weight) and
                np.isfinite(unrealized_pnl_pct) and np.isfinite(portfolio_drawdown) and
                np.isfinite(market_bench_dd_60) and np.isfinite(expected_return) and
                np.isfinite(estimated_risk) and np.isfinite(confidence) and
                np.isfinite(daily_return)
            )
            or estimated_risk < 0.0
            or not (0.0 <= confidence <= 1.0)
        ):
            return RiskDecision(False, current_weight, "REJECTED", ["FAIL_CLOSED_INVALID_INPUT"])

        has_pos = current_weight > 1e-6

        # 1. Forced exits on held positions (override any BUY/HOLD/NO_TRADE!)
        if has_pos:
            if unrealized_pnl_pct <= -self.cfg.position_stop_loss:
                reasons.append("FORCED_EXIT_STOP_LOSS")
            if self.cfg.max_holding_bars > 0 and holding_bars >= self.cfg.max_holding_bars:
                reasons.append("FORCED_EXIT_MAX_HOLDING")
            if portfolio_drawdown >= self.cfg.flatten_drawdown:
                reasons.append("FORCED_EXIT_DRAWDOWN_FLATTEN")
            if reasons:
                return RiskDecision(True, 0.0, "FORCED_EXIT", reasons)

        # 2. De-risking / EXIT requests are always approved
        if proposed_direction < 0:
            if has_pos:
                return RiskDecision(True, 0.0, "APPROVED", ["EXIT_EXISTING_POSITION"])
            if not self.cfg.allow_short_selling:
                return RiskDecision(False, 0.0, "REJECTED", ["SHORT_NOT_ALLOWED"])

        # 3. HOLD or NO_TRADE preserves existing position untouched
        if proposed_direction == 0:
            return RiskDecision(True, current_weight, "APPROVED" if has_pos else "HOLD_CASH", ["KEEP_CURRENT_STATE"])

        # 4. New BUY entry checks
        if proposed_direction > 0:
            if has_pos:
                return RiskDecision(True, current_weight, "APPROVED", ["ALREADY_IN_POSITION_HOLD"])
            if market_bench_dd_60 <= -self.cfg.market_stress_dd:
                return RiskDecision(False, 0.0, "REJECTED", ["MARKET_STRESS_HALT"])

            # Authentic Quant RiskController hard pre-trade enforcement when available
            if self.using_authentic_quant_risk and self._quant_rc is not None:
                sig_ts = signal_timestamp or datetime.now(timezone.utc)
                if sig_ts.tzinfo is None:
                    sig_ts = sig_ts.replace(tzinfo=timezone.utc)
                sig = self._StrategySignal(
                    strategy_id=str(strategy_id or "meta_rl_selector"),
                    strategy_type="portfolio_risk_quant",
                    symbol=symbol,
                    timestamp=sig_ts,
                    direction=self._SignalDirection.LONG,
                    signal_strength=1.0,
                    expected_return=float(expected_return),
                    estimated_risk=float(estimated_risk),
                    confidence=float(confidence),
                    holding_period=max(1, int(holding_period)),
                    valid=True,
                )
                q_dec = self._quant_rc.evaluate_order(
                    signal=sig,
                    proposed_weight=float(max(0.0, proposed_weight)),
                    current_weights={symbol: float(current_weight)},
                    current_cash_fraction=float(max(0.0, 1.0 - current_weight)),
                    current_drawdown=float(max(0.0, portfolio_drawdown)),
                    daily_return=float(daily_return),
                )
                if not q_dec.approved:
                    return RiskDecision(False, float(q_dec.approved_weight), "REJECTED", list(q_dec.reasons))
                if q_dec.approved_weight < proposed_weight - 1e-6:
                    return RiskDecision(True, float(q_dec.approved_weight), "MODIFIED", ["QUANT_RC_CAPPED_WEIGHT"])
                return RiskDecision(True, float(q_dec.approved_weight), "APPROVED", ["QUANT_RC_APPROVED"])

            # Fallback deterministic rules (ML-only diagnostic mode when quant_layer absent)
            if portfolio_drawdown >= self.cfg.halt_drawdown:
                return RiskDecision(False, 0.0, "REJECTED", ["PORTFOLIO_DRAWDOWN_HALT"])
            capped = float(min(max(0.0, proposed_weight), self.cfg.max_position_weight))
            if capped < proposed_weight - 1e-6:
                return RiskDecision(True, capped, "MODIFIED", ["CAPPED_TO_MAX_POSITION_WEIGHT"])
            return RiskDecision(True, capped, "APPROVED", ["NEW_ENTRY_APPROVED"])

        return RiskDecision(False, current_weight, "REJECTED", ["UNHANDLED_STATE"])
