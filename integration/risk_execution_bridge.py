"""G6 Risk and Execution Integration Bridge (Paper-Trading Only, Fail-Closed)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from integration.candidate_contract import CandidateSignal
from integration.stratyn_adapters import RiskAssessment
from meta_rl.environment.execution_engine import DeliveryExecutionEngine, ExecutionResult
from meta_rl.environment.portfolio_manager import PortfolioState
from meta_rl.environment.risk_controller import DeterministicRiskController, RiskDecision

PAPER_TRADING_ONLY = True  # Non-negotiable Phase G deployment boundary


@dataclass
class BridgeOutcome:
    paper_trading_only: bool
    candidate_id: str
    risk_decision: RiskDecision
    execution_result: ExecutionResult
    portfolio_equity: float
    portfolio_cash: float
    portfolio_shares: float


class RiskExecutionBridge:
    """Connects validated CandidateSignal -> DeterministicRiskController -> DeliveryExecutionEngine -> PortfolioState."""

    def __init__(
        self,
        risk_ctrl: DeterministicRiskController | None = None,
        executor: DeliveryExecutionEngine | None = None,
    ) -> None:
        self.risk_ctrl = risk_ctrl or DeterministicRiskController()
        self.executor = executor or DeliveryExecutionEngine()
        self.paper_trading_only = PAPER_TRADING_ONLY

    def process_candidate(
        self,
        candidate: CandidateSignal,
        portfolio: PortfolioState,
        fill_price: float,
        mark_price: float,
        market_bench_dd_60: float = 0.0,
        daily_return: float = 0.0,
        is_zero_volume: bool = False,
        risk_ctx: RiskAssessment | None = None,
    ) -> BridgeOutcome:
        if not self.paper_trading_only:
            raise RuntimeError("Live brokerage execution is prohibited in Phase G")

        # Fail-closed on invalid candidate
        if not candidate.validity:
            rdec = RiskDecision(False, portfolio.position_weight(mark_price), "REJECTED", ["INVALID_CANDIDATE_SIGNAL"])
            eres = ExecutionResult(False, "NONE", 0.0, fill_price, 0.0, 0.0, 0.0, "RISK_REJECTED")
            return BridgeOutcome(True, candidate.candidate_id, rdec, eres, portfolio.equity(mark_price), portfolio.cash, portfolio.shares)

        curr_w = portfolio.position_weight(fill_price) if (fill_price > 0 and fill_price == fill_price) else 0.0
        unr_pnl = portfolio.unrealized_pnl_pct(fill_price) if (fill_price > 0 and fill_price == fill_price) else 0.0
        p_dd = portfolio.drawdown(fill_price) if (fill_price > 0 and fill_price == fill_price) else 0.0

        # Confidence-independent fallback weight when candidate.confidence is None
        eff_conf = candidate.confidence if candidate.confidence is not None else 0.50
        if candidate.direction > 0:
            prop_w = self.risk_ctrl.cfg.max_position_weight * max(0.35, eff_conf)
        elif candidate.direction == 0:
            prop_w = curr_w
        else:
            prop_w = 0.0

        # SP-05 optional risk-context gating for new entries (never blocks SELL exits!)
        if candidate.direction > 0 and curr_w <= 1e-6 and risk_ctx is not None and risk_ctx.risk_classification == "HIGH":
            rdec = RiskDecision(False, curr_w, "REJECTED", ["SP05_HIGH_RISK_GATE"])
            eres = ExecutionResult(False, "NONE", 0.0, fill_price, 0.0, 0.0, 0.0, "RISK_REJECTED")
            return BridgeOutcome(True, candidate.candidate_id, rdec, eres, portfolio.equity(mark_price), portfolio.cash, portfolio.shares)

        rdec = self.risk_ctrl.evaluate(
            proposed_direction=candidate.direction,
            proposed_weight=prop_w,
            current_weight=curr_w,
            unrealized_pnl_pct=unr_pnl,
            holding_bars=portfolio.holding_bars,
            portfolio_drawdown=p_dd,
            market_bench_dd_60=market_bench_dd_60,
            market_data_valid=(fill_price > 0.0 and fill_price == fill_price),
            symbol=candidate.symbol,
            strategy_id=candidate.strategy_id,
            expected_return=candidate.expected_return if candidate.expected_return is not None else 0.0,
            estimated_risk=risk_ctx.volatility_forecast if (risk_ctx and risk_ctx.volatility_forecast is not None) else 0.20,
            confidence=eff_conf,
            daily_return=daily_return,
            signal_timestamp=candidate.signal_timestamp,
        )

        if rdec.approved:
            eres = self.executor.execute_target_weight(portfolio, rdec.approved_target_weight, fill_price, is_zero_volume=is_zero_volume)
        else:
            eres = ExecutionResult(False, "NONE", 0.0, fill_price, 0.0, 0.0, 0.0, "RISK_REJECTED")

        new_eq = portfolio.update_mark(mark_price)
        return BridgeOutcome(True, candidate.candidate_id, rdec, eres, new_eq, portfolio.cash, portfolio.shares)
