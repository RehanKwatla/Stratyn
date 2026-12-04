"""Paper-only simulation endpoint backed by RiskExecutionBridge."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends

from integration.stratyn_adapters import RiskAssessment
from intelligence_service.dependencies import ServiceContainer, get_container
from intelligence_service.schemas.requests import SimulateRequest
from intelligence_service.schemas.responses import SimulationResponse
from meta_rl.environment.portfolio_manager import PortfolioState

router = APIRouter(prefix="/intel", tags=["simulation"])


@router.post("/simulate", response_model=SimulationResponse)
def simulate_order(
    payload: SimulateRequest,
    container: ServiceContainer = Depends(get_container),
) -> SimulationResponse:
    cash = payload.current_cash if payload.current_cash is not None else payload.initial_capital
    portfolio = PortfolioState(
        initial_capital=payload.initial_capital,
        cash=cash,
        shares=payload.current_shares,
        avg_entry_price=payload.avg_entry_price,
        holding_bars=payload.holding_bars,
        peak_equity=max(payload.initial_capital, cash + payload.current_shares * payload.fill_price),
        last_equity=cash + payload.current_shares * payload.fill_price,
    )

    risk_ctx = None
    if payload.risk_context is not None:
        risk_ctx = RiskAssessment(
            symbol=payload.candidate.symbol,
            data_timestamp=datetime.now(timezone.utc),
            model_version=str(payload.risk_context.get("model_version", "sp05")),
            validity=bool(payload.risk_context.get("validity", True)),
            volatility_forecast=payload.risk_context.get("volatility_forecast"),
            high_vol_prob=payload.risk_context.get("high_vol_prob"),
            tail_loss_prob=payload.risk_context.get("tail_loss_prob"),
            trade_suitability=payload.risk_context.get("trade_suitability"),
            uncertainty=payload.risk_context.get("uncertainty"),
            risk_classification=str(payload.risk_context.get("risk_classification", "LOW")),
        )

    mark_price = payload.mark_price if payload.mark_price is not None else payload.fill_price
    outcome = container.orchestration.simulate(
        candidate=payload.candidate,
        portfolio=portfolio,
        fill_price=payload.fill_price,
        mark_price=mark_price,
        market_bench_dd_60=payload.market_bench_dd_60,
        daily_return=payload.daily_return,
        is_zero_volume=payload.is_zero_volume,
        risk_ctx=risk_ctx,
    )

    decision_id = f"dec_{uuid.uuid4().hex[:16]}"
    order_id = f"ord_{uuid.uuid4().hex[:16]}"
    persisted = container.storage.persist_simulation(
        candidate=payload.candidate,
        outcome=outcome,
        decision_id=decision_id,
        order_id=order_id,
    )

    return SimulationResponse(
        paper_trading_only=outcome.paper_trading_only,
        candidate_id=outcome.candidate_id,
        approved=outcome.risk_decision.approved,
        action_taken=outcome.risk_decision.action_taken,
        approved_target_weight=outcome.risk_decision.approved_target_weight,
        risk_reasons=list(outcome.risk_decision.reasons),
        executed=outcome.execution_result.executed,
        side=outcome.execution_result.side,
        shares_delta=outcome.execution_result.shares_delta,
        fill_price=outcome.execution_result.fill_price,
        cost_paid=outcome.execution_result.cost_paid,
        execution_status=outcome.execution_result.reason,
        portfolio_equity=outcome.portfolio_equity,
        portfolio_cash=outcome.portfolio_cash,
        portfolio_shares=outcome.portfolio_shares,
        persisted=persisted,
    )
