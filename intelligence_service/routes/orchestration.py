"""Hybrid Meta-RL Trading Orchestration Endpoints (H5.5)."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from integration.orchestration.contracts import (
    OrchestrationDecision,
    PortfolioConstraints,
    PositionRecord,
)
from integration.orchestration.decision_engine import RiskAwareDecisionEngine
from integration.orchestration.market_state import MarketStateBuilder
from integration.orchestration.portfolio_state import build_portfolio_snapshot
from intelligence_service.dependencies import ServiceContainer, get_container

router = APIRouter(prefix="/intel/orchestration", tags=["orchestration"])

_DECISION_ENGINE = RiskAwareDecisionEngine()
_MARKET_STATE_BUILDER = MarketStateBuilder()


class OrchestrationDecideRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    symbol: str = Field(min_length=1)
    include_market_lab: bool = True
    include_tredye: bool = True
    total_value: float = Field(default=100000.0, gt=0.0)
    available_capital: float = Field(default=100000.0, ge=0.0)
    positions: dict[str, PositionRecord] = Field(default_factory=dict)
    execute_paper: bool = False
    persist: bool = True


@router.get("/status")
def orchestration_status(container: ServiceContainer = Depends(get_container)) -> dict[str, Any]:
    return {
        "status": "ok",
        "paper_trading_only": True,
        "schema_version": "1.0.0",
        "meta_rl_policy_mode": "hybrid_with_deterministic_fallback",
        "sp05_authority": "enforced",
        "db_connected": container.db.check_health() == "healthy",
    }


@router.get("/portfolio")
def orchestration_portfolio(
    total_value: float = Query(default=100000.0, gt=0.0),
    available_capital: float = Query(default=100000.0, ge=0.0),
) -> dict[str, Any]:
    snap = build_portfolio_snapshot(total_value=total_value, available_capital=available_capital)
    return snap.model_dump(mode="json")


@router.get("/decisions")
def list_decisions(
    limit: int = Query(default=25, ge=1, le=200),
    container: ServiceContainer = Depends(get_container),
) -> dict[str, Any]:
    items = container.db.list_orchestration_decisions(limit=limit)
    return {"count": len(items), "decisions": items}


@router.get("/decisions/{decision_id}")
def get_decision(
    decision_id: str,
    container: ServiceContainer = Depends(get_container),
) -> dict[str, Any]:
    item = container.db.get_orchestration_decision(decision_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Orchestration decision not found")
    return item


@router.post("/decide", response_model=OrchestrationDecision)
def decide_orchestration(
    payload: OrchestrationDecideRequest,
    container: ServiceContainer = Depends(get_container),
) -> OrchestrationDecision:
    canon, data_ts, cands, sym_df = container.engine.generate_candidates(
        symbol=payload.symbol,
        include_market_lab=payload.include_market_lab,
    )
    flow_ctx: dict[str, Any] | None = None
    if payload.include_tredye and container.flow_engine is not None:
        flow_res = container.flow_engine.analyze_symbol(canon, persist=False)
        if flow_res.context is not None:
            ctx = flow_res.context
            flow_ctx = {
                "classification": flow_res.dominance_side,
                "freshness": ctx.freshness_status,
                "metrics": {
                    "ltp": ctx.ltp,
                    "cvd": ctx.cvd.value if ctx.cvd else None,
                    "imbalance": ctx.imb,
                },
            }
        if flow_res.candidate is not None:
            cands.append(flow_res.candidate)

    risk_ctx = container.engine.assess_risk(canon)
    market_state = _MARKET_STATE_BUILDER.build(
        symbol=canon,
        sym_df=sym_df,
        data_timestamp=data_ts,
        as_of_utc=datetime.now(timezone.utc),
        risk_assessment=risk_ctx,
        flow_context=flow_ctx,
    )
    price = market_state.ltp or market_state.close
    portfolio = build_portfolio_snapshot(
        total_value=payload.total_value,
        available_capital=payload.available_capital,
        positions=payload.positions,
    )
    # Hard constraints are server-owned (client cannot override RiskConfig limits)
    constraints = PortfolioConstraints()
    decision = _DECISION_ENGINE.decide(
        symbol=canon,
        candidates=cands,
        market_state=market_state,
        portfolio=portfolio,
        constraints=constraints,
        price=price,
        risk_ctx=risk_ctx,
        execute_paper=payload.execute_paper,
    )
    if payload.persist:
        decision.persisted = container.db.persist_orchestration_decision(decision)
    return decision
