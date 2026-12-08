"""Phase H6 Live Paper Trading & Portfolio Intelligence Endpoints."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from integration.orchestration.contracts import (
    OrchestrationDecision,
    PositionRecord,
)
from integration.paper_trading.contracts import OrderType
from integration.paper_trading.market_data_service import CanonicalMarketDataService
from integration.paper_trading.market_lab_adapter import MarketLabFeedAdapter
from integration.paper_trading.paper_engine import LivePaperTradingEngine
from integration.paper_trading.repository import PaperTradingRepository
from intelligence_service.config import IntelConfig
from intelligence_service.dependencies import ServiceContainer, get_container
from intelligence_service.routes.orchestration import (
    OrchestrationDecideRequest,
    decide_orchestration,
)

router = APIRouter(prefix="/intel/paper", tags=["paper"])

_ENGINE_CACHE: dict[str, LivePaperTradingEngine] = {}


def get_paper_engine(container: ServiceContainer = Depends(get_container)) -> LivePaperTradingEngine:
    key = "default"
    if key not in _ENGINE_CACHE:
        cfg = container.config
        repo = PaperTradingRepository(engine=container.db._engine)
        adapter = MarketLabFeedAdapter(base_url=cfg.market_lab_url)
        mkt_svc = CanonicalMarketDataService(adapter=adapter, redis_client=container.redis._client)
        _ENGINE_CACHE[key] = LivePaperTradingEngine(repo=repo, market_data=mkt_svc)
    return _ENGINE_CACHE[key]


class ExecuteDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    decision_id: str | None = Field(default=None, min_length=1)
    symbol: str | None = Field(default=None, min_length=1)
    order_type: OrderType = "MARKET"
    requested_price: float | None = Field(default=None, gt=0.0)
    stop_loss: float | None = Field(default=None, gt=0.0)
    target_price: float | None = Field(default=None, gt=0.0)
    bypass_session_check: bool = False
    max_decision_age_seconds: float = Field(default=300.0, gt=0.0)


@router.get("/status")
def paper_status(engine: LivePaperTradingEngine = Depends(get_paper_engine)) -> dict[str, Any]:
    port = engine.get_portfolio_state()
    return {
        "status": "ok",
        "paper_trading_only": True,
        "engine_status": port.engine_status,
        "portfolio_id": port.portfolio_id,
        "open_positions_count": port.open_positions_count,
        "pending_orders_count": port.pending_orders_count,
        "market_session": engine.session_mgr.get_status().model_dump(mode="json"),
    }


@router.get("/portfolio")
def paper_portfolio(engine: LivePaperTradingEngine = Depends(get_paper_engine)) -> dict[str, Any]:
    return engine.get_portfolio_state().model_dump(mode="json")


@router.get("/positions")
def paper_positions(engine: LivePaperTradingEngine = Depends(get_paper_engine)) -> dict[str, Any]:
    port = engine.get_portfolio_state()
    return {
        "paper_trading_only": True,
        "count": len(port.positions),
        "positions": [p.model_dump(mode="json") for p in port.positions],
    }


@router.get("/orders")
def paper_orders(
    limit: int = Query(default=50, ge=1, le=200),
    engine: LivePaperTradingEngine = Depends(get_paper_engine),
) -> dict[str, Any]:
    items = engine.repo.list_orders(engine.portfolio_id, limit=limit)
    return {
        "paper_trading_only": True,
        "count": len(items),
        "orders": [o.model_dump(mode="json") for o in items],
    }


@router.get("/orders/{order_id}")
def paper_order_detail(
    order_id: str,
    engine: LivePaperTradingEngine = Depends(get_paper_engine),
) -> dict[str, Any]:
    o = engine.repo.get_order(order_id)
    if o is None:
        raise HTTPException(status_code=404, detail="Paper order not found")
    return o.model_dump(mode="json")


@router.get("/fills")
def paper_fills(
    limit: int = Query(default=50, ge=1, le=200),
    engine: LivePaperTradingEngine = Depends(get_paper_engine),
) -> dict[str, Any]:
    items = engine.repo.list_fills(engine.portfolio_id, limit=limit)
    return {
        "paper_trading_only": True,
        "count": len(items),
        "fills": [f.model_dump(mode="json") for f in items],
    }


@router.get("/trades")
def paper_trades(engine: LivePaperTradingEngine = Depends(get_paper_engine)) -> dict[str, Any]:
    closed = [p.model_dump(mode="json") for p in engine.repo.list_positions(engine.portfolio_id) if p.status == "CLOSED"]
    return {"paper_trading_only": True, "count": len(closed), "trades": closed}


@router.get("/performance")
def paper_performance(engine: LivePaperTradingEngine = Depends(get_paper_engine)) -> dict[str, Any]:
    return engine.get_performance_metrics()


@router.get("/market-status")
def paper_market_status(engine: LivePaperTradingEngine = Depends(get_paper_engine)) -> dict[str, Any]:
    return engine.session_mgr.get_status().model_dump(mode="json")


@router.get("/feed-status")
def paper_feed_status(engine: LivePaperTradingEngine = Depends(get_paper_engine)) -> dict[str, Any]:
    return engine.market_data.feed_health()


@router.post("/start")
def paper_start(engine: LivePaperTradingEngine = Depends(get_paper_engine)) -> dict[str, Any]:
    st = engine.start()
    return {"paper_trading_only": True, "engine_status": st}


@router.post("/pause")
def paper_pause(engine: LivePaperTradingEngine = Depends(get_paper_engine)) -> dict[str, Any]:
    st = engine.pause()
    return {"paper_trading_only": True, "engine_status": st}


@router.post("/resume")
def paper_resume(engine: LivePaperTradingEngine = Depends(get_paper_engine)) -> dict[str, Any]:
    st = engine.resume()
    return {"paper_trading_only": True, "engine_status": st}


@router.post("/orders/{order_id}/cancel")
def paper_cancel_order(
    order_id: str,
    engine: LivePaperTradingEngine = Depends(get_paper_engine),
) -> dict[str, Any]:
    try:
        o = engine.cancel_order(order_id)
        return o.model_dump(mode="json")
    except KeyError:
        raise HTTPException(status_code=404, detail="Paper order not found")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/execute-decision")
def paper_execute_decision(
    payload: ExecuteDecisionRequest,
    container: ServiceContainer = Depends(get_container),
    engine: LivePaperTradingEngine = Depends(get_paper_engine),
) -> dict[str, Any]:
    if not payload.decision_id and not payload.symbol:
        raise HTTPException(
            status_code=400,
            detail="Either decision_id or symbol must be provided",
        )

    if payload.decision_id:
        raw_dec = container.db.get_orchestration_decision(payload.decision_id)
        if raw_dec is None:
            raise HTTPException(
                status_code=404,
                detail=f"Orchestration decision not found: {payload.decision_id}",
            )
        decision = OrchestrationDecision.model_validate(raw_dec)
        if payload.symbol is not None:
            req_sym = payload.symbol.strip().upper()
            if decision.symbol.upper() != req_sym:
                raise HTTPException(
                    status_code=400,
                    detail=f"Decision symbol mismatch: decision has {decision.symbol}, request has {req_sym}",
                )
    else:
        assert payload.symbol is not None
        port_state = engine.get_portfolio_state()
        port_positions = {
            p.symbol: PositionRecord(
                symbol=p.symbol,
                direction=1 if p.side == "LONG" else -1,
                quantity=p.net_quantity,
                avg_entry_price=p.avg_entry_price,
                current_price=p.mark_price,
            )
            for p in port_state.positions
            if p.status == "OPEN" and p.net_quantity > 0.0
        }
        decision = decide_orchestration(
            OrchestrationDecideRequest(
                symbol=payload.symbol,
                include_market_lab=True,
                include_tredye=True,
                total_value=port_state.portfolio_value or port_state.initial_capital,
                available_capital=port_state.available_cash,
                positions=port_positions,
                execute_paper=False,
                persist=True,
            ),
            container=container,
        )

    if decision.action not in ("BUY", "SELL"):
        return {
            "paper_trading_only": True,
            "decision": decision.model_dump(mode="json"),
            "order": None,
        }

    order = engine.submit_from_decision(
        decision=decision,
        order_type=payload.order_type,
        requested_price=payload.requested_price,
        stop_loss=payload.stop_loss,
        target_price=payload.target_price,
        bypass_session_check=payload.bypass_session_check,
        max_decision_age_seconds=payload.max_decision_age_seconds if payload.decision_id else None,
    )
    return {
        "paper_trading_only": True,
        "decision": decision.model_dump(mode="json"),
        "order": order.model_dump(mode="json"),
    }
