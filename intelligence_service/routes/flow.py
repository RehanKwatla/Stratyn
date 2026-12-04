"""Internal Python endpoints for Market Flow Intelligence, Source Availability & Events SSE."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse

from intelligence_service.dependencies import ServiceContainer, get_container

router = APIRouter(prefix="/intel", tags=["flow"])


@router.get("/flow/universe")
def get_flow_universe(
    q: str | None = Query(default=None),
    feed_tier: str | None = Query(default=None),
    dominance_side: str | None = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=100),
    container: ServiceContainer = Depends(get_container),
) -> dict[str, Any]:
    if container.flow_engine is None:
        raise HTTPException(status_code=503, detail="Flow engine not initialized")
    return container.flow_engine.query_universe_page(
        q=q,
        feed_tier=feed_tier,
        dominance_side=dominance_side,
        page=page,
        page_size=page_size,
    )


@router.get("/flow/{symbol}")
def get_flow_intelligence(
    symbol: str,
    persist: bool = Query(default=False),
    container: ServiceContainer = Depends(get_container),
) -> dict[str, Any]:
    if container.flow_engine is None:
        raise HTTPException(status_code=503, detail="Flow engine not initialized")
    res = container.flow_engine.analyze_symbol(symbol, persist=persist)
    ctx = res.context
    if ctx is None:
        return {
            "symbol": res.symbol,
            "classification": "UNAVAILABLE",
            "source": "tredye_noti",
            "source_timestamp": None,
            "received_timestamp": datetime.now(timezone.utc).isoformat(),
            "freshness": "UNAVAILABLE",
            "quality": "UNAVAILABLE",
            "metrics": {
                "ltp": None,
                "vwap": None,
                "poc": None,
                "val": None,
                "vah": None,
                "buy_pct": None,
                "sell_pct": None,
                "book_buy_pct": None,
                "cvd": None,
                "imbalance": None,
                "rupee_flow_cr": None,
                "strength_score": None,
            },
            "aggressor": {
                "buy_volume": None,
                "sell_volume": None,
                "samples": None,
                "reliable": False,
                "status": "UNAVAILABLE",
            },
            "order_blocks": None,
            "errors": res.errors,
        }

    return {
        "symbol": res.symbol,
        "classification": res.dominance_side,
        "source": ctx.source_name,
        "source_timestamp": ctx.source_ts_utc.isoformat() if ctx.source_ts_utc else None,
        "received_timestamp": ctx.receive_ts_utc.isoformat(),
        "freshness": ctx.freshness_status,
        "quality": "AVAILABLE" if res.dominance_side != "UNAVAILABLE" else "UNAVAILABLE",
        "metrics": {
            "ltp": ctx.ltp,
            "vwap": ctx.vwap,
            "poc": ctx.poc,
            "val": ctx.val,
            "vah": ctx.vah,
            "buy_pct": ctx.buy_pct,
            "sell_pct": ctx.sell_pct,
            "book_buy_pct": ctx.book_buy_pct,
            "cvd": ctx.cvd.value if ctx.cvd else None,
            "imbalance": ctx.imb,
            "rupee_flow_cr": ctx.rupee_flow_cr,
            "strength_score": ctx.strength_score,
        },
        "aggressor": {
            "buy_volume": ctx.aggressor.buy_vol if ctx.aggressor else None,
            "sell_volume": ctx.aggressor.sell_vol if ctx.aggressor else None,
            "samples": ctx.aggressor.samples if ctx.aggressor else None,
            "reliable": ctx.aggressor.reliable if ctx.aggressor else False,
            "status": ctx.aggressor.status if ctx.aggressor else "UNAVAILABLE",
        },
        "order_blocks": ctx.primary_ob,
        "errors": res.errors,
    }


@router.get("/flow/{symbol}/history")
def get_flow_history(
    symbol: str,
    start: datetime | None = Query(default=None),
    end: datetime | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    container: ServiceContainer = Depends(get_container),
) -> dict[str, Any]:
    if container.flow_engine is None:
        raise HTTPException(status_code=503, detail="Flow engine not initialized")
    if start is not None and end is not None and start > end:
        raise HTTPException(status_code=400, detail="start must be <= end")
    canon = container.flow_engine.data_adapter.mapper.to_canonical(symbol)
    rows = container.flow_engine.query_flow_history(
        canon, start_utc=start, end_utc=end, limit=limit
    )
    return {
        "symbol": canon,
        "count": len(rows),
        "limit": limit,
        "snapshots": rows,
    }


@router.get("/sources/{symbol}")
def get_source_availability(
    symbol: str,
    container: ServiceContainer = Depends(get_container),
) -> dict[str, Any]:
    if container.flow_engine is None:
        raise HTTPException(status_code=503, detail="Flow engine not initialized")
    canon = container.flow_engine.data_adapter.mapper.to_canonical(symbol)
    feed_tier = container.flow_engine.get_primary_feed_tier(canon)
    caps = container.flow_engine.get_source_availability(canon)
    formatted = []
    for c in caps:
        formatted.append(
            {
                "capability": c["capability"],
                "source_name": c["source_name"],
                "available": bool(c["available"]),
                "freshness_status": c["freshness_status"],
                "source_timestamp": c["source_ts_utc"].isoformat() if c.get("source_ts_utc") else None,
                "received_timestamp": c["receive_ts_utc"].isoformat() if c.get("receive_ts_utc") else None,
            }
        )
    return {
        "symbol": canon,
        "primary_price_feed_tier": feed_tier,
        "capabilities": formatted,
    }


@router.get("/events/stream")
def stream_events(container: ServiceContainer = Depends(get_container)) -> StreamingResponse:
    def _event_gen():
        now_iso = datetime.now(timezone.utc).isoformat()
        yield f"id: hb-{int(datetime.now(timezone.utc).timestamp())}\nevent: heartbeat\ndata: {json.dumps({'timestamp_utc': now_iso, 'source': 'stratyn-intelligence'})}\n\n"
        if container.flow_engine and container.flow_engine.event_adapter:
            events = container.flow_engine.event_adapter.poll_sse_once(timeout_sec=1.0, max_events=10)
            for ev in events:
                payload = {
                    "event_id": ev.event_id,
                    "event_type": ev.event_type,
                    "symbol": ev.symbol_id,
                    "event_timestamp": ev.event_ts_utc.isoformat(),
                    "received_timestamp": ev.receive_ts_utc.isoformat(),
                    "data": ev.payload,
                }
                yield f"id: {ev.event_id}\nevent: {ev.event_type}\ndata: {json.dumps(payload, default=str)}\n\n"

    return StreamingResponse(
        _event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
