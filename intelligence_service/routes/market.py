"""Validated market data and causal context endpoint."""
from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends, Query

from intelligence_service.dependencies import ServiceContainer, get_container
from intelligence_service.schemas.responses import MarketDataResponse

router = APIRouter(prefix="/intel", tags=["market"])


@router.get("/market/{symbol}", response_model=MarketDataResponse)
def get_market_data(
    symbol: str,
    as_of: datetime | None = Query(default=None),
    container: ServiceContainer = Depends(get_container),
) -> MarketDataResponse:
    ctx = container.engine.get_market_context(symbol, as_of=as_of)
    container.storage.cache_market_context(ctx["symbol"], ctx)
    return MarketDataResponse(**ctx)
