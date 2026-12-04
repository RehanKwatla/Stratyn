"""Health endpoint for Python Intelligence Service."""
from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends

from intelligence_service.dependencies import ServiceContainer, get_container
from intelligence_service.schemas.responses import DependencyStatus, HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def get_health(container: ServiceContainer = Depends(get_container)) -> HealthResponse:
    db_state = container.db.check_health()
    redis_state = container.redis.check_health()
    ml_state = container.engine.check_market_lab_health()
    tredye_state = "unverified"
    if container.flow_engine is not None:
        tredye_res = container.flow_engine.data_adapter.fetch_state()
        tredye_state = "healthy" if tredye_res.status == "OK" else "unavailable"

    overall = "healthy" if (db_state == "healthy" and redis_state == "healthy") else "degraded"
    resp = HealthResponse(
        status=overall,
        paper_trading_only=container.config.paper_trading_only,
        timestamp_utc=datetime.now(timezone.utc),
        checks=DependencyStatus(
            timescaledb=db_state,  # type: ignore[arg-type]
            redis=redis_state,  # type: ignore[arg-type]
            market_lab=ml_state,  # type: ignore[arg-type]
            tredye_noti=tredye_state,  # type: ignore[arg-type]
        ),
    )
    container.storage.cache_health(resp.model_dump(mode="json"))
    return resp
