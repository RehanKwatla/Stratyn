"""FastAPI entrypoint for STRATYN Python Intelligence Service."""
from __future__ import annotations

import json
import logging
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from intelligence_service.clients.database import TimescaleStorageClient
from intelligence_service.clients.redis_client import RedisCacheClient
from intelligence_service.config import IntelConfig
from intelligence_service.dependencies import ServiceContainer
from intelligence_service.flow_engine import (
    MarketFlowIntelligenceEngine,
    TredyeDataAdapter,
    TredyeEventAdapter,
)
from intelligence_service.routes import candidates, flow, health, market, orchestration, paper, risk, selection, simulation
from intelligence_service.services.intelligence import IntelligenceEngine
from intelligence_service.services.orchestration import OrchestrationService
from intelligence_service.services.storage import StorageService


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        return json.dumps(payload)


def _configure_logging(level: str) -> None:
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not root_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(_JsonFormatter())
        root_logger.addHandler(handler)


def build_container(config: IntelConfig) -> ServiceContainer:
    db = TimescaleStorageClient(config.database_url)
    redis_client = RedisCacheClient(
        config.redis_url,
        quote_ttl_seconds=config.redis_quote_ttl_seconds,
        health_ttl_seconds=config.redis_health_ttl_seconds,
        context_ttl_seconds=config.redis_context_ttl_seconds,
    )
    storage = StorageService(db=db, redis_cache=redis_client)
    engine = IntelligenceEngine(config=config)
    orchestration = OrchestrationService()
    tredye_data = TredyeDataAdapter(base_url=config.tredye_url)
    tredye_events = TredyeEventAdapter(base_url=config.tredye_url, engine=db._engine)
    flow_engine = MarketFlowIntelligenceEngine(
        data_adapter=tredye_data,
        event_adapter=tredye_events,
        engine=db._engine,
        redis_cache=redis_client,
    )
    return ServiceContainer(
        config=config,
        db=db,
        redis=redis_client,
        storage=storage,
        engine=engine,
        orchestration=orchestration,
        flow_engine=flow_engine,
    )


def create_app(
    config: IntelConfig | None = None,
    container: ServiceContainer | None = None,
) -> FastAPI:
    cfg = config or IntelConfig.from_env()
    if not cfg.paper_trading_only:
        raise RuntimeError("PAPER_TRADING_ONLY must be True")
    _configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not hasattr(app.state, "container") or app.state.container is None:
            app.state.container = container or build_container(cfg)
        yield
        app.state.container.db.dispose()

    app = FastAPI(
        title="STRATYN Python Intelligence Service",
        version="0.1.0",
        docs_url="/docs",
        lifespan=lifespan,
    )
    app.state.container = container

    @app.middleware("http")
    async def correlation_id_middleware(request: Request, call_next):
        req_id = request.headers.get("x-request-id") or str(uuid.uuid4())
        response = await call_next(request)
        response.headers["x-request-id"] = req_id
        return response

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        req_id = request.headers.get("x-request-id") or str(uuid.uuid4())
        logging.getLogger("stratyn.intel").error(
            "Unhandled error on %s (%s): %s",
            request.url.path,
            req_id,
            type(exc).__name__,
        )
        return JSONResponse(
            status_code=500,
            content={
                "status": 500,
                "code": "INTERNAL_ERROR",
                "message": "Internal intelligence service error",
                "request_id": req_id,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            },
        )

    app.include_router(health.router)
    app.include_router(candidates.router)
    app.include_router(flow.router)
    app.include_router(risk.router)
    app.include_router(selection.router)
    app.include_router(simulation.router)
    app.include_router(market.router)
    app.include_router(orchestration.router)
    app.include_router(paper.router)
    return app


app = create_app()

if __name__ == "__main__":
    cfg = IntelConfig.from_env()
    uvicorn.run(
        "intelligence_service.main:app",
        host=cfg.host,
        port=cfg.port,
        log_level=cfg.log_level.lower(),
    )
