"""Dependency container and FastAPI dependency providers."""
from __future__ import annotations

from dataclasses import dataclass

from fastapi import Request

from intelligence_service.clients.database import TimescaleStorageClient
from intelligence_service.clients.redis_client import RedisCacheClient
from intelligence_service.config import IntelConfig
from intelligence_service.flow_engine.market_flow_engine import MarketFlowIntelligenceEngine
from intelligence_service.services.intelligence import IntelligenceEngine
from intelligence_service.services.orchestration import OrchestrationService
from intelligence_service.services.storage import StorageService


@dataclass
class ServiceContainer:
    config: IntelConfig
    db: TimescaleStorageClient
    redis: RedisCacheClient
    storage: StorageService
    engine: IntelligenceEngine
    orchestration: OrchestrationService
    flow_engine: MarketFlowIntelligenceEngine | None = None


def get_container(request: Request) -> ServiceContainer:
    return request.app.state.container
