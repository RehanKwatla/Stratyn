"""Storage coordination service combining TimescaleDB persistence and Redis caching."""
from __future__ import annotations

import pandas as pd

from integration.candidate_contract import CandidateSignal
from integration.risk_execution_bridge import BridgeOutcome
from intelligence_service.clients.database import TimescaleStorageClient
from intelligence_service.clients.redis_client import RedisCacheClient


class StorageService:
    """Coordinates PostgreSQL/TimescaleDB persistence with fault-isolated Redis caching."""

    def __init__(self, db: TimescaleStorageClient, redis_cache: RedisCacheClient) -> None:
        self.db = db
        self.redis = redis_cache

    def persist_candidates(self, candidates: list[CandidateSignal]) -> bool:
        return self.db.persist_candidates(candidates)

    def persist_ohlcv(self, symbol: str, df: pd.DataFrame, provider: str = "parquet_snapshot") -> int:
        return self.db.persist_ohlcv(symbol, df, provider=provider)

    def persist_simulation(
        self,
        candidate: CandidateSignal,
        outcome: BridgeOutcome,
        decision_id: str,
        order_id: str,
    ) -> bool:
        return self.db.persist_simulation_outcome(
            candidate=candidate,
            outcome=outcome,
            decision_id=decision_id,
            order_id=order_id,
        )

    def cache_health(self, payload: dict) -> bool:
        return self.redis.set_service_health("stratyn-intelligence", payload)

    def cache_market_context(self, symbol: str, payload: dict) -> bool:
        ok = self.redis.set_context(f"market:{symbol.upper()}", payload)
        if payload.get("latest_bar"):
            self.redis.set_quote(symbol, payload["latest_bar"])
            self.redis.set_feed_freshness(
                symbol,
                {
                    "status": payload.get("status"),
                    "provider": payload.get("provider"),
                    "timestamp": payload["latest_bar"].get("date"),
                },
            )
        return ok
