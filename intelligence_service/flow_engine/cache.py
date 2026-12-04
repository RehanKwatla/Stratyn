"""Redis cache helpers for NSE universe metadata, feed-tier counts, and REST scheduler state."""
from __future__ import annotations

from typing import Any

from intelligence_service.clients.redis_client import RedisCacheClient


class FlowUniverseCache:
    """Fault-isolated Redis cache for H4.2 universe & feed-tier metadata."""

    def __init__(self, redis_client: RedisCacheClient, default_ttl_seconds: int = 300) -> None:
        self.redis = redis_client
        self.default_ttl_seconds = default_ttl_seconds

    def set_universe_summary(self, summary: dict[str, Any], ttl_seconds: int | None = None) -> bool:
        return self.redis._set_json(
            "stratyn:universe:summary",
            summary,
            ttl_seconds or self.default_ttl_seconds,
        )

    def get_universe_summary(self) -> dict[str, Any] | None:
        return self.redis._get_json("stratyn:universe:summary")

    def set_tier_counts(self, counts: dict[str, int], ttl_seconds: int | None = None) -> bool:
        return self.redis._set_json(
            "stratyn:universe:tier_counts",
            counts,
            ttl_seconds or self.default_ttl_seconds,
        )

    def get_tier_counts(self) -> dict[str, Any] | None:
        return self.redis._get_json("stratyn:universe:tier_counts")

    def set_symbol_metadata(
        self, symbol: str, metadata: dict[str, Any], ttl_seconds: int | None = None
    ) -> bool:
        return self.redis._set_json(
            f"stratyn:universe:symbol:{symbol.strip().upper()}",
            metadata,
            ttl_seconds or self.default_ttl_seconds,
        )

    def get_symbol_metadata(self, symbol: str) -> dict[str, Any] | None:
        return self.redis._get_json(f"stratyn:universe:symbol:{symbol.strip().upper()}")

    def set_scheduler_state(self, state: dict[str, Any], ttl_seconds: int | None = None) -> bool:
        return self.redis._set_json(
            "stratyn:universe:rest_scheduler",
            state,
            ttl_seconds or self.default_ttl_seconds,
        )

    def get_scheduler_state(self) -> dict[str, Any] | None:
        return self.redis._get_json("stratyn:universe:rest_scheduler")
