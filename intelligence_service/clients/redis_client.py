"""Redis cache client with explicit TTLs and fault-isolated degradation."""
from __future__ import annotations

import json
import logging
from typing import Any

import redis

logger = logging.getLogger(__name__)


class RedisCacheClient:
    """Short-lived cache for quotes, feed freshness, service health, and derived context."""

    def __init__(
        self,
        redis_url: str | None,
        quote_ttl_seconds: int = 300,
        health_ttl_seconds: int = 30,
        context_ttl_seconds: int = 300,
        client: Any | None = None,
    ) -> None:
        self._redis_url = redis_url
        self.quote_ttl_seconds = quote_ttl_seconds
        self.health_ttl_seconds = health_ttl_seconds
        self.context_ttl_seconds = context_ttl_seconds
        if client is not None:
            self._client = client
        elif redis_url:
            self._client = redis.Redis.from_url(
                redis_url,
                decode_responses=True,
                socket_connect_timeout=1.0,
                socket_timeout=1.0,
            )
        else:
            self._client = None

    def check_health(self) -> str:
        if self._client is None:
            return "unverified"
        try:
            ok = bool(self._client.ping())
            return "healthy" if ok else "unavailable"
        except Exception as exc:
            logger.warning("Redis health check failed: %s", type(exc).__name__)
            return "unavailable"

    def set_quote(self, symbol: str, payload: dict[str, Any], ttl_seconds: int | None = None) -> bool:
        return self._set_json(f"stratyn:quote:{symbol.upper()}", payload, ttl_seconds or self.quote_ttl_seconds)

    def get_quote(self, symbol: str) -> dict[str, Any] | None:
        return self._get_json(f"stratyn:quote:{symbol.upper()}")

    def set_feed_freshness(self, symbol: str, payload: dict[str, Any], ttl_seconds: int | None = None) -> bool:
        return self._set_json(
            f"stratyn:freshness:{symbol.upper()}",
            payload,
            ttl_seconds or self.quote_ttl_seconds,
        )

    def get_feed_freshness(self, symbol: str) -> dict[str, Any] | None:
        return self._get_json(f"stratyn:freshness:{symbol.upper()}")

    def set_service_health(self, service_name: str, payload: dict[str, Any], ttl_seconds: int | None = None) -> bool:
        return self._set_json(
            f"stratyn:health:{service_name}",
            payload,
            ttl_seconds or self.health_ttl_seconds,
        )

    def get_service_health(self, service_name: str) -> dict[str, Any] | None:
        return self._get_json(f"stratyn:health:{service_name}")

    def set_context(self, key: str, payload: dict[str, Any], ttl_seconds: int | None = None) -> bool:
        return self._set_json(
            f"stratyn:ctx:{key}",
            payload,
            ttl_seconds or self.context_ttl_seconds,
        )

    def get_context(self, key: str) -> dict[str, Any] | None:
        return self._get_json(f"stratyn:ctx:{key}")

    def _set_json(self, key: str, payload: dict[str, Any], ttl_seconds: int) -> bool:
        if self._client is None:
            return False
        try:
            self._client.setex(key, int(ttl_seconds), json.dumps(payload, default=str))
            return True
        except Exception as exc:
            logger.warning("Redis setex failed for %s: %s", key, type(exc).__name__)
            return False

    def _get_json(self, key: str) -> dict[str, Any] | None:
        if self._client is None:
            return None
        try:
            raw = self._client.get(key)
            if raw is None:
                return None
            return json.loads(raw)
        except Exception as exc:
            logger.warning("Redis get failed for %s: %s", key, type(exc).__name__)
            return None
