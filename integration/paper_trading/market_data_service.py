"""Canonical Market Data Service consumed by H5 and H6."""
from __future__ import annotations

import json
from typing import Any

from integration.paper_trading.contracts import CanonicalMarketQuote
from integration.paper_trading.market_lab_adapter import MarketLabFeedAdapter


class CanonicalMarketDataService:
    """Single canonical live quote cache & feed-health tracker (never mixes historical Parquet as live)."""

    def __init__(
        self,
        adapter: MarketLabFeedAdapter | None = None,
        redis_client: Any | None = None,
        cache_ttl_seconds: int = 30,
    ) -> None:
        self.adapter = adapter or MarketLabFeedAdapter()
        self.redis_client = redis_client
        self.cache_ttl_seconds = cache_ttl_seconds
        self._subscriptions: set[str] = set()
        self._latest: dict[str, CanonicalMarketQuote] = {}

    def subscribe(self, symbol: str) -> None:
        self._subscriptions.add(symbol.strip().upper())

    def subscriptions(self) -> list[str]:
        return sorted(self._subscriptions)

    def refresh_quote(self, symbol: str) -> CanonicalMarketQuote:
        canon = symbol.strip().upper()
        self._subscriptions.add(canon)
        q = self.adapter.get_quote(canon)
        # Retain last known quote if feed disconnects, but return the UNAVAILABLE quote for safety
        if q.freshness != "UNAVAILABLE":
            self._latest[canon] = q
            if self.redis_client is not None:
                try:
                    self.redis_client.set(
                        f"stratyn:h6:quote:{canon}",
                        q.model_dump_json(),
                        ex=self.cache_ttl_seconds,
                    )
                except Exception:
                    pass
        return q

    def get_latest_cached(self, symbol: str) -> CanonicalMarketQuote | None:
        canon = symbol.strip().upper()
        if canon in self._latest:
            return self._latest[canon]
        if self.redis_client is not None:
            try:
                raw = self.redis_client.get(f"stratyn:h6:quote:{canon}")
                if raw:
                    return CanonicalMarketQuote(**json.loads(raw))
            except Exception:
                pass
        return None

    def feed_health(self) -> dict[str, Any]:
        total = len(self._latest)
        live = sum(1 for q in self._latest.values() if q.freshness == "LIVE")
        delayed = sum(1 for q in self._latest.values() if q.freshness == "DELAYED")
        stale = sum(1 for q in self._latest.values() if q.freshness == "STALE")
        return {
            "provider": "market_lab",
            "base_url": self.adapter.base_url,
            "subscriptions": len(self._subscriptions),
            "cached_quotes": total,
            "live": live,
            "delayed": delayed,
            "stale": stale,
        }
