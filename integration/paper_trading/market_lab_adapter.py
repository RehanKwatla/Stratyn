"""Market Lab Live Quote & Snapshot Adapter (H6)."""
from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Callable
import uuid

import httpx

from integration.market_data import CanonicalSymbolMapper
from integration.paper_trading.contracts import CanonicalMarketQuote, FeedFreshness, to_utc


class MarketLabFeedAdapter:
    """Connects to Market Lab HTTP API (/api/sm/quote?sym=... and /api/sm/live?paths=0)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8810",
        timeout_seconds: float = 3.0,
        mapper: CanonicalSymbolMapper | None = None,
        fetcher: Callable[[str], dict[str, Any]] | None = None,
        delayed_threshold_seconds: float = 30.0,
        stale_threshold_seconds: float = 300.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.mapper = mapper or CanonicalSymbolMapper()
        self._fetcher = fetcher
        self.delayed_threshold_seconds = delayed_threshold_seconds
        self.stale_threshold_seconds = stale_threshold_seconds
        self._last_event_ts: dict[str, datetime] = {}

    def fetch_raw_quote(self, symbol: str) -> dict[str, Any]:
        if self._fetcher is not None:
            return self._fetcher(symbol)
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.get(f"{self.base_url}/api/sm/quote", params={"sym": symbol})
            resp.raise_for_status()
            return resp.json()

    def fetch_raw_live_snapshot(self) -> dict[str, Any]:
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.get(f"{self.base_url}/api/sm/live", params={"paths": "0"})
            resp.raise_for_status()
            return resp.json()

    def get_quote(self, symbol: str, allow_out_of_order: bool = False) -> CanonicalMarketQuote:
        now_utc = datetime.now(timezone.utc)
        canon = self.mapper.to_canonical(symbol)
        snap_id = f"mkt-{canon}-{uuid.uuid4().hex[:10]}"

        try:
            raw = self.fetch_raw_quote(canon)
        except Exception as exc:
            return CanonicalMarketQuote(
                snapshot_id=snap_id,
                symbol=canon,
                receive_ts_utc=now_utc,
                feed_status="DISCONNECTED",
                freshness="UNAVAILABLE",
                errors=[f"MARKET_LAB_FETCH_ERROR:{type(exc).__name__}"],
            )

        if not isinstance(raw, dict):
            return CanonicalMarketQuote(
                snapshot_id=snap_id,
                symbol=canon,
                receive_ts_utc=now_utc,
                feed_status="DEGRADED",
                freshness="INVALID",
                errors=["INVALID_PAYLOAD_TYPE"],
            )

        ltp_raw = raw.get("ltp") if raw.get("ltp") is not None else raw.get("price")
        ts_raw = raw.get("time") if raw.get("time") is not None else raw.get("timestamp")
        prev_raw = raw.get("prev")

        if ltp_raw is None or not math.isfinite(float(ltp_raw)) or float(ltp_raw) <= 0.0:
            return CanonicalMarketQuote(
                snapshot_id=snap_id,
                symbol=canon,
                receive_ts_utc=now_utc,
                feed_status="DEGRADED",
                freshness="INVALID",
                errors=["INVALID_OR_MISSING_LTP"],
            )

        if ts_raw is None:
            return CanonicalMarketQuote(
                snapshot_id=snap_id,
                symbol=canon,
                ltp=float(ltp_raw),
                prev_close=float(prev_raw) if prev_raw is not None and math.isfinite(float(prev_raw)) else None,
                receive_ts_utc=now_utc,
                feed_status="DEGRADED",
                freshness="INVALID",
                errors=["MISSING_EXCHANGE_TIMESTAMP"],
            )

        ev_ts = to_utc(ts_raw)
        errors: list[str] = []

        prev_ts = self._last_event_ts.get(canon)
        if prev_ts is not None:
            if ev_ts < prev_ts and not allow_out_of_order:
                errors.append("OUT_OF_ORDER_UPDATE")
                return CanonicalMarketQuote(
                    snapshot_id=snap_id,
                    symbol=canon,
                    ltp=float(ltp_raw),
                    exchange_event_ts_utc=ev_ts,
                    receive_ts_utc=now_utc,
                    feed_status="DEGRADED",
                    freshness="INVALID",
                    errors=errors,
                )
            if ev_ts == prev_ts:
                errors.append("DUPLICATE_TIMESTAMP_UPDATE")

        self._last_event_ts[canon] = ev_ts

        age_s = (now_utc - ev_ts).total_seconds()
        freshness: FeedFreshness
        if age_s < -5.0:
            freshness = "INVALID"
            errors.append("FUTURE_EXCHANGE_TIMESTAMP")
        elif age_s > self.stale_threshold_seconds:
            freshness = "STALE"
            errors.append(f"STALE_QUOTE_AGE_{int(age_s)}S")
        elif age_s > self.delayed_threshold_seconds:
            freshness = "DELAYED"
        else:
            freshness = "LIVE"

        return CanonicalMarketQuote(
            snapshot_id=snap_id,
            symbol=canon,
            exchange="NSE",
            ltp=float(ltp_raw),
            open_price=float(raw["open"]) if raw.get("open") is not None else None,
            high_price=float(raw["high"]) if raw.get("high") is not None else None,
            low_price=float(raw["low"]) if raw.get("low") is not None else None,
            prev_close=float(prev_raw) if prev_raw is not None and math.isfinite(float(prev_raw)) else None,
            volume=float(raw["volume"]) if raw.get("volume") is not None else None,
            bid_price=float(raw["bid"]) if raw.get("bid") is not None else None,
            ask_price=float(raw["ask"]) if raw.get("ask") is not None else None,
            bid_qty=float(raw["bid_qty"]) if raw.get("bid_qty") is not None else None,
            ask_qty=float(raw["ask_qty"]) if raw.get("ask_qty") is not None else None,
            exchange_event_ts_utc=ev_ts,
            receive_ts_utc=now_utc,
            data_source="market_lab",
            feed_status="HEALTHY" if freshness in ("LIVE", "DELAYED") else "DEGRADED",
            freshness=freshness,
            errors=errors,
        )
