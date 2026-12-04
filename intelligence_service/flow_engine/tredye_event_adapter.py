"""TredyeEventAdapter: Normalizes, deduplicates, and persists Tredye SSE/state events."""
from __future__ import annotations

import hashlib
import json
import logging
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterator

import httpx
from sqlalchemy import text
from sqlalchemy.engine import Engine

from integration.market_data import CanonicalSymbolMapper, normalize_ist_to_utc

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class NormalizedTredyeEvent:
    event_id: str
    event_type: str
    symbol_id: str | None
    event_ts_utc: datetime
    receive_ts_utc: datetime
    payload: dict[str, Any]


class TredyeEventAdapter:
    """Consumes Tredye SSE / state alerts with bounded deduplication and fault isolation."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:4600",
        engine: Engine | None = None,
        dedup_maxlen: int = 2000,
        mapper: CanonicalSymbolMapper | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._engine = engine
        self._dedup_queue: deque[str] = deque(maxlen=dedup_maxlen)
        self._dedup_set: set[str] = set()
        self.mapper = mapper or CanonicalSymbolMapper()
        self._transport = transport

    def _compute_event_id(
        self, event_type: str, symbol_id: str | None, raw: dict[str, Any]
    ) -> str:
        if raw.get("id") is not None:
            return f"tredye:{event_type}:{raw['id']}"
        digest = hashlib.sha256(
            json.dumps(
                {
                    "type": event_type,
                    "symbol": symbol_id,
                    "created_at": raw.get("created_at") or raw.get("createdAt"),
                    "title": raw.get("title"),
                },
                sort_keys=True,
                default=str,
            ).encode("utf-8")
        ).hexdigest()[:20]
        return f"tredye:{event_type}:{digest}"

    def _is_duplicate(self, event_id: str) -> bool:
        if event_id in self._dedup_set:
            return True
        if len(self._dedup_queue) == self._dedup_queue.maxlen:
            evicted = self._dedup_queue.popleft()
            self._dedup_set.discard(evicted)
        self._dedup_queue.append(event_id)
        self._dedup_set.add(event_id)
        return False

    def normalize_event(
        self, event_type: str, raw_data: Any
    ) -> NormalizedTredyeEvent | None:
        if not isinstance(raw_data, dict):
            return None
        receive_ts = datetime.now(timezone.utc)
        raw_sym = raw_data.get("symbol")
        symbol_id = self.mapper.to_canonical(str(raw_sym)) if raw_sym else None
        raw_ts = raw_data.get("created_at") or raw_data.get("createdAt") or raw_data.get("lastPollAt")
        if raw_ts is not None:
            try:
                if isinstance(raw_ts, (int, float)):
                    sec = float(raw_ts) / 1000.0 if float(raw_ts) > 1e11 else float(raw_ts)
                    event_ts = datetime.fromtimestamp(sec, tz=timezone.utc)
                else:
                    event_ts = normalize_ist_to_utc(raw_ts)
            except Exception:
                event_ts = receive_ts
        else:
            event_ts = receive_ts

        ev_id = self._compute_event_id(event_type, symbol_id, raw_data)
        if self._is_duplicate(ev_id):
            return None

        return NormalizedTredyeEvent(
            event_id=ev_id,
            event_type=event_type,
            symbol_id=symbol_id,
            event_ts_utc=event_ts,
            receive_ts_utc=receive_ts,
            payload=raw_data,
        )

    def parse_sse_lines(self, lines: Iterator[str], max_events: int = 100) -> list[NormalizedTredyeEvent]:
        events: list[NormalizedTredyeEvent] = []
        current_event = "message"
        data_buf: list[str] = []

        for raw_line in lines:
            line = raw_line.rstrip("\r\n")
            if line == "":
                if data_buf:
                    raw_json = "\n".join(data_buf)
                    try:
                        parsed = json.loads(raw_json)
                        norm = self.normalize_event(current_event, parsed)
                        if norm is not None:
                            events.append(norm)
                            if len(events) >= max_events:
                                break
                    except Exception:
                        logger.warning("Skipping malformed Tredye SSE payload")
                current_event = "message"
                data_buf = []
                continue
            if line.startswith("event:"):
                current_event = line[6:].strip() or "message"
            elif line.startswith("data:"):
                data_buf.append(line[5:].strip())
        return events

    def poll_sse_once(self, timeout_sec: float = 2.0, max_events: int = 20) -> list[NormalizedTredyeEvent]:
        try:
            with httpx.Client(timeout=timeout_sec, transport=self._transport) as client:
                with client.stream("GET", f"{self.base_url}/api/events") as resp:
                    if resp.status_code >= 400:
                        return []
                    return self.parse_sse_lines(resp.iter_lines(), max_events=max_events)
        except Exception as exc:
            logger.warning("Tredye SSE unavailable: %s", type(exc).__name__)
            return []

    def persist_events(self, events: list[NormalizedTredyeEvent]) -> int:
        if self._engine is None or not events:
            return 0
        params = [
            {
                "event_id": ev.event_id,
                "event_type": ev.event_type,
                "symbol_id": ev.symbol_id,
                "payload": json.dumps(ev.payload, default=str),
                "received_at_utc": ev.receive_ts_utc,
            }
            for ev in events
        ]
        try:
            with self._engine.begin() as conn:
                conn.execute(
                    text(
                        """
                        INSERT INTO tredye_event_log (event_id, event_type, symbol_id, payload, received_at_utc)
                        VALUES (:event_id, :event_type, :symbol_id, CAST(:payload AS jsonb), :received_at_utc)
                        ON CONFLICT (event_id) DO NOTHING
                        """
                    ),
                    params,
                )
            return len(params)
        except Exception as exc:
            logger.warning("Failed to persist Tredye events: %s", type(exc).__name__)
            return 0
