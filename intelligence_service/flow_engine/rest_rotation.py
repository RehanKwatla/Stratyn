"""REST Polling Rotation Scheduler for REST_POLL_ROTATED NSE equities (<=400 keys/batch)."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

MAX_REST_BATCH_SIZE = 400


class RateLimitError(Exception):
    def __init__(self, message: str, retry_after_sec: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_sec = retry_after_sec


@dataclass
class SchedulerMetrics:
    attempts: int = 0
    successes: int = 0
    failures: int = 0
    rate_limits: int = 0
    suppressed_duplicates: int = 0
    last_poll_utc: datetime | None = None
    next_poll_utc: datetime | None = None
    backoff_until_utc: datetime | None = None
    consecutive_failures: int = 0
    symbol_freshness: dict[str, str] = field(default_factory=dict)
    symbol_last_success_utc: dict[str, datetime] = field(default_factory=dict)


class RestRotationScheduler:
    """Fair round-robin REST quote scheduler with 429 Retry-After & bounded backoff."""

    def __init__(
        self,
        symbols: list[str],
        rest_fetcher: Callable[[list[str]], dict[str, Any]],
        batch_size: int = MAX_REST_BATCH_SIZE,
        poll_interval_sec: float = 15.0,
        max_requests_per_minute: int = 20,
        base_backoff_sec: float = 5.0,
        max_backoff_sec: float = 300.0,
        stale_after_sec: float = 300.0,
        live_enabled: bool = False,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        if batch_size < 1 or batch_size > MAX_REST_BATCH_SIZE:
            raise ValueError(f"batch_size must be in [1, {MAX_REST_BATCH_SIZE}], got {batch_size}")
        self.symbols = sorted({s.strip().upper() for s in symbols if s and s.strip()})
        self._fetcher = rest_fetcher
        self.batch_size = batch_size
        self.poll_interval_sec = max(1.0, float(poll_interval_sec))
        self.max_requests_per_minute = max(1, int(max_requests_per_minute))
        self.base_backoff_sec = max(1.0, float(base_backoff_sec))
        self.max_backoff_sec = max(self.base_backoff_sec, float(max_backoff_sec))
        self.stale_after_sec = max(1.0, float(stale_after_sec))
        self.live_enabled = bool(live_enabled)
        self._now = now_fn or (lambda: datetime.now(timezone.utc))

        self._cursor = 0
        self._lock = threading.Lock()
        self._in_flight_batches: set[tuple[str, ...]] = set()
        self._stop_event = threading.Event()
        self.metrics = SchedulerMetrics(
            symbol_freshness={s: "UNAVAILABLE" for s in self.symbols}
        )

    def next_batch(self) -> list[str]:
        if not self.symbols:
            return []
        end = self._cursor + self.batch_size
        if end <= len(self.symbols):
            batch = self.symbols[self._cursor : end]
            self._cursor = end % len(self.symbols)
        else:
            overflow = end - len(self.symbols)
            batch = self.symbols[self._cursor :] + self.symbols[:overflow]
            if len(batch) > self.batch_size:
                batch = batch[: self.batch_size]
            self._cursor = overflow % len(self.symbols)
        return batch

    def poll_once(self) -> dict[str, Any]:
        now_utc = self._now()
        if not self.live_enabled:
            return {"status": "DISABLED_IN_CI", "batch_size": 0}
        if not self.symbols:
            return {"status": "EMPTY_UNIVERSE", "batch_size": 0}
        if self.metrics.backoff_until_utc and now_utc < self.metrics.backoff_until_utc:
            return {
                "status": "BACKING_OFF",
                "backoff_until_utc": self.metrics.backoff_until_utc.isoformat(),
            }

        batch = self.next_batch()
        batch_key = tuple(batch)
        with self._lock:
            if batch_key in self._in_flight_batches:
                self.metrics.suppressed_duplicates += 1
                return {"status": "DUPLICATE_SUPPRESSED", "batch_size": len(batch)}
            self._in_flight_batches.add(batch_key)

        try:
            self.metrics.attempts += 1
            self.metrics.last_poll_utc = now_utc
            result = self._fetcher(batch)
            self.metrics.successes += 1
            self.metrics.consecutive_failures = 0
            self.metrics.backoff_until_utc = None
            self.metrics.next_poll_utc = now_utc + timedelta(seconds=self.poll_interval_sec)

            returned = set(result.keys()) if isinstance(result, dict) else set()
            for sym in batch:
                if sym in returned:
                    self.metrics.symbol_freshness[sym] = "LIVE"
                    self.metrics.symbol_last_success_utc[sym] = now_utc
                else:
                    self._mark_stale_or_unavailable(sym, now_utc)
            return {"status": "OK", "batch_size": len(batch), "received": len(returned)}
        except RateLimitError as exc:
            self.metrics.failures += 1
            self.metrics.rate_limits += 1
            self.metrics.consecutive_failures += 1
            wait_sec = self._compute_backoff(exc.retry_after_sec)
            self.metrics.backoff_until_utc = now_utc + timedelta(seconds=wait_sec)
            self.metrics.next_poll_utc = self.metrics.backoff_until_utc
            for sym in batch:
                self._mark_stale_or_unavailable(sym, now_utc)
            return {"status": "RATE_LIMITED", "retry_after_sec": wait_sec}
        except Exception as exc:
            self.metrics.failures += 1
            self.metrics.consecutive_failures += 1
            wait_sec = self._compute_backoff(None)
            self.metrics.backoff_until_utc = now_utc + timedelta(seconds=wait_sec)
            self.metrics.next_poll_utc = self.metrics.backoff_until_utc
            for sym in batch:
                self._mark_stale_or_unavailable(sym, now_utc)
            return {"status": "ERROR", "error": type(exc).__name__, "backoff_sec": wait_sec}
        finally:
            with self._lock:
                self._in_flight_batches.discard(batch_key)

    def _compute_backoff(self, retry_after_sec: float | None) -> float:
        exp = self.base_backoff_sec * (2 ** max(0, self.metrics.consecutive_failures - 1))
        if retry_after_sec is not None and retry_after_sec > 0:
            return min(self.max_backoff_sec, max(float(retry_after_sec), exp))
        return min(self.max_backoff_sec, exp)

    def _mark_stale_or_unavailable(self, sym: str, now_utc: datetime) -> None:
        last_ok = self.metrics.symbol_last_success_utc.get(sym)
        if last_ok is None:
            self.metrics.symbol_freshness[sym] = "UNAVAILABLE"
        elif (now_utc - last_ok).total_seconds() > self.stale_after_sec:
            self.metrics.symbol_freshness[sym] = "STALE"

    def run_loop(self, max_cycles: int | None = None) -> None:
        cycles = 0
        min_spacing = max(self.poll_interval_sec, 60.0 / self.max_requests_per_minute)
        while not self._stop_event.is_set():
            self.poll_once()
            cycles += 1
            if max_cycles is not None and cycles >= max_cycles:
                break
            self._stop_event.wait(timeout=min_spacing)

    def stop(self) -> None:
        self._stop_event.set()
