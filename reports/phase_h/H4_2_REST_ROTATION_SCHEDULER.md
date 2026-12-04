# Phase H4.2 — REST Polling Rotation Scheduler & Redis Cache

## 1. Scheduler (`intelligence_service/flow_engine/rest_rotation.py`)

- **Batch Cap:** Enforces `1 <= batch_size <= 400` (`MAX_REST_BATCH_SIZE = 400`, raises `ValueError` if `> 400`).
- **Fair Rotation:** Round-robin cursor (`_cursor`) ensures all `2,266` `REST_POLL_ROTATED` symbols are polled fairly (`6` batches of `<= 400` per full rotation) without starving low-priority symbols.
- **Rate Limits & Backoff:** Respects `RateLimitError` (`HTTP 429` + `Retry-After`) with bounded exponential backoff (`base_backoff_sec` to `max_backoff_sec`), suppresses duplicate simultaneous batch requests (`_in_flight_batches`), and defaults to `live_enabled = False` in CI.
- **Freshness & Shutdown:** Marks symbols `LIVE`, `STALE` (after `stale_after_sec`), or `UNAVAILABLE`, and supports non-busy-loop graceful shutdown via `threading.Event`.
- **Limitation:** Exact account-level Upstox per-minute quota is not exposed locally; conservative configurable `poll_interval_sec` and `max_requests_per_minute` defaults are enforced.

## 2. Redis Cache (`intelligence_service/flow_engine/cache.py`)

- `FlowUniverseCache` caches `stratyn:universe:summary`, `stratyn:universe:tier_counts`, `stratyn:universe:symbol:{SYMBOL}`, and `stratyn:universe:rest_scheduler` with explicit TTLs.
- Redis outages are isolated and never corrupt TimescaleDB state.
