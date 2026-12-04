# Phase H4 — Implementation Specification: Tredye Noti & Market Flow Intelligence

## 1. Architectural Boundaries & Invariants

- **Service Topology:**
  - `tredye-noti` runs as an independent Node.js sidecar on `http://127.0.0.1:4600` (`--demo` in dev/CI or live with Upstox/Tredye credentials in its own `.env`).
  - STRATYN Python Intelligence Service runs on `http://127.0.0.1:8100`.
  - STRATYN Rust Gateway runs on `http://127.0.0.1:8080` (sole public/frontend entrypoint).
  - TimescaleDB runs on `127.0.0.1:5434`; Redis runs on `127.0.0.1:6379`.
- **Non-Negotiable Safety Rules:**
  - `PAPER_TRADING_ONLY = True` remains enforced in Python, Rust, and PostgreSQL.
  - `D:\tredye-noti-audit` SQLite (`data/tredye-alerts.db`) remains authoritative for Tredye alerts, reminders, snoozes, journal, and `alert_outcomes`.
  - Broker/feed credentials (`UPSTOX_*`, `TREDYE_*`) never enter STRATYN `.env`, logs, or API responses.
  - Missing buying data (`buy_pct = None` or stale/unavailable feed) **never** classifies a stock as selling dominance.

---

## 2. Contract & Schema Extensions

### 2.1 `integration/candidate_contract.py`
- Extend `SourceType` to `Literal["quant", "ml_v2", "market_lab", "tredye_noti"]` while keeping `SCHEMA_VERSION = "1.0.0"`.
- Tredye-originated `CandidateSignal` objects MUST set:
  - `evaluation_status = "UNVALUATED"`
  - `confidence = None` (unless empirically calibrated)
  - `expected_return = None`
  - `prediction_horizon = "exit_driven"`
  - `stop_price = invalidation` (only when finite and `> 0.0`, else `None`)
  - `provenance = "tredye_noti:<signal_type>"`

### 2.2 Additive SQL Migration (`infra/migrations/002_market_flow_schema.sql`)
1. **`nse_universe_registry`**:
   - `symbol_id TEXT PRIMARY KEY REFERENCES instruments(symbol_id) ON DELETE RESTRICT`
   - `instrument_key TEXT NOT NULL` (e.g. `NSE_EQ|INE002A01018`)
   - `exchange_token TEXT`, `isin TEXT`, `lot_size INTEGER NOT NULL DEFAULT 1`
   - `is_fo BOOLEAN NOT NULL DEFAULT FALSE`
   - `feed_tier TEXT NOT NULL CHECK (feed_tier IN ('WS_FULL_LIVE', 'REST_POLL_ROTATED', 'TREDYE_FO', 'UNAVAILABLE'))`
   - `freshness_status TEXT NOT NULL CHECK (freshness_status IN ('LIVE', 'DELAYED', 'STALE', 'UNAVAILABLE'))`
   - `last_exchange_ts_utc TIMESTAMPTZ`, `last_receive_ts_utc TIMESTAMPTZ`, `updated_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW()`
2. **`intraday_flow_snapshots`** (TimescaleDB hypertable on `ts_utc`, PK `(symbol_id, ts_utc)`):
   - `ltp DOUBLE PRECISION`, `vwap DOUBLE PRECISION`, `poc DOUBLE PRECISION`, `val DOUBLE PRECISION`, `vah DOUBLE PRECISION`
   - `buy_pct DOUBLE PRECISION`, `sell_pct DOUBLE PRECISION`, `book_buy_pct DOUBLE PRECISION`
   - `cvd DOUBLE PRECISION`, `imb DOUBLE PRECISION`, `rupee_flow_cr DOUBLE PRECISION`
   - `aggressor_buy_vol DOUBLE PRECISION`, `aggressor_sell_vol DOUBLE PRECISION`
   - `agree INTEGER`, `total_checks INTEGER`, `strength_score DOUBLE PRECISION`
   - `dominance_side TEXT NOT NULL CHECK (dominance_side IN ('BULL', 'BEAR', 'FLAT', 'UNAVAILABLE'))`
   - `feed_tier TEXT NOT NULL`, `provenance TEXT NOT NULL`
3. **`tredye_event_log`**:
   - `event_id TEXT PRIMARY KEY`, `event_type TEXT NOT NULL`, `symbol_id TEXT`, `payload JSONB NOT NULL`, `received_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW()`

---

## 3. Python Adapters & Intelligence Service (`integration/tredye_adapters.py` + `intelligence_service/`)

### 3.1 `NSEUniverseManager`
- Loads all **2,766** NSE equities from `upstox-instruments-map.json` (`NSE_EQ`, `EQ`) into `instruments` + `nse_universe_registry`.
- Manages subscription tiers respecting Upstox limits:
  - `WS_FULL_LIVE`: capped at **500** prioritized symbols (F&O + active watchlist + top flow movers).
  - `REST_POLL_ROTATED`: remaining NSE equities polled in 400-key batches when Upstox REST is connected.
  - `TREDYE_FO`: 218 F&O symbols from Tredye feed.
  - `UNAVAILABLE`: symbols without active feed ticks.

### 3.2 `TredyeDataAdapter` & `TredyeFlowContextAdapter`
- Polls `http://127.0.0.1:4600/api/state` and `/api/stock/:symbol` with `httpx` timeout (`2.0s`) and fails closed (`STALE_OR_MISSING_DATA`) if offline or stale.
- Preserves `exchange_event_time`, `provider_update_time`, `receive_time` (UTC), and IST market session phase (`LIVE`, `PRE_OPEN`, `AFTER_CLOSE`, `HOLIDAY`, `WEEKEND`).
- **Dominance Classification Rule:** Only stocks with `total_checks >= 1`, finite `ltp > 0`, and non-stale data are classified as `BULL` (buying dominance) or `BEAR` (selling dominance) or `FLAT`. Missing `buy_pct` never produces `BEAR`.

### 3.3 `TredyeCandidateAdapter` & `TredyeEventAdapter`
- Converts qualifying `IN_ZONE` / `APPROACHING` setups into `CandidateSignal` (`UNVALUATED`, `None`-preserving).
- Streams `GET /api/events` SSE from `127.0.0.1:4600` with reconnect backoff and exposes normalized alert events.

### 3.4 FastAPI Endpoints (`intelligence_service/routes/flow.py`)
- `GET /intel/flow/universe` — returns universe count (`2,766`), active feed counts by `feed_tier`, and stale/unavailable counts.
- `GET /intel/flow/market-wide` — returns valid flow count, buying vs. selling dominance counts, top buying/selling stocks, sector-wise flow breakdown, breadth, and stale indicators (cached in Redis with short TTL).
- `GET /intel/flow/stock/{symbol}` — returns full individual stock flow snapshot, `vwap`/`poc`/`val`/`vah`, `aggressor` metrics, `imb`, `strength_score`, and causal `order_blocks`.
- `GET /intel/flow/history/{symbol}?start=...&end=...` — returns historical intraday flow series from `intraday_flow_snapshots` for chart replay.

---

## 4. Rust Gateway & Frontend Extensions

### 4.1 Rust Gateway (`backend/src/`)
- Extend `PythonIntelClient` (`clients/python_intel.rs`) with typed DTOs for `/intel/flow/*` and `/ws/v1/stream` event relay.
- Mount Bearer-protected routes in `routes/flow.rs`:
  - `GET /api/v1/flow/universe`
  - `GET /api/v1/flow/market-wide`
  - `GET /api/v1/flow/stock/:symbol`
  - `GET /api/v1/flow/history/:symbol`
  - `GET /api/v1/notifications/events` (and `/ws/v1/stream` WebSocket push)

### 4.2 Frontend (`frontend/`)
- All views authenticate to Rust `/api/v1/*` only (never calling Python `8100` or Tredye `4600` directly).
- **Market-Wide Flow Dashboard:** Coverage badge (`valid / 2,766`), buying vs. selling dominance bars, strongest buyers/sellers tables, sector flow distribution, intraday market flow trend, market breadth & heatmap, stale-data warnings.
- **Individual Stock Flow View:** Candlestick + VWAP/POC + Order-Block overlays, buy/sell pressure over time, CVD chart, aggressor volume chart, order-book imbalance chart, flow strength/momentum, and historical intraday replay.

---

## 5. Required H4 Test Matrix

1. `NSEUniverseManager` loads all `2,766` equities without NIFTY-50 hardcoding and enforces the `500`-key WS cap.
2. Missing `buy_pct` / stale feed classifies as `UNAVAILABLE` (never `BEAR` / selling dominance).
3. `TredyeDataAdapter` & `TredyeFlowContextAdapter` preserve UTC timestamps and fail closed when `4600` is offline.
4. `TredyeCandidateAdapter` preserves `UNVALUATED` and `None` metadata (`confidence=None`, `expected_return=None`).
5. `002_market_flow_schema.sql` transactional inserts & duplicate prevention (`ON CONFLICT DO NOTHING`) in live TimescaleDB + Redis TTL caching.
6. Rust `PythonIntelClient` + `/api/v1/flow/*` Bearer auth, `x-request-id`, and circuit-breaker tests (`cargo test`).
7. Protected SHA-256 hashes & `PAPER_TRADING_ONLY = True` remain unchanged.
