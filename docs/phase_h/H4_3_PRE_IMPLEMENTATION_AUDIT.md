# Phase H4.3 — Pre-Implementation Audit

## 1. Existing H4.2 & H3 Modules Verified

- **H4.2 Modules (`intelligence_service/flow_engine/`):**
  - `universe_manager.py`: `NSEUniverseManager` (`2,766` NSE equities synced into `instruments` and `nse_universe_registry`).
  - `feed_tier_allocator.py`: `FeedTierAllocator` (`500` `WS_FULL_LIVE`, `2,266` `REST_POLL_ROTATED` / `TREDYE_FO` / `UNAVAILABLE`).
  - `rest_rotation.py`: `RestRotationScheduler` (`<= 400` keys/batch, `live_enabled=False` in CI).
  - `cache.py`: `FlowUniverseCache` (Redis `stratyn:universe:*`).
- **H3 Service (`intelligence_service/`):** `main.py` (`create_app`, `build_container`), `dependencies.py` (`ServiceContainer`), `clients/database.py`, `clients/redis_client.py`, `routes/{health,candidates,risk,selection,simulation,market}.py`.
- **Phase G Contracts (`integration/candidate_contract.py`):**
  - `CandidateSignal` (`SCHEMA_VERSION = "1.0.0"`, `SourceType = Literal["quant", "ml_v2", "market_lab"]`).
  - Backward-compatible extension needed: add `"tredye_noti"` to `SourceType` (`Literal["quant", "ml_v2", "market_lab", "tredye_noti"]`) without changing `SCHEMA_VERSION` or any existing consumers.

## 2. Live Database Schema (`stratyn-timescaledb` on `127.0.0.1:5434`)

- `nse_universe_registry`: `symbol_id` PK, `instrument_key`, `exchange_token`, `isin`, `lot_size`, `is_fo`, `is_active`, `feed_tier`, `freshness_status`, `last_exchange_ts_utc`, `last_receive_ts_utc`, `updated_at_utc`.
- `intraday_flow_snapshots` (TimescaleDB hypertable): PK `(symbol_id, ts_utc)`, columns `ltp`, `vwap`, `poc`, `val`, `vah`, `buy_pct`, `sell_pct`, `book_buy_pct`, `cvd`, `imb`, `rupee_flow_cr`, `aggressor_buy_vol`, `aggressor_sell_vol`, `agree`, `total_checks`, `strength_score`, `dominance_side` (`BULL | BEAR | FLAT | UNAVAILABLE`), `feed_tier`, `provenance`.
- `tredye_event_log`: `event_id` PK, `event_type`, `symbol_id`, `payload` JSONB, `received_at_utc`.

## 3. Actual Tredye Sidecar Endpoints & Schemas (`D:\tredye-noti-audit`)

- `GET /api/state`: returns `sourceMode`, `authStatus`, `lastPollAt`, `orderflowMeta { open, asof, totalStocks }`, `market`, `topBull`, `topBear`, `universe`, `sectors`, `alerts`, `config`.
- `GET /api/ob/live/snapshot`: returns `meta`, `sectors`, `stocks`.
- `GET /api/stock/:symbol`: returns `symbol`, `stock` (`ltp`, `vwap`, `poc`, `val`, `vah`, `cvd`, `buy_pct`, `book_buy_pct`, `imb`, `flowScore`, `buildup`, `doi`), `detail`, `candles`, `depth`, `flow`, `obInfo`.
- `GET /api/edge-report`: returns `days`, `generatedAt`, `overall`, `byAgree`, `byObStatus`, `byType`, `bySide`, `counts`, `recent`.
- `GET /api/events` (SSE): emits `event: state` and live alert/poll events.
- `AggressorTracker` (`src/engine/aggressor.js:40,140`): requires `minSamples = 20` (`reliable = buyPct !== null && samples >= 20`).

## 4. Compatibility Risks & Mitigations

1. **Feed tier vs. capability conflation:** Solved by keeping `nse_universe_registry.feed_tier` strictly for primary price transport and adding `source_capabilities` (`003_source_availability.sql`).
2. **Missing metrics coerced to zero:** Solved by preserving `None` across `TredyeFlowContextAdapter` and `TredyeCandidateAdapter` and returning `UNAVAILABLE` when required flow inputs are missing or stale.
3. **Aggressor reliability:** Enforce `samples >= 20` before marking aggressor intelligence reliable.
