# Phase H4.3 — Source Availability & Capability Design

## 1. Separation of Concerns

1. **Primary Price-Feed Allocation (`nse_universe_registry.feed_tier`):**
   Remains strictly responsible for primary price transport (`WS_FULL_LIVE`, `TREDYE_FO`, `REST_POLL_ROTATED`, `UNAVAILABLE`).
2. **Independent Source Capabilities (`source_capabilities` via `003_source_availability.sql`):**
   Tracks each `(symbol_id, capability, source_name)` independently so a symbol on `WS_FULL_LIVE` can also have Tredye `ORDER_FLOW` / `ORDER_BLOCKS` / `MARKET_EVENTS`, and a symbol on `TREDYE_FO` honestly reports which individual capabilities are `AVAILABLE`, `INSUFFICIENT`, `STALE`, or `UNAVAILABLE`.

## 2. Supported Capability Identifiers

- `PRICE`
- `OHLCV`
- `TICK`
- `ORDER_FLOW`
- `AGGRESSOR`
- `CVD`
- `ORDER_BLOCKS`
- `MARKET_EVENTS`

## 3. Additive Schema (`infra/migrations/003_source_availability.sql`)

Table `source_capabilities`:
- `symbol_id TEXT NOT NULL REFERENCES instruments(symbol_id) ON DELETE RESTRICT`
- `capability TEXT NOT NULL CHECK (capability IN ('PRICE', 'OHLCV', 'TICK', 'ORDER_FLOW', 'AGGRESSOR', 'CVD', 'ORDER_BLOCKS', 'MARKET_EVENTS'))`
- `source_name TEXT NOT NULL` (e.g. `'upstox_ws'`, `'upstox_rest'`, `'tredye_noti'`)
- `available BOOLEAN NOT NULL DEFAULT FALSE`
- `freshness_status TEXT NOT NULL CHECK (freshness_status IN ('LIVE', 'DELAYED', 'STALE', 'UNAVAILABLE'))`
- `source_ts_utc TIMESTAMPTZ`
- `receive_ts_utc TIMESTAMPTZ`
- `details JSONB NOT NULL DEFAULT '{}'::jsonb`
- `updated_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW()`
- `PRIMARY KEY (symbol_id, capability, source_name)`
