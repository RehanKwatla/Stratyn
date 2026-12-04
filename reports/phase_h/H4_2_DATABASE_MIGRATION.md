# Phase H4.2 — Database Migration (`002_market_flow_schema.sql`)

## 1. Pre-Migration Audit (`stratyn-timescaledb` on `127.0.0.1:5434`)

- **TimescaleDB Version:** `2.32.2`
- **Existing Tables Preserved:** `instruments` (`1` row), `ohlcv_daily` (hypertable), `candidate_signals` (`32` rows), `risk_decisions`, `simulated_orders_ledger`.

## 2. Additive Tables & Hypertable Created

- `schema_migrations`: tracks applied migration version `'002_market_flow_schema'`.
- `nse_universe_registry`: `symbol_id` PK (`REFERENCES instruments(symbol_id) ON DELETE RESTRICT`), `instrument_key`, `exchange_token`, `isin`, `lot_size`, `is_fo`, `is_active`, `feed_tier` (`WS_FULL_LIVE | REST_POLL_ROTATED | TREDYE_FO | UNAVAILABLE`), `freshness_status` (`LIVE | DELAYED | STALE | UNAVAILABLE`), `last_exchange_ts_utc`, `last_receive_ts_utc`, `updated_at_utc`, plus indexes on `feed_tier`, `freshness_status`, `instrument_key`.
- `intraday_flow_snapshots`: TimescaleDB hypertable partitioned by `ts_utc`, composite PK `(symbol_id, ts_utc)`, index `(symbol_id, ts_utc DESC)`, `dominance_side` CHECK `('BULL', 'BEAR', 'FLAT', 'UNAVAILABLE')`. No synthetic flow rows inserted.
- `tredye_event_log`: `event_id` PK, `event_type`, `symbol_id`, `payload` JSONB, `received_at_utc`, plus indexes on `event_type` and `received_at_utc DESC`.

## 3. Idempotency & Data Preservation

- Executed `002_market_flow_schema.sql` twice with `-v ON_ERROR_STOP=1`: both runs exited `0` (`INSERT 0 1` then `INSERT 0 0`).
- Existing `candidate_signals` (`32` rows) and `ohlcv_daily` hypertable remained completely intact.
