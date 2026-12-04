-- STRATYN Phase H4.2 Additive Migration: NSE Universe Registry, Intraday Flow Hypertable & Tredye Event Log
-- Idempotent, non-destructive, UTC timestamps. Preserves all H2/H3 tables and data.

CREATE EXTENSION IF NOT EXISTS timescaledb;

CREATE TABLE IF NOT EXISTS schema_migrations (
    version TEXT PRIMARY KEY,
    description TEXT NOT NULL,
    applied_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS nse_universe_registry (
    symbol_id TEXT PRIMARY KEY REFERENCES instruments(symbol_id) ON DELETE RESTRICT,
    instrument_key TEXT NOT NULL,
    exchange_token TEXT,
    isin TEXT,
    lot_size INTEGER NOT NULL DEFAULT 1,
    is_fo BOOLEAN NOT NULL DEFAULT FALSE,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    feed_tier TEXT NOT NULL CHECK (feed_tier IN ('WS_FULL_LIVE', 'REST_POLL_ROTATED', 'TREDYE_FO', 'UNAVAILABLE')),
    freshness_status TEXT NOT NULL CHECK (freshness_status IN ('LIVE', 'DELAYED', 'STALE', 'UNAVAILABLE')),
    last_exchange_ts_utc TIMESTAMPTZ,
    last_receive_ts_utc TIMESTAMPTZ,
    updated_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_nse_universe_feed_tier ON nse_universe_registry(feed_tier);
CREATE INDEX IF NOT EXISTS idx_nse_universe_freshness ON nse_universe_registry(freshness_status);
CREATE INDEX IF NOT EXISTS idx_nse_universe_instrument_key ON nse_universe_registry(instrument_key);

CREATE TABLE IF NOT EXISTS intraday_flow_snapshots (
    ts_utc TIMESTAMPTZ NOT NULL,
    symbol_id TEXT NOT NULL,
    ltp DOUBLE PRECISION,
    vwap DOUBLE PRECISION,
    poc DOUBLE PRECISION,
    val DOUBLE PRECISION,
    vah DOUBLE PRECISION,
    buy_pct DOUBLE PRECISION,
    sell_pct DOUBLE PRECISION,
    book_buy_pct DOUBLE PRECISION,
    cvd DOUBLE PRECISION,
    imb DOUBLE PRECISION,
    rupee_flow_cr DOUBLE PRECISION,
    aggressor_buy_vol DOUBLE PRECISION,
    aggressor_sell_vol DOUBLE PRECISION,
    agree INTEGER,
    total_checks INTEGER,
    strength_score DOUBLE PRECISION,
    dominance_side TEXT NOT NULL CHECK (dominance_side IN ('BULL', 'BEAR', 'FLAT', 'UNAVAILABLE')),
    feed_tier TEXT NOT NULL,
    provenance TEXT NOT NULL,
    PRIMARY KEY (symbol_id, ts_utc)
);

SELECT create_hypertable('intraday_flow_snapshots', 'ts_utc', if_not_exists => TRUE);

CREATE INDEX IF NOT EXISTS idx_intraday_flow_symbol_ts ON intraday_flow_snapshots(symbol_id, ts_utc DESC);

CREATE TABLE IF NOT EXISTS tredye_event_log (
    event_id TEXT PRIMARY KEY,
    event_type TEXT NOT NULL,
    symbol_id TEXT,
    payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    received_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_tredye_event_type ON tredye_event_log(event_type);
CREATE INDEX IF NOT EXISTS idx_tredye_event_received ON tredye_event_log(received_at_utc DESC);

INSERT INTO schema_migrations (version, description)
VALUES ('002_market_flow_schema', 'NSE universe registry, intraday_flow_snapshots hypertable, and tredye_event_log')
ON CONFLICT (version) DO NOTHING;
