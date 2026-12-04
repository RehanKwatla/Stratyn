-- STRATYN Phase H2 Initial Schema (Idempotent, UTC timestamps, TimescaleDB hypertable)
CREATE EXTENSION IF NOT EXISTS timescaledb;

CREATE TABLE IF NOT EXISTS instruments (
    symbol_id TEXT PRIMARY KEY,
    exchange TEXT NOT NULL DEFAULT 'NSE',
    sector TEXT,
    aliases JSONB NOT NULL DEFAULT '[]'::jsonb,
    adjustment_basis TEXT NOT NULL DEFAULT 'adjusted',
    created_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS ohlcv_daily (
    symbol_id TEXT NOT NULL REFERENCES instruments(symbol_id) ON DELETE RESTRICT,
    ts_utc TIMESTAMPTZ NOT NULL,
    open DOUBLE PRECISION NOT NULL CHECK (open > 0),
    high DOUBLE PRECISION NOT NULL CHECK (high >= low AND high > 0),
    low DOUBLE PRECISION NOT NULL CHECK (low > 0),
    close DOUBLE PRECISION NOT NULL CHECK (close > 0),
    volume DOUBLE PRECISION NOT NULL CHECK (volume >= 0),
    provider TEXT NOT NULL,
    PRIMARY KEY (symbol_id, ts_utc)
);

SELECT create_hypertable('ohlcv_daily', 'ts_utc', if_not_exists => TRUE);

CREATE TABLE IF NOT EXISTS candidate_signals (
    candidate_id TEXT PRIMARY KEY,
    schema_version TEXT NOT NULL DEFAULT '1.0.0',
    source_type TEXT NOT NULL,
    strategy_id TEXT NOT NULL,
    model_version TEXT NOT NULL,
    symbol_id TEXT NOT NULL REFERENCES instruments(symbol_id) ON DELETE RESTRICT,
    signal_ts_utc TIMESTAMPTZ NOT NULL,
    data_ts_utc TIMESTAMPTZ NOT NULL,
    direction SMALLINT NOT NULL CHECK (direction IN (-1, 0, 1)),
    prediction_horizon TEXT NOT NULL,
    validity BOOLEAN NOT NULL,
    provenance TEXT NOT NULL,
    payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS risk_decisions (
    decision_id TEXT PRIMARY KEY,
    candidate_id TEXT NOT NULL REFERENCES candidate_signals(candidate_id) ON DELETE RESTRICT,
    approved BOOLEAN NOT NULL,
    action_taken TEXT NOT NULL,
    target_weight DOUBLE PRECISION NOT NULL,
    reasons JSONB NOT NULL DEFAULT '[]'::jsonb,
    ts_utc TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS simulated_orders_ledger (
    order_id TEXT PRIMARY KEY,
    decision_id TEXT NOT NULL REFERENCES risk_decisions(decision_id) ON DELETE RESTRICT,
    symbol_id TEXT NOT NULL REFERENCES instruments(symbol_id) ON DELETE RESTRICT,
    side TEXT NOT NULL CHECK (side IN ('BUY', 'SELL', 'NONE')),
    shares_delta DOUBLE PRECISION NOT NULL,
    fill_price DOUBLE PRECISION NOT NULL CHECK (fill_price >= 0),
    cost_paid DOUBLE PRECISION NOT NULL CHECK (cost_paid >= 0),
    paper_trading_only BOOLEAN NOT NULL DEFAULT TRUE CHECK (paper_trading_only = TRUE),
    ts_utc TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
