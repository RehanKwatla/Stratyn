-- Phase H6 Live Paper Trading Engine & Portfolio Intelligence Schema
-- Rollback: DROP TABLE IF EXISTS paper_market_snapshots, paper_order_events, paper_fills, paper_orders, paper_positions, paper_portfolios;
--           DELETE FROM schema_migrations WHERE version = '005_paper_trading_schema';

CREATE TABLE IF NOT EXISTS paper_portfolios (
    portfolio_id TEXT PRIMARY KEY,
    initial_capital DOUBLE PRECISION NOT NULL CHECK (initial_capital > 0),
    available_cash DOUBLE PRECISION NOT NULL CHECK (available_cash >= 0),
    reserved_cash DOUBLE PRECISION NOT NULL DEFAULT 0.0 CHECK (reserved_cash >= 0),
    realized_pnl DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    paper_trading_only BOOLEAN NOT NULL DEFAULT TRUE CHECK (paper_trading_only = TRUE),
    engine_status TEXT NOT NULL DEFAULT 'PAUSED' CHECK (engine_status IN ('RUNNING', 'PAUSED', 'STOPPED')),
    updated_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS paper_positions (
    portfolio_id TEXT NOT NULL REFERENCES paper_portfolios(portfolio_id) ON DELETE RESTRICT,
    symbol_id TEXT NOT NULL REFERENCES instruments(symbol_id) ON DELETE RESTRICT,
    exchange TEXT NOT NULL DEFAULT 'NSE',
    side TEXT NOT NULL CHECK (side IN ('LONG', 'FLAT')),
    net_quantity DOUBLE PRECISION NOT NULL DEFAULT 0.0 CHECK (net_quantity >= 0),
    avg_entry_price DOUBLE PRECISION NOT NULL DEFAULT 0.0 CHECK (avg_entry_price >= 0),
    stop_loss DOUBLE PRECISION NULL,
    target_price DOUBLE PRECISION NULL,
    realized_pnl DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL DEFAULT 'OPEN' CHECK (status IN ('OPEN', 'CLOSED')),
    entry_ts_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (portfolio_id, symbol_id)
);

CREATE TABLE IF NOT EXISTS paper_orders (
    order_id TEXT PRIMARY KEY,
    idempotency_key TEXT UNIQUE NOT NULL,
    decision_id TEXT NULL,
    portfolio_id TEXT NOT NULL REFERENCES paper_portfolios(portfolio_id) ON DELETE RESTRICT,
    symbol_id TEXT NOT NULL REFERENCES instruments(symbol_id) ON DELETE RESTRICT,
    exchange TEXT NOT NULL DEFAULT 'NSE',
    side TEXT NOT NULL CHECK (side IN ('BUY', 'SELL')),
    order_type TEXT NOT NULL CHECK (order_type IN ('MARKET', 'LIMIT', 'STOP_LOSS', 'STOP_LOSS_MARKET')),
    requested_qty DOUBLE PRECISION NOT NULL CHECK (requested_qty > 0),
    filled_qty DOUBLE PRECISION NOT NULL DEFAULT 0.0 CHECK (filled_qty >= 0),
    remaining_qty DOUBLE PRECISION NOT NULL CHECK (remaining_qty >= 0),
    requested_price DOUBLE PRECISION NULL,
    stop_price DOUBLE PRECISION NULL,
    avg_fill_price DOUBLE PRECISION NULL,
    status TEXT NOT NULL CHECK (status IN (
        'PROPOSED', 'RISK_APPROVED', 'REJECTED', 'SUBMITTED', 'OPEN',
        'PARTIALLY_FILLED', 'FILLED', 'CANCELLED', 'EXPIRED', 'FAILED'
    )),
    risk_decision_ref TEXT NULL,
    market_data_ref TEXT NULL,
    rejection_reason TEXT NULL,
    paper_trading_only BOOLEAN NOT NULL DEFAULT TRUE CHECK (paper_trading_only = TRUE),
    created_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_paper_orders_portfolio_created
    ON paper_orders (portfolio_id, created_at_utc DESC);

CREATE INDEX IF NOT EXISTS idx_paper_orders_symbol_status
    ON paper_orders (symbol_id, status);

CREATE TABLE IF NOT EXISTS paper_fills (
    fill_id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL REFERENCES paper_orders(order_id) ON DELETE RESTRICT,
    portfolio_id TEXT NOT NULL REFERENCES paper_portfolios(portfolio_id) ON DELETE RESTRICT,
    symbol_id TEXT NOT NULL REFERENCES instruments(symbol_id) ON DELETE RESTRICT,
    side TEXT NOT NULL CHECK (side IN ('BUY', 'SELL')),
    quantity DOUBLE PRECISION NOT NULL CHECK (quantity > 0),
    execution_price DOUBLE PRECISION NOT NULL CHECK (execution_price > 0),
    reference_price DOUBLE PRECISION NOT NULL CHECK (reference_price > 0),
    slippage_bps DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    slippage_amount DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    transaction_costs DOUBLE PRECISION NOT NULL DEFAULT 0.0 CHECK (transaction_costs >= 0),
    cost_breakdown_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    execution_model_version TEXT NOT NULL,
    market_data_ts_utc TIMESTAMPTZ NOT NULL,
    fill_ts_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    paper_trading_only BOOLEAN NOT NULL DEFAULT TRUE CHECK (paper_trading_only = TRUE)
);

CREATE INDEX IF NOT EXISTS idx_paper_fills_order
    ON paper_fills (order_id, fill_ts_utc DESC);

CREATE TABLE IF NOT EXISTS paper_order_events (
    event_id BIGSERIAL PRIMARY KEY,
    order_id TEXT NOT NULL REFERENCES paper_orders(order_id) ON DELETE RESTRICT,
    from_status TEXT NULL,
    to_status TEXT NOT NULL,
    reason TEXT NULL,
    ts_utc TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS paper_market_snapshots (
    snapshot_id TEXT PRIMARY KEY,
    symbol_id TEXT NOT NULL REFERENCES instruments(symbol_id) ON DELETE RESTRICT,
    exchange TEXT NOT NULL DEFAULT 'NSE',
    ltp DOUBLE PRECISION NULL,
    open_price DOUBLE PRECISION NULL,
    high_price DOUBLE PRECISION NULL,
    low_price DOUBLE PRECISION NULL,
    prev_close DOUBLE PRECISION NULL,
    volume DOUBLE PRECISION NULL,
    bid_price DOUBLE PRECISION NULL,
    ask_price DOUBLE PRECISION NULL,
    data_source TEXT NOT NULL,
    feed_status TEXT NOT NULL,
    freshness TEXT NOT NULL,
    exchange_ts_utc TIMESTAMPTZ NULL,
    receive_ts_utc TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

INSERT INTO schema_migrations (version, description)
VALUES ('005_paper_trading_schema', 'Phase H6 paper portfolios, positions, orders, fills, events, and market snapshots')
ON CONFLICT (version) DO NOTHING;
