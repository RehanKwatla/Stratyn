-- STRATYN Phase H4.3 Additive Migration: Per-Source Capability Availability
-- Separates primary price feed tier from independent data capabilities.

CREATE TABLE IF NOT EXISTS source_capabilities (
    symbol_id TEXT NOT NULL REFERENCES instruments(symbol_id) ON DELETE RESTRICT,
    capability TEXT NOT NULL CHECK (
        capability IN (
            'PRICE', 'OHLCV', 'TICK', 'ORDER_FLOW',
            'AGGRESSOR', 'CVD', 'ORDER_BLOCKS', 'MARKET_EVENTS'
        )
    ),
    source_name TEXT NOT NULL,
    available BOOLEAN NOT NULL DEFAULT FALSE,
    freshness_status TEXT NOT NULL CHECK (
        freshness_status IN ('LIVE', 'DELAYED', 'STALE', 'UNAVAILABLE')
    ),
    source_ts_utc TIMESTAMPTZ,
    receive_ts_utc TIMESTAMPTZ,
    details JSONB NOT NULL DEFAULT '{}'::jsonb,
    updated_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (symbol_id, capability, source_name)
);

CREATE INDEX IF NOT EXISTS idx_source_cap_symbol ON source_capabilities(symbol_id);
CREATE INDEX IF NOT EXISTS idx_source_cap_capability ON source_capabilities(capability, available);

INSERT INTO schema_migrations (version, description)
VALUES ('003_source_availability', 'Independent per-symbol per-source capability availability table')
ON CONFLICT (version) DO NOTHING;
