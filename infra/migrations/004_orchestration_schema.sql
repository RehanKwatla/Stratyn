-- Phase H5.5 Non-Destructive Orchestration & Audit Schema
-- Rollback: DROP TABLE IF EXISTS orchestration_decisions; DELETE FROM schema_migrations WHERE version = '004_orchestration_schema';

CREATE TABLE IF NOT EXISTS orchestration_decisions (
    decision_id TEXT PRIMARY KEY,
    symbol_id TEXT NOT NULL REFERENCES instruments(symbol_id) ON DELETE RESTRICT,
    action TEXT NOT NULL CHECK (action IN ('BUY', 'SELL', 'HOLD', 'NO_TRADE')),
    paper_trading_only BOOLEAN NOT NULL DEFAULT TRUE CHECK (paper_trading_only = TRUE),
    selected_strategy TEXT NULL,
    policy_version TEXT NOT NULL,
    config_version TEXT NOT NULL,
    inputs_hash TEXT NOT NULL,
    risk_approved BOOLEAN NOT NULL,
    executed BOOLEAN NOT NULL DEFAULT FALSE,
    execution_status TEXT NOT NULL,
    decision_json JSONB NOT NULL,
    created_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_orchestration_symbol_created
    ON orchestration_decisions (symbol_id, created_at_utc DESC);

CREATE INDEX IF NOT EXISTS idx_orchestration_inputs_hash
    ON orchestration_decisions (inputs_hash);

INSERT INTO schema_migrations (version, description)
VALUES ('004_orchestration_schema', 'Phase H5.5 orchestration decisions and audit persistence')
ON CONFLICT (version) DO NOTHING;
