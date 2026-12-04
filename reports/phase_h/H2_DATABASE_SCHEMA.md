# Phase H2 — Database Schema (`infra/migrations/001_initial_schema.sql`)

## 1. Schema Design

The initial migration is idempotent (`CREATE EXTENSION IF NOT EXISTS`, `CREATE TABLE IF NOT EXISTS`, `if_not_exists => TRUE`) and stores all timestamps as UTC `TIMESTAMPTZ`:

1. **`instruments`**: Master symbol table (`symbol_id` PK, `exchange`, `sector`, `aliases` JSONB, `adjustment_basis`, `created_at_utc`).
2. **`ohlcv_daily`**: TimescaleDB hypertable partitioned by `ts_utc`, composite PK `(symbol_id, ts_utc)`, FK to `instruments`, positive price and non-negative volume `CHECK` constraints, and `provider`.
3. **`candidate_signals`**: Contract-aligned signal log (`candidate_id` PK, `schema_version`, `source_type`, `strategy_id`, `model_version`, `symbol_id` FK, `signal_ts_utc`, `data_ts_utc`, `direction` in `(-1, 0, 1)`, `prediction_horizon`, `validity`, `provenance`, `payload` JSONB).
4. **`risk_decisions`**: Risk gate audit log (`decision_id` PK, `candidate_id` FK, `approved`, `action_taken`, `target_weight`, `reasons` JSONB, `ts_utc`).
5. **`simulated_orders_ledger`**: Paper-only simulated execution ledger (`order_id` PK, `decision_id` FK, `symbol_id` FK, `side` in `('BUY', 'SELL', 'NONE')`, `shares_delta`, `fill_price`, `cost_paid`, `paper_trading_only BOOLEAN NOT NULL DEFAULT TRUE CHECK (paper_trading_only = TRUE)`).

## 2. Verification Status

- **Live DB Execution:** **BLOCKED** — Docker Desktop is not running, so TimescaleDB container initialization has not been executed yet.
