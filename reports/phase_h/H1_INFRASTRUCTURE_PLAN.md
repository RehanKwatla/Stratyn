# H1 — Infrastructure & Database Plan

## 1. Local Development & Containerized Services
- **Toolchain Prerequisites:**
  - `Python 3.11.15` (`.venv311` already installed and verified).
  - `Docker Desktop` (`docker.exe` already installed at `C:\Program Files\Docker\Docker\resources\bin\docker.exe`).
  - `Rust` (`rustup` / `rustc` / `cargo` — **not yet installed**, required in H2).
- **Docker Compose (`infra/docker-compose.yml`):**
  1. `timescaledb` (`timescale/timescaledb:latest-pg16`, port `5432`) — stores OHLCV, quotes, and structured market observations (hypertables) + relational tables.
  2. `redis` (`redis:7-alpine`, port `6379`) — live quote cache & short-lived session/feed-health state.
- **Parquet Snapshots:** Stored locally under `Data/` and `artifacts/ml/v2/datasets/` (read-only protected).

## 2. Proposed PostgreSQL / TimescaleDB Schema
- `instruments(symbol_id TEXT PRIMARY KEY, exchange TEXT, sector TEXT, aliases JSONB, adjustment_basis TEXT)`
- `ohlcv_daily(symbol_id TEXT, ts_utc TIMESTAMPTZ, open DOUBLE PRECISION, high DOUBLE PRECISION, low DOUBLE PRECISION, close DOUBLE PRECISION, volume DOUBLE PRECISION, provider TEXT, PRIMARY KEY(symbol_id, ts_utc))` *(TimescaleDB hypertable)*
- `candidate_signals(candidate_id TEXT PRIMARY KEY, schema_version TEXT, source_type TEXT, strategy_id TEXT, symbol_id TEXT, signal_ts_utc TIMESTAMPTZ, data_ts_utc TIMESTAMPTZ, direction SMALLINT, horizon TEXT, validity BOOLEAN, payload JSONB)`
- `risk_decisions(decision_id TEXT PRIMARY KEY, candidate_id TEXT, approved BOOLEAN, action_taken TEXT, target_weight DOUBLE PRECISION, reasons JSONB, ts_utc TIMESTAMPTZ)`
- `simulated_orders_ledger(order_id TEXT PRIMARY KEY, decision_id TEXT, symbol_id TEXT, side TEXT, shares_delta DOUBLE PRECISION, fill_price DOUBLE PRECISION, cost_paid DOUBLE PRECISION, paper_trading_only BOOLEAN DEFAULT TRUE, ts_utc TIMESTAMPTZ)`

## 3. Environment Variables & Observability
- `.env.example` (never commit secrets): `DATABASE_URL`, `REDIS_URL`, `PYTHON_INTEL_URL=http://127.0.0.1:8100`, `MARKET_LAB_URL=http://127.0.0.1:8000`, `STRATYN_API_KEY`, `PAPER_TRADING_ONLY=true`, `TREDY_NOTI_API_URL` (placeholder), `TREDY_NOTI_TOKEN` (placeholder).
- Structured JSON logging (`tracing` in Rust, `logging` in Python) + `/api/v1/health` readiness probe.
