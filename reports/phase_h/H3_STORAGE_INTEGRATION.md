# Phase H3 — Storage & Cache Integration

## 1. Live Infrastructure Status

Because local port `5432` (host PostgreSQL) and `5433` (`continuum-db`) were occupied, `stratyn-timescaledb` was started on `127.0.0.1:5434` and `stratyn-redis` on `127.0.0.1:6379` via `docker compose --env-file .env -f infra/docker-compose.yml up -d`. Both containers reached `(healthy)` status.

## 2. TimescaleDB / PostgreSQL Persistence (`intelligence_service/clients/database.py`)

- Driver: SQLAlchemy 2.0 + `psycopg[binary]`.
- Uses parameterized `text(...)` SQL inside `with self._engine.begin() as conn:` transactions.
- Tables wired to `infra/migrations/001_initial_schema.sql`: `instruments`, `ohlcv_daily`, `candidate_signals`, `risk_decisions`, `simulated_orders_ledger`.
- All timestamps normalized to UTC; duplicate candidates, OHLCV bars, risk decisions, and simulated orders prevented via `ON CONFLICT ... DO NOTHING`.
- Unreachable DB returns `check_health() == "unavailable"` and `False` on writes without crashing.

## 3. Redis Caching (`intelligence_service/clients/redis_client.py`)

- Short-lived caches with explicit TTLs:
  - Quotes (`stratyn:quote:{SYMBOL}`, default `300s`)
  - Feed freshness (`stratyn:freshness:{SYMBOL}`, default `300s`)
  - Service health (`stratyn:health:stratyn-intelligence`, default `30s`)
  - Derived market context (`stratyn:ctx:market:{SYMBOL}`, default `300s`)
- Redis failures are caught cleanly and never corrupt PostgreSQL transactions or crash the intelligence service.
- Parquet datasets (`adjusted_ohlcv_stocks.parquet`, `benchmark_nifty50.parquet`) remain read-only reproducible historical snapshots.
