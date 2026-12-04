# Phase H4.6 — Integration Test Report (Objective A)

**Status:** `PASS`

## 1. End-to-End Pipeline Verification (`8080 -> 8100 -> 4600 / 5434 / 6379`)

| Stage | Endpoint / Component | Observed Result |
| :--- | :--- | :--- |
| Health & Status | `GET /api/v1/health`, `GET /api/v1/status` | `200 OK`; `paper_trading_only: true`; `timescaledb: ok`, `redis: ok`, `python_intelligence: ok`, `market_lab: unreachable` |
| NSE Universe | `GET /api/v1/flow/universe?page=1&page_size=20` | `200 OK`; `total: 2766`, `items_count: 20` |
| Market Data | `GET /api/v1/market/RELIANCE` | `200 OK`; `bars_count: 7734`, causal swings computed |
| Market Flow | `GET /api/v1/flow/RELIANCE` | `200 OK`; `classification: "BULL"`, `freshness: "LIVE"`, `ltp: 2928.4`, `buy_pct: 66.4` |
| Flow History & Sources | `GET /api/v1/flow/RELIANCE/history?limit=10`, `GET /api/v1/sources/RELIANCE` | `200 OK`; `history: 0` (when no snapshots persisted for range), `capabilities_count: 5` |
| Candidate Generation | `GET /api/v1/candidates/RELIANCE?include_market_lab=true` | `200 OK`; `count: 32` across all 4 sources: `["market_lab", "ml_v2", "quant", "tredye_noti"]` |
| Candidate Selection | `POST /api/v1/selection/RELIANCE` | `200 OK`; selected `ml_v2:SP-02:RELIANCE:1792693800` |
| SP-05 Risk | `GET /api/v1/risk/RELIANCE` | `200 OK`; `validity: true`, `risk_classification: "LOW"`, `non_directional: true`, `volatility_forecast: 0.2809925973415375` |
| Paper Simulation | `POST /api/v1/simulate` | `200 OK`; `paper_trading_only: true`, `approved: true`, `risk_reasons: ["QUANT_RC_APPROVED"]`, `execution_status: "FILLED_BUY"`, `persisted: true` |
| Invalid Symbol | `GET /api/v1/flow/INVALID_SYM_XYZ999` | `200 OK`; `classification: "UNAVAILABLE"`, `freshness: "UNAVAILABLE"`, all metrics `null`, `errors: ["SYMBOL_NOT_IN_TREDYE_STATE"]` |

## 2. TimescaleDB Schema & Integrity (`127.0.0.1:5434`)

- **Table Counts:** `instruments` (`2766`), `nse_universe_registry` (`2766`), `ohlcv_daily` (`0`), `candidate_signals` (`37`), `risk_decisions` (`1`), `simulated_orders_ledger` (`1`), `intraday_flow_snapshots` (`1`), `tredye_event_log` (`0`), `source_capabilities` (`5`), `schema_migrations` (`2`).
- **Migrations:** `002_market_flow_schema` and `003_source_availability` applied.
- **Hypertables:** `intraday_flow_snapshots`, `ohlcv_daily`.
- **Foreign Keys:** All application FKs (`candidate_signals`, `nse_universe_registry`, `ohlcv_daily`, `risk_decisions`, `simulated_orders_ledger`, `source_capabilities`) use `ON DELETE RESTRICT`.
- **Duplicates & Timezone:** Zero duplicates in `nse_universe_registry`, `intraday_flow_snapshots`, and `tredye_event_log`; DB session timezone `UTC`.
