# H1 — Service Architecture

## 1. 10 Logical Components & Communication Protocols

| # | Component | Runtime | Responsibility | Protocol |
|---|---|---|---|---|
| 1 | **Rust API Gateway** | Rust (`Axum` + `Tokio`) | HTTP/WS entrypoint, static UI serving, request validation, timeouts, circuit breaking | REST (`/api/v1/*`) + WS (`/ws/v1/stream`) |
| 2 | **Auth & Authorization Boundary** | Rust (`Axum` middleware) | API key / JWT session validation, paper-trading-only guard | HTTP headers / WS token |
| 3 | **Market Data Service** | Rust + Python (`integration/market_data.py`) | Ingestion from Market Lab (`HistoricalMarketDataPort`, `LiveMarketDataPort`), IST→UTC, symbol mapping, TimescaleDB/Redis/Parquet | Internal HTTP/JSON + SQL/Redis |
| 4 | **Python Intelligence Service** | Python (`FastAPI`/`Uvicorn` or local RPC) | Runs `QuantCandidateAdapter`, `MLCandidateAdapter`, `RiskIntelligenceAdapter` (`SP-05`), `SwingCandidateAdapter`, `SmartMoneyContextAdapter`, `SectorMapAdapter` | Local HTTP/JSON (`127.0.0.1:8100`) |
| 5 | **Strategy Selection Service** | Python (`CandidateSelectorPort`) | Filters eligible `CandidateSignal`s (`QP-02`, `SP-02`, `SP-03`, Market Lab), applies horizon grouping & `NO_TRADE` rules | Called by Intelligence/Orchestrator |
| 6 | **Deterministic Risk Service** | Python (`DeterministicRiskController` + `quant_layer`) | Final pre-trade authority (`max_position_weight`, `halt_drawdown`, `market_stress_dd`, `sector_map`, long-only) | Synchronous call via `RiskExecutionBridge` |
| 7 | **Portfolio & Execution Sim Service** | Python (`DeliveryExecutionEngine`, `PortfolioState`) + Postgres ledger | `PAPER_TRADING_ONLY = True` simulated fills (`next_open`, `15 bps`), cash/shares/PnL persistence | Synchronous bridge + SQL write |
| 8 | **Event Management Service** | Rust (`Tokio` broadcast channel) | Publishes `SignalGenerated`, `RiskRejected`, `OrderExecuted`, `FeedStale` events to WS clients & notification queue | In-process `tokio::sync::broadcast` |
| 9 | **Tredy Noti Adapter** | Rust (`NotificationPort` trait) | Dispatches selected events to Tredy Noti **once actual Tredy Noti API spec/credentials are provided** | External HTTPS (TBD — uninspected) |
| 10 | **Frontend Application** | Vanilla HTML/CSS/JS (`web/`) | Extends `index.html`, `lab.html`, `sector.html`, `smart.html` + new STRATYN Intelligence/Portfolio view | REST + WebSocket to Rust Gateway |

## 2. Proposed Repository Folder Structure (`D:\06_MetaRL`)
- `backend/` — Rust Cargo workspace (`Cargo.toml`, `src/main.rs`, `src/routes/`, `src/clients/python_intel.rs`, `src/events/`, `src/notifications/tredy_noti.rs`)
- `intelligence_service/` — Thin Python HTTP wrapper around `integration/` + `meta_rl/`
- `infra/` — `docker-compose.yml` (TimescaleDB + Redis), SQL migrations (`infra/migrations/`)
- `frontend/` — Extended Market Lab `web/` assets served by Axum
- `integration/`, `meta_rl/`, `quant_layer/`, `trained_agents_v2/` — **Preserved intact**
