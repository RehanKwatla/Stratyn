# Phase H3 — Python Intelligence Service Implementation

## 1. Service Overview

Created `intelligence_service/` as a thin FastAPI + Uvicorn internal HTTP service bound to `127.0.0.1:8100` (not exposed publicly; fronted by the Rust Axum gateway).

## 2. Implemented Modules

| Module | Responsibility |
| :--- | :--- |
| `intelligence_service/config.py` | `IntelConfig.from_env()` with built-in `.env` loader, secret redaction in `__repr__`, and startup enforcement of `PAPER_TRADING_ONLY = True`. |
| `intelligence_service/main.py` | `create_app()` FastAPI factory, lifespan resource management, JSON logging, `x-request-id` correlation middleware, and structured 500 exception containment. |
| `intelligence_service/dependencies.py` | `ServiceContainer` and `get_container` dependency provider. |
| `intelligence_service/schemas/requests.py` | `SelectionRequest`, `SimulateRequest`. |
| `intelligence_service/schemas/responses.py` | `HealthResponse`, `DependencyStatus`, `CandidatesResponse`, `RiskResponse`, `SelectionResponse`, `SimulationResponse`, `MarketDataResponse`. |
| `intelligence_service/routes/health.py` | `GET /health` — probes live TimescaleDB, Redis, and Market Lab status (`healthy` / `degraded` / `unavailable` / `unverified`). |
| `intelligence_service/routes/candidates.py` | `GET /intel/candidates/{symbol}` — generates `CandidateSignal` list (`include_market_lab` optional, `persist` optional). |
| `intelligence_service/routes/risk.py` | `GET /intel/risk/{symbol}` — returns SP-05 non-directional `RiskResponse`. |
| `intelligence_service/routes/selection.py` | `POST /intel/selection/{symbol}` — applies freshness, validity, `ELIGIBLE`-only filter, horizon compatibility, conflict check, and SP-05 `NO_TRADE` gating. |
| `intelligence_service/routes/simulation.py` | `POST /intel/simulate` — invokes `RiskExecutionBridge` in `PAPER_TRADING_ONLY = True` mode and persists decisions/orders transactionally. |
| `intelligence_service/routes/market.py` | `GET /intel/market/{symbol}` — returns validated historical OHLCV summary, `SectorMapAdapter`, causal `SmartMoneyContextAdapter` pivots (`confirmed_at <= as_of`), and fault-isolated `ResearchContextAdapter`. |
