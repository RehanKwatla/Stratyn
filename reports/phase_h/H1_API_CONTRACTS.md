# H1 — API Contracts

> [!NOTE]
> **Existing vs. Proposed:** Only Market Lab routes in `D:\market-lab-audit\app.py` (`/api/sm/live`, `/api/sm/chart`, `/api/sm/quote`, `/api/research`, `/api/lab/swing`, `/api/lab/trades`, `/api/lab/summary`, `/api/lab/journal`, `/api/sector`, `/api/stock`, `/api/chart`, `/api/tick`) exist today. **All `/api/v1/*` and `/ws/v1/*` STRATYN endpoints below are PROPOSED for Phase H2+.**

## 1. Proposed Rust Gateway REST Endpoints (`/api/v1/*`)
All endpoints require `Authorization: Bearer <token>` (or local dev API key) except `/api/v1/health`, and return `{ "status": "OK" | "STALE_OR_MISSING_DATA" | "ERROR", "data": ..., "timestamp_utc": "..." }`.

| Endpoint | Method | Request / Query | Response Payload |
|---|---|---|---|
| `/api/v1/health` | `GET` | - | `{ "rust_gateway": "ok", "python_intel": "ok|down", "timescaledb": "ok|down", "redis": "ok|down", "market_lab": "ok|offline", "paper_trading_only": true }` |
| `/api/v1/market/overview` | `GET` | `index=^NSEI` | Latest index snapshot, causal `regime_mkt_dir`, `regime_vol`, feed freshness |
| `/api/v1/market/history/{symbol}` | `GET` | `start`, `end`, `source=parquet\|timescale` | Validated UTC OHLCV bars (`DataFeedResult`) |
| `/api/v1/market/quote/{symbol}` | `GET` | `max_age_sec=300` | Live quote + `exchange_event_time`, `provider_update_time`, `receive_time` (`STALE_OR_MISSING_DATA` if stale/offline) |
| `/api/v1/sector/{symbol}` | `GET` | - | `SectorMapAdapter` industry, macro factors, `sector_map` |
| `/api/v1/smart-money/{symbol}` | `GET` | `as_of` (UTC) | Causal `SmartMoneyContextAdapter` pivots (`confirmed_at <= as_of`) |
| `/api/v1/candidates/{symbol}` | `GET` | `include_market_lab=true` | List of `CandidateSignal` (`SCHEMA_VERSION="1.0.0"`) from Quant, ML V2, and 23 Market Lab swing strategies |
| `/api/v1/selection/{symbol}` | `POST` | `{ "symbol": "RELIANCE", "as_of": "..." }` | Selected `CandidateSignal` or `NO_TRADE` + `RiskAssessment` (`SP-05`) |
| `/api/v1/risk/{symbol}` | `GET` | - | `SP-05` `RiskAssessment` (`volatility_forecast`, `high_vol_prob`, `risk_classification`) + `DeterministicRiskController` limits |
| `/api/v1/portfolio` | `GET` | - | `PortfolioState` (`cash`, `equity`, `positions`, `realized_pnl`, `drawdown`, `paper_trading_only: true`) |
| `/api/v1/orders/simulate` | `POST` | `{ "candidate_id": "...", "fill_price": ... }` | `BridgeOutcome` (`risk_decision`, `execution_result`, updated `PortfolioState`) |
| `/api/v1/notifications/subscriptions` | `GET`/`POST` | `{ "event_types": [...], "channel": "tredy_noti" }` | Event subscription state (Tredy Noti delivery stubbed until API spec provided) |

## 2. WebSocket Stream (`/ws/v1/stream`)
- Server pushes JSON envelopes: `{ "event_type": "QUOTE_UPDATE" | "CANDIDATES_READY" | "RISK_DECISION" | "ORDER_FILLED" | "FEED_STALE", "symbol": "...", "payload": {...}, "timestamp_utc": "..." }`.
