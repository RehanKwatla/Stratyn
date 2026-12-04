# Phase H4.4 — Rust Gateway API Contracts (`/api/v1/*`)

All endpoints except `GET /api/v1/health` require `Authorization: Bearer <STRATYN_API_KEY>` (constant-time check).

## 1. Endpoints

| Method & Path | Upstream Python Path | Purpose |
| :--- | :--- | :--- |
| `GET /api/v1/health` | TCP probes | Public gateway & dependency reachability check. |
| `GET /api/v1/status` | `GET /health` | Protected live status (`HEALTHY \| DEGRADED \| UNAVAILABLE`) for Gateway, Python, TimescaleDB, Redis, Tredye. |
| `GET /api/v1/flow/:symbol` | `GET /intel/flow/{symbol}` | Normalized flow intelligence (`BULL \| BEAR \| FLAT \| UNAVAILABLE`, `null`-preserving metrics, aggressor, OBs). |
| `GET /api/v1/flow/:symbol/history` | `GET /intel/flow/{symbol}/history` | Historical `intraday_flow_snapshots` (`start`, `end` RFC3339, `limit` 1..500). |
| `GET /api/v1/sources/:symbol` | `GET /intel/sources/{symbol}` | Primary `feed_tier` + independent `source_capabilities` (`PRICE`, `OHLCV`, `TICK`, `ORDER_FLOW`, `AGGRESSOR`, `CVD`, `ORDER_BLOCKS`, `MARKET_EVENTS`). |
| `GET /api/v1/candidates/:symbol` | `GET /intel/candidates/{symbol}` | Combined Quant + ML V2 + Market Lab + Tredye (`UNVALUATED`) `CandidateSignal` list. |
| `GET /api/v1/market/:symbol` | `GET /intel/market/{symbol}` | Validated OHLCV, sector, causal Smart Money swings, fault-isolated research. |
| `GET /api/v1/risk/:symbol` | `GET /intel/risk/{symbol}` | Non-directional SP-05 `RiskAssessment`. |
| `POST /api/v1/selection/:symbol` | `POST /intel/selection/{symbol}` | Causal candidate selection + `NO_TRADE` gating. |
| `POST /api/v1/simulate` | `POST /intel/simulate` | `RiskExecutionBridge` paper-only simulation (`PAPER_TRADING_ONLY = true`). |
| `GET /api/v1/events/stream` | `GET /intel/events/stream` | Authenticated SSE proxy (`heartbeat` + Tredye events, preserving IDs & types). |

*(Backward-compatible H3 aliases `/api/v1/intel/*` remain mounted.)*

## 2. Error Contract & Mappings (`backend/src/error.rs`)

Structured JSON: `{"status": <u16>, "code": "<CODE>", "message": "...", "timestamp_utc": "..."}` + `x-request-id` header:
- `400` `INVALID_REQUEST` (invalid symbol, bad `start`/`end`, `limit > 500`, upstream 400/422)
- `401` `UNAUTHORIZED` (missing/invalid Bearer token)
- `404` `NOT_FOUND` (upstream 404)
- `429` `RATE_LIMITED` (upstream 429)
- `502` `UPSTREAM_ERROR` (Python 5xx / malformed JSON)
- `503` `UPSTREAM_UNAVAILABLE` (Python unreachable / circuit breaker open)
- `504` `UPSTREAM_TIMEOUT` (Python request timeout)

## 3. Sample `curl` Commands

```bash
curl -s http://127.0.0.1:8080/api/v1/health
curl -s -H "Authorization: Bearer $STRATYN_API_KEY" http://127.0.0.1:8080/api/v1/status
curl -s -H "Authorization: Bearer $STRATYN_API_KEY" http://127.0.0.1:8080/api/v1/flow/RELIANCE
curl -s -H "Authorization: Bearer $STRATYN_API_KEY" "http://127.0.0.1:8080/api/v1/flow/RELIANCE/history?limit=10"
curl -s -H "Authorization: Bearer $STRATYN_API_KEY" http://127.0.0.1:8080/api/v1/sources/RELIANCE
curl -s -H "Authorization: Bearer $STRATYN_API_KEY" http://127.0.0.1:8080/api/v1/candidates/RELIANCE
curl -s -H "Authorization: Bearer $STRATYN_API_KEY" http://127.0.0.1:8080/api/v1/risk/RELIANCE
curl -N -H "Authorization: Bearer $STRATYN_API_KEY" http://127.0.0.1:8080/api/v1/events/stream
```
