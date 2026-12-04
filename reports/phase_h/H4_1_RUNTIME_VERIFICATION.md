# Phase H4.1 — Sidecar Runtime & Endpoint Verification

## 1. Sidecar Bind & Port Isolation

- Bound strictly to `127.0.0.1:4600` (`src/service/flow-service.js:883`).
- Zero port collisions with STRATYN (`8080`, `8100`, `5434`, `6379`) or Market Lab (`8810`).

## 2. Live Endpoint Verification (`http://127.0.0.1:4600`)

| Endpoint | HTTP Status | Observed Response |
| :--- | :---: | :--- |
| `GET /api/state` | `200` | Valid JSON (`sourceMode=DEMO_REPLAY`, `authStatus=DEMO_FORCED`, `wsConnected=False`, `universe=10`). |
| `GET /api/ob/live/snapshot` | `200` | Valid JSON with keys `meta,sectors,stocks`. |
| `GET /api/stock/RELIANCE` | `200` | Valid JSON for `symbol=RELIANCE`. |
| `GET /api/edge-report` | `200` | Valid JSON with keys `days,generatedAt,minSample,excludedOutOfSession,overall,byAgree,byObStatus,byType,bySide,byStrength,byTimeOfDay,bySector,counts,recent`. |
| `GET /api/events` (SSE) | `200` | `content-type: text/event-stream; charset=utf-8`; emitted `event: state` + JSON payload immediately on connect. |

## 3. Shutdown & Restart

- Process stopped cleanly and restarted on `127.0.0.1:4600` (`GET /api/state` returned `200` on restart).
- Console output logged only `🚀 Tredye Flow Alerts running at http://localhost:4600` with no errors or secret leakage.
