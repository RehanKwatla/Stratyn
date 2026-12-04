# Phase H4 — Tredye Noti API, Authentication & Data Governance Audit

## 1. Upstox Authentication & Connectivity (`src/upstox/client.js`, `src/upstox/jwt.js`)

- **OAuth2 Flow:** `GET /api/upstox/login` redirects to `https://api.upstox.com/v2/login/authorization/dialog`; `GET /api/upstox/callback` exchanges `code` using `UPSTOX_API_KEY`, `UPSTOX_API_SECRET`, and `UPSTOX_REDIRECT_URI` (default `http://localhost:4600/api/upstox/callback`).
- **Token Handling:** Supports daily OAuth JWTs, 1-year Analytics tokens (`UPSTOX_ACCESS_TOKEN`), and `UPSTOX_EXTENDED_TOKEN`, persisted locally to `data/upstox-token.json` (`0600`) and `.env` (`0600`).
- **WebSocket Feed:** Connects to Upstox Market Data Feed V3 using `MarketDataFeedV3.proto` (`protobufjs`) and `ws`.
- **Rate Limiting & Candle Caching:** Uses `candleCache` and `candleInFlight` deduplication maps.

## 2. Tredye Authentication & Connectivity (`src/tredye/client.js`)

- **Auth Flow:** `POST https://www.tredye.com/api/auth/login` with `TREDYE_EMAIL` / `TREDYE_PASSWORD`, or direct browser session `TREDYE_COOKIE`, persisted to `.session-cookie` (`0600`).
- **Data Feeds:** Fetches `https://data.tredye.com/data/orderflow.json`, `flow.json`, and `orderflow_p{sh}.json`, falling back to `data/last-live-snapshot.json` or `/api/orderflow`.
- **Rate Limits:** Handles HTTP `429` via `retry-after` header (`backoffUntilMs`) and `401` re-login retry.

## 3. Required Environment Variables (Tredye Noti Side — Never Copy Secrets into STRATYN)

- `PORT=4600`
- `UPSTOX_API_KEY`, `UPSTOX_API_SECRET`, `UPSTOX_REDIRECT_URI`, `UPSTOX_ACCESS_TOKEN`, `UPSTOX_EXTENDED_TOKEN`
- `TREDYE_EMAIL`, `TREDYE_PASSWORD`, `TREDYE_COOKIE`
- `POLL_ALWAYS=false`

## 4. Data Licensing & Persistence Decision

- **Licensing:** `LICENSE` is `0` bytes; `tredye.com` and Upstox feeds are external third-party/broker feeds subject to their respective terms of service and cannot be redistributed publicly.
- **Persistence Boundary:** Keep `D:\tredye-noti-audit`'s SQLite store (`data/tredye-alerts.db`) **authoritative** for its internal alerts, reminders, snoozes, journal, and `alert_outcomes`. STRATYN should only ingest normalized, provenance-tagged `CandidateSignal` / microstructure context records into TimescaleDB when explicitly enabled.
