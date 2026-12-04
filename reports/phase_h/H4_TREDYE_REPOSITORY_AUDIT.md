# Phase H4 — Tredye Noti Repository Audit

## 1. Repository Acquisition Metadata

- **Source URL:** `https://github.com/RehanKwatla/tredye-noti`
- **Local Audit Clone:** `D:\tredye-noti-audit` (unmodified)
- **Branch:** `main`
- **Latest Commit SHA:** `08f9b9315c7771b80830512f6e78cfc0fc991029` (`feat(orderblocks): backtest-driven block selection and retest backtest`)
- **Git Status:** Clean working tree
- **License:** `LICENSE` file exists at root with `0` bytes (no explicit open-source license text declared).
- **Package Manager & Runtime:** Node.js `v24.16.0`, npm `11.13.0` (`package.json` requires `"node": ">=22.5"`, using built-in `node:sqlite`, `node:test`, and native `fetch`).

## 2. Core Dependencies (`package.json`)

- **Backend / Server / Feed:** `express@^5.3.0`, `compression@^1.8.2`, `ws@^8.22.2`, `protobufjs@^8.8.1`
- **Frontend / UI:** `next@^16.4.6`, `react@^19.3.1`, `react-dom@^19.3.1`, `gsap@^3.15.1`, `lucide@^1.72.0`, `@fontsource/*`
- **No trading/execution SDKs:** `package.json` description explicitly states `"Order-flow reminder notifications from Tredye Pulse. Never places trades."`

## 3. Source-Verified Behavior & Test Suite

- **Main Server (`src/server/server.js`, `src/service/flow-service.js`):** Express 5 HTTP server on `PORT=4600` (default) serving SSE (`GET /api/events`), dashboard state (`GET /api/state`), 5-stage order-block funnel (`GET /api/ob/live/snapshot`), stock detail (`GET /api/stock/:symbol`), manual poll (`POST /api/poll`), settings (`POST /api/settings`), edge report (`GET /api/edge-report`), Upstox OAuth/status endpoints, and static HTML/JS/CSS dashboards.
- **SQLite Persistence (`src/store/db.js`):** Uses Node built-in `DatabaseSync` (`node:sqlite`, WAL mode) storing `alerts`, `reminders`, `snoozes`, `settings`, `tracker_positions`, `journal_entries`, `alert_outcomes`, and poll snapshots in `data/tredye-alerts.db`.
- **Test Execution (`npm test` in `D:\tredye-noti-audit` without `node_modules` installed):**
  - `test/ob-backtest.test.js` + `test/orderblock-rules.test.js`: **7 passed** (pure Node logic, zero external deps).
  - `test/engine.test.js` + `test/fixes.test.js`: **2 failed** with `MODULE_NOT_FOUND: 'ws'` because `npm install` was not run on the read-only audit clone.
