# Phase H4 — STRATYN ↔ Tredye Noti Integration Architecture

## 1. Recommended Runtime Topology

Run **Tredye Noti as an independent Node.js service** (`PORT=4600`, `http://127.0.0.1:4600`), isolated from:
- **STRATYN Rust Gateway:** `127.0.0.1:8080`
- **STRATYN Python Intelligence Service:** `127.0.0.1:8100`
- **Market Lab:** `127.0.0.1:8810`
- **TimescaleDB / Redis:** `127.0.0.1:5434` / `127.0.0.1:6379`

**Justification:** `tredye-noti` relies on Node.js `>=22.5` built-ins (`node:sqlite`), `protobufjs` WebSocket V3 decoding, and Express 5 SSE streams. Running it as a separate local sidecar avoids port collisions, preserves its SQLite state, and isolates Upstox/Tredye credentials from STRATYN.

## 2. Proposed STRATYN Adapter Layer (`integration/tredye_adapters.py` — Planned for Implementation Stage)

1. **`TredyeDataAdapter`:**
   - Consumes `GET /api/state` and `GET /api/stock/:symbol` from `http://127.0.0.1:4600`.
   - Preserves `exchange_event_time`, `provider_update_time`, `receive_time` (all normalized to UTC), canonical symbol mapping (`CanonicalSymbolMapper`), `market` session phase (`LIVE`, `PRE_OPEN`, etc.), and `provenance="tredye_noti"`.
   - Fails closed (`STALE_OR_MISSING_DATA`) when offline or stale; never fabricates quotes.
2. **`TredyeFlowContextAdapter` (Non-Directional Microstructure Observation):**
   - Extracts `vwap`, `poc`, `val`, `vah`, `buyPct`, `buyPctSource`, `bookBuyPct`, `cvd`, `imb`, `rupeeFlowCr`, `agree`/`totalChecks`, `strengthScore`, and `primaryOB` / `bestBullOB` / `bestBearOB` / `keyLevels`.
   - Explicitly separates **market observations** from actionable trading signals.
3. **`TredyeCandidateAdapter`:**
   - Converts qualifying `IN_ZONE` / `APPROACHING` setups into `CandidateSignal` (`SCHEMA_VERSION = "1.0.0"`), with `source_type` mapped cleanly (contract extension or adapter namespace decision required before implementation), `evaluation_status = "UNVALUATED"`, `confidence = None` (unless empirically calibrated), `expected_return = None`, and `stop_price` from `invalidation` when > 0.
   - Never bypasses `DeterministicRiskController` or `RiskExecutionBridge` (`PAPER_TRADING_ONLY = True`).
4. **`TredyeEventAdapter`:**
   - Subscribes to `GET /api/events` SSE (`state`, alert events) with reconnect backoff and forwards normalized alert/notification envelopes to the Rust gateway (`/api/v1/notifications/...` / `/ws/v1/stream`).
