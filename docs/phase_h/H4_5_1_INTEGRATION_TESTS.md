# Phase H4.5.1 — Integration & E2E Test Results

## 1. Live 3-Tier E2E Cookie/CSRF/SSE/Simulation Verification (`8080 -> 8100 -> 4600`)

Executed against live `stratyn_backend.exe` (`8080`), `uvicorn` (`8100`), `tredye-noti --demo` (`4600`), `stratyn-timescaledb` (`5434`), and `stratyn-redis` (`6379`):

- All 12 frontend routes (`/`, `/index.html`, `/universe.html`, `/flow.html`, `/stock.html`, `/risk.html`, `/paper.html`, `/events.html`, `/sources.html`, `/lab.html`, `/sector.html`, `/smart.html`): **`200 OK`**
- Unauthenticated `GET /api/v1/status`: **`401 UNAUTHORIZED`**
- `POST /api/v1/auth/session` (valid key): **`200 OK`**, issued `HttpOnly; SameSite=Strict; Path=/; Max-Age=28800`
- Cookie-authenticated GETs (`/status`, `/flow/universe`, `/flow/RELIANCE`, `/flow/RELIANCE/history`, `/sources/RELIANCE`, `/candidates/RELIANCE`, `/risk/RELIANCE`, `/market/RELIANCE`): **`200 OK`**
- Cross-origin CSRF `POST /api/v1/selection/RELIANCE` (`Origin: https://evil.example`): **`401 UNAUTHORIZED`**
- Same-origin `POST /api/v1/selection/RELIANCE` + `POST /api/v1/simulate`: **`200 OK`**, `paper_trading_only: true` *(fixed `#[serde(skip_serializing_if = "Option::is_none")]` on `SelectionRequestDto` & `SimulationRequestDto` so omitted optional fields don't fail Pydantic validation)*
- Cookie-authenticated SSE `GET /api/v1/events/stream`: **`200 OK`**, `id: hb-... | event: heartbeat`
- `POST /api/v1/auth/logout` -> subsequent `GET /api/v1/status`: **`401 UNAUTHORIZED`**

## 2. Automated Test Suites

- **Rust `cargo test` (`D:\06_MetaRL\backend`):** `11` (`gateway_tests`) + `1` (`h4_4_gateway_tests`) + `1` (`h4_5_auth_and_frontend_tests`, including CSRF check) = **13 passed, 0 failed**.
- **Python & Tredye Suites:** Verified in post-hardening run (`39` Python + `52` Tredye).
