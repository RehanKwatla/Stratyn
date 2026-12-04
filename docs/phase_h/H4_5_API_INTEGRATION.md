# Phase H4.5 — API Integration & Browser Session Authentication

## 1. Secure Browser Authentication Flow

- `backend/src/routes/auth.rs` + `backend/src/middleware/auth.rs`:
  - `POST /api/v1/auth/session` verifies `api_key` in constant time against `STRATYN_API_KEY` and issues an `HttpOnly; SameSite=Strict; Path=/` cookie (`stratyn_session`).
  - `GET /api/v1/auth/session` checks current session/Bearer auth state.
  - `POST /api/v1/auth/logout` revokes the server-side session token and expires the cookie.
  - `require_bearer_auth` accepts either `Authorization: Bearer <STRATYN_API_KEY>` or a valid `stratyn_session` cookie.
- Zero secrets are embedded in HTML/JavaScript or stored in `localStorage` / `sessionStorage`.

## 2. Frontend-to-Rust Gateway Endpoints Used (`/api/v1/*`)

- `GET /api/v1/status`, `GET /api/v1/auth/session`, `POST /api/v1/auth/session`, `POST /api/v1/auth/logout`
- `GET /api/v1/flow/universe` (added in H4.5 for paginated 2,766-equity NSE Market Watch)
- `GET /api/v1/flow/:symbol`, `GET /api/v1/flow/:symbol/history`, `GET /api/v1/sources/:symbol`
- `GET /api/v1/candidates/:symbol`, `GET /api/v1/market/:symbol`, `GET /api/v1/risk/:symbol`
- `POST /api/v1/selection/:symbol`, `POST /api/v1/simulate`, `GET /api/v1/events/stream`

## 3. Documented Backend Gaps (Not Fabricated)

1. Live index quote endpoints for `NIFTY 50`, `SENSEX`, and `NIFTY BANK` are not yet exposed; `index.html` displays `HISTORICAL PARQUET` / `UNAVAILABLE` honestly.
2. Persisted `simulated_orders_ledger` history listing endpoint is not yet exposed; `paper.html` displays current browser-session simulation runs and notes this explicitly.
