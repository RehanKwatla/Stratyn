# Phase H4.5 — Pre-Implementation Frontend Audit

## 1. Existing Frontend Inventory (`D:\06_MetaRL\frontend\`)

| File | Size | Role | Preserved? |
| :--- | :---: | :--- | :---: |
| `index.html` | 3,044 B | Shadow-DOM composite shell mounting `smart.html`, `sector.html`, `lab.html`; loads `lightweight-charts@4.2.0` + Google Fonts. | Extended into unified STRATYN Dashboard shell |
| `lab.html` | 24,788 B | Market Lab 23 swing strategies viewer (`/api/lab/swing`). | Retained intact + linked in Strategy Lab |
| `sector.html` | 103,193 B | Sector heatmap, stock search, OHLCV charts (`/api/sector`, `/api/stock`, `/api/chart`, `/api/tick`, `/api/research`). | Retained intact + linked in Sector Intelligence |
| `smart.html` | 82,903 B | Smart Money swings & chart (`/api/sm/live`, `/api/sm/chart`, `/api/sm/quote`, `/api/lab/trades`). | Retained intact + linked in Smart Money |

## 2. Reusable Assets & Design Tokens

- **Chart Library:** `lightweight-charts@4.2.0` (TradingView Lightweight Charts standalone CDN) already used in Market Lab.
- **Typography:** `Barlow Condensed`, `Inter`, `JetBrains Mono`.
- **Gap Identified:** Existing Market Lab pages call `/api/*` Market Lab routes directly and have no unified dark workstation shell, no `HttpOnly` session auth against Rust `/api/v1/*`, and no pages for NSE Universe (`2,766`), Market Flow, Stock Intelligence, Risk Monitor, Paper Trading, Alerts/SSE, or Data Sources.

## 3. Security & Backend Gaps Addressed in H4.5

1. **Browser Authentication Without Exposing `STRATYN_API_KEY`:**
   Add `POST /api/v1/auth/session`, `GET /api/v1/auth/session`, `POST /api/v1/auth/logout` in Rust issuing an `HttpOnly; SameSite=Strict` session cookie after constant-time verification of `STRATYN_API_KEY`, accepted alongside `Authorization: Bearer` in `require_bearer_auth`.
2. **Paginated NSE Universe Endpoint:**
   Add `GET /intel/flow/universe` (Python) and `GET /api/v1/flow/universe` (Rust) supporting `q`, `feed_tier`, `dominance_side`, `page`, `page_size` (max `100`) so the `2,766`-equity NSE Market Watch never fetches all 2,766 detailed records at once.
3. **Missing Backend Gaps Documented (Not Fabricated):**
   - Index-level live quotes for `NIFTY 50`, `SENSEX`, `NIFTY BANK` and persisted `simulated_orders_ledger` history listing endpoint are not yet exposed by H4.4; UI displays `UNAVAILABLE` / session-local simulation log honestly until added.
