# Phase H4.6.1 — Cookie Authentication & Missing-Origin CSRF Audit (Objective C)

**Status:** `PASS`

## 1. Initial Defect Found

Inspection of `backend/src/middleware/auth.rs` revealed that `validate_same_origin` returned `true` whenever the `Origin` header was absent (`let Some(origin_raw) = ... else { return true; };`). As a result, a **cookie-authenticated** state-changing request (`POST`/`PUT`/`PATCH`/`DELETE`) with a **missing `Origin` header** was permitted (`422` instead of `401` in H4.6).

## 2. Narrowly Scoped Fix (`backend/src/middleware/auth.rs`)

- Added `pub fn has_valid_bearer(state: &AppState, headers: &HeaderMap) -> bool`.
- Updated `validate_same_origin`:
  - When `Origin` is **present**: it must match `Host` (or configured `{host}:{port}` / `localhost:{port}`); cross-origin or malformed `Origin` is rejected (`401`).
  - When `Origin` is **missing**: returns `has_valid_bearer(state, headers)` — preserving legitimate non-browser `Authorization: Bearer` clients while **rejecting** cookie-authenticated mutations that omit `Origin` (`401 Unauthorized`).

## 3. Regression & Live Verification

| Scenario | Rust Unit/Integration (`h4_5_auth_and_frontend_tests.rs`) | Live Gateway (`127.0.0.1:8080`) |
| :--- | :---: | :---: |
| Same-origin cookie + valid `Origin: http://127.0.0.1:8080` (`POST`) | `503` (passed auth/CSRF, hit mock upstream) | `422` (passed auth/CSRF, hit DTO validation) / `200` on valid body |
| Cross-origin cookie + `Origin: https://evil.example` (`POST`) | `401 Unauthorized` | `401 Unauthorized` |
| Malformed `Origin: not-a-valid-origin` + cookie (`POST`) | `—` | `401 Unauthorized` |
| **Missing `Origin` + cookie (`POST`)** | **`401 Unauthorized`** | **`401 Unauthorized`** |
| **Bearer token + no `Origin` (`POST`)** | **`503` (passed auth/CSRF)** | **`422` (passed auth/CSRF)** |
| Invalid Bearer token (`GET /status`) | `401 Unauthorized` | `401 Unauthorized` |
| Logout (`POST /auth/logout`) + post-logout `GET /status` | `200 OK` -> `401 Unauthorized` | `200 OK` -> `401 Unauthorized` |

## 4. Browser Verification After Fix

- Verified in live browser (`4d1c73b4-931b-4077-93dd-ffa33d6bdaf7`, `visited_origins: http://127.0.0.1:8080`, `blocked_origins: none`):
  - Unlock (`POST /api/v1/auth/session`) -> `200 OK`
  - `/paper.html` (`POST /api/v1/selection/RELIANCE` + `POST /api/v1/simulate`) -> `200 OK` (`APPROVED`, `FILLED_BUY`)
  - `/risk.html` (`POST /api/v1/selection/RELIANCE`) -> `200 OK`
  - `/events.html` (`GET /api/v1/events/stream`) -> `200 OK` (`heartbeat` events)
  - `Lock` (`POST /api/v1/auth/logout`) -> `200 OK`, UI returns to `LOCKED`, reload stays `LOCKED`.
