# Phase H4.6 — Security Regression Report (Objective G)

**Status:** `PASS`

Verified live against Rust Gateway (`http://127.0.0.1:8080/api/v1`).

| Check | Test Condition | Observed Result |
| :--- | :--- | :---: |
| Public `/health` | Unauthenticated `GET /api/v1/health` | `200 OK` |
| Unauthenticated protected routes | `GET /status`, `/candidates/RELIANCE`, `/flow/RELIANCE`, `/events/stream`, `POST /simulate` | All `401 Unauthorized` |
| Invalid credentials | Wrong Bearer token; wrong `api_key` on `POST /auth/session` | `401 Unauthorized` |
| Session creation & cookie flags | Valid `POST /auth/session` (`Origin: http://127.0.0.1:8080`) | `200 OK`; `HttpOnly; SameSite=Strict; Path=/; Max-Age=28800` |
| Cookie auth on REST & SSE | `GET /status` and `GET /events/stream` with `stratyn_session` cookie | `200 OK` (`text/event-stream; charset=utf-8`) |
| CSRF Cross-Origin & Malformed Origin | `POST /simulate` with cookie + `Origin: https://evil.example` or `not-a-valid-origin` | `401 Unauthorized` |
| CSRF Same-Origin & Bearer Auth | `POST /simulate` with same-origin cookie or non-browser Bearer token (no Origin) | `422` (passed auth & CSRF, reached DTO validation) |
| Wildcard CORS check | `GET /status` with `Origin: https://evil.example` | `Access-Control-Allow-Origin: null`, `Access-Control-Allow-Credentials: null` |
| Logout revocation | `POST /auth/logout` followed by `GET /status` with old cookie | Logout `200 OK` (`Max-Age=0`), subsequent `GET /status` -> `401 Unauthorized` |
| Frontend secret isolation | Automated test `test_no_hardcoded_secrets_or_direct_internal_ports_in_stratyn_frontend` | `PASS` (no secrets or `localStorage`/`sessionStorage` token storage) |
