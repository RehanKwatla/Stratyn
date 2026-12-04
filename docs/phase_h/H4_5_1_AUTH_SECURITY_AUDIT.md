# Phase H4.5.1 — Authentication & Security Audit

## 1. Runtime Origin Topology

- **Frontend & Rust Gateway (`127.0.0.1:8080`):** Strictly **same-origin**. Rust serves `frontend/` via `ServeDir` and mounts `/api/v1/*` on the same host and port.
- **CORS:** No wildcard or credentialed cross-origin CORS is required or enabled.

## 2. Hardening Implemented in `backend/src/`

1. **Cryptographically Secure Session Tokens (`routes/auth.rs`):**
   - `create_session_handler` generates 244-bit CSPRNG tokens (`format!("{}{}", Uuid::new_v4(), Uuid::new_v4())`) after constant-time verification of `STRATYN_API_KEY`.
2. **Server-Side Session Expiration (`state.rs`, `middleware/auth.rs`):**
   - Upgraded `AppState.sessions` from `HashSet<String>` to `HashMap<String, Instant>` with `SESSION_TTL = 8 hours` (`28800s`). Expired sessions are pruned and rejected with `401 Unauthorized`.
3. **Cookie Attributes (`routes/auth.rs`):**
   - Loopback (`127.0.0.1` / `localhost`): `HttpOnly; SameSite=Strict; Path=/; Max-Age=28800`.
   - Non-loopback production hosts: automatically adds `; Secure`.
4. **CSRF Origin Validation (`middleware/auth.rs`):**
   - `validate_same_origin` inspects `Origin` on `POST`/`PUT`/`PATCH`/`DELETE` requests and rejects cross-origin mutations with `401 Unauthorized`.
5. **Revocation & Secret Isolation:**
   - `POST /api/v1/auth/logout` deletes the server-side session and sets `Max-Age=0`.
   - Zero `STRATYN_API_KEY`, `UPSTOX_*`, or `TREDYE_*` secrets exist in `frontend/` assets, `localStorage`, or `sessionStorage`.
   - Bearer authentication (`Authorization: Bearer ...`) remains intact.
