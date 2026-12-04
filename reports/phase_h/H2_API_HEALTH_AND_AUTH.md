# Phase H2 — API Health, Authentication & Safety Controls

## 1. Public Health Endpoint (`GET /api/v1/health`)

- Requires no authentication.
- Concurrently probes TCP reachability (`250ms` timeout) for `database_url`, `redis_url`, `python_intel_url`, and `market_lab_url`.
- Returns HTTP `200 OK` with JSON:
  ```json
  {
    "status": "ok | degraded",
    "service": "stratyn-gateway",
    "version": "0.1.0",
    "paper_trading_only": true,
    "timestamp_utc": "<RFC3339>",
    "checks": {
      "timescaledb": "ok | unreachable | unverified",
      "redis": "ok | unreachable | unverified",
      "python_intelligence": "ok | unreachable | unverified",
      "market_lab": "ok | unreachable | unverified"
    }
  }
  ```
- Dependency outages set `status` to `"degraded"` without panicking or failing the health endpoint.

## 2. Bearer Authentication (`GET /api/v1/status`)

- Protected by `require_bearer_auth` middleware (`backend/src/middleware/auth.rs`).
- Requires `Authorization: Bearer <STRATYN_API_KEY>` using constant-time byte comparison.
- Missing or invalid tokens return HTTP `401 Unauthorized` with structured JSON:
  `{"status": 401, "code": "UNAUTHORIZED", "message": "Unauthorized", "timestamp_utc": "..."}`.
- All responses include `x-request-id` via `SetRequestIdLayer` and `PropagateRequestIdLayer`.

## 3. Paper Trading Safety Guard

- `AppConfig` rejects `PAPER_TRADING_ONLY=false` (`0`, `no`) at startup with `ConfigError::LiveTradingProhibited`.
- `simulated_orders_ledger` enforces `CHECK (paper_trading_only = TRUE)` at the database layer.
