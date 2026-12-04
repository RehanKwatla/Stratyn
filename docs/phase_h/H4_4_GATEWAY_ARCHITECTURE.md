# Phase H4.4 — Rust Gateway Architecture

## 1. Layered Topology

`Frontend (future H4.5) -> Rust Gateway (127.0.0.1:8080) -> Python Intelligence (127.0.0.1:8100) -> Engines / TimescaleDB (5434) / Redis (6379) / Tredye (4600)`

## 2. Rust Gateway Components (`backend/src/`)

- **`clients/python_intel.rs` (`PythonIntelClient`):** Shared `reqwest::Client` (`connect_timeout = 2500ms`, `timeout = 5000ms`, `pool_max_idle_per_host = 16`), `validate_symbol`, circuit breaker (`failure_threshold = 3`, `cooldown = 15s`), `x-request-id` forwarding, typed DTOs preserving `Option<f64>`/`null`, and streaming SSE response handle.
- **`middleware/auth.rs`:** Constant-time Bearer token check (`STRATYN_API_KEY`), never logging `Authorization` headers.
- **`routes/health.rs`:** Public `/api/v1/health` + protected `/api/v1/status` aggregating Python `/health`.
- **`routes/flow.rs`:** `/api/v1/flow/:symbol`, `/api/v1/flow/:symbol/history` (RFC3339 & `limit 1..500` validation), `/api/v1/sources/:symbol`.
- **`routes/intel.rs`:** `/api/v1/candidates/:symbol`, `/api/v1/market/:symbol`, `/api/v1/risk/:symbol`, `/api/v1/selection/:symbol`, `/api/v1/simulate`.
- **`routes/events.rs`:** `/api/v1/events/stream` SSE proxy (`Body::from_stream(resp.bytes_stream())`, zero Tokio blocking, automatic disconnect cancellation).

## 3. Configuration & Startup Order

1. Start Docker TimescaleDB (`5434`) & Redis (`6379`).
2. Start Tredye Noti sidecar (`127.0.0.1:4600`).
3. Start Python Intelligence Service (`127.0.0.1:8100`).
4. Start Rust Gateway (`127.0.0.1:8080`).
