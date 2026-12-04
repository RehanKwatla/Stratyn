# Phase H2 — Rust Backend Skeleton

## 1. Crate & Dependencies (`backend/Cargo.toml`)

- Crate name: `stratyn_backend` (`version = "0.1.0"`, `edition = "2021"`).
- Key dependencies:
  - `axum = "0.7"`
  - `tokio = { version = "1.40", features = ["full"] }`
  - `tower = "0.5"`
  - `tower-http = { version = "0.6", features = ["fs", "request-id", "trace", "util"] }`
  - `serde = { version = "1.0", features = ["derive"] }`, `serde_json = "1.0"`
  - `thiserror = "2.0"`
  - `chrono = { version = "0.4", features = ["serde"] }`
  - `dotenvy = "0.15"`
  - `tracing = "0.1"`, `tracing-subscriber = { version = "0.3", features = ["env-filter", "json"] }`
  - `uuid = { version = "1.10", features = ["v4"] }`
- Dev dependencies: `http-body-util = "0.1"`, `tower = { version = "0.5", features = ["util"] }`.

## 2. Module Layout (`backend/src/`)

| File | Responsibility |
| :--- | :--- |
| `lib.rs` | Exports `build_router(state: AppState) -> Router`, mounts `/api/v1/health` (public), `/api/v1/status` (Bearer-protected), `SetRequestIdLayer`, `TraceLayer`, `PropagateRequestIdLayer`, and `ServeDir` static fallback on `frontend_dir`. |
| `main.rs` | Loads `.env` via `dotenvy`, initializes JSON `tracing_subscriber`, parses `AppConfig::from_env()`, binds `TcpListener`, and runs `axum::serve` with `ctrl_c` / `SIGTERM` graceful shutdown. |
| `config.rs` | `AppConfig::from_env()` / `from_map()`, redacts `database_url` and `api_key` in `Debug`, requires non-empty `DATABASE_URL`, `REDIS_URL`, `STRATYN_API_KEY`, and rejects `PAPER_TRADING_ONLY=false` with `ConfigError::LiveTradingProhibited`. |
| `error.rs` | `AppError` (`Unauthorized`, `BadRequest`, `Internal`) implementing `IntoResponse` with structured JSON `{status, code, message, timestamp_utc}`. |
| `state.rs` | `AppState { config: Arc<AppConfig> }`. |
| `clients/mod.rs` | `probe_tcp_dependency(url, timeout_ms)` returning `"ok"`, `"unreachable"`, or `"unverified"` without crashing on unreachable endpoints. |
| `middleware/auth.rs` | `require_bearer_auth` middleware using constant-time byte comparison against `state.config.api_key`. |
| `routes/health.rs` | `health_handler` (`GET /api/v1/health`) and `status_handler` (`GET /api/v1/status`). |
| `services/mod.rs` | Placeholder module reserved for Phase H3+ domain services. |

## 3. Static Frontend Staging (`frontend/`)

- Copied `D:\market-lab-audit\web\*` untouched into `D:\06_MetaRL\frontend\`:
  - `index.html` (3,044 bytes)
  - `lab.html` (24,788 bytes)
  - `sector.html` (103,193 bytes)
  - `smart.html` (82,903 bytes)
- `D:\market-lab-audit\` was not modified.
