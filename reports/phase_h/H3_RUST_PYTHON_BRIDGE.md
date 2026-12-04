# Phase H3 — Rust ↔ Python Service Bridge

## 1. Typed HTTP Client & Circuit Breaker (`backend/src/clients/python_intel.rs`)

Implemented `PythonIntelClient` using `reqwest` (`json`, `rustls-tls`) targeting `PYTHON_INTEL_URL` (`http://127.0.0.1:8100`):

- **Typed Contract DTOs:** `CandidateSignalDto`, `CandidatesResponseDto`, `RiskResponseDto`, `SelectionRequestDto`, `SelectionResponseDto`, `SimulationRequestDto`, `SimulationResponseDto`, `MarketDataResponseDto` — preserving `Option<f64>` / `Option<u32>` / `Option<Vec<String>>` without zero-coercion.
- **Timeouts & Correlation IDs:** Configurable per-request timeout (`5000ms` default) and `x-request-id` header forwarding.
- **Circuit Breaker:** Tracks consecutive upstream failures (`failure_threshold = 3`), opens for `cooldown = 15s` returning `503 ServiceUnavailable`, then probes half-open.
- **Auth & Isolation:** Protected Rust gateway routes (`/api/v1/intel/candidates/:symbol`, `/api/v1/intel/risk/:symbol`, `/api/v1/intel/selection/:symbol`, `/api/v1/intel/simulate`, `/api/v1/intel/market/:symbol`) are mounted behind `require_bearer_auth`. Python (`127.0.0.1:8100`) is never exposed publicly.

## 2. Compilation & Runtime Status

- **BLOCKED on Host:** `rustup`, `rustc`, and `cargo` remain `NOT_INSTALLED` on this Windows host, so `cargo check` / `cargo test` for `PythonIntelClient` and `/api/v1/intel/*` routes could not be executed.
