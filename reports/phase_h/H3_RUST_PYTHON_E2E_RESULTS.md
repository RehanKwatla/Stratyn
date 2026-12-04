# Phase H3 — Rust ↔ Python E2E Results

## 1. Live Python Intelligence Service Verification (`http://127.0.0.1:8100`)

Started `uvicorn intelligence_service.main:app --host 127.0.0.1 --port 8100` against live `stratyn-timescaledb` (`127.0.0.1:5434`) and `stratyn-redis` (`127.0.0.1:6379`):

| Endpoint | Observed Live Result |
| :--- | :--- |
| `GET /health` (`x-request-id: e2e-check-1`) | `200 OK`, echoed `x-request-id: e2e-check-1`, `paper_trading_only: true`, `timescaledb: "healthy"`, `redis: "healthy"`, `market_lab: "unavailable"` |
| `GET /intel/candidates/RELIANCE?include_market_lab=true&persist=true` | `200 OK`, `count=31` (4 Quant + 4 ML V2 + 23 Market Lab), `persisted=True` |
| `GET /intel/risk/RELIANCE` | `200 OK`, `risk_classification=LOW`, `non_directional=True` |
| `POST /intel/selection/RELIANCE` | `200 OK`, `action=SELECT`, `reason_codes=SELECTED:SP-02:5d` |
| `GET /intel/market/RELIANCE` | `200 OK`, `status=OK`, `bars_count=7734` |

## 2. Live Rust Gateway (`127.0.0.1:8080`) → Python (`127.0.0.1:8100`) E2E Status

- **Implemented & Formatted:** `PythonIntelClient` (`backend/src/clients/python_intel.rs`) and protected routes (`/api/v1/intel/candidates/:symbol`, `/api/v1/intel/risk/:symbol`, `/api/v1/intel/selection/:symbol`, `/api/v1/intel/simulate`, `/api/v1/intel/market/:symbol` in `backend/src/routes/intel.rs`), plus `test_rust_to_python_intel_route_requires_auth_and_circuit_breaks` in `backend/tests/gateway_tests.rs`.
- **Live Rust Binary Execution & `cargo test`:** **BLOCKED** — `cargo check` / `cargo test` / `cargo run` cannot link binaries on this host until the Visual Studio C++ Build Tools (`link.exe` + Windows SDK) are installed.
