# Phase H4.4 — Test & Live E2E Latency Results

## 1. Automated Test Suites

| Suite | Command | Result | Duration |
| :--- | :--- | :--- | :--- |
| Rust `gateway_tests.rs` | `cargo test` | **11 passed, 0 failed** | `2.06s` |
| Rust `h4_4_gateway_tests.rs` | `cargo test` | **1 passed, 0 failed** | `0.02s` |
| Python (H4.3 + H4.2 + H3 + Phase G) | `pytest ... -q` | **36 passed, 0 failed** | `36.21s` |
| Tredye Noti (`D:\tredye-noti-audit`) | `npm test` + `demo-isolation.test.js` | **49 + 3 passed, 0 failed** | `1.61s` |

## 2. Live 3-Tier E2E Latency (`8080 -> 8100 -> 4600`)

Measured with `httpx.Client` against live `stratyn_backend.exe` (`8080`), `uvicorn` (`8100`), `tredye-noti --demo` (`4600`), `stratyn-timescaledb` (`5434`), and `stratyn-redis` (`6379`):

| Endpoint | HTTP | Measured Latency |
| :--- | :---: | :---: |
| `GET /api/v1/health` | `200` | `276.9 ms` |
| `GET /api/v1/status` | `200` | `1589.6 ms` |
| `GET /api/v1/flow/RELIANCE` | `200` | `13.2 ms` |
| `GET /api/v1/flow/RELIANCE/history?limit=10` | `200` | `16.9 ms` |
| `GET /api/v1/sources/RELIANCE` | `200` | `18.6 ms` |
| `GET /api/v1/candidates/RELIANCE` | `200` | `1637.8 ms` |
| `GET /api/v1/risk/RELIANCE` | `200` | `245.5 ms` |
| `GET /api/v1/market/RELIANCE` | `200` | `2253.1 ms` |
| `SSE /api/v1/events/stream` | `200` | `6.8 ms` |
