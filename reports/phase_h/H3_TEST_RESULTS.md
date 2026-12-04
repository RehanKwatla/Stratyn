# Phase H3 — Test Results & Performance Measurements

## 1. Executed Python Suites (`D:\06_MetaRL\.venv311\Scripts\python.exe`)

| Suite | Command | Result | Duration |
| :--- | :--- | :--- | :--- |
| H3 Intelligence Service & Live DB/Redis | `pytest intelligence_service/tests/test_h3_intelligence_service.py -v --durations=10` | **8 passed, 0 failed** | `29.74s` |
| Phase G Integration & Contract Parity | `pytest integration/tests/test_phase_g_integration.py -q` | **16 passed, 0 failed** | `9.98s` |

### H3 Test Coverage Breakdown

- `test_01_02_service_starts_and_health_works` (`3.48s`): FastAPI startup, `GET /health`, `x-request-id` echo, `PAPER_TRADING_ONLY=true`.
- `test_03_04_candidate_signal_parity_and_none_preservation` (`0.01s`): `CandidateSignal` `1.0.0` JSON round-trip & `None` preservation.
- `test_05_06_07_08_quant_ml_sp05_and_23_market_lab_endpoints` (`5.17s`): `QP-01..QP-04`, `SP-01..SP-04`, non-directional `SP-05`, and all 23 Market Lab swing strategies (`UNVALUATED`, `None` preserved).
- `test_09_10_11_20_market_endpoint_causal_smart_money_sector_and_fault_isolation` (`2.03s`): `SectorMapAdapter`, causal `SmartMoneyContextAdapter` (`confirmed_at <= as_of`), `ResearchContextAdapter` fault isolation when Market Lab is offline.
- `test_12_13_selection_eligibility_horizon_and_no_trade` (`6.70s`): `ELIGIBLE`-only filtering, compatible horizon grouping, stale-data `NO_TRADE`.
- `test_14_15_16_simulation_bridge_rejection_immutability_and_paper_only` (`0.09s`): `RiskExecutionBridge` execution, rejected candidate `PortfolioState` immutability, `PAPER_TRADING_ONLY=false` startup rejection.
- `test_18_19_redis_ttl_and_db_unavailability_handling` (`4.29s`): Redis TTL verification, Redis outage resilience, DB outage resilience.
- `test_17_18_live_timescaledb_and_redis_persistence` (`0.93s`): Live Docker TimescaleDB (`5434`) candidate persistence + duplicate idempotency, live Docker Redis (`6379`) cache write/read.

## 2. Blocked Checks

- **Rust `cargo test` (`backend/tests/gateway_tests.rs`):** **BLOCKED** — `rustup`, `rustc`, and `cargo` are not installed on the host.
