# Phase H4.3 — Test & Regression Results

| Suite | Command | Result | Duration |
| :--- | :--- | :--- | :--- |
| **H4.3 Flow Engine & Adapters** | `pytest intelligence_service/tests/test_h4_3_flow_engine.py -v` | **6 passed, 0 failed** | `10.42s` |
| **H4.2 + H3 + Phase G Regression** | `pytest intelligence_service/tests/test_h4_2_universe_and_schema.py intelligence_service/tests/test_h3_intelligence_service.py integration/tests/test_phase_g_integration.py -q` | **30 passed, 0 failed** | `24.37s` |
| **Rust Gateway (`backend/`)** | `cargo test --quiet` | **11 passed, 0 failed** | `2.04s` |
| **Tredye Noti (`D:\tredye-noti-audit`)** | `npm test --silent` | **49 passed, 0 failed** | `1181.28ms` |
| **Tredye Demo Isolation** | `node --test test/demo-isolation.test.js` | **3 passed, 0 failed** | `385.35ms` |

## Failure & Edge Cases Verified

- Tredye sidecar offline / timeout / HTTP 500 / malformed JSON → `UNAVAILABLE` / `ERROR` without crashing.
- Missing flow metrics (`buyPct=None`, `cvd=None`, `imb=None`) → `UNAVAILABLE` (never `FLAT` or `BEAR`).
- Stale timestamps → `UNAVAILABLE` (`candidate=None`, no synthetic snapshot persisted).
- `AggressorTracker` sample count `< 20` → `INSUFFICIENT_SAMPLES`, `reliable=False`.
- SSE disconnect & malformed JSON → non-blocking, skipped safely; duplicate event IDs deduplicated.
- Unknown symbol outside NSE universe → rejected cleanly by `source_capabilities` persistence check.
