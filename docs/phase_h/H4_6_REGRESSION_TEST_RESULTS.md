# Phase H4.6 — Automated Regression Test Results (Objective H)

**Status:** `PASS`

| Suite | Directory | Command | Total | Passed | Failed | Skipped |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| Rust fmt | `D:\06_MetaRL\backend` | `cargo fmt --check` | — | `PASS` | `0` | `0` |
| Rust check | `D:\06_MetaRL\backend` | `cargo check` | — | `PASS` | `0` | `0` |
| Rust tests (`gateway_tests`, `h4_4_gateway_tests`, `h4_5_auth_and_frontend_tests`) | `D:\06_MetaRL\backend` | `cargo test` | `13` | `13` | `0` | `0` |
| Python Intelligence (`H3`, `H4.2`, `H4.3`, `H4.5`) | `D:\06_MetaRL` | `.\.venv311\Scripts\python.exe -m pytest intelligence_service/tests -v --tb=short` | `23` | `23` | `0` | `0` |
| Python Phase G Integration | `D:\06_MetaRL` | `.\.venv311\Scripts\python.exe -m pytest integration/tests/test_phase_g_integration.py -v --tb=short` | `16` | `16` | `0` | `0` |
| Tredye Noti core suite | `D:\tredye-noti-audit` | `npm test` | `49` | `49` | `0` | `0` |
| Tredye demo isolation | `D:\tredye-noti-audit` | `node --test test/demo-isolation.test.js` | `3` | `3` | `0` | `0` |
| **Total Automated Tests** | — | — | **`104`** | **`104`** | **`0`** | **`0`** |

*(Known `ws` npm advisory in `D:\tredye-noti-audit` remains pending explicit approval; no package or lockfile was modified during H4.6.)*
