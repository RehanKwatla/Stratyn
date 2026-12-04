# Phase H4.6.1 — Final Regression & Artifact Verification (Objective D)

**Status:** `PASS`

## 1. Automated Regression Suites (Post-Fix)

| Suite | Directory | Command | Total | Passed | Failed | Skipped |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| Rust fmt / check / test | `D:\06_MetaRL\backend` | `cargo fmt --check && cargo build && cargo test` | `13` | `13` | `0` | `0` |
| Python Intelligence + Phase G | `D:\06_MetaRL` | `.\.venv311\Scripts\python.exe -m pytest intelligence_service/tests integration/tests/test_phase_g_integration.py -v --tb=short` | `39` | `39` | `0` | `0` |
| Tredye Noti core + demo isolation | `D:\tredye-noti-audit` | `npm test && node --test test/demo-isolation.test.js` | `52` | `52` | `0` | `0` |
| **Total** | — | — | **`104`** | **`104`** | **`0`** | **`0`** |

## 2. Protected Artifact SHA-256 Verification (Post-H4.6.1)

| Protected Artifact | Expected Baseline SHA-256 | Actual Post-Test SHA-256 | Match |
| :--- | :--- | :--- | :---: |
| `Data/Raw/indian-market-historical-ohlcv.csv` | `868B36E45E2C620EF39E38501C735B37C2ED3826793B9475860C10C734FEDACC` | `868B36E45E2C620EF39E38501C735B37C2ED3826793B9475860C10C734FEDACC` | `Exact` |
| `Data/meta_rl/hybrid_experience_eval30.parquet` | `11E980C890F027ADA0490A3139E1CE1B008A087D015FD8D67871053E25FCE7A1` | `11E980C890F027ADA0490A3139E1CE1B008A087D015FD8D67871053E25FCE7A1` | `Exact` |
| `artifacts/ml/v2/datasets/v2_panel_master.parquet` | `F6B24351140EA0D79C107D6E727D2EAA5090E44991359E30CB9A97E01631BE87` | `F6B24351140EA0D79C107D6E727D2EAA5090E44991359E30CB9A97E01631BE87` | `Exact` |
| `artifacts/meta_rl/checkpoints/abl_no_trade_disabled/seed_42/best_val_model.zip` | `9C1CB1576B4528342DDA67AB50FABE359C7663F0D11149F8200A5C698B79A9C8` | `9C1CB1576B4528342DDA67AB50FABE359C7663F0D11149F8200A5C698B79A9C8` | `Exact` |
