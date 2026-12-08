# STRATYN — H6.1 Integration Defect Fix Report
## H5-to-H6 Decision Parity and Execution Integrity

**Date:** 8 December 2026  
**Scope:** Targeted fix for H5-to-H6 decision parity (`POST /api/v1/paper/execute-decision` and `/intel/paper/execute-decision`).  
**Safety Invariant:** `PAPER_TRADING_ONLY = true` enforced across Rust, Python, and paper engine boundaries.

---

## 1. Root Cause Summary

During the 8 December 2026 NSE live-session validation:
- `POST /api/v1/orchestration/decide` generated a persisted `BUY` decision (`dec-15edddc36d7f4c8b`, `symbol="RELIANCE"`, `selected_strategy="TREDYE_UNTESTED"`, `source_attribution={"market_lab": 23, "ml_v2": 4, "quant": 4, "tredye_noti": 1}`, `sp05_risk_classification="LOW"`, `risk_approved=True`).
- `POST /api/v1/paper/execute-decision` independently regenerated a fresh decision inside `intelligence_service/routes/paper.py` by calling `container.engine.generate_candidates(..., include_market_lab=True)` without appending Tredye `flow_engine` candidates (`tredye_noti`) or consulting persisted H5 decisions, causing it to return `NO_TRADE`.

---

## 2. Implemented Changes

### 2.1 `integration/paper_trading/paper_engine.py`
- Updated `LivePaperTradingEngine.submit_from_decision(...)` to accept `max_decision_age_seconds: float | None = None`.
- Added **Gate 0 (Decision Freshness Gate)** right after idempotency lookup (`h5:{decision.decision_id}`) and `PROPOSED` order creation: if `max_decision_age_seconds` is set and `(now - decision.decision_timestamp_utc).total_seconds() > max_decision_age_seconds` (normalizing naive timestamps to UTC), the order transitions to `REJECTED` with `rejection_reason = "STALE_H5_DECISION"`.
- Preserved existing SP-05/allocation approval checks, market session checks, short-selling guard, canonical market quote freshness checks, cash sufficiency checks, and idempotency.

### 2.2 `intelligence_service/routes/paper.py`
- Updated `ExecuteDecisionRequest`:
  - `decision_id: str | None = Field(default=None, min_length=1)`
  - `symbol: str | None = Field(default=None, min_length=1)`
  - `max_decision_age_seconds: float = Field(default=300.0, gt=0.0)`
- Updated `paper_execute_decision(...)`:
  - Returns HTTP `400` if both `decision_id` and `symbol` are omitted.
  - **When `decision_id` is provided:**
    - Fetches persisted `OrchestrationDecision` via `container.db.get_orchestration_decision(payload.decision_id)` (returns HTTP `404` if not found).
    - Reconstructs `OrchestrationDecision.model_validate(raw_dec)` without regenerating candidates or re-running H5 strategy selection, preserving `decision_id`, `symbol`, `action`, `selected_strategy`, `contributing_strategies`, `strategy_weights`, `consensus`, `meta_policy`, `allocation`, `sp05_risk_classification`, `risk_approved`, `source_attribution`, and `inputs_hash`.
    - Validates symbol match if `payload.symbol` is also provided (returns HTTP `400` on mismatch).
    - Returns `{"paper_trading_only": True, "decision": ..., "order": None}` if `decision.action not in ("BUY", "SELL")`.
    - Submits executable decisions to `engine.submit_from_decision(..., max_decision_age_seconds=payload.max_decision_age_seconds)`.
  - **When `decision_id` is omitted (`symbol` provided):**
    - Delegates directly to the canonical H5 `decide_orchestration(OrchestrationDecideRequest(symbol=payload.symbol, include_market_lab=True, include_tredye=True, ...), container=container)` in `intelligence_service/routes/orchestration.py`, ensuring full H5 parity (including Tredye `flow_engine` candidates and persistence) and removing duplicated orchestration logic from `paper.py`.

### 2.3 `backend/src/routes/paper.rs`
- Updated `paper_execute_decision_handler`:
  - Accepts either `decision_id` or `symbol` (or both); returns `AppError::InvalidRequest("Missing decision_id or symbol")` only when both are missing/empty.
  - Validates and canonicalizes `symbol` via `validate_symbol` whenever `symbol` is present in the JSON payload.

---

## 3. Regression Tests Added (`intelligence_service/tests/test_h6_1_decision_parity.py`)

4 new regression tests were added and verified:
1. `test_h6_1_executes_persisted_h5_buy_even_if_regeneration_would_no_trade` — reproduces the exact live-session defect (`dec-15edddc36d7f4c8b`, `RELIANCE`, `BUY`, `TREDYE_UNTESTED`, `tredye_noti: 1`) and verifies execution succeeds as `BUY` (`FILLED`) with the original `decision_id` even when current candidate generation would return `NO_TRADE`, plus verifies idempotent re-execution.
2. `test_h6_1_missing_decision_id_and_validation_errors` — verifies HTTP `400` on empty payload, `404` on unknown `decision_id`, and `400` on symbol mismatch.
3. `test_h6_1_stale_decision_and_sp05_and_no_trade_gates` — verifies `STALE_H5_DECISION` rejection, `SP05_OR_ALLOCATION_NOT_APPROVED` rejection, and `order: None` for `NO_TRADE`.
4. `test_h6_1_symbol_only_delegates_to_canonical_h5_with_tredye` — verifies symbol-only requests delegate to `decide_orchestration` with `include_tredye=True` and persist the canonical H5 decision.

---

## 4. Verification Results

### 4.1 H6.1 Parity Suite
- Command: `.\.venv311\Scripts\python.exe -m pytest intelligence_service/tests/test_h6_1_decision_parity.py -v`
- Result: **4 passed, 0 failed** (1 warning).

### 4.2 Full Python Suite
- Command: `.\.venv311\Scripts\python.exe -m pytest intelligence_service/tests integration/tests/test_phase_g_integration.py -q`
- Result: **50 passed, 4 skipped, 2 failed** (expected DB-integration failures when TimescaleDB at `127.0.0.1:5434` is stopped: `test_h55_fastapi_orchestration_endpoints_and_persistence` and `test_h6_fastapi_paper_endpoints` failed with `psycopg.errors.ConnectionTimeout`). Zero regressions in any unit or non-DB integration test.

### 4.3 Rust Backend Suite
- Commands: `cargo fmt --check` and `cargo test --target-dir target_test` (fresh target directory used due to Windows file lock `os error 1224` on `backend/target`).
- Result:
  - `cargo fmt --check`: **passed** (exit code 0).
  - `gateway_tests`: **11 passed, 0 failed**.
  - `h4_4_gateway_tests`: **1 passed, 0 failed**.
  - `h4_5_auth_and_frontend_tests`: **1 passed, 0 failed**.

### 4.4 Protected Artifact SHA-256 Verification
All 4 protected artifacts remain unchanged:
- `Data/Raw/indian-market-historical-ohlcv.csv`: `868B36E45E2C620EF39E38501C735B37C2ED3826793B9475860C10C734FEDACC`
- `Data/meta_rl/hybrid_experience_eval30.parquet`: `11E980C890F027ADA0490A3139E1CE1B008A087D015FD8D67871053E25FCE7A1`
- `artifacts/ml/v2/datasets/v2_panel_master.parquet`: `F6B24351140EA0D79C107D6E727D2EAA5090E44991359E30CB9A97E01631BE87`
- `artifacts/meta_rl/checkpoints/abl_no_trade_disabled/seed_42/best_val_model.zip`: `9C1CB1576B4528342DDA67AB50FABE359C663F0D11149F8200A5C698B79A9C8`
