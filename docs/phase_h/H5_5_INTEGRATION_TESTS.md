# Phase H5.5 — Integration & E2E Test Results

**Status:** `PASS`

- **Python Unit/FastAPI (`test_h5_5_decision_engine.py`):** `2 passed, 0 failed` (`14.72s`)
  - Verified SP-05 `LOW` -> `BUY` approved & paper-executed (`paper_trading_only: True`), SP-05 `HIGH` -> `NO_TRADE` (`SP05_HIGH_RISK_GATE`), and `SELL` exit allowed under SP-05 `HIGH`.
  - Verified FastAPI `/intel/orchestration/status`, `/portfolio`, `/decide`, and `/decisions/{id}` with live TimescaleDB persistence.
- **Live 3-Tier E2E (`Rust 8080 -> Python 8100 -> Tredye 4600 / TimescaleDB 5434`):**
  - Unauthenticated `/api/v1/orchestration/status` -> `401 Unauthorized`.
  - `POST /api/v1/orchestration/decide` for `RELIANCE`: `200 OK`, `action: "BUY"`, `paper_trading_only: true`, `source_attribution: {"market_lab": 23, "ml_v2": 4, "quant": 4, "tredye_noti": 1}`, `sp05_risk_classification: "LOW"`, `risk_approved: true`, `executed: true`, `execution_status: "FILLED_BUY"`, `persisted: true`.
  - `GET /api/v1/orchestration/decisions/{id}` -> `200 OK`, `fetched_match: true`.
  - **Latency (1 cold + 10 warm samples):** Cold `2007.9 ms`, Warm p50 `1160.97 ms`, Warm p95 `1371.44 ms`.
