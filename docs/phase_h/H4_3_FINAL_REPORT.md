# Phase H4.3 — Final Report

## 1. Overall Status

- **Verdict:** **PASS** — All 13 acceptance criteria met.

## 2. Architecture & Data Flow Summary

- **Four Adapters:** `TredyeDataAdapter`, `TredyeFlowContextAdapter`, `TredyeCandidateAdapter`, `TredyeEventAdapter` (`intelligence_service/flow_engine/`).
- **Central Engine:** `MarketFlowIntelligenceEngine` (`analyze_symbol`, `get_latest_snapshot`, `get_source_availability`) integrated into `ServiceContainer` (`intelligence_service/dependencies.py`, `main.py`).
- **Source Availability Separation:** `003_source_availability.sql` adds `source_capabilities` so primary price transport (`nse_universe_registry.feed_tier`) and per-capability availability (`PRICE`, `OHLCV`, `TICK`, `ORDER_FLOW`, `AGGRESSOR`, `CVD`, `ORDER_BLOCKS`, `MARKET_EVENTS`) are tracked independently.
- **Classification & Metrics:** Preserves `BULL`, `BEAR`, `FLAT`, `UNAVAILABLE` (aligned with Tredye `NEUTRAL_BANDS`: `pricePct=0.03`, `buyPct=1.0`, `imbPct=2.0`), keeps CVD & `AggressorTracker` (`min_samples_required=20`) distinct, and never coerces missing values to `0.0`.
- **Persistence:** Transactional parameterized inserts into `intraday_flow_snapshots`, `source_capabilities`, and `tredye_event_log` with `ON CONFLICT DO NOTHING` / idempotent upserts.

## 3. Verification & Protected Artifact Integrity

- **Tests:** `6` H4.3 + `30` H4.2/H3/Phase G + `11` Rust + `49` Tredye `npm test` + `3` Tredye demo-isolation = **99 passed, 0 failed**.
- **`PAPER_TRADING_ONLY`:** Enforced `True` in Python, Rust, and SQL.
- **Protected SHA-256 Hashes (Unchanged):**
  - `Data/Raw/indian-market-historical-ohlcv.csv`: `868B36E45E2C620EF39E38501C735B37C2ED3826793B9475860C10C734FEDACC`
  - `Data/meta_rl/hybrid_experience_eval30.parquet`: `11E980C890F027ADA0490A3139E1CE1B008A087D015FD8D67871053E25FCE7A1`
  - `artifacts/ml/v2/datasets/v2_panel_master.parquet`: `F6B24351140EA0D79C107D6E727D2EAA5090E44991359E30CB9A97E01631BE87`
  - `artifacts/meta_rl/checkpoints/abl_no_trade_disabled/seed_42/best_val_model.zip`: `9C1CB1576B4528342DDA67AB50FABE359C7663F0D11149F8200A5C698B79A9C8`

## 4. Known Limitations & Start/Verify Commands

- **Known Limitation:** Tredye's `ws@8.22.2` advisory (`GHSA-37g9-w4hg-h9qr`) remains un-upgraded pending explicit user approval.
- **Start & Verify Commands:**
  ```powershell
  docker compose --env-file .env -f infra/docker-compose.yml up -d
  D:\06_MetaRL\.venv311\Scripts\python.exe -m uvicorn intelligence_service.main:app --host 127.0.0.1 --port 8100
  D:\06_MetaRL\.venv311\Scripts\python.exe -m pytest intelligence_service/tests/test_h4_3_flow_engine.py -v
  ```
