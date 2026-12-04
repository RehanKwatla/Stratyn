# Phase H4.6.1 — Final Acceptance Report

## A. Market Data Provenance

- `/api/v1/market/RELIANCE` (`7,734` bars, `1996-01-01` to `2026-10-23` IST, `2026-10-22T18:30:00Z`) is served by `ParquetHistoricalProvider` (`provider = "parquet_snapshot"`) from `artifacts/ml/v2/datasets/adjusted_ohlcv_stocks.parquet` and `benchmark_nifty50.parquet`.
- `market_lab` candidates (`23` strategies) are computed **in-process** by `SwingCandidateAdapter` on those Parquet DataFrames, independent of the optional external Market Lab HTTP server (`127.0.0.1:8810`).
- `ohlcv_daily` in TimescaleDB (`0` rows) is intentionally populated only by explicit ingestion jobs, not on `/intel/market/{symbol}` reads. See [H4_6_1_MARKET_DATA_PROVENANCE.md](file:///D:/06_MetaRL/docs/phase_h/H4_6_1_MARKET_DATA_PROVENANCE.md).

## B. Performance

- Controlled 50-sample warm benchmark (`3` warm-ups, `1` cold, `50` warm, zero concurrent load, `0.0%` error/timeout rate across `594` requests) reconciled all H4.4 vs H4.6 differences: `GET /candidates/RELIANCE` (`786.43 ms` p50) and `GET /flow/RELIANCE` (`4.69 ms` p50) are `IMPROVED`; all other endpoints are `STABLE`. See [H4_6_1_PERFORMANCE_RECONCILIATION.md](file:///D:/06_MetaRL/docs/phase_h/H4_6_1_PERFORMANCE_RECONCILIATION.md).

## C. Security

- Hardened `backend/src/middleware/auth.rs` so cookie-authenticated mutations (`POST`/`PUT`/`PATCH`/`DELETE`) with a **missing `Origin` header** are rejected with `401 Unauthorized`, while legitimate non-browser `Authorization: Bearer` clients without `Origin` remain functional and browser same-origin mutations continue working end-to-end. See [H4_6_1_CSRF_MISSING_ORIGIN_AUDIT.md](file:///D:/06_MetaRL/docs/phase_h/H4_6_1_CSRF_MISSING_ORIGIN_AUDIT.md).

## D. Regression & Protected Artifacts

- **Rust:** `13/13` passed (`cargo fmt --check`, `cargo build`, `cargo test`).
- **Python:** `39/39` passed (`intelligence_service/tests` + `integration/tests/test_phase_g_integration.py`).
- **Tredye:** `52/52` passed (`49` core + `3` demo isolation).
- **Protected SHA-256 Hashes:** All 4 exact matches before and after testing. See [H4_6_1_FINAL_REGRESSION.md](file:///D:/06_MetaRL/docs/phase_h/H4_6_1_FINAL_REGRESSION.md).

## E. Outstanding Issues

- None (`0` `FAIL`, `0` `PARTIAL`, `0` `BLOCKED`, `0` `INCONCLUSIVE`). *(The known `ws` npm advisory in `D:\tredye-noti-audit` remains pending explicit approval and was left untouched per scope.)*

## Final Verdict

**`PASS — H4.6.1 ACCEPTED`**
