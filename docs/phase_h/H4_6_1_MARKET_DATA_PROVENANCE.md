# Phase H4.6.1 — Market Data & Candidate Provenance Audit (Objective A)

**Status:** `PASS`

## 1. Market Data Source (`/api/v1/market/RELIANCE` — 7,734 Bars)

- **Code Path:** `intelligence_service/routes/market.py` (`get_market_data`) -> `IntelligenceEngine.get_market_context` -> `get_symbol_and_bench_frames` -> `ParquetHistoricalProvider.get_ohlcv("RELIANCE")` (`integration/market_data.py`).
- **Exact Source Files (`intelligence_service/config.py`):**
  - `stock_parquet`: `D:\06_MetaRL\artifacts\ml\v2\datasets\adjusted_ohlcv_stocks.parquet`
  - `bench_parquet`: `D:\06_MetaRL\artifacts\ml\v2\datasets\benchmark_nifty50.parquet`
- **Provider & Counts:** `provider = "parquet_snapshot"`, `rows = 7734` for `RELIANCE`.
- **Timestamp Range & Freshness:** `min_date = 1996-01-01 00:00:00`, `max_date = 2026-10-23 00:00:00`, `exchange_event_time = 2026-10-22T18:30:00+00:00` (UTC). Status is `OK` (historical snapshot, cached in Redis via `container.storage.cache_market_context`).

## 2. Market Lab Candidate Provenance (`market_lab: unreachable` vs 23 `market_lab` Candidates)

- **Why `health` reports `market_lab: unreachable`:** `IntelligenceEngine.check_market_lab_health()` probes `http://127.0.0.1:8810/api/sm/live` (the optional external Market Lab HTTP server), which is offline.
- **How `market_lab` candidates were produced:** When `include_market_lab=true`, `IntelligenceEngine.generate_candidates()` calls `self.swing_adapter.generate(canon, sym_df, bench_df)` (`integration/market_lab_adapters.py`). `SwingCandidateAdapter` runs **locally in-process** inside Python using the 23 imported Market Lab swing strategies against the `ParquetHistoricalProvider` DataFrames (`sym_df`, `bench_df`).
- **Provenance & Attribution:** These candidates are **freshly computed in-process** from the historical Parquet snapshot (`source_type = "market_lab"`, `data_timestamp = 2026-10-22T18:30:00Z`) and are NOT fetched from the offline `127.0.0.1:8810` HTTP server. Meanwhile, HTTP-dependent Market Lab features (`research_context` via `/api/research` and `live_quote_provider` via `/api/sm/quote`) gracefully degrade to `unavailable` / `None`.

## 3. TimescaleDB `ohlcv_daily` Persistence Explanation (0 Rows)

- `ohlcv_daily` in TimescaleDB (`0` rows) is populated only by explicit ingestion calls to `DatabaseClient.insert_ohlcv_daily(...)` (`intelligence_service/clients/database.py`).
- By design, `/intel/market/{symbol}` reads historical daily bars directly from `adjusted_ohlcv_stocks.parquet` (`parquet_snapshot`) and caches the resulting market context in Redis rather than bulk-ingesting the Parquet archive into `ohlcv_daily` on read.
- **Conclusion:** Observed behavior is **expected** by the architecture; no data fabrication or broken ingestion exists.
