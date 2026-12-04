# G5 — Market Data Integration

- **Implementation:** [market_data.py](file:///D:/06_MetaRL/integration/market_data.py)
  - **Three Decoupled Ports:** `HistoricalMarketDataPort` (`ParquetHistoricalProvider` for offline reproducibility when Market Lab is offline), `LiveMarketDataPort` (`MarketLabLiveQuoteProvider` tracking exchange, provider, and receive timestamps with TTL staleness), `ResearchAndStrategyPort`.
  - **Normalization:** `CanonicalSymbolMapper` (`RELIANCE` ↔ `RELIANCE.NS`) and `normalize_ist_to_utc` (`Asia/Kolkata` → `UTC`).
  - **Fail-Closed Validation:** `validate_ohlcv_frame()` rejects empty data, missing columns, invalid/duplicate timestamps, non-positive/non-finite prices, and `high < low` / bad OHLC with explicit `STALE_OR_MISSING_DATA`.
  - **Storage Protocols:** `TimescaleStorePort`, `PostgresLedgerPort`, `RedisCachePort`, `ParquetSnapshotPort`.
- **Status:** **PASS**
