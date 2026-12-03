# STRATYN ML V2 — Phase 5.1 Financial Data Reconstruction & Integrity Report

**Generated (UTC):** 2026-12-02T20:50:33.691346+00:00  
**Raw Dataset:** `Data/Raw/indian-market-historical-ohlcv.csv` (`941,721,054` bytes, SHA-256 `868b36e45e2c620ef39e38501c735b37c2ed3826793b9475860c10c734fedacc`)  
**Gate 5.1 Status:** **PASS**

---

## 1. Raw Dataset Inventory & Asset Breakdown

- **Total Rows:** 7,967,459
- **Columns:** `asset_type, date, open, high, low, close, adj_close, volume, dividends, stock_splits, symbol`
- **Duplicate `(asset_type, symbol, date)` Rows:** 0
- **Null `close` / `adj_close` Rows:** 38,549 / 38,549

| Asset Type | Rows | Unique Symbols | Date Range | Null Close |
|---|---:|---:|---|---:|
| `commodities` | 49,134 | 8 | 1997-10-29 to 2026-10-25 | 0 |
| `etfs` | 52,359 | 17 | 2009-01-02 to 2026-10-23 | 293 |
| `forex` | 46,891 | 8 | 2003-12-01 to 2026-10-23 | 244 |
| `indices` | 71,320 | 17 | 1997-07-01 to 2026-10-23 | 22 |
| `stocks` | 7,747,755 | 2,654 | 1991-01-02 to 2026-10-23 | 37,990 |

---

## 2. Integrity Audit Findings

| Check | Raw Count | Disposition |
|---|---:|---|
| Non-positive prices (`<= 0`) | 2,399 | Dropped before modeling |
| `high < low` | 1 | Dropped |
| OHLC envelope violation (`high < max(O,C)` or `low > min(O,C)`) | 107 | Severe (>1%) dropped (35); minor rounding clamped (22) |
| Zero-volume rows | 419,140 | Retained and flagged (`is_zero_volume`) |
| Flat OHLC (`O=H=L=C`) with zero volume | 347,191 | Retained and flagged (`is_flat_zero_vol`) |
| `close != adj_close` rows | 5,337,208 | Adjusted via $A_t = \text{adj\_close}_t / \text{close}_t$ |

---

## 3. Corporate-Action Validation

- **Stock Splits (1,580 events):** Verified that raw `open/high/low/close/volume` are already backward split-adjusted (`unadjusted_split_suspects_count = 6`).
- **Dividends (24,029 events):** Verified that `adj_close` reflects backward dividend adjustment (median diff vs `(close_t + div_t)/close_{t-1} - 1`: `0.000106`).
- **Adjustment Convention:** $A_t = \text{adj\_close}_t / \text{close}_t$, applied to `open/high/low` while preserving raw columns and keeping split-adjusted `volume` unscaled by dividends (avoiding double adjustment).
- **SP-01 `data_prepared/` Verification:** All 12 bluechip CSVs in `trained_agents/01_momentum/data_prepared/` match `adj_close` (`max_abs_diff < 1e-3`).

---

## 4. Clean Output Datasets & Universes

- **Adjusted Stock Panel:** `artifacts\ml\v2\datasets\adjusted_ohlcv_stocks.parquet` — `7,512,813` rows, `1,895` symbols (`1991-01-02` to `2026-10-23`), SHA-256 `f962881ddec5960674e792121f1b487d5f4a6703d7d5578423c9b158685d19a3`.
- **Benchmark (`NIFTY 50`):** `artifacts/ml/v2/datasets/benchmark_nifty50.parquet` — `4,684` bars (`2007-09-17` to `2026-10-23`), SHA-256 `0523b5ffb3aafe21b35abe4cfe2fa533c3f495aeeb6eca76482f59000e465787`.
- **Universe Breakdown:** `900` liquid NSE/BSE training symbols (excluding V1 `unseen_100` holdout cohort of `100` symbols), plus `bluechips_12`, `top20_bluechips`, `phase27_stocks_6`, and `stratified_eval_30`.
- **Survivorship Note:** `0` eligible symbols stopped trading before `2026-01-01`; all `1895` eligible symbols are preserved in the master adjusted dataset.
