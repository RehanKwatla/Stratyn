# PHASE A, STEP 2 — RAW OHLCV DATASET RECOVERY REPORT

**Date:** 2026-12-04  
**Workspace:** `D:\06_MetaRL`  
**Status:** **COMPLETE — VERIFIED & TESTED**

---

## 1. Source Repository & Commit
- **Repository:** `https://github.com/RehanKwatla/Stratyn-datasets.git`
- **Branch:** `main`
- **Commit:** `8f4d4150455fd9b8facd835607df2b4160b1e815` (`2026-10-27 00:50:52 +0530`, `"Initial commit: Indian market historical OHLCV dataset and parquet files"`)
- **Dataset Path in Repo:** `indian-market-historical-ohlcv.csv`

## 2. Git LFS Object Identifier
- **Pointer (`HEAD:indian-market-historical-ohlcv.csv`):**
  - `oid sha256:868b36e45e2c620ef39e38501c735b37c2ed3826793b9475860c10c734fedacc`
  - `size 941721054`
- **Transfer Method:** Sparse staging clone at `D:\stratyn-datasets-staging` + authenticated Git LFS Batch API + 32-worker resumable HTTP `Range` download (`2.82 MiB/s` avg) with full TLS verification into `D:\stratyn-datasets-staging\staged_ohlcv.csv`.

## 3. Downloaded File Size
- **Staging File (`D:\stratyn-datasets-staging\staged_ohlcv.csv`):** `941,721,054` bytes
- **Header Verified:** `asset_type,date,open,high,low,close,adj_close,volume,dividends,stock_splits,symbol` (not an LFS pointer)

## 4. Downloaded File SHA-256
- `868B36E45E2C620EF39E38501C735B37C2ED3826793B9475860C10C734FEDACC`

## 5. Expected vs. Actual Comparison

| Check | Expected | Actual (Staging & Final) | Match? |
|---|---|---|---:|
| **Byte Size** | `941,721,054` | `941,721,054` | **YES** |
| **SHA-256** | `868B36E45E2C620EF39E38501C735B37C2ED3826793B9475860C10C734FEDACC` | `868B36E45E2C620EF39E38501C735B37C2ED3826793B9475860C10C734FEDACC` | **YES** |

## 6. Original Corrupted File Backup
- **Backup Path:** `D:\06_MetaRL\Data\Raw\indian-market-historical-ohlcv.corrupted-backup-20261204-143229.csv`
- **Size:** `941,721,054` bytes
- **SHA-256:** `BAB05DC2F94E67EEDF97B6EC9F618D98053BADF7B523CDCCB6C6DDE7C154901D` (matches corrupted original before replacement; preserved untouched)

## 7. Final Restored File
- **Path:** `D:\06_MetaRL\Data\Raw\indian-market-historical-ohlcv.csv`
- **Size:** `941,721,054` bytes
- **SHA-256:** `868B36E45E2C620EF39E38501C735B37C2ED3826793B9475860C10C734FEDACC` (verified after temp copy and after atomic `Move-Item -Force`)

## 8. Dataset Loading Test Command & Result
- **Exact Command (CWD `D:\06_MetaRL`, Python `3.14.2`):**
  ```powershell
  $env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
  $env:PYTHONPATH = "D:\06_MetaRL\quant_layer"
  python -m pytest -p no:cacheprovider -v quant_layer/models/quant_engine/tests/test_historical_integration.py -k test_real_dataset_hash_loading_and_strategy_signal
  ```
- **Exit Code:** `0`
- **Result:** **`1 passed, 2 deselected in 15.39s`** (`PASSED [100%]`)
- **Dataset Loaded:** `Data/Raw/indian-market-historical-ohlcv.csv` (`HDFCBANK` & `INFY`, `2020-01-01..2024-12-31`, `has_adjusted_close=True`, `MomentumQuantStrategy` signal `valid=True`).

## 9. Remaining Warnings & Out-of-Scope Items
- `meta_rl/data/` remains missing from the repository (not restored in this step).
- Processed Parquet datasets (`adjusted_ohlcv_stocks.parquet`, `v2_panel_master.parquet`) were not rebuilt in this step.
- `.gitignore`, `pyarrow`, model checkpoints, and configurations were left untouched per stop conditions.
