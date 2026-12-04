# PHASE A — STRATYN DATASET SOURCE & INTEGRITY AUDIT

**Date:** 2026-12-04  
**Workspace:** `D:\06_MetaRL`  
**Source Repository:** `https://github.com/RehanKwatla/Stratyn-datasets`  
**Mode:** Read-Only Discovery & Integrity Audit (no files restored, modified, or overwritten).

---

## Section 1 — Dataset Repository Inventory

- **Accessibility:** Accessible via authenticated Git (`git ls-remote` and blobless `git clone --filter=blob:none` succeeded; unauthenticated GitHub REST API returned HTTP 404, indicating a **private** repository).
- **Branch & Commit:** `main` at `8f4d4150455fd9b8facd835607df2b4160b1e815` (`2026-10-27 00:50:52 +0530`, `"Initial commit: Indian market historical OHLCV dataset and parquet files"`).
- **Git LFS:** Enabled via `.gitattributes` (`*.csv filter=lfs diff=lfs merge=lfs -text`).

| Path in `Stratyn-datasets` | Type / Format | Count / Size | Details |
|---|---|---|---|
| `indian-market-historical-ohlcv.csv` | **Git LFS CSV** | `941,721,054` bytes (1 file) | LFS pointer `oid sha256:868b36e45e2c620ef39e38501c735b37c2ed3826793b9475860c10c734fedacc`. |
| `indian-market-historical-ohlcv/stocks/` | Parquet | `2,654` files (`294,968,257` B) | Individual NSE/BSE equity daily OHLCV files. |
| `indian-market-historical-ohlcv/indices/` | Parquet | `17` files (`3,212,817` B) | Market indices. |
| `indian-market-historical-ohlcv/etfs/` | Parquet | `17` files (`2,099,090` B) | ETFs. |
| `indian-market-historical-ohlcv/commodities/` | Parquet | `8` files (`1,840,475` B) | Commodity futures. |
| `indian-market-historical-ohlcv/forex/` | Parquet | `8` files (`1,896,413` B) | Currency pairs. |
| `indian-market-historical-ohlcv/metadata/`, `logs/`, `sync_status.json`, `README.md` | Metadata / JSON / MD | `sync_status.json` (`2026-10-26T06:26:33Z`) | Source attribution: `vishnun0027/indian-market-historical-ohlcv` (Yahoo Finance via `yfinance`), **MIT License**. |

---

## Section 2 — STRATYN Data Inventory

| Location | Status | Observed Contents & Integrity |
|---|---|---|
| `Data/Raw/indian-market-historical-ohlcv.csv` | **CORRUPTED (`FAIL`)** | Present (`941,721,054` bytes), **filled with `0xFF` bytes** (verified at bytes `0..4095` and midpoint `4096` bytes). Causes `UnicodeDecodeError` in `quant_layer` tests. |
| `Data/Processed/` | **MISSING** | Directory does not exist. |
| `Data/meta_rl/` | **PRESENT (`PASS` hash)** | `12` files including `hybrid_experience_eval30.parquet` (`64,375,986` B, SHA-256 `11e980c890f027ada0490a3139e1ce1b008a087d015fd8d67871053e25fce7a1` matching `experience_manifest.json`), `_oof_cache_qp_all.parquet`, and `_oof_cache_sp_01..05`. *(Row-level Parquet schema unverified in Python 3.14 due to missing `pyarrow`/`fastparquet`.)* |
| `meta_rl/data/` | **MISSING (`FAIL`)** | Directory does not exist (excluded by `.gitignore` `data/`). Has **not** been restored in recent commits. |
| `artifacts/ml/v2/datasets/` | **PARTIAL** | `benchmark_nifty50.parquet` (`333,597` B) and `v2_panel_metadata.json` (`384` B) present; `adjusted_ohlcv_stocks.parquet` and `v2_panel_master.parquet` missing. |

---

## Section 3 — Dataset Comparison Against STRATYN Requirements

Per `indian-market-historical-ohlcv/README.md` and `artifacts/ml/v2/data_audit/data_provenance.json`:
- **Schema Match:** `date`, `open`, `high`, `low`, `close`, `adj_close`, `volume`, `dividends`, `stock_splits`, `symbol` (+ `asset_type` in the combined CSV expected by `data_audit.py`).
- **Adjusted vs Unadjusted:** `close` and `adj_close` are distinct (`AdjOHLC_t = RawOHLC_t * (adj_close_t / close_t)` in `data_audit.py`).
- **Use-Case Support:**
  1. **4 Quant Specialists (`QP-01..04`):** Supported once `Data/Raw/indian-market-historical-ohlcv.csv` is restored (daily OHLCV + `adj_close`).
  2. **4 Directional ML Specialists (`SP-01..04`) & SP-05 Risk:** Supported for rebuilding `adjusted_ohlcv_stocks.parquet` / `v2_panel_master.parquet` via `data_audit.py` + `dataset_builder.py`.
  3. **Historical Backtesting:** Supported (with known `eval_30` survivorship-bias caveat in `data_audit.py`).
  4. **Hybrid PPO Experience Generation:** **Blocked** on `meta_rl/data/` code restoration, even after raw CSV recovery.
  5. **Future Market Lab Integration:** The `2,704` per-symbol Parquet files (`stocks/`, `indices/`, `etfs/`, `commodities/`, `forex/`) align cleanly with STRATYN's target **Parquet** historical research store.

---

## Section 4 — Recovery Candidates (Ranked)

1. **Rank 1 — `indian-market-historical-ohlcv.csv` (Git LFS in `Stratyn-datasets`):**
   - **Evidence:** Exact LFS `oid sha256:868b36e45e2c620ef39e38501c735b37c2ed3826793b9475860c10c734fedacc` and exact size `941,721,054` bytes matching `data_provenance.json` (`source_sha256`) and `frozen_configs.json` (`dataset_sha256`).
   - **Suitability:** **100% authentic drop-in replacement** for the corrupted `Data/Raw/indian-market-historical-ohlcv.csv`.
2. **Rank 2 — `indian-market-historical-ohlcv/` (`2,704` Parquet files in `Stratyn-datasets`):**
   - **Evidence:** `289.9 MB` (`304,017,052` B), MIT-licensed Yahoo Finance dataset (`2026-10-26`).
   - **Suitability:** Valuable for Market Lab + STRATYN Parquet lake integration, but requires schema/column normalization (`asset_type` addition) if used to reconstruct the combined CSV.

---

## Section 5 — Integrity Verification

- **Expected Raw CSV SHA-256 (`data_provenance.json` & `frozen_configs.json`):** `868b36e45e2c620ef39e38501c735b37c2ed3826793b9475860c10c734fedacc`
- **Candidate LFS Pointer SHA-256 (`Stratyn-datasets`):** `868b36e45e2c620ef39e38501c735b37c2ed3826793b9475860c10c734fedacc` (**EXACT MATCH**; actual CSV bytes not yet downloaded in this read-only step).
- **Existing `Data/meta_rl/hybrid_experience_eval30.parquet` SHA-256:** `11e980c890f027ada0490a3139e1ce1b008a087d015fd8d67871053e25fce7a1` (**EXACT MATCH** to `experience_manifest.json`).
- **Existing `Data/Raw/indian-market-historical-ohlcv.csv`:** Corrupted (`0xFF`-filled; SHA-256 invalid).

---

## Section 6 — Risks and Limitations

1. **Network / LFS Transfer Size:** Fetching the LFS CSV requires downloading `941.7 MB` (`~900 MiB`). Earlier blobless clone hit transient `RPC failed` / `curl 56` resets on the connection.
2. **Still-Missing Code (`meta_rl/data/`):** Restoring `Data/Raw/` does **not** restore `meta_rl/data/` (`oof_experience_generator.py`, `dataset_validator.py`), which is still missing from `Meta-RL-Model-Stratyn`.
3. **Missing `pyarrow` in Host Python 3.14:** Needed to inspect or rebuild `.parquet` files (`adjusted_ohlcv_stocks.parquet`, `v2_panel_master.parquet`, `hybrid_experience_eval30.parquet`).
4. **Source Attribution:** `yfinance` / Yahoo Finance data carries standard Yahoo terms-of-service considerations for commercial/live redistribution (MIT applies to the dataset packaging).

---

## Section 7 — Recommended Recovery Plan

1. Fetch **only** the Git LFS object `indian-market-historical-ohlcv.csv` (`oid sha256:868b36e4...`, `941,721,054` B) from `https://github.com/RehanKwatla/Stratyn-datasets.git` into a staging location (preserving the existing corrupted file's metadata/backup if desired).
2. Verify the downloaded file's SHA-256 equals `868b36e45e2c620ef39e38501c735b37c2ed3826793b9475860c10c734fedacc` and size equals `941,721,054` bytes.
3. Place it at `D:\06_MetaRL\Data\Raw\indian-market-historical-ohlcv.csv`.
4. Run `quant_layer`'s `test_real_dataset_hash_loading_and_strategy_signal` (read-only) to confirm CSV loading and hash verification pass.
5. Separately, restore `meta_rl/data/` and fix `.gitignore` (`data/` -> `/Data/` & `/data/`) in `Meta-RL-Model-Stratyn`.

---

## Section 8 — Approval Required

Explicit user approval is required before executing any of the following:
1. Downloading the `941.7 MB` Git LFS object `indian-market-historical-ohlcv.csv` from `Stratyn-datasets`.
2. Replacing the corrupted `D:\06_MetaRL\Data\Raw\indian-market-historical-ohlcv.csv` (and optionally removing the temporary `D:\stratyn-datasets-inspect` metadata directory).
3. Installing `pyarrow` / recreating a clean Python virtual environment to inspect/rebuild `adjusted_ohlcv_stocks.parquet` and `v2_panel_master.parquet`.
4. Restoring `meta_rl/data/` and updating `.gitignore`.
