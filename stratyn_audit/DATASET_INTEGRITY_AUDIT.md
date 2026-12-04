# STRATYN — DATASET INTEGRITY AUDIT

## 1. Raw Dataset (`Data/Raw/indian-market-historical-ohlcv.csv`)
- **Expected (per `data_provenance.json` & `frozen_configs.json`):** `source_sha256 = 868b36e45e2c620ef39e38501c735b37c2ed3826793b9475860c10c734fedacc` (~7.97M rows, ~2,704 symbols, 1991–Oct 2026).
- **Actual State on Disk (`FAIL`, Critical):** File exists (`941,721,054` bytes), **but is corrupted / filled with `0xFF` bytes** (verified at byte 0–4096 and midpoint 4096 bytes). Directly causes `UnicodeDecodeError` in `quant_layer`'s `test_real_dataset_hash_loading_and_strategy_signal`.

## 2. Derived ML V2 Datasets (`artifacts/ml/v2/datasets/`)
- `adjusted_ohlcv_stocks.parquet` and `v2_panel_master.parquet`: **Absent from disk** (excluded by `.gitignore`).
- `benchmark_nifty50.parquet` (`333,597` bytes) and `v2_panel_metadata.json` (`384` bytes): Present.

## 3. Meta-RL Experience Dataset (`Data/meta_rl/hybrid_experience_eval30.parquet`)
- **Status (`PASS` on presence/hash, `UNVERIFIED` on row-level schema):** Pulled in commit `b421662` (`64,375,986` bytes). SHA-256 = `11e980c890f027ada0490a3139e1ce1b008a087d015fd8d67871053e25fce7a1`, **matching** `artifacts/meta_rl/datasets/experience_manifest.json`. *(Row-level inspection blocked in current Python 3.14 environment due to missing `pyarrow`/`fastparquet`.)*
- **Documented Splits (`experience_manifest.json`):** `train` (`2018-02-15..2022-12-30`, 36,150 rows), `val` (`2023-01-16..2024-09-30`, 12,570 rows), `test` (`2024-10-15..2025-10-06`, 7,290 rows), `final_holdout` (`2025-10-21..2026-10-23`, 7,310 rows, **previously exposed**), `excluded_embargo` (1,800 rows). Total: `65,120` rows across `30` symbols.

## 4. Survivorship Bias & Leakage
- **Look-Ahead Survivorship Bias in `eval_30` (`FAIL`, High):** `trained_agents_v2/common/data_audit.py:337-342` constructs `stratified_eval_30` by requiring `first_date <= 2018-01-01` and `last_date >= 2026-10-20` (`zero_vol_pct < 0.05`). All Meta-RL training, validation, and test evaluations are conditioned on 8-year survivors.
- **Chronological Splits & Purge/Embargo (`PASS`):** `splits.py` enforces `21`-bar purge and `10`-day embargoes with per-symbol isolation.
- **Previously Exposed Window (`PASS` on disclosure):** `2025-10-21..2026-10-23` is explicitly labeled `final_holdout_previously_exposed_quant_window` in `chronological_split_manifest.json` and `final_test_evaluation.json`.
