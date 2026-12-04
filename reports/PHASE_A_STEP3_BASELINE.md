# PHASE A, STEP 3 — BASELINE INVENTORY

**Timestamp:** 2026-12-04T14:36+05:30  
**Workspace:** `D:\06_MetaRL`  
**Git Branch & Commit:** `main` @ `b4216627020fad6aa903fa57eb291a54f9475475` (`2026-12-04 11:12:52 +0530`)  
**Quant Submodule:** `quant_layer/` @ `7a8dc671fe5b9c53157371fd2fd861ab346c0678` (clean)  
**Host Python:** `C:\Program Files\Python314\python.exe` (`Python 3.14.2`); Python 3.11 available at `C:\Users\Rehan\AppData\Roaming\uv\python\cpython-3.11.15-windows-x86_64-none\python.exe` (`3.11.15`).

## 1. Untracked User / Audit Files (Preserved)
- `reports/PHASE_A_DATASET_SOURCE_AUDIT.md`
- `reports/PHASE_A_RAW_DATA_RECOVERY.md`
- `reports/STRATYN_MASTER_AUDIT.md`
- `stratyn_audit/` (12 audit documents)

## 2. Directory & Ignore Status
- `.gitignore`: Contains `Data/`, `data/`, `**/Data/`. `git check-ignore -v meta_rl/data/` matches `.gitignore:4:**/Data/	meta_rl/data/`.
- `meta_rl/data/`: **Missing** (never committed in `git log --all` or `origin/main`).
- `Data/Raw/`: `indian-market-historical-ohlcv.csv` (`941,721,054` B) + `indian-market-historical-ohlcv.corrupted-backup-20261204-143229.csv` (`941,721,054` B).
- `Data/Processed/`: Does not exist.
- `Data/meta_rl/`: `hybrid_experience_eval30.parquet` (`64,375,986` B) + `_oof_cache_qp_all.parquet` + `_oof_cache_sp_01..05.{parquet,json}`.
- `artifacts/ml/v2/datasets/`: `benchmark_nifty50.parquet` (`333,597` B) + `v2_panel_metadata.json` (`384` B). `adjusted_ohlcv_stocks.parquet` & `v2_panel_master.parquet` **missing**.
- `.venv/`: Committed in Git, host-locked to `C:\Users\ssama\AppData\Local\Programs\Python\Python311\python.exe`.

## 3. Baseline SHA-256 Hashes (Recorded Before Any Changes)

| Artifact | SHA-256 |
|---|---|
| `meta_rl/models/final/ppo_selector_hybrid_final.zip` | `C98F83B54AE820AD46D6A167C3A9E41D1CC9EE011C3A838E7CB503B318CF2141` |
| `meta_rl/models/final/ppo_selector_ml_only_diagnostic.zip` | `D5B44A5B6F65691CD99B01B1F9C9A21EFC3B81EC9B48B8B8C44A939B99F276F8` |
| `meta_rl/models/final/frozen_selector_config.json` | `B8CA2824ADF87E53D28CDAB2D852CF671AB53474031D234F0D66DA959999045C` |
| `meta_rl/models/final/context_scaler.json` | `DAF825C4B36F2E908FAFCB29A0ADE73C28265B0C633A5BD0EF414E48D8A5EC29` |
| `Data/Raw/indian-market-historical-ohlcv.csv` | `868B36E45E2C620EF39E38501C735B37C2ED3826793B9475860C10C734FEDACC` |
| `Data/Raw/indian-market-historical-ohlcv.corrupted-backup-20261204-143229.csv` | `BAB05DC2F94E67EEDF97B6EC9F618D98053BADF7B523CDCCB6C6DDE7C154901D` |
| `Data/meta_rl/hybrid_experience_eval30.parquet` | `11E980C890F027ADA0490A3139E1CE1B008A087D015FD8D67871053E25FCE7A1` |
| ML V2 `SP-01..05` manifests | All 5 verified (`5e8efdf2...`, `a3b2b288...`, `5e064a15...`, `5d281a0c...`, `ae5670a1...`) |
| Quant Layer `QP-01..04` + Phase 2.6 Policy | Verified via `verify_quant_layer_artifacts()` (`authentic_ready: true`) |
