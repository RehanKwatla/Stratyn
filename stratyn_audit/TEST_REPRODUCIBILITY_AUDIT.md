# STRATYN — TEST & REPRODUCIBILITY AUDIT

All tests were executed in strict read-only mode (`-p no:cacheprovider`, `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`) without modifying any files or training any models.

## 1. Executed Test & Verification Matrix

| Suite / Check | Environment & CWD | Outcome | Root Cause / Notes |
|---|---|---|---|
| `trained_agents_v2/tests/test_v2_suite.py` | Python 3.14, CWD `D:\06_MetaRL` | **8 passed** (`16.35s`) | 6 `InconsistentVersionWarning` (`Ridge` & `LogisticRegression` pickled in `sklearn 1.9.1`, loaded in `1.9.0`). |
| `meta_rl/tests/test_meta_rl_suite.py` | Python 3.14 + `.venv/Lib/site-packages`, CWD `D:\06_MetaRL` | **Collection Error (1 error)** | `ModuleNotFoundError: No module named 'meta_rl.data'` (line 15). `meta_rl/data/` excluded by `.gitignore` `data/`. |
| `quant_layer/models/quant_engine/tests` (from root) | Python 3.14, CWD `D:\06_MetaRL` | **62 passed, 9 failed, 1 skipped** (`161.81s`) | 8 failed with `FileNotFoundError: artifacts\quant\phase_2_6\accepted_policies.json` (CWD assumption); 1 failed with `UnicodeDecodeError` (`0xff` byte in `Data/Raw/indian-market-historical-ohlcv.csv`). |
| `quant_layer/models/quant_engine/tests` (from `quant_layer`) | Python 3.14, CWD `D:\06_MetaRL\quant_layer` | **71 passed, 1 skipped** (`200.16s`, 5 warnings) | CWD-relative `accepted_policies.json` resolves; `test_real_dataset_hash_loading_and_strategy_signal` skips cleanly because `RAW_DATASET` is relative. |
| `verify_quant_layer_artifacts()` | Python 3.14, CWD `D:\06_MetaRL` | **PASS** (`authentic_ready: true`) | All 4 canonical strategy hashes + `8B88D653...` policy hash match. |
| `ExpertRegistry`, `RiskController`, `MaskablePPO` smoke check | Python 3.14 + `.venv/Lib/site-packages` appended | **PARTIAL** | `ml_v2_ready: True`, `MaskablePPO` loads & predicts deterministically (`4 == 4`), **but** `quant_ready: False` and `using_authentic_quant_risk: False` because cp311 `pydantic_core` in `.venv` fails on Python 3.14 and triggers silent fallback. |
| Parquet & Raw CSV inspection | Python 3.14 | **PARTIAL** | `hybrid_experience_eval30.parquet` SHA-256 matches manifest (`11e980c8...`), row-level read blocked by missing `pyarrow`/`fastparquet`. `Data/Raw/indian-market-historical-ohlcv.csv` is `0xFF`-corrupted. |

## 2. Reproducibility Blockers
1. **Committed `.venv/`** points to `C:\Users\ssama\AppData\Local\Programs\Python\Python311\python.exe` and contains cp311 binaries.
2. **`meta_rl/data/` missing** from git prevents re-running dataset generation, `HybridStrategySelectorEnv`, `HybridSelectorPredictor`, or `test_meta_rl_suite.py`.
3. **Corrupted Raw CSV** (`0xFF`-filled) prevents rebuilding `adjusted_ohlcv_stocks.parquet` or `v2_panel_master.parquet` from raw source.
