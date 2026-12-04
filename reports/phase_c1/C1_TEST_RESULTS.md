# C1 Test Results

Executed in `D:\06_MetaRL\.venv311\Scripts\python.exe` (`Python 3.11.15`) with `$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD="1"` and `-p no:cacheprovider`:

1. **Dedicated C1 Suite (`meta_rl/tests/test_c1_action_feasibility.py`):**
   - Standalone run: **`7 passed in 5.71s`** (`0` failed, `0` skipped).
   - Covered: mask shape `(9,)` and `bool` dtype, non-empty fallback (`NO_TRADE`), Flat + `BUY`/`HOLD`/`SELL`/`NO_TRADE`, Long + `BUY`/`HOLD`/`SELL`/`NO_TRADE` (preserving exits), residual weight `1e-9` treated as flat, invalid direction (`99`) & missing signal (`valid=0`), `allow_short_selling=True`, and `FORCED_EXIT` availability.
2. **Full Combined 8-Suite Regression Run** (`test_c1_action_feasibility.py`, `test_b4_execution_suite.py`, `test_b5_reproducibility_suite.py`, `test_b6_integration_suite.py`, `test_b2_b3_suite.py`, `test_feature_parity.py`, `test_meta_rl_suite.py`, `trained_agents_v2/tests/test_v2_suite.py`):
   - Result: **`78 passed in 58.76s`** (`0` failed, `0` skipped, `0` warnings).
3. **Protected Artifact Integrity:** All 6 protected model, config, scaler, raw CSV, and Parquet SHA-256 hashes verified unchanged.
