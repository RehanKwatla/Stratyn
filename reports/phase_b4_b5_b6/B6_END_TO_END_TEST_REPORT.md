# B6 End-to-End Test Report

Executed in `D:\06_MetaRL\.venv311\Scripts\python.exe` (`Python 3.11.15`) with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 -p no:cacheprovider`:

1. **Combined `meta_rl` + `v2` Regression Suite** (`test_b4_execution_suite.py`, `test_b5_reproducibility_suite.py`, `test_b6_integration_suite.py`, `test_b2_b3_suite.py`, `test_feature_parity.py`, `test_meta_rl_suite.py`, `trained_agents_v2/tests/test_v2_suite.py`):
   - Result: **`71 passed in 58.19s`** (`0 failed`, `0 skipped`, `0 warnings`).
2. **Quant Layer Suite** (`quant_layer/models/quant_engine/tests`):
   - Result: **`72 passed, 5 warnings in 85.41s`** (`0 failed`, `0 skipped`).
3. **Scenarios A–J Coverage (`meta_rl/tests/test_b6_integration_suite.py`):**
   - Covered valid long entry (A), fail-closed invalid/missing history in predictor (B, I), flat short rejection (C), holding long exit (D), `NO_TRADE` flat & holding (E, F), risk rejection isolation (G), forced exit / end-of-period termination (H, J), diagnostic feasibility mask preserving all exits, and multi-symbol frozen PPO consistency (`RELIANCE`, `TCS`, `INFY`).
