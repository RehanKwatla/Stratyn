# STRATYN — RISK REGISTER

| ID | Category | Risk Description | Evidence / Location | Severity |
|---|---|---|---|---|
| `SR-01` | Codebase / Repo | `meta_rl/data/` missing from git due to `.gitignore` `data/`; breaks `trading_env.py`, `predictor.py`, `test_meta_rl_suite.py`. | `.gitignore:3`, `meta_rl/tests/test_meta_rl_suite.py:15` | **Critical** |
| `SR-02` | Dataset | `Data/Raw/indian-market-historical-ohlcv.csv` (`941.7 MB`) is `0xFF`-corrupted on disk; `adjusted_ohlcv_stocks.parquet` & `v2_panel_master.parquet` absent. | `Data/Raw/indian-market-historical-ohlcv.csv`, `quant_layer` test failure | **Critical** |
| `SR-03` | Model / RL | Frozen Hybrid PPO (`seed=777`) peaked at step 20,000, collapsed to ~60% `QP-03`, had `42.4%–59.2%` `REJECTED` actions, and lost `-1.79%` (`Sharpe=-0.690`) on Untouched Test. | `ppo_training_summary.json`, `final_test_evaluation.json` | **Critical** |
| `SR-04` | Inference | `HybridSelectorPredictor.predict()` hardcodes `causal_trail_ret_20 = 0.0` (training-serving skew). | `meta_rl/inference/predictor.py:135`, `trading_env.py:183` | **High** |
| `SR-05` | Risk | `RiskConfig` defaults (`0.95/0.06/0.12`) mismatch `hybrid_training_config.json` (`0.80/0.05/0.10`), and dummy `StrategySignal` metadata is passed to `quant_layer` `RiskController`. | `meta_rl/environment/risk_controller.py:15-18,119-139` | **High** |
| `SR-06` | Data Bias | `stratified_eval_30` requires `last_date >= 2026-10-20`, introducing 8-year survivorship bias. | `trained_agents_v2/common/data_audit.py:337-342` | **High** |
| `SR-07` | Environment | Committed `.venv/` has hardcoded paths (`C:\Users\ssama\...`) and incompatible cp311 binaries; `sklearn` version skew (`1.9.1` vs `1.9.0`). | `.venv/`, `test_v2_suite.py` warnings | **High** |
| `SR-08` | Execution | Specialist switch to a `SELL` (`-1`) expert while long immediately liquidates existing position; no persistent trade ledger/OMS. | `meta_rl/environment/risk_controller.py:100-102` | **Medium** |
| `SR-09` | Integration | Market Lab uses `.pkl` files, IST timestamps, and partial intraday bars; feeding partial bars to daily STRATYN models would cause lookahead/skew. | `D:\market-lab-audit\lab\bars.py`, `sm\feed.py` | **Medium** |
