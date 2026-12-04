# STRATYN — MASTER SYSTEM HEALTH & INTEGRATION COMPATIBILITY AUDIT

**Repository:** `D:\06_MetaRL` (`main`, commit `b4216627020fad6aa903fa57eb291a54f9475475`, `2026-12-04 11:12:52 +0530`)  
**Working Tree Status:** `?? reports/STRATYN_MASTER_AUDIT.md` (prior to creating `stratyn_audit/`)  
**Audit Mode:** Strict Read-Only. Zero source files, checkpoints, configs, or datasets were modified.

---

## 1. Executive Summary
STRATYN's **Quant Layer (`quant_layer/`)** and **ML V2 Specialists (`SP-01..SP-05`)** are intact, hash-verified, and deterministic. However, the **Meta-RL orchestration layer (`meta_rl/`) and repository packaging are currently broken and empirically unprofitable out-of-sample**, blocking immediate integration with Market Lab or Rust until critical prerequisites are resolved:

1. **`meta_rl/data/` is missing from git (`Critical`):** `.gitignore` (`data/`) excluded `meta_rl/data/`, breaking `trading_env.py`, `predictor.py`, and `test_meta_rl_suite.py`.
2. **`Data/Raw/indian-market-historical-ohlcv.csv` is corrupted (`Critical`):** Exists (`941.7 MB`), but filled with `0xFF` bytes.
3. **Hybrid PPO (`seed=777`) is under-trained & unprofitable (`Critical`):** Peaked at step 20,000, collapsed to ~60% `QP-03`, had `42.4%–59.2%` `REJECTED` actions, and returned **-1.79%** (`Sharpe = -0.690`, `p = 0.308`) on Untouched Test (`2024-10-15..2025-10-06`).
4. **Silent Fallback & Inference Skew (`High`):** `HybridSelectorPredictor` hardcodes `causal_trail_ret_20 = 0.0`; `RiskConfig` defaults (`0.95/0.06/0.12`) mismatch `hybrid_training_config.json` (`0.80/0.05/0.10`); dummy `StrategySignal` metadata is passed to `quant_layer` `RiskController`; broken `.venv/` causes `ExpertRegistry` to silently fall back to `quant_ready=False` under Python 3.14.
5. **Survivorship Bias (`High`):** `stratified_eval_30` requires survival through `2026-10-20` (`data_audit.py:337-342`).

---

## 2. Ten-Point Engineering Assessment

| # | Domain | Status | Summary |
|---|---|---|---|
| 1 | **Repository Integrity** | **FAIL** | `meta_rl/data/` missing; `.venv/` host-locked & committed; `Data/Raw/*.csv` corrupted (`0xFF`); `hybrid_experience_eval30.parquet` present & hash-verified. |
| 2 | **Quant Specialist Integrity** | **PASS** | Submodule `7a8dc671` clean; all 4 canonical hashes (`QP-01..04`) + policy `8B88D653...` verified. |
| 3 | **ML V2 Model Integrity** | **PASS** | All 5 models (`SP-01..05`) pass SHA-256 manifest checks, `test_v2_suite.py` (`8/8`), and `SP-05` `RISK_ONLY` separation. |
| 4 | **PPO Inference Reliability** | **FAIL** | `predictor.py` cannot import `meta_rl.data`, hardcodes `causal_trail_ret_20 = 0.0`, and frozen `seed=777` is a step-20k collapsed checkpoint. |
| 5 | **RiskController Reliability** | **PARTIAL** | Hard stops & `NO_TRADE` preservation work, but `RiskConfig` defaults (`0.95/0.06/0.12`) mismatch config (`0.80/0.05/0.10`), dummy `StrategySignal` is passed, and `quant_layer` import errors silently fall back. |
| 6 | **Dataset Integrity** | **FAIL** | `hybrid_experience_eval30.parquet` hash matches (`11e980c8...`), but Raw CSV is `0xFF`-corrupted, `v2_panel_master.parquet` is absent, and `eval_30` has survivorship bias. |
| 7 | **Backtesting Reliability** | **PARTIAL** | Causal `next_open` fills & `15 bps` costs are sound, but results are conditioned on `eval_30` survivors. |
| 8 | **Testing & Reproducibility** | **FAIL** | `test_v2_suite.py` passes (`8/8`), but `test_meta_rl_suite.py` fails collection, `quant_layer` has CWD assumptions, and `.venv/` is broken. |
| 9 | **Rust Backend Compatibility** | **PARTIAL** | Quant/ML/PPO can run as resident CPU Python workers behind Axum/Tokio once `meta_rl/data/` and `.venv/` are fixed and outputs are JSON-normalized. |
| 10 | **Market Lab Compatibility** | **PARTIAL** | Market Lab's UI, 23 swing rules, SMC, and research can sit alongside STRATYN, but `.pkl` bars must move to Parquet and partial intraday bars must never feed daily STRATYN models. |

---

## 3. Evidence-Based Readiness Ratings

| Capability | Rating | Evidence |
|---|---|---|
| **Research & Experimentation** | **PARTIAL** | ML V2 & Quant layers work, but `meta_rl/data/` & Raw CSV must be restored to re-run pipelines. |
| **Model Inference** | **FAIL** | `HybridSelectorPredictor` fails import (`meta_rl.data`) and has `causal_trail_ret_20=0.0` skew. |
| **Risk Management** | **PARTIAL** | Deterministic fail-closed rules exist, but `RiskConfig` mismatch & silent `quant_layer` fallback must be fixed. |
| **Backtesting** | **PARTIAL** | Causal costed simulator works, but `eval_30` has 8-year survivorship bias. |
| **Paper Trading** | **FAIL** | Blocked by broken inference, missing `meta_rl/data/`, and `-0.690` Test Sharpe PPO. |
| **Live Trading** | **FAIL** | Strictly unapproved: negative OOS alpha, mode collapse, no OMS/broker/monitoring. |
