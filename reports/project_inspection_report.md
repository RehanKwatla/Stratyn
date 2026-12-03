# STRATYN — Phase 0 Project Inspection & Expert Readiness Audit Report

**Audit Date:** 2026-12-03  
**Workspace:** `c:\Users\ssama\OneDrive\Desktop\Meta-RL-Model-Stratyn-main`  
**Phase 0 Stop Condition Triggered:** **YES — Critical blockers identified (`quant_layer/` empty; `gymnasium` and `stable-baselines3` not installed). No Meta-RL implementation or training started.**

---

## 1. Directory Structure Overview

```text
Meta-RL-Model-Stratyn-main/
├── Data/Raw/indian-market-historical-ohlcv.csv   # 7,967,459 rows, 2,704 symbols (preserved)
├── quant_layer/                                  # EMPTY (0/167 files; uninitialized submodule)
├── trained_agents/                               # 95 preserved V1 ML files (SP-01..SP-05)
├── trained_agents_v2/                            # Independently trained & validated ML V2 specialists
│   ├── 01_momentum/                              # SP-01 V2 (linear_baseline)
│   ├── 02_mean_reversion/                        # SP-02 V2 (gru_multitask)
│   ├── 03_trend_following/                       # SP-03 V2 (linear_baseline)
│   ├── 04_breakout/                              # SP-04 V2 (linear_baseline)
│   ├── 05_conservative/                          # SP-05 V2 (gru_multitask, non-directional risk)
│   ├── common/                                   # V2 data, split, target, feature, eval pipelines
│   └── tests/                                    # 8/8 V2 verification tests passing
├── integration/hybrid_v1/                        # Phase 3/4A hybrid layer (imports quant_layer; ROOT=D:\06_MetaRL)
├── artifacts/
│   ├── hybrid_audit/ & hybrid_remediation/       # Historical Phase 4A audit reports & hashes
│   ├── ml/audit/ & ml/regime_audit/              # Historical V1 ML & regime audit reports
│   └── ml/v2/                                    # Complete V2 data, training, calibration & validation artifacts
└── reports/project_inspection_report.md          # This Phase 0 inspection report
```

---

## 2. Frameworks, Dependencies & Compute Resources

- **OS & CPU:** `Windows-10-10.0.26300-SP0`, `12` logical CPU cores, `CUDA: False` (CPU-only execution).
- **Python 3.11.9 (`C:\Users\ssama\AppData\Local\Programs\Python\Python311\python.exe`):**
  - `torch 2.15.0+cpu`, `pandas 3.1.1`, `scikit-learn 1.9.1`, `scipy 1.17.1`, `matplotlib 3.11.2`, `seaborn 0.13.2`, `pyarrow 26.0.1`
- **Missing Required RL Packages:**
  - `gymnasium`: **MISSING**
  - `stable-baselines3`: **MISSING**
  - `sb3-contrib` (for `MaskablePPO` / explicit action masking): **MISSING**

---

## 3. Dataset Inventory

| Dataset | Path | Rows | Symbols / Coverage | SHA-256 |
|---|---|---:|---|---|
| **Raw Market CSV** | `Data/Raw/indian-market-historical-ohlcv.csv` | 7,967,459 | 2,704 symbols (`1991-01-02`–`2026-10-25`) | `868b36e45e2c620ef39e38501c735b37c2ed3826793b9475860c10c734fedacc` |
| **V2 Adjusted Stock Panel** | `artifacts/ml/v2/datasets/adjusted_ohlcv_stocks.parquet` | 7,512,813 | 1,895 clean stocks (`1991-01-02`–`2026-10-23`) | `f962881ddec5960674e792121f1b487d5f4a6703d7d5578423c9b158685d19a3` |
| **V2 Benchmark (`NIFTY 50`)** | `artifacts/ml/v2/datasets/benchmark_nifty50.parquet` | 4,684 | `NIFTY 50` (`2007-09-17`–`2026-10-23`) | `0523b5ffb3aafe21b35abe4cfe2fa533c3f495aeeb6eca76482f59000e465787` |
| **V2 Cached Feature/Target Panel** | `artifacts/ml/v2/datasets/v2_panel_master.parquet` | 1,415,297 | 400 symbols (`300` train pool + `100` unseen) | Generated & validated |

---

## 4. Expert Model Inventory, Integrity & Hashes

### A. Frozen Quant Strategies (`quant_layer/`) — **CRITICAL BLOCKER**
Historical hash records (`artifacts/hybrid_remediation/_hashes_before.json`) expect **167 files** under `quant_layer/` (including `models/quant_engine/`, `artifacts/quant/phase_2_2/calibration/frozen_configs.json`, `phase_2_3/accepted_configs/accepted_configs.json`, `RiskController`, `ExecutionSimulator`, `BacktestPortfolio`).
- **Current Workspace State:** `quant_layer/` contains **0 files**.
- **Submodule URL (`.gitmodules`):** `https://github.com/RehanKwatla/Quant-Layer-Stratyn.git` (returns `Repository not found` on unauthenticated `git clone`).
- **Hardcoded Path in `integration/hybrid_v1/adapters.py`:** `ROOT = Path(r"D:\06_MetaRL")` (legacy path from earlier audit machine).

| ID | Strategy | Checkpoint / Config Status | Inference Verified | Readiness |
|---|---|---|---|---|
| **QP-01** | Momentum Quant | Missing (`quant_layer/` empty) | No | **NOT READY** |
| **QP-02** | Mean Reversion Quant | Missing (`quant_layer/` empty) | No | **NOT READY** |
| **QP-03** | Trend Following Quant | Missing (`quant_layer/` empty) | No | **NOT READY** |
| **QP-04** | Breakout Quant | Missing (`quant_layer/` empty) | No | **NOT READY** |
| **Quant Infra** | `RiskController`, `ExecutionSimulator`, `BacktestPortfolio` | Missing (`quant_layer/` empty) | No | **NOT READY** |

### B. ML V2 Specialists (`trained_agents_v2/`) — **Verified & Immutable**
All five ML V2 specialists loaded cleanly, generated valid outputs, and verified **zero parameter mutation** (`params_unchanged=True`) during inference. All trained on adjusted OHLCV (`2008-01-01`–`2022-12-30`), validated/calibrated on `2023-01-16`–`2024-09-30` (with 9–10d embargoes and `L=30` sequence isolation).

| ID | Arch (Params) | Input Shape | Checkpoint / Model SHA-256 | Preprocessor SHA-256 | Unexposed Test (`2024-10`–`2025-10`) & WF Evidence | Readiness Classification |
|---|---|---|---|---|---|---|
| **SP-01** | `linear_baseline` (200) | `(30, 40)` causal | `5e8efdf2e46d1a234968509d5186fc2a1dd95f97f6fe83d684c7edff90007b23` | `373afbfe5101a9f108363c83e323373a8a5eeec4447ec8319edf3e1ec2bab562` | IC `+0.0316`, Test LO Sharpe `+0.231`, Holdout `+0.818`, WF `4/5` pos | **READY** (`REGIME-SPECIALIST`) |
| **SP-02** | `gru_multitask` (50,309) | `(30, 42)` causal | `a3b2b2888363422a3b0c81e4d18e25b7c6c20f0d2ead8a07803f7eb6306b30f0` | `78b4fec80428b07ebb4b8c226049bb9fbe625d6d0b22d0c3109dc74b032b0675` | IC `+0.0466`, Test LO Sharpe **`+0.900`** (`+15.74%`), LS `+0.735`, WF **`5/5`** | **READY** (`DIRECTIONAL SPECIALIST`) |
| **SP-03** | `linear_baseline` (215) | `(30, 43)` causal | `5e064a1598e1422590357de33fd44e849c76924a16a177212ed1f94bc5e084ac` | `76c9896d089172529e168c19928009be4e26b9692a2c8000f0a877c453a133e0` | IC `+0.0571`, Test LO Sharpe `-0.012`, Holdout `+0.599`, **high correlation with SP-01 (`r=0.8833`)**, ECE `0.1274` | **CONDITIONALLY READY** (`REGIME-SPECIALIST`, redundant with SP-01) |
| **SP-04** | `linear_baseline` (322) | `(30, 46)` causal | `5d281a0cea8203694a454b04c83aeac8cf0864ec040597c7416e789d26bc6adb` | `cedbfbaea8d2f5f7caa80c62a3b999aadb527c41fb07cb1620adebd8954a4e07` | AUC `0.545`, Test LO Sharpe `+0.015`, WF mean IC `-0.0048` | **CONDITIONALLY READY** (`REGIME-SPECIALIST`, weak unconditional alpha) |
| **SP-05** | `gru_multitask` (50,885) | `(30, 45)` causal | `ae5670a16c0e0acaf2f806a01f9d04f21a8178135b5d24da81510331858a4b41` | `90b07af656a5af8be586b3303b0bfd289767cd4684d6b4c6d147e0d53c4a0f05` | Non-directional risk only: `rv_ic=+0.572`, `tail_auc=0.610`, cuts MaxDD `-25.3% -> -6.1%`, but unsmoothed daily scaling hurt Test Sharpe (`-0.247`) | **CONDITIONALLY READY** (Risk context input only; **never** directional expert) |

---

## 5. Historical Experiment Context & Methodological Leakage Risks

1. **Historical Hybrid V1 Results (Phase 4A, `D:\06_MetaRL`):** `Quant + Risk` (`+0.438` full / `-0.735` OOS Sharpe) outperformed `Hybrid V1 + Risk` (`+0.168` full / `-0.937` OOS Sharpe).
2. **ML V2 Expert-Model Leakage Risk (Section 3.3):**
   - ML V2 final checkpoints were trained on `2008-01-01`–`2022-12-30` and validated/calibrated on `2023-01-16`–`2024-09-30`.
   - Therefore, running final V2 checkpoints on `2008–2024-09` to generate Meta-RL training data would produce **in-sample / validation-contaminated predictions** for ML V2!
   - **Required Mitigation:** When building the Meta-RL experience dataset (Phase 4), generate **strictly out-of-fold chronological expanding-window walk-forward ML V2 predictions** (e.g., yearly folds from `2016–2024`) for Meta-RL's 70% Train / 15% Val partitions, and inspect Quant `phase_2_2`/`phase_2_3` calibration dates once `quant_layer/` is restored so no contaminated expert predictions enter Meta-RL OOS splits.
3. **Chronological Split Constraint (Section 3.1):**
   - Must apply a strict `70% Train / 15% Val / 15% Untouched Test` split with global date boundaries, symbol isolation, and purging/embargo (`>= 21` bars).

---

## 6. Critical Blockers Preventing Progression Beyond Phase 0

1. **Missing `quant_layer/` Repository (CRITICAL):** Without `QP-01`–`QP-04`, `StrategyOrchestrator`, `frozen_configs.json`, Phase 2.6/2.7 policies, `RiskController`, and `ExecutionSimulator`, Phases 1 (Quant audit), 3 (Quant adapters), 4 (counterfactual Quant experience dataset), 5 (authoritative RiskController), 6–9 cannot execute using the real Quant engine.
2. **Missing RL Libraries (CRITICAL):** `gymnasium`, `stable-baselines3` (and `sb3-contrib` if using `MaskablePPO`) are not installed in Python 3.11.9.

---

## 7. Recommended Phase-by-Phase Implementation Plan (Once Blockers Are Resolved)

1. **Unblock Environment:** Restore `quant_layer/` into workspace (`0 -> 167` files) and install `gymnasium`, `stable-baselines3`, `sb3-contrib` into Python 3.11.9.
2. **Phase 1 (Quant + ML V2 Audit):** Verify `quant_layer/` hashes against `artifacts/hybrid_remediation/_hashes_before.json`, audit Quant calibration date ranges (check for leakage against proposed 70/15/15 splits), and run `integration/hybrid_v1` equivalence checks.
3. **Phase 2 (Splits & Feature Pipelines):** Define strict `70% / 15% / 15%` global chronological splits on clean adjusted OHLCV, build Meta-RL causal context + portfolio + investor-scenario features (`train`-only scaler).
4. **Phase 3 (`meta_rl/experts/`):** Implement 4 Quant adapters (`QP-01..04`), 4 ML V2 directional adapters (`SP-01..04`), and separate `SP-05` risk-context adapter (`conservative_risk_v2_adapter.py`) with strict action masking & failure handling.
5. **Phase 4 (`data/meta_rl/`):** Generate & validate the Meta-RL experience dataset using **out-of-fold walk-forward ML V2 predictions** for Train/Val and counterfactual simulations for all 8 directional experts under identical Phase 2.7 execution assumptions.
6. **Phase 5–6 (`meta_rl/environment/` & Baselines):** Implement `Gymnasium` `TradingEnv` (`Discrete(9)`: 8 experts + `NO_TRADE`), independent `PortfolioManager`, `ExecutionEngine`, `RewardFunction`, and deterministic `RiskController`; pass full environment unit tests; run all 17 baselines (`A`–`Q`).
7. **Phase 7–9 (Multi-Seed PPO Training, Validation, Ablations & Untouched Test):** Train multi-seed `MaskablePPO` (accurately documented as a **PPO-based multi-task strategy-selection controller** unless explicit task-adaptation is implemented), run controlled ablations on Validation only, freeze everything, evaluate ONCE on untouched 15% Test, run statistical/robustness tests, assign Category A–D verdict, and build standalone inference interface.
