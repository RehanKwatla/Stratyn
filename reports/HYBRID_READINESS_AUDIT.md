# STRATYN — Hybrid Readiness & Independent Component Audit

**Audit Date (UTC):** `2026-12-03T06:06:15Z`  
**Overall Hybrid Status:** **PARTIAL / BLOCKED FOR FULL HYBRID** (`ml_v2_ready=True`, `quant_ready=False`)

---

## 1. Independent Audits Completed Without Quant Layer

| Audit Area | Verification Method & File Evidence | Status |
|---|---|---|
| **ML V2 Checkpoint Hashes & Preprocessors** | `TestMLV2AndDiagnosticCheckpointAudit` + `test_v2_suite` (`8/8 OK`): all 5 SHA-256 manifests (`SP-01..SP-05`) verified byte-exact, `preprocessor` non-null, `seq_len=30` intact | **PASS** |
| **ML V2 Adapter Correctness & `SP-05` Separation** | `test_registry_and_sp05_separation`: `SP-01..SP-04` emit bounded directional scores; `SP-05` (`SP05RiskAdapter`) emits strictly non-directional risk context (`expected_return=None`, no `proposed_action` attribute) | **PASS** |
| **OOF Experience Dataset Provenance** | [dataset_validation_report.json](file:///C:/Users/ssama/OneDrive/Desktop/Meta-RL-Model-Stratyn-main/artifacts/meta_rl/datasets/dataset_validation_report.json): `65,120` rows (`63,320` active), `9/9` checks pass (`all_passed: true`, zero frozen-checkpoint leakage in `train`/`val`, strictly frozen V2 in `test`/`final_holdout`, zero fabricated Quant signals) | **PASS** |
| **ML-Only Diagnostic PPO Audit** | Audited [ppo_selector_ml_only_diagnostic.zip](file:///C:/Users/ssama/OneDrive/Desktop/Meta-RL-Model-Stratyn-main/meta_rl/models/final/ppo_selector_ml_only_diagnostic.zip) + [frozen_selector_config.json](file:///C:/Users/ssama/OneDrive/Desktop/Meta-RL-Model-Stratyn-main/meta_rl/models/final/frozen_selector_config.json): SHA-256 matches, deterministic predictions on Validation rows, zero invalid Quant selections (`act >= 4`) | **PASS** |
| **Standalone Inference Contract (`HybridSelectorPredictor`)** | Fixed raw/adjusted OHLCV bridge in [predictor.py](file:///C:/Users/ssama/OneDrive/Desktop/Meta-RL-Model-Stratyn-main/meta_rl/inference/predictor.py) via shared `_ensure_ohlcv_columns`; verified determinism, insufficient-history fail-closed, SHA-256 checks, and `P(QP-01..04) == 0.0` | **PASS** |
| **Quant Adapter & RiskController Contract** | Upgraded [quant_adapters.py](file:///C:/Users/ssama/OneDrive/Desktop/Meta-RL-Model-Stratyn-main/meta_rl/experts/quant_adapters.py): removed broken `integration/hybrid_v1` `D:\06_MetaRL` import path, added `verify_quant_layer_artifacts()`, `load_authentic_quant_risk_controller()`, and synthetic 9-action test in [test_meta_rl_suite.py](file:///C:/Users/ssama/OneDrive/Desktop/Meta-RL-Model-Stratyn-main/meta_rl/tests/test_meta_rl_suite.py) | **PASS** |
| **Hybrid Training Config & Reproducible Pipeline** | Added [hybrid_training_config.json](file:///C:/Users/ssama/OneDrive/Desktop/Meta-RL-Model-Stratyn-main/artifacts/meta_rl/configs/hybrid_training_config.json) and [run_hybrid_retrain_pipeline.py](file:///C:/Users/ssama/OneDrive/Desktop/Meta-RL-Model-Stratyn-main/meta_rl/training/run_hybrid_retrain_pipeline.py); `--check-only` exits `2` cleanly while `quant_layer/` is empty | **PASS** |

---

## 2. Test Suite Results (Latest Run)

- `.\.venv\Scripts\python.exe -m meta_rl.tests.test_meta_rl_suite`: **7/7 OK (`7.080s`)**
- `.\.venv\Scripts\python.exe -m trained_agents_v2.tests.test_v2_suite`: **8/8 OK (`2.249s`)**
- `.\.venv\Scripts\python.exe -m meta_rl.data.dataset_validator`: **all_passed: true (`9/9` checks)**
- `.\.venv\Scripts\python.exe -m meta_rl.training.run_hybrid_retrain_pipeline --check-only`: **exit `2` (`full_hybrid_unblocked: false`, reason `MISSING_QUANT_LAYER_SOURCE`)**
