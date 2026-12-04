# Phase B2 + B3 Final Report — RiskController Integrity & PPO Behavior Audit

## 1. Executive Summary
1. **RiskController Integrity (B2):** `DeterministicRiskController` (`using_authentic_quant_risk=True`) enforces long-only delivery, forced exits, market stress halts, and `quant_layer` drawdown/exposure circuit breakers. Three code-level defects were identified and repaired without altering frozen `RiskConfig()` defaults (`0.95 / 0.06 / 0.12`):
   - `proposed_direction` outside `{-1, 0, 1}` (e.g. `99`) previously bypassed validation and returned `APPROVED`; now fails closed (`REJECTED`, `FAIL_CLOSED_INVALID_INPUT`).
   - `StrategySignal` metadata (`symbol`, `strategy_id`, `expected_return`, `confidence`, `signal_timestamp`) was hardcoded to dummy constants in `risk_controller.py`; now propagated from `HybridStrategySelectorEnv` and `HybridSelectorPredictor` with finiteness/range validation.
   - `RiskConfig.from_training_config()` was added to explicitly load `hybrid_training_config.json` (`0.80 / 0.05 / 0.10`) without breaking frozen model evaluation.
2. **PPO Behavior & Rejection Root Cause (B3):** Across all 3 seeds (`42`, `123`, `777`) on the `7,230`-step test split:
   - **42.4%–59.2% of actions are `REJECTED`**, of which **75.0%–93.1% are `SHORT_NOT_ALLOWED`** because `action_masks()` does not mask specialists proposing `proposed_dir == -1` when flat.
   - **Mode collapse & seed instability:** Entropy is `1.39–1.66` bits (vs. `3.17` max), each seed collapses to a disjoint 2–3 action subset, `NO_TRADE` is used `< 1.6%` (Seed 777 uses `qp_03` as a proxy for `HOLD_CASH`), and `sp_03` (strongest ML long mean `exec_ret_1d = +0.000751` on `test`) is selected `0–1` times.
3. **Verification:** `47 passed in 59.50s` across all 4 suites, and all 7 protected artifact SHA-256 hashes remain unchanged.

## 2. Deliverable Index
- [B2_RISK_CONFIGURATION_AUDIT.md](file:///D:/06_MetaRL/reports/phase_b2_b3/B2_RISK_CONFIGURATION_AUDIT.md)
- [B2_STRATEGY_SIGNAL_METADATA_AUDIT.md](file:///D:/06_MetaRL/reports/phase_b2_b3/B2_STRATEGY_SIGNAL_METADATA_AUDIT.md)
- [B2_RISK_ENFORCEMENT_REPORT.md](file:///D:/06_MetaRL/reports/phase_b2_b3/B2_RISK_ENFORCEMENT_REPORT.md)
- [B3_PPO_SELECTION_BEHAVIOR_REPORT.md](file:///D:/06_MetaRL/reports/phase_b2_b3/B3_PPO_SELECTION_BEHAVIOR_REPORT.md)
- [B3_ACTION_REJECTION_ANALYSIS.md](file:///D:/06_MetaRL/reports/phase_b2_b3/B3_ACTION_REJECTION_ANALYSIS.md)
- [B3_MODE_COLLAPSE_ANALYSIS.md](file:///D:/06_MetaRL/reports/phase_b2_b3/B3_MODE_COLLAPSE_ANALYSIS.md)
- [B2_B3_INTERACTION_ANALYSIS.md](file:///D:/06_MetaRL/reports/phase_b2_b3/B2_B3_INTERACTION_ANALYSIS.md)
- [B2_B3_REPAIR_LOG.md](file:///D:/06_MetaRL/reports/phase_b2_b3/B2_B3_REPAIR_LOG.md)
- [B2_B3_TEST_RESULTS.md](file:///D:/06_MetaRL/reports/phase_b2_b3/B2_B3_TEST_RESULTS.md)
- [B2_B3_FINAL_REPORT.md](file:///D:/06_MetaRL/reports/phase_b2_b3/B2_B3_FINAL_REPORT.md)
