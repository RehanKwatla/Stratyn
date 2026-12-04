# Phase C1 Final Report — Action Feasibility, PPO Environment Alignment & Policy Diagnostics

## 1. Completion Status: **COMPLETE**
- **C1.1 Current Action Mask Audit:** Documented `HybridStrategySelectorEnv.action_masks()` (`meta_rl/environment/trading_env.py:133-147`); confirmed it checks only `{k}_valid == 1` and ablation flags, ignoring `proposed_dir`, portfolio state, and `allow_short_selling`.
- **C1.2 State-Dependent Feasibility Mask:** Designed a causal mask using `row["adj_close"]` (`curr_w <= 1e-6`) and `allow_short_selling` that masks flat `SELL` / invalid-direction proposals while preserving `100%` of valid long exits and `NO_TRADE`.
- **C1.3 & C1.4 Historical Mask Comparison & Frozen Policy Replay (`test` split, `7,230` steps):**
  - `SHORT_NOT_ALLOWED` rejections dropped to **`0`** across all 3 seeds (`3,401 -> 0`, `3,817 -> 0`, `2,298 -> 0`).
  - Valid long exits preserved (`3,565 / 2,268 / 2,356` in Mode A; `4,118 / 3,325 / 3,210` in Mode B).
  - Out-of-distribution shifts on frozen checkpoints (e.g., `NO_TRADE` rising to `7.1%–18.4%`, `MARKET_STRESS_HALT` rising to `929–1,587`) confirm that **retraining PPO is required** before deploying the mask change in production.
- **C1.5 Reward & Rejection & C1.6 Specialist Switching:** Quantified `w_risk_reject = 0.05` penalties on infeasible flat shorts and confirmed portfolio-level ownership best fits STRATYN's single-asset `Discrete(9)` selector.
- **C1.7 Tests & Protected Artifacts:** `78 passed in 58.76s`; all 6 protected artifact SHA-256 hashes unchanged; production `action_masks()` untouched pending approval.

## 2. Deliverable Index (`reports/phase_c1/`)
1. [C1_CURRENT_ACTION_MASK_AUDIT.md](file:///D:/06_MetaRL/reports/phase_c1/C1_CURRENT_ACTION_MASK_AUDIT.md)
2. [C1_STATE_DEPENDENT_MASK_DESIGN.md](file:///D:/06_MetaRL/reports/phase_c1/C1_STATE_DEPENDENT_MASK_DESIGN.md)
3. [C1_HISTORICAL_MASK_COMPARISON.md](file:///D:/06_MetaRL/reports/phase_c1/C1_HISTORICAL_MASK_COMPARISON.md)
4. [C1_FROZEN_POLICY_REPLAY.md](file:///D:/06_MetaRL/reports/phase_c1/C1_FROZEN_POLICY_REPLAY.md)
5. [C1_REWARD_REJECTION_ANALYSIS.md](file:///D:/06_MetaRL/reports/phase_c1/C1_REWARD_REJECTION_ANALYSIS.md)
6. [C1_SPECIALIST_SWITCHING_ANALYSIS.md](file:///D:/06_MetaRL/reports/phase_c1/C1_SPECIALIST_SWITCHING_ANALYSIS.md)
7. [C1_TEST_RESULTS.md](file:///D:/06_MetaRL/reports/phase_c1/C1_TEST_RESULTS.md)
8. [C1_REPAIR_PROPOSAL.md](file:///D:/06_MetaRL/reports/phase_c1/C1_REPAIR_PROPOSAL.md)
9. [C1_FINAL_REPORT.md](file:///D:/06_MetaRL/reports/phase_c1/C1_FINAL_REPORT.md)
