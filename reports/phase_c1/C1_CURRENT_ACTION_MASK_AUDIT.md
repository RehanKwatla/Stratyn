# C1.1 Current Action Mask Audit

## 1. Source Implementation (`meta_rl/environment/trading_env.py:133-147`)
`HybridStrategySelectorEnv.action_masks()` currently builds a `9`-element `bool` array:
- **Actions `0..3` (`qp_01..qp_04`):** `True` iff `ablation_flags.get("include_quant", True)` and `bool(row[f"{k}_valid"])`.
- **Actions `4..7` (`sp_01..sp_04`):** `True` iff `ablation_flags.get("include_ml", True)` and `bool(row[f"{k}_valid"])`.
- **Action `8` (`NO_TRADE`):** `not self.disable_no_trade`, with fallback `if not np.any(mask): mask[8] = True`.

## 2. Audit Answers
1. **What makes a specialist action valid?** Only `{k}_valid == 1` (and ablation flag enabled).
2. **What makes a specialist action infeasible?** Currently only `{k}_valid == 0` or ablation disabled; `action_masks()` ignores `proposed_dir`, portfolio state, and `allow_short_selling`.
3. **Does feasibility depend on portfolio state?** **Not in `action_masks()`**, even though `DeterministicRiskController.evaluate()` rejects `proposed_dir < 0` when `current_weight <= 1e-6` (`SHORT_NOT_ALLOWED`).
4. **Does feasibility depend on market conditions?** Not in `action_masks()`; `MARKET_STRESS_HALT` (`bench_dd_60 <= -0.14`) is enforced in `DeterministicRiskController.evaluate()`.
5. **Does feasibility depend on short-selling permission?** In `DeterministicRiskController`, yes (`allow_short_selling=False`); in `action_masks()`, no.
6. **Can an action be valid for one position state but invalid for another?** **Yes:** `proposed_dir == -1` is a valid exit when holding (`shares > 0`), but infeasible (`SHORT_NOT_ALLOWED`) when flat (`shares == 0`).
7. **Does `NO_TRADE` remain available in every state?** Yes (`mask[8]` is `True` whenever `disable_no_trade=False`, and forced `True` if all specialists are masked).
