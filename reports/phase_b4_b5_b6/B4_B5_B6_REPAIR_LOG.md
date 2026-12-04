# B4 + B5 + B6 Repair Log

## 1. Combined Root-Cause Matrix
| Finding | B4 | B5 | B6 | Root Cause | Severity |
| --- | --- | --- | --- | --- | --- |
| `inf` `fill_price` / `NaN` `target_weight` | Corrupted `cash` / triggered 100% BUY | - | Corrupts state on bad input | Missing `math.isfinite()` guards in `execution_engine.py` | High |
| `NaN` `mark_price` in `update_mark` | Corrupted `last_equity` to `NaN` | - | Corrupts equity/drawdown | Missing `math.isfinite()` guard in `portfolio_manager.py` | High |
| Rejected decision still called executor | `execute_target_weight` called on `REJECTED` | - | Violates rejection isolation | Missing `if rdec.approved:` gate in `trading_env.py` | Medium |
| `SHORT_NOT_ALLOWED` (`75–93%` rejections) | - | - | High rejection rate | `action_masks()` ignores flat long-only constraint | High (Approval Req.) |
| `sp_01..04` `causal_trail_ret_20` diff | - | `4–5/104` mismatch | OOF vs final ML V2 weights | Predictor uses final ML V2 when `expert_dir_history=None` | Low (Expected) |

## 2. Permitted Mechanical Repairs Implemented
1. [execution_engine.py](file:///D:/06_MetaRL/meta_rl/environment/execution_engine.py): Added `math.isfinite(fill_price)` and `math.isfinite(target_weight)` guards returning `INVALID_FILL_PRICE` / `INVALID_TARGET_WEIGHT`.
2. [portfolio_manager.py](file:///D:/06_MetaRL/meta_rl/environment/portfolio_manager.py): Added `math.isfinite(mark_price) and mark_price > 0.0` guard in `update_mark()`.
3. [trading_env.py](file:///D:/06_MetaRL/meta_rl/environment/trading_env.py): Gated `self.executor.execute_target_weight(...)` behind `if rdec.approved:`, emitting `ExecutionResult(False, "NONE", 0.0, fill_next, 0.0, 0.0, 0.0, "RISK_REJECTED")` otherwise.

## 3. Repairs Requiring Explicit Approval (Not Implemented)
- Updating `HybridStrategySelectorEnv.action_masks()` to mask `proposed_dir < 0` when flat (`allow_short_selling=False`).
