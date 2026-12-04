# B4 Order Lifecycle Audit

## 1. Implicit Order State Mapping
`DeliveryExecutionEngine` does not maintain an explicit persistent order state machine. Conceptual lifecycle states map to runtime objects as follows:
- `SIGNAL_GENERATED`: `row[f"{k}_proposed_dir"]`, `row[f"{k}_confidence"]`, `row[f"{k}_expected_return"]` (or `HybridSelectorPredictor` adapter outputs).
- `RISK_APPROVED` / `RISK_REJECTED` / `FORCED_EXIT`: `RiskDecision(approved, approved_target_weight, action_taken, reasons)`.
- `ORDER_CREATED` / `ORDER_ACCEPTED` / `FILLED`: `ExecutionResult(executed=True, side="BUY"|"SELL", reason="FILLED_BUY"|"FILLED_SELL")`.
- `ORDER_REJECTED` (execution-level): `ExecutionResult(executed=False, side="NONE", reason=...)` for `INVALID_FILL_PRICE`, `INVALID_TARGET_WEIGHT`, `ZERO_VOLUME_SUSPENDED`, `INSUFFICIENT_EQUITY`, `BELOW_MIN_TRADE`, `INSUFFICIENT_CASH`, or `RISK_REJECTED`.
- `PARTIALLY_FILLED`: Not supported as a separate async state; however, `buy_notional = min(delta_notional, max_affordable)` caps buys to available cash, and `sell_notional = min(-delta_notional, curr_notional)` caps sells to held shares.

## 2. Duplicate Execution & Rejection Isolation
- Because `execute_target_weight` computes `delta_notional = target_weight * pre_eq - curr_notional`, calling it twice with the same `target_weight` produces `abs(delta_notional) < min_trade_notional` (`BELOW_MIN_TRADE`), preventing duplicate execution.
- After the Stage 7 repair in `trading_env.py`, `rdec.approved == False` bypasses `execute_target_weight` completely, guaranteeing rejected signals never alter `PortfolioState`.
