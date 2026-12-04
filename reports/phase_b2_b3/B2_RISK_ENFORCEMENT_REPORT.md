# B2 Risk Enforcement & Fail-Closed Audit Report

## 1. Authentic Quant RiskController Delegation
- Verified `DeterministicRiskController.using_authentic_quant_risk == True` in `.venv311` (`Python 3.11.15`).
- Verified `quant_layer` `RiskController.evaluate_order()` enforces:
  1. `invalid_signal` (`not signal.valid`)
  2. `short_selling_prohibited_by_risk_controller`
  3. `symbol_risk_exceeds_limit` (`signal.estimated_risk > 0.60`)
  4. `max_drawdown_circuit_breaker` (`current_drawdown >= 0.12`)
  5. `daily_loss_limit_breached` (`daily_return <= -0.10`)
  6. Single-symbol cap, gross exposure/cash reserve, sector concentration, and correlated exposure checks.

## 2. Fail-Closed Probe Results (Before vs. After Repair)
| Probe | Before Repair | After Repair |
| --- | --- | --- |
| `normal_long_entry` | `APPROVED` (`QUANT_RC_APPROVED`) | `APPROVED` (`QUANT_RC_APPROVED`) |
| `nan_proposed_weight` | `REJECTED` (`FAIL_CLOSED_INVALID_INPUT`) | `REJECTED` (`FAIL_CLOSED_INVALID_INPUT`) |
| `inf_proposed_weight` | `REJECTED` (`FAIL_CLOSED_INVALID_INPUT`) | `REJECTED` (`FAIL_CLOSED_INVALID_INPUT`) |
| `nan_drawdown` | `REJECTED` (`FAIL_CLOSED_INVALID_INPUT`) | `REJECTED` (`FAIL_CLOSED_INVALID_INPUT`) |
| `nan_bench_dd` | `REJECTED` (`FAIL_CLOSED_INVALID_INPUT`) | `REJECTED` (`FAIL_CLOSED_INVALID_INPUT`) |
| `nan_unr_pnl_when_holding` | `REJECTED` (`FAIL_CLOSED_INVALID_INPUT`) | `REJECTED` (`FAIL_CLOSED_INVALID_INPUT`) |
| `invalid_market_data` | `REJECTED` (`FAIL_CLOSED_INVALID_INPUT`) | `REJECTED` (`FAIL_CLOSED_INVALID_INPUT`) |
| `short_when_flat` | `REJECTED` (`SHORT_NOT_ALLOWED`) | `REJECTED` (`SHORT_NOT_ALLOWED`) |
| `invalid_direction_99` | **DEFECT:** `APPROVED` (`QUANT_RC_APPROVED`) | **FIXED:** `REJECTED` (`FAIL_CLOSED_INVALID_INPUT`) |
| `no_trade_flat` | `HOLD_CASH` (`KEEP_CURRENT_STATE`) | `HOLD_CASH` (`KEEP_CURRENT_STATE`) |
| `no_trade_holding` | `APPROVED` (`KEEP_CURRENT_STATE`) | `APPROVED` (`KEEP_CURRENT_STATE`) |
| `estimated_risk=-0.05` / `confidence=1.5` / `NaN` metadata | Not validated | **FIXED:** `REJECTED` (`FAIL_CLOSED_INVALID_INPUT`) |
