# B4 Execution Architecture Audit

## 1. Execution Pipeline Reconstruction
```
MaskablePPO (Discrete(9))
  │  action ∈ {0..7: QP-01..SP-04, 8: NO_TRADE}
  ▼
HybridStrategySelectorEnv.step() [meta_rl/environment/trading_env.py]
  │  reads {k}_proposed_dir, {k}_confidence, {k}_expected_return
  │  computes prop_weight = max_position_weight * max(0.35, prop_conf) if prop_dir > 0 else 0.0
  ▼
DeterministicRiskController.evaluate() [meta_rl/environment/risk_controller.py]
  │  delegates BUY entries to quant_layer RiskController.evaluate_order()
  │  returns RiskDecision(approved, approved_target_weight, action_taken, reasons)
  ▼  (only if rdec.approved == True; skipped if False -> RISK_REJECTED)
DeliveryExecutionEngine.execute_target_weight() [meta_rl/environment/execution_engine.py]
  │  fills at fill_next = row["next_open"], cost_rate = 15 bps (0.0015), min_trade_notional = 100.0
  │  mutates PortfolioState (cash, shares, avg_entry_price, realized_pnl)
  ▼
PortfolioState.update_mark(next2_open) [meta_rl/environment/portfolio_manager.py]
  │  updates peak_equity, last_equity, holding_bars
  ▼
compute_step_reward() + info dict [meta_rl/environment/reward_function.py]
```

## 2. Verified Execution Assumptions
- **Execution Price:** `row["next_open"]` (`t+1` open).
- **Marking Price:** `row["next2_open"]` (`t+2` open; falls back to `fill_next` if non-finite).
- **Transaction Cost:** `oneway_cost_bps = 15.0` (`cost_rate = 0.0015`, 30 bps round-trip).
- **Minimum Notional:** `min_trade_notional = 100.0`.
- **OMS / Trade Ledger:** No persistent OMS/ledger exists; state transitions are implicit per step and logged in `env.episode_history`.

## 3. Defects Found & Repaired
1. `DeliveryExecutionEngine.execute_target_weight()` previously allowed `fill_price = inf` (corrupting `cash` to `NaN`) and `target_weight = NaN` (silently clamping to `1.0` via Python `min(1.0, nan) == 1.0`). Fixed with `math.isfinite()` guards.
2. `PortfolioState.update_mark()` previously corrupted `last_equity` to `NaN` on non-finite `mark_price`. Fixed with `math.isfinite()` + `> 0.0` guard.
3. `HybridStrategySelectorEnv.step()` previously called `execute_target_weight` even when `rdec.approved == False`. Fixed to skip executor and emit `ExecutionResult(..., reason="RISK_REJECTED")`.
