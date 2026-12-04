# B2 + B3 Interaction Analysis

## 1. Combined Root-Cause Synthesis
Poor test-split trading outcomes (`seed_42` Sharpe `-1.321`, `seed_777` negative return) stem from a tight **environment–risk–policy interaction** rather than a failure of `DeterministicRiskController`:

1. **Action-Masking vs. Long-Only Enforcement (`75%–93%` of Rejections):**
   - `HybridStrategySelectorEnv.action_masks()` only checks `{k}_valid == 1`. It does **not** mask specialists proposing `proposed_dir == -1` when `current_weight == 0.0` under `allow_short_selling=False`.
   - When PPO selects a specialist with `proposed_dir == -1` while flat, `DeterministicRiskController` correctly rejects it with `SHORT_NOT_ALLOWED`, and `reward_function.py` applies the `-0.05` `w_risk_reject` penalty.
   - Across `7,230` test steps, `SHORT_NOT_ALLOWED` accounts for `3,401 / 4,278` (`79.5%`, Seed 42), `3,817 / 4,099` (`93.1%`, Seed 123), and `2,298 / 3,063` (`75.0%`, Seed 777) rejections.

2. **Market Stress & Drawdown Circuit Breakers:**
   - The remaining `7%–25%` of rejections are `MARKET_STRESS_HALT` (`bench_dd_60 <= -0.14`: `752` in Seed 42, `282` in Seed 123, `680` in Seed 777) and `quant_layer` `max_drawdown_circuit_breaker` (`>= 0.120`: `125` in Seed 42, `85` in Seed 777).

3. **Dummy `StrategySignal` Metadata Blind Spot (Repaired in B2):**
   - Prior to B2 repair, `DeterministicRiskController.evaluate()` hardcoded `symbol="SINGLE_ASSET"`, `strategy_id="meta_rl_selector"`, `estimated_risk=0.20`, `daily_return=0.0`, and wall-clock `timestamp`.
   - Thus `quant_layer` `RiskController.evaluate_order()` was blind to real symbol/specialist provenance and could never trigger `symbol_risk_exceeds_limit` (`> 0.60`) or `daily_loss_limit_breached` (`<= -0.10`) through the wrapper.

## 2. Implications for Future Retraining (Out of Scope for B2+B3)
- Future PPO retraining (not performed here per B2+B3 freeze rules) should consider masking `proposed_dir == -1` when flat (or treating `proposed_dir == -1` when flat as `NO_TRADE` / `HOLD_CASH` before rejection) and aligning `hybrid_training_config.json` (`0.80 / 0.05 / 0.10`) with `RiskConfig`.
