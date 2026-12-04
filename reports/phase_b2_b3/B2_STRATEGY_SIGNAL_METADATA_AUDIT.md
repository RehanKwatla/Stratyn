# B2 StrategySignal Metadata Provenance Audit

## 1. Pre-Repair Defect
Inside `DeterministicRiskController.evaluate()` (`meta_rl/environment/risk_controller.py`), when delegating new `BUY` entries to `quant_layer`'s `RiskController.evaluate_order()`, the wrapper constructed a hardcoded `StrategySignal` with dummy metadata:
- `strategy_id="meta_rl_selector"` (did not identify the selected specialist)
- `symbol="SINGLE_ASSET"` (neither `trading_env.py` nor `predictor.py` passed the active symbol)
- `timestamp=datetime.now(timezone.utc)` (wall-clock time instead of bar/signal date)
- `expected_return=0.01`, `estimated_risk=0.20`, `confidence=0.80`, `holding_period=5`
- `daily_return=0.0`

### Impact
Because `estimated_risk=0.20` (always `< RiskLimitsConfig.max_symbol_risk=0.60`) and `daily_return=0.0` (always `> -daily_loss_limit=-0.10`), `quant_layer` `RiskController.evaluate_order()` could never trigger `symbol_risk_exceeds_limit` or `daily_loss_limit_breached` from `DeterministicRiskController.evaluate()`.

## 2. Repair Implemented
1. **`meta_rl/environment/risk_controller.py`:** Extended `DeterministicRiskController.evaluate()` with backward-compatible optional parameters: `strategy_id`, `expected_return`, `estimated_risk`, `confidence`, `holding_period`, `daily_return`, and `signal_timestamp`, and forwarded them into `StrategySignal(...)` and `self._quant_rc.evaluate_order(...)`.
2. **`meta_rl/environment/trading_env.py`:** Updated `HybridStrategySelectorEnv.step()` to forward `symbol=self._cur_sym`, `strategy_id=ACTION_SPACE_MAPPING[action]`, `expected_return`, `confidence`, and `signal_timestamp=pd.Timestamp(row["date"]).to_pydatetime()`.
3. **`meta_rl/inference/predictor.py`:** Updated `HybridSelectorPredictor.predict()` to forward `symbol`, `strategy_id=sel_name`, `expected_return`, `confidence`, and `signal_timestamp=pd.Timestamp(last["date"]).to_pydatetime()`.
4. **Environment Preservation Note:** `estimated_risk` was kept at default `0.20` in `trading_env.py` and `predictor.py` to preserve exact training-serving parity and frozen PPO evaluation semantics (`sp_05_volatility_forecast` ranges from `0.146` to `0.909`, with `1,298` rows exceeding `0.60` in `hybrid_experience_eval30.parquet`). Callers/tests can pass `estimated_risk` and `daily_return` explicitly to enforce those circuit breakers.
