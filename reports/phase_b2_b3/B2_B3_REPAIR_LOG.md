# B2 + B3 Repair Log

All repairs are minimal, backward-compatible, reversible, and preserve PPO checkpoints, `Discrete(9)` action space, `104`-dim observation space, reward function, `RiskConfig()` defaults (`0.95 / 0.06 / 0.12`), frozen configs/scalers, Quant specialists, ML V2 models, and historical datasets.

## 1. `meta_rl/environment/risk_controller.py`
- Added `RiskConfig.from_training_config(config_path)` to load `execution_and_risk` overrides from `hybrid_training_config.json` without altering `RiskConfig()` defaults.
- Added fail-closed validation in `DeterministicRiskController.evaluate()` for:
  - `proposed_direction not in (-1, 0, 1)` (fixes `invalid_direction_99` previously returning `APPROVED`).
  - Non-finite `expected_return`, `estimated_risk`, `confidence`, `daily_return`, or out-of-range `estimated_risk < 0.0` / `not (0.0 <= confidence <= 1.0)`.
- Extended `DeterministicRiskController.evaluate()` with optional parameters (`strategy_id`, `expected_return`, `estimated_risk`, `confidence`, `holding_period`, `daily_return`, `signal_timestamp`) and forwarded them into `StrategySignal(...)` and `self._quant_rc.evaluate_order(...)`.

## 2. `meta_rl/environment/trading_env.py`
- Updated `HybridStrategySelectorEnv.step()` to pass `symbol=self._cur_sym`, `strategy_id=ACTION_SPACE_MAPPING[action]`, `expected_return`, `confidence`, and `signal_timestamp=pd.Timestamp(row["date"]).to_pydatetime()` to `self.risk_ctrl.evaluate(...)`.

## 3. `meta_rl/inference/predictor.py`
- Updated `HybridSelectorPredictor.predict()` to pass `symbol=symbol`, `strategy_id=sel_name`, `expected_return`, `confidence`, and `signal_timestamp=pd.Timestamp(last["date"]).to_pydatetime()` to `self.risk_ctrl.evaluate(...)`.

## 4. `meta_rl/tests/test_b2_b3_suite.py`
- Added 23 regression and integration tests covering `RiskConfig`, `StrategySignal` metadata propagation, fail-closed input validation, forced exits, `quant_layer` circuit breakers, and `HybridStrategySelectorEnv` / `HybridSelectorPredictor` integration.
