# B5 Deterministic Replay Report

## 1. Replay Procedure & Results
Given identical raw/adjusted OHLCV DataFrames, `benchmark_nifty50.parquet`, `context_scaler.json`, and `ppo_selector_hybrid_final.zip`, `HybridSelectorPredictor.predict()` was executed twice (including shuffled input row ordering to verify internal date sorting):
- `RELIANCE@2024-10-15`: `selected_expert = SP-04`, `max_prob_diff = 0.00e+00`
- `TCS@2024-10-15`: `selected_expert = SP-04`, `max_prob_diff = 0.00e+00`
- `INFY@2024-10-15`: `selected_expert = QP-03`, `max_prob_diff = 0.00e+00`

## 2. Nondeterminism Sources Audited
- `DeterministicRiskController.evaluate()` previously used `datetime.now(timezone.utc)` for `StrategySignal.timestamp`; Stage B2+B3 repairs now forward `signal_timestamp` from the bar's `date` in both `HybridStrategySelectorEnv` and `HybridSelectorPredictor`.
- Hardware/BLAS/PyTorch CPU floating-point differences may introduce `< 1e-6` tolerances across platforms, so tests use `abs=1e-6` / `atol=1e-5`.
