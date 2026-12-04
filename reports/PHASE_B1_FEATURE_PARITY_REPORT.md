# PHASE B1 — TRAINING–SERVING FEATURE PARITY REPORT (`causal_trail_ret_20`)

**Date:** 2026-12-04  
**Workspace:** `D:\06_MetaRL` (`main` @ `cb224d0bbad1cfff6f8886b1ff580fae0cc0ac96`)  
**Python Environment:** `D:\06_MetaRL\.venv311\Scripts\python.exe` (`Python 3.11.15`)  
**Final Decision:** **`COMPLETE`** — feature parity implemented and all required tests pass.

---

## 1. Original Feature Definition
In `meta_rl/data/oof_experience_generator.py` (lines 170–172, 427–437):
- `exec_ret_1d[k] = clip(adj_open[k+2] / adj_open[k+1] - 1.0, -0.30, 0.30)` (decimal 1-bar open-to-open return).
- `cf_ret_1d_{s}[k] = (1.0 if proposed_dir[k] > 0 else 0.0) * exec_ret_1d[k]` (counterfactual long-only 1-bar return).
- `causal_trail_ret_20_{s}[t] = mean(cf_ret_1d_{s}[t - 21 .. t - 2])` with `min_periods=5` and `fillna(0.0)` (decimal return units).
- **Why `lag=2` (`shift(2)`):** At decision bar `t` close, `exec_ret_1d[t-1]` depends on `adj_open[t+1]` (future), whereas `exec_ret_1d[t-2]` uses `adj_open[t] / adj_open[t-1] - 1.0` (100% known at bar `t`).

## 2. Training Pipeline Trace
`HybridStrategySelectorEnv._build_obs()` (`meta_rl/environment/trading_env.py:183`) reads `causal_trail_ret_20_{k}` from the experience DataFrame, scales to percentage points, and clips:
`float(np.clip(row.get(f"causal_trail_ret_20_{k}", 0.0) * 100.0, -5.0, 5.0))`
Exact indices in the `104`-dim observation (`build_observation_schema()`): **`[45, 52, 59, 66, 73, 80, 87, 94]`** (slot `+4` of each 7-feature expert block starting at index `41`).

## 3. Inference Pipeline Trace & 4. Root Cause
`HybridSelectorPredictor.predict()` (`meta_rl/inference/predictor.py:135` prior to repair) hardcoded `0.0` in slot `+4` for all 8 directional experts instead of computing `causal_trail_ret_20` from `stock_df`.

## 5. Causal Feature Design
Added shared pure functions in `meta_rl/data/oof_experience_generator.py`:
- `compute_causal_trail_ret_20_series(proposed_dir, exec_ret_1d, window=20, min_periods=5, lag=2)` — used per symbol in `generate_hybrid_experience_dataset()`.
- `compute_causal_trail_ret_20_at_last(adj_open, proposed_dir, window=20, min_periods=5, lag=2)` — point-in-time scalar calculator for `HybridSelectorPredictor`.
In `meta_rl/inference/predictor.py`:
- `s` and `b` are sorted and deduplicated by `date` (`keep="last"`).
- `_compute_causal_trail_rets()` evaluates the 20 trailing bars (`t-21 .. t-2`) for `QP-01..04` (`adp.predict()`) and `SP-01..04` (`apply_preprocessor()` + batched `model.predict_batch()`), or uses an optional `expert_dir_history` dict if supplied, then calls `compute_causal_trail_ret_20_at_last()` and applies `np.clip(val * 100.0, -5.0, 5.0)`.

## 6. Files Modified & 7. Tests Added
- **Modified:** `meta_rl/data/oof_experience_generator.py`, `meta_rl/inference/predictor.py`
- **Tests Added:** `meta_rl/tests/test_feature_parity.py` (9 unit & integration tests covering Scenarios A–I).

## 8. Test Results (`.venv311`, `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`, `-p no:cacheprovider`)
| Suite | Exit | Result | Notes |
|---|---:|---|---|
| `meta_rl/tests/test_feature_parity.py` | `0` | **9 passed in 27.44s** | All scenarios A–I pass; `test_H` verifies all 8 experts match `hybrid_experience_eval30.parquet` within `1e-5` on `RELIANCE` (`test` split `iloc[30]`). |
| `meta_rl/tests/test_meta_rl_suite.py` | `0` | **7 passed in 19.71s** | Verified in `task-599` (prior to 2-line test-only edit in `test_feature_parity.py`). |
| `trained_agents_v2/tests/test_v2_suite.py` | `0` | **8 passed** | Verified in `task-599`. |

## 9. Future-Leakage & 10. Observation Dimension Verification
- **Future Leakage (`test_E_future_data_leakage_guard`):** Corrupting prices strictly after bar `t` (`ao[21:] = 9999.0`) produces identical `causal_trail_ret_20` at `t=20`.
- **Observation Dimension (`test_observation_schema_indices_104`):** Remains exact `104` dimensions with slots `[45, 52, 59, 66, 73, 80, 87, 94]`.

## 11. Frozen Checkpoint Compatibility & 12. Before/After Comparison
- No changes to checkpoint, `frozen_selector_config.json`, `context_scaler.json`, or `RiskController`.
- **Diagnostic Comparison on `RELIANCE` (`v2_panel_master.parquet`, `2026-10-23`):**
  - **Before (hardcoded `0.0`):** `selected_expert = "QP-03"`, `final_action = "HOLD"`, `selection_probabilities`: `QP-01=0.101405`, `QP-02=0.098829`, `QP-03=0.151585`, `QP-04=0.088429`, `SP-01=0.122157`, `SP-02=0.099256`, `SP-03=0.106627`, `SP-04=0.115440`, `NO_TRADE=0.116272`.
  - **After (causal parity):** `selected_expert = "QP-03"`, `final_action = "HOLD"`, `selection_probabilities`: `QP-01=0.101691`, `QP-02=0.098683`, `QP-03=0.151499`, `QP-04=0.088961`, `SP-01=0.121857`, `SP-02=0.099343`, `SP-03=0.106709`, `SP-04=0.115113`, `NO_TRADE=0.116144`.

## 13. Remaining Limitations & Protected Artifact Integrity
- **Protected Hashes Verified Unchanged:** `ppo_selector_hybrid_final.zip` (`C98F83B5...`), `ppo_selector_ml_only_diagnostic.zip` (`D5B44A5B...`), `frozen_selector_config.json` (`B8CA2824...`), `context_scaler.json` (`DAF825C4...`), `indian-market-historical-ohlcv.csv` (`868B36E4...`), `hybrid_experience_eval30.parquet` (`11E980C8...`).
- **Limitation:** When `expert_dir_history` is not passed, `HybridSelectorPredictor.predict()` runs 20 historical slices per Quant expert (~`1.75s` per call); for high-frequency/batch serving in Phase B2/Rust integration, callers can pass cached `expert_dir_history`.
- **Recommendation for B2:** Reconcile `RiskConfig` defaults (`0.95/0.06/0.12` in `risk_controller.py` vs `0.80/0.05/0.10` in `hybrid_training_config.json`) and pass real `StrategySignal` metadata to `quant_layer`'s `RiskController`.
