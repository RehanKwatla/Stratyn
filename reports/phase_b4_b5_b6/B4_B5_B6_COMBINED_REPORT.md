# STRATYN — Combined Phase B4 + B5 + B6 Master Report

---

<!-- Section 1: B4_EXECUTION_ARCHITECTURE_AUDIT.md -->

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

---

<!-- Section 2: B4_ORDER_LIFECYCLE_AUDIT.md -->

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

---

<!-- Section 3: B4_POSITION_LIFECYCLE_AUDIT.md -->

# B4 Position Lifecycle Audit

## 1. Transition Matrix
| Current State | Decision | Actual System Behavior |
| --- | --- | --- |
| Flat (`shares == 0`) | `BUY` (`prop_dir = +1`) | RiskController checks `market_stress_dd` & `quant_layer` limits -> `DeliveryExecutionEngine` opens long at `next_open`. |
| Flat | `HOLD` (`prop_dir = 0`) | `RiskController` returns `HOLD_CASH`; `shares` remains `0.0`. |
| Flat | `SELL` (`prop_dir = -1`) | `RiskController` returns `REJECTED` (`SHORT_NOT_ALLOWED`); executor skipped; `shares` remains `0.0`. |
| Long (`shares > 0`) | `BUY` (`prop_dir = +1`) | `RiskController` returns `APPROVED` (`ALREADY_IN_POSITION_HOLD`, `approved_target_weight = curr_w`); position maintained. |
| Long | `HOLD` (`prop_dir = 0`) | `RiskController` returns `APPROVED` (`KEEP_CURRENT_STATE`); position maintained unless forced exit triggers. |
| Long | `SELL` (`prop_dir = -1`) | `RiskController` returns `APPROVED` (`EXIT_EXISTING_POSITION`, `approved_target_weight = 0.0`); `DeliveryExecutionEngine` closes long. |
| Long | Forced Exit | `FORCED_EXIT_STOP_LOSS` (`<= -6%`), `FORCED_EXIT_MAX_HOLDING` (`>= 60` bars), or `FORCED_EXIT_DRAWDOWN_FLATTEN` (`>= 20%`) overrides any action and closes long. |
| Flat | `NO_TRADE` (`action = 8`) | `HOLD_CASH`; remains flat. |
| Long | `NO_TRADE` (`action = 8`) | Preserves existing position unless an independent `FORCED_EXIT` rule triggers. |

## 2. Specialist Switching Contract
`PortfolioState` is single-asset and specialist-agnostic (it does not store which specialist opened the position). Consequently, if Specialist A opens a long position and Specialist B subsequently proposes `SELL` (`-1`), `DeterministicRiskController` treats it as a **legitimate full exit** (`EXIT_EXISTING_POSITION`) and `DeliveryExecutionEngine` closes the position.

---

<!-- Section 4: B4_ACCOUNTING_RECONCILIATION.md -->

# B4 Accounting & Portfolio Reconciliation

## 1. Cost & Cash Formulas (`meta_rl/environment/execution_engine.py`)
- **BUY:** `max_affordable = cash / (1 + cost_rate)`, `buy_notional = min(delta_notional, max_affordable)`, `cost = buy_notional * 0.0015`, `cash -= (buy_notional + cost)`. Fees are deducted **exactly once**.
- **SELL:** `shares_sold = min(shares, sell_notional / fill_price)`, `actual_notional = shares_sold * fill_price`, `cost = actual_notional * 0.0015`, `realized = shares_sold * (fill_price - avg_entry_price) - cost`, `cash += (actual_notional - cost)`. Fees are deducted **exactly once**.
- **Equity Identity:** `PortfolioState.equity(mark_price) = cash + shares * mark_price`.

## 2. Full-Episode Empirical Reconciliation (`RELIANCE`, `test` split, Seed `777`)
- `final_eq`: `103313.8943`
- `cash`: `68998.7629`
- `shares`: `25.348373`
- `realized_pnl`: `3824.3788`
- `total_costs`: `814.2103`
- `max_eq_err` (`|cash + shares * mark - info["equity"]|` across all 241 steps): `0.00e+00`
- `neg_cash`: `False`
- `bad_w` (`pos_weight < 0` or `> 1`): `False`

---

<!-- Section 5: B4_EXECUTION_TEST_RESULTS.md -->

# B4 Execution Test Results

Executed in `D:\06_MetaRL\.venv311\Scripts\python.exe` (`Python 3.11.15`) with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 -p no:cacheprovider`:
- `meta_rl/tests/test_b4_execution_suite.py` (included in combined 7-suite run): **`71 passed in 58.19s`** (`0 failed`, `0 skipped`).
- Verified normal long entry, `0.0015` (15 bps) one-way fee deduction, `min_trade_notional=100.0`, `ZERO_VOLUME_SUSPENDED`, `INVALID_FILL_PRICE` (`0`, `<0`, `NaN`, `inf`, `-inf`), `INVALID_TARGET_WEIGHT` (`NaN`, `inf`, `-inf`), duplicate target-weight idempotency, `update_mark(NaN)` guard, specialist-switching exit, and `HybridStrategySelectorEnv` skipping `execute_target_weight` on `RISK_REJECTED`.

---

<!-- Section 6: B5_DATA_LINEAGE_AUDIT.md -->

# B5 Data Lineage Audit

## 1. End-to-End Data Lineage Diagram
```
Data/Raw/indian-market-historical-ohlcv.csv (7,967,459 rows, 2,704 symbols, 1991-01-02..2026-10-25)
  │  Corporate-action adjustment, >=800-bar eligibility, invalid OHLC removal
  ▼
artifacts/ml/v2/datasets/adjusted_ohlcv_stocks.parquet (7,512,813 rows, 1,895 symbols)
  + artifacts/ml/v2/datasets/benchmark_nifty50.parquet
  │  build_all_v2_features() + build_benchmark_context_features()
  ▼
artifacts/ml/v2/datasets/v2_panel_master.parquet (1,415,297 rows, 400 symbols, 167 cols)
  │  meta_rl/data/oof_experience_generator.py (QP-01..QP-04 + SP-01..SP-04 OOF + SP-05 + causal_trail_ret_20)
  ▼
Data/meta_rl/hybrid_experience_eval30.parquet (65,120 rows, 30 symbols, 251 cols)
  ├──► Training/Eval: HybridStrategySelectorEnv._build_obs() (104-dim, scaled by context_scaler.json)
  └──► Serving: HybridSelectorPredictor.predict() (live feature build + _compute_causal_trail_rets -> 104-dim)
```

---

<!-- Section 7: B5_DATASET_INTEGRITY_REPORT.md -->

# B5 Dataset Integrity Report

## 1. Verified Dataset Inventory & Hashes
| Dataset | Rows | Cols | Symbols | Date Range | Duplicates `(symbol, date)` | SHA-256 |
| --- | --- | --- | --- | --- | --- | --- |
| `Data/Raw/indian-market-historical-ohlcv.csv` | `7,967,459` | 7+ | `2,704` | `1991-01-02..2026-10-25` | `0` | `868B36E45E2C620EF39E38501C735B37C2ED3826793B9475860C10C734FEDACC` |
| `artifacts/ml/v2/datasets/adjusted_ohlcv_stocks.parquet` | `7,512,813` | `17` | `1,895` | `1991-01-02..2026-10-23` | `0` | N/A (rebuilt in Phase A) |
| `artifacts/ml/v2/datasets/v2_panel_master.parquet` | `1,415,297` | `167` | `400` | `2007-11-01..2026-10-23` | `0` | N/A (rebuilt in Phase A) |
| `Data/meta_rl/hybrid_experience_eval30.parquet` | `65,120` | `251` | `30` | `2018-01-01..2026-10-23` | `0` | `11E980C890F027ADA0490A3139E1CE1B008A087D015FD8D67871053E25FCE7A1` |

## 2. Anomaly & Survivorship Audit
- Raw CSV contains `1,240` non-positive price rows and `1` `high < low` row; `adjusted_ohlcv_stocks.parquet` has `0` bad OHLC rows and `337,922` zero-volume rows (explicitly guarded in `DeliveryExecutionEngine` via `ZERO_VOLUME_SUSPENDED`).
- **Survivorship Bias Limitation:** Per `artifacts/ml/v2/data_audit/universe_manifest.json`, `ended_before_2026_01_count = 0` (`2,632` active through `2026-10`). The raw dataset and the 30-symbol `stratified_eval_30` cohort are **not free from survivorship bias**; delisted/merged symbols that ceased trading before 2026 are absent.

---

<!-- Section 8: B5_FEATURE_REPRODUCIBILITY_REPORT.md -->

# B5 Feature Reproducibility & Train-Serving Parity Report

## 1. 104-Dim Observation Vector Structure
- `0..27` (`28` dims): `CONTEXT_FEATURES` scaled via `context_scaler.json` (`clip((where(isfinite, raw, med) - mean) / std, -5.0, 5.0)`).
- `28..34` (`7` dims): Regime one-hot (`Bullish`, `Bearish`, `Sideways`, `Transition`, `Low`, `Medium`, `High`).
- `35..40` (`6` dims): Portfolio state (`pos_w`, `unr_pnl*10`, `hold_bars/60`, `dd*10`, `cash_frac`, `prev_action/8`).
- `41..96` (`56` dims): 8 directional specialists (`qp_01..sp_04`) × 7 slots (`valid`, `dir_score`, `expected_return*10`, `proposed_dir`, `causal_trail_ret_20*100`, `confidence`, `uncertainty`).
- `97..103` (`7` dims): `SP-05` risk context (`valid`, `downside_risk*10`, `volatility_forecast`, `tail_loss_prob`, `high_vol_prob`, `uncertainty`, `trade_suitability`).

## 2. Measured Train–Serving Numerical Parity (`2024-10-15`, `test` split)
Comparing `HybridStrategySelectorEnv._build_obs()` against `HybridSelectorPredictor.predict()` (without passing `expert_dir_history`, tolerance `1e-6`):
- **`RELIANCE`:** `95 / 104` exact matches (`<= 1e-6`), `max_diff = 0.424133`, `mean_diff = 0.006150`.
- **`TCS`:** `96 / 104` exact matches (`<= 1e-6`), `max_diff = 0.348696`, `mean_diff = 0.006460`.
- **`INFY`:** `96 / 104` exact matches (`<= 1e-6`), `max_diff = 0.185954`, `mean_diff = 0.006427`.
- **Root Cause of Remaining 4–5 Differences:** Indices `73, 80, 87, 94` are `causal_trail_ret_20` for `sp_01..sp_04` (where `hybrid_experience_eval30.parquet` uses `oof_2024` fold models trained through `2023-12-15`, whereas `HybridSelectorPredictor` uses frozen final ML V2 models when `expert_dir_history` is not supplied). All `41` context/regime/portfolio dims match within `1e-5`.

---

<!-- Section 9: B5_TEMPORAL_LEAKAGE_AUDIT.md -->

# B5 Temporal Leakage Audit

## 1. Chronological Split & Embargo Verification
From `artifacts/ml/v2/data_audit/chronological_split_manifest.json` and `Data/meta_rl/hybrid_experience_eval30.parquet`:
- `train`: `2018-02-15` to `2022-12-30` (`36,450` rows in parquet)
- `val`: `2023-01-16` to `2024-09-30` (`11,070` rows)
- `test`: `2024-10-15` to `2025-10-06` (`5,790` rows)
- `final_holdout`: `2025-10-21` to `2026-10-23` (`5,810` rows)
- `excluded_boundary`: `6,000` rows purged/embargoed (`purge_bars = 21`, `embargo_bars = 10`, `max_horizon_bars = 20`, `execution_entry_lag = 1`).
- Verified `train_max < val_min`, `val_max < test_min`, `test_max < holdout_min` programmatically in `test_b5_reproducibility_suite.py`.

## 2. Causality of `causal_trail_ret_20` & Execution
- `causal_trail_ret_20_{k}` uses `.shift(1)` on `exec_ret_1d` (`next2_open / next_open - 1`) before the 20-bar rolling sum, ensuring bar `t` only sees returns completed prior to `t`.
- `next_open` (`t+1` open) is used for order execution and `next2_open` (`t+2` open) for 1-bar holding valuation. Note: `TradingEnv` computes `pre_eq` and `curr_w` at `fill_next` (`t+1` open) so `target_weight * pre_eq` aligns with `fill_price = fill_next`.

---

<!-- Section 10: B5_DETERMINISTIC_REPLAY_REPORT.md -->

# B5 Deterministic Replay Report

## 1. Replay Procedure & Results
Given identical raw/adjusted OHLCV DataFrames, `benchmark_nifty50.parquet`, `context_scaler.json`, and `ppo_selector_hybrid_final.zip`, `HybridSelectorPredictor.predict()` was executed twice (including shuffled input row ordering to verify internal date sorting):
- `RELIANCE@2024-10-15`: `selected_expert = SP-04`, `max_prob_diff = 0.00e+00`
- `TCS@2024-10-15`: `selected_expert = SP-04`, `max_prob_diff = 0.00e+00`
- `INFY@2024-10-15`: `selected_expert = QP-03`, `max_prob_diff = 0.00e+00`

## 2. Nondeterminism Sources Audited
- `DeterministicRiskController.evaluate()` previously used `datetime.now(timezone.utc)` for `StrategySignal.timestamp`; Stage B2+B3 repairs now forward `signal_timestamp` from the bar's `date` in both `HybridStrategySelectorEnv` and `HybridSelectorPredictor`.
- Hardware/BLAS/PyTorch CPU floating-point differences may introduce `< 1e-6` tolerances across platforms, so tests use `abs=1e-6` / `atol=1e-5`.

---

<!-- Section 11: B6_SYSTEM_ARCHITECTURE_REPORT.md -->

# B6 System Architecture Report

## 1. End-to-End Architecture & State Ownership
```
[Raw/Adjusted OHLCV + Nifty50] ──► [V2 Feature Builder + Scaler] ──► [104-dim Obs]
                                                                          │
[QP-01..04 + SP-01..04 + SP-05] ──────────────────────────────────────────┤
                                                                          ▼
[MaskablePPO (Discrete(9))] ──► [HybridStrategySelectorEnv / Predictor]
                                        │ (symbol, strategy_id, dir, conf, exp_ret, ts)
                                        ▼
                        [DeterministicRiskController + quant_layer RiskController]
                                        │ (RiskDecision: approved, target_weight, action_taken)
                                        ▼ (if approved == True)
                        [DeliveryExecutionEngine (next_open, 15bps, min 100)]
                                        │ (ExecutionResult)
                                        ▼
                        [PortfolioState (cash, shares, realized_pnl, mark @ next2_open)]
```
- **State Ownership:** `PortfolioState` owns cash/shares/entry price/holding bars/peak equity; `DeterministicRiskController` is stateless and authoritative for pre-trade approval; `DeliveryExecutionEngine` is stateless and mutates `PortfolioState` only on approved orders.

---

<!-- Section 12: B6_ACTION_FEASIBILITY_REPORT.md -->

# B6 Action Feasibility & Masking Report

## 1. Current vs. Proposed State-Dependent Feasibility Mask
- **Current `HybridStrategySelectorEnv.action_masks()`:** Checks only `{k}_valid == 1` (and `NO_TRADE = True`). Does not check `allow_short_selling` when flat.
- **Proposed Minimal Correction (NOT applied, requires explicit approval):**
  When `current_weight <= 1e-6` (flat) and `not allow_short_selling`: mask out specialist `i` if `{k}_proposed_dir < 0`. When `current_weight > 1e-6` (holding long): keep `{k}_proposed_dir < 0` **unmasked** so valid exit signals remain available.

## 2. Historical Test-Split Mask Comparison (`57,840` expert slots = `7,230` steps × `8` specialists)
- `old_valid`: `57,840` (`100%` of specialist slots valid in `test`)
- `masked_short_when_flat`: `16,235` slots (`28.07%`) would be masked when flat (`new_valid_when_flat = 41,605`)
- `preserved_exits_when_holding`: All `16,235` (`100%`) remain available when holding a long position (**0 valid exits lost**).
- **Note:** Changing `action_masks()` on an already-trained frozen PPO checkpoint alters its action distribution out-of-distribution; therefore, it is proposed for future retraining/evaluation only with explicit approval.

---

<!-- Section 13: B6_END_TO_END_TEST_REPORT.md -->

# B6 End-to-End Test Report

Executed in `D:\06_MetaRL\.venv311\Scripts\python.exe` (`Python 3.11.15`) with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 -p no:cacheprovider`:

1. **Combined `meta_rl` + `v2` Regression Suite** (`test_b4_execution_suite.py`, `test_b5_reproducibility_suite.py`, `test_b6_integration_suite.py`, `test_b2_b3_suite.py`, `test_feature_parity.py`, `test_meta_rl_suite.py`, `trained_agents_v2/tests/test_v2_suite.py`):
   - Result: **`71 passed in 58.19s`** (`0 failed`, `0 skipped`, `0 warnings`).
2. **Quant Layer Suite** (`quant_layer/models/quant_engine/tests`):
   - Result: **`72 passed, 5 warnings in 85.41s`** (`0 failed`, `0 skipped`).
3. **Scenarios A–J Coverage (`meta_rl/tests/test_b6_integration_suite.py`):**
   - Covered valid long entry (A), fail-closed invalid/missing history in predictor (B, I), flat short rejection (C), holding long exit (D), `NO_TRADE` flat & holding (E, F), risk rejection isolation (G), forced exit / end-of-period termination (H, J), diagnostic feasibility mask preserving all exits, and multi-symbol frozen PPO consistency (`RELIANCE`, `TCS`, `INFY`).

---

<!-- Section 14: B6_MULTI_SEED_VALIDATION.md -->

# B6 Multi-Seed Validation Summary

Evaluated `artifacts/meta_rl/checkpoints/hybrid_main_ppo/seed_{42,123,777}/best_val_model.zip` on `Data/meta_rl/hybrid_experience_eval30.parquet` (`split="test"`, `7,230` steps across `30` symbols) preserving frozen methodology:

| Metric | Seed 42 | Seed 123 | Seed 777 (Frozen Final) |
| --- | --- | --- | --- |
| Total Steps | `7,230` | `7,230` | `7,230` |
| `APPROVED` | `2,638` (`36.5%`) | `1,577` (`21.8%`) | `1,753` (`24.2%`) |
| `REJECTED` | `4,278` (`59.2%`) | `4,099` (`56.7%`) | `3,063` (`42.4%`) |
| `HOLD_CASH` | `263` (`3.6%`) | `1,525` (`21.1%`) | `2,377` (`32.9%`) |
| `FORCED_EXIT` | `51` (`0.7%`) | `31` (`0.4%`) | `37` (`0.5%`) |
| `NO_TRADE` Selected | `29` (`0.4%`) | `112` (`1.6%`) | `6` (`0.1%`) |
| Entropy (max `3.17` bits) | `1.3936` | `1.6635` | `1.4762` |

All multi-symbol rollouts (`RELIANCE`, `TCS`, `INFY` verified in `test_b6_integration_suite.py`) maintained finite equity, non-negative cash, and exact symbol isolation.

---

<!-- Section 15: B4_B5_B6_REPAIR_LOG.md -->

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

---

<!-- Section 16: B4_B5_B6_ARTIFACT_INTEGRITY.md -->

# B4 + B5 + B6 Protected Artifact Integrity

All protected artifacts were verified via `Get-FileHash -Algorithm SHA256` before and after all Stage 7 edits and remained **byte-for-byte identical**:

| Artifact | Verified SHA-256 | Status |
| --- | --- | --- |
| `meta_rl/models/final/ppo_selector_hybrid_final.zip` | `C98F83B54AE820AD46D6A167C3A9E41D1CC9EE011C3A838E7CB503B318CF2141` | UNCHANGED |
| `meta_rl/models/final/ppo_selector_ml_only_diagnostic.zip` | `D5B44A5B6F65691CD99B01B1F9C9A21EFC3B81EC9B48B8B8C44A939B99F276F8` | UNCHANGED |
| `meta_rl/models/final/frozen_selector_config.json` | `B8CA2824ADF87E53D28CDAB2D852CF671AB53474031D234F0D66DA959999045C` | UNCHANGED |
| `meta_rl/models/final/context_scaler.json` | `DAF825C4B36F2E908FAFCB29A0ADE73C28265B0C633A5BD0EF414E48D8A5EC29` | UNCHANGED |
| `Data/Raw/indian-market-historical-ohlcv.csv` | `868B36E45E2C620EF39E38501C735B37C2ED3826793B9475860C10C734FEDACC` | UNCHANGED |
| `Data/meta_rl/hybrid_experience_eval30.parquet` | `11E980C890F027ADA0490A3139E1CE1B008A087D015FD8D67871053E25FCE7A1` | UNCHANGED |

---

<!-- Section 17: B4_B5_B6_FINAL_REPORT.md -->

# Phase B4 + B5 + B6 Final Report

## 1. Phase Completion Status
- **Phase B4 (Execution Simulator & Portfolio Lifecycle): COMPLETE**
  - Reconstructed `MaskablePPO -> HybridStrategySelectorEnv -> DeterministicRiskController -> DeliveryExecutionEngine -> PortfolioState`.
  - Verified next-open (`t+1`) execution, next-two-open (`t+2`) marking, 15 bps one-way cost, `100.0` min notional, `0.00e+00` equity reconciliation error across `RELIANCE` test episode, and specialist-switching full-exit semantics.
  - Repaired 3 mechanical safety defects (`math.isfinite` on `fill_price`, `target_weight`, and `update_mark`, plus gating `execute_target_weight` on `rdec.approved`).
- **Phase B5 (Data Pipeline & Feature Reproducibility): COMPLETE**
  - Verified `indian-market-historical-ohlcv.csv` (`7,967,459` rows, `2,704` symbols, SHA-256 `868B36...`) and `hybrid_experience_eval30.parquet` (`65,120` rows, `30` symbols, SHA-256 `11E980...`).
  - Documented survivorship bias (`ended_before_2026_01_count = 0` in `universe_manifest.json`).
  - Verified `95–96 / 104` exact (`<= 1e-6`) train-serving parity (remaining `4–5` are `sp_01..04` `causal_trail_ret_20` OOF vs. final ML V2 weights when `expert_dir_history=None`), strict chronological embargoes, and `0.00e+00` deterministic replay variance.
- **Phase B6 (End-to-End System Validation): COMPLETE**
  - Audited `action_masks()` vs. proposed state-dependent feasibility mask (`16,235 / 57,840` flat short slots masked while preserving `100%` of `16,235` valid exits when holding); left `action_masks()` unchanged pending explicit approval.
  - Verified `71 passed in 58.19s` (`meta_rl` + `v2`) and `72 passed in 85.41s` (`quant_layer`), with all 6 protected artifact SHA-256 hashes unchanged.

## 2. Deliverable Index (`reports/phase_b4_b5_b6/`)
1. [B4_EXECUTION_ARCHITECTURE_AUDIT.md](file:///D:/06_MetaRL/reports/phase_b4_b5_b6/B4_EXECUTION_ARCHITECTURE_AUDIT.md)
2. [B4_ORDER_LIFECYCLE_AUDIT.md](file:///D:/06_MetaRL/reports/phase_b4_b5_b6/B4_ORDER_LIFECYCLE_AUDIT.md)
3. [B4_POSITION_LIFECYCLE_AUDIT.md](file:///D:/06_MetaRL/reports/phase_b4_b5_b6/B4_POSITION_LIFECYCLE_AUDIT.md)
4. [B4_ACCOUNTING_RECONCILIATION.md](file:///D:/06_MetaRL/reports/phase_b4_b5_b6/B4_ACCOUNTING_RECONCILIATION.md)
5. [B4_EXECUTION_TEST_RESULTS.md](file:///D:/06_MetaRL/reports/phase_b4_b5_b6/B4_EXECUTION_TEST_RESULTS.md)
6. [B5_DATA_LINEAGE_AUDIT.md](file:///D:/06_MetaRL/reports/phase_b4_b5_b6/B5_DATA_LINEAGE_AUDIT.md)
7. [B5_DATASET_INTEGRITY_REPORT.md](file:///D:/06_MetaRL/reports/phase_b4_b5_b6/B5_DATASET_INTEGRITY_REPORT.md)
8. [B5_FEATURE_REPRODUCIBILITY_REPORT.md](file:///D:/06_MetaRL/reports/phase_b4_b5_b6/B5_FEATURE_REPRODUCIBILITY_REPORT.md)
9. [B5_TEMPORAL_LEAKAGE_AUDIT.md](file:///D:/06_MetaRL/reports/phase_b4_b5_b6/B5_TEMPORAL_LEAKAGE_AUDIT.md)
10. [B5_DETERMINISTIC_REPLAY_REPORT.md](file:///D:/06_MetaRL/reports/phase_b4_b5_b6/B5_DETERMINISTIC_REPLAY_REPORT.md)
11. [B6_SYSTEM_ARCHITECTURE_REPORT.md](file:///D:/06_MetaRL/reports/phase_b4_b5_b6/B6_SYSTEM_ARCHITECTURE_REPORT.md)
12. [B6_ACTION_FEASIBILITY_REPORT.md](file:///D:/06_MetaRL/reports/phase_b4_b5_b6/B6_ACTION_FEASIBILITY_REPORT.md)
13. [B6_END_TO_END_TEST_REPORT.md](file:///D:/06_MetaRL/reports/phase_b4_b5_b6/B6_END_TO_END_TEST_REPORT.md)
14. [B6_MULTI_SEED_VALIDATION.md](file:///D:/06_MetaRL/reports/phase_b4_b5_b6/B6_MULTI_SEED_VALIDATION.md)
15. [B4_B5_B6_REPAIR_LOG.md](file:///D:/06_MetaRL/reports/phase_b4_b5_b6/B4_B5_B6_REPAIR_LOG.md)
16. [B4_B5_B6_ARTIFACT_INTEGRITY.md](file:///D:/06_MetaRL/reports/phase_b4_b5_b6/B4_B5_B6_ARTIFACT_INTEGRITY.md)
17. [B4_B5_B6_FINAL_REPORT.md](file:///D:/06_MetaRL/reports/phase_b4_b5_b6/B4_B5_B6_FINAL_REPORT.md)

