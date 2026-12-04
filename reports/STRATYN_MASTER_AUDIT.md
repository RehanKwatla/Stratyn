# STRATYN — MASTER SYSTEM AUDIT (READ-ONLY)

**Audit Date:** 2026-12-03  
**Scope:** Full read-only engineering, quantitative research, ML, and reinforcement-learning audit of `STRATYN` (`d:\06_MetaRL`).  
**Preservation Compliance:** No source files, checkpoints, datasets, scalers, configs, or Quant Layer files were modified, retrained, or overwritten. Only this report (`reports/STRATYN_MASTER_AUDIT.md`) was created.

---

## 1. Executive Summary

STRATYN's **software architecture and causal engineering** (frozen ML V2 specialists, authentic Quant Layer integration, next-open execution accounting, and fail-closed deterministic `RiskController`) are substantially implemented, **but the system is currently NOT deployable for paper or live trading** due to:

1. **Missing Core Runtime Module & Dataset in Repository (`FAIL`, Critical):** `meta_rl/data/` (including `meta_rl/data/oof_experience_generator.py` and `dataset_validator.py`) is **absent from the repository** because `.gitignore` contains `data/` without a leading slash, silently ignoring `meta_rl/data/`. As a result, `HybridSelectorPredictor` (`meta_rl/inference/predictor.py`), `HybridStrategySelectorEnv` (`meta_rl/environment/trading_env.py`), and `meta_rl/tests/test_meta_rl_suite.py` **cannot even be imported** (`ModuleNotFoundError: No module named 'meta_rl.data'`). `Data/meta_rl/hybrid_experience_eval30.parquet` is also absent (empty directory).
2. **Broken Committed Virtual Environment (`FAIL`, High):** `.venv/` was committed to git with hardcoded machine paths (`C:\Users\ssama\AppData\Local\Programs\Python\Python311\python.exe`) and mixed/incomplete binaries, failing on this host.
3. **Training-Serving Skew in Standalone Inference (`FAIL`, High):** `HybridSelectorPredictor.predict()` hardcodes `causal_trail_ret_20` to `0.0` for all 8 directional experts (line 135), whereas `HybridStrategySelectorEnv._build_obs()` feeds `causal_trail_ret_20_{k} * 100.0` clipped to `[-5, 5]`.
4. **Under-Trained / Mode-Collapsed PPO & Validation Peak-Selection Bias (`FAIL`, Critical):** The frozen final checkpoint (`ppo_selector_hybrid_final.zip`, `seed=777`) was saved at **step 20,000** (the very first evaluation checkpoint, ~19 PPO updates) and never improved through 120,000 steps. All 3 seeds collapsed to arbitrary, mutually inconsistent 2–3 expert subsets (`seed=777`: 59.97% `QP-03`; `seed=42`: 58.85% `SP-04` + 31.80% `QP-01`; `seed=123`: 43.89% `SP-02` + 35.63% `QP-01`), with **42.4%–59.2% of all test steps rejected** by `RiskController` (`SHORT_NOT_ALLOWED` while flat).
5. **Weak & Statistically Inconclusive Out-of-Sample Alpha (`FAIL`, Critical):** On Untouched Test (`2024-10-15` to `2025-10-06`), frozen Hybrid PPO (`seed=777`) returned **-1.79%** (`Sharpe = -0.690`, `Max DD = -2.77%`, `p(Sharpe > 0) = 0.308`), underperforming `NO_TRADE_Cash_Only` (`0.00%`), `NIFTY_50_Buy_and_Hold` (`-0.37%`), `Buy_and_Hold_Eval30_EW` (`-1.33%`), `QP_04_Breakout_Alone` (`-0.77%`), `SP_02_MeanReversion_Alone` (`-1.47%`), and `ML-Only Diagnostic PPO` (`-0.16%`, `Sharpe = -0.049`).
6. **Survivorship Bias in `eval_30` Universe (`PARTIAL`, High):** While `data_audit.py` retained delisted stocks in the broader pool, `stratified_eval_30` explicitly filtered for stocks with `first_date <= 2018-01-01` and `last_date >= 2026-10-20` (`zero_vol_pct < 0.05`), introducing look-ahead survivorship bias into all Meta-RL training, validation, and test evaluations.
7. **Not Genuine Meta-RL (`PARTIAL`, Medium):** The system is a **single-step contextual bandit / flat-policy selector** (`MaskablePPO` with `[64, 64]` MLP over 104 static+expert features) trained on 120-bar single-symbol episodes. There is no inner-loop task adaptation, recurrent/meta-state across tasks, or task-distribution adaptation (e.g., MAML/RL²).

### Direct Answers to Key Audit Questions

#### A. Why did the hybrid lose on the unseen test?
- **Why did QP-03 receive ~60% of specialist selections?**  
  In `seed=777`, the policy collapsed at step 20,000 onto `QP-03` (59.57% Val, 59.97% Test, 58.07% Holdout). `QP-03` has a lower `buy_rate` (`28.21%` vs `39.37%` for `QP-01` and `37.08%` for `QP-02`) and slower turnover (`101` trades alone vs `273–888`). Because `RiskController` maps `prop_dir == 0` to `HOLD_CASH` (zero cost, zero risk-rejection penalty) and `Validation` (`2023-01..2024-09`) was a strong bull market where `QP-03` happened to score well at step 20,000, `seed=777` locked into `QP-03` and kept that static mix across Test and Holdout regardless of regime.
- **Was PPO genuinely learning specialist selection, or exploiting environment mechanics?**  
  Both under-training and mechanic exploitation. All 3 seeds froze into completely different static mixes (`seed=42`: `SP-04` 59% + `QP-01` 32%; `seed=123`: `SP-02` 44% + `QP-01` 36%; `seed=777`: `QP-03` 60% + `SP-01` 21%) with `42.4%–59.2%` of steps `REJECTED` (`SHORT_NOT_ALLOWED` when flat). Furthermore, because Validation was a bull market, `ValidationCheckpointCallback` selected early checkpoints with `NO_TRADE` rates of `0.05%–0.31%` (e.g., `seed=42` later reached `42.46%` `NO_TRADE` at 120k, but step 20k was chosen instead).
- **Why did the ML-only selector outperform the full hybrid selector?**  
  On Test, `ML-Only Diagnostic PPO` (`seed=123`) had `NO_TRADE = 48.27%` (sitting in cash nearly half the time during a `-0.37%` NIFTY 50 / `-1.33%` EW-30 period), yielding `-0.16%` (`Sharpe = -0.049`). By contrast, Hybrid `seed=777` had `NO_TRADE = 0.08%` and paid `24,170.85` INR in transaction costs (`391` trades) while riding `QP-03` (`-4.15%` alone) and `SP-04` (`-2.78%` alone).
- **Did the addition of Quant specialists dilute useful ML signals?**  
  Yes, in the sense that expanding from 5 actions (4 ML + `NO_TRADE`) to 9 actions (4 Quant + 4 ML + `NO_TRADE`) under a short 120k-step budget degraded credit assignment (`abl_without_quant_ml_only` achieved `Val Sharpe = +2.608`, `NT = 30.26%` vs `full_hybrid_ppo_seed42` `Val Sharpe = +2.024`, `NT = 0.05%`). Additionally, 3 of the 4 Quant strategies performed poorly on Test (`QP-01`: `-7.49%`, `QP-03`: `-4.15%`, `QP-02`: `-1.30%`).
- **Did training and validation reward align with actual out-of-sample performance?**  
  No. Validation (`2023-01-16` to `2024-09-30`) was a strong bull regime where staying invested (`NT < 0.3%`) yielded `+2.02` to `+2.06` Sharpe. Selecting the peak single checkpoint on `val_sharpe - 0.5 * |val_max_drawdown|` rewarded aggressive, low-`NO_TRADE` bull-market policies that failed immediately when Test (`2024-10-15` to `2025-10-06`) turned flat/choppy.

#### B. Is the decision-making architecture behaving correctly?
- **Does PPO select a specialist rather than directly deciding BUY or SELL?**  
  **PASS.** `Discrete(9)` maps `0..3` to `QP-01..QP-04`, `4..7` to `SP-01..SP-04`, and `8` to `NO_TRADE`. PPO never emits raw `BUY`/`SELL` orders directly.
- **Can SP-05 accidentally become a directional voter?**  
  **PASS.** `SP-05` (`05_conservative`) has `role = "RISK_ONLY"` and is exposed via `SP05RiskAdapter.predict_risk() -> RiskSpecialistOutput` (downside risk, vol forecast, tail-loss prob, high-vol prob, uncertainty, trade suitability). It has no action index in `Discrete(9)`.
- **Can PPO bypass the authentic RiskController?**  
  **PARTIAL.** PPO cannot bypass `DeterministicRiskController.evaluate()`, which enforces stop-loss (`6%`), max holding (`60` bars), drawdown flatten (`20%`), market stress halt (`-14%`), and delegates new `BUY` entries to `quant_layer`'s `RiskController.evaluate_order()`. **However**, `DeterministicRiskController` passes a hardcoded dummy `StrategySignal` (`expected_return=0.01`, `estimated_risk=0.20`, `confidence=0.80`, `daily_return=0.0`) to `quant_layer`'s `RiskController`, stripping real signal metadata, and `RiskConfig` defaults (`0.95` weight, `0.06` SL, `0.12` halt DD) mismatch `hybrid_training_config.json` (`0.80`, `0.05`, `0.10`).
- **Does NO_TRADE behave correctly?**  
  **PASS.** When `action == 8`, `trading_env.py` sets `prop_dir = 0`, `prop_weight = curr_w`; `RiskController` preserves `current_weight` (`KEEP_CURRENT_STATE`) while still running forced-exit checks (`FORCED_EXIT_STOP_LOSS`, `FORCED_EXIT_MAX_HOLDING`, `FORCED_EXIT_DRAWDOWN_FLATTEN`).
- **Can a specialist switch unexpectedly close or reverse an existing position?**  
  **PARTIAL (Risk of unintended liquidation).** A specialist switch cannot *reverse* into a short (`allow_short_selling=False`), and switching between two specialists that both say `BUY` (`prop_dir > 0`) preserves `current_weight` (`ALREADY_IN_POSITION_HOLD`). **However**, if PPO holds a long position and switches to a specialist whose `proposed_dir == -1` (`SELL`/`EXIT`), `RiskController` treats `prop_dir < 0` as `EXIT_EXISTING_POSITION` and liquidates immediately — even if the previously selected specialist still says `HOLD`/`BUY`. (If the new specialist says `prop_dir == 0`, `RiskController` keeps `current_weight`, despite `trading_env.py` computing `prop_weight = 0.0`.)

#### C. Are the reported results trustworthy?
- **Is there any future-data leakage?**  
  **PARTIAL.** Causal shifting (`exec_ret_1d = adj_open[t+2]/adj_open[t+1] - 1`), train-only scaling, OOF expanding folds (2018–2024-09), and 10-day embargoes are properly implemented in code (`splits.py`, `evaluation.py`). **However**, `eval_30` universe selection in `data_audit.py` has **look-ahead survivorship bias** (`last_date >= 2026-10-20`), and because `hybrid_experience_eval30.parquet` and `meta_rl/data/` are absent from the repo, the experience dataset could not be independently re-inspected.
- **Are all reported returns net of realistic costs?**  
  **PASS (for strategies), PARTIAL (vs benchmarks).** Strategy backtests deduct `15 bps` one-way (`30 bps` round-trip) via `DeliveryExecutionEngine`, with sensitivity checks at `25 bps` and `35 bps`. Benchmarks (`Buy_and_Hold_Eval30_EW` and `NIFTY_50_Buy_and_Hold`) deduct `0 bps`.
- **Are benchmarks calculated over identical dates and universes?**  
  **PARTIAL.** `Buy_and_Hold_Eval30_EW` uses `exec_ret_1d` across `eval_30` (with 241 days on Test). `NIFTY_50_Buy_and_Hold` slices `bench.loc[ew_bh.index.min():ew_bh.index.max()]` and applies `shift(-2)/shift(-1) - 1`, which drops 2 trailing days compared to `ew_bh` unless `bench` extends past `ew_bh.index.max()`.
- **Are the three seeds independently reproducible?**  
  **UNVERIFIED / PARTIAL.** Existing artifacts (`final_test_evaluation.json`, `ppo_training_summary.json`) are internally consistent across runs, and checkpoints load deterministically. However, `meta_rl/data/` and `hybrid_experience_eval30.parquet` are missing from the repo, so training cannot be re-run without rebuilding from raw data. Also, the 3 seeds show **extreme instability** (`-1.321`, `-0.258`, `-0.690` Test Sharpe; `std = 0.436`), indicating seed-sensitive mode collapse.
- **Are the previously exposed holdout results clearly separated from untouched evaluation data?**  
  **PASS.** Both `splits.py` (`final_holdout_previously_exposed_quant_window`) and `final_test_evaluation.json` (`multiseed_final_holdout_previously_exposed`) explicitly label `2025-10-21..2026-10-23` as previously exposed and separate it from Untouched Test (`2024-10-15..2025-10-06`).

---

## 2. Verified Architecture

```
OHLCV + Benchmark (NIFTY 50)
   │
   ├──► 4 Quant Specialists (quant_layer @ 7a8dc671, QP-01..QP-04) via AuthenticQuantAdapter
   ├──► 4 ML V2 Directional Specialists (SP-01..SP-04) via MLV2DirectionalAdapter
   ├──► 1 ML V2 Risk-Only Specialist (SP-05) via SP05RiskAdapter ──► Risk Context (non-directional)
   └──► Market Context (28 features) + Regime (7) + Portfolio State (6)
            │
            ▼
     104-dim Observation + 9-bit Action Mask
            │
            ▼
     MaskablePPO ([64, 64] Tanh MLP) ──► Discrete(9): {0..3: QP-01..04, 4..7: SP-01..04, 8: NO_TRADE}
            │
            ▼
     DeterministicRiskController (hard SL 6%, max hold 60, DD flatten 20%, market DD -14%,
            │                     delegates BUY to quant_layer RiskController.evaluate_order)
            ▼
     DeliveryExecutionEngine (next_open fill, long-only, 15 bps one-way cost)
```

---

## 3. Repository and Artifact Integrity

| Artifact / Path | Status | Verification Evidence | Severity | Recommended Action |
|---|---|---|---|---|
| `meta_rl/models/final/ppo_selector_hybrid_final.zip` | **PASS** | Exists (`302,823` bytes). SHA-256 `c98f83b54ae820ad46d6a167c3a9e41d1cc9ee011c3a838e7cb503b318cf2141` matches `frozen_selector_config.json`. Loads cleanly (`Box(104,)`, `Discrete(9)`). | — | Keep frozen. |
| `meta_rl/models/final/ppo_selector_ml_only_diagnostic.zip` | **PASS** | Exists (`302,823` bytes). SHA-256 `d5b44a5b6f65691cd99b01b1f9c9a21efc3b81ec9b48b8b8c44a939b99f276f8`. Loads cleanly (`seed=123`). | — | Keep preserved. |
| `meta_rl/models/final/frozen_selector_config.json` & `context_scaler.json` | **PASS** | Both exist; `context_scaler.json` SHA-256 `daf825c4b36f2e908fafcb29a0ade73c28265b0c633a5bd0ef414e48d8a5ec29` matches config (`28` context features). | — | Keep frozen. |
| `artifacts/meta_rl/evaluation/` & `artifacts/meta_rl/ablation/` | **PASS** | `final_test_evaluation.json`, `baseline_comparison.json`, `ablation_validation_results.json` all present and internally consistent. | — | None. |
| `reports/STRATYN_META_RL_FINAL_REPORT.md` & `STRATYN_META_RL_READINESS.md` | **PASS** (present), **PARTIAL** (claims) | Present, but contain broken local links (`C:/Users/ssama/...`) and omit the missing `meta_rl/data/` and step-20k collapse details. | Low | Update links/notes in future docs. |
| `meta_rl/data/` (`oof_experience_generator.py`, `dataset_validator.py`) | **FAIL** | **Missing from repository.** `.gitignore` line 3 (`data/`) excluded `meta_rl/data/` from git. Blocks importing `trading_env`, `predictor`, and `test_meta_rl_suite.py`. | **Critical** | Change `.gitignore` `data/` to `/Data/` & `/data/`, and restore `meta_rl/data/`. |
| `Data/meta_rl/hybrid_experience_eval30.parquet` | **FAIL** | **Missing.** `Data/meta_rl/` is an empty directory (`Data/` is gitignored). | **High** | Document rebuild command once `meta_rl/data/` is restored. |
| `.venv/` | **FAIL** | Committed to git with hardcoded path `C:\Users\ssama\AppData\Local\Programs\Python\Python311\python.exe` and cp311 binaries incompatible with other hosts. | **High** | Remove `.venv/` from git tracking and add `.venv/` to `.gitignore`. |

---

## 4. Quant Specialist Audit

- **Submodule Commit & Cleanliness (`PASS`):** `git -C quant_layer rev-parse HEAD` = `7a8dc671fe5b9c53157371fd2fd861ab346c0678`, `git status --short` clean (`261` files total in `quant_layer/`).
- **Canonical Strategy & Policy Hashes (`PASS`):** Verified via `meta_rl.experts.quant_adapters.verify_quant_layer_artifacts()`:
  - `frozen_configs_lf_match`: `True` (`4cb27c71986310f8a2933caa3a331dbb91beee0668e88fa0f3459eb68026c83d`)
  - `QP-01` Momentum: `7E957749BFE998F53F7A0BA73EFDDA5ECEA4E0E673F21A6AEBFE7A9762BB42F9` (`True`)
  - `QP-02` Mean Reversion: `C7839CEFD123940E24AF226D567A8EF761492A06FF39C8120D588FFE7CAAB8C8` (`True`)
  - `QP-03` Trend Following: `17060403C602F3B84F6027EB1CCAC2E7DF84B091CD7B801C87F9575A8C6C2FE1` (`True`)
  - `QP-04` Breakout: `8FBF1806197831F6FD105C2D989A66DFE467CEFCDCD6AD3E414D4F98770DEE99` (`True`)
  - Phase 2.6 `accepted_policies.json`: `8B88D653A3F294398F88B21AE9F04DC76F9D5B15D847C8E60C38577FFF0C426D` (`True`)
  *(Note: These are canonicalized JSON hashes of `frozen_configs.json` / `accepted_policies.json`, not raw `.py` file hashes.)*
- **Adapter Mapping & Fail-Closed Handling (`PASS`):** `AuthenticQuantAdapter` (`meta_rl/experts/quant_adapters.py`) maps `QP-01..04` to `momentum_quant_v2_2`, `mean_reversion_quant_v2_2`, `trend_quant_v2_2`, `breakout_quant_v2_2`, formats OHLCV to lowercase + UTC timestamp, and returns `validity=False, proposed_action="ABSTAIN"` on invalid/missing signals.
- **Quant Pytest Suite (`PARTIAL`):** Running `pytest -p no:cacheprovider -q quant_layer/models/quant_engine/tests` from repo root gave **62 passed, 9 failed, 1 skipped** (8 failed with `FileNotFoundError` because `coordinated_engine.py` uses CWD-relative `artifacts/quant/phase_2_6/accepted_policies.json`; 1 failed with `UnicodeDecodeError` reading `Data/Raw/indian-market-historical-ohlcv.csv`).

---

## 5. ML V2 Specialist Audit

All 5 checkpoints (`trained_agents_v2/01_momentum` .. `05_conservative`) were verified against `checkpoint_manifest.json` (all 4 hashes: `model`, `preprocessing`, `calibrators`, `config` = `True` for all 5) and `trained_agents_v2/tests/test_v2_suite.py` (**8 passed** in `16.35s`, with `sklearn` 1.9.1→1.9.0 unpickle warning).

| ID | Directory | Architecture | Seq Len | Features | Role | Entry Thresh | SHA-256 (Model) | Status |
|---|---|---|---|---|---|---|---|---|
| `SP-01` | `01_momentum` | `linear_baseline` (`.pkl`) | 30 | 40 | `DIRECTIONAL` | `0.0` | `5e8efdf2e46d1a23...` | **PASS** |
| `SP-02` | `02_mean_reversion` | `gru_multitask` (`.pt`) | 30 | 42 | `DIRECTIONAL` | `0.06` | `a3b2b2888363422a...` | **PASS** |
| `SP-03` | `03_trend_following` | `linear_baseline` (`.pkl`) | 30 | 43 | `DIRECTIONAL` | `0.0` | `5e064a1598e14225...` | **PASS** |
| `SP-04` | `04_breakout` | `linear_baseline` (`.pkl`) | 30 | 46 | `DIRECTIONAL` | `0.0` | `5d281a0cea820369...` | **PASS** |
| `SP-05` | `05_conservative` | `gru_multitask` (`.pt`) | 30 | 45 | `RISK_ONLY` | `None` | `ae5670a16c0e0aca...` | **PASS** |

- **SP-05 Role Separation (`PASS`):** `SP05RiskAdapter` only exposes `predict_risk() -> RiskSpecialistOutput` and cannot be selected as a directional action.
- **Calibration (`PASS`):** `TemperatureCalibrator` (`evaluation.py`) fits 1-parameter logit temperature scaling on Validation NLL only.

---

## 6. Hybrid Integration Audit

- **Action Mapping & Masking (`PASS`):** `ACTION_SPACE_MAPPING` (`meta_rl/experts/schemas.py`) maps `0..3` to `QP-01..QP-04`, `4..7` to `SP-01..SP-04`, `8` to `NO_TRADE`. `HybridStrategySelectorEnv.action_masks()` masks invalid experts (`{k}_valid == False`) and falls back to `NO_TRADE` if all experts are invalid.
- **Standalone Predictor Broken Import (`FAIL`, Critical):** `meta_rl/inference/predictor.py:13` imports `CONTEXT_FEATURES` from `meta_rl.data.oof_experience_generator`, which does not exist in the repo.
- **Training-Serving Feature Skew (`FAIL`, High):** `HybridSelectorPredictor.predict()` (`meta_rl/inference/predictor.py:135`) hardcodes `causal_trail_ret_20` to `0.0` for all 8 experts, whereas `HybridStrategySelectorEnv._build_obs()` (`trading_env.py:183`) uses `np.clip(row.get(f"causal_trail_ret_20_{k}", 0.0) * 100.0, -5.0, 5.0)`.
- **Redundant Feature Recomputation (`PARTIAL`, Low):** `HybridSelectorPredictor.predict()` computes `build_all_v2_features()` once, then each of the 5 ML V2 adapters calls `predict_from_ohlcv()` which recomputes features redundantly.

---

## 7. PPO and Reward Audit

- **Observation & Network (`PASS`):** `Box(-10.0, 10.0, (104,), float32)` = `28` context + `7` regime + `6` portfolio + `56` (`8 × 7`) expert + `7` SP-05. `MaskablePPO` uses `[64, 64]` `Tanh` MLP for `pi` and `vf`, `lr=1.5e-4`, `ent_coef=0.06`, `gamma=0.99`, `gae_lambda=0.95`.
- **Reward Function (`PARTIAL`, High):** `compute_step_reward()` (`reward_function.py`): `100 * net_log_ret - 50 * max(0, new_dd - prev_dd) - 0.05 * risk_rejected`, clipped to `[-15, 15]`. Because `allow_short_selling=False`, any `SELL` (`-1`) proposal while flat triggers `REJECTED` (`-0.05`). Across 7,230 Test steps, `42.4%–59.2%` of all PPO actions were `REJECTED`!
- **Under-Training & Validation Peak-Selection Bias (`FAIL`, Critical):** In `ppo_training_summary.json`, `seed=777` peaked at **step 20,000** (`val_score=2.0546`, `nt=0.0006`) and degraded thereafter (`1.4658..1.3189`). `seed=42` also peaked at **step 20,000** (`2.0127`, `nt=0.0005`), while `seed=123` peaked at **step 60,000** (`2.0169`, `nt=0.0031`). Selecting the max over 6 noisy checkpoints in a bull Validation regime locked in static, near-zero-`NO_TRADE` policies.
- **Genuine Meta-RL (`FAIL`, Medium):** No task-level adaptation or meta-learning objective exists; `MaskablePPO` is a standard single-step policy over 120-bar episodes.

---

## 8. Data, Leakage, and Validation Audit

- **Chronological Splits & Embargo (`PASS`):** `splits.py` enforces `seq_start >= split_raw_start`, `decision_date <= split_end`, `outcome_end <= split_end` with `21`-bar purge and `10`-day embargo gaps (`Train: 2018-02-15..2022-12-30`, `Val: 2023-01-16..2024-09-30`, `Test: 2024-10-15..2025-10-06`, `Holdout (previously exposed): 2025-10-21..2026-10-23`).
- **OOF & Frozen Provenance (`PASS` per manifest):** `experience_manifest.json` documents annual expanding OOF folds (`2018..2024-09`) and strictly frozen V2 inference (`2024-10-15..2026-10-23`).
- **Universe Survivorship Bias (`FAIL`, High):** `trained_agents_v2/common/data_audit.py:337-342` constructs `stratified_eval_30` by requiring `first_date <= 2018-01-01` and `last_date >= 2026-10-20` (`zero_vol_pct < 0.05`). All Meta-RL results are therefore conditioned on 8-year survivors.
- **Dataset Missing (`UNVERIFIED`, High):** `Data/meta_rl/hybrid_experience_eval30.parquet` is absent from the workspace, preventing direct row-level audit of the parquet file.

---

## 9. Risk and Execution Audit

- **Next-Open Fill & Costs (`PASS`):** `DeliveryExecutionEngine` (`execution_engine.py`) executes at `next_open`, marks to `next2_open`, blocks `is_zero_volume`, enforces cash sufficiency, and deducts `15 bps` one-way (`30 bps` round-trip).
- **Config vs Code Mismatch (`FAIL`, High):** `artifacts/meta_rl/configs/hybrid_training_config.json:44-46` specifies `max_position_weight=0.80, position_stop_loss=0.05, halt_drawdown=0.10`, whereas `RiskConfig` defaults (`risk_controller.py:15-18`) used by `trading_env.py` and `predictor.py` are `0.95, 0.06, 0.12`.
- **Dummy Signal Passed to Quant RiskController (`FAIL`, Medium):** `risk_controller.py:119-139` constructs a synthetic `StrategySignal` with hardcoded `expected_return=0.01, estimated_risk=0.20, confidence=0.80, daily_return=0.0` when calling `quant_layer`'s `RiskController.evaluate_order()`.
- **Benchmark Cost/Date Alignment (`PARTIAL`, Low):** Benchmarks (`Buy_and_Hold_Eval30_EW`, `NIFTY_50_Buy_and_Hold`) incur `0 bps` cost, and `NIFTY_50_Buy_and_Hold` slices `bench.loc[ew_bh.index.min():ew_bh.index.max()]` before `shift(-2)`, which can drop 2 trailing days relative to `ew_bh`.

---

## 10. Performance and Generalization Audit

Verified directly against `artifacts/meta_rl/evaluation/final_test_evaluation.json` and `artifacts/meta_rl/diagnostic_ml_only_archive/final_test_evaluation.json`:

| Policy / Strategy | Test Net Ret | Test Sharpe | Test Max DD | Test `NO_TRADE` | Holdout Net Ret | Holdout Sharpe |
|---|---:|---:|---:|---:|---:|---:|
| **Hybrid PPO (`seed=777`, Frozen)** | **-1.79%** | **-0.690** | **-2.77%** | `0.08%` | **+0.02%** | **+0.019** |
| Hybrid PPO (`seed=123`) | -0.63% | -0.258 | -2.73% | `1.55%` | -0.66% | -0.432 |
| Hybrid PPO (`seed=42`) | -4.28% | -1.321 | -4.78% | `0.40%` | -2.21% | -1.085 |
| ML-Only Diagnostic PPO (`seed=123`) | -0.16% | -0.049 | -3.79% | `48.27%` | — | — |
| `NO_TRADE_Cash_Only` | 0.00% | 0.000 | 0.00% | `100.0%` | — | — |
| `QP_04_Breakout_Alone` | -0.77% | -0.191 | -2.88% | `0.00%` | — | — |
| `SP_02_MeanReversion_Alone` | -1.47% | -0.331 | -6.25% | `0.00%` | — | — |
| `Buy_and_Hold_Eval30_EW` | -1.33% | +0.034 | -19.35% | `—` | — | — |
| `NIFTY_50_Buy_and_Hold` | -0.37% | +0.050 | -13.06% | `—` | -11.15% | -0.693 |

- **Statistical Significance (`FAIL`):** 3-seed Test Sharpe mean = `-0.756`, std = `0.436`. Frozen `seed=777` Test bootstrap 95% CI = `[-2.166, +1.432]`, `p(Sharpe > 0) = 0.308`.
- **Cost Sensitivity (`seed=777` Test):** `15 bps`: `-1.79%` (`-0.690`); `25 bps`: `-2.30%` (`-0.898`); `35 bps`: `-2.66%` (`-1.045`).
- **Regime Breakdown (`seed=777` Test):** Lost in `Bullish` (`-1.36%`, `-2.612`), `Bearish` (`-0.36%`, `-2.452`), and `Medium vol` (`-1.40%`, `-2.489`); only slightly positive in `Sideways` (`+0.24%`, `+0.437`) and `High vol` (`+0.19%`, `+0.200`).

---

## 11. Software and Operational Readiness

- **Unit/Integration Tests:** `test_v2_suite.py` **8/8 passed**. `test_meta_rl_suite.py` **cannot collect** (`ModuleNotFoundError: No module named 'meta_rl.data'`). `quant_layer` tests **62 passed, 9 failed, 1 skipped** from repo root (8 due to CWD-relative path).
- **Reproducibility & Environment:** `.venv/` is broken/non-portable; `requirements.txt` pins `torch==2.15.0`, `pandas==3.1.1`, `numpy==2.4.6` while host runs Python 3.14 (`torch 2.12.1`, `pandas 3.0.3`, `sklearn 1.9.0` vs pickled `1.9.1`).
- **Operational Gaps:** No live broker adapter, no order-retry/partial-fill handling, no telemetry/monitoring, no model-versioning registry beyond static JSON hashes.

---

## 12. Critical Bugs & Architectural Risks Summary

1. **`meta_rl/data/` excluded by `.gitignore` (`Critical`)** — Breaks `trading_env.py`, `predictor.py`, and `test_meta_rl_suite.py`.
2. **Step-20k Validation Peak-Selection Bias & Mode Collapse (`Critical`)** — All 3 seeds collapsed to disjoint static mixes; `seed=777` peaked at step 20k with `0.06%` `NO_TRADE`.
3. **Weak Out-of-Sample Alpha (`Critical`)** — `-1.79%` net return / `-0.690` Sharpe on Untouched Test (`p=0.308`).
4. **Committed `.venv/` & Missing Parquet (`High`)** — Non-portable environment; experience dataset cannot be audited.
5. **Training-Serving Skew in `predictor.py` (`High`)** — `causal_trail_ret_20` hardcoded to `0.0`.
6. **Survivorship Bias in `eval_30` (`High`)** — Requires survival through `2026-10-20`.
7. **`RiskConfig` Mismatch & Dummy `StrategySignal` (`High` / `Medium`)** — `0.95/0.06/0.12` in code vs `0.80/0.05/0.10` in config; dummy metadata passed to `quant_layer` `RiskController`.

---

## 13. Missing Functionality

- `meta_rl/data/` package (OOF experience generator & dataset validator).
- Multi-regime / walk-forward PPO training & regularizer preventing `NO_TRADE` collapse (e.g., validation across both bull and choppy/bear windows, or action-masking `SELL` when flat so PPO isn't penalized `-0.05` on 50% of steps).
- Paper-trading execution loop, broker/OMS integration, alerting, and drift monitoring.

---

## 14. Readiness Ratings (Separate)

| Dimension | Rating | Rationale |
|---|---|---|
| **A. Software architecture readiness** | **PARTIAL (45%)** | Clean modular design, but `meta_rl/data/` is missing from git, `.venv/` is broken, and `predictor.py` has training-serving skew. |
| **B. Quant/ML inference readiness** | **PARTIAL (70%)** | Quant Layer (`7a8dc671`) and ML V2 (`SP-01..05`) hashes & determinism pass, but `HybridSelectorPredictor` cannot import `CONTEXT_FEATURES`. |
| **C. Risk-control readiness** | **PARTIAL (75%)** | Fail-closed hard stops, `NO_TRADE` preservation, and `quant_layer` delegation work, but `RiskConfig` defaults mismatch config and dummy signal metadata is passed. |
| **D. Historical backtesting readiness** | **PARTIAL (65%)** | Causal next-open execution & 15 bps costs are sound, but `eval_30` has survivorship bias and `hybrid_experience_eval30.parquet` is missing. |
| **E. Empirical profitability evidence** | **FAIL (15%)** | `-1.79%` return (`Sharpe=-0.690`) on Untouched Test, `std=0.436` across seeds, `p(Sharpe>0)=0.308`, loses to Cash and Buy-and-Hold. |
| **F. Paper-trading readiness** | **FAIL (20%)** | Blocked by missing `meta_rl/data/`, inference skew, and unvalidated/losing selector policy. |
| **G. Live-trading readiness** | **FAIL (0%)** | Strictly unapproved: negative OOS Sharpe, mode collapse, no OMS/broker/monitoring layer. |

---

## 15. Next Five Actions (Priority Order)

1. **Fix `.gitignore` and Restore `meta_rl/data/` (`Critical`)**  
   - *Why:* `trading_env.py`, `predictor.py`, and `test_meta_rl_suite.py` cannot be imported without `meta_rl/data/`.  
   - *Completion Evidence:* `git status` tracks `meta_rl/data/*.py`; `pytest meta_rl/tests/test_meta_rl_suite.py` passes `7/7`.
2. **Remove Committed `.venv/` & Standardize Reproducible Environment (`High`)**  
   - *Why:* Committed `.venv/` is host-locked and breaks on other machines.  
   - *Completion Evidence:* Clean `venv` created from pinned `requirements.txt` passes `test_v2_suite.py`, `test_meta_rl_suite.py`, and `quant_layer` tests.
3. **Fix `HybridSelectorPredictor` Training-Serving Skew & `RiskConfig` Consistency (`High`)**  
   - *Why:* `causal_trail_ret_20` is hardcoded to `0.0` in `predictor.py`, and `RiskConfig` defaults (`0.95/0.06/0.12`) disagree with `hybrid_training_config.json` (`0.80/0.05/0.10`); also pass real signal metadata to `quant_layer` `RiskController`.  
   - *Completion Evidence:* Unit test asserting exact observation vector parity between `HybridStrategySelectorEnv._build_obs()` and `HybridSelectorPredictor.predict()`, plus config-driven `RiskConfig`.
4. **Fix Action Masking / Reward Alignment & Eliminate Validation Peak-Selection Bias (`Critical`)**  
   - *Why:* Currently `42%–59%` of PPO steps are `REJECTED` (`SHORT_NOT_ALLOWED` while flat), and selecting the single max checkpoint at step 20k on a bull-only Validation split caused mode collapse and `NO_TRADE` suppression. Mask invalid `SELL` actions when flat (or fix reward), and use multi-window / walk-forward validation + minimum `NO_TRADE`/entropy regularization.  
   - *Completion Evidence:* All 3 seeds converge consistently (low cross-seed dispersion) with `<5%` risk-rejection rate and non-trivial `NO_TRADE` usage across regimes.
5. **Construct a Survivorship-Free Evaluation Universe Before Any Further Backtesting (`High`)**  
   - *Why:* `eval_30` requires survival through `2026-10-20`, overstating historical robustness.  
   - *Completion Evidence:* Point-in-time universe construction (no future `last_date` filter) verified by `data_audit.py` and used for out-of-sample evaluation.
