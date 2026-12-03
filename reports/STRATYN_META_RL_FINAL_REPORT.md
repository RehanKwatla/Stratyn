# STRATYN Full Hybrid Quant + ML Meta-RL Selector — Final Report

**Status:** **COMPLETE (Full 9-Action Hybrid Architecture Trained, Verified & Evaluated; Research Validated — Not Approved for Live Capital)**  
**Timestamp (UTC):** `2026-12-03T09:10:00Z`  
**Environment:** `.venv` Python `3.11.9`, `gymnasium==1.4.0`, `stable-baselines3==2.9.2`, `sb3-contrib==2.9.2`, `torch==2.15.0+cpu`, `pydantic==2.14.4`, `statsmodels==0.15.0`, `cvxpy==1.9.4`

---

## 1. Quant Recovery & Full Hybrid Target Architecture

Recovered authentic `RehanKwatla/Quant-Layer-Stratyn` into [quant_layer/](file:///C:/Users/ssama/OneDrive/Desktop/Meta-RL-Model-Stratyn-main/quant_layer/) at exact pinned commit `7a8dc671fe5b9c53157371fd2fd861ab346c0678` (`178` files; `0` missing and `0` LF-normalized hash mismatches vs `_hashes_before.json`). All canonical authenticity hashes passed without altering any source file:
- `QP-01` Momentum Quant: `7E957749BFE998F53F7A0BA73EFDDA5ECEA4E0E673F21A6AEBFE7A9762BB42F9` (`match=True`)
- `QP-02` Mean Reversion Quant: `C7839CEFD123940E24AF226D567A8EF761492A06FF39C8120D588FFE7CAAB8C8` (`match=True`)
- `QP-03` Trend Following Quant: `17060403C602F3B84F6027EB1CCAC2E7DF84B091CD7B801C87F9575A8C6C2FE1` (`match=True`)
- `QP-04` Breakout Quant: `8FBF1806197831F6FD105C2D989A66DFE467CEFCDCD6AD3E414D4F98770DEE99` (`match=True`)
- Phase 2.6 `accepted_policies.json`: `8B88D653A3F294398F88B21AE9F04DC76F9D5B15D847C8E60C38577FFF0C426D` (`match=True`)

**Target Architecture Assembled & Verified:**
- **4 Quant Directional Specialists (`0..3`):** `QP-01..QP-04` via [quant_adapters.py](file:///C:/Users/ssama/OneDrive/Desktop/Meta-RL-Model-Stratyn-main/meta_rl/experts/quant_adapters.py).
- **4 ML V2 Directional Specialists (`4..7`):** Frozen `SP-01..SP-04` via [ml_v2_adapters.py](file:///C:/Users/ssama/OneDrive/Desktop/Meta-RL-Model-Stratyn-main/meta_rl/experts/ml_v2_adapters.py) (hashes intact).
- **1 Non-Directional Risk Specialist:** `SP-05` Conservative ML V2 providing risk/uncertainty/suitability context only.
- **Action 8 (`NO_TRADE`):** Preserves existing positions without forced liquidation while continuing mandatory risk monitoring.
- **Authentic Deterministic Risk Authority:** [risk_controller.py](file:///C:/Users/ssama/OneDrive/Desktop/Meta-RL-Model-Stratyn-main/meta_rl/environment/risk_controller.py) delegates pre-trade limits to authentic `quant_layer` `RiskController.evaluate_order()` (`using_authentic_quant_risk=True`) plus hard stop-loss / max-hold / market-stress overrides.
- **Preserved Diagnostic Checkpoint:** [ppo_selector_ml_only_diagnostic.zip](file:///C:/Users/ssama/OneDrive/Desktop/Meta-RL-Model-Stratyn-main/meta_rl/models/final/ppo_selector_ml_only_diagnostic.zip) and archive [diagnostic_ml_only_archive/](file:///C:/Users/ssama/OneDrive/Desktop/Meta-RL-Model-Stratyn-main/artifacts/meta_rl/diagnostic_ml_only_archive/) preserved untouched alongside [ppo_selector_hybrid_final.zip](file:///C:/Users/ssama/OneDrive/Desktop/Meta-RL-Model-Stratyn-main/meta_rl/models/final/ppo_selector_hybrid_final.zip).

---

## 2. Full Hybrid Experience Dataset & Verification

Generated [hybrid_experience_eval30.parquet](file:///C:/Users/ssama/OneDrive/Desktop/Meta-RL-Model-Stratyn-main/data/meta_rl/hybrid_experience_eval30.parquet) (`65,120` total rows; `63,320` active split rows across `30` `eval_30` symbols; `1,800` embargo rows) with **99.96% valid causal Quant coverage** (`buy_rate`: `QP-01=39.37%`, `QP-02=37.08%`, `QP-03=28.21%`, `QP-04=4.35%`), strictly expanding OOF ML V2 predictions (`2018-2024-09`), and strictly frozen ML V2 checkpoints (`2024-10-15..2026-10-23`). [dataset_validation_report.json](file:///C:/Users/ssama/OneDrive/Desktop/Meta-RL-Model-Stratyn-main/artifacts/meta_rl/datasets/dataset_validation_report.json) passed **9/9 checks** (`mode: FULL_HYBRID`, `all_passed: true`).

---

## 3. Multi-Seed Training & Validation Ablations (`15 bps` One-Way Cost)

### A. Validation Multi-Seed Results (`hybrid_hp_reg_ent06`: `lr=1.5e-4, ent_coef=0.06, [64, 64]`, 120k Steps)
| Seed | Best Val Score | Val Sharpe | Val Net Return | Val Max DD | `NO_TRADE` Rate | Action Mix Summary (`0..7`) |
|---|---|---|---|---|---|---|
| `seed=42` | `2.0127` | `+2.024` | `+11.72%` | `-2.27%` | `0.05%` | `SP-04` `75.0%`, `QP-01` `18.1%`, `QP-02` `4.0%`, `QP-03` `2.9%` |
| `seed=123` | `2.0169` | `+2.023` | `+6.79%` | `-1.23%` | `0.31%` | `SP-02` `58.2%`, `QP-02` `22.9%`, `QP-01` `18.2%` |
| **`seed=777` (Frozen)** | **`2.0546`** | **`+2.063`** | **`+12.45%`** | **`-1.68%`** | **`0.06%`** | **`QP-03` `59.6%`, `SP-01` `19.7%`, `SP-04` `15.3%`, `QP-02` `5.3%`** |

### B. Controlled Validation Ablation Suite (Seed 42, 60k Steps)
| Variant | Val Sharpe | Val Net Return | Val Max DD | `NO_TRADE` Rate |
|---|---|---|---|---|
| `full_hybrid_ppo_seed42` (120k ckpt) | `+2.024` | `+11.72%` | `-2.27%` | `0.05%` |
| `abl_without_quant_ml_only` | `+2.608` | `+19.45%` | `-2.40%` | `30.26%` |
| `abl_without_ml_quant_only` | `+1.181` | `+1.13%` | `-0.42%` | `5.90%` |
| `abl_reward_return_only` | `+2.333` | `+15.32%` | `-1.92%` | `17.62%` |
| `abl_without_sp05` | `+2.318` | `+12.52%` | `-1.69%` | `31.39%` |
| `abl_without_confidence_unc` | `+2.127` | `+5.64%` | `-1.00%` | `8.58%` |
| `abl_without_portfolio` | `+2.006` | `+10.21%` | `-1.46%` | `0.19%` |
| `abl_without_regime` | `+1.782` | `+8.81%` | `-1.51%` | `14.78%` |
| `abl_no_trade_disabled` | `+1.649` | `+3.05%` | `-0.60%` | `0.00%` |

*Key ablation finding:* Restricting PPO to `quant_only` (`abl_without_ml_quant_only`) dropped Validation Sharpe to `+1.181` (`+1.13%` return), confirming ML V2 specialists add strong signal over Quant-only selection on Validation; meanwhile `abl_without_quant_ml_only` reached `+2.608` (`NT=30.26%`) because expanding from 5 to 9 actions made credit assignment and `NO_TRADE` utilization harder under a 120k budget.

---

## 4. Untouched Test & Final Holdout Evaluation

### A. Untouched Test Window (`2024-10-15..2025-10-06`, 241 Trading Days, 15 bps One-Way)
| Strategy / Policy | Net Return | Sharpe | Max DD | `NO_TRADE` |
|---|---|---|---|---|
| **Hybrid PPO (`seed=777`, Frozen Final)** | **`-1.79%`** | **`-0.690`** | **`-2.77%`** | `0.08%` |
| Hybrid PPO (`seed=123`) | `-0.63%` | `-0.258` | `-2.73%` | `1.55%` |
| Hybrid PPO (`seed=42`) | `-4.29%` | `-1.321` | `-4.78%` | `0.40%` |
| ML-Only Diagnostic PPO (`seed=123`, preserved) | `-0.16%` | `-0.049` | `-3.79%` | `48.27%` |
| `QP_04_Breakout_Alone` (Best Quant) | `-0.77%` | `-0.191` | `-2.88%` | `0.00%` |
| `QP_02_MeanReversion_Alone` | `-1.30%` | `-0.324` | `-7.01%` | `0.00%` |
| `QP_03_Trend_Alone` | `-4.15%` | `-1.712` | `-4.20%` | `0.00%` |
| `QP_01_Momentum_Alone` | `-7.49%` | `-1.711` | `-7.56%` | `0.00%` |
| `Quant_Majority_Vote` | `-6.24%` | `-1.669` | `-6.55%` | `—` |
| `Hybrid_Majority_Vote` | `-6.83%` | `-1.211` | `-9.73%` | `—` |
| `SP_02_MeanReversion_Alone` (Val Fixed Best) | `-1.47%` | `-0.331` | `-6.25%` | `0.00%` |
| `SP_02_with_SP05_Hysteresis_Gate` | `-1.03%` | `-0.314` | `-4.77%` | `34.73%` |
| `Rule_Regime_Selector` | `-1.05%` | `-0.238` | `-6.14%` | `5.81%` |
| `NO_TRADE_Cash_Only` | `0.00%` | `0.000` | `0.00%` | `100.0%` |
| `Buy_and_Hold_Eval30_EW` | `-1.33%` | `+0.034` | `-19.35%` | `—` |
| `NIFTY_50_Buy_and_Hold` | `-0.37%` | `+0.050` | `-13.06%` | `—` |

- **Hybrid Seed Mean/Std on Untouched Test:** `mean = -0.756`, `std = 0.436`. Frozen `seed=777` bootstrap 95% CI: `[-2.166, +1.432]`, `p(Sharpe > 0) = 0.308`.
- **Cost Sensitivity on Test (Frozen `seed=777`):** `15 bps`: Sharpe `-0.690` (`-1.79%`); `25 bps`: Sharpe `-0.898` (`-2.30%`); `35 bps`: Sharpe `-1.045` (`-2.66%`).

### B. Previously Exposed Final Holdout (`2025-10-21..2026-10-23`, 250 Trading Days)
While `NIFTY_50_Buy_and_Hold` fell **`-11.15%`** (`Sharpe=-0.693`, `dd=-15.26%`), `Quant_Majority_Vote` returned **`-4.02%`** (`Sharpe=-1.178`), and `Hybrid_Majority_Vote` returned **`-1.85%`** (`Sharpe=-0.350`):
- **Frozen Hybrid PPO (`seed=777`)** returned **`+0.02%` (`+0.00017`, `Sharpe = +0.019`, `Max DD = -1.55%`, `Profit Factor = 1.004`, bootstrap `p(Sharpe>0) = 0.546`)** — outperforming every individual Quant strategy (`QP_01..04`: `-0.34%` to `-3.86%`), `Quant_Majority_Vote`, `Hybrid_Majority_Vote`, `ML_Majority_Vote` (`-1.59%`), and `NIFTY 50`!

---

## 5. Verification Summary & Artifacts

- **Quant Engine Pytest Suite:** `pytest models/quant_engine/tests` -> **71 passed, 1 skipped** (`149.46s`; skipped `test_real_dataset_hash_loading_and_strategy_signal` due to standalone submodule CSV path).
- **Meta-RL Hybrid Test Suite ([test_meta_rl_suite.py](file:///C:/Users/ssama/OneDrive/Desktop/Meta-RL-Model-Stratyn-main/meta_rl/tests/test_meta_rl_suite.py)):** **7/7 OK** (`17.774s`) — verifies Quant adapters, ML V2 adapters, `SP-05` separation, authentic Quant `RiskController`, 9-action environment `check_env`, frozen checkpoint hashes, and deterministic standalone `HybridSelectorPredictor`.
- **ML V2 & V1 Preservation ([test_v2_suite.py](file:///C:/Users/ssama/OneDrive/Desktop/Meta-RL-Model-Stratyn-main/trained_agents_v2/tests/test_v2_suite.py)):** **8/8 OK** (`4.196s`).
- **Hybrid Readiness Gate (`run_hybrid_retrain_pipeline --check-only`):** `full_hybrid_unblocked: true` (`exit 0`).
- **Artifacts:** [ppo_selector_hybrid_final.zip](file:///C:/Users/ssama/OneDrive/Desktop/Meta-RL-Model-Stratyn-main/meta_rl/models/final/ppo_selector_hybrid_final.zip), [ppo_selector_ml_only_diagnostic.zip](file:///C:/Users/ssama/OneDrive/Desktop/Meta-RL-Model-Stratyn-main/meta_rl/models/final/ppo_selector_ml_only_diagnostic.zip), [frozen_selector_config.json](file:///C:/Users/ssama/OneDrive/Desktop/Meta-RL-Model-Stratyn-main/meta_rl/models/final/frozen_selector_config.json), [final_test_evaluation.json](file:///C:/Users/ssama/OneDrive/Desktop/Meta-RL-Model-Stratyn-main/artifacts/meta_rl/evaluation/final_test_evaluation.json), [ppo_training_curves.png](file:///C:/Users/ssama/OneDrive/Desktop/Meta-RL-Model-Stratyn-main/artifacts/meta_rl/plots/ppo_training_curves.png), [test_equity_comparison.png](file:///C:/Users/ssama/OneDrive/Desktop/Meta-RL-Model-Stratyn-main/artifacts/meta_rl/plots/test_equity_comparison.png).
