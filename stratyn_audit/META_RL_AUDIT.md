# STRATYN — HYBRID PPO & META-RL AUDIT

## 1. Environment & Observation/Action Spaces (`meta_rl/environment/trading_env.py`)
- **Environment:** `HybridStrategySelectorEnv(gym.Env)` — single-symbol 120-bar chronological episodes (`train`), full-split episodes (`val`, `test`, `final_holdout`).
- **Observation Space (`Box(-10.0, 10.0, (104,), float32)`):**
  - `28` scaled `CONTEXT_FEATURES` (`context_scaler.json` fit on `train` only, clipped `[-5, 5]`)
  - `7` regime one-hots (`Bullish/Bearish/Sideways/Transition`, `Low/Medium/High` vol)
  - `6` portfolio state features (`pos_weight`, `unrealized_pnl`, `holding_bars_norm`, `portfolio_dd`, `cash_frac`, `prev_action_norm`)
  - `56` expert features (`8` directional experts × `7`: `valid`, `dir_score`, `exp_ret`, `proposed_dir`, `causal_trail_ret_20`, `confidence`, `uncertainty`)
  - `7` `SP-05` risk features (`valid`, `downside_risk`, `volatility_forecast`, `tail_loss_prob`, `high_vol_prob`, `uncertainty`, `trade_suitability`)
- **Action Space (`Discrete(9)`):** `0..3` = `QP-01..QP-04`, `4..7` = `SP-01..SP-04`, `8` = `NO_TRADE`. Invalid experts are masked via `action_masks()`. `SP-05` is strictly non-directional.
- **Reward (`reward_function.py`):** `100 * ln(new_eq / pre_eq) - 50 * max(0, new_dd - pre_dd) - 0.05 * risk_rejected`, clipped `[-15, 15]`.

## 2. Frozen Checkpoint & Training Findings
- **Checkpoints (`meta_rl/models/final/`):**
  - `ppo_selector_hybrid_final.zip` (`seed=777`, SHA-256 `c98f83b5...`, `[64, 64]` Tanh MLP, `lr=1.5e-4`, `ent_coef=0.06`).
  - `ppo_selector_ml_only_diagnostic.zip` (`seed=123`, SHA-256 `d5b44a5b...`, `[64, 64]` Tanh MLP).
- **Critical Finding 1 — Step-20k Validation Peak-Selection Bias & Mode Collapse (`FAIL`):**
  In `artifacts/meta_rl/training_logs/ppo_training_summary.json`, `seed=777` peaked at **step 20,000** (`val_score=2.0546`, `NO_TRADE=0.06%`) and degraded across 40k–120k (`1.4658..1.3189`). `seed=42` also peaked at step 20,000 (`2.0127`, `NT=0.05%`). All 3 seeds collapsed to disjoint static mixes (`seed=777`: `59.97%` `QP-03`; `seed=42`: `58.85%` `SP-04` + `31.80%` `QP-01`; `seed=123`: `43.89%` `SP-02` + `35.63%` `QP-01`) with **42.4%–59.2% of Test steps `REJECTED`** (`SHORT_NOT_ALLOWED` while flat).
- **Critical Finding 2 — Broken Standalone Inference & Training-Serving Skew (`FAIL`):**
  - `meta_rl/inference/predictor.py:13` imports `CONTEXT_FEATURES` from `meta_rl.data.oof_experience_generator`, which is **missing from the repository** (excluded by `.gitignore` `data/`).
  - `predictor.py:135` hardcodes `causal_trail_ret_20` to `0.0` for all 8 experts, whereas `trading_env.py:183` passes `causal_trail_ret_20_{k} * 100.0`.
- **Finding 3 — Not Genuine Meta-RL (`PARTIAL`):** Standard flat-policy `MaskablePPO` over static+expert features; no inner-loop task adaptation, recurrent hidden state, or meta-objective across tasks. More accurately described as a **contextual PPO specialist selector**.
