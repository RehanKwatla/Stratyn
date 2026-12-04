# C1.5 Reward and Rejection Analysis

## 1. Reward Function Behavior (`meta_rl/environment/reward_function.py`)
`compute_step_reward()` applies `c_risk = -0.05` (`w_risk_reject = 0.05`) whenever `rdec.action_taken == "REJECTED" or invalid_chosen`.
- **Infeasible `SHORT_NOT_ALLOWED`:** Receives `-0.05` penalty even though shorting is structurally impossible when flat. Across Mode A (`7,230` steps), this accounts for `3,401` (`-170.05` reward), `3,817` (`-190.85`), and `2,298` (`-114.90`) penalties across Seeds 42, 123, and 777.
- **`MARKET_STRESS_HALT` & Drawdown Circuit Breakers:** Also receive `-0.05` when triggered; these risk-policy rejections **should remain** in `DeterministicRiskController` (in Mode B, `MARKET_STRESS_HALT` increased to `1,587`, `929`, `1,266` as the frozen policy substituted other BUY specialists).
- **`HOLD_CASH` / `NO_TRADE` / `APPROVED` / `FORCED_EXIT`:** Receive `r_risk = 0.0` (only `r_ret` and `r_dd` apply).

## 2. Recommendation for Future Training
Keep `w_risk_reject = 0.05` for genuine risk-limit violations (`MARKET_STRESS_HALT`, `max_drawdown_circuit_breaker`), while eliminating structurally impossible `SHORT_NOT_ALLOWED` actions upstream via the state-dependent `action_masks()` during future PPO retraining.
