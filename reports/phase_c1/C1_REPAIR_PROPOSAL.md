# C1 Production Repair Proposal (Awaiting Explicit Approval)

> [!CAUTION]
> **DO NOT APPLY WITHOUT APPROVAL.** Changing `HybridStrategySelectorEnv.action_masks()` alters the action distribution of frozen PPO checkpoints out-of-distribution.

## 1. Exact Source Change Proposed (`meta_rl/environment/trading_env.py:133-147`)
In `HybridStrategySelectorEnv.action_masks()`:
- Compute `price_t = float(row["adj_close"])` and `curr_w = self.portfolio.position_weight(price_t)` (falling back to `0.0 if self.portfolio.shares <= 1e-8 else 1.0`).
- When `curr_w <= 1e-6` and `not self.risk_ctrl.cfg.allow_short_selling`:
  Set `mask[idx] = False` for any specialist `idx in 0..7` where `not np.isfinite(pdir) or int(pdir) not in (-1, 0, 1) or int(pdir) < 0`.
- Keep `mask[8]` (`NO_TRADE`) fallback (`if not np.any(mask): mask[8] = True`).

## 2. Before / After & Impact Summary (`test` split, `7,230` steps)
- **Historical Action Availability:** Masks `12,670–13,967` flat short slots (`21.9%–24.1%` of `57,840` slots) in Mode A trajectories while preserving **100% of valid long exits** (`3,565 / 2,268 / 2,356` in Mode A; `4,118 / 3,325 / 3,210` in Mode B).
- **Reduction in `SHORT_NOT_ALLOWED`:** Drops from `3,401` (Seed 42), `3,817` (Seed 123), and `2,298` (Seed 777) to **`0` across all 3 seeds**.
- **Compatibility & Retraining Requirement:** Frozen checkpoints remain runnable without crashing, **but** Mode B shifts action entropy (`1.39 -> 2.10` on Seed 42), `NO_TRADE` rate (`0.4% -> 9.6%`, `1.6% -> 18.4%`, `0.1% -> 7.1%`), and `MARKET_STRESS_HALT` rejections (`752 -> 1,587` on Seed 42). **PPO retraining IS required** after applying this mask change in production.
- **Risks & Limitations:** Must also be mirrored in `HybridSelectorPredictor.predict()` (`meta_rl/inference/predictor.py`) to preserve training–serving parity.
