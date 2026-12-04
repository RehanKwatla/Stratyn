# C1.2 State-Dependent Feasibility Mask Design

## 1. Causal State-Dependent Feasibility Specification
At decision bar `t`, using **only causal information** (`row["adj_close"]`, `self.portfolio.position_weight(price_t)`, `self.portfolio.shares`, `self.risk_ctrl.cfg.allow_short_selling`):
1. Compute `curr_w = self.portfolio.position_weight(price_t)` if `np.isfinite(price_t) and price_t > 0.0`, else `0.0 if self.portfolio.shares <= 1e-8 else 1.0`.
2. `is_flat = (curr_w <= 1e-6)` (handles zero and floating-point residual positions `<= 1e-6`).
3. Start from base validity (`{k}_valid == 1` and ablation flags).
4. If `is_flat and not self.risk_ctrl.cfg.allow_short_selling`:
   For each specialist `idx in 0..7`: if `mask[idx]` is `True` and (`not np.isfinite(pdir)` or `int(pdir) not in (-1, 0, 1)` or `int(pdir) < 0`), set `mask[idx] = False`.
5. Ensure `if not np.any(mask): mask[8] = True` (`NO_TRADE` fallback).

## 2. Feasibility Matrix
| Portfolio State | Specialist Proposal | Feasibility |
| --- | --- | --- |
| Flat (`curr_w <= 1e-6`) | `BUY` (`+1`) | Available if `{k}_valid == 1` |
| Flat (`curr_w <= 1e-6`) | `HOLD` (`0`) | Available if `{k}_valid == 1` |
| Flat (`curr_w <= 1e-6`) | `SELL` (`-1`) | **Masked (`False`)** when `allow_short_selling == False` |
| Long (`curr_w > 1e-6`) | `BUY` (`+1`) | Available if `{k}_valid == 1` |
| Long (`curr_w > 1e-6`) | `HOLD` (`0`) | Available if `{k}_valid == 1` |
| Long (`curr_w > 1e-6`) | `SELL` (`-1`) | **Available (`True`)** — preserves all valid exits |
| Any | `NO_TRADE` (`8`) | Always available (unless `disable_no_trade=True` and another action is valid) |
