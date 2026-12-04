# B3 Mode Collapse & Seed Instability Analysis

## 1. Evidence of Policy Mode Collapse
Across all 3 training seeds (`42`, `123`, `777`) in `artifacts/meta_rl/checkpoints/hybrid_main_ppo/`:
- Maximum possible action entropy for `Discrete(9)` is `log2(9) = 3.1699` bits.
- Observed test-split entropies are `1.3936` bits (Seed 42), `1.6635` bits (Seed 123), and `1.4762` bits (Seed 777) — **44% to 52.5% of uniform entropy**.
- Each seed collapses onto a **disjoint 2–3 action subset**:
  - **Seed 42:** `sp_04` (`58.85%`), `qp_01` (`31.80%`), `qp_03` (`6.60%`) — `qp_04`, `sp_01`, `sp_02`, `sp_03` have `0` selections.
  - **Seed 123:** `sp_02` (`43.89%`), `qp_01` (`35.63%`), `qp_02` (`17.94%`) — `sp_03`, `sp_04` have `0` selections.
  - **Seed 777 (Frozen Final):** `qp_03` (`59.97%`), `sp_01` (`21.20%`), `sp_04` (`16.57%`) — `qp_01`, `qp_04`, `sp_02` have `0` selections; `sp_03` has `1` selection.

## 2. Proxy-`NO_TRADE` Behavior
- Explicit `NO_TRADE` (action `8`) is nearly unused (`0.40%` in Seed 42, `1.55%` in Seed 123, `0.08%` in Seed 777).
- Instead, Seed 777 selects `qp_03` (`4,336` steps, `59.97%`), which is flat (`proposed_dir == 0`) on `62.2%` of `test` rows, yielding `2,369` `HOLD_CASH` outcomes (`99.7%` of Seed 777's `2,377` `HOLD_CASH` steps).
- Conversely, `sp_03`—which achieved the highest ML long mean `exec_ret_1d` on `test` (`+0.000751`, `n=4,048`)—was selected `0` times by Seeds 42 and 123 and `1` time by Seed 777.
