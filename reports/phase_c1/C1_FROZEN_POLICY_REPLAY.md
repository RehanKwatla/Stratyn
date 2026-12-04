# C1.4 Frozen Policy Diagnostic Replay (Mode A vs. Mode B)

> [!IMPORTANT]
> Mode B results are **diagnostic counterfactuals** on frozen checkpoints trained under Mode A. Masking actions out-of-distribution alters the frozen policy's action probabilities; Mode B must NOT be interpreted as improved trained policy performance.

| Metric | Seed 42 (A -> B) | Seed 123 (A -> B) | Seed 777 (A -> B) |
| --- | --- | --- | --- |
| Entropy (bits) | `1.3936 -> 2.0953` | `1.6635 -> 2.2118` | `1.4762 -> 1.5680` |
| Switch Rate | `16.90% -> 26.81%` | `16.89% -> 39.26%` | `18.73% -> 21.57%` |
| `NO_TRADE` Rate | `0.40% -> 9.64%` | `1.55% -> 18.37%` | `0.08% -> 7.10%` |
| `REJECTED` Count | `4,278 -> 1,700` | `4,099 -> 981` | `3,063 -> 1,504` |
| `SHORT_NOT_ALLOWED` | `3,401 -> 0` | `3,817 -> 0` | `2,298 -> 0` |
| `MARKET_STRESS_HALT` | `752 -> 1,587` | `282 -> 929` | `680 -> 1,266` |
| `HOLD_CASH` | `263 -> 2,434` | `1,525 -> 3,646` | `2,377 -> 3,457` |
| `APPROVED` | `2,638 -> 3,044` | `1,573 -> 2,562` | `1,753 -> 2,227` |
| `FORCED_EXIT` | `51 -> 52` | `33 -> 41` | `37 -> 42` |
| Completed Trades (`BUY+SELL`) | `759 -> 1,112` | `524 -> 1,365` | `391 -> 675` |
| Avg Turnover | `0.03481 -> 0.05145` | `0.02645 -> 0.07066` | `0.02240 -> 0.03646` |
| Sum Reward (`sum_r_risk`) | `-668.96 (-213.90) -> -587.44 (-85.00)` | `-432.29 (-204.95) -> -404.73 (-49.05)` | `-486.18 (-153.15) -> -501.14 (-75.20)` |
