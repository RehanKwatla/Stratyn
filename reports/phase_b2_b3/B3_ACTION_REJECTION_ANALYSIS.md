# B3 Action Rejection Analysis

## 1. Overall Rejection Rates on Test Split (`7,230` steps)
- **Seed 42:** `4,278` rejected (`59.17%`), `2,638` approved, `263` `HOLD_CASH`, `51` `FORCED_EXIT`
- **Seed 123:** `4,099` rejected (`56.69%`), `1,577` approved, `1,525` `HOLD_CASH`, `31` `FORCED_EXIT` (note: `exec` counts differ from `APPROVED` when already in position)
- **Seed 777:** `3,063` rejected (`42.37%`), `1,753` approved, `2,377` `HOLD_CASH`, `37` `FORCED_EXIT`

## 2. Root-Cause Breakdown of `REJECTED` Outcomes
Across all 3 seeds, **75% to 93% of all rejections are `SHORT_NOT_ALLOWED`**, caused by PPO selecting a specialist whose `proposed_dir == -1` while the portfolio is flat (`current_weight == 0.0`, `allow_short_selling == False`):

| Rejection Reason | Seed 42 | Seed 123 | Seed 777 |
| --- | --- | --- | --- |
| `SHORT_NOT_ALLOWED` | `3,401` (`79.5%`) | `3,817` (`93.1%`) | `2,298` (`75.0%`) |
| `MARKET_STRESS_HALT` (`bench_dd_60 <= -0.14`) | `752` (`17.6%`) | `282` (`6.9%`) | `680` (`22.2%`) |
| `max_drawdown_circuit_breaker` (`>= 0.120`) | `125` (`2.9%`) | `0` (`0.0%`) | `85` (`2.8%`) |
| **Total Rejected** | **`4,278`** | **`4,099`** | **`3,063`** |

## 3. Top Rejected Specialists
- **Seed 42:** `qp_01|SHORT_NOT_ALLOWED` (`2,105`), `sp_04|SHORT_NOT_ALLOWED` (`889`), `sp_04|MARKET_STRESS_HALT` (`752`)
- **Seed 123:** `qp_01|SHORT_NOT_ALLOWED` (`2,109`), `qp_02|SHORT_NOT_ALLOWED` (`1,019`), `sp_02|SHORT_NOT_ALLOWED` (`634`)
- **Seed 777:** `sp_01|SHORT_NOT_ALLOWED` (`857`), `qp_03|SHORT_NOT_ALLOWED` (`689`), `sp_04|SHORT_NOT_ALLOWED` (`620`), `sp_01|MARKET_STRESS_HALT` (`320`)
