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
