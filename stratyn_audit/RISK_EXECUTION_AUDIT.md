# STRATYN — RISKCONTROLLER & EXECUTION AUDIT

## 1. Risk Architecture (`meta_rl/environment/risk_controller.py`)
`DeterministicRiskController` acts as the final deterministic pre-trade gate:
1. **Fail-Closed Input Guard:** Rejects non-finite weights, PnL, drawdown, or invalid market data (`FAIL_CLOSED_INVALID_INPUT`).
2. **Forced Exits on Held Positions (overrides `NO_TRADE` and `BUY`):**
   - `unrealized_pnl_pct <= -position_stop_loss` -> `FORCED_EXIT_STOP_LOSS`
   - `holding_bars >= max_holding_bars` (`60`) -> `FORCED_EXIT_MAX_HOLDING`
   - `portfolio_drawdown >= flatten_drawdown` (`0.20`) -> `FORCED_EXIT_DRAWDOWN_FLATTEN`
3. **De-Risking / Short Guard:** `proposed_direction < 0` exits if `has_pos`, else rejects (`SHORT_NOT_ALLOWED`, `allow_short_selling=False`).
4. **NO_TRADE / HOLD (`proposed_direction == 0`):** Preserves `current_weight` (`KEEP_CURRENT_STATE`).
5. **New BUY Entry (`proposed_direction > 0`):** Blocks if `has_pos` (`ALREADY_IN_POSITION_HOLD`) or `market_bench_dd_60 <= -0.14` (`MARKET_STRESS_HALT`), then delegates to `quant_layer` `RiskController.evaluate_order()` (`using_authentic_quant_risk=True`).

## 2. Verified Defects & Inconsistencies
1. **RiskConfig Defaults vs Documented Config (`FAIL`, High):**
   - `risk_controller.py:15-18` defaults: `max_position_weight=0.95`, `position_stop_loss=0.06`, `halt_drawdown=0.12`.
   - `artifacts/meta_rl/configs/hybrid_training_config.json:44-46`: `0.80`, `0.05`, `0.10`.
   - Both `trading_env.py:73` and `predictor.py:46` instantiate `DeterministicRiskController()` with `RiskConfig()` defaults (`0.95 / 0.06 / 0.12`), so **training, evaluation, and inference all used `0.95 / 0.06 / 0.12`**, not the documented `0.80 / 0.05 / 0.10`.
2. **Dummy `StrategySignal` Metadata (`FAIL`, Medium):**
   - `risk_controller.py:119-139` constructs a synthetic `StrategySignal` with hardcoded `expected_return=0.01`, `estimated_risk=0.20`, `confidence=0.80`, `holding_period=5`, `daily_return=0.0` when calling `quant_layer` `RiskController.evaluate_order()`, preventing authentic `max_symbol_risk` (`0.60`) and `daily_loss_limit` (`0.10`) checks from using real values.
3. **Specialist Switching Liquidation Risk (`PARTIAL`, Medium):**
   - Switching to a specialist with `proposed_dir == -1` while holding a long position triggers `EXIT_EXISTING_POSITION` immediately, regardless of whether the prior specialist still holds.

## 3. Execution Simulator (`meta_rl/environment/execution_engine.py`)
- `DeliveryExecutionEngine` fills at `next_open`, marks to `next2_open`, suspends on `is_zero_volume`, enforces `min_trade_notional=100.0` and cash sufficiency, and deducts `15 bps` one-way (`30 bps` round-trip).
- **No Trade Ledger / OMS:** Only in-memory `PortfolioState` and per-step `episode_history` dicts exist.
