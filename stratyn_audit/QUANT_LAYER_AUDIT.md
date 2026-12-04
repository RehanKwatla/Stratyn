# STRATYN — QUANT LAYER INTEGRITY AUDIT

**Repository:** `quant_layer/` (`https://github.com/RehanKwatla/Quant-Layer-Stratyn.git`)  
**Pinned Commit:** `7a8dc671fe5b9c53157371fd2fd861ab346c0678` (verified via `git -C quant_layer rev-parse HEAD`; `git status --short` clean; `261` files total).

## 1. Hash Verification (`meta_rl/experts/quant_adapters.py`)
`verify_quant_layer_artifacts()` returned `authentic_ready: true`:
- `frozen_configs.json` (LF-normalized): `4cb27c71986310f8a2933caa3a331dbb91beee0668e88fa0f3459eb68026c83d` (`match=True`)
- **QP-01 (Momentum):** Canonical config JSON SHA-256 = `7E957749BFE998F53F7A0BA73EFDDA5ECEA4E0E673F21A6AEBFE7A9762BB42F9` (`match=True`)
- **QP-02 (Mean Reversion):** Canonical config JSON SHA-256 = `C7839CEFD123940E24AF226D567A8EF761492A06FF39C8120D588FFE7CAAB8C8` (`match=True`)
- **QP-03 (Trend Following):** Canonical config JSON SHA-256 = `17060403C602F3B84F6027EB1CCAC2E7DF84B091CD7B801C87F9575A8C6C2FE1` (`match=True`)
- **QP-04 (Breakout):** Canonical config JSON SHA-256 = `8FBF1806197831F6FD105C2D989A66DFE467CEFCDCD6AD3E414D4F98770DEE99` (`match=True`)
- **Phase 2.6 `accepted_policies.json`:** `8B88D653A3F294398F88B21AE9F04DC76F9D5B15D847C8E60C38577FFF0C426D` (`match=True`)

*(Note: Reference hashes are canonicalized `json.dumps(..., sort_keys=True)` hashes of `quant_layer/artifacts/quant/phase_2_2/calibration/frozen_configs.json` and `phase_2_6/accepted_policies.json`, not raw `.py` file hashes.)*

## 2. Individual Strategy Audit

| ID | Class & File | Indicators & Frozen Params (`frozen_configs.json`) | Entry / Signal Logic | Risk & Holding |
|---|---|---|---|---|
| **QP-01** | `MomentumQuantStrategy` (`momentum_quant/momentum.py`) | ROC (`period=12`, `periods=[5,10,20]`, `w=0.40`), RSI (`period=14`, `70/30`, `w=0.25`), MACD (`12/26/9`, `w=0.35`) | Composite weighted score on `adj_close`; `min_signal_strength=0.15`, `persistence_bars=2` | `holding_period=5`, `min_holding_bars=5`, `min_weight_change=0.06` |
| **QP-02** | `MeanReversionQuantStrategy` (`mean_reversion_quant/mean_reversion.py`) | Rolling Z-score (`window=20`, `entry=2.0`, `exit=0.5`, `max=4.0`, `stop_loss_z=3.5`), OU (`window=60`, `half_life=[1,40]`), ADF (`p<0.05`) | Gates weak signals inside exit band (`|z|<0.5`), blowups (`|z|>3.5`), or invalid OU regimes | `holding_period=3`, `min_holding_bars=3`, `min_weight_change=0.05` |
| **QP-03** | `TrendQuantStrategy` (`trend_quant/trend.py`) | EMA(`20/50`, `w=0.45`), ADX(`14`, `thresh=25`, `min_adx=20`, `w=0.25`), Kalman slope(`Q=0.01, R=1.0`, `w=0.30`) | Composite weighted score gated by `min_signal_strength=0.15`, `min_adx_for_entry=20.0`, `persistence_bars=2` | `holding_period=10`, `min_holding_bars=5`, `min_weight_change=0.02` |
| **QP-04** | `BreakoutQuantStrategy` (`breakout_quant/breakout.py`) | Donchian(`20`, `w=0.55`), ATR(`14`, `exp=1.2`, `w=0.25`), Volume surge(`20`, `1.25`, `min_confirm=1.1`, `w=0.20`) | `w_don * donchian + (1-w_don) * sign(donchian) * conf`; `require_channel_breakout=True` | `holding_period=5`, `min_holding_bars=5`, `min_weight_change=0.05` |

## 3. Adapter & Risk Integration (`meta_rl/experts/quant_adapters.py`)
- `AuthenticQuantAdapter` loads frozen strategies via `StrategyOrchestrator.load_frozen_strategies()`, formats OHLCV to lowercase + UTC timestamp (`_format_quant_df`), and fails closed (`validity=False, proposed_action="ABSTAIN"`) on missing/invalid signals.
- `load_authentic_quant_risk_controller()` imports `RiskController` (`portfolio_risk_quant/risk_controller.py`), which enforces `RiskLimitsConfig` (`max_position_weight`, `max_portfolio_exposure`, `min_cash_reserve`, `max_drawdown_limit`, `daily_loss_limit`, `max_symbol_risk`, `max_sector_exposure`, `correlation_threshold`, `allow_short_selling`).
- **CWD Dependency:** `coordinated_engine.py` uses CWD-relative `artifacts/quant/phase_2_6/accepted_policies.json` — running `pytest` from repo root fails 8 coordination/execution tests with `FileNotFoundError`.
