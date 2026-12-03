# STRATYN — Phase 5.8 Meta-RL Interface Specification

**Status:** Technical Specification Only (No Meta-RL Model Trained or Modified)  
**Compatible With:** `integration/hybrid_v1/schemas.py` (`MetaRLStateContract`), `trained_agents_v2/` (`V2PredictionOutput`), and deterministic `RiskController`.

---

## 1. Architectural Hierarchy & Hard Safety Invariant

```text
Market OHLCV + NIFTY 50 (strictly causal <= t)
   ├── Quant Layer (QP-01..QP-04, frozen) ──┐
   ├── Directional ML V2 (SP-01..SP-04)     ├──► Meta-RL Policy (Weights / Selection / Exposure / NO-TRADE)
   ├── Risk ML V2 (SP-05: non-directional)  │           │
   └── Causal Market Regime + Portfolio ────┘           ▼
                                             Deterministic RiskController (FINAL AUTHORITY; CANNOT BE BYPASSED)
                                                        │
                                                        ▼
                                             ExecutionSimulator (t+1 Open fill, Phase 2.7 costs)
```

**Non-Negotiable Safety Rule:** Meta-RL proposals are strictly **advisory target weights / actions**. Every proposed order passes through the deterministic `RiskController` (`position_stop_loss`, `max_holding_bars`, `halt_drawdown`, `flatten_drawdown`, `recent_loss_halt`, `max_vol_percentile`, `market_stress_dd`, `gross_exposure_limit`). Meta-RL can reduce exposure or select `NO_TRADE`, but can never override a `RiskController` halt or forced `EXIT`.

---

## 2. Observation Space Schema (`MetaRLObservationV2`)

All observations at decision timestamp $t$ (close of bar $t$) must be strictly causal:

### A. Frozen Quant Specialist Features (4 strategies × 4 dims = 16 dims)
For each `QP-01`, `QP-02`, `QP-03`, `QP-04`:
- `q_directional_score` $\in [-1, 1]$
- `q_confidence` $\in [0, 1]$
- `q_expected_return` (clipped $[-0.2, 0.2]$)
- `q_available` $\in \{0, 1\}$

### B. Directional ML V2 Specialist Features (4 specialists × 5 dims = 20 dims)
For each `SP-01 V2`, `SP-02 V2`, `SP-03 V2`, `SP-04 V2`:
- `m_directional_score` $\in [-1, 1]$
- `m_expected_return` (native horizon regression head, clipped $[-0.25, 0.25]$)
- `m_confidence` $\in [0, 1]$ (temperature-calibrated)
- `m_uncertainty` $\in [0, 1]$ (normalized binary prediction entropy)
- `m_available` $\in \{0, 1\}$
*(Note: Because `SP-01 V2` and `SP-03 V2` exhibit $r = 0.883$ score correlation, Meta-RL should receive both availability flags and specialist reliability histories, or apply orthogonalized weighting.)*

### C. Non-Directional Risk ML V2 (`SP-05 V2` = 5 dims)
- `sp05_downside_risk_10` $\in [0, 0.5]$
- `sp05_fwd_rv_10` $\in [0, 3.0]$
- `sp05_tail_loss_prob` $\in [0, 1]$
- `sp05_trade_suitability` $\in [0, 1]$
- `sp05_available` $\in \{0, 1\}$
*(SP-05 strictly has `directional_score = 0.0` and `expected_return = None`.)*

### D. Causal Market Regime Context (11 dims)
- One-hot `regime_mkt_dir` (`Bullish`, `Bearish`, `Sideways`, `Transition`: 4 dims)
- One-hot `regime_vol` (`Low`, `Medium`, `High`: 3 dims)
- Scalar stock/market state: `adx_14 / 100`, `efficiency_ratio_20`, `rv_20`, `bench_dd_60` (4 dims)

### E. Portfolio & Execution State (6 dims)
- `current_position_weight` $\in [-1, 1]$
- `unrealized_pnl_scaled`
- `holding_bars_scaled`
- `portfolio_drawdown` $\ge 0$
- `portfolio_gross_exposure` $\ge 0$
- `cash_fraction` $\in [0, 1]$

### F. Causal Rolling Specialist Reliability (8 dims — observable at $t$ only)
- Rolling trailing 20-bar realized directional accuracy / IC of each of `QP-01..04` and `SP-01..04` computed strictly on completed outcomes with `outcome_end_date <= t`!

**Total Observation Vector:** ~66 float32 features, all strictly causal and finite.

---

## 3. Action Space Specification

Hierarchical / continuous-discrete hybrid action at bar $t$ for symbol $i$:
1. **Discrete Gate / Mode (`action_type`):**
   - `0`: `NO_TRADE` (stay flat / hold zero new risk)
   - `1`: `LONG` (allocate long weight)
   - `2`: `SHORT` (only when `allow_short=True`)
   - `3`: `EXIT` (flatten existing position)
2. **Continuous Specialist Weights (`w_spec` $\in \Delta^7$ or $[-1, 1]^8$):** Softmax weights over active directional specialists (`QP-01..04`, `SP-01..04`).
3. **Exposure Multiplier (`alpha_exp` $\in [0, 1]$):** Scales proposed position size within `max_position_weight`, further modulated by `SP-05` suitability and hard-capped by `RiskController`.

---

## 4. Reward Function Design

Step reward $r_{t+1}$ from `AdjOpen[t+1]` to `AdjOpen[t+2]` (after `RiskController` enforcement and Phase 2.7 transaction costs):

\[
R_{t+1} = r^{\text{net}}_{t+1} - \lambda_{\text{dd}} \cdot \max(0, \Delta \text{DD}_{t+1}) - \lambda_{\text{turn}} \cdot \text{Turnover}_{t+1} - \lambda_{\text{risk}} \cdot \mathbb{I}(\text{RiskOverride}_{t+1}) + \lambda_{\text{nt}} \cdot \mathbb{I}(\text{NO\_TRADE} \land r^{\text{bench}}_{t+1} < -\tau)
\]

- **Net Portfolio Return ($r^{\text{net}}_{t+1}$):** After actual Phase 2.7 delivery slippage/spread/STT/stamp/exchange/GST costs.
- **Drawdown Penalty ($\lambda_{\text{dd}}$):** Penalizes increases in portfolio drawdown to encourage capital preservation.
- **Turnover Penalty ($\lambda_{\text{turn}}$):** Discourages churning between correlated specialists.
- **Risk Violation Penalty ($\lambda_{\text{risk}}$):** Penalizes proposing trades rejected by `RiskController`.
- **Abstention Alignment:** `NO_TRADE` incurs zero turnover and zero downside exposure during high-risk / low-conviction periods (rewarded naturally via avoided losses + lower volatility/drawdown).

---

## 5. Training & Environment Data Requirements

1. **Leak-Free Episode Boundaries:** Train episodes strictly within `2008-01-01`–`2022-12-30` (or precomputed out-of-fold specialist predictions from `val` / walk-forward folds to avoid overfitting Meta-RL to in-sample specialist accuracy!).
   - **Critical Requirement:** Specialist predictions fed to Meta-RL training MUST be **strictly out-of-sample** relative to the specialists themselves (e.g., expanding walk-forward OOS predictions from `2016–2024`), NOT in-sample specialist training predictions!
2. **Validation & Holdout:** Early-stop Meta-RL on `2023–2024`, evaluate OOS on `2024-10-15`–`2025-10-06`, and test final holdout `2025-10-21`–`2026-10-23` once.
