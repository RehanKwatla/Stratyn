# STRATYN ML V2 — Phase 5.3 Specialist Economic Target Specifications

**Generated (UTC):** 2026-12-02T20:52:01.911360+00:00  
**Execution Convention:** Signal at close of bar $t$, enter at `AdjOpen[t+1]`, evaluate to `AdjOpen[t+1+H]` / path `[t+1 .. t+H]`.  
**Transaction Cost Baseline:** `30 bps` round-trip Indian equity delivery cost.  
**Gate 5.3 Status:** **PASS** (Horizon isolation verified: `max_diff_before_horizon = 2.353672812205332e-14`).

---

## 1. Why V2 Replaces Rule-Imitation Labels

V1 trained 4-class classifiers (`HOLD/BUY/SELL/EXIT`) to clone deterministic rule proxies (`momentum_rule_labels`, `trend_rule_labels`, etc.). V2 trains each specialist on **forward realized economic outcomes** tailored to its specific market mechanism, holding horizon, path risk (MFE/MAE), and transaction costs.

---

## 2. Specialist Target Definitions & Horizons

| Specialist | Horizon $H$ | Justification | Continuous / Regression Targets | Probabilistic / Event Targets |
|---|---|---|---|---|
| **SP-01 Momentum** | **10 days** | Multi-day continuation beyond 30 bps delivery cost | `sp01_target_excess_sharpe_10`, `sp01_target_fwd_ret_10` | `sp01_target_cont_long` (net >= +1.0%, MAE > -4%), `sp01_target_cont_short`, `sp01_target_exhaustion` |
| **SP-02 Mean Reversion** | **5 days** | Short-term dislocations revert rapidly or break down | `sp02_target_fwd_ret_5`, `sp02_target_mae_long_5`, `sp02_target_mae_short_5` | `sp02_target_rev_long` (net >= +0.8%, MAE > -3%), `sp02_target_rev_short` |
| **SP-03 Trend Following** | **20 days** | ~1-month trend persistence with controlled path drawdown | `sp03_target_trend_score_20`, `sp03_target_fwd_ret_20` | `sp03_target_uptrend_persist` (net >= +2.0%, MAE > -6%), `sp03_target_downtrend_persist`, `sp03_target_deterioration` |
| **SP-04 Breakout** | **10 days** | Post-breakout expansion vs false-breakout whipsaw | `sp04_target_fwd_ret_10`, `sp04_target_mfe_long_10`, `sp04_target_mae_long_10` | `sp04_target_brk_up_success` (MFE>=2.5%, net>=1%, MAE>-2.5%), `sp04_target_brk_down_success`, `sp04_target_false_brk_risk`, `sp04_target_vol_expansion` |
| **SP-05 Conservative Risk** | **10 days** | Pure non-directional downside risk, vol, & suitability | `sp05_target_fwd_rv_10`, `sp05_target_downside_risk_10`, `sp05_target_suitability` | `sp05_target_tail_loss_prob` (drop <= -4.5%), `sp05_target_high_vol_prob` (RV >= 35%) |

---

## 3. Target Distributions (Development Era 2008–2024, n=413,062)

- `sp01_target_excess_sharpe_10` (continuous): mean = `-0.03583`, std = `1.09437`, median = `-0.0406`, [p05, p95] = `[-1.77684, 1.70259]`
- `sp01_target_fwd_ret_10` (continuous): mean = `0.01026`, std = `0.09935`, median = `0.00268`, [p05, p95] = `[-0.1255, 0.16828]`
- `sp01_target_cont_long` (binary): positive rate = `31.51%`, neg:pos = `2.17:1`
- `sp01_target_cont_short` (binary): positive rate = `28.63%`, neg:pos = `2.49:1`
- `sp01_target_exhaustion` (binary): positive rate = `30.36%`, neg:pos = `2.29:1`
- `sp02_target_fwd_ret_5` (continuous): mean = `0.00513`, std = `0.07029`, median = `0.00013`, [p05, p95] = `[-0.09217, 0.117]`
- `sp02_target_excess_ret_5` (continuous): mean = `0.00279`, std = `0.06413`, median = `-0.00241`, [p05, p95] = `[-0.08252, 0.1054]`
- `sp02_target_rev_long` (binary): positive rate = `30.10%`, neg:pos = `2.32:1`
- `sp02_target_rev_short` (binary): positive rate = `29.56%`, neg:pos = `2.38:1`
- `sp02_target_mae_long_5` (continuous): mean = `0.04533`, std = `0.04431`, median = `0.03307`, [p05, p95] = `[0.00127, 0.1302]`
- `sp02_target_mae_short_5` (continuous): mean = `0.05166`, std = `0.05745`, median = `0.03409`, [p05, p95] = `[0.00056, 0.16275]`
- `sp03_target_fwd_ret_20` (continuous): mean = `0.021`, std = `0.14393`, median = `0.00846`, [p05, p95] = `[-0.17195, 0.25103]`
- `sp03_target_trend_score_20` (continuous): mean = `0.015`, std = `1.00653`, median = `-0.02011`, [p05, p95] = `[-1.55801, 1.68185]`
- `sp03_target_uptrend_persist` (binary): positive rate = `33.13%`, neg:pos = `2.02:1`
- `sp03_target_downtrend_persist` (binary): positive rate = `26.89%`, neg:pos = `2.72:1`
- `sp03_target_deterioration` (binary): positive rate = `46.28%`, neg:pos = `1.16:1`
- `sp04_target_fwd_ret_10` (continuous): mean = `0.01026`, std = `0.09935`, median = `0.00268`, [p05, p95] = `[-0.1255, 0.16828]`
- `sp04_target_mfe_long_10` (continuous): mean = `0.07718`, std = `0.08586`, median = `0.05178`, [p05, p95] = `[0.00283, 0.23458]`
- `sp04_target_mae_long_10` (continuous): mean = `0.06285`, std = `0.05991`, median = `0.04647`, [p05, p95] = `[0.0031, 0.17769]`
- `sp04_target_brk_up_success` (binary): positive rate = `23.22%`, neg:pos = `3.31:1`
- `sp04_target_brk_down_success` (binary): positive rate = `21.44%`, neg:pos = `3.66:1`
- `sp04_target_false_brk_risk` (binary): positive rate = `57.52%`, neg:pos = `0.74:1`
- `sp04_target_vol_expansion` (binary): positive rate = `26.82%`, neg:pos = `2.73:1`
- `sp05_target_fwd_rv_10` (continuous): mean = `0.37855`, std = `0.22203`, median = `0.32587`, [p05, p95] = `[0.1377, 0.8013]`
- `sp05_target_downside_risk_10` (continuous): mean = `0.06319`, std = `0.06038`, median = `0.04668`, [p05, p95] = `[0.00315, 0.17884]`
- `sp05_target_tail_loss_prob` (binary): positive rate = `51.41%`, neg:pos = `0.95:1`
- `sp05_target_high_vol_prob` (binary): positive rate = `44.67%`, neg:pos = `1.24:1`
- `sp05_target_suitability` (continuous): mean = `0.48714`, std = `0.39843`, median = `0.51266`, [p05, p95] = `[0.0, 1.0]`
