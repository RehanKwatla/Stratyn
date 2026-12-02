# STRATYN — ML Phase 1: Regime-Conditional Performance & Complementarity Audit

**Phase:** Research & Diagnostic Only (Zero Model Modifications)  
**Date:** 2026-12-03  
**Universe:** 30 Stratified Indian Equities (12 NIFTY Bluechips + 18 High/Mid/Low Liquidity Stocks) + `NIFTY 50` Benchmark  
**Evaluation Window:** `2023-04-03` to `2026-10-23` (842 common trading days; strictly post-train and post-val for all 5 models)  
**Sub-periods:** Unexposed (`2023-04-03` to `2025-10-20`, 628 days) vs. Previously Exposed Quant Window (`2025-10-21` to `2026-10-23`, 213 days)  
**Preservation Check:** 103/103 model, config, scaler, and code files verified byte-for-byte identical (`0` mismatches) in [`model_preservation_hashes.json`](file:///D:/06_MetaRL/artifacts/ml/regime_audit/model_preservation_hashes.json).

---

## 1. Executive Summary & Overall Classification

**Overall Architecture Classification:**  
**C — Existing specialists lack sufficient complementary value and need redesign.**

While isolated pockets of positive Long-Only Sharpe appear in specific regimes (notably `SP-02_LO` in `Bull / low vol` with Sharpe `+2.802`, `95% CI [1.577, 6.162]`), **regime-conditional specialist selection fails to survive out-of-sample walk-forward validation**:
- **Walk-Forward Regime Selection (Long-Only, 6 rolling 6-month folds):** Net Sharpe **`0.306`** (`+3.58%` total return), underperforming `EqualWeight_5ML_LO` (`0.313`), `SP-01_LO` alone (`0.587`), and `NIFTY50_BH` (`0.429`).
- **Walk-Forward Regime Selection (Long/Short):** Net Sharpe **`0.000`** (`-0.34%` total return), and with No-Trade filter **`0.050`** (`+0.31%`).
- **SP-05 Decomposition:** The deterministic `RiskController` alone (`SP-05_controller_only_LO`) achieves Sharpe **`1.205`** (`+31.96%` return, `-11.21%` MaxDD) by halting exposure during market stress, whereas the `SP-05` neural policy alone (`SP-05_neural_LO`) achieves only Sharpe **`0.262`** (`+2.80%` return).

---

## 2. Causal Market Regime Framework

Documented in [`regime_definitions.json`](file:///D:/06_MetaRL/artifacts/ml/regime_audit/regime_definitions.json). All indicators are strictly causal at close of bar $t$:
- **A. Market Direction (`NIFTY 50`):** `Bullish` ($R_{20}>2\%, R_{60}>2\%, \text{EMA}_{20}>\text{EMA}_{50}$; 191 days), `Bearish` ($R_{20}<-2\%, R_{60}<-2\%, \text{EMA}_{20}<\text{EMA}_{50}$; 68 days), `Sideways` ($|R_{20}|\le 2\%, |R_{60}|\le 4\%$; 207 days), `Transition` (conflicting signals; 376 days).
- **B. Volatility (`NIFTY 50` 252d percentile of $\text{RV}_{20}$):** `Low` ($<0.33$), `Medium` ($0.33\text{--}0.67$), `High` ($>0.67$).
- **C. Trend Strength (per-stock):** `Strong trend` ($\text{ADX}_{14}\ge 25, \text{ER}_{20}\ge 0.35$), `No meaningful trend` ($\text{ADX}_{14}<18, \text{ER}_{20}<0.25$), `Weak trend`.
- **D. Price Behaviour (per-stock):** `Breakout / expansion`, `Trending`, `Mean-reverting`, `Unstable / transition`.
- **E. Liquidity (per-stock cross-sectional tertile of 20d median rupee turnover):** `High`, `Medium`, `Low`.

---

## 3. Regime-Specialist Performance Matrix (Long-Only & Long/Short Net Sharpe)

Full results in [`regime_specialist_matrix.csv`](file:///D:/06_MetaRL/artifacts/ml/regime_audit/regime_specialist_matrix.csv) and [`model_regime_performance.csv`](file:///D:/06_MetaRL/artifacts/ml/regime_audit/model_regime_performance.csv) (10 bps one-way cost + 50 bps/yr short borrow).

| Market Regime (Days) | SP-01 (LO / LS) | SP-02 (LO / LS) | SP-03 (LO / LS) | SP-04 (LO / LS) | SP-05 Neural (LO) | SP-05 GateOnly (LO) | NIFTY50 B&H |
|---|---|---|---|---|---|---|---|
| **Bull / low vol** (139) | +0.794 / +0.178 | **+2.802** / -1.832 | -0.697 / -0.662 | -1.700 / -1.669 | +1.496 | +1.833 | +2.526 |
| **Bull / high vol** (97) | +0.124 / -0.742 | -0.112 / +1.454 | -1.563 / -2.191 | +1.015 / +0.137 | +0.331 | +1.145 | -1.242 |
| **Bear / low vol** (32*) | +4.399 / +4.288 | +0.296 / -0.243 | +4.891 / +2.743 | +1.239 / -1.649 | +2.524 | +2.771 | +0.936 |
| **Bear / high vol** (76) | -0.906 / -2.398 | +1.025 / +1.675 | -3.692 / -1.903 | -2.681 / -2.096 | +2.423 | +0.222 | +0.832 |
| **Sideways** (207) | +1.687 / -1.338 | +1.519 / +0.292 | +0.462 / -0.672 | -0.364 / -1.077 | -1.407 | **+3.075** | +1.858 |
| **Transition** (288) | +0.284 / -0.163 | -0.566 / +0.084 | +0.465 / +0.373 | +0.096 / -0.718 | -0.114 | -0.100 | +0.065 |

*\*`Bear / low vol` has only 32 days (`adequate_sample = false`).*

---

## 4. Complementarity, Walk-Forward, & Statistical Validation

- **Correlation & Redundancy ([`specialist_complementarity.json`](file:///D:/06_MetaRL/artifacts/ml/regime_audit/specialist_complementarity.json)):** `SP-01`, `SP-03`, and `SP-05` are moderately correlated in directional scores ($r = 0.343\text{ to }0.505$) and L/S returns ($r = 0.509\text{ to }0.690$). `SP-02` is negatively correlated with `SP-01` ($r = -0.168$ score, $-0.476$ return).
- **SP-05 Filtering:** `SP-05` agreement improves `SP-01` BUY 5d forward return (`+0.231%` vs `-0.138%` when `SP-05` holds), but blocks `772` of `775` `SP-02` BUYs (whose blocked BUYs averaged `+0.419%`).
- **Bootstrap & Multiple Testing ([`statistical_validation.json`](file:///D:/06_MetaRL/artifacts/ml/regime_audit/statistical_validation.json)):** Across 30 `(model x regime)` cells, only `SP-02_LO` in `Bull / low vol` (`p_gt_0 = 0.999`) approaches Bonferroni-adjusted significance ($\alpha = 0.0017$), while `SP-03_LO` in `Bear / high vol` is significantly negative (`95% CI [-4.997, -1.117]`).
- **Visual Diagnostics:** See [`regime_specialist_matrix.png`](file:///D:/06_MetaRL/artifacts/ml/regime_audit/figures/regime_specialist_matrix.png), [`sharpe_drawdown_by_regime.png`](file:///D:/06_MetaRL/artifacts/ml/regime_audit/figures/sharpe_drawdown_by_regime.png), [`model_correlation_heatmap.png`](file:///D:/06_MetaRL/artifacts/ml/regime_audit/figures/model_correlation_heatmap.png), [`conditional_selection_vs_independent.png`](file:///D:/06_MetaRL/artifacts/ml/regime_audit/figures/conditional_selection_vs_independent.png), and [`performance_stability_over_time.png`](file:///D:/06_MetaRL/artifacts/ml/regime_audit/figures/performance_stability_over_time.png).

---

## 5. Final Specialist Classifications & Answers to Phase 1 Questions

| Specialist | Classification | Rationale |
|---|---|---|
| **SP-01 Momentum ML** | **NOT USEFUL** | L/S Sharpe `-0.492`; L/O Sharpe `0.604` fails in exposed 2025–2026 (`0.124`) and clones basic rules. |
| **SP-02 Mean Reversion ML** | **NOT USEFUL** | Strong in `Bull / low vol` (`+2.802`), but fails in `Transition` (`-0.566`) and exposed 2025–2026 (`-0.439`); trained on unadjusted prices. |
| **SP-03 Trend Following ML** | **REDUNDANT** | Correlated with `SP-01` ($r=0.690$ return), negative overall Sharpe (`-0.164` LO, `-0.537` LS), unadjusted prices. |
| **SP-04 Breakout ML** | **NOT USEFUL** | Negative Sharpe in both LO (`-0.293`) and LS (`-1.032`), collapses in 2025–2026 (`-2.157` LO). |
| **SP-05 Conservative ML** | **RISK-FILTER** | Neural policy alone is weak (Sharpe `0.262`); deterministic `RiskController` delivers Sharpe `1.205` and capital preservation. |

### Answers to the 7 Core Questions
1. **Does the specialist philosophy have empirical support?** Conceptually yes (e.g., `SP-02` vs `SP-01` negative correlation), but **not with the current rule-cloning checkpoints**, whose regime rankings are unstable out-of-sample.
2. **Which models should be retained?** Only `SP-05`'s deterministic `RiskController` (`sp05_risk.py`).
3. **Which models require retraining?** All five neural policies (`SP-01` through `SP-05`), using adjusted OHLCV and economic/return-based targets.
4. **Which models should be used only as risk filters?** `SP-05`'s `RiskController` (and `SP-05` only after retraining).
5. **Does regime-aware selection outperform naive combination?** **No.** Walk-forward `Regime_Sel_LO` (Sharpe `0.306`) underperformed `EqualWeight_5ML_LO` (`0.313`) and `SP-01_LO` (`0.587`).
6. **Is the system ready for Quant + ML integration?** **No.**
7. **What must happen before final Meta-RL training?** (a) Fix unadjusted prices in `SP-02`/`SP-03`/`SP-04`, (b) retrain specialists on return/risk-adjusted objectives rather than rule-imitation, (c) recalibrate confidence to realized outcomes, and (d) verify incremental value over the 4 Quant strategies.
