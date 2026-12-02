# STRATYN — Independent ML Intelligence Audit Report
**Phase:** Audit-Only (Zero Model Modifications)  
**Audit Date:** 2026-12-03  
**Workspace:** `D:\06_MetaRL`  
**Integrity Verification:** 229/229 model, config, script, and dataset files verified unchanged (`mismatches = 0`) via SHA-256 in [`model_hashes_before_after.json`](file:///D:/06_MetaRL/artifacts/ml/audit/model_hashes_before_after.json).

---

## 1. Executive Summary & Overall ML Audit Status

**Overall Status:** **NOT READY FOR META-RL / QUANT INTEGRATION**

All five specialist ML models (`SP-01` through `SP-05`) are **technically well-engineered, loadable, deterministic PyTorch GRU classifiers**, but **empirically ineffective as trading alpha or risk predictors**:

1. **All 5 models are Supervised Behavioral-Cloning Classifiers, NOT Reinforcement Learning policies:** Every model uses an identical 2-layer GRU (`hidden_size=64`, `dropout=0.25`) + static MLP (`16h`) + action head (`64h -> 4`) trained with weighted `CrossEntropyLoss` to imitate **`strategy_derived_proxy` labels** from rule-based heuristics (`HOLD=0, BUY=1, SELL=2, EXIT=3`).
2. **Illusion of High Accuracy:** All five models report **95.2%–99.3% test classification accuracy** on their rule-derived proxy labels, yet **all five produce negative Sharpe ratios in their out-of-sample long/short test backtests** (`-0.145` to `-1.578`) and underperform simple buy-and-hold benchmarks (`NIFTY 50` / Equal-Weight).
3. **Corporate-Action Price Bug (HIGH):** `SP-02`, `SP-03`, and `SP-04` ingest **unadjusted `close` prices** (`adj_close` omitted) from `Data/Raw/indian-market-historical-ohlcv.csv`, which contains **1,580 nonzero stock splits** and **5,338,367 rows where `close != adj_close`**.
4. **Confidence Misalignment (HIGH):** Temperature scaling (`T = 1.19–1.68`) calibrates probabilities against *proxy rule agreement*, not *realized forward returns*. High-confidence `BUY`/`SELL` predictions (~76%–98% confidence) exhibit ~47%–54% 5-day directional hit rates.
5. **Quant Engine Absence:** The four Quant strategy implementations are **not present** in `D:\06_MetaRL`, preventing direct Quant + ML incremental-value testing in this workspace.

---

## 2. Model Inventory & Architecture Summary

| ID | Model Name | Parameters | Seq / Static | Weight File | Overall Readiness |
|---|---|---|---|---|---|
| **SP-01** | Momentum ML | 48,948 | `(30, 30)` / `(6,)` | [`momentum_policy.pt`](file:///D:/06_MetaRL/trained_agents/01_momentum/sp01_momentum_artifacts/momentum_policy.pt) | **NOT READY** |
| **SP-02** | Mean Reversion ML | 50,900 | `(30, 40)` / `(8,)` | [`mean_reversion_policy.pt`](file:///D:/06_MetaRL/trained_agents/02_mean_reversion/mean_reversion_policy.pt) | **NOT READY** |
| **SP-03** | Trend Following ML | 51,284 | `(30, 42)` / `(8,)` | [`trend_following_policy.pt`](file:///D:/06_MetaRL/trained_agents/03_trend_following/outputs/sp03_trend_following/indian_market_run_001/trend_following_policy.pt) | **NOT READY** |
| **SP-04** | Breakout ML | 53,396 | `(30, 53)` / `(8,)` | [`breakout_policy.pt`](file:///D:/06_MetaRL/trained_agents/04_breakout/outputs/sp04_breakout_policy/indian_market_run_001/breakout_policy.pt) | **NOT READY** |
| **SP-05** | Conservative ML | 51,540 | `(30, 43)` / `(12,)` | [`conservative_policy.pt`](file:///D:/06_MetaRL/trained_agents/05_risk_aware/outputs/sp05_conservative_policy/indian_market_run_001/conservative_policy.pt) | **RESEARCH ONLY** (Gate: Cond. Ready) |

---

## 3. Dataset, Feature, and Target/Leakage Findings

- **Raw Dataset ([`indian-market-historical-ohlcv.csv`](file:///D:/06_MetaRL/Data/Raw/indian-market-historical-ohlcv.csv)):** Verified **7,967,459 rows**, **2,704 unique symbols** (2,654 stocks, 17 indices, 17 ETFs, 8 commodities, 8 forex), **1991-01-02 to 2026-10-25**, 38,549 null `close`/`adj_close`, 39,790 invalid OHLC rows, 419,140 zero-volume rows, 0 duplicate `(asset_type, symbol, date)` rows.
- **Data Usage Mismatch:**
  - `SP-01`: Trained only on 12 bluechip CSVs in `data_prepared/` (`2007-09-17` to `2026-10-26`).
  - `SP-02`, `SP-03`, `SP-04`: Use `Data/Raw` with **unadjusted** `close` prices (`HIGH` severity).
  - `SP-05`: Properly adjusts O/H/L by `adj_close / close`.
- **Feature Engineering:** All 5 models share a **30-feature causal base** (`ret_1..60`, `rsi_14`, `macd_*`, `close_ema*`, `adx_14`, `di_diff`, `atr_pct`, `rv_20/60`, `vol_*`, `hl_range`, `gap_open`, `close_loc`, `rel_strength_*`, `bench_*`) plus policy-specific causal extras. Train-only median imputation and z-score scaling (`clip=±5.0`) are embedded inside each `.pt` bundle and match `preprocessing.pkl`.
- **Temporal Splits & Leakage:**
  - `SP-01`: `train<=2021-09-29`, `val<=2023-03-09`, `test>2023-03-09` (strict window isolation; test overlaps Quant exposed window `2025-10-21..2026-10-23`).
  - `SP-02`: `train<=2018-08-10`, `val<=2020-03-30`, `test>2020-03-30` (strict window isolation + 10-bar outcome purge).
  - `SP-03`: `train<=2021-07-12`, `val<=2022-07-26`, `test>2022-07-26` (**MEDIUM:** `strict_window_isolation` omitted, so first 29 bars of val/test overlap prior split windows; test overlaps Quant exposed window).
  - `SP-04`: `train<=2019-10-16`, `val<=2021-02-10`, `test>2021-02-10` (strict window isolation + 10-bar outcome purge).
  - `SP-05`: `train<=2021-09-03`, `val<=2022-10-24`, `test>2022-12-07` (strict window isolation; **HIGH:** `unseen_holdout_cohort` accuracy drops to **86.42%**, balanced accuracy **46.02%**, `SELL F1=0.000`, `ECE=0.1201`).

---

## 4. Empirical Performance, Regime, & Cross-Model Findings

### Recorded Out-of-Sample Test Backtests
- **SP-01:** Total Return **-4.32%**, Sharpe **-0.145**, MaxDD **-16.24%** (NIFTY 50: +26.87%, Sharpe +0.608).
- **SP-02:** L/S Balanced Return **-14.16%**, Sharpe **-0.195**; L/O Balanced Return **+20.33%**, Sharpe **+0.423** (NIFTY 50: +156.14%, Sharpe +1.111). BUY/SELL precision only **22.98% / 22.81%**.
- **SP-03:** SEBI L/O Return **-4.83%**, Sharpe **-0.168**; L/S Return **-16.13%**, Sharpe **-0.536** (SMA50/200 Golden Cross: +20.91%, Sharpe +0.428; NIFTY 50: +35.80%, Sharpe +0.646).
- **SP-04:** L/S Balanced Return **-33.13%**, Sharpe **-0.520**; L/O Balanced Return **-16.88%**, Sharpe **-0.216** (Plain Breakout Baseline: +3.21%, Sharpe +0.123). BUY/SELL precision **21.56% / 17.89%**.
- **SP-05:** Gated Balanced Return **-5.52%**, Sharpe **-1.578**; Ungated Policy Return **-7.56%**, Sharpe **-1.788** (Rule Controller + Gate L/O: +4.95%, Sharpe -0.394).

### Independent 12-Bluechip Evaluation (`2023-04-03` to `2026-10-23`, n=10,595)
- In the **Quant exposed window (`2025-10-21` to `2026-10-23`, n=3,047)**, `BUY` 5-day mean forward returns are negative for `SP-01` (-0.258%), `SP-02` (-0.605%), `SP-04` (-0.564%), and `SP-05` (-0.079%), and barely positive for `SP-03` (+0.073%). `SELL` signals on `SP-01` (+0.322%) and `SP-03` (+0.465%) have positive forward returns (shorting stocks that rise).
- **Cross-Model Score Correlation:** `SP-01` and `SP-03` (`r = +0.527`), `SP-03` and `SP-05` (`r = +0.524`), `SP-01` and `SP-05` (`r = +0.393`) are moderately redundant; `SP-02` is weakly negatively correlated (`r = -0.178` with `SP-01`).
- **Operational Reliability:** All 5 models load in 13.7–58.6 ms, run batch-64 inference in 6.9–14.5 ms, are 100% deterministic, and safely handle NaN/Inf/stale/extreme-shock inputs.

---

## 5. Recommendations Before Meta-RL Integration

1. **Do NOT integrate current ML weights as alpha signals** into Meta-RL; they clone underperforming heuristic rules.
2. **Fix corporate-action price adjustment** (`adj_close / close` factor) in `SP-02`, `SP-03`, and `SP-04` pipelines.
3. **Retrain with economic objectives** (risk-adjusted forward returns, Sharpe/Sortino, or RL reward) rather than rule-imitation proxy labels.
4. **Standardize output contract** (`expected_return`, `estimated_risk`, `uncertainty`, `regime`, `data_quality_status`) and recalibrate confidence against realized trade outcomes.
5. **Leverage `SP-05` `RiskController`** (`sp05_risk.py`) as a deterministic safety gate, separate from the neural policy.
