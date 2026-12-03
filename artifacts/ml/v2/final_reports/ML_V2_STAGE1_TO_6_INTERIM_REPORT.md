# STRATYN — ML V2 Stage 1–6 Interim Report (Paused at Stage 7 for `quant_layer/`)

**Date:** 2026-12-03  
**Scope Completed:** Stage 0 (local ML & raw data), Stage 1 (Phase 5.1), Stage 2 (Phase 5.2), Stage 3 (Phase 5.3), Stage 4 (Phase 5.4), Stage 5 (Phase 5.5), Stage 6 (Phase 5.6), and Phase 5.8 Meta-RL Specification.  
**Paused Stage:** **Stage 7 (Phase 5.7 Hybrid Quant + ML V2 Integration)** — `quant_layer/` is an empty directory (`0/167` files) because `.gitmodules` points to `https://github.com/RehanKwatla/Quant-Layer-Stratyn.git` (unavailable via unauthenticated clone).  
**Preservation:** `95/95` V1 ML files and `Data/Raw/indian-market-historical-ohlcv.csv` verified byte-for-byte identical (`0` mismatches) in `v1_v2_preservation_report.json`.

---

## 1. Stage-by-Stage Gate Summary (Stages 1–6)

| Stage | Status | Key Verified Outcome |
|---|---|---|
| **5.1 Financial Data Reconstruction** | **PASS** | Audited 7,967,459 raw rows; verified raw OHLCV already split-adjusted & `adj_close` dividend-adjusted (`div_median_diff=0.000106`); rebuilt `adjusted_ohlcv_stocks.parquet` (7,512,813 rows, 1,895 symbols) + `benchmark_nifty50.parquet` (4,684 bars). |
| **5.2 Chronological Splits & Leakage** | **PASS** | Unified Train (`2008-01-01`–`2022-12-30`), 10d embargo, Val (`2023-01-16`–`2024-09-30`), 9d embargo, Unexposed Test (`2024-10-15`–`2025-10-06`), 10d embargo, Final Holdout (`2025-10-21`–`2026-10-23`, honestly tagged as previously exposed Quant window). Zero sequence-boundary overlap (`SP-03` 29-bar defect eliminated). |
| **5.3 Economic Target Engineering** | **PASS** | Replaced V1 rule-imitation with forward next-open executable targets (`H=5, 10, 20`), MFE/MAE bounds, 30 bps delivery cost hurdles, and non-directional risk/suitability targets for `SP-05`. |
| **5.4 Features & Architecture Research** | **PASS** | Built 84 unique causal features (`max_abs_diff_before_cut=0.0`); benchmarked 5 architectures per specialist on Train → Val ONLY. Selected `linear_baseline` (`SP-01, SP-03, SP-04`) and `gru_multitask` (`SP-02, SP-05`). |
| **5.5 Independent V2 Training** | **PASS** | Saved versioned V2 models, preprocessors, temperature calibrators, and SHA-256 manifests under `trained_agents_v2/01_*..05_*`. |
| **5.6 Independent Model Validation** | **PASS (4/5 READY)** | See Specialist Classification table below. All 8 automated verification tests pass (`1.799s`). |

---

## 2. Specialist Validation & Classification Results

*(Evaluated with 15 bps one-way / 30 bps round-trip delivery cost + 50 bps/yr short borrow, `t+1` open execution.)*

| Specialist | Arch | Unexposed Test IC / AUC | Test LO Sharpe (Ret) | Test LS Sharpe | WF Positive Folds | Unseen-100 IC / AUC | Final Holdout LO Sharpe | Classification |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **SP-01 Momentum** | `linear_baseline` | `+0.0316` / `0.531` | `+0.231` (`+1.98%`) | `-0.648` | `4/5` (`mean IC +0.054`) | `+0.0585` / `0.537` | **`+0.818`** (`+11.81%`) | **REGIME-SPECIALIST (READY)** |
| **SP-02 Mean Reversion** | `gru_multitask` | `+0.0466` / `0.531` | **`+0.900`** (`+15.74%`) | **`+0.735`** | **`5/5`** (`mean IC +0.040`) | `+0.0353` / `0.544` | **`+0.656`** (`+8.56%`) | **DIRECTIONAL SPECIALIST (READY)** |
| **SP-03 Trend Following** | `linear_baseline` | `+0.0571` / `0.522` | `-0.012` (`-2.96%`) | `-1.728` | `4/5` (`mean IC +0.059`) | `+0.1031` / `0.516` | **`+0.599`** (`+7.74%`) | **REGIME-SPECIALIST (READY)** |
| **SP-04 Breakout** | `linear_baseline` | `+0.0194` / `0.545` | `+0.015` (`-2.44%`) | `-1.581` | `5/5` (`mean IC -0.005`) | `+0.0415` / `0.551` | `+0.373` (`+4.18%`) | **REGIME-SPECIALIST (READY)** |
| **SP-05 Conservative Risk** | `gru_multitask` | `rv_ic=+0.572` / `tail_auc=0.610` | Gate MaxDD `-25.3% -> -6.1%` | N/A (Non-Dir) | `5/5` (`mean IC +0.263`) | `auc=0.565` | Gate MaxDD `-17.6% -> -4.5%` | **UNPROVEN (NOT READY)** |

**Baselines for Comparison:**
- Unexposed Test (`2024-10-15`–`2025-10-06`): Equal-Weight Universe `-0.37%` (Sharpe `+0.117`, MaxDD `-25.30%`); NIFTY 50 `+2.91%` (Sharpe `+0.323`, MaxDD `-12.10%`).
- Final Holdout (`2025-10-21`–`2026-10-23`, previously exposed Quant window): Equal-Weight Universe `+3.61%` (Sharpe `+0.334`, MaxDD `-17.62%`); NIFTY 50 `-10.12%` (Sharpe `-0.728`, MaxDD `-15.00%`).

---

## 3. Honest Limitations & Findings Requiring Attention in Stage 7

1. **`SP-01` vs `SP-03` Redundancy:** Score correlation on Test is $r = 0.8833$ because both selected `linear_baseline` over overlapping trend/momentum features. Stage 7 fusion should test pruning or orthogonalizing `SP-03` vs `SP-01`.
2. **`SP-05` Gating Turnover vs Drawdown Protection:** `SP-05` achieves strong volatility (`IC=0.572`) and tail-loss (`AUC=0.610`) ranking and cuts MaxDD across every split (e.g., `-25.3% -> -6.1%` on Test, improving hard-gate Test Sharpe to `+0.174`), but continuous daily scaling (`soft` gate) lost `-0.247` Sharpe on Test due to holding 62% cash in choppy periods with daily rebalancing turnover. Before promoting `SP-05` to `READY`, apply temporal hysteresis/smoothing to its suitability gate or use it solely as a risk-state input to `RiskController` / Meta-RL.
3. **Validation Regime Shift in Calibration:** Because `val` (`2023–2024`) was a strong bull market (EW Sharpe `+3.009`), 1-parameter temperature scaling preserved multi-cycle probabilities much better than isotonic regression (`SP-05 ECE` improved `0.1105 -> 0.0636`), though `SP-03` long-horizon probability ECE remains `0.1274` in choppy regimes.

---

## 4. Next Action Required to Unblock Stage 7–10

Populate `quant_layer/` (from `D:\06_MetaRL\quant_layer` or authenticated clone of `https://github.com/RehanKwatla/Quant-Layer-Stratyn.git`) so we can inspect the frozen Quant policies, wire V2 adapters into `integration/`, run the 9-way Quant vs Hybrid V2 comparative experiments (Stage 7–8), complete the final audit (Stage 9–10), and deliver `ML_V2_MASTER_REPORT.md`.
