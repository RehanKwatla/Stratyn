# STRATYN — BACKTEST & EVALUATION AUDIT

## 1. Verified Performance Metrics (`artifacts/meta_rl/evaluation/final_test_evaluation.json`)
All previously reported headline numbers match the underlying JSON artifacts:

| Policy / Benchmark | Split | Net Return | Sharpe | Max DD | `NO_TRADE` | Trades |
|---|---|---:|---:|---:|---:|---:|
| **Hybrid PPO (`seed=777`, Frozen)** | `val` (`2023-01..2024-09`) | +12.45% | +2.063 | -1.68% | 0.06% | 936 |
| **Hybrid PPO (`seed=777`, Frozen)** | `test` (`2024-10..2025-10`) | **-1.79%** | **-0.690** | **-2.77%** | 0.08% | 391 |
| Hybrid PPO (`seed=123`) | `test` | -0.63% | -0.258 | -2.73% | 1.55% | 524 |
| Hybrid PPO (`seed=42`) | `test` | -4.28% | -1.321 | -4.78% | 0.40% | 759 |
| ML-Only Diagnostic PPO (`seed=123`) | `test` | -0.16% | -0.049 | -3.79% | 48.27% | 374 |
| `NO_TRADE_Cash_Only` | `test` | 0.00% | 0.000 | 0.00% | 100.0% | 0 |
| `QP_04_Breakout_Alone` | `test` | -0.77% | -0.191 | -2.88% | 0.00% | 113 |
| `Buy_and_Hold_Eval30_EW` | `test` | -1.33% | +0.034 | -19.35% | — | — |
| `NIFTY_50_Buy_and_Hold` | `test` | -0.37% | +0.050 | -13.06% | — | — |
| **Hybrid PPO (`seed=777`, Frozen)** | `final_holdout` (exposed) | +0.02% | +0.019 | -1.55% | 0.31% | 445 |

- **Statistical Significance (`FAIL`):** 3-seed Test Sharpe mean = `-0.756` (`std = 0.436`). `seed=777` bootstrap 95% CI = `[-2.166, +1.432]`, `p(Sharpe > 0) = 0.308`.
- **Cost Sensitivity (`seed=777` Test):** `15 bps`: `-1.79%` (`-0.690`); `25 bps`: `-2.30%` (`-0.898`); `35 bps`: `-2.66%` (`-1.045`).

## 2. Methodological Assessment
- **Costs & Slippage (`PASS`):** Strategy evaluations deduct `15 bps` one-way (`30 bps` round-trip). Benchmarks (`EW`, `NIFTY 50`) incur `0 bps`.
- **Benchmark Date Alignment (`PARTIAL`):** `baselines.py:233-234` slices `bench.loc[ew_bh.index.min():ew_bh.index.max()]` before `shift(-2)`, which can drop 2 trailing days relative to `ew_bh`.
- **Suitability Verdict:** Suitable **only for offline research iteration** after fixing `meta_rl/data/` and `eval_30` survivorship bias. **Not suitable for paper or live trading.**
