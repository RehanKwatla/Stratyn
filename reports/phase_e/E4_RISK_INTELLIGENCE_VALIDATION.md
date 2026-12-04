# E4 — Risk Intelligence Validation (`SP-05`)

1. **Incremental Value Beyond Benchmark Regime Features (`meta_split="test"`, `n = 7,290`):**
   - `sIC(sp_05_volatility_forecast, sp05_target_fwd_rv_10) = 0.6860` vs. `sIC(bench_rv20_pctile_252, sp05_target_fwd_rv_10) = 0.1359` (**5.05× stronger** rank correlation with realized 10-day volatility).
2. **Comparison: `DeterministicRiskController` Alone vs. `SP-05` + `DeterministicRiskController` (on Candidate A):**
   - **On `val`:** `net_ret: +10.97% -> +12.08%`, `Sharpe: 1.717 -> 1.978`, `Sortino: 1.980 -> 2.488`, `Max DD: -3.16% -> -2.07%`, `CVaR 5%: -0.00590 -> -0.00530`, `Trades: 800 -> 510`, `Costs: 61,772 -> 37,336` (only `-1.79%` exposure reduction `22.59% -> 20.80%`).
   - **On `test`:** `net_ret: -4.40% -> -1.85%`, `Sharpe: -1.045 -> -0.560`, `Max DD: -8.69% -> -5.38%`, `CVaR 5%: -0.00779 -> -0.00494`, `Trades: 396 -> 281`, `Costs: 28,287 -> 19,314`.
3. **Verdict:** `SP-05` provides genuine, independent risk intelligence beyond both `bench_rv20_pctile_252` and `DeterministicRiskController`.
