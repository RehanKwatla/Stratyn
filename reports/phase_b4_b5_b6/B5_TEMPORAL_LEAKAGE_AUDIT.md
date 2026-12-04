# B5 Temporal Leakage Audit

## 1. Chronological Split & Embargo Verification
From `artifacts/ml/v2/data_audit/chronological_split_manifest.json` and `Data/meta_rl/hybrid_experience_eval30.parquet`:
- `train`: `2018-02-15` to `2022-12-30` (`36,450` rows in parquet)
- `val`: `2023-01-16` to `2024-09-30` (`11,070` rows)
- `test`: `2024-10-15` to `2025-10-06` (`5,790` rows)
- `final_holdout`: `2025-10-21` to `2026-10-23` (`5,810` rows)
- `excluded_boundary`: `6,000` rows purged/embargoed (`purge_bars = 21`, `embargo_bars = 10`, `max_horizon_bars = 20`, `execution_entry_lag = 1`).
- Verified `train_max < val_min`, `val_max < test_min`, `test_max < holdout_min` programmatically in `test_b5_reproducibility_suite.py`.

## 2. Causality of `causal_trail_ret_20` & Execution
- `causal_trail_ret_20_{k}` uses `.shift(1)` on `exec_ret_1d` (`next2_open / next_open - 1`) before the 20-bar rolling sum, ensuring bar `t` only sees returns completed prior to `t`.
- `next_open` (`t+1` open) is used for order execution and `next2_open` (`t+2` open) for 1-bar holding valuation. Note: `TradingEnv` computes `pre_eq` and `curr_w` at `fill_next` (`t+1` open) so `target_weight * pre_eq` aligns with `fill_price = fill_next`.
