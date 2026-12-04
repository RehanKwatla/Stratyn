# B5 Data Lineage Audit

## 1. End-to-End Data Lineage Diagram
```
Data/Raw/indian-market-historical-ohlcv.csv (7,967,459 rows, 2,704 symbols, 1991-01-02..2026-10-25)
  │  Corporate-action adjustment, >=800-bar eligibility, invalid OHLC removal
  ▼
artifacts/ml/v2/datasets/adjusted_ohlcv_stocks.parquet (7,512,813 rows, 1,895 symbols)
  + artifacts/ml/v2/datasets/benchmark_nifty50.parquet
  │  build_all_v2_features() + build_benchmark_context_features()
  ▼
artifacts/ml/v2/datasets/v2_panel_master.parquet (1,415,297 rows, 400 symbols, 167 cols)
  │  meta_rl/data/oof_experience_generator.py (QP-01..QP-04 + SP-01..SP-04 OOF + SP-05 + causal_trail_ret_20)
  ▼
Data/meta_rl/hybrid_experience_eval30.parquet (65,120 rows, 30 symbols, 251 cols)
  ├──► Training/Eval: HybridStrategySelectorEnv._build_obs() (104-dim, scaled by context_scaler.json)
  └──► Serving: HybridSelectorPredictor.predict() (live feature build + _compute_causal_trail_rets -> 104-dim)
```
