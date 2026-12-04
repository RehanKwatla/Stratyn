# G7 — Integration Testing and Performance

## 1. Test Results (`D:\06_MetaRL\.venv311\Scripts\python.exe`, `Python 3.11.15`)
- **Phase G Integration Suite (`integration/tests/test_phase_g_integration.py`):**
  - **`16 passed in 10.60s`** (`0` failed, `0` skipped).
  - Covers: `CandidateSignal` schema/UTC/JSON/`None` preservation, all 23 Market Lab swing strategies, `SmartMoneyContextAdapter` (`confirmed_at <= as_of`), `SectorMapAdapter`, `ResearchContextAdapter` fault isolation, `CanonicalSymbolMapper`, `normalize_ist_to_utc`, OHLCV validation (`STALE_OR_MISSING_DATA`), live quote staleness & offline fault isolation, `QuantCandidateAdapter`, `MLCandidateAdapter`, `RiskIntelligenceAdapter` (`SP-05`), `compute_fast_causal_trail_ret_20` parity (`< 1e-6`), and `RiskExecutionBridge` (`PAPER_TRADING_ONLY = True`).
- **Full 12-Suite Combined Regression (`test_phase_g_integration.py` + `test_d_reliability_and_reproducibility.py` + `test_c3` + `test_c2` + `test_c1` + `test_b4` + `test_b5` + `test_b6` + `test_b2_b3` + `test_feature_parity` + `test_meta_rl_suite` + `test_v2_suite`):**
  - **`108 passed in 77.61s`** (`0` failed, `0` skipped, `0` warnings).

## 2. G7.7 Latency Benchmark (`g7_latency.py`, `RELIANCE`, `n = 10` iterations)
| Stage | `p50` | `p95` | `p99` |
|---|---|---|---|
| Data Retrieval (`ParquetHistoricalProvider`) | `72.22ms` | `180.51ms` | `237.11ms` |
| Market Lab 23 Swing Strategies | `10.56ms` | `12.40ms` | `12.71ms` |
| STRATYN Quant + ML + `SP-05` Adapters | `457.42ms` | `536.33ms` | `544.87ms` |
| Fast `causal_trail_ret_20` | `4.40ms` | `8.34ms` | `9.25ms` |
| Risk & Execution Bridge | `0.20ms` | `0.26ms` | `0.27ms` |
| **End-to-End Pipeline** | **`547.70ms`** | **`673.06ms`** | **`703.61ms`** |

End-to-end `p99 = 703.61ms` is **well below the `< 2,000ms` Phase F handoff target**.
