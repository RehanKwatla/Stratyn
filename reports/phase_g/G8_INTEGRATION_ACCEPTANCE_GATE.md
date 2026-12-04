# G8 — Integration Acceptance Gate

| Gate Category | Criterion | Status | Evidence |
|---|---|---|---|
| **Data Integration** | Offline Parquet snapshots, live staleness TTL, IST→UTC, symbol mapping, swappable ports | **PASS** | `market_data.py`, `TestG73MarketDataAndNormalization` |
| **Strategy Integration** | `CandidateSignal` contract, all 23 Market Lab strategies, Quant/ML/`SP-05` adapters | **PASS** | `candidate_contract.py`, `stratyn_adapters.py`, `market_lab_adapters.py` |
| **Risk & Execution** | `DeterministicRiskController` final authority, rejection immutability, `SELL` exit preserved | **PASS** | `risk_execution_bridge.py`, `TestG74StratynAdaptersAndBridge` |
| **Testing & Latency** | `100%` contract/integration tests pass; E2E `p99 = 703.61ms < 2,000ms` | **PASS** | `test_phase_g_integration.py` (`16 passed`), `g7_latency.py` |
| **Integrity & Deployment** | Zero protected-hash drift; `PAPER_TRADING_ONLY = True` (no live brokerage) | **PASS** | All 6 protected SHA-256 hashes unchanged |

**Gate Decision:** **ACCEPTED** — Phase G integration foundation is ready for Phase H/backend wiring (paper-trading only).
