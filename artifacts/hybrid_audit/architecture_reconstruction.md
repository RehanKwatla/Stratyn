# STRATYN Hybrid V1 — Reconstructed Runtime Architecture

Reconstructed directly from `integration/hybrid_v1/` source code (`schemas.py`, `market_context.py`, `adapters.py`, `fusion.py`, `orchestrator.py`).

## 1. End-to-End Execution Flow

| Stage | Source File & Symbol | Input | Output | Active in `evaluate_symbol()`? |
|---|---|---|---|---|
| **1. Market Data** | Caller-supplied `pd.DataFrame` | OHLCV + `NIFTY 50` | Raw DataFrames | Yes |
| **2. Market Context** | `market_context.py:MarketContextBuilder.build` | `stock_df`, `benchmark_df` | `SharedMarketContext` | Yes (Causal verified) |
| **3. Quant Specialists** | `adapters.py:QuantSpecialistAdapter.predict` | `symbol`, `stock_df`, `pos_state` | `UnifiedSpecialistOutput` (`QP-01..04`) | Yes (0.0 diff vs native) |
| **4. ML Specialists** | `adapters.py:MLSpecialistAdapter.predict` | `symbol`, `stock_df`, `benchmark_df` | `UnifiedSpecialistOutput` (`SP-01..05`) | Yes (0.0 diff vs native) |
| **5. Signal Fusion** | `fusion.py:SignalFusionEngine.fuse` | `q_outs`, `m_outs`, `ctx`, `pos_state` | `FusionResult` | Yes |
| **6. Risk Gate** | `quant_layer/.../risk_controller.py:RiskController.evaluate_order` | `StrategySignal`, `proposed_weight`, portfolio state | `RiskDecision` | Yes (`sector_map=None`, `return_correlations=None`) |
| **7. Decision Log** | `orchestrator.py:HybridIntelligenceOrchestrator.evaluate_symbol` | All stage outputs | `HybridDecisionRecord` | Yes |
| **8. Execution / Accounting** | `quant_layer/.../execution_simulator.py:ExecutionSimulator` | Orders | `FillRecord` | **NO (Disconnected from orchestrator; standalone loop in `run_phase3_validation.py`)** |

## 2. Disconnected / Inactive Components Identified
- `CoordinatedQuantEngine` (`SignalAggregator`, `ConflictResolver`, `PositionSizer`, `BacktestPortfolio`) is **not** invoked by `HybridIntelligenceOrchestrator`.
- `sp05_risk.RiskController` (`trained_agents/05_risk_aware/sp05_risk.py`) is **not** wired into `HybridIntelligenceOrchestrator`.
- `sector_map` and `return_correlations` are passed as `None` to `RiskController.evaluate_order()`, leaving sector and correlation limits inactive at runtime.
