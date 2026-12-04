# Phase H5.5 — Risk-Aware Decision Engine

**Status:** `PASS`

`RiskAwareDecisionEngine` (`integration/orchestration/decision_engine.py`) connects:
1. `CandidateAggregator` (H5.2) -> unified, deduplicated, freshness-classified candidates across `quant`, `ml_v2`, `market_lab`, and `tredye_noti`.
2. `MarketStateBuilder` + `DeterministicOrchestrationController` (H5.3) -> `MetaPolicyRecommendation` (or `FallbackPolicy`) + correlation-aware `StrategyConsensusResult`.
3. `PortfolioAllocator` (H5.4) -> deterministic `AllocationResult` under exposure, concentration, short-selling, and exit rules.
4. `RiskExecutionBridge` + `SP-05` + `DeterministicRiskController` (H5.5) -> final deterministic risk gate and `PAPER_TRADING_ONLY = True` paper execution simulation.
5. `audit.py` + `004_orchestration_schema.sql` -> `inputs_hash` reproducibility and non-destructive TimescaleDB persistence in `orchestration_decisions`.
