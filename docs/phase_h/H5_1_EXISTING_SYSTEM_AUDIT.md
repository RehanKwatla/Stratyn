# Phase H5.1 — Existing System Audit

**Status:** `PASS`

## 1. Audited Components & Current Pipeline

1. **Candidate Sources:**
   - **Quant (`QP-01`..`QP-04`):** `QuantCandidateAdapter` (`integration/stratyn_adapters.py`) via `ExpertRegistry`.
   - **ML V2 (`SP-01`..`SP-04`):** `MLCandidateAdapter` (`integration/stratyn_adapters.py`) via `ExpertRegistry`.
   - **Market Lab (23 Swing Strategies):** `SwingCandidateAdapter` (`integration/market_lab_adapters.py`), computed in-process on `ParquetHistoricalProvider` frames.
   - **Tredye Noti (`tredye_noti`):** `TredyeCandidateAdapter` + `TredyeFlowContextAdapter` (`intelligence_service/flow_engine/`).
2. **Contract & Selection:**
   - `CandidateSignal` (`integration/candidate_contract.py`, `SCHEMA_VERSION = "1.0.0"`, `SourceType = Literal["quant", "ml_v2", "market_lab", "tredye_noti"]`, `None`-preserving).
   - `CandidateSelectorPort` (`intelligence_service/services/orchestration.py`) handles horizon/staleness filtering.
3. **Risk & Execution Boundary:**
   - **SP-05:** `RiskIntelligenceAdapter` (`integration/stratyn_adapters.py`) outputs non-directional `RiskAssessment` (`LOW` / `MEDIUM` / `HIGH` / `UNAVAILABLE`).
   - **Deterministic Risk & Execution:** `DeterministicRiskController` (`meta_rl/environment/risk_controller.py`, `RiskConfig`: `max_position_weight=0.95`, `position_stop_loss=0.06`, `max_holding_bars=60`, `halt_drawdown=0.12`, `flatten_drawdown=0.20`, `market_stress_dd=0.14`, `allow_short_selling=False`) + `RiskExecutionBridge` (`integration/risk_execution_bridge.py`, `PAPER_TRADING_ONLY = True`).

## 2. Gaps Addressed by Phase H5

- **Unified Candidate Aggregation (H5.2):** Combine all 4 sources with explicit freshness/validity states (`VALID`, `STALE`, `UNAVAILABLE`, `INSUFFICIENT`, `INVALID`), deterministic identity, and conflict distribution without collapsing opposing signals.
- **Hybrid Meta-RL Strategy Orchestration (H5.3):** Construct validated `MarketStateSnapshot`, query constrained Meta-RL policy (`HybridSelectorPredictor`) with deterministic fallback, resolve conflicts transparently, and produce explainable `StrategyConsensusResult`.
- **Portfolio Intelligence & Allocation (H5.4):** Enforce capital, exposure, concentration, existing-holding, short-selling, and exit rules deterministically.
- **Unified Decision Pipeline & Audit (H5.5):** Connect H5.2 -> H5.3 -> H5.4 -> SP-05 -> `RiskExecutionBridge`, persist `OrchestrationDecision` / `DecisionAuditRecord` in TimescaleDB, and expose via Python (`8100`) and Rust (`8080`).
