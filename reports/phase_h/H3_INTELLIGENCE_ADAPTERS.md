# Phase H3 — Intelligence Engines & Phase G Adapter Wiring

## 1. Reused Phase G Adapters (`intelligence_service/services/intelligence.py`)

All intelligence calculations remain inside the frozen Phase G / `meta_rl` / `D:\market-lab-audit` modules without duplication or retraining:

- **Quant (`QP-01`..`QP-04`):** `QuantCandidateAdapter(ExpertRegistry)` preserving `QUANT_ELIGIBILITY` (`QP-02: ELIGIBLE`, `QP-04: RESTRICTED`, `QP-01/QP-03: EXCLUDED`).
- **ML V2 (`SP-01`..`SP-04`):** `MLCandidateAdapter(ExpertRegistry)` preserving `ML_ELIGIBILITY` (`SP-02/SP-03: ELIGIBLE`, `SP-01: INVESTIGATE`, `SP-04: EXCLUDED`) and native horizons.
- **Risk Intelligence (`SP-05`):** `RiskIntelligenceAdapter(ExpertRegistry)` returning `RiskAssessment` (`LOW | ELEVATED | HIGH | UNAVAILABLE`) strictly non-directional (`non_directional: true`, no `direction` field).
- **Market Lab:**
  - `SwingCandidateAdapter` wrapping all 23 `D:\market-lab-audit\lab\swing.py` strategies with `evaluation_status="UNVALUATED"` and `None` metadata preserved (never coerced to `0.0`).
  - `SectorMapAdapter` for sector & industry macro sensitivity.
  - `SmartMoneyContextAdapter` enforcing `confirmed_at <= as_of` causal pivot filtering.
  - `ResearchContextAdapter` wrapped with `httpx` timeout and fault isolation.

## 2. Selection & Execution Authority (`intelligence_service/services/orchestration.py`)

- `OrchestrationService.select_candidate` filters strictly on `validity == True`, `evaluation_status == "ELIGIBLE"`, non-zero direction, freshness (`max_age_seconds`), compatible horizon grouping, directional conflict detection (`DIRECTIONAL_CONFLICT_NO_TRADE`), and SP-05 `HIGH` risk gating (`SP05_HIGH_RISK_NO_TRADE`).
- `OrchestrationService.simulate` runs `RiskExecutionBridge.process_candidate` on a snapshot `PortfolioState`, committing state changes only when `risk_decision.approved` and `execution_result.executed` are both `True`.
