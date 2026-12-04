# Phase H5.1 — Hybrid Orchestration Architecture

**Status:** `PASS`

## 1. Module Boundaries (`integration/orchestration/`)

- `contracts.py` — Versioned Pydantic v2 contracts (`1.0.0`).
- `freshness.py` & `candidate_identity.py` & `candidate_validator.py` & `candidate_aggregator.py` — H5.2 Unified Candidate Aggregation.
- `market_state.py` & `meta_policy_adapter.py` & `fallback_policy.py` & `deterministic_controller.py` & `strategy_consensus.py` — H5.3 Hybrid Meta-RL Strategy Orchestrator.
- `portfolio_state.py` & `portfolio_constraints.py` & `position_sizing.py` & `portfolio_allocator.py` — H5.4 Portfolio Intelligence & Capital Allocation.
- `decision_engine.py` & `audit.py` — H5.5 Risk-Aware Decision Orchestrator + Audit.

## 2. Decision Sequence

```text
Quant / ML V2 / Market Lab (23) / Tredye
   └─► CandidateAggregator (H5.2: identity, freshness, conflict counts)
          └─► MarketStateSnapshot + MetaPolicyAdapter (H5.3: MaskablePPO or FallbackPolicy)
                 └─► DeterministicController + StrategyConsensus
                        └─► PortfolioAllocator (H5.4: capital, exposure, position/short/exit rules)
                               └─► SP-05 + DeterministicRiskController + RiskExecutionBridge (H5.5)
                                      └─► Paper Simulation (PAPER_TRADING_ONLY=True) + TimescaleDB Audit
```

## 3. API & Persistence Boundaries

- **TimescaleDB (`004_orchestration_schema.sql`):** Non-destructive `orchestration_decisions` table with `CHECK (paper_trading_only = true)`, foreign-keyed to `instruments(symbol_id) ON DELETE RESTRICT`, storing decision inputs/outputs JSONB for reproducibility.
- **Python (`8100`):** `POST /intel/orchestration/decide`, `GET /intel/orchestration/status`, `GET /intel/orchestration/decisions`, `GET /intel/orchestration/decisions/{decision_id}`, `GET /intel/orchestration/portfolio`.
- **Rust (`8080`):** Authenticated proxy routes `/api/v1/orchestration/*` behind `require_bearer_auth` (Bearer + HttpOnly cookie + CSRF Origin validation).
