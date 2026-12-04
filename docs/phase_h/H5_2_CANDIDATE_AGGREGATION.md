# Phase H5.2 — Unified Candidate Aggregation Engine

**Status:** `PASS`

## Implemented Modules (`integration/orchestration/`)

- `contracts.py` — Versioned `OrchestrationCandidate` & `CandidateAggregationResult` (`1.0.0`).
- `freshness.py` — `classify_candidate_freshness` distinguishing `VALID`, `STALE`, `UNAVAILABLE`, `INSUFFICIENT`, `INVALID`.
- `candidate_identity.py` — `compute_candidate_identity` (deterministic 24-char SHA-256 of `symbol|source_type|strategy_id|direction|prediction_horizon|data_timestamp`).
- `candidate_validator.py` — `validate_and_wrap_candidate` (never mutates original `CandidateSignal`, preserves `None` optional fields).
- `candidate_aggregator.py` — `CandidateAggregator.aggregate` supporting all 4 source families (`quant`, `ml_v2`, `market_lab`, `tredye_noti`), deterministic deduplication, and explicit conflict counts (`bullish_count`, `bearish_count`, `neutral_count`, `unavailable_count`).
