# Phase H5.1 — Versioned Decision Contracts

**Status:** `PASS`

All H5 contracts live in `integration/orchestration/contracts.py` (`ORCHESTRATION_SCHEMA_VERSION = "1.0.0"`), preserve `CandidateSignal` 1.0.0 backward compatibility, use UTC timestamps, canonical uppercase symbols, INR currency units, and preserve `None` for unavailable optional values.

## Core Contracts

1. **`OrchestrationCandidate`:** Wraps `CandidateSignal` with `identity_key`, `freshness_status` (`VALID|STALE|UNAVAILABLE|INSUFFICIENT|INVALID`), `eligibility_status` (`ELIGIBLE|EXCLUDED`), and `rejection_reasons: list[str]`.
2. **`CandidateAggregationResult`:** Preserves `symbol`, `as_of_utc`, `candidates`, `bullish_count`, `bearish_count`, `neutral_count`, `unavailable_count`, `source_distribution`, `strategy_distribution`, and `freshness_distribution`.
3. **`MarketStateSnapshot`:** Captures validated `symbol`, `as_of_utc`, `ltp`, `volatility_forecast`, `trend_strength`, `momentum`, `liquidity_volume`, `flow_classification`, `cvd`, `imbalance`, `regime`, `data_freshness`, `source_availability`, and per-feature provenance. Missing features remain `None`.
4. **`MetaPolicyRecommendation`:** `policy_version`, `observation_dim`, `action_space_size`, `recommended_strategy`, `strategy_weights: dict[str, float]`, `no_trade_prob: float | None`, `used_meta_rl: bool`, `fallback_used: bool`, `fallback_reason: str | None`, `valid: bool`, `validation_errors: list[str]`.
5. **`StrategyConsensusResult`:** `action` (`BUY|SELL|HOLD|NO_TRADE`), `selected_strategy`, `contributing_strategies`, `excluded_strategies`, `strategy_weights`, `bullish_score`, `bearish_score`, `disagreement_ratio`, `correlation_note`, `reason_codes`.
6. **`PortfolioStateSnapshot` & `PortfolioConstraints`:** Authoritative capital (`total_value`, `available_capital`, `reserved_capital`), `positions`, `sector_exposure`, `allow_short_selling`, `max_position_weight`, `max_total_exposure`, `max_sector_exposure`, `max_positions`. Missing required fields fail closed.
7. **`AllocationResult`:** `decision_id`, `approved`, `proposed_capital`, `proposed_quantity`, `target_weight`, `capital_before`, `capital_after`, `constraints_applied`, `reasons`, `config_version`.
8. **`OrchestrationDecision` & `DecisionAuditRecord`:** Complete end-to-end decision (`BUY|SELL|HOLD|NO_TRADE`), `paper_trading_only: True`, SP-05 `risk_decision`, `execution_result`, `explanation`, `inputs_hash`, and `created_at_utc`.
