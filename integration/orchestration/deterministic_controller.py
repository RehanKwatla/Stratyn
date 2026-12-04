"""Deterministic Orchestration Controller (H5.3)."""
from __future__ import annotations

from integration.orchestration.contracts import (
    CandidateAggregationResult,
    MarketStateSnapshot,
    MetaPolicyRecommendation,
    StrategyConsensusResult,
)
from integration.orchestration.fallback_policy import FallbackPolicy
from integration.orchestration.meta_policy_adapter import MetaPolicyAdapter
from integration.orchestration.strategy_consensus import StrategyConsensusEngine


class DeterministicOrchestrationController:
    """Validates Meta-RL recommendations, applies deterministic fallback, and computes consensus."""

    def __init__(
        self,
        meta_adapter: MetaPolicyAdapter | None = None,
        fallback_policy: FallbackPolicy | None = None,
        consensus_engine: StrategyConsensusEngine | None = None,
    ) -> None:
        self.meta_adapter = meta_adapter or MetaPolicyAdapter()
        self.fallback_policy = fallback_policy or FallbackPolicy()
        self.consensus_engine = consensus_engine or StrategyConsensusEngine()

    def orchestrate(
        self,
        agg: CandidateAggregationResult,
        market_state: MarketStateSnapshot,
    ) -> tuple[MetaPolicyRecommendation, StrategyConsensusResult]:
        rec = self.meta_adapter.recommend(market_state)
        if not rec.valid or rec.fallback_used:
            rec = self.fallback_policy.build_recommendation(
                agg=agg,
                reason=rec.fallback_reason or "DETERMINISTIC_FALLBACK",
            )
        consensus = self.consensus_engine.evaluate(agg=agg, policy_rec=rec)
        return rec, consensus
