"""Deterministic Fallback Policy when Meta-RL is unavailable or rejected (H5.3)."""
from __future__ import annotations

from integration.orchestration.contracts import (
    CandidateAggregationResult,
    MetaPolicyRecommendation,
)


class FallbackPolicy:
    """Produces deterministic, source-family balanced strategy weights without forcing a trade."""

    def build_recommendation(
        self,
        agg: CandidateAggregationResult,
        reason: str,
        policy_version: str = "deterministic_fallback_v1",
    ) -> MetaPolicyRecommendation:
        eligible = [c for c in agg.candidates if c.eligibility_status == "ELIGIBLE"]
        if not eligible:
            return MetaPolicyRecommendation(
                policy_version=policy_version,
                recommended_strategy="NO_TRADE",
                strategy_weights={},
                no_trade_prob=1.0,
                used_meta_rl=False,
                fallback_used=True,
                fallback_reason=reason,
                valid=True,
                validation_errors=[],
            )

        # Equal weight per source family, split evenly among strategies in that family
        by_family: dict[str, list[str]] = {}
        for item in eligible:
            by_family.setdefault(item.candidate.source_type, []).append(item.candidate.strategy_id)

        fam_weight = 1.0 / len(by_family)
        weights: dict[str, float] = {}
        for fam, strats in by_family.items():
            per_strat = fam_weight / len(strats)
            for s in strats:
                weights[s] = round(weights.get(s, 0.0) + per_strat, 6)

        return MetaPolicyRecommendation(
            policy_version=policy_version,
            recommended_strategy=None,
            strategy_weights=weights,
            no_trade_prob=0.0,
            used_meta_rl=False,
            fallback_used=True,
            fallback_reason=reason,
            valid=True,
            validation_errors=[],
        )
