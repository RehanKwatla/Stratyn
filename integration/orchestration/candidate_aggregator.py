"""Unified Candidate Aggregation Engine (H5.2)."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from typing import Iterable

from integration.candidate_contract import CandidateSignal
from integration.orchestration.candidate_validator import validate_and_wrap_candidate
from integration.orchestration.contracts import (
    CandidateAggregationResult,
    OrchestrationCandidate,
    ensure_utc,
)


class CandidateAggregator:
    """Aggregates Quant, ML V2, Market Lab, and Tredye candidates with deterministic dedup & conflict preservation."""

    def aggregate(
        self,
        symbol: str,
        candidates: Iterable[CandidateSignal],
        as_of_utc: datetime | None = None,
        max_age_seconds: float | None = 86400.0 * 60.0,
        unavailable_sources: list[str] | None = None,
    ) -> CandidateAggregationResult:
        canon = symbol.strip().upper()
        ref_ts = ensure_utc(as_of_utc) if as_of_utc is not None else datetime.now(timezone.utc)
        raw_list = list(candidates)

        seen: dict[str, OrchestrationCandidate] = {}
        for c in raw_list:
            if c.symbol != canon:
                continue
            wrapped = validate_and_wrap_candidate(c, as_of_utc=ref_ts, max_age_seconds=max_age_seconds)
            # Deterministic dedup: keep first occurrence or prefer VALID over non-VALID
            if wrapped.identity_key not in seen:
                seen[wrapped.identity_key] = wrapped
            elif seen[wrapped.identity_key].freshness_status != "VALID" and wrapped.freshness_status == "VALID":
                seen[wrapped.identity_key] = wrapped

        unique_list = sorted(seen.values(), key=lambda x: (x.candidate.source_type, x.candidate.strategy_id, x.identity_key))

        bullish = sum(1 for x in unique_list if x.eligibility_status == "ELIGIBLE" and x.candidate.direction > 0)
        bearish = sum(1 for x in unique_list if x.eligibility_status == "ELIGIBLE" and x.candidate.direction < 0)
        neutral = sum(1 for x in unique_list if x.eligibility_status == "ELIGIBLE" and x.candidate.direction == 0)
        unavail = len(unavailable_sources or []) + sum(
            1 for x in unique_list if x.freshness_status in ("UNAVAILABLE", "INVALID", "INSUFFICIENT")
        )

        src_dist = dict(sorted(Counter(x.candidate.source_type for x in unique_list).items()))
        strat_dist = dict(sorted(Counter(x.candidate.strategy_id for x in unique_list).items()))
        fresh_dist = dict(sorted(Counter(x.freshness_status for x in unique_list).items()))

        return CandidateAggregationResult(
            symbol=canon,
            as_of_utc=ref_ts,
            total_raw=len(raw_list),
            total_unique=len(unique_list),
            eligible_count=sum(1 for x in unique_list if x.eligibility_status == "ELIGIBLE"),
            bullish_count=bullish,
            bearish_count=bearish,
            neutral_count=neutral,
            unavailable_count=unavail,
            source_distribution=src_dist,
            strategy_distribution=strat_dist,
            freshness_distribution=fresh_dist,
            candidates=unique_list,
        )
