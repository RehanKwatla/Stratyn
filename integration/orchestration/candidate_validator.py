"""Candidate validation and eligibility classification for H5.2."""
from __future__ import annotations

from datetime import datetime

from integration.candidate_contract import CandidateSignal
from integration.orchestration.candidate_identity import compute_candidate_identity
from integration.orchestration.contracts import OrchestrationCandidate
from integration.orchestration.freshness import classify_candidate_freshness


def validate_and_wrap_candidate(
    cand: CandidateSignal,
    as_of_utc: datetime | None = None,
    max_age_seconds: float | None = 86400.0 * 60.0,
) -> OrchestrationCandidate:
    """Validate candidate contract, freshness, and eligibility without mutating original CandidateSignal."""
    reasons: list[str] = []
    sufficient = cand.evaluation_status != "EXCLUDED"
    freshness, f_reasons = classify_candidate_freshness(
        data_timestamp=cand.data_timestamp,
        as_of_utc=as_of_utc,
        max_age_seconds=max_age_seconds,
        source_available=True,
        sufficient_history=sufficient,
        valid=cand.validity,
    )
    reasons.extend(f_reasons)
    if not cand.validity and "INVALID_OR_MISSING_TIMESTAMP" not in reasons:
        reasons.append("CANDIDATE_VALIDITY_FALSE")
    if cand.evaluation_status == "EXCLUDED":
        reasons.append("EVALUATION_EXCLUDED")

    eligible = freshness == "VALID" and cand.validity and cand.evaluation_status != "EXCLUDED"
    return OrchestrationCandidate(
        identity_key=compute_candidate_identity(cand),
        candidate=cand,
        freshness_status=freshness,
        eligibility_status="ELIGIBLE" if eligible else "EXCLUDED",
        rejection_reasons=reasons,
    )
