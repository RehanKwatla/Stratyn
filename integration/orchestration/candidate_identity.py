"""Deterministic candidate identity generation preserving independent strategy opinions."""
from __future__ import annotations

import hashlib

from integration.candidate_contract import CandidateSignal


def compute_candidate_identity(cand: CandidateSignal) -> str:
    """Compute a stable SHA-256 identity key from symbol, source, strategy, direction, horizon, and data_timestamp."""
    raw = "|".join(
        [
            cand.symbol.strip().upper(),
            cand.source_type,
            cand.strategy_id.strip(),
            str(cand.direction),
            cand.prediction_horizon,
            cand.data_timestamp.isoformat(),
        ]
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
