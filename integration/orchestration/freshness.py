"""Freshness classification for H5 orchestration candidates and market data."""
from __future__ import annotations

from datetime import datetime, timezone

from integration.orchestration.contracts import FreshnessState, ensure_utc


def classify_candidate_freshness(
    data_timestamp: datetime | None,
    as_of_utc: datetime | None = None,
    max_age_seconds: float | None = 86400.0 * 60.0,
    source_available: bool = True,
    sufficient_history: bool = True,
    valid: bool = True,
) -> tuple[FreshnessState, list[str]]:
    """Classify candidate freshness without treating missing/stale states as interchangeable."""
    if not source_available:
        return "UNAVAILABLE", ["SOURCE_UNAVAILABLE"]
    if not sufficient_history:
        return "INSUFFICIENT", ["INSUFFICIENT_HISTORY"]
    if not valid or data_timestamp is None:
        return "INVALID", ["INVALID_OR_MISSING_TIMESTAMP"]

    ref = ensure_utc(as_of_utc) if as_of_utc is not None else datetime.now(timezone.utc)
    ts = ensure_utc(data_timestamp)
    if ts > ref:
        return "INVALID", ["FUTURE_DATA_TIMESTAMP"]

    if max_age_seconds is not None:
        age = (ref - ts).total_seconds()
        if age > max_age_seconds:
            return "STALE", [f"STALE_AGE_{int(age)}S"]

    return "VALID", []
