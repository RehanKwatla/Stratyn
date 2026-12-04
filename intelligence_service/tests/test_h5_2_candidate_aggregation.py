"""Phase H5.2 Unified Candidate Aggregation Tests."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from integration.candidate_contract import CandidateSignal
from integration.orchestration.candidate_aggregator import CandidateAggregator


def _mk(
    source_type: str,
    strategy_id: str,
    direction: int,
    age_seconds: float = 10.0,
    validity: bool = True,
    symbol: str = "RELIANCE",
) -> CandidateSignal:
    now = datetime(2026, 12, 4, 10, 0, 0, tzinfo=timezone.utc)
    return CandidateSignal(
        candidate_id=f"{source_type}:{strategy_id}:{symbol}",
        source_type=source_type,  # type: ignore[arg-type]
        strategy_id=strategy_id,
        model_version="1.0.0",
        symbol=symbol,
        signal_timestamp=now,
        data_timestamp=now - timedelta(seconds=age_seconds),
        direction=direction,  # type: ignore[arg-type]
        prediction_horizon="5d",
        validity=validity,
        provenance=f"test:{source_type}",
    )


def test_h52_all_sources_dedup_conflicts_and_stale():
    now = datetime(2026, 12, 4, 10, 0, 0, tzinfo=timezone.utc)
    agg = CandidateAggregator()
    cands = [
        _mk("quant", "QP-01", 1),
        _mk("quant", "QP-01", 1),  # exact duplicate -> deduplicated
        _mk("ml_v2", "SP-02", -1),  # opposing bearish opinion -> preserved
        _mk("market_lab", "SWING-01", 1),
        _mk("tredye_noti", "IN_ZONE", 1),
        _mk("quant", "QP-02", 1, age_seconds=7200.0),  # stale when max_age=3600
        _mk("ml_v2", "SP-03", 0, validity=False),  # invalid
    ]
    res = agg.aggregate("reliance", cands, as_of_utc=now, max_age_seconds=3600.0, unavailable_sources=["extra_feed"])

    assert res.symbol == "RELIANCE"
    assert res.total_raw == 7
    assert res.total_unique == 6
    assert res.eligible_count == 4
    assert res.bullish_count == 3
    assert res.bearish_count == 1
    assert res.neutral_count == 0
    assert res.unavailable_count == 2  # 1 invalid + 1 unavailable_sources
    assert res.source_distribution == {"market_lab": 1, "ml_v2": 2, "quant": 2, "tredye_noti": 1}
    assert res.freshness_distribution == {"INVALID": 1, "STALE": 1, "VALID": 4}
    # Original optional None fields preserved
    for item in res.candidates:
        assert item.candidate.confidence is None
        assert item.candidate.expected_return is None
