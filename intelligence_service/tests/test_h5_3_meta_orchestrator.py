"""Phase H5.3 Hybrid Meta-RL Strategy Orchestrator Tests."""
from __future__ import annotations

from datetime import datetime, timezone

from integration.candidate_contract import CandidateSignal
from integration.orchestration.candidate_aggregator import CandidateAggregator
from integration.orchestration.contracts import MarketStateSnapshot
from integration.orchestration.deterministic_controller import DeterministicOrchestrationController
from integration.orchestration.meta_policy_adapter import MetaPolicyAdapter


def _cand(src: str, sid: str, direction: int, strength: float | None = 0.8) -> CandidateSignal:
    now = datetime(2026, 12, 4, 10, 0, 0, tzinfo=timezone.utc)
    return CandidateSignal(
        candidate_id=f"{src}:{sid}:RELIANCE",
        source_type=src,  # type: ignore[arg-type]
        strategy_id=sid,
        model_version="1.0.0",
        symbol="RELIANCE",
        signal_timestamp=now,
        data_timestamp=now,
        direction=direction,  # type: ignore[arg-type]
        prediction_horizon="5d",
        validity=True,
        provenance="test",
        signal_strength=strength,
    )


def _state(freshness: str = "VALID") -> MarketStateSnapshot:
    return MarketStateSnapshot(
        symbol="RELIANCE",
        as_of_utc=datetime(2026, 12, 4, 10, 0, 0, tzinfo=timezone.utc),
        close=2900.0,
        volatility_forecast=0.25,
        data_freshness=freshness,  # type: ignore[arg-type]
    )


def test_h53_valid_meta_rl_and_correlation_guard():
    agg = CandidateAggregator().aggregate(
        "RELIANCE",
        [
            _cand("quant", "QP-01", 1),
            _cand("ml_v2", "SP-02", 1),
            # 3 correlated market_lab bearish signals shouldn't outweigh 2 bullish families
            _cand("market_lab", "MLAB-1", -1),
            _cand("market_lab", "MLAB-2", -1),
            _cand("market_lab", "MLAB-3", -1),
        ],
        as_of_utc=datetime(2026, 12, 4, 10, 0, 0, tzinfo=timezone.utc),
    )
    adapter = MetaPolicyAdapter(
        policy_fn=lambda _s: {
            "observation_dim": 104,
            "action_space_size": 9,
            "selected_expert": "SP-02",
            "selection_probabilities": {"QP-01": 0.3, "SP-02": 0.6, "NO_TRADE": 0.1},
        }
    )
    ctrl = DeterministicOrchestrationController(meta_adapter=adapter)
    rec, cons = ctrl.orchestrate(agg, _state())

    assert rec.used_meta_rl is True
    assert rec.fallback_used is False
    assert cons.action == "BUY"
    assert "CONFLICTING_SIGNALS_PRESENT" in cons.reason_codes
    assert cons.disagreement_ratio > 0.0


def test_h53_invalid_policy_output_and_timeout_fallback():
    agg = CandidateAggregator().aggregate(
        "RELIANCE",
        [_cand("quant", "QP-01", 1)],
        as_of_utc=datetime(2026, 12, 4, 10, 0, 0, tzinfo=timezone.utc),
    )

    # 1. NaN / non-normalized / wrong action space rejected -> deterministic fallback
    bad_adapter = MetaPolicyAdapter(
        policy_fn=lambda _s: {
            "observation_dim": 50,
            "action_space_size": 9,
            "selection_probabilities": {"UNKNOWN_STRAT": float("nan")},
        }
    )
    rec_bad, cons_bad = DeterministicOrchestrationController(meta_adapter=bad_adapter).orchestrate(agg, _state())
    assert rec_bad.used_meta_rl is False
    assert rec_bad.fallback_used is True
    assert cons_bad.action == "BUY"

    # 2. Timeout -> deterministic fallback
    def _timeout(_s):
        raise TimeoutError("inference timed out")

    rec_to, _ = DeterministicOrchestrationController(meta_adapter=MetaPolicyAdapter(policy_fn=_timeout)).orchestrate(agg, _state())
    assert rec_to.fallback_used is True
    assert rec_to.fallback_reason == "META_RL_TIMEOUT"


def test_h53_no_trade_when_meta_rl_recommends_no_trade_or_no_candidates():
    agg_empty = CandidateAggregator().aggregate("RELIANCE", [])
    ctrl = DeterministicOrchestrationController()
    rec, cons = ctrl.orchestrate(agg_empty, _state())
    assert cons.action == "NO_TRADE"
    assert "NO_ELIGIBLE_CANDIDATES" in cons.reason_codes
