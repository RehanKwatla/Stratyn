"""Phase H6.1 Decision Parity & Execution Integrity Regression Tests."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any

import pandas as pd
from fastapi.testclient import TestClient

from integration.candidate_contract import CandidateSignal
from integration.orchestration.contracts import (
    AllocationResult,
    MetaPolicyRecommendation,
    OrchestrationDecision,
    StrategyConsensusResult,
)
from integration.paper_trading.market_data_service import CanonicalMarketDataService
from integration.paper_trading.market_lab_adapter import MarketLabFeedAdapter
from integration.paper_trading.paper_engine import LivePaperTradingEngine
from integration.paper_trading.repository import PaperTradingRepository
from intelligence_service.dependencies import get_container
from intelligence_service.main import app
from intelligence_service.routes.paper import get_paper_engine


class _InMemoryDB:
    def __init__(self) -> None:
        self._decisions: dict[str, dict[str, Any]] = {}

    def check_health(self) -> str:
        return "healthy"

    def persist_orchestration_decision(self, decision: OrchestrationDecision) -> bool:
        self._decisions[decision.decision_id] = decision.model_dump(mode="json")
        return True

    def get_orchestration_decision(self, decision_id: str) -> dict[str, Any] | None:
        return self._decisions.get(decision_id)


def _make_decision(
    *,
    decision_id: str = "dec-15edddc36d7f4c8b",
    symbol: str = "RELIANCE",
    action: str = "BUY",
    selected_strategy: str | None = "TREDYE_UNTESTED",
    qty: float = 5.0,
    risk_approved: bool = True,
    age_seconds: float = 0.0,
    source_attribution: dict[str, int] | None = None,
) -> OrchestrationDecision:
    now = datetime.now(timezone.utc) - timedelta(seconds=age_seconds)
    cand = CandidateSignal(
        candidate_id=f"tredye_noti:{selected_strategy or 'NONE'}:{symbol}",
        source_type="tredye_noti",
        strategy_id=selected_strategy or "TREDYE_UNTESTED",
        model_version="1.0.0",
        symbol=symbol,
        signal_timestamp=now,
        data_timestamp=now,
        direction=1 if action == "BUY" else (-1 if action == "SELL" else 0),
        prediction_horizon="1d",
        validity=True,
        provenance="test",
    )
    cons = StrategyConsensusResult(
        symbol=symbol,
        action=action,  # type: ignore[arg-type]
        selected_strategy=selected_strategy,
        selected_candidate=cand if action in ("BUY", "SELL") else None,
        bullish_score=0.62 if action == "BUY" else 0.02,
    )
    meta = MetaPolicyRecommendation(policy_version="test_v1")
    alloc = AllocationResult(
        decision_id=decision_id,
        portfolio_snapshot_id="ps-h61",
        approved=risk_approved and action in ("BUY", "SELL"),
        proposed_capital=qty * 1340.0 if action in ("BUY", "SELL") else 0.0,
        proposed_quantity=(qty if action == "BUY" else (-qty if action == "SELL" else 0.0)),
        target_weight=0.067 if action in ("BUY", "SELL") else 0.0,
        capital_before=100000.0,
        capital_after=100000.0 - (qty * 1340.0 if action == "BUY" else 0.0),
    )
    return OrchestrationDecision(
        decision_id=decision_id,
        symbol=symbol,
        action=action,  # type: ignore[arg-type]
        selected_strategy=selected_strategy,
        contributing_strategies=[selected_strategy] if selected_strategy else [],
        consensus=cons,
        meta_policy=meta,
        allocation=alloc,
        sp05_risk_classification="LOW" if risk_approved else "HIGH",
        risk_approved=risk_approved,
        decision_timestamp_utc=now,
        data_freshness="VALID",
        source_attribution=source_attribution
        if source_attribution is not None
        else {"market_lab": 23, "ml_v2": 4, "quant": 4, "tredye_noti": 1},
        explanation="H6.1 parity test decision",
        inputs_hash="hash-h61",
        persisted=True,
    )


def _setup_test_env(
    *,
    ltp: float = 1340.0,
    with_tredye_candidate: bool = False,
) -> tuple[_InMemoryDB, LivePaperTradingEngine]:
    db = _InMemoryDB()
    now = datetime.now(timezone.utc)
    now_epoch = now.timestamp()
    sym_df = pd.DataFrame(
        {
            "date": [now - timedelta(days=2), now - timedelta(days=1), now],
            "open": [ltp - 5.0, ltp - 2.0, ltp - 1.0],
            "high": [ltp + 5.0, ltp + 4.0, ltp + 3.0],
            "low": [ltp - 8.0, ltp - 6.0, ltp - 4.0],
            "close": [ltp - 2.0, ltp - 1.0, ltp],
            "volume": [100000, 120000, 150000],
        }
    )

    class _FakeEngine:
        def generate_candidates(self, symbol: str, include_market_lab: bool = True):
            return symbol.strip().upper(), now, [], sym_df

        def assess_risk(self, symbol: str):
            return SimpleNamespace(
                risk_classification="LOW",
                approved=True,
                volatility_forecast=0.20,
                volatility_annual=0.2,
                regime="SIDEWAYS",
                var_95=-0.02,
                cvar_95=-0.03,
                max_drawdown=0.05,
                drawdown_duration=0,
                liquidity_score=1.0,
                flags=[],
            )

    class _FakeFlowEngine:
        def analyze_symbol(self, symbol: str, persist: bool = False):
            cand = None
            if with_tredye_candidate:
                cand = CandidateSignal(
                    candidate_id=f"tredye_noti:TREDYE_UNTESTED:{symbol}",
                    source_type="tredye_noti",
                    strategy_id="TREDYE_UNTESTED",
                    model_version="1.0.0",
                    symbol=symbol,
                    signal_timestamp=now,
                    data_timestamp=now,
                    direction=1,
                    confidence=0.9,
                    expected_return=0.03,
                    prediction_horizon="1d",
                    validity=True,
                    provenance="test_flow",
                )
            ctx = SimpleNamespace(
                freshness_status="FRESH",
                ltp=ltp,
                cvd=SimpleNamespace(value=1200.0),
                imb=0.45,
            )
            return SimpleNamespace(dominance_side="BUYERS", context=ctx, candidate=cand)

    container = SimpleNamespace(
        db=db,
        engine=_FakeEngine(),
        flow_engine=_FakeFlowEngine(),
    )

    tick = {"n": 0}

    def _fetcher(_sym: str) -> dict[str, Any]:
        tick["n"] += 1
        return {"ltp": ltp, "time": now_epoch + tick["n"], "prev": ltp - 5.0}

    repo = PaperTradingRepository(engine=None)
    mkt = CanonicalMarketDataService(adapter=MarketLabFeedAdapter(fetcher=_fetcher))
    paper_engine = LivePaperTradingEngine(repo=repo, market_data=mkt)

    app.dependency_overrides[get_container] = lambda: container
    app.dependency_overrides[get_paper_engine] = lambda: paper_engine
    return db, paper_engine


def test_h6_1_executes_persisted_h5_buy_even_if_regeneration_would_no_trade():
    db, paper_engine = _setup_test_env(with_tredye_candidate=False)
    try:
        dec = _make_decision(
            decision_id="dec-15edddc36d7f4c8b",
            symbol="RELIANCE",
            action="BUY",
            selected_strategy="TREDYE_UNTESTED",
            qty=5.0,
        )
        db.persist_orchestration_decision(dec)

        client = TestClient(app)
        resp = client.post(
            "/intel/paper/execute-decision",
            json={
                "decision_id": "dec-15edddc36d7f4c8b",
                "symbol": "RELIANCE",
                "bypass_session_check": True,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["paper_trading_only"] is True
        assert body["decision"]["decision_id"] == "dec-15edddc36d7f4c8b"
        assert body["decision"]["action"] == "BUY"
        assert body["decision"]["selected_strategy"] == "TREDYE_UNTESTED"
        assert body["decision"]["source_attribution"]["tredye_noti"] == 1
        assert body["order"] is not None
        assert body["order"]["decision_id"] == "dec-15edddc36d7f4c8b"
        assert body["order"]["symbol"] == "RELIANCE"
        assert body["order"]["side"] == "BUY"
        assert body["order"]["status"] == "FILLED"

        # Idempotent re-execution must return the same order without double debiting
        cash_after_first = paper_engine.get_portfolio_state().available_cash
        resp2 = client.post(
            "/intel/paper/execute-decision",
            json={
                "decision_id": "dec-15edddc36d7f4c8b",
                "bypass_session_check": True,
            },
        )
        assert resp2.status_code == 200
        assert resp2.json()["order"]["order_id"] == body["order"]["order_id"]
        assert paper_engine.get_portfolio_state().available_cash == cash_after_first
    finally:
        app.dependency_overrides.clear()


def test_h6_1_missing_decision_id_and_validation_errors():
    db, _ = _setup_test_env()
    try:
        dec = _make_decision(decision_id="dec-rel-1", symbol="RELIANCE")
        db.persist_orchestration_decision(dec)
        client = TestClient(app)

        # Missing both decision_id and symbol -> 400
        r_empty = client.post("/intel/paper/execute-decision", json={})
        assert r_empty.status_code == 400

        # Non-existent decision_id -> 404
        r_404 = client.post(
            "/intel/paper/execute-decision",
            json={"decision_id": "dec-does-not-exist"},
        )
        assert r_404.status_code == 404

        # Symbol mismatch -> 400
        r_mismatch = client.post(
            "/intel/paper/execute-decision",
            json={"decision_id": "dec-rel-1", "symbol": "TCS"},
        )
        assert r_mismatch.status_code == 400
    finally:
        app.dependency_overrides.clear()


def test_h6_1_stale_decision_and_sp05_and_no_trade_gates():
    db, _ = _setup_test_env()
    try:
        stale_dec = _make_decision(decision_id="dec-stale", age_seconds=900.0)
        unapproved_dec = _make_decision(decision_id="dec-sp05-deny", risk_approved=False)
        no_trade_dec = _make_decision(
            decision_id="dec-no-trade",
            action="NO_TRADE",
            selected_strategy=None,
            qty=0.0,
        )
        db.persist_orchestration_decision(stale_dec)
        db.persist_orchestration_decision(unapproved_dec)
        db.persist_orchestration_decision(no_trade_dec)

        client = TestClient(app)

        r_stale = client.post(
            "/intel/paper/execute-decision",
            json={
                "decision_id": "dec-stale",
                "max_decision_age_seconds": 300.0,
                "bypass_session_check": True,
            },
        )
        assert r_stale.status_code == 200
        assert r_stale.json()["order"]["status"] == "REJECTED"
        assert r_stale.json()["order"]["rejection_reason"] == "STALE_H5_DECISION"

        r_sp05 = client.post(
            "/intel/paper/execute-decision",
            json={"decision_id": "dec-sp05-deny", "bypass_session_check": True},
        )
        assert r_sp05.status_code == 200
        assert r_sp05.json()["order"]["status"] == "REJECTED"
        assert r_sp05.json()["order"]["rejection_reason"] == "SP05_OR_ALLOCATION_NOT_APPROVED"

        r_nt = client.post(
            "/intel/paper/execute-decision",
            json={"decision_id": "dec-no-trade", "bypass_session_check": True},
        )
        assert r_nt.status_code == 200
        assert r_nt.json()["decision"]["action"] == "NO_TRADE"
        assert r_nt.json()["order"] is None
    finally:
        app.dependency_overrides.clear()


def test_h6_1_symbol_only_delegates_to_canonical_h5_with_tredye():
    db, _ = _setup_test_env(with_tredye_candidate=True)
    try:
        client = TestClient(app)
        resp = client.post(
            "/intel/paper/execute-decision",
            json={"symbol": "RELIANCE", "bypass_session_check": True},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["paper_trading_only"] is True
        dec = body["decision"]
        assert dec["symbol"] == "RELIANCE"
        assert dec["source_attribution"].get("tredye_noti") == 1
        assert dec["persisted"] is True
        # Canonical H5 decision was persisted in DB and matches returned decision_id
        assert db.get_orchestration_decision(dec["decision_id"]) is not None
    finally:
        app.dependency_overrides.clear()
