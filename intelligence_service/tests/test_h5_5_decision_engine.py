"""Phase H5.5 Risk-Aware Decision Engine & FastAPI Integration Tests."""
from __future__ import annotations

from datetime import datetime, timezone

from fastapi.testclient import TestClient

from integration.candidate_contract import CandidateSignal
from integration.orchestration.contracts import (
    MarketStateSnapshot,
    PortfolioConstraints,
    PositionRecord,
)
from integration.orchestration.decision_engine import RiskAwareDecisionEngine
from integration.orchestration.portfolio_state import build_portfolio_snapshot
from integration.stratyn_adapters import RiskAssessment
from intelligence_service.main import app


def _cand(src: str, sid: str, direction: int) -> CandidateSignal:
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
        signal_strength=0.8,
    )


def _state() -> MarketStateSnapshot:
    return MarketStateSnapshot(
        symbol="RELIANCE",
        as_of_utc=datetime(2026, 12, 4, 10, 0, 0, tzinfo=timezone.utc),
        close=2500.0,
        volatility_forecast=0.25,
        liquidity_volume=1_000_000.0,
        data_freshness="VALID",
    )


def _risk(cls: str) -> RiskAssessment:
    return RiskAssessment(
        symbol="RELIANCE",
        data_timestamp=datetime(2026, 12, 4, 10, 0, 0, tzinfo=timezone.utc),
        model_version="sp05-test",
        validity=True,
        volatility_forecast=0.25,
        high_vol_prob=0.1,
        tail_loss_prob=0.1,
        trade_suitability=0.8,
        uncertainty=0.2,
        risk_classification=cls,
    )


def test_h55_sp05_blocks_high_risk_buy_but_allows_sell_exit():
    eng = RiskAwareDecisionEngine()
    port_cash = build_portfolio_snapshot(100000.0, 100000.0)

    # 1. SP-05 LOW -> BUY approved
    dec_buy = eng.decide(
        "RELIANCE",
        [_cand("quant", "QP-01", 1)],
        _state(),
        port_cash,
        PortfolioConstraints(),
        price=2500.0,
        risk_ctx=_risk("LOW"),
        execute_paper=True,
    )
    assert dec_buy.paper_trading_only is True
    assert dec_buy.action == "BUY"
    assert dec_buy.risk_approved is True
    assert dec_buy.executed is True

    # 2. SP-05 HIGH -> NO_TRADE
    dec_high = eng.decide(
        "RELIANCE",
        [_cand("quant", "QP-01", 1)],
        _state(),
        port_cash,
        PortfolioConstraints(),
        price=2500.0,
        risk_ctx=_risk("HIGH"),
    )
    assert dec_high.action == "NO_TRADE"
    assert dec_high.risk_approved is False
    assert "SP05_HIGH_RISK_GATE" in dec_high.risk_reasons

    # 3. SELL exit allowed even under SP-05 HIGH
    port_long = build_portfolio_snapshot(
        100000.0,
        0.0,
        positions={"RELIANCE": PositionRecord(symbol="RELIANCE", direction=1, quantity=20.0, avg_entry_price=2400.0, current_price=2500.0)},
    )
    dec_sell = eng.decide(
        "RELIANCE",
        [_cand("quant", "QP-01", -1)],
        _state(),
        port_long,
        PortfolioConstraints(max_simultaneous_positions=1),
        price=2500.0,
        risk_ctx=_risk("HIGH"),
        execute_paper=True,
    )
    assert dec_sell.action == "SELL"
    assert dec_sell.risk_approved is True
    assert dec_sell.executed is True


def test_h55_fastapi_orchestration_endpoints_and_persistence():
    with TestClient(app) as client:
        r_st = client.get("/intel/orchestration/status")
        assert r_st.status_code == 200
        assert r_st.json()["paper_trading_only"] is True

        r_port = client.get("/intel/orchestration/portfolio")
        assert r_port.status_code == 200
        assert r_port.json()["valid"] is True

        r_dec = client.post(
            "/intel/orchestration/decide",
            json={"symbol": "RELIANCE", "include_market_lab": True, "include_tredye": False, "persist": True},
        )
        assert r_dec.status_code == 200
        dec = r_dec.json()
        assert dec["paper_trading_only"] is True
        assert dec["symbol"] == "RELIANCE"
        assert dec["persisted"] is True

        did = dec["decision_id"]
        r_get = client.get(f"/intel/orchestration/decisions/{did}")
        assert r_get.status_code == 200
        assert r_get.json()["decision_id"] == did
