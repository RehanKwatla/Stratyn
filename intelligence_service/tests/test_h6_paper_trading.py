"""Phase H6 Live Paper Trading Engine & Portfolio Intelligence Tests."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient

from integration.candidate_contract import CandidateSignal
from integration.orchestration.contracts import (
    AllocationResult,
    MarketStateSnapshot,
    MetaPolicyRecommendation,
    OrchestrationDecision,
    StrategyConsensusResult,
)
from integration.paper_trading.contracts import ExecutionCostConfig
from integration.paper_trading.execution_model import RealisticExecutionModel
from integration.paper_trading.market_data_service import CanonicalMarketDataService
from integration.paper_trading.market_lab_adapter import MarketLabFeedAdapter
from integration.paper_trading.paper_engine import LivePaperTradingEngine
from integration.paper_trading.repository import PaperTradingRepository
from integration.paper_trading.session_manager import MarketSessionManager
from intelligence_service.main import app


def _decision(
    did: str = "dec-h6-1",
    symbol: str = "RELIANCE",
    action: str = "BUY",
    qty: float = 10.0,
    risk_approved: bool = True,
) -> OrchestrationDecision:
    now = datetime.now(timezone.utc)
    cand = CandidateSignal(
        candidate_id=f"quant:QP-01:{symbol}",
        source_type="quant",
        strategy_id="QP-01",
        model_version="1.0.0",
        symbol=symbol,
        signal_timestamp=now,
        data_timestamp=now,
        direction=1 if action == "BUY" else -1,
        prediction_horizon="5d",
        validity=True,
        provenance="test",
    )
    cons = StrategyConsensusResult(symbol=symbol, action=action, selected_strategy="QP-01", selected_candidate=cand)  # type: ignore[arg-type]
    meta = MetaPolicyRecommendation(policy_version="test_v1")
    alloc = AllocationResult(
        decision_id=did,
        portfolio_snapshot_id="ps-1",
        approved=risk_approved,
        proposed_capital=qty * 1300.0,
        proposed_quantity=qty if action == "BUY" else -qty,
        target_weight=0.13,
        capital_before=100000.0,
        capital_after=100000.0 - qty * 1300.0,
    )
    return OrchestrationDecision(
        decision_id=did,
        symbol=symbol,
        action=action,  # type: ignore[arg-type]
        selected_strategy="QP-01",
        consensus=cons,
        meta_policy=meta,
        allocation=alloc,
        sp05_risk_classification="LOW" if risk_approved else "HIGH",
        risk_approved=risk_approved,
        decision_timestamp_utc=now,
        data_freshness="VALID",
        explanation="test",
        inputs_hash="abc123",
    )


def test_h6_market_lab_adapter_and_session_manager():
    now_epoch = datetime.now(timezone.utc).timestamp()
    adapter = MarketLabFeedAdapter(fetcher=lambda s: {"ltp": 1341.6, "time": now_epoch, "prev": 1335.7})
    q = adapter.get_quote("RELIANCE")
    assert q.freshness == "LIVE"
    assert q.ltp == 1341.6
    assert q.bid_price is None  # never fabricated

    # Out-of-order rejected
    q_ooo = adapter.get_quote("RELIANCE")  # duplicate timestamp flagged
    assert "DUPLICATE_TIMESTAMP_UPDATE" in q_ooo.errors

    # Stale rejected
    stale_adapter = MarketLabFeedAdapter(fetcher=lambda s: {"ltp": 1341.6, "time": now_epoch - 600, "prev": 1335.7})
    q_stale = stale_adapter.get_quote("RELIANCE")
    assert q_stale.freshness == "STALE"

    # Offline disconnect
    down_adapter = MarketLabFeedAdapter(fetcher=lambda s: (_ for _ in ()).throw(ConnectionError("offline")))
    q_down = down_adapter.get_quote("RELIANCE")
    assert q_down.freshness == "UNAVAILABLE"

    # Session manager (NSE 09:15-15:30 IST = 03:45-10:00 UTC)
    sm = MarketSessionManager(holidays={"2026-12-25"})
    assert sm.get_status(datetime(2026, 12, 4, 5, 0, tzinfo=timezone.utc)).state == "OPEN"
    assert sm.get_status(datetime(2026, 12, 4, 16, 0, tzinfo=timezone.utc)).state == "CLOSED"
    assert sm.get_status(datetime(2026, 12, 25, 5, 0, tzinfo=timezone.utc)).state == "HOLIDAY"


def test_h6_execution_model_partial_fills_limits_and_stale_rejection():
    now_epoch = datetime.now(timezone.utc).timestamp()
    # Volume=100, max_participation=0.10 -> max 10 shares per fill
    adapter = MarketLabFeedAdapter(fetcher=lambda s: {"ltp": 1000.0, "time": now_epoch, "volume": 100.0, "bid": 999.0, "ask": 1001.0, "ask_qty": 5.0})
    q = adapter.get_quote("TCS")
    model = RealisticExecutionModel(ExecutionCostConfig(base_slippage_bps=5.0))
    eng = LivePaperTradingEngine(
        repo=PaperTradingRepository(),
        market_data=CanonicalMarketDataService(adapter=adapter),
        session_mgr=MarketSessionManager(allow_out_of_session_paper=True),
        exec_model=model,
    )
    # Request 12 shares -> ask_qty=5 caps partial fill at 5
    ord1 = eng.submit_from_decision(_decision("dec-part-1", symbol="TCS", action="BUY", qty=12.0))
    assert ord1.status == "PARTIALLY_FILLED"
    assert ord1.filled_qty == 5.0
    assert ord1.remaining_qty == 7.0

    # Cancel remaining
    ord_c = eng.cancel_order(ord1.order_id)
    assert ord_c.status == "CANCELLED"


def test_h6_full_lifecycle_idempotency_pnl_and_protections():
    price_box = {"px": 1000.0, "ts": datetime.now(timezone.utc).timestamp()}
    adapter = MarketLabFeedAdapter(fetcher=lambda s: {"ltp": price_box["px"], "time": price_box["ts"], "prev": 990.0})
    eng = LivePaperTradingEngine(
        repo=PaperTradingRepository(),
        market_data=CanonicalMarketDataService(adapter=adapter),
        session_mgr=MarketSessionManager(allow_out_of_session_paper=True),
        initial_capital=100000.0,
    )

    # 1. Entry BUY 10 @ ~1000 with SL=950, TP=1100
    d1 = _decision("dec-1", "RELIANCE", "BUY", 10.0, risk_approved=True)
    o1 = eng.submit_from_decision(d1, stop_loss=950.0, target_price=1100.0)
    assert o1.status == "FILLED"
    assert o1.filled_qty == 10.0

    # 2. Idempotency: duplicate decision returns same order, no duplicate fill
    o1_dup = eng.submit_from_decision(d1)
    assert o1_dup.order_id == o1.order_id
    assert len(eng.repo.list_fills("default")) == 1

    # 3. Unapproved SP-05 decision rejected
    o_rej = eng.submit_from_decision(_decision("dec-rej", "RELIANCE", "BUY", 5.0, risk_approved=False))
    assert o_rej.status == "REJECTED"

    # 4. Performance while open: win_rate_pct must be None (no closed trades)
    perf_open = eng.get_performance_metrics()
    assert perf_open["closed_trades_count"] == 0
    assert perf_open["win_rate_pct"] is None

    # 5. Price rises to 1120 -> target protection triggers SELL exit
    price_box["px"] = 1120.0
    price_box["ts"] = datetime.now(timezone.utc).timestamp() + 2
    eng.tick_cycle()

    perf_closed = eng.get_performance_metrics()
    assert perf_closed["closed_trades_count"] == 1
    assert perf_closed["wins"] == 1
    assert perf_closed["win_rate_pct"] == 100.0
    assert perf_closed["realized_pnl"] > 0.0


def test_h6_fastapi_paper_endpoints():
    with TestClient(app) as client:
        assert client.get("/intel/paper/status").status_code == 200
        assert client.get("/intel/paper/portfolio").status_code == 200
        assert client.get("/intel/paper/positions").status_code == 200
        assert client.get("/intel/paper/orders").status_code == 200
        assert client.get("/intel/paper/fills").status_code == 200
        assert client.get("/intel/paper/trades").status_code == 200
        assert client.get("/intel/paper/performance").status_code == 200
        assert client.get("/intel/paper/market-status").status_code == 200
        assert client.get("/intel/paper/feed-status").status_code == 200
