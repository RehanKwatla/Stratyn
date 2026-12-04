"""Phase H5.4 Portfolio Intelligence & Capital Allocation Tests."""
from __future__ import annotations

from datetime import datetime, timezone

from integration.orchestration.contracts import (
    MarketStateSnapshot,
    PortfolioConstraints,
    PositionRecord,
    StrategyConsensusResult,
)
from integration.orchestration.portfolio_allocator import PortfolioAllocator
from integration.orchestration.portfolio_state import build_portfolio_snapshot


def _cons(action: str, symbol: str = "RELIANCE") -> StrategyConsensusResult:
    return StrategyConsensusResult(symbol=symbol, action=action)  # type: ignore[arg-type]


def _state(symbol: str = "RELIANCE") -> MarketStateSnapshot:
    return MarketStateSnapshot(
        symbol=symbol,
        as_of_utc=datetime(2026, 12, 4, 10, 0, 0, tzinfo=timezone.utc),
        close=2500.0,
        volatility_forecast=0.25,
        liquidity_volume=1_000_000.0,
        data_freshness="VALID",
    )


def test_h54_buy_respects_capital_and_position_limits():
    alloc = PortfolioAllocator()
    port = build_portfolio_snapshot(total_value=100000.0, available_capital=100000.0)
    cons_cfg = PortfolioConstraints(max_position_weight=0.25, max_total_exposure=0.80)
    res = alloc.allocate("dec-1", _cons("BUY"), _state(), port, cons_cfg, price=2500.0, sector="ENERGY")

    assert res.approved is True
    assert res.proposed_capital == 25000.0
    assert res.proposed_quantity == 10.0
    assert res.capital_after == 75000.0


def test_h54_sell_exit_never_blocked_by_entry_constraints():
    alloc = PortfolioAllocator()
    # Portfolio is already at max simultaneous positions (1/1) & 100% exposure
    port = build_portfolio_snapshot(
        total_value=100000.0,
        available_capital=0.0,
        positions={"RELIANCE": PositionRecord(symbol="RELIANCE", direction=1, quantity=40.0, avg_entry_price=2400.0, current_price=2500.0, sector="ENERGY")},
    )
    cons_cfg = PortfolioConstraints(max_simultaneous_positions=1, max_total_exposure=0.50)
    res = alloc.allocate("dec-2", _cons("SELL"), _state(), port, cons_cfg, price=2500.0, sector="ENERGY")

    assert res.approved is True
    assert res.proposed_quantity == -40.0
    assert res.proposed_capital == 100000.0
    assert "VALID_LONG_EXIT" in res.reasons


def test_h54_short_disabled_and_missing_portfolio_fail_closed():
    alloc = PortfolioAllocator()
    port = build_portfolio_snapshot(total_value=100000.0, available_capital=100000.0)
    res_short = alloc.allocate("dec-3", _cons("SELL"), _state(), port, PortfolioConstraints(allow_short_selling=False), price=2500.0)
    assert res_short.approved is False
    assert "SHORT_NOT_PERMITTED" in res_short.reasons

    bad_port = build_portfolio_snapshot(total_value=None, available_capital=None)
    res_bad = alloc.allocate("dec-4", _cons("BUY"), _state(), bad_port, PortfolioConstraints(), price=2500.0)
    assert res_bad.approved is False
    assert "INVALID_OR_MISSING_PORTFOLIO_STATE" in res_bad.reasons
