"""Authoritative Portfolio State construction for H5.4."""
from __future__ import annotations

from datetime import datetime, timezone
import uuid

from integration.orchestration.contracts import PortfolioStateSnapshot, PositionRecord


def build_portfolio_snapshot(
    total_value: float | None,
    available_capital: float | None,
    positions: dict[str, PositionRecord] | None = None,
    reserved_capital: float = 0.0,
    portfolio_drawdown: float = 0.0,
    snapshot_id: str | None = None,
) -> PortfolioStateSnapshot:
    """Build a PortfolioStateSnapshot; fail-closed (valid=False) if required capital inputs are missing."""
    now = datetime.now(timezone.utc)
    sid = snapshot_id or f"ps-{uuid.uuid4().hex[:12]}"
    if total_value is None or available_capital is None or total_value <= 0 or available_capital < 0:
        return PortfolioStateSnapshot(
            snapshot_id=sid,
            as_of_utc=now,
            total_value=0.0,
            available_capital=0.0,
            reserved_capital=0.0,
            positions=positions or {},
            portfolio_drawdown=max(0.0, min(1.0, portfolio_drawdown)),
            valid=False,
        )
    return PortfolioStateSnapshot(
        snapshot_id=sid,
        as_of_utc=now,
        total_value=float(total_value),
        available_capital=float(available_capital),
        reserved_capital=float(reserved_capital),
        positions=positions or {},
        portfolio_drawdown=max(0.0, min(1.0, portfolio_drawdown)),
        valid=True,
    )
