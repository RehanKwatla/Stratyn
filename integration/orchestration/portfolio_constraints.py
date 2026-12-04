"""Deterministic Portfolio Constraints & Exposure Checks (H5.4)."""
from __future__ import annotations

from integration.orchestration.contracts import PortfolioConstraints, PortfolioStateSnapshot


def current_total_exposure(portfolio: PortfolioStateSnapshot) -> float:
    if portfolio.total_value <= 0:
        return 0.0
    total_notional = sum(
        p.quantity * (p.current_price if p.current_price is not None else p.avg_entry_price)
        for p in portfolio.positions.values()
    )
    return total_notional / portfolio.total_value


def current_symbol_exposure(portfolio: PortfolioStateSnapshot, symbol: str) -> float:
    if portfolio.total_value <= 0 or symbol not in portfolio.positions:
        return 0.0
    p = portfolio.positions[symbol]
    px = p.current_price if p.current_price is not None else p.avg_entry_price
    return (p.quantity * px) / portfolio.total_value


def current_sector_exposure(portfolio: PortfolioStateSnapshot, sector: str | None) -> float:
    if portfolio.total_value <= 0 or not sector:
        return 0.0
    sec_notional = sum(
        p.quantity * (p.current_price if p.current_price is not None else p.avg_entry_price)
        for p in portfolio.positions.values()
        if p.sector == sector
    )
    return sec_notional / portfolio.total_value


def validate_entry_constraints(
    symbol: str,
    sector: str | None,
    portfolio: PortfolioStateSnapshot,
    constraints: PortfolioConstraints,
) -> tuple[float, list[str], list[str]]:
    """Return (max_allowed_incremental_weight, constraints_applied, rejection_reasons)."""
    applied: list[str] = []
    reasons: list[str] = []

    if symbol not in portfolio.positions and len(portfolio.positions) >= constraints.max_simultaneous_positions:
        applied.append("MAX_SIMULTANEOUS_POSITIONS")
        reasons.append("MAX_SIMULTANEOUS_POSITIONS_REACHED")
        return 0.0, applied, reasons

    tot_exp = current_total_exposure(portfolio)
    rem_total = max(0.0, constraints.max_total_exposure - tot_exp)
    applied.append("MAX_TOTAL_EXPOSURE")
    if rem_total <= 1e-6:
        reasons.append("MAX_TOTAL_EXPOSURE_REACHED")
        return 0.0, applied, reasons

    sym_exp = current_symbol_exposure(portfolio, symbol)
    rem_sym = max(0.0, constraints.max_position_weight - sym_exp)
    applied.append("MAX_POSITION_WEIGHT")
    if rem_sym <= 1e-6:
        reasons.append("MAX_POSITION_EXPOSURE_REACHED")
        return 0.0, applied, reasons

    max_inc = min(rem_total, rem_sym)
    if sector:
        sec_exp = current_sector_exposure(portfolio, sector)
        rem_sec = max(0.0, constraints.max_sector_exposure - sec_exp)
        applied.append("MAX_SECTOR_EXPOSURE")
        if rem_sec <= 1e-6:
            reasons.append("MAX_SECTOR_EXPOSURE_REACHED")
            return 0.0, applied, reasons
        max_inc = min(max_inc, rem_sec)

    return max_inc, applied, reasons
