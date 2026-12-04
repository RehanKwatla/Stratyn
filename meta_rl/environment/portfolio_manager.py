"""Realistic single-asset / portfolio-aware accounting manager with zero look-ahead."""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class PortfolioState:
    initial_capital: float = 100_000.0
    cash: float = 100_000.0
    shares: float = 0.0
    avg_entry_price: float = 0.0
    realized_pnl: float = 0.0
    holding_bars: int = 0
    peak_equity: float = 100_000.0
    last_equity: float = 100_000.0

    def equity(self, mark_price: float) -> float:
        return float(self.cash + self.shares * mark_price)

    def position_value(self, mark_price: float) -> float:
        return float(self.shares * mark_price)

    def position_weight(self, mark_price: float) -> float:
        eq = self.equity(mark_price)
        return float(self.position_value(mark_price) / eq) if eq > 1e-9 else 0.0

    def unrealized_pnl_pct(self, mark_price: float) -> float:
        if self.shares <= 1e-9 or self.avg_entry_price <= 1e-9:
            return 0.0
        return float(mark_price / self.avg_entry_price - 1.0)

    def drawdown(self, mark_price: float) -> float:
        eq = self.equity(mark_price)
        peak = max(self.peak_equity, eq)
        return float(max(0.0, 1.0 - eq / peak)) if peak > 1e-9 else 0.0

    def update_mark(self, mark_price: float) -> float:
        if not math.isfinite(mark_price) or mark_price <= 0.0:
            return float(self.last_equity)
        eq = self.equity(mark_price)
        self.peak_equity = max(self.peak_equity, eq)
        self.last_equity = eq
        if self.shares > 1e-9:
            self.holding_bars += 1
        else:
            self.holding_bars = 0
        return eq
