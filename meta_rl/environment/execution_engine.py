"""Phase 2.7 Indian equity delivery execution simulator (next-open fill, realistic fees & slippage)."""
from __future__ import annotations

from dataclasses import dataclass
import math

from meta_rl.environment.portfolio_manager import PortfolioState


@dataclass
class ExecutionResult:
    executed: bool
    side: str               # "BUY", "SELL", "NONE"
    shares_delta: float
    fill_price: float
    notional: float
    cost_paid: float
    turnover: float         # |notional| / pre_equity
    reason: str


class DeliveryExecutionEngine:
    """Executes approved target weights at next_open with realistic Phase 2.7 delivery costs.

    Default one-way cost = 15 bps (0.0015), i.e., 30 bps round-trip (5 bps slippage + 2 bps half-spread +
    ~10 bps STT + ~1.5 bps stamp/exchange/SEBI/GST).
    """

    def __init__(self, oneway_cost_bps: float = 15.0, min_trade_notional: float = 100.0):
        self.oneway_cost_bps = float(oneway_cost_bps)
        self.cost_rate = self.oneway_cost_bps / 10000.0
        self.min_trade_notional = float(min_trade_notional)

    def execute_target_weight(
        self,
        portfolio: PortfolioState,
        target_weight: float,
        fill_price: float,
        is_zero_volume: bool = False,
    ) -> ExecutionResult:
        if not math.isfinite(fill_price) or fill_price <= 0.0:
            return ExecutionResult(False, "NONE", 0.0, 0.0, 0.0, 0.0, 0.0, "INVALID_FILL_PRICE")
        if not math.isfinite(target_weight):
            return ExecutionResult(False, "NONE", 0.0, fill_price, 0.0, 0.0, 0.0, "INVALID_TARGET_WEIGHT")
        if is_zero_volume:
            return ExecutionResult(False, "NONE", 0.0, fill_price, 0.0, 0.0, 0.0, "ZERO_VOLUME_SUSPENDED")

        pre_eq = portfolio.equity(fill_price)
        if pre_eq <= 1e-6:
            return ExecutionResult(False, "NONE", 0.0, fill_price, 0.0, 0.0, 0.0, "INSUFFICIENT_EQUITY")

        target_weight = max(0.0, min(1.0, float(target_weight)))
        target_notional = target_weight * pre_eq
        curr_notional = portfolio.shares * fill_price
        delta_notional = target_notional - curr_notional

        if abs(delta_notional) < self.min_trade_notional:
            return ExecutionResult(False, "NONE", 0.0, fill_price, 0.0, 0.0, 0.0, "BELOW_MIN_TRADE")

        if delta_notional > 0:
            # Cap buy notional so notional * (1 + cost_rate) <= available cash
            max_affordable = portfolio.cash / (1.0 + self.cost_rate)
            buy_notional = min(delta_notional, max_affordable)
            if buy_notional < self.min_trade_notional:
                return ExecutionResult(False, "NONE", 0.0, fill_price, 0.0, 0.0, 0.0, "INSUFFICIENT_CASH")
            shares_bought = buy_notional / fill_price
            cost = buy_notional * self.cost_rate
            total_cost_basis = portfolio.shares * portfolio.avg_entry_price + buy_notional
            portfolio.shares += shares_bought
            portfolio.avg_entry_price = total_cost_basis / max(portfolio.shares, 1e-12)
            portfolio.cash -= (buy_notional + cost)
            portfolio.cash = max(0.0, portfolio.cash)
            return ExecutionResult(
                True, "BUY", shares_bought, fill_price, buy_notional, cost,
                buy_notional / pre_eq, "FILLED_BUY"
            )
        else:
            sell_notional = min(-delta_notional, curr_notional)
            shares_sold = min(portfolio.shares, sell_notional / fill_price)
            actual_notional = shares_sold * fill_price
            cost = actual_notional * self.cost_rate
            realized = shares_sold * (fill_price - portfolio.avg_entry_price) - cost
            portfolio.realized_pnl += realized
            portfolio.shares -= shares_sold
            portfolio.cash += (actual_notional - cost)
            if portfolio.shares <= 1e-8:
                portfolio.shares = 0.0
                portfolio.avg_entry_price = 0.0
                portfolio.holding_bars = 0
            return ExecutionResult(
                True, "SELL", -shares_sold, fill_price, actual_notional, cost,
                actual_notional / pre_eq, "FILLED_SELL"
            )
