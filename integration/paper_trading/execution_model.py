"""Realistic Simulated Execution Model with Bid/Ask, Liquidity Partial Fills, Slippage, and Costs (H6)."""
from __future__ import annotations

import math
import uuid
from datetime import datetime, timezone

from integration.paper_trading.contracts import (
    CanonicalMarketQuote,
    ExecutionCostConfig,
    PaperFill,
    PaperOrder,
)


class RealisticExecutionModel:
    """Simulates fills against live Market Lab quotes with explicit conservative assumptions."""

    def __init__(self, cost_cfg: ExecutionCostConfig | None = None) -> None:
        self.cost_cfg = cost_cfg or ExecutionCostConfig()

    def _compute_costs(self, side: str, notional: float) -> tuple[float, dict[str, float]]:
        cfg = self.cost_cfg
        brokerage = notional * (cfg.brokerage_bps / 10000.0)
        stt = notional * (cfg.stt_bps / 10000.0)
        exch = notional * (cfg.exchange_txn_bps / 10000.0)
        sebi = notional * (cfg.sebi_bps / 10000.0)
        stamp = notional * (cfg.stamp_duty_buy_bps / 10000.0) if side == "BUY" else 0.0
        gst = (brokerage + exch + sebi) * (cfg.gst_on_charges_pct / 100.0)
        total = round(brokerage + stt + exch + sebi + stamp + gst, 4)
        breakdown = {
            "brokerage": round(brokerage, 4),
            "stt": round(stt, 4),
            "exchange_txn": round(exch, 4),
            "sebi": round(sebi, 4),
            "stamp_duty": round(stamp, 4),
            "gst": round(gst, 4),
        }
        return total, breakdown

    def try_fill(
        self,
        order: PaperOrder,
        quote: CanonicalMarketQuote,
        now_utc: datetime | None = None,
    ) -> tuple[PaperFill | None, str]:
        """Attempt to fill `order` against `quote`. Returns (PaperFill | None, reason)."""
        ref_now = now_utc or datetime.now(timezone.utc)

        if quote.freshness not in ("LIVE", "DELAYED"):
            return None, f"REJECTED_QUOTE_FRESHNESS:{quote.freshness}"
        if quote.ltp is None or not math.isfinite(quote.ltp) or quote.ltp <= 0.0:
            return None, "REJECTED_INVALID_LTP"
        if quote.exchange_event_ts_utc is None:
            return None, "REJECTED_MISSING_EXCHANGE_TS"
        if order.remaining_qty <= 0.0:
            return None, "ORDER_ALREADY_FILLED"

        # Determine reference price (prefer bid/ask when supplied, else conservative spread fallback)
        if order.side == "BUY":
            ref_px = quote.ask_price if (quote.ask_price and quote.ask_price > 0) else quote.ltp * (1.0 + self.cost_cfg.conservative_spread_half_bps / 10000.0)
        else:
            ref_px = quote.bid_price if (quote.bid_price and quote.bid_price > 0) else quote.ltp * (1.0 - self.cost_cfg.conservative_spread_half_bps / 10000.0)

        # Order-type trigger & price checks
        if order.order_type == "LIMIT":
            if order.requested_price is None:
                return None, "INVALID_LIMIT_PRICE"
            if order.side == "BUY" and ref_px > order.requested_price:
                return None, "LIMIT_PRICE_NOT_MET"
            if order.side == "SELL" and ref_px < order.requested_price:
                return None, "LIMIT_PRICE_NOT_MET"
        elif order.order_type in ("STOP_LOSS", "STOP_LOSS_MARKET"):
            if order.stop_price is None:
                return None, "INVALID_STOP_PRICE"
            if order.side == "SELL" and quote.ltp > order.stop_price:
                return None, "STOP_NOT_TRIGGERED"
            if order.side == "BUY" and quote.ltp < order.stop_price:
                return None, "STOP_NOT_TRIGGERED"
            if order.order_type == "STOP_LOSS" and order.requested_price is not None:
                if order.side == "SELL" and ref_px < order.requested_price:
                    return None, "STOP_LIMIT_PRICE_NOT_MET"
                if order.side == "BUY" and ref_px > order.requested_price:
                    return None, "STOP_LIMIT_PRICE_NOT_MET"

        # Liquidity & partial fill cap
        if order.side == "BUY" and quote.ask_qty is not None and quote.ask_qty > 0:
            max_liq = quote.ask_qty
        elif order.side == "SELL" and quote.bid_qty is not None and quote.bid_qty > 0:
            max_liq = quote.bid_qty
        elif quote.volume is not None and quote.volume > 0:
            max_liq = max(1.0, quote.volume * self.cost_cfg.max_participation_rate)
        else:
            max_liq = self.cost_cfg.default_fallback_liquidity_qty

        fill_qty = round(min(order.remaining_qty, max_liq), 6)
        if fill_qty <= 0.0:
            return None, "NO_LIQUIDITY"

        # Slippage
        slip_bps = self.cost_cfg.base_slippage_bps
        if order.side == "BUY":
            exec_px = round(ref_px * (1.0 + slip_bps / 10000.0), 4)
            if order.order_type == "LIMIT" and order.requested_price is not None:
                exec_px = min(exec_px, order.requested_price)
        else:
            exec_px = round(ref_px * (1.0 - slip_bps / 10000.0), 4)
            if order.order_type == "LIMIT" and order.requested_price is not None:
                exec_px = max(exec_px, order.requested_price)

        notional = fill_qty * exec_px
        slip_amt = round(abs(exec_px - ref_px) * fill_qty, 4)
        costs, breakdown = self._compute_costs(order.side, notional)

        fill = PaperFill(
            fill_id=f"fill-{uuid.uuid4().hex[:14]}",
            order_id=order.order_id,
            portfolio_id=order.portfolio_id,
            symbol=order.symbol,
            side=order.side,
            quantity=fill_qty,
            execution_price=exec_px,
            reference_price=round(ref_px, 4),
            bid_price=quote.bid_price,
            ask_price=quote.ask_price,
            slippage_bps=slip_bps,
            slippage_amount=slip_amt,
            transaction_costs=costs,
            cost_breakdown=breakdown,
            execution_model_version=self.cost_cfg.model_version,
            market_data_ts_utc=quote.exchange_event_ts_utc,
            fill_ts_utc=ref_now,
        )
        return fill, "PARTIAL_FILL" if fill_qty < order.remaining_qty - 1e-6 else "FULL_FILL"
