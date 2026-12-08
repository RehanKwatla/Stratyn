"""Live Paper Trading Engine & Portfolio Accounting (H6)."""
from __future__ import annotations

import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from integration.orchestration.contracts import OrchestrationDecision, PortfolioConstraints
from integration.paper_trading.contracts import (
    CanonicalMarketQuote,
    EngineStatus,
    OrderStatus,
    OrderType,
    PaperFill,
    PaperOrder,
    PaperPortfolioState,
    PaperPosition,
    VALID_ORDER_TRANSITIONS,
)
from integration.paper_trading.execution_model import RealisticExecutionModel
from integration.paper_trading.market_data_service import CanonicalMarketDataService
from integration.paper_trading.repository import PaperTradingRepository
from integration.paper_trading.session_manager import MarketSessionManager
from integration.risk_execution_bridge import PAPER_TRADING_ONLY


class LivePaperTradingEngine:
    """Persistent, idempotent, paper-only execution & portfolio accounting engine."""

    def __init__(
        self,
        repo: PaperTradingRepository | None = None,
        market_data: CanonicalMarketDataService | None = None,
        session_mgr: MarketSessionManager | None = None,
        exec_model: RealisticExecutionModel | None = None,
        constraints: PortfolioConstraints | None = None,
        portfolio_id: str = "default",
        initial_capital: float = 100000.0,
    ) -> None:
        if not PAPER_TRADING_ONLY:
            raise RuntimeError("PAPER_TRADING_ONLY must remain True")
        self.paper_trading_only = True
        self.repo = repo or PaperTradingRepository()
        self.market_data = market_data or CanonicalMarketDataService()
        self.session_mgr = session_mgr or MarketSessionManager()
        self.exec_model = exec_model or RealisticExecutionModel()
        self.constraints = constraints or PortfolioConstraints()
        self.portfolio_id = portfolio_id
        self.repo.ensure_portfolio(portfolio_id, initial_capital=initial_capital)

        self._worker_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

    def start(self, poll_interval_seconds: float = 5.0) -> EngineStatus:
        self.repo.set_engine_status(self.portfolio_id, "RUNNING")
        if self._worker_thread is None or not self._worker_thread.is_alive():
            self._stop_event.clear()
            self._worker_thread = threading.Thread(
                target=self._worker_loop,
                args=(poll_interval_seconds,),
                daemon=True,
                name="stratyn-h6-paper-worker",
            )
            self._worker_thread.start()
        return "RUNNING"

    def pause(self) -> EngineStatus:
        self.repo.set_engine_status(self.portfolio_id, "PAUSED")
        return "PAUSED"

    def resume(self) -> EngineStatus:
        return self.start()

    def stop(self) -> EngineStatus:
        self._stop_event.set()
        self.repo.set_engine_status(self.portfolio_id, "STOPPED")
        return "STOPPED"

    def _worker_loop(self, poll_interval_seconds: float) -> None:
        while not self._stop_event.is_set():
            try:
                p = self.repo.ensure_portfolio(self.portfolio_id)
                if p["engine_status"] == "RUNNING":
                    self.tick_cycle()
            except Exception:
                pass
            self._stop_event.wait(poll_interval_seconds)

    def tick_cycle(self) -> None:
        """Refresh subscribed quotes and evaluate open orders + position stop/target protections."""
        for sym in self.market_data.subscriptions():
            self.market_data.refresh_quote(sym)
        self.evaluate_open_orders_and_protections()

    def _transition_order(self, order: PaperOrder, to_status: OrderStatus, reason: str | None = None) -> PaperOrder:
        if to_status not in VALID_ORDER_TRANSITIONS[order.status]:
            raise ValueError(f"Invalid order transition: {order.status} -> {to_status}")
        prev = order.status
        order.status = to_status
        order.updated_at_utc = datetime.now(timezone.utc)
        if to_status in ("REJECTED", "FAILED", "CANCELLED") and reason:
            order.rejection_reason = reason
        self.repo.save_order(order, from_status=prev, reason=reason)
        return order

    def submit_from_decision(
        self,
        decision: OrchestrationDecision,
        order_type: OrderType = "MARKET",
        requested_price: float | None = None,
        stop_loss: float | None = None,
        target_price: float | None = None,
        bypass_session_check: bool = False,
        max_decision_age_seconds: float | None = None,
    ) -> PaperOrder:
        """Convert an H5 OrchestrationDecision into an idempotent paper order and simulate execution."""
        with self._lock:
            idemp_key = f"h5:{decision.decision_id}"
            existing = self.repo.get_order_by_idempotency(idemp_key)
            if existing is not None:
                return existing

            now = datetime.now(timezone.utc)
            if decision.action not in ("BUY", "SELL"):
                raise ValueError(f"Cannot create order for non-executable action: {decision.action}")

            qty = abs(float(decision.allocation.proposed_quantity))
            if qty <= 0.0:
                raise ValueError("Proposed quantity must be positive")

            order = PaperOrder(
                order_id=f"ord-{uuid.uuid4().hex[:14]}",
                idempotency_key=idemp_key,
                decision_id=decision.decision_id,
                portfolio_id=self.portfolio_id,
                symbol=decision.symbol,
                side=decision.action,
                order_type=order_type,
                requested_qty=qty,
                filled_qty=0.0,
                remaining_qty=qty,
                requested_price=requested_price,
                stop_price=stop_loss,
                status="PROPOSED",
                risk_decision_ref=f"sp05:{decision.sp05_risk_classification}",
                created_at_utc=now,
                updated_at_utc=now,
            )
            self.repo.save_order(order, from_status=None, reason="CREATED_FROM_H5_DECISION")

            # 0. Decision freshness gate (prevent executing stale persisted decisions)
            if max_decision_age_seconds is not None:
                dec_ts = decision.decision_timestamp_utc
                if dec_ts.tzinfo is None:
                    dec_ts = dec_ts.replace(tzinfo=timezone.utc)
                if (now - dec_ts).total_seconds() > max_decision_age_seconds:
                    return self._transition_order(order, "REJECTED", "STALE_H5_DECISION")

            # 1. SP-05 & Risk Authority Gate
            if not decision.risk_approved or not decision.allocation.approved:
                return self._transition_order(order, "REJECTED", "SP05_OR_ALLOCATION_NOT_APPROVED")

            # 2. Session check (do not execute outside supported market session unless explicitly bypassed)
            sess = self.session_mgr.get_status(now)
            if not sess.is_executable and not bypass_session_check:
                return self._transition_order(order, "REJECTED", f"MARKET_SESSION_{sess.state}")

            # 3. Short-selling guard
            positions = {p.symbol: p for p in self.repo.list_positions(self.portfolio_id)}
            pos = positions.get(decision.symbol)
            if order.side == "SELL" and (pos is None or pos.net_quantity <= 0.0) and not self.constraints.allow_short_selling:
                return self._transition_order(order, "REJECTED", "SHORT_SELLING_DISABLED")

            # 4. Canonical market quote check
            quote = self.market_data.refresh_quote(decision.symbol)
            self.repo.save_market_snapshot(quote)
            order.market_data_ref = quote.snapshot_id
            if quote.freshness not in ("LIVE", "DELAYED") or quote.ltp is None:
                return self._transition_order(order, "REJECTED", f"MARKET_DATA_{quote.freshness}")

            # 5. Cash sufficiency check for BUY
            p_row = self.repo.ensure_portfolio(self.portfolio_id)
            if order.side == "BUY":
                est_notional = qty * quote.ltp * 1.005
                if p_row["available_cash"] < est_notional:
                    return self._transition_order(order, "REJECTED", "INSUFFICIENT_AVAILABLE_CASH")

            self._transition_order(order, "RISK_APPROVED", "SP05_AND_CONSTRAINTS_PASSED")
            self._transition_order(order, "SUBMITTED", "SUBMITTED_TO_PAPER_SIMULATOR")
            self._transition_order(order, "OPEN", "OPEN_FOR_SIMULATED_FILL")

            self._execute_against_quote(order, quote, stop_loss=stop_loss, target_price=target_price)
            return self.repo.get_order(order.order_id) or order

    def _execute_against_quote(
        self,
        order: PaperOrder,
        quote: CanonicalMarketQuote,
        stop_loss: float | None = None,
        target_price: float | None = None,
    ) -> PaperFill | None:
        fill, reason = self.exec_model.try_fill(order, quote)
        if fill is None:
            return None

        p_row = self.repo.ensure_portfolio(self.portfolio_id)
        positions = {p.symbol: p for p in self.repo.list_positions(self.portfolio_id)}
        pos = positions.get(order.symbol)

        prev_filled = order.filled_qty
        new_filled = round(prev_filled + fill.quantity, 6)
        new_rem = round(max(0.0, order.requested_qty - new_filled), 6)
        prev_val = (order.avg_fill_price or 0.0) * prev_filled
        order.avg_fill_price = round((prev_val + fill.execution_price * fill.quantity) / new_filled, 4)
        order.filled_qty = new_filled
        order.remaining_qty = new_rem
        order.status = "FILLED" if new_rem <= 1e-6 else "PARTIALLY_FILLED"
        order.updated_at_utc = fill.fill_ts_utc

        cash = float(p_row["available_cash"])
        port_realized = float(p_row["realized_pnl"])
        now = fill.fill_ts_utc

        if order.side == "BUY":
            total_debit = fill.quantity * fill.execution_price + fill.transaction_costs
            if cash < total_debit:
                self._transition_order(order, "FAILED", "INSUFFICIENT_CASH_AT_FILL")
                return None
            new_cash = round(cash - total_debit, 4)
            if pos is None or pos.status == "CLOSED" or pos.net_quantity <= 0.0:
                new_pos = PaperPosition(
                    portfolio_id=self.portfolio_id,
                    symbol=order.symbol,
                    side="LONG",
                    net_quantity=fill.quantity,
                    avg_entry_price=fill.execution_price,
                    stop_loss=stop_loss,
                    target_price=target_price,
                    realized_pnl=pos.realized_pnl if pos else 0.0,
                    status="OPEN",
                    entry_ts_utc=now,
                    updated_at_utc=now,
                )
            else:
                tot_q = round(pos.net_quantity + fill.quantity, 6)
                avg_px = round((pos.net_quantity * pos.avg_entry_price + fill.quantity * fill.execution_price) / tot_q, 4)
                new_pos = PaperPosition(
                    portfolio_id=self.portfolio_id,
                    symbol=order.symbol,
                    side="LONG",
                    net_quantity=tot_q,
                    avg_entry_price=avg_px,
                    stop_loss=stop_loss or pos.stop_loss,
                    target_price=target_price or pos.target_price,
                    realized_pnl=pos.realized_pnl,
                    status="OPEN",
                    entry_ts_utc=pos.entry_ts_utc,
                    updated_at_utc=now,
                )
        else:
            if pos is None or pos.net_quantity < fill.quantity - 1e-6:
                self._transition_order(order, "FAILED", "INSUFFICIENT_POSITION_FOR_SELL")
                return None
            proceeds = fill.quantity * fill.execution_price - fill.transaction_costs
            new_cash = round(cash + proceeds, 4)
            trade_pnl = round((fill.execution_price - pos.avg_entry_price) * fill.quantity - fill.transaction_costs, 4)
            port_realized = round(port_realized + trade_pnl, 4)
            rem_pos = round(max(0.0, pos.net_quantity - fill.quantity), 6)
            new_pos = PaperPosition(
                portfolio_id=self.portfolio_id,
                symbol=order.symbol,
                side="FLAT" if rem_pos <= 1e-6 else "LONG",
                net_quantity=rem_pos,
                avg_entry_price=0.0 if rem_pos <= 1e-6 else pos.avg_entry_price,
                stop_loss=None if rem_pos <= 1e-6 else pos.stop_loss,
                target_price=None if rem_pos <= 1e-6 else pos.target_price,
                realized_pnl=round(pos.realized_pnl + trade_pnl, 4),
                status="CLOSED" if rem_pos <= 1e-6 else "OPEN",
                entry_ts_utc=pos.entry_ts_utc,
                updated_at_utc=now,
            )

        self.repo.apply_fill_transaction(order, fill, new_cash, port_realized, new_pos)
        return fill

    def cancel_order(self, order_id: str) -> PaperOrder:
        with self._lock:
            order = self.repo.get_order(order_id)
            if order is None:
                raise KeyError(f"Order not found: {order_id}")
            return self._transition_order(order, "CANCELLED", "USER_CANCELLED")

    def evaluate_open_orders_and_protections(self) -> list[PaperFill]:
        """Try filling OPEN/PARTIALLY_FILLED orders and trigger stop-loss/target exits on fresh quotes."""
        fills: list[PaperFill] = []
        with self._lock:
            for order in self.repo.list_orders(self.portfolio_id, limit=200):
                if order.status in ("OPEN", "PARTIALLY_FILLED"):
                    quote = self.market_data.get_latest_cached(order.symbol)
                    if quote and quote.freshness in ("LIVE", "DELAYED"):
                        f = self._execute_against_quote(order, quote)
                        if f is not None:
                            fills.append(f)

            # Stop-loss & target protection on open LONG positions (only using fresh quotes!)
            for pos in self.repo.list_positions(self.portfolio_id):
                if pos.status != "OPEN" or pos.net_quantity <= 0.0:
                    continue
                quote = self.market_data.get_latest_cached(pos.symbol)
                if quote is None or quote.freshness not in ("LIVE", "DELAYED") or quote.ltp is None:
                    continue
                hit_sl = pos.stop_loss is not None and quote.ltp <= pos.stop_loss
                hit_tp = pos.target_price is not None and quote.ltp >= pos.target_price
                if hit_sl or hit_tp:
                    reason = "STOP_LOSS_TRIGGERED" if hit_sl else "TARGET_TRIGGERED"
                    now = datetime.now(timezone.utc)
                    exit_order = PaperOrder(
                        order_id=f"ord-{uuid.uuid4().hex[:14]}",
                        idempotency_key=f"prot:{pos.symbol}:{quote.snapshot_id}",
                        portfolio_id=self.portfolio_id,
                        symbol=pos.symbol,
                        side="SELL",
                        order_type="MARKET",
                        requested_qty=pos.net_quantity,
                        remaining_qty=pos.net_quantity,
                        status="OPEN",
                        market_data_ref=quote.snapshot_id,
                        created_at_utc=now,
                        updated_at_utc=now,
                    )
                    self.repo.save_order(exit_order, from_status=None, reason=reason)
                    f = self._execute_against_quote(exit_order, quote)
                    if f is not None:
                        fills.append(f)
        return fills

    def get_portfolio_state(self) -> PaperPortfolioState:
        p_row = self.repo.ensure_portfolio(self.portfolio_id)
        positions = self.repo.list_positions(self.portfolio_id)
        orders = self.repo.list_orders(self.portfolio_id, limit=200)
        pending_cnt = sum(1 for o in orders if o.status in ("PROPOSED", "RISK_APPROVED", "SUBMITTED", "OPEN", "PARTIALLY_FILLED"))

        enriched: list[PaperPosition] = []
        invested = 0.0
        mkt_val_sum = 0.0
        all_priced = True

        for pos in positions:
            if pos.status == "OPEN" and pos.net_quantity > 0:
                invested += pos.net_quantity * pos.avg_entry_price
                q = self.market_data.get_latest_cached(pos.symbol)
                if q is not None and q.ltp is not None:
                    pos.current_price = q.ltp
                    pos.price_freshness = q.freshness
                    pos.market_value = round(pos.net_quantity * q.ltp, 2)
                    pos.unrealized_pnl = round((q.ltp - pos.avg_entry_price) * pos.net_quantity, 2)
                    mkt_val_sum += pos.market_value
                else:
                    all_priced = False
            enriched.append(pos)

        open_cnt = sum(1 for p in enriched if p.status == "OPEN" and p.net_quantity > 0)
        cash = float(p_row["available_cash"])
        realized = float(p_row["realized_pnl"])
        init_cap = float(p_row["initial_capital"])

        cur_mkt_val = round(mkt_val_sum, 2) if (all_priced or open_cnt == 0) else None
        port_val = round(cash + cur_mkt_val, 2) if cur_mkt_val is not None else None
        unr_pnl = round(cur_mkt_val - invested, 2) if cur_mkt_val is not None else None
        tot_pnl = round(realized + unr_pnl, 2) if unr_pnl is not None else None
        ret_pct = round((tot_pnl / init_cap) * 100.0, 4) if (tot_pnl is not None and init_cap > 0) else None

        return PaperPortfolioState(
            portfolio_id=self.portfolio_id,
            engine_status=p_row["engine_status"],
            initial_capital=init_cap,
            available_cash=round(cash, 2),
            reserved_cash=round(float(p_row["reserved_cash"]), 2),
            invested_capital=round(invested, 2),
            current_market_value=cur_mkt_val,
            portfolio_value=port_val,
            realized_pnl=round(realized, 2),
            unrealized_pnl=unr_pnl,
            total_pnl=tot_pnl,
            portfolio_return_pct=ret_pct,
            open_positions_count=open_cnt,
            pending_orders_count=pending_cnt,
            last_updated_utc=p_row["updated_at_utc"],
            positions=enriched,
        )

    def get_performance_metrics(self) -> dict[str, Any]:
        port = self.get_portfolio_state()
        closed = [p for p in port.positions if p.status == "CLOSED"]
        wins = sum(1 for p in closed if p.realized_pnl > 0)
        losses = sum(1 for p in closed if p.realized_pnl < 0)
        win_rate = round((wins / len(closed)) * 100.0, 2) if closed else None
        fills = self.repo.list_fills(self.portfolio_id, limit=500)
        total_costs = round(sum(f.transaction_costs for f in fills), 4)
        total_slippage = round(sum(f.slippage_amount for f in fills), 4)
        return {
            "paper_trading_only": True,
            "closed_trades_count": len(closed),
            "wins": wins,
            "losses": losses,
            "win_rate_pct": win_rate,  # None when 0 closed trades (never computed from open trades)
            "realized_pnl": port.realized_pnl,
            "unrealized_pnl": port.unrealized_pnl,
            "total_pnl": port.total_pnl,
            "portfolio_return_pct": port.portfolio_return_pct,
            "total_fills": len(fills),
            "total_transaction_costs": total_costs,
            "total_slippage_amount": total_slippage,
        }
