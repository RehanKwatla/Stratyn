"""Transactional Paper Trading Repository (TimescaleDB + In-Memory Fallback for Unit Tests)."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from integration.paper_trading.contracts import (
    CanonicalMarketQuote,
    EngineStatus,
    PaperFill,
    PaperOrder,
    PaperPosition,
)


def _sa_url(dsn: str) -> str:
    if dsn.startswith("postgresql://"):
        return dsn.replace("postgresql://", "postgresql+psycopg://", 1)
    if dsn.startswith("postgres://"):
        return dsn.replace("postgres://", "postgresql+psycopg://", 1)
    return dsn


class PaperTradingRepository:
    """Persists paper portfolios, positions, orders, fills, events, and market snapshots."""

    def __init__(self, database_url: str | None = None, engine: Engine | None = None) -> None:
        self._engine: Engine | None = engine
        if self._engine is None and database_url:
            self._engine = create_engine(_sa_url(database_url), pool_pre_ping=True, connect_args={"connect_timeout": 2})

        # In-memory fallback state (authoritative only when DB is not configured)
        self._mem_portfolios: dict[str, dict[str, Any]] = {}
        self._mem_positions: dict[tuple[str, str], PaperPosition] = {}
        self._mem_orders: dict[str, PaperOrder] = {}
        self._mem_idemp: dict[str, str] = {}
        self._mem_fills: list[PaperFill] = []
        self._mem_events: list[dict[str, Any]] = []

    def ensure_portfolio(self, portfolio_id: str = "default", initial_capital: float = 100000.0) -> dict[str, Any]:
        now = datetime.now(timezone.utc)
        if self._engine is None:
            if portfolio_id not in self._mem_portfolios:
                self._mem_portfolios[portfolio_id] = {
                    "portfolio_id": portfolio_id,
                    "initial_capital": float(initial_capital),
                    "available_cash": float(initial_capital),
                    "reserved_cash": 0.0,
                    "realized_pnl": 0.0,
                    "engine_status": "PAUSED",
                    "updated_at_utc": now,
                }
            return dict(self._mem_portfolios[portfolio_id])

        with self._engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO paper_portfolios (portfolio_id, initial_capital, available_cash, reserved_cash, realized_pnl, paper_trading_only, engine_status, updated_at_utc)
                    VALUES (:pid, :cap, :cap, 0.0, 0.0, TRUE, 'PAUSED', :ts)
                    ON CONFLICT (portfolio_id) DO NOTHING
                    """
                ),
                {"pid": portfolio_id, "cap": float(initial_capital), "ts": now},
            )
            row = conn.execute(
                text("SELECT portfolio_id, initial_capital, available_cash, reserved_cash, realized_pnl, engine_status, updated_at_utc FROM paper_portfolios WHERE portfolio_id = :pid"),
                {"pid": portfolio_id},
            ).mappings().one()
        return dict(row)

    def set_engine_status(self, portfolio_id: str, status: EngineStatus) -> None:
        now = datetime.now(timezone.utc)
        if self._engine is None:
            p = self.ensure_portfolio(portfolio_id)
            p["engine_status"] = status
            p["updated_at_utc"] = now
            self._mem_portfolios[portfolio_id] = p
            return
        with self._engine.begin() as conn:
            conn.execute(
                text("UPDATE paper_portfolios SET engine_status = :st, updated_at_utc = :ts WHERE portfolio_id = :pid"),
                {"st": status, "ts": now, "pid": portfolio_id},
            )

    def _ensure_instrument(self, conn: Any, symbol: str) -> None:
        conn.execute(
            text(
                """
                INSERT INTO instruments (symbol_id, exchange, adjustment_basis)
                VALUES (:sym, 'NSE', 'adjusted')
                ON CONFLICT (symbol_id) DO NOTHING
                """
            ),
            {"sym": symbol},
        )

    def save_market_snapshot(self, quote: CanonicalMarketQuote) -> None:
        if self._engine is None:
            return
        with self._engine.begin() as conn:
            self._ensure_instrument(conn, quote.symbol)
            conn.execute(
                text(
                    """
                    INSERT INTO paper_market_snapshots (
                        snapshot_id, symbol_id, exchange, ltp, open_price, high_price, low_price,
                        prev_close, volume, bid_price, ask_price, data_source, feed_status, freshness,
                        exchange_ts_utc, receive_ts_utc
                    ) VALUES (
                        :sid, :sym, :ex, :ltp, :op, :hi, :lo, :prev, :vol, :bid, :ask, :src, :fs, :fr, :ets, :rts
                    ) ON CONFLICT (snapshot_id) DO NOTHING
                    """
                ),
                {
                    "sid": quote.snapshot_id,
                    "sym": quote.symbol,
                    "ex": quote.exchange,
                    "ltp": quote.ltp,
                    "op": quote.open_price,
                    "hi": quote.high_price,
                    "lo": quote.low_price,
                    "prev": quote.prev_close,
                    "vol": quote.volume,
                    "bid": quote.bid_price,
                    "ask": quote.ask_price,
                    "src": quote.data_source,
                    "fs": quote.feed_status,
                    "fr": quote.freshness,
                    "ets": quote.exchange_event_ts_utc,
                    "rts": quote.receive_ts_utc,
                },
            )

    def get_order_by_idempotency(self, idempotency_key: str) -> PaperOrder | None:
        if self._engine is None:
            oid = self._mem_idemp.get(idempotency_key)
            return self._mem_orders.get(oid) if oid else None
        with self._engine.connect() as conn:
            row = conn.execute(
                text("SELECT * FROM paper_orders WHERE idempotency_key = :ik"),
                {"ik": idempotency_key},
            ).mappings().first()
        return self._row_to_order(row) if row else None

    def get_order(self, order_id: str) -> PaperOrder | None:
        if self._engine is None:
            return self._mem_orders.get(order_id)
        with self._engine.connect() as conn:
            row = conn.execute(
                text("SELECT * FROM paper_orders WHERE order_id = :oid"),
                {"oid": order_id},
            ).mappings().first()
        return self._row_to_order(row) if row else None

    def list_orders(self, portfolio_id: str = "default", limit: int = 50) -> list[PaperOrder]:
        if self._engine is None:
            items = [o for o in self._mem_orders.values() if o.portfolio_id == portfolio_id]
            return sorted(items, key=lambda x: x.created_at_utc, reverse=True)[:limit]
        with self._engine.connect() as conn:
            rows = conn.execute(
                text("SELECT * FROM paper_orders WHERE portfolio_id = :pid ORDER BY created_at_utc DESC LIMIT :lim"),
                {"pid": portfolio_id, "lim": limit},
            ).mappings().all()
        return [self._row_to_order(r) for r in rows]

    def list_fills(self, portfolio_id: str = "default", limit: int = 50) -> list[PaperFill]:
        if self._engine is None:
            items = [f for f in self._mem_fills if f.portfolio_id == portfolio_id]
            return sorted(items, key=lambda x: x.fill_ts_utc, reverse=True)[:limit]
        with self._engine.connect() as conn:
            rows = conn.execute(
                text("SELECT * FROM paper_fills WHERE portfolio_id = :pid ORDER BY fill_ts_utc DESC LIMIT :lim"),
                {"pid": portfolio_id, "lim": limit},
            ).mappings().all()
        return [
            PaperFill(
                fill_id=r["fill_id"],
                order_id=r["order_id"],
                portfolio_id=r["portfolio_id"],
                symbol=r["symbol_id"],
                side=r["side"],
                quantity=r["quantity"],
                execution_price=r["execution_price"],
                reference_price=r["reference_price"],
                slippage_bps=r["slippage_bps"],
                slippage_amount=r["slippage_amount"],
                transaction_costs=r["transaction_costs"],
                cost_breakdown=r["cost_breakdown_json"] if isinstance(r["cost_breakdown_json"], dict) else json.loads(r["cost_breakdown_json"] or "{}"),
                execution_model_version=r["execution_model_version"],
                market_data_ts_utc=r["market_data_ts_utc"],
                fill_ts_utc=r["fill_ts_utc"],
            )
            for r in rows
        ]

    def list_positions(self, portfolio_id: str = "default") -> list[PaperPosition]:
        if self._engine is None:
            return [p for p in self._mem_positions.values() if p.portfolio_id == portfolio_id]
        with self._engine.connect() as conn:
            rows = conn.execute(
                text("SELECT * FROM paper_positions WHERE portfolio_id = :pid ORDER BY updated_at_utc DESC"),
                {"pid": portfolio_id},
            ).mappings().all()
        return [
            PaperPosition(
                portfolio_id=r["portfolio_id"],
                symbol=r["symbol_id"],
                exchange=r["exchange"],
                side=r["side"],
                net_quantity=r["net_quantity"],
                avg_entry_price=r["avg_entry_price"],
                stop_loss=r["stop_loss"],
                target_price=r["target_price"],
                realized_pnl=r["realized_pnl"],
                status=r["status"],
                entry_ts_utc=r["entry_ts_utc"],
                updated_at_utc=r["updated_at_utc"],
            )
            for r in rows
        ]

    def save_order(self, order: PaperOrder, from_status: str | None = None, reason: str | None = None) -> None:
        if self._engine is None:
            self._mem_orders[order.order_id] = order
            self._mem_idemp[order.idempotency_key] = order.order_id
            self._mem_events.append({"order_id": order.order_id, "from": from_status, "to": order.status, "reason": reason, "ts": order.updated_at_utc})
            return
        with self._engine.begin() as conn:
            self._ensure_instrument(conn, order.symbol)
            conn.execute(
                text(
                    """
                    INSERT INTO paper_orders (
                        order_id, idempotency_key, decision_id, portfolio_id, symbol_id, exchange,
                        side, order_type, requested_qty, filled_qty, remaining_qty, requested_price,
                        stop_price, avg_fill_price, status, risk_decision_ref, market_data_ref,
                        rejection_reason, paper_trading_only, created_at_utc, updated_at_utc
                    ) VALUES (
                        :oid, :ik, :did, :pid, :sym, :ex, :side, :ot, :rqty, :fqty, :rem,
                        :rpx, :spx, :avgpx, :st, :rref, :mref, :rej, TRUE, :cts, :uts
                    )
                    ON CONFLICT (order_id) DO UPDATE SET
                        filled_qty = EXCLUDED.filled_qty,
                        remaining_qty = EXCLUDED.remaining_qty,
                        avg_fill_price = EXCLUDED.avg_fill_price,
                        status = EXCLUDED.status,
                        rejection_reason = EXCLUDED.rejection_reason,
                        updated_at_utc = EXCLUDED.updated_at_utc
                    """
                ),
                {
                    "oid": order.order_id,
                    "ik": order.idempotency_key,
                    "did": order.decision_id,
                    "pid": order.portfolio_id,
                    "sym": order.symbol,
                    "ex": order.exchange,
                    "side": order.side,
                    "ot": order.order_type,
                    "rqty": order.requested_qty,
                    "fqty": order.filled_qty,
                    "rem": order.remaining_qty,
                    "rpx": order.requested_price,
                    "spx": order.stop_price,
                    "avgpx": order.avg_fill_price,
                    "st": order.status,
                    "rref": order.risk_decision_ref,
                    "mref": order.market_data_ref,
                    "rej": order.rejection_reason,
                    "cts": order.created_at_utc,
                    "uts": order.updated_at_utc,
                },
            )
            conn.execute(
                text("INSERT INTO paper_order_events (order_id, from_status, to_status, reason, ts_utc) VALUES (:oid, :fs, :ts_st, :rsn, :ts)"),
                {"oid": order.order_id, "fs": from_status, "ts_st": order.status, "rsn": reason, "ts": order.updated_at_utc},
            )

    def apply_fill_transaction(
        self,
        order: PaperOrder,
        fill: PaperFill,
        new_cash: float,
        new_realized_pnl: float,
        position: PaperPosition,
    ) -> None:
        """Atomically persist fill, updated order, updated cash/realized_pnl, and position."""
        if self._engine is None:
            self._mem_fills.append(fill)
            self._mem_orders[order.order_id] = order
            self._mem_positions[(position.portfolio_id, position.symbol)] = position
            p = self.ensure_portfolio(order.portfolio_id)
            p["available_cash"] = new_cash
            p["realized_pnl"] = new_realized_pnl
            p["updated_at_utc"] = fill.fill_ts_utc
            self._mem_portfolios[order.portfolio_id] = p
            return

        with self._engine.begin() as conn:
            self._ensure_instrument(conn, order.symbol)
            conn.execute(
                text(
                    """
                    INSERT INTO paper_fills (
                        fill_id, order_id, portfolio_id, symbol_id, side, quantity,
                        execution_price, reference_price, slippage_bps, slippage_amount,
                        transaction_costs, cost_breakdown_json, execution_model_version,
                        market_data_ts_utc, fill_ts_utc, paper_trading_only
                    ) VALUES (
                        :fid, :oid, :pid, :sym, :side, :qty, :epx, :rpx, :sbps, :samt,
                        :costs, CAST(:cb AS JSONB), :emv, :mts, :fts, TRUE
                    ) ON CONFLICT (fill_id) DO NOTHING
                    """
                ),
                {
                    "fid": fill.fill_id,
                    "oid": fill.order_id,
                    "pid": fill.portfolio_id,
                    "sym": fill.symbol,
                    "side": fill.side,
                    "qty": fill.quantity,
                    "epx": fill.execution_price,
                    "rpx": fill.reference_price,
                    "sbps": fill.slippage_bps,
                    "samt": fill.slippage_amount,
                    "costs": fill.transaction_costs,
                    "cb": json.dumps(fill.cost_breakdown),
                    "emv": fill.execution_model_version,
                    "mts": fill.market_data_ts_utc,
                    "fts": fill.fill_ts_utc,
                },
            )
            conn.execute(
                text(
                    """
                    UPDATE paper_orders SET
                        filled_qty = :fqty, remaining_qty = :rem, avg_fill_price = :avgpx,
                        status = :st, updated_at_utc = :uts
                    WHERE order_id = :oid
                    """
                ),
                {
                    "fqty": order.filled_qty,
                    "rem": order.remaining_qty,
                    "avgpx": order.avg_fill_price,
                    "st": order.status,
                    "uts": order.updated_at_utc,
                    "oid": order.order_id,
                },
            )
            conn.execute(
                text("UPDATE paper_portfolios SET available_cash = :cash, realized_pnl = :rpnl, updated_at_utc = :uts WHERE portfolio_id = :pid"),
                {"cash": new_cash, "rpnl": new_realized_pnl, "uts": fill.fill_ts_utc, "pid": order.portfolio_id},
            )
            conn.execute(
                text(
                    """
                    INSERT INTO paper_positions (
                        portfolio_id, symbol_id, exchange, side, net_quantity, avg_entry_price,
                        stop_loss, target_price, realized_pnl, status, entry_ts_utc, updated_at_utc
                    ) VALUES (
                        :pid, :sym, :ex, :side, :qty, :avg, :sl, :tp, :rpnl, :st, :ets, :uts
                    )
                    ON CONFLICT (portfolio_id, symbol_id) DO UPDATE SET
                        side = EXCLUDED.side,
                        net_quantity = EXCLUDED.net_quantity,
                        avg_entry_price = EXCLUDED.avg_entry_price,
                        stop_loss = EXCLUDED.stop_loss,
                        target_price = EXCLUDED.target_price,
                        realized_pnl = EXCLUDED.realized_pnl,
                        status = EXCLUDED.status,
                        updated_at_utc = EXCLUDED.updated_at_utc
                    """
                ),
                {
                    "pid": position.portfolio_id,
                    "sym": position.symbol,
                    "ex": position.exchange,
                    "side": position.side,
                    "qty": position.net_quantity,
                    "avg": position.avg_entry_price,
                    "sl": position.stop_loss,
                    "tp": position.target_price,
                    "rpnl": position.realized_pnl,
                    "st": position.status,
                    "ets": position.entry_ts_utc,
                    "uts": position.updated_at_utc,
                },
            )

    @staticmethod
    def _row_to_order(r: Any) -> PaperOrder:
        return PaperOrder(
            order_id=r["order_id"],
            idempotency_key=r["idempotency_key"],
            decision_id=r["decision_id"],
            portfolio_id=r["portfolio_id"],
            symbol=r["symbol_id"],
            exchange=r["exchange"],
            side=r["side"],
            order_type=r["order_type"],
            requested_qty=r["requested_qty"],
            filled_qty=r["filled_qty"],
            remaining_qty=r["remaining_qty"],
            requested_price=r["requested_price"],
            stop_price=r["stop_price"],
            avg_fill_price=r["avg_fill_price"],
            status=r["status"],
            risk_decision_ref=r["risk_decision_ref"],
            market_data_ref=r["market_data_ref"],
            rejection_reason=r["rejection_reason"],
            created_at_utc=r["created_at_utc"],
            updated_at_utc=r["updated_at_utc"],
        )
