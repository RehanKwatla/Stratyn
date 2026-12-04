"""TimescaleDB / PostgreSQL persistence client (parameterized SQL, transactional, UTC, idempotent)."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from integration.candidate_contract import CandidateSignal
from integration.market_data import normalize_ist_to_utc
from integration.risk_execution_bridge import BridgeOutcome

logger = logging.getLogger(__name__)


def _sqlalchemy_url(raw_url: str) -> str:
    if raw_url.startswith("postgres://"):
        return "postgresql+psycopg://" + raw_url[len("postgres://") :]
    if raw_url.startswith("postgresql://") and "+psycopg" not in raw_url:
        return "postgresql+psycopg://" + raw_url[len("postgresql://") :]
    return raw_url


class TimescaleStorageClient:
    """Thin transactional persistence wrapper matching infra/migrations/001_initial_schema.sql."""

    def __init__(self, database_url: str | None) -> None:
        self._database_url = database_url
        self._engine: Engine | None = None
        if database_url:
            self._engine = create_engine(
                _sqlalchemy_url(database_url),
                pool_pre_ping=True,
                connect_args={"connect_timeout": 2},
            )

    def check_health(self) -> str:
        if self._engine is None:
            return "unverified"
        try:
            with self._engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return "healthy"
        except Exception as exc:
            logger.warning("TimescaleDB health check failed: %s", type(exc).__name__)
            return "unavailable"

    def ensure_instrument(
        self,
        symbol: str,
        exchange: str = "NSE",
        sector: str | None = None,
        adjustment_basis: str = "adjusted",
    ) -> bool:
        if self._engine is None:
            return False
        canon = symbol.strip().upper()
        try:
            with self._engine.begin() as conn:
                conn.execute(
                    text(
                        """
                        INSERT INTO instruments (symbol_id, exchange, sector, adjustment_basis)
                        VALUES (:symbol_id, :exchange, :sector, :adjustment_basis)
                        ON CONFLICT (symbol_id) DO NOTHING
                        """
                    ),
                    {
                        "symbol_id": canon,
                        "exchange": exchange,
                        "sector": sector,
                        "adjustment_basis": adjustment_basis,
                    },
                )
            return True
        except Exception as exc:
            logger.warning("Failed to persist instrument %s: %s", canon, type(exc).__name__)
            return False

    def persist_ohlcv(self, symbol: str, df: pd.DataFrame, provider: str = "parquet_snapshot") -> int:
        if self._engine is None or df is None or df.empty:
            return 0
        canon = symbol.strip().upper()
        try:
            self.ensure_instrument(canon)
            rows: list[dict[str, Any]] = []
            for _, row in df.iterrows():
                rows.append(
                    {
                        "symbol_id": canon,
                        "ts_utc": normalize_ist_to_utc(row["date"]),
                        "open": float(row["open"]),
                        "high": float(row["high"]),
                        "low": float(row["low"]),
                        "close": float(row["close"]),
                        "volume": float(row["volume"]),
                        "provider": provider,
                    }
                )
            with self._engine.begin() as conn:
                conn.execute(
                    text(
                        """
                        INSERT INTO ohlcv_daily (symbol_id, ts_utc, open, high, low, close, volume, provider)
                        VALUES (:symbol_id, :ts_utc, :open, :high, :low, :close, :volume, :provider)
                        ON CONFLICT (symbol_id, ts_utc) DO NOTHING
                        """
                    ),
                    rows,
                )
            return len(rows)
        except Exception as exc:
            logger.warning("Failed to persist OHLCV for %s: %s", canon, type(exc).__name__)
            return 0

    def persist_candidates(self, candidates: list[CandidateSignal]) -> bool:
        if self._engine is None or not candidates:
            return False
        try:
            symbols = sorted({c.symbol for c in candidates})
            with self._engine.begin() as conn:
                for sym in symbols:
                    conn.execute(
                        text(
                            """
                            INSERT INTO instruments (symbol_id)
                            VALUES (:symbol_id)
                            ON CONFLICT (symbol_id) DO NOTHING
                            """
                        ),
                        {"symbol_id": sym},
                    )
                params = [
                    {
                        "candidate_id": c.candidate_id,
                        "schema_version": c.schema_version,
                        "source_type": c.source_type,
                        "strategy_id": c.strategy_id,
                        "model_version": c.model_version,
                        "symbol_id": c.symbol,
                        "signal_ts_utc": c.signal_timestamp.astimezone(timezone.utc),
                        "data_ts_utc": c.data_timestamp.astimezone(timezone.utc),
                        "direction": int(c.direction),
                        "prediction_horizon": c.prediction_horizon,
                        "validity": bool(c.validity),
                        "provenance": c.provenance,
                        "payload": c.to_deterministic_json(),
                    }
                    for c in candidates
                ]
                conn.execute(
                    text(
                        """
                        INSERT INTO candidate_signals (
                            candidate_id, schema_version, source_type, strategy_id, model_version,
                            symbol_id, signal_ts_utc, data_ts_utc, direction, prediction_horizon,
                            validity, provenance, payload
                        )
                        VALUES (
                            :candidate_id, :schema_version, :source_type, :strategy_id, :model_version,
                            :symbol_id, :signal_ts_utc, :data_ts_utc, :direction, :prediction_horizon,
                            :validity, :provenance, CAST(:payload AS jsonb)
                        )
                        ON CONFLICT (candidate_id) DO NOTHING
                        """
                    ),
                    params,
                )
            return True
        except Exception as exc:
            logger.warning("Failed to persist candidates: %s", type(exc).__name__)
            return False

    def persist_simulation_outcome(
        self,
        candidate: CandidateSignal,
        outcome: BridgeOutcome,
        decision_id: str,
        order_id: str,
    ) -> bool:
        if self._engine is None:
            return False
        if not outcome.paper_trading_only:
            raise RuntimeError("PAPER_TRADING_ONLY=True enforcement violation")
        try:
            now_utc = datetime.now(timezone.utc)
            with self._engine.begin() as conn:
                conn.execute(
                    text(
                        """
                        INSERT INTO instruments (symbol_id)
                        VALUES (:symbol_id)
                        ON CONFLICT (symbol_id) DO NOTHING
                        """
                    ),
                    {"symbol_id": candidate.symbol},
                )
                conn.execute(
                    text(
                        """
                        INSERT INTO candidate_signals (
                            candidate_id, schema_version, source_type, strategy_id, model_version,
                            symbol_id, signal_ts_utc, data_ts_utc, direction, prediction_horizon,
                            validity, provenance, payload
                        )
                        VALUES (
                            :candidate_id, :schema_version, :source_type, :strategy_id, :model_version,
                            :symbol_id, :signal_ts_utc, :data_ts_utc, :direction, :prediction_horizon,
                            :validity, :provenance, CAST(:payload AS jsonb)
                        )
                        ON CONFLICT (candidate_id) DO NOTHING
                        """
                    ),
                    {
                        "candidate_id": candidate.candidate_id,
                        "schema_version": candidate.schema_version,
                        "source_type": candidate.source_type,
                        "strategy_id": candidate.strategy_id,
                        "model_version": candidate.model_version,
                        "symbol_id": candidate.symbol,
                        "signal_ts_utc": candidate.signal_timestamp.astimezone(timezone.utc),
                        "data_ts_utc": candidate.data_timestamp.astimezone(timezone.utc),
                        "direction": int(candidate.direction),
                        "prediction_horizon": candidate.prediction_horizon,
                        "validity": bool(candidate.validity),
                        "provenance": candidate.provenance,
                        "payload": candidate.to_deterministic_json(),
                    },
                )
                conn.execute(
                    text(
                        """
                        INSERT INTO risk_decisions (
                            decision_id, candidate_id, approved, action_taken, target_weight, reasons, ts_utc
                        )
                        VALUES (
                            :decision_id, :candidate_id, :approved, :action_taken, :target_weight, CAST(:reasons AS jsonb), :ts_utc
                        )
                        ON CONFLICT (decision_id) DO NOTHING
                        """
                    ),
                    {
                        "decision_id": decision_id,
                        "candidate_id": candidate.candidate_id,
                        "approved": bool(outcome.risk_decision.approved),
                        "action_taken": str(outcome.risk_decision.action_taken),
                        "target_weight": float(outcome.risk_decision.approved_target_weight),
                        "reasons": json.dumps(list(outcome.risk_decision.reasons)),
                        "ts_utc": now_utc,
                    },
                )
                conn.execute(
                    text(
                        """
                        INSERT INTO simulated_orders_ledger (
                            order_id, decision_id, symbol_id, side, shares_delta, fill_price, cost_paid, paper_trading_only, ts_utc
                        )
                        VALUES (
                            :order_id, :decision_id, :symbol_id, :side, :shares_delta, :fill_price, :cost_paid, TRUE, :ts_utc
                        )
                        ON CONFLICT (order_id) DO NOTHING
                        """
                    ),
                    {
                        "order_id": order_id,
                        "decision_id": decision_id,
                        "symbol_id": candidate.symbol,
                        "side": str(outcome.execution_result.side),
                        "shares_delta": float(outcome.execution_result.shares_delta),
                        "fill_price": float(outcome.execution_result.fill_price),
                        "cost_paid": float(outcome.execution_result.cost_paid),
                        "ts_utc": now_utc,
                    },
                )
            return True
        except Exception as exc:
            logger.warning("Failed to persist simulation outcome: %s", type(exc).__name__)
            return False

    def dispose(self) -> None:
        if self._engine is not None:
            self._engine.dispose()
