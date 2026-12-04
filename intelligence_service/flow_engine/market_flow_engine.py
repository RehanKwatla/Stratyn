"""MarketFlowIntelligenceEngine: Orchestrates Tredye adapters, dominance classification, and persistence."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

from sqlalchemy import text
from sqlalchemy.engine import Engine

from integration.candidate_contract import CandidateSignal
from intelligence_service.clients.redis_client import RedisCacheClient
from intelligence_service.flow_engine.tredye_candidate_adapter import TredyeCandidateAdapter
from intelligence_service.flow_engine.tredye_data_adapter import TredyeDataAdapter
from intelligence_service.flow_engine.tredye_event_adapter import TredyeEventAdapter
from intelligence_service.flow_engine.tredye_flow_context_adapter import (
    NormalizedFlowContext,
    TredyeFlowContextAdapter,
)

logger = logging.getLogger(__name__)

DominanceSide = Literal["BULL", "BEAR", "FLAT", "UNAVAILABLE"]

# Neutral bands aligned with D:\tredye-noti-audit\src\engine\flow.js (NEUTRAL_BANDS)
PRICE_PCT_NEUTRAL_BAND = 0.03
BUY_PCT_NEUTRAL_BAND = 1.0
IMB_PCT_NEUTRAL_BAND = 2.0


@dataclass
class FlowIntelligenceResult:
    symbol: str
    dominance_side: DominanceSide
    context: NormalizedFlowContext | None
    candidate: CandidateSignal | None
    persisted: bool
    capabilities_persisted: bool
    errors: list[str] = field(default_factory=list)


class MarketFlowIntelligenceEngine:
    """Central Market Flow Intelligence Engine (fail-closed, None-preserving, non-authoritative)."""

    def __init__(
        self,
        data_adapter: TredyeDataAdapter,
        context_adapter: TredyeFlowContextAdapter | None = None,
        candidate_adapter: TredyeCandidateAdapter | None = None,
        event_adapter: TredyeEventAdapter | None = None,
        engine: Engine | None = None,
        redis_cache: RedisCacheClient | None = None,
    ) -> None:
        self.data_adapter = data_adapter
        self.context_adapter = context_adapter or TredyeFlowContextAdapter()
        self.candidate_adapter = candidate_adapter or TredyeCandidateAdapter()
        self.event_adapter = event_adapter
        self._engine = engine
        self._redis = redis_cache

    @staticmethod
    def classify_dominance(ctx: NormalizedFlowContext | None) -> DominanceSide:
        if ctx is None:
            return "UNAVAILABLE"
        if ctx.freshness_status in ("STALE", "UNAVAILABLE") or ctx.source_ts_utc is None:
            return "UNAVAILABLE"
        if ctx.ltp is None or ctx.ltp <= 0.0:
            return "UNAVAILABLE"

        has_any_flow = any(
            v is not None
            for v in (
                ctx.buy_pct,
                ctx.cvd.value if ctx.cvd else None,
                ctx.imb,
            )
        )
        if not has_any_flow:
            return "UNAVAILABLE"

        if ctx.total_checks is not None and ctx.total_checks <= 0:
            return "UNAVAILABLE"

        # Preserve Tredye's evaluated classification when available & valid
        if ctx.tredye_side in ("BULL", "BEAR", "FLAT") and (ctx.total_checks or 0) >= 1:
            return ctx.tredye_side  # type: ignore[return-value]

        # Fallback: evaluate available non-missing checks using Tredye NEUTRAL_BANDS
        bull = 0
        bear = 0
        checks = 0
        if ctx.vwap is not None and ctx.vwap > 0:
            checks += 1
            pct = ((ctx.ltp - ctx.vwap) / ctx.vwap) * 100.0
            if pct > PRICE_PCT_NEUTRAL_BAND:
                bull += 1
            elif pct < -PRICE_PCT_NEUTRAL_BAND:
                bear += 1
        if ctx.poc is not None and ctx.poc > 0:
            checks += 1
            pct = ((ctx.ltp - ctx.poc) / ctx.poc) * 100.0
            if pct > PRICE_PCT_NEUTRAL_BAND:
                bull += 1
            elif pct < -PRICE_PCT_NEUTRAL_BAND:
                bear += 1
        if ctx.buy_pct is not None:
            checks += 1
            diff = ctx.buy_pct - 50.0
            if diff > BUY_PCT_NEUTRAL_BAND:
                bull += 1
            elif diff < -BUY_PCT_NEUTRAL_BAND:
                bear += 1
        if ctx.cvd and ctx.cvd.value is not None:
            checks += 1
            if ctx.cvd.value > 0:
                bull += 1
            elif ctx.cvd.value < 0:
                bear += 1
        if ctx.imb is not None:
            checks += 1
            imb_pct = ctx.imb * 100.0 if abs(ctx.imb) <= 1.0 else ctx.imb
            if imb_pct > IMB_PCT_NEUTRAL_BAND:
                bull += 1
            elif imb_pct < -IMB_PCT_NEUTRAL_BAND:
                bear += 1

        if checks == 0:
            return "UNAVAILABLE"
        score = bull - bear
        if score > 0:
            return "BULL"
        if score < 0:
            return "BEAR"
        return "FLAT"

    def analyze_symbol(
        self, symbol: str, persist: bool = True
    ) -> FlowIntelligenceResult:
        canon = self.data_adapter.mapper.to_canonical(symbol)
        state_res = self.data_adapter.fetch_state()
        if state_res.status != "OK" or state_res.data is None:
            return FlowIntelligenceResult(
                symbol=canon,
                dominance_side="UNAVAILABLE",
                context=None,
                candidate=None,
                persisted=False,
                capabilities_persisted=False,
                errors=list(state_res.errors),
            )

        universe = state_res.data.get("universe") or []
        raw_item = next(
            (
                u
                for u in universe
                if isinstance(u, dict)
                and self.data_adapter.mapper.to_canonical(str(u.get("symbol", ""))) == canon
            ),
            None,
        )
        if raw_item is None:
            return FlowIntelligenceResult(
                symbol=canon,
                dominance_side="UNAVAILABLE",
                context=None,
                candidate=None,
                persisted=False,
                capabilities_persisted=False,
                errors=["SYMBOL_NOT_IN_TREDYE_STATE"],
            )

        ctx = self.context_adapter.normalize(
            raw_item=raw_item,
            source_ts_utc=state_res.source_ts_utc,
            receive_ts_utc=state_res.receive_ts_utc,
            source_name="tredye_noti",
            provenance=state_res.provenance,
        )
        dominance = self.classify_dominance(ctx)
        candidate = self.candidate_adapter.to_candidate(ctx, dominance)

        persisted = False
        caps_persisted = False
        if persist and self._engine is not None:
            if dominance != "UNAVAILABLE" and ctx.source_ts_utc is not None:
                persisted = self._persist_snapshot(ctx, dominance)
            caps_persisted = self._persist_capabilities(ctx)

        if self._redis is not None and dominance != "UNAVAILABLE":
            self._redis.set_context(
                f"flow:{canon}",
                {
                    "symbol": canon,
                    "dominance_side": dominance,
                    "freshness_status": ctx.freshness_status,
                    "source_ts_utc": ctx.source_ts_utc.isoformat() if ctx.source_ts_utc else None,
                    "buy_pct": ctx.buy_pct,
                    "cvd": ctx.cvd.value if ctx.cvd else None,
                    "imb": ctx.imb,
                    "strength_score": ctx.strength_score,
                },
            )

        return FlowIntelligenceResult(
            symbol=canon,
            dominance_side=dominance,
            context=ctx,
            candidate=candidate,
            persisted=persisted,
            capabilities_persisted=caps_persisted,
            errors=list(ctx.data_quality_notes),
        )

    def _persist_snapshot(
        self, ctx: NormalizedFlowContext, dominance: DominanceSide
    ) -> bool:
        if self._engine is None or ctx.source_ts_utc is None or dominance == "UNAVAILABLE":
            return False
        try:
            with self._engine.begin() as conn:
                feed_tier_row = conn.execute(
                    text("SELECT feed_tier FROM nse_universe_registry WHERE symbol_id = :sym"),
                    {"sym": ctx.symbol},
                ).fetchone()
                feed_tier = feed_tier_row[0] if feed_tier_row else "UNAVAILABLE"

                conn.execute(
                    text(
                        """
                        INSERT INTO intraday_flow_snapshots (
                            ts_utc, symbol_id, ltp, vwap, poc, val, vah,
                            buy_pct, sell_pct, book_buy_pct, cvd, imb, rupee_flow_cr,
                            aggressor_buy_vol, aggressor_sell_vol, agree, total_checks,
                            strength_score, dominance_side, feed_tier, provenance
                        )
                        VALUES (
                            :ts_utc, :symbol_id, :ltp, :vwap, :poc, :val, :vah,
                            :buy_pct, :sell_pct, :book_buy_pct, :cvd, :imb, :rupee_flow_cr,
                            :aggressor_buy_vol, :aggressor_sell_vol, :agree, :total_checks,
                            :strength_score, :dominance_side, :feed_tier, :provenance
                        )
                        ON CONFLICT (symbol_id, ts_utc) DO NOTHING
                        """
                    ),
                    {
                        "ts_utc": ctx.source_ts_utc.astimezone(timezone.utc),
                        "symbol_id": ctx.symbol,
                        "ltp": ctx.ltp,
                        "vwap": ctx.vwap,
                        "poc": ctx.poc,
                        "val": ctx.val,
                        "vah": ctx.vah,
                        "buy_pct": ctx.buy_pct,
                        "sell_pct": ctx.sell_pct,
                        "book_buy_pct": ctx.book_buy_pct,
                        "cvd": ctx.cvd.value if ctx.cvd else None,
                        "imb": ctx.imb,
                        "rupee_flow_cr": ctx.rupee_flow_cr,
                        "aggressor_buy_vol": (
                            ctx.aggressor.buy_vol
                            if (ctx.aggressor and ctx.aggressor.reliable)
                            else None
                        ),
                        "aggressor_sell_vol": (
                            ctx.aggressor.sell_vol
                            if (ctx.aggressor and ctx.aggressor.reliable)
                            else None
                        ),
                        "agree": ctx.agree,
                        "total_checks": ctx.total_checks,
                        "strength_score": ctx.strength_score,
                        "dominance_side": dominance,
                        "feed_tier": feed_tier,
                        "provenance": ctx.provenance,
                    },
                )
            return True
        except Exception as exc:
            logger.warning("Failed to persist flow snapshot for %s: %s", ctx.symbol, type(exc).__name__)
            return False

    def _persist_capabilities(self, ctx: NormalizedFlowContext) -> bool:
        if self._engine is None or not ctx.capabilities:
            return False
        try:
            with self._engine.begin() as conn:
                exists = conn.execute(
                    text("SELECT 1 FROM instruments WHERE symbol_id = :sym"),
                    {"sym": ctx.symbol},
                ).fetchone()
                if exists is None:
                    # Do not insert unknown symbols outside NSE universe
                    return False

                now_utc = datetime.now(timezone.utc)
                params = [
                    {
                        "symbol_id": ctx.symbol,
                        "capability": cap.capability,
                        "source_name": cap.source_name,
                        "available": cap.available,
                        "freshness_status": cap.freshness_status,
                        "source_ts_utc": cap.source_ts_utc,
                        "receive_ts_utc": cap.receive_ts_utc,
                        "details": json.dumps({"notes": ctx.data_quality_notes}),
                        "updated_at_utc": now_utc,
                    }
                    for cap in ctx.capabilities
                ]
                conn.execute(
                    text(
                        """
                        INSERT INTO source_capabilities (
                            symbol_id, capability, source_name, available, freshness_status,
                            source_ts_utc, receive_ts_utc, details, updated_at_utc
                        )
                        VALUES (
                            :symbol_id, :capability, :source_name, :available, :freshness_status,
                            :source_ts_utc, :receive_ts_utc, CAST(:details AS jsonb), :updated_at_utc
                        )
                        ON CONFLICT (symbol_id, capability, source_name) DO UPDATE SET
                            available = EXCLUDED.available,
                            freshness_status = EXCLUDED.freshness_status,
                            source_ts_utc = EXCLUDED.source_ts_utc,
                            receive_ts_utc = EXCLUDED.receive_ts_utc,
                            details = EXCLUDED.details,
                            updated_at_utc = EXCLUDED.updated_at_utc
                        """
                    ),
                    params,
                )
            return True
        except Exception as exc:
            logger.warning("Failed to persist capabilities for %s: %s", ctx.symbol, type(exc).__name__)
            return False

    def get_latest_snapshot(self, symbol: str) -> dict[str, Any] | None:
        if self._engine is None:
            return None
        canon = self.data_adapter.mapper.to_canonical(symbol)
        try:
            with self._engine.connect() as conn:
                row = conn.execute(
                    text(
                        """
                        SELECT ts_utc, symbol_id, ltp, vwap, poc, buy_pct, sell_pct, cvd, imb,
                               strength_score, dominance_side, feed_tier, provenance
                        FROM intraday_flow_snapshots
                        WHERE symbol_id = :sym
                        ORDER BY ts_utc DESC
                        LIMIT 1
                        """
                    ),
                    {"sym": canon},
                ).mappings().fetchone()
                return dict(row) if row else None
        except Exception:
            return None

    def get_source_availability(self, symbol: str) -> list[dict[str, Any]]:
        if self._engine is None:
            return []
        canon = self.data_adapter.mapper.to_canonical(symbol)
        try:
            with self._engine.connect() as conn:
                rows = conn.execute(
                    text(
                        """
                        SELECT capability, source_name, available, freshness_status, source_ts_utc, receive_ts_utc
                        FROM source_capabilities
                        WHERE symbol_id = :sym
                        ORDER BY capability
                        """
                    ),
                    {"sym": canon},
                ).mappings().fetchall()
                return [dict(r) for r in rows]
        except Exception:
            return []

    def get_primary_feed_tier(self, symbol: str) -> str:
        if self._engine is None:
            return "UNAVAILABLE"
        canon = self.data_adapter.mapper.to_canonical(symbol)
        try:
            with self._engine.connect() as conn:
                row = conn.execute(
                    text("SELECT feed_tier FROM nse_universe_registry WHERE symbol_id = :sym"),
                    {"sym": canon},
                ).fetchone()
                return str(row[0]) if row else "UNAVAILABLE"
        except Exception:
            return "UNAVAILABLE"

    def query_flow_history(
        self,
        symbol: str,
        start_utc: datetime | None = None,
        end_utc: datetime | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        if self._engine is None:
            return []
        canon = self.data_adapter.mapper.to_canonical(symbol)
        safe_limit = max(1, min(500, int(limit)))
        clauses = ["symbol_id = :sym"]
        params: dict[str, Any] = {"sym": canon, "lim": safe_limit}
        if start_utc is not None:
            clauses.append("ts_utc >= :start_utc")
            params["start_utc"] = start_utc.astimezone(timezone.utc)
        if end_utc is not None:
            clauses.append("ts_utc <= :end_utc")
            params["end_utc"] = end_utc.astimezone(timezone.utc)
        where_sql = " AND ".join(clauses)
        try:
            with self._engine.connect() as conn:
                rows = conn.execute(
                    text(
                        f"""
                        SELECT ts_utc, symbol_id, ltp, vwap, poc, val, vah,
                               buy_pct, sell_pct, book_buy_pct, cvd, imb, rupee_flow_cr,
                               aggressor_buy_vol, aggressor_sell_vol, agree, total_checks,
                               strength_score, dominance_side, feed_tier, provenance
                        FROM intraday_flow_snapshots
                        WHERE {where_sql}
                        ORDER BY ts_utc DESC
                        LIMIT :lim
                        """
                    ),
                    params,
                ).mappings().fetchall()
                out: list[dict[str, Any]] = []
                for r in rows:
                    item = dict(r)
                    if isinstance(item.get("ts_utc"), datetime):
                        item["ts_utc"] = item["ts_utc"].isoformat()
                    out.append(item)
                return out
        except Exception:
            return []

    def query_universe_page(
        self,
        q: str | None = None,
        feed_tier: str | None = None,
        dominance_side: str | None = None,
        page: int = 1,
        page_size: int = 50,
    ) -> dict[str, Any]:
        if self._engine is None:
            return {"total": 0, "page": page, "page_size": page_size, "tier_counts": {}, "dominance_counts": {}, "items": []}
        safe_page = max(1, int(page))
        safe_size = max(1, min(100, int(page_size)))
        offset = (safe_page - 1) * safe_size

        where_parts = ["u.is_active = TRUE"]
        params: dict[str, Any] = {"lim": safe_size, "off": offset}
        if q and q.strip():
            where_parts.append("u.symbol_id ILIKE :q_pat")
            params["q_pat"] = f"%{q.strip().upper()}%"
        if feed_tier and feed_tier.strip().upper() != "ALL":
            where_parts.append("u.feed_tier = :ft")
            params["ft"] = feed_tier.strip().upper()
        if dominance_side and dominance_side.strip().upper() != "ALL":
            ds = dominance_side.strip().upper()
            if ds == "UNAVAILABLE":
                where_parts.append("COALESCE(f.dominance_side, 'UNAVAILABLE') = 'UNAVAILABLE'")
            else:
                where_parts.append("f.dominance_side = :ds")
                params["ds"] = ds
        where_sql = " AND ".join(where_parts)

        cte_sql = """
            WITH latest_flow AS (
                SELECT DISTINCT ON (symbol_id)
                    symbol_id, ts_utc, ltp, vwap, buy_pct, cvd, imb, strength_score, dominance_side
                FROM intraday_flow_snapshots
                ORDER BY symbol_id, ts_utc DESC
            )
        """
        try:
            with self._engine.connect() as conn:
                total = conn.execute(
                    text(
                        f"{cte_sql} SELECT COUNT(*) FROM nse_universe_registry u LEFT JOIN latest_flow f ON f.symbol_id = u.symbol_id WHERE {where_sql}"
                    ),
                    params,
                ).scalar() or 0
                rows = conn.execute(
                    text(
                        f"""
                        {cte_sql}
                        SELECT u.symbol_id, u.instrument_key, u.is_fo, u.feed_tier, u.freshness_status,
                               u.last_receive_ts_utc, f.ts_utc AS flow_ts_utc, f.ltp, f.vwap,
                               f.buy_pct, f.cvd, f.imb, f.strength_score,
                               COALESCE(f.dominance_side, 'UNAVAILABLE') AS dominance_side
                        FROM nse_universe_registry u
                        LEFT JOIN latest_flow f ON f.symbol_id = u.symbol_id
                        WHERE {where_sql}
                        ORDER BY u.is_fo DESC, u.symbol_id ASC
                        LIMIT :lim OFFSET :off
                        """
                    ),
                    params,
                ).mappings().fetchall()
                tier_rows = conn.execute(
                    text("SELECT feed_tier, COUNT(*) AS cnt FROM nse_universe_registry WHERE is_active = TRUE GROUP BY feed_tier")
                ).fetchall()
                dom_rows = conn.execute(
                    text(
                        f"{cte_sql} SELECT COALESCE(f.dominance_side, 'UNAVAILABLE') AS side, COUNT(*) AS cnt FROM nse_universe_registry u LEFT JOIN latest_flow f ON f.symbol_id = u.symbol_id WHERE u.is_active = TRUE GROUP BY side"
                    )
                ).fetchall()
            items = []
            for r in rows:
                d = dict(r)
                for k in ("last_receive_ts_utc", "flow_ts_utc"):
                    if isinstance(d.get(k), datetime):
                        d[k] = d[k].isoformat()
                items.append(d)
            return {
                "total": int(total),
                "page": safe_page,
                "page_size": safe_size,
                "tier_counts": {str(r[0]): int(r[1]) for r in tier_rows},
                "dominance_counts": {str(r[0]): int(r[1]) for r in dom_rows},
                "items": items,
            }
        except Exception:
            return {"total": 0, "page": safe_page, "page_size": safe_size, "tier_counts": {}, "dominance_counts": {}, "items": []}
