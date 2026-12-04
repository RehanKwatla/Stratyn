"""Mutually exclusive Feed-Tier Allocation Engine respecting Upstox 500-key WS limit."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from sqlalchemy import text
from sqlalchemy.engine import Engine

from intelligence_service.flow_engine.universe_manager import InstrumentRecord

MAX_WS_INSTRUMENT_KEYS = 500


@dataclass
class FeedTierAllocationReport:
    ws_full_live: list[str]
    tredye_fo: list[str]
    rest_poll_rotated: list[str]
    unavailable: list[str]
    assignments: dict[str, str]


class FeedTierAllocator:
    """Assigns exactly one feed tier per instrument (WS_FULL_LIVE <= 500 keys)."""

    def __init__(self, ws_cap: int = MAX_WS_INSTRUMENT_KEYS) -> None:
        if ws_cap < 0 or ws_cap > MAX_WS_INSTRUMENT_KEYS:
            raise ValueError(f"ws_cap must be in [0, {MAX_WS_INSTRUMENT_KEYS}], got {ws_cap}")
        self.ws_cap = ws_cap

    def allocate(
        self,
        records: list[InstrumentRecord],
        fo_symbols: set[str] | None = None,
        watchlist: set[str] | None = None,
        validated_activity_rank: dict[str, float] | None = None,
        ws_enabled: bool = True,
        tredye_fo_enabled: bool = True,
    ) -> FeedTierAllocationReport:
        fo_set = {s.strip().upper() for s in (fo_symbols or set())}
        watch_set = {s.strip().upper() for s in (watchlist or set())}
        act = validated_activity_rank or {}

        def _priority_key(r: InstrumentRecord) -> tuple[int, int, float, str]:
            is_fo = 1 if (r.is_fo or r.symbol_id in fo_set) else 0
            in_watch = 1 if r.symbol_id in watch_set else 0
            # Never invent activity scores when none exist
            activity = float(act[r.symbol_id]) if r.symbol_id in act else 0.0
            return (-is_fo, -in_watch, -activity, r.symbol_id)

        ordered = sorted(records, key=_priority_key)
        assignments: dict[str, str] = {}
        ws_full_live: list[str] = []
        tredye_fo: list[str] = []
        rest_poll_rotated: list[str] = []
        unavailable: list[str] = []
        ws_keys_seen: set[str] = set()

        for r in ordered:
            if not r.rest_supported:
                assignments[r.symbol_id] = "UNAVAILABLE"
                unavailable.append(r.symbol_id)
                continue

            if (
                ws_enabled
                and len(ws_keys_seen) < self.ws_cap
                and r.instrument_key not in ws_keys_seen
            ):
                ws_keys_seen.add(r.instrument_key)
                assignments[r.symbol_id] = "WS_FULL_LIVE"
                ws_full_live.append(r.symbol_id)
                continue

            if tredye_fo_enabled and (r.is_fo or r.symbol_id in fo_set):
                assignments[r.symbol_id] = "TREDYE_FO"
                tredye_fo.append(r.symbol_id)
                continue

            assignments[r.symbol_id] = "REST_POLL_ROTATED"
            rest_poll_rotated.append(r.symbol_id)

        assert len(ws_keys_seen) <= MAX_WS_INSTRUMENT_KEYS
        return FeedTierAllocationReport(
            ws_full_live=ws_full_live,
            tredye_fo=tredye_fo,
            rest_poll_rotated=rest_poll_rotated,
            unavailable=unavailable,
            assignments=assignments,
        )

    def persist_allocations(self, engine: Engine, report: FeedTierAllocationReport) -> int:
        now_utc = datetime.now(timezone.utc)
        params = [
            {"symbol_id": sym, "feed_tier": tier, "now_utc": now_utc}
            for sym, tier in report.assignments.items()
        ]
        if not params:
            return 0
        with engine.begin() as conn:
            conn.execute(
                text(
                    """
                    UPDATE nse_universe_registry
                    SET feed_tier = :feed_tier, updated_at_utc = :now_utc
                    WHERE symbol_id = :symbol_id
                    """
                ),
                params,
            )
        return len(params)
