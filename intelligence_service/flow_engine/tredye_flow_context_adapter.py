"""TredyeFlowContextAdapter: Normalizes raw Tredye payloads into None-preserving flow context."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from integration.market_data import CanonicalSymbolMapper

MIN_AGGRESSOR_SAMPLES = 20


def _opt_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _opt_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class CVDMetric:
    value: float | None
    source_ts_utc: datetime | None
    symbol: str
    provenance: str
    available: bool


@dataclass(frozen=True)
class AggressorIntelligence:
    buy_vol: float | None
    sell_vol: float | None
    delta: float | None
    buy_pct: float | None
    samples: int
    min_samples_required: int
    reliable: bool
    status: str  # "AVAILABLE" | "INSUFFICIENT_SAMPLES" | "UNAVAILABLE"
    provenance: str


@dataclass(frozen=True)
class CapabilityStatus:
    capability: str
    source_name: str
    available: bool
    freshness_status: str  # "LIVE" | "DELAYED" | "STALE" | "UNAVAILABLE"
    source_ts_utc: datetime | None
    receive_ts_utc: datetime


@dataclass
class NormalizedFlowContext:
    symbol: str
    source_ts_utc: datetime | None
    receive_ts_utc: datetime
    source_name: str
    freshness_status: str
    provenance: str

    ltp: float | None = None
    vwap: float | None = None
    poc: float | None = None
    val: float | None = None
    vah: float | None = None

    buy_pct: float | None = None
    sell_pct: float | None = None
    book_buy_pct: float | None = None
    imb: float | None = None
    rupee_flow_cr: float | None = None
    strength_score: float | None = None
    agree: int | None = None
    total_checks: int | None = None
    tredye_side: str | None = None

    cvd: CVDMetric | None = None
    aggressor: AggressorIntelligence | None = None
    primary_ob: dict[str, Any] | None = None
    capabilities: list[CapabilityStatus] = field(default_factory=list)
    data_quality_notes: list[str] = field(default_factory=list)


class TredyeFlowContextAdapter:
    """Converts raw Tredye stock/universe items into standardized NormalizedFlowContext."""

    def __init__(
        self,
        mapper: CanonicalSymbolMapper | None = None,
        stale_after_sec: float = 300.0,
        delayed_after_sec: float = 90.0,
    ) -> None:
        self.mapper = mapper or CanonicalSymbolMapper()
        self.stale_after_sec = float(stale_after_sec)
        self.delayed_after_sec = float(delayed_after_sec)

    def _compute_freshness(
        self, source_ts_utc: datetime | None, receive_ts_utc: datetime
    ) -> str:
        if source_ts_utc is None:
            return "UNAVAILABLE"
        age = (receive_ts_utc - source_ts_utc).total_seconds()
        if age < 0:
            return "UNAVAILABLE"
        if age > self.stale_after_sec:
            return "STALE"
        if age > self.delayed_after_sec:
            return "DELAYED"
        return "LIVE"

    def normalize(
        self,
        raw_item: dict[str, Any],
        source_ts_utc: datetime | None,
        receive_ts_utc: datetime | None = None,
        source_name: str = "tredye_noti",
        provenance: str = "tredye_noti:/api/state",
        aggressor_raw: dict[str, Any] | None = None,
    ) -> NormalizedFlowContext:
        rec_ts = receive_ts_utc or datetime.now(timezone.utc)
        sym = self.mapper.to_canonical(str(raw_item.get("symbol", "")))
        freshness = self._compute_freshness(source_ts_utc, rec_ts)

        ltp = _opt_float(raw_item.get("ltp"))
        vwap = _opt_float(raw_item.get("vwap"))
        poc = _opt_float(raw_item.get("poc"))
        val = _opt_float(raw_item.get("val"))
        vah = _opt_float(raw_item.get("vah"))

        buy_pct = _opt_float(raw_item.get("buyPct") if "buyPct" in raw_item else raw_item.get("buy_pct"))
        sell_pct = round(100.0 - buy_pct, 4) if buy_pct is not None and 0.0 <= buy_pct <= 100.0 else None
        book_buy_pct = _opt_float(
            raw_item.get("bookBuyPct") if "bookBuyPct" in raw_item else raw_item.get("book_buy_pct")
        )
        imb = _opt_float(raw_item.get("imb"))
        rupee_flow_cr = _opt_float(raw_item.get("rupeeFlowCr"))
        strength_score = _opt_float(raw_item.get("strengthScore"))
        agree = _opt_int(raw_item.get("agree"))
        total_checks = _opt_int(raw_item.get("totalChecks"))
        tredye_side = str(raw_item["side"]).upper() if raw_item.get("side") else None

        cvd_val = _opt_float(raw_item.get("cvd"))
        cvd_metric = CVDMetric(
            value=cvd_val,
            source_ts_utc=source_ts_utc,
            symbol=sym,
            provenance=provenance,
            available=(cvd_val is not None and freshness in ("LIVE", "DELAYED")),
        )

        # Aggressor intelligence: enforce AggressorTracker minSamples = 20
        agg_src = aggressor_raw or raw_item.get("aggressor") or {}
        agg_samples = _opt_int(agg_src.get("samples")) or 0
        agg_buy_vol = _opt_float(agg_src.get("buyVol"))
        agg_sell_vol = _opt_float(agg_src.get("sellVol"))
        agg_delta = _opt_float(agg_src.get("delta"))
        agg_buy_pct = _opt_float(agg_src.get("buyPct"))
        if agg_samples == 0 and agg_buy_vol is None and agg_sell_vol is None:
            agg_status = "UNAVAILABLE"
            agg_reliable = False
        elif agg_samples < MIN_AGGRESSOR_SAMPLES:
            agg_status = "INSUFFICIENT_SAMPLES"
            agg_reliable = False
        else:
            agg_status = "AVAILABLE" if agg_buy_pct is not None else "UNAVAILABLE"
            agg_reliable = agg_buy_pct is not None

        aggressor = AggressorIntelligence(
            buy_vol=agg_buy_vol,
            sell_vol=agg_sell_vol,
            delta=agg_delta,
            buy_pct=agg_buy_pct,
            samples=agg_samples,
            min_samples_required=MIN_AGGRESSOR_SAMPLES,
            reliable=agg_reliable,
            status=agg_status,
            provenance=f"{source_name}:aggressor_tracker",
        )

        primary_ob = raw_item.get("primaryOB") if isinstance(raw_item.get("primaryOB"), dict) else None
        notes: list[str] = []
        if freshness in ("STALE", "UNAVAILABLE"):
            notes.append(f"FEED_{freshness}")
        if buy_pct is None:
            notes.append("MISSING_BUY_PCT")
        if cvd_val is None:
            notes.append("MISSING_CVD")
        if agg_status != "AVAILABLE":
            notes.append(f"AGGRESSOR_{agg_status}")

        has_flow = any(v is not None for v in (buy_pct, cvd_val, imb)) and freshness in ("LIVE", "DELAYED")
        capabilities = [
            CapabilityStatus("PRICE", source_name, ltp is not None and freshness in ("LIVE", "DELAYED"), freshness, source_ts_utc, rec_ts),
            CapabilityStatus("ORDER_FLOW", source_name, has_flow, freshness, source_ts_utc, rec_ts),
            CapabilityStatus("CVD", source_name, cvd_metric.available, freshness, source_ts_utc, rec_ts),
            CapabilityStatus("AGGRESSOR", source_name, aggressor.reliable, freshness if aggressor.reliable else "UNAVAILABLE", source_ts_utc, rec_ts),
            CapabilityStatus("ORDER_BLOCKS", source_name, primary_ob is not None, freshness if primary_ob is not None else "UNAVAILABLE", source_ts_utc, rec_ts),
        ]

        return NormalizedFlowContext(
            symbol=sym,
            source_ts_utc=source_ts_utc,
            receive_ts_utc=rec_ts,
            source_name=source_name,
            freshness_status=freshness,
            provenance=provenance,
            ltp=ltp,
            vwap=vwap,
            poc=poc,
            val=val,
            vah=vah,
            buy_pct=buy_pct,
            sell_pct=sell_pct,
            book_buy_pct=book_buy_pct,
            imb=imb,
            rupee_flow_cr=rupee_flow_cr,
            strength_score=strength_score,
            agree=agree,
            total_checks=total_checks,
            tredye_side=tredye_side,
            cvd=cvd_metric,
            aggressor=aggressor,
            primary_ob=primary_ob,
            capabilities=capabilities,
            data_quality_notes=notes,
        )
