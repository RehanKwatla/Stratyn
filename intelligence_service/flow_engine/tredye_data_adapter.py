"""TredyeDataAdapter: HTTP client & schema validator for Tredye Noti sidecar (127.0.0.1:4600)."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import httpx

from integration.market_data import CanonicalSymbolMapper, normalize_ist_to_utc

logger = logging.getLogger(__name__)


def _parse_ts(raw: Any) -> datetime | None:
    if raw is None or raw == "":
        return None
    try:
        if isinstance(raw, (int, float)):
            # Tredye uses epoch seconds (orderflowMeta.asof) or epoch ms (lastPollAt)
            sec = float(raw) / 1000.0 if float(raw) > 1e11 else float(raw)
            return datetime.fromtimestamp(sec, tz=timezone.utc)
        return normalize_ist_to_utc(raw, assume_ist_if_naive=True)
    except Exception:
        return None


@dataclass
class TredyeFetchResult:
    status: str  # "OK" | "UNAVAILABLE" | "ERROR"
    endpoint: str
    data: dict[str, Any] | None
    source_ts_utc: datetime | None
    receive_ts_utc: datetime
    provenance: str
    errors: list[str] = field(default_factory=list)


class TredyeDataAdapter:
    """Connects to Tredye Noti sidecar HTTP API with timeout, validation, and short-lived cache."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:4600",
        timeout_sec: float = 2.0,
        cache_ttl_sec: float = 1.0,
        transport: httpx.BaseTransport | None = None,
        mapper: CanonicalSymbolMapper | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = float(timeout_sec)
        self.cache_ttl_sec = float(cache_ttl_sec)
        self._transport = transport
        self.mapper = mapper or CanonicalSymbolMapper()
        self._cache: dict[str, tuple[float, TredyeFetchResult]] = {}

    def _get_json(self, path: str, params: dict[str, Any] | None = None) -> TredyeFetchResult:
        cache_key = f"{path}?{sorted((params or {}).items())}"
        now_mono = time.monotonic()
        cached = self._cache.get(cache_key)
        if cached and (now_mono - cached[0]) < self.cache_ttl_sec:
            return cached[1]

        receive_ts = datetime.now(timezone.utc)
        url = f"{self.base_url}{path}"
        try:
            with httpx.Client(timeout=self.timeout_sec, transport=self._transport) as client:
                resp = client.get(url, params=params)
        except httpx.TimeoutException:
            return TredyeFetchResult(
                status="UNAVAILABLE",
                endpoint=path,
                data=None,
                source_ts_utc=None,
                receive_ts_utc=receive_ts,
                provenance=f"tredye_noti:{path}",
                errors=["TIMEOUT"],
            )
        except Exception as exc:
            return TredyeFetchResult(
                status="UNAVAILABLE",
                endpoint=path,
                data=None,
                source_ts_utc=None,
                receive_ts_utc=receive_ts,
                provenance=f"tredye_noti:{path}",
                errors=[f"CONNECTION_ERROR:{type(exc).__name__}"],
            )

        if resp.status_code >= 500:
            return TredyeFetchResult(
                status="ERROR",
                endpoint=path,
                data=None,
                source_ts_utc=None,
                receive_ts_utc=receive_ts,
                provenance=f"tredye_noti:{path}",
                errors=[f"HTTP_{resp.status_code}"],
            )
        if resp.status_code == 404:
            return TredyeFetchResult(
                status="UNAVAILABLE",
                endpoint=path,
                data=None,
                source_ts_utc=None,
                receive_ts_utc=receive_ts,
                provenance=f"tredye_noti:{path}",
                errors=["NOT_FOUND"],
            )
        if resp.status_code >= 400:
            return TredyeFetchResult(
                status="ERROR",
                endpoint=path,
                data=None,
                source_ts_utc=None,
                receive_ts_utc=receive_ts,
                provenance=f"tredye_noti:{path}",
                errors=[f"HTTP_{resp.status_code}"],
            )

        try:
            payload = resp.json()
        except Exception:
            return TredyeFetchResult(
                status="ERROR",
                endpoint=path,
                data=None,
                source_ts_utc=None,
                receive_ts_utc=receive_ts,
                provenance=f"tredye_noti:{path}",
                errors=["MALFORMED_JSON"],
            )

        if not isinstance(payload, dict):
            return TredyeFetchResult(
                status="ERROR",
                endpoint=path,
                data=None,
                source_ts_utc=None,
                receive_ts_utc=receive_ts,
                provenance=f"tredye_noti:{path}",
                errors=["INVALID_PAYLOAD_TYPE"],
            )

        src_ts = (
            _parse_ts(payload.get("lastPollAt"))
            or _parse_ts((payload.get("orderflowMeta") or {}).get("asof"))
            or _parse_ts((payload.get("meta") or {}).get("asof"))
            or _parse_ts(payload.get("generatedAt"))
        )
        res = TredyeFetchResult(
            status="OK",
            endpoint=path,
            data=payload,
            source_ts_utc=src_ts,
            receive_ts_utc=receive_ts,
            provenance=f"tredye_noti:{path}",
        )
        self._cache[cache_key] = (now_mono, res)
        return res

    def fetch_state(self) -> TredyeFetchResult:
        res = self._get_json("/api/state")
        if res.status == "OK" and res.data is not None:
            if not isinstance(res.data.get("universe"), list):
                return TredyeFetchResult(
                    status="ERROR",
                    endpoint="/api/state",
                    data=None,
                    source_ts_utc=res.source_ts_utc,
                    receive_ts_utc=res.receive_ts_utc,
                    provenance=res.provenance,
                    errors=["MISSING_UNIVERSE_LIST"],
                )
        return res

    def fetch_stock_detail(self, symbol: str) -> TredyeFetchResult:
        canon = self.mapper.to_canonical(symbol)
        res = self._get_json(f"/api/stock/{canon}")
        if res.status == "OK" and res.data is not None:
            if not isinstance(res.data.get("stock"), dict):
                return TredyeFetchResult(
                    status="ERROR",
                    endpoint=f"/api/stock/{canon}",
                    data=None,
                    source_ts_utc=res.source_ts_utc,
                    receive_ts_utc=res.receive_ts_utc,
                    provenance=res.provenance,
                    errors=["MISSING_STOCK_OBJECT"],
                )
        return res

    def fetch_ob_snapshot(
        self, sector: str = "ALL", side: str = "ALL", sort: str = "MAX_GAINS"
    ) -> TredyeFetchResult:
        return self._get_json(
            "/api/ob/live/snapshot",
            params={"sector": sector, "side": side, "sort": sort},
        )

    def fetch_edge_report(self, days: int | None = None) -> TredyeFetchResult:
        params = {"days": days} if days is not None else None
        return self._get_json("/api/edge-report", params=params)
