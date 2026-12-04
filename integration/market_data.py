"""G5 Market Data Integration: Ports, Symbol/Timestamp Normalization, Storage Boundaries & Fail-Closed Validation."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

IST = ZoneInfo("Asia/Kolkata")
UTC = timezone.utc


def normalize_ist_to_utc(ts: datetime | pd.Timestamp | str, assume_ist_if_naive: bool = True) -> datetime:
    """Normalize source timestamp (defaulting naive NSE timestamps to Asia/Kolkata) into UTC."""
    if isinstance(ts, str):
        dt = pd.Timestamp(ts).to_pydatetime()
    elif isinstance(ts, pd.Timestamp):
        dt = ts.to_pydatetime()
    elif isinstance(ts, datetime):
        dt = ts
    else:
        raise ValueError(f"Unsupported timestamp: {ts!r}")
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=IST if assume_ist_if_naive else UTC)
    return dt.astimezone(UTC)


class CanonicalSymbolMapper:
    """Maps provider-specific symbols (e.g. RELIANCE, RELIANCE.NS) to canonical STRATYN IDs."""

    def __init__(self, aliases: dict[str, str] | None = None) -> None:
        self._aliases: dict[str, str] = {k.upper(): v.upper() for k, v in (aliases or {}).items()}

    def to_canonical(self, provider_symbol: str) -> str:
        if not provider_symbol or not isinstance(provider_symbol, str):
            raise ValueError(f"Invalid provider symbol: {provider_symbol!r}")
        raw = provider_symbol.strip().upper()
        if raw in self._aliases:
            return self._aliases[raw]
        for suffix in (".NS", ".BO"):
            if raw.endswith(suffix) and len(raw) > len(suffix):
                return raw[: -len(suffix)]
        return raw

    def to_nse_yahoo(self, canonical_symbol: str) -> str:
        c = self.to_canonical(canonical_symbol)
        if c.startswith("^"):
            return c
        return f"{c}.NS"


@dataclass
class DataFeedResult:
    status: str  # "OK" | "STALE_OR_MISSING_DATA"
    symbol: str
    data: pd.DataFrame | dict[str, Any] | None = None
    provider: str = ""
    adjustment_basis: str = "adjusted"
    exchange_event_time: datetime | None = None
    provider_update_time: datetime | None = None
    receive_time: datetime | None = None
    errors: list[str] = field(default_factory=list)


def validate_ohlcv_frame(df: pd.DataFrame | None, symbol: str, adjustment_basis: str = "adjusted") -> DataFeedResult:
    """Fail-closed OHLCV validation: rejects missing columns, bad OHLC, non-pos prices, and duplicates."""
    now_utc = datetime.now(UTC)
    if df is None or len(df) == 0:
        return DataFeedResult("STALE_OR_MISSING_DATA", symbol, None, errors=["EMPTY_OR_MISSING_DATA"], receive_time=now_utc)

    req = {"date", "open", "high", "low", "close", "volume"}
    cols_lower = {c.lower(): c for c in df.columns}
    if not req.issubset(cols_lower.keys()):
        missing = sorted(req - set(cols_lower.keys()))
        return DataFeedResult("STALE_OR_MISSING_DATA", symbol, None, errors=[f"MISSING_COLUMNS:{missing}"], receive_time=now_utc)

    w = df.rename(columns={v: k for k, v in cols_lower.items()}).copy()
    w["date"] = pd.to_datetime(w["date"], errors="coerce")
    if w["date"].isna().any():
        return DataFeedResult("STALE_OR_MISSING_DATA", symbol, None, errors=["INVALID_TIMESTAMPS"], receive_time=now_utc)

    if w["date"].duplicated().any():
        return DataFeedResult("STALE_OR_MISSING_DATA", symbol, None, errors=["DUPLICATE_TIMESTAMPS"], receive_time=now_utc)

    for col in ("open", "high", "low", "close"):
        vals = w[col].to_numpy(dtype=float)
        if not np.all(np.isfinite(vals)) or np.any(vals <= 0.0):
            return DataFeedResult("STALE_OR_MISSING_DATA", symbol, None, errors=[f"INVALID_PRICE:{col}"], receive_time=now_utc)

    if (w["high"] < w["low"]).any() or (w["high"] < w["open"]).any() or (w["high"] < w["close"]).any() or (w["low"] > w["open"]).any() or (w["low"] > w["close"]).any():
        return DataFeedResult("STALE_OR_MISSING_DATA", symbol, None, errors=["INVALID_OHLC_RELATIONSHIP"], receive_time=now_utc)

    w = w.sort_values("date").reset_index(drop=True)
    last_dt = normalize_ist_to_utc(w["date"].iloc[-1])
    return DataFeedResult(
        status="OK",
        symbol=symbol,
        data=w,
        adjustment_basis=adjustment_basis,
        exchange_event_time=last_dt,
        provider_update_time=last_dt,
        receive_time=now_utc,
    )


class HistoricalMarketDataPort(Protocol):
    def get_ohlcv(self, symbol: str, start_date: str | None = None, end_date: str | None = None) -> DataFeedResult: ...
    def get_index_ohlcv(self, index_symbol: str = "^NSEI") -> DataFeedResult: ...


class LiveMarketDataPort(Protocol):
    def get_quote(self, symbol: str, max_age_seconds: float = 300.0) -> DataFeedResult: ...


class ResearchAndStrategyPort(Protocol):
    def get_swing_signals(self, symbol: str) -> dict[str, Any]: ...
    def get_sector_info(self, symbol: str) -> dict[str, Any]: ...


# Storage boundary protocols (TimescaleDB, PostgreSQL, Redis, Parquet)
class TimescaleStorePort(Protocol):
    def write_ohlcv(self, symbol: str, df: pd.DataFrame) -> int: ...


class PostgresLedgerPort(Protocol):
    def record_decision(self, payload: dict[str, Any]) -> None: ...


class RedisCachePort(Protocol):
    def set_quote(self, symbol: str, payload: dict[str, Any], ttl_seconds: int = 300) -> None: ...
    def get_quote(self, symbol: str) -> dict[str, Any] | None: ...


class ParquetSnapshotPort(Protocol):
    def load_snapshot(self, path: Path) -> pd.DataFrame: ...


class ParquetHistoricalProvider:
    """Offline-reproducible historical provider (works when Market Lab is offline)."""

    def __init__(self, stock_parquet: Path, bench_parquet: Path, mapper: CanonicalSymbolMapper | None = None) -> None:
        self.stock_parquet = Path(stock_parquet)
        self.bench_parquet = Path(bench_parquet)
        self.mapper = mapper or CanonicalSymbolMapper()
        self._stock_df: pd.DataFrame | None = None
        self._bench_df: pd.DataFrame | None = None

    def _ensure_loaded(self) -> None:
        if self._stock_df is None:
            self._stock_df = pd.read_parquet(self.stock_parquet)
        if self._bench_df is None:
            b = pd.read_parquet(self.bench_parquet)
            if "date" not in b.columns:
                b = b.reset_index()
            self._bench_df = b

    def get_ohlcv(self, symbol: str, start_date: str | None = None, end_date: str | None = None) -> DataFeedResult:
        self._ensure_loaded()
        assert self._stock_df is not None
        canon = self.mapper.to_canonical(symbol)
        sub = self._stock_df[self._stock_df["symbol"] == canon].copy()
        if start_date:
            sub = sub[pd.to_datetime(sub["date"]) >= pd.Timestamp(start_date)]
        if end_date:
            sub = sub[pd.to_datetime(sub["date"]) <= pd.Timestamp(end_date)]
        res = validate_ohlcv_frame(sub, canon, adjustment_basis="adjusted")
        res.provider = "parquet_snapshot"
        return res

    def get_index_ohlcv(self, index_symbol: str = "^NSEI") -> DataFeedResult:
        self._ensure_loaded()
        assert self._bench_df is not None
        res = validate_ohlcv_frame(self._bench_df.copy(), index_symbol, adjustment_basis="unadjusted_index")
        res.provider = "parquet_snapshot"
        return res


class MarketLabLiveQuoteProvider:
    """Live quote port wrapper with explicit staleness & fail-closed validation."""

    def __init__(self, fetcher: Any, mapper: CanonicalSymbolMapper | None = None) -> None:
        self._fetcher = fetcher
        self.mapper = mapper or CanonicalSymbolMapper()

    def get_quote(self, symbol: str, max_age_seconds: float = 300.0) -> DataFeedResult:
        now_utc = datetime.now(UTC)
        canon = self.mapper.to_canonical(symbol)
        try:
            raw = self._fetcher(canon)
        except Exception as exc:
            return DataFeedResult("STALE_OR_MISSING_DATA", canon, None, provider="market_lab", errors=[f"FETCH_ERROR:{exc}"], receive_time=now_utc)
        if not isinstance(raw, dict) or raw.get("price") is None or not math.isfinite(float(raw["price"])) or float(raw["price"]) <= 0.0:
            return DataFeedResult("STALE_OR_MISSING_DATA", canon, None, provider="market_lab", errors=["INVALID_QUOTE_PAYLOAD"], receive_time=now_utc)
        if raw.get("timestamp") is None:
            return DataFeedResult("STALE_OR_MISSING_DATA", canon, None, provider="market_lab", errors=["MISSING_SOURCE_TIMESTAMP"], receive_time=now_utc)
        ev_ts = normalize_ist_to_utc(raw["timestamp"])
        if (now_utc - ev_ts).total_seconds() > max_age_seconds:
            return DataFeedResult("STALE_OR_MISSING_DATA", canon, None, provider="market_lab", exchange_event_time=ev_ts, receive_time=now_utc, errors=["STALE_QUOTE"])
        return DataFeedResult(
            status="OK",
            symbol=canon,
            data={**raw, "canonical_symbol": canon, "price": float(raw["price"])},
            provider="market_lab",
            exchange_event_time=ev_ts,
            provider_update_time=ev_ts,
            receive_time=now_utc,
        )
