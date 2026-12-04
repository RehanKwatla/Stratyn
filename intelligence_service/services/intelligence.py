"""Thin intelligence engine wrapper around Phase G adapters and ExpertRegistry."""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

import httpx
import pandas as pd

from integration.candidate_contract import CandidateSignal
from integration.market_data import (
    CanonicalSymbolMapper,
    DataFeedResult,
    MarketLabLiveQuoteProvider,
    ParquetHistoricalProvider,
    normalize_ist_to_utc,
)
from integration.market_lab_adapters import (
    ResearchContextAdapter,
    SectorMapAdapter,
    SmartMoneyContextAdapter,
    SwingCandidateAdapter,
)
from integration.stratyn_adapters import (
    MLCandidateAdapter,
    QuantCandidateAdapter,
    RiskAssessment,
    RiskIntelligenceAdapter,
)
from intelligence_service.config import IntelConfig
from meta_rl.experts.adapter_registry import ExpertRegistry

logger = logging.getLogger(__name__)


class IntelligenceEngine:
    """Connects existing Quant, ML V2, SP-05, and Market Lab adapters without modifying them."""

    def __init__(
        self,
        config: IntelConfig,
        registry: ExpertRegistry | None = None,
        historical_provider: ParquetHistoricalProvider | None = None,
        swing_adapter: SwingCandidateAdapter | None = None,
        sector_adapter: SectorMapAdapter | None = None,
        smart_money_adapter: SmartMoneyContextAdapter | None = None,
        research_adapter: ResearchContextAdapter | None = None,
    ) -> None:
        self.config = config
        self.mapper = CanonicalSymbolMapper()
        self.registry = registry or ExpertRegistry()
        self.quant_adapter = QuantCandidateAdapter(self.registry)
        self.ml_adapter = MLCandidateAdapter(self.registry)
        self.risk_adapter = RiskIntelligenceAdapter(self.registry)

        self.historical_provider = historical_provider or ParquetHistoricalProvider(
            stock_parquet=config.stock_parquet,
            bench_parquet=config.bench_parquet,
            mapper=self.mapper,
        )
        self.swing_adapter = swing_adapter or SwingCandidateAdapter()
        self.sector_adapter = sector_adapter or SectorMapAdapter()
        self.smart_money_adapter = smart_money_adapter or SmartMoneyContextAdapter()
        self.research_adapter = research_adapter or ResearchContextAdapter(
            fetcher=self._fetch_market_lab_research
        )
        self.live_quote_provider = MarketLabLiveQuoteProvider(
            fetcher=self._fetch_market_lab_quote,
            mapper=self.mapper,
        )

    def check_market_lab_health(self) -> str:
        try:
            with httpx.Client(timeout=1.5) as client:
                resp = client.get(f"{self.config.market_lab_url.rstrip('/')}/api/sm/live")
            return "healthy" if resp.status_code < 500 else "degraded"
        except Exception:
            return "unavailable"

    def _fetch_market_lab_quote(self, symbol: str) -> dict[str, Any]:
        with httpx.Client(timeout=2.0) as client:
            resp = client.get(
                f"{self.config.market_lab_url.rstrip('/')}/api/sm/quote",
                params={"symbol": symbol},
            )
            resp.raise_for_status()
            return resp.json()

    def _fetch_market_lab_research(self, symbol: str) -> dict[str, Any]:
        with httpx.Client(timeout=2.0) as client:
            resp = client.get(
                f"{self.config.market_lab_url.rstrip('/')}/api/research",
                params={"symbol": symbol},
            )
            resp.raise_for_status()
            return resp.json()

    def get_symbol_and_bench_frames(
        self, symbol: str
    ) -> tuple[str, DataFeedResult, DataFeedResult]:
        canon = self.mapper.to_canonical(symbol)
        sym_res = self.historical_provider.get_ohlcv(canon)
        bench_res = self.historical_provider.get_index_ohlcv("^NSEI")
        return canon, sym_res, bench_res

    def generate_candidates(
        self,
        symbol: str,
        include_market_lab: bool = False,
    ) -> tuple[str, datetime, list[CandidateSignal], pd.DataFrame | None]:
        canon, sym_res, bench_res = self.get_symbol_and_bench_frames(symbol)
        if sym_res.status != "OK" or not isinstance(sym_res.data, pd.DataFrame):
            now_utc = datetime.now(timezone.utc)
            return canon, now_utc, [], None

        sym_df = sym_res.data
        bench_df = (
            bench_res.data
            if bench_res.status == "OK" and isinstance(bench_res.data, pd.DataFrame)
            else pd.DataFrame()
        )
        data_ts = sym_res.exchange_event_time or normalize_ist_to_utc(sym_df["date"].iloc[-1])

        candidates: list[CandidateSignal] = []
        candidates.extend(self.quant_adapter.generate(canon, sym_df, bench_df, data_ts))
        candidates.extend(self.ml_adapter.generate(canon, sym_df, bench_df, data_ts))
        if include_market_lab:
            candidates.extend(self.swing_adapter.generate(canon, sym_df, bench_df))
        return canon, data_ts, candidates, sym_df

    def assess_risk(self, symbol: str) -> RiskAssessment:
        canon, sym_res, bench_res = self.get_symbol_and_bench_frames(symbol)
        if sym_res.status != "OK" or not isinstance(sym_res.data, pd.DataFrame):
            return RiskAssessment(
                symbol=canon,
                data_timestamp=datetime.now(timezone.utc),
                model_version="unavailable",
                validity=False,
                volatility_forecast=None,
                high_vol_prob=None,
                tail_loss_prob=None,
                trade_suitability=None,
                uncertainty=None,
                risk_classification="UNAVAILABLE",
            )
        sym_df = sym_res.data
        bench_df = (
            bench_res.data
            if bench_res.status == "OK" and isinstance(bench_res.data, pd.DataFrame)
            else pd.DataFrame()
        )
        data_ts = sym_res.exchange_event_time or normalize_ist_to_utc(sym_df["date"].iloc[-1])
        return self.risk_adapter.assess(canon, sym_df, bench_df, data_ts)

    def get_market_context(
        self,
        symbol: str,
        as_of: datetime | None = None,
    ) -> dict[str, Any]:
        canon, sym_res, _ = self.get_symbol_and_bench_frames(symbol)
        as_of_utc = normalize_ist_to_utc(as_of) if as_of is not None else datetime.now(timezone.utc)
        sector_map = self.sector_adapter.get_sector_map()
        sector = sector_map.get(canon)
        industry_factors = self.sector_adapter.get_industry_factors(sector) if sector else None
        research = self.research_adapter.get_context(canon)

        if sym_res.status != "OK" or not isinstance(sym_res.data, pd.DataFrame):
            return {
                "status": "STALE_OR_MISSING_DATA",
                "symbol": canon,
                "provider": sym_res.provider or "parquet_snapshot",
                "adjustment_basis": sym_res.adjustment_basis,
                "bars_count": 0,
                "latest_bar": None,
                "sector": sector,
                "industry_factors": industry_factors,
                "causal_swings_count": 0,
                "causal_swings": [],
                "research_context": research,
                "errors": sym_res.errors,
            }

        sym_df = sym_res.data
        swings_df = self.smart_money_adapter.get_causal_swings(sym_df, as_of=as_of_utc, n=3)
        last_row = sym_df.iloc[-1]
        latest_bar = {
            "date": normalize_ist_to_utc(last_row["date"]).isoformat(),
            "open": float(last_row["open"]),
            "high": float(last_row["high"]),
            "low": float(last_row["low"]),
            "close": float(last_row["close"]),
            "volume": float(last_row["volume"]),
        }
        swings_records = [
            {
                "time": str(r["time"]),
                "kind": str(r["kind"]),
                "price": float(r["price"]),
                "confirmed_at": normalize_ist_to_utc(r["confirmed_at"]).isoformat(),
                "label": str(r["label"]),
            }
            for _, r in swings_df.iterrows()
        ]
        return {
            "status": "OK",
            "symbol": canon,
            "provider": sym_res.provider,
            "adjustment_basis": sym_res.adjustment_basis,
            "bars_count": int(len(sym_df)),
            "latest_bar": latest_bar,
            "sector": sector,
            "industry_factors": industry_factors,
            "causal_swings_count": len(swings_records),
            "causal_swings": swings_records,
            "research_context": research,
            "errors": [],
        }
