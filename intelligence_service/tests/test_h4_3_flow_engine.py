"""Phase H4.3 Test Suite: Tredye Adapters, MarketFlowIntelligenceEngine, Events & Persistence."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from integration.candidate_contract import CandidateSignal
from intelligence_service.clients.database import TimescaleStorageClient
from intelligence_service.clients.redis_client import RedisCacheClient
from intelligence_service.config import IntelConfig
from intelligence_service.flow_engine import (
    MIN_AGGRESSOR_SAMPLES,
    MarketFlowIntelligenceEngine,
    TredyeCandidateAdapter,
    TredyeDataAdapter,
    TredyeEventAdapter,
    TredyeFlowContextAdapter,
)
from intelligence_service.main import build_container, create_app

ROOT = Path(__file__).resolve().parents[2]


def _mock_transport(handler):
    return httpx.MockTransport(handler)


def _fresh_state_payload(stock_override: dict[str, Any] | None = None, asof_dt: datetime | None = None) -> dict[str, Any]:
    ts_dt = asof_dt or datetime.now(timezone.utc) - timedelta(seconds=10)
    stock = {
        "symbol": "reliance",
        "ltp": 1300.0,
        "vwap": 1290.0,
        "poc": 1292.0,
        "val": 1285.0,
        "vah": 1305.0,
        "buyPct": 68.5,
        "bookBuyPct": 61.0,
        "cvd": 125000.0,
        "imb": 22.4,
        "rupeeFlowCr": 16.25,
        "strengthScore": 78.0,
        "agree": 5,
        "totalChecks": 5,
        "side": "BULL",
        "primaryOB": {"status": "IN_ZONE", "invalidation": 1282.5, "top": 1302.0, "bot": 1294.0},
    }
    if stock_override:
        stock.update(stock_override)
    return {
        "sourceMode": "DEMO_REPLAY",
        "lastPollAt": int(ts_dt.timestamp() * 1000),
        "orderflowMeta": {"open": True, "asof": int(ts_dt.timestamp()), "totalStocks": 1},
        "universe": [stock],
    }


class TestH43AdaptersAndFailureHandling:
    def test_data_adapter_handles_offline_500_timeout_and_malformed_json(self):
        # Timeout
        def _timeout(_req):
            raise httpx.ReadTimeout("timed out")
        da_to = TredyeDataAdapter(transport=_mock_transport(_timeout), cache_ttl_sec=0.0)
        res_to = da_to.fetch_state()
        assert res_to.status == "UNAVAILABLE"
        assert "TIMEOUT" in res_to.errors

        # HTTP 500
        da_500 = TredyeDataAdapter(
            transport=_mock_transport(lambda _r: httpx.Response(500, text="err")),
            cache_ttl_sec=0.0,
        )
        res_500 = da_500.fetch_state()
        assert res_500.status == "ERROR"
        assert "HTTP_500" in res_500.errors

        # Malformed JSON
        da_bad = TredyeDataAdapter(
            transport=_mock_transport(lambda _r: httpx.Response(200, content=b"{not-json")),
            cache_ttl_sec=0.0,
        )
        res_bad = da_bad.fetch_state()
        assert res_bad.status == "ERROR"
        assert "MALFORMED_JSON" in res_bad.errors

    def test_flow_context_preserves_none_and_aggressor_min_samples(self):
        ctx_adapter = TredyeFlowContextAdapter()
        now_utc = datetime.now(timezone.utc)
        src_ts = now_utc - timedelta(seconds=15)

        # Missing metrics must stay None (never 0.0), and samples < 20 -> INSUFFICIENT_SAMPLES
        ctx = ctx_adapter.normalize(
            raw_item={"symbol": "tcs", "ltp": 4100.0},
            source_ts_utc=src_ts,
            receive_ts_utc=now_utc,
            aggressor_raw={"samples": 12, "buyVol": 500, "sellVol": 300, "buyPct": 62.5},
        )
        assert ctx.symbol == "TCS"
        assert ctx.buy_pct is None
        assert ctx.sell_pct is None
        assert ctx.vwap is None
        assert ctx.imb is None
        assert ctx.cvd is not None and ctx.cvd.value is None and ctx.cvd.available is False
        assert ctx.aggressor is not None
        assert ctx.aggressor.samples == 12
        assert ctx.aggressor.min_samples_required == MIN_AGGRESSOR_SAMPLES
        assert ctx.aggressor.reliable is False
        assert ctx.aggressor.status == "INSUFFICIENT_SAMPLES"

        # Samples >= 20 -> AVAILABLE
        ctx_ok = ctx_adapter.normalize(
            raw_item={"symbol": "TCS", "ltp": 4100.0, "buyPct": 60.0, "cvd": 1000.0},
            source_ts_utc=src_ts,
            receive_ts_utc=now_utc,
            aggressor_raw={"samples": 25, "buyVol": 1500, "sellVol": 1000, "delta": 500, "buyPct": 60.0},
        )
        assert ctx_ok.aggressor is not None and ctx_ok.aggressor.reliable is True
        assert ctx_ok.aggressor.status == "AVAILABLE"
        assert ctx_ok.sell_pct == 40.0

    def test_candidate_adapter_preserves_unvaluated_and_none_metadata(self):
        ctx_adapter = TredyeFlowContextAdapter()
        cand_adapter = TredyeCandidateAdapter()
        now_utc = datetime.now(timezone.utc)
        payload = _fresh_state_payload()
        ctx = ctx_adapter.normalize(
            payload["universe"][0],
            source_ts_utc=now_utc - timedelta(seconds=10),
            receive_ts_utc=now_utc,
        )
        cand = cand_adapter.to_candidate(ctx, "BULL")
        assert isinstance(cand, CandidateSignal)
        assert cand.source_type == "tredye_noti"
        assert cand.evaluation_status == "UNVALUATED"
        assert cand.confidence is None
        assert cand.expected_return is None
        assert cand.stop_price == 1282.5

        # UNAVAILABLE / FLAT -> None
        assert cand_adapter.to_candidate(ctx, "UNAVAILABLE") is None
        assert cand_adapter.to_candidate(ctx, "FLAT") is None


class TestH43FlowEngineClassification:
    def _engine_with_payload(self, payload: dict[str, Any]) -> MarketFlowIntelligenceEngine:
        da = TredyeDataAdapter(
            transport=_mock_transport(lambda _r: httpx.Response(200, json=payload)),
            cache_ttl_sec=0.0,
        )
        return MarketFlowIntelligenceEngine(data_adapter=da)

    def test_bull_bear_flat_unavailable_and_stale_rejection(self):
        # BULL
        eng_bull = self._engine_with_payload(_fresh_state_payload())
        r_bull = eng_bull.analyze_symbol("RELIANCE", persist=False)
        assert r_bull.dominance_side == "BULL"
        assert r_bull.candidate is not None

        # BEAR
        eng_bear = self._engine_with_payload(
            _fresh_state_payload({"side": "BEAR", "buyPct": 30.0, "cvd": -90000.0, "imb": -18.0, "agree": 5, "totalChecks": 5})
        )
        r_bear = eng_bear.analyze_symbol("RELIANCE", persist=False)
        assert r_bear.dominance_side == "BEAR"

        # FLAT (within neutral bands)
        eng_flat = self._engine_with_payload(
            _fresh_state_payload({"side": "FLAT", "buyPct": 50.2, "cvd": 0.0, "imb": 0.5, "agree": 0, "totalChecks": 3})
        )
        r_flat = eng_flat.analyze_symbol("RELIANCE", persist=False)
        assert r_flat.dominance_side == "FLAT"
        assert r_flat.candidate is None

        # Missing flow metrics -> UNAVAILABLE (never FLAT or BEAR)
        eng_missing = self._engine_with_payload(
            _fresh_state_payload({"side": None, "buyPct": None, "cvd": None, "imb": None, "agree": 0, "totalChecks": 0})
        )
        r_missing = eng_missing.analyze_symbol("RELIANCE", persist=False)
        assert r_missing.dominance_side == "UNAVAILABLE"
        assert r_missing.candidate is None

        # Stale timestamp -> UNAVAILABLE
        stale_dt = datetime.now(timezone.utc) - timedelta(hours=2)
        eng_stale = self._engine_with_payload(_fresh_state_payload(asof_dt=stale_dt))
        r_stale = eng_stale.analyze_symbol("RELIANCE", persist=False)
        assert r_stale.dominance_side == "UNAVAILABLE"
        assert r_stale.candidate is None


class TestH43EventsAndLivePersistence:
    def test_event_adapter_parsing_dedup_malformed_and_offline(self):
        ea = TredyeEventAdapter(
            transport=_mock_transport(lambda _r: httpx.Response(503, text="down")),
        )
        assert ea.poll_sse_once() == []

        lines = iter(
            [
                "event: alert",
                'data: {"id": 101, "symbol": "reliance", "title": "OB Hit", "created_at": 1736935200000}',
                "",
                "event: alert",
                'data: {"id": 101, "symbol": "reliance", "title": "OB Hit", "created_at": 1736935200000}',  # duplicate
                "",
                "event: alert",
                "data: {malformed-json",
                "",
            ]
        )
        events = ea.parse_sse_lines(lines)
        assert len(events) == 1
        assert events[0].event_id == "tredye:alert:101"
        assert events[0].symbol_id == "RELIANCE"

    def test_live_persistence_and_fastapi_container_integration(self):
        env_path = ROOT / ".env"
        if not env_path.exists():
            pytest.skip(".env not present")
        cfg = IntelConfig.from_env(env_path)
        db = TimescaleStorageClient(cfg.database_url)
        rc = RedisCacheClient(cfg.redis_url)
        if db.check_health() != "healthy" or db._engine is None:
            db.dispose()
            pytest.skip("TimescaleDB not reachable")

        try:
            fixed_ts = datetime(2026, 12, 4, 9, 45, tzinfo=timezone.utc)
            # Use a fresh context adapter with large stale window for deterministic fixed_ts test
            payload = _fresh_state_payload(asof_dt=fixed_ts)
            da = TredyeDataAdapter(
                transport=_mock_transport(lambda _r: httpx.Response(200, json=payload)),
                cache_ttl_sec=0.0,
            )
            ctx_adapter = TredyeFlowContextAdapter(stale_after_sec=86400 * 365)
            ea = TredyeEventAdapter(engine=db._engine)
            eng = MarketFlowIntelligenceEngine(
                data_adapter=da,
                context_adapter=ctx_adapter,
                event_adapter=ea,
                engine=db._engine,
                redis_cache=rc,
            )

            res = eng.analyze_symbol("RELIANCE", persist=True)
            assert res.dominance_side == "BULL"
            assert res.persisted is True
            assert res.capabilities_persisted is True

            # Duplicate insert at same timestamp must succeed idempotently
            res_dup = eng.analyze_symbol("RELIANCE", persist=True)
            assert res_dup.persisted is True

            # Verify DB state & source_capabilities separation
            snap = eng.get_latest_snapshot("RELIANCE")
            assert snap is not None and snap["dominance_side"] == "BULL"
            caps = eng.get_source_availability("RELIANCE")
            cap_names = {c["capability"] for c in caps}
            assert {"PRICE", "ORDER_FLOW", "CVD", "AGGRESSOR", "ORDER_BLOCKS"}.issubset(cap_names)

            # Event persistence idempotency
            evs = ea.parse_sse_lines(iter(["event: alert", 'data: {"id": 999001, "symbol": "RELIANCE", "title": "H4.3 Test"}', ""]))
            assert ea.persist_events(evs) == 1

            # Unknown symbol outside NSE universe must not insert synthetic rows
            bad_payload = _fresh_state_payload({"symbol": "NONEXISTENT_XYZ"}, asof_dt=fixed_ts)
            eng_bad = MarketFlowIntelligenceEngine(
                data_adapter=TredyeDataAdapter(
                    transport=_mock_transport(lambda _r: httpx.Response(200, json=bad_payload)),
                    cache_ttl_sec=0.0,
                ),
                context_adapter=ctx_adapter,
                engine=db._engine,
            )
            r_bad = eng_bad.analyze_symbol("NONEXISTENT_XYZ", persist=True)
            assert r_bad.capabilities_persisted is False

            # FastAPI container includes flow_engine and existing /health still works
            container = build_container(cfg)
            assert container.flow_engine is not None
            app = create_app(config=cfg, container=container)
            with TestClient(app) as client:
                h = client.get("/health")
                assert h.status_code == 200
        finally:
            with db._engine.begin() as conn:
                conn.execute(
                    text("DELETE FROM intraday_flow_snapshots WHERE symbol_id='RELIANCE' AND ts_utc = :ts"),
                    {"ts": datetime(2026, 12, 4, 9, 45, tzinfo=timezone.utc)},
                )
                conn.execute(text("DELETE FROM tredye_event_log WHERE event_id='tredye:alert:999001'"))
            db.dispose()
