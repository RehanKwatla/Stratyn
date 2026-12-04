"""Phase H3 Python Intelligence Service & Storage Wiring Test Suite."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from integration.candidate_contract import CandidateSignal, SCHEMA_VERSION
from integration.market_data import ParquetHistoricalProvider
from integration.market_lab_adapters import (
    ResearchContextAdapter,
    SectorMapAdapter,
    SmartMoneyContextAdapter,
    SwingCandidateAdapter,
)
from integration.risk_execution_bridge import PAPER_TRADING_ONLY
from intelligence_service.clients.database import TimescaleStorageClient
from intelligence_service.clients.redis_client import RedisCacheClient
from intelligence_service.config import IntelConfig
from intelligence_service.main import build_container, create_app
from meta_rl.environment.portfolio_manager import PortfolioState

ROOT = Path(__file__).resolve().parents[2]
STOCK_PARQUET = ROOT / "artifacts" / "ml" / "v2" / "datasets" / "adjusted_ohlcv_stocks.parquet"
BENCH_PARQUET = ROOT / "artifacts" / "ml" / "v2" / "datasets" / "benchmark_nifty50.parquet"


class _DummyRedis:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.store: dict[str, tuple[int, str]] = {}

    def ping(self) -> bool:
        if self.fail:
            raise ConnectionError("redis down")
        return True

    def setex(self, key: str, ttl: int, val: str) -> None:
        if self.fail:
            raise ConnectionError("redis down")
        self.store[key] = (ttl, val)

    def get(self, key: str) -> str | None:
        if self.fail:
            raise ConnectionError("redis down")
        item = self.store.get(key)
        return item[1] if item else None


def _make_config(db_url: str | None = None, redis_url: str | None = None) -> IntelConfig:
    return IntelConfig(
        host="127.0.0.1",
        port=8100,
        database_url=db_url,
        redis_url=redis_url,
        market_lab_url="http://127.0.0.1:59999",  # offline port for fault-isolation
        paper_trading_only=True,
        stock_parquet=STOCK_PARQUET,
        bench_parquet=BENCH_PARQUET,
    )


def _sample_candidate(**overrides: Any) -> CandidateSignal:
    now = datetime(2025, 1, 15, 10, 0, tzinfo=timezone.utc)
    base = dict(
        candidate_id="ml_v2:SP-02:RELIANCE:1736935200",
        source_type="ml_v2",
        strategy_id="SP-02",
        model_version="ml_v2_test",
        symbol="RELIANCE",
        signal_timestamp=now,
        data_timestamp=now,
        direction=1,
        prediction_horizon="5d",
        validity=True,
        provenance="trained_agents_v2:SP-02",
        signal_strength=0.6,
        expected_return=0.02,
        confidence=0.72,
        uncertainty=0.18,
        evaluation_status="ELIGIBLE",
    )
    base.update(overrides)
    return CandidateSignal(**base)


class TestH3ServiceAndContracts:
    def test_01_02_service_starts_and_health_works(self):
        cfg = _make_config()
        app = create_app(config=cfg)
        with TestClient(app) as client:
            resp = client.get("/health", headers={"x-request-id": "corr-123"})
            assert resp.status_code == 200
            assert resp.headers["x-request-id"] == "corr-123"
            body = resp.json()
            assert body["service"] == "stratyn-intelligence"
            assert body["paper_trading_only"] is True
            assert body["status"] == "degraded"  # db/redis unverified
            assert body["checks"]["timescaledb"] == "unverified"
            assert body["checks"]["redis"] == "unverified"
            assert body["checks"]["market_lab"] == "unavailable"

    def test_03_04_candidate_signal_parity_and_none_preservation(self):
        c = _sample_candidate(
            source_type="market_lab",
            strategy_id="VCP tightening break",
            prediction_horizon="exit_driven",
            signal_strength=None,
            expected_return=None,
            confidence=None,
            uncertainty=None,
            evaluation_status="UNVALUATED",
        )
        assert c.schema_version == SCHEMA_VERSION
        raw = c.to_deterministic_json()
        c2 = CandidateSignal.from_json(raw)
        assert c2.confidence is None
        assert c2.expected_return is None
        assert c2.signal_strength is None
        assert c2.uncertainty is None

    def test_05_06_07_08_quant_ml_sp05_and_23_market_lab_endpoints(self):
        cfg = _make_config()
        app = create_app(config=cfg)
        with TestClient(app) as client:
            # Quant + ML only
            r_cands = client.get("/intel/candidates/RELIANCE?include_market_lab=false&persist=false")
            assert r_cands.status_code == 200
            data = r_cands.json()
            ids = {c["strategy_id"]: c for c in data["candidates"]}
            assert {"QP-01", "QP-02", "QP-03", "QP-04", "SP-01", "SP-02", "SP-03", "SP-04"}.issubset(ids.keys())
            assert ids["QP-01"]["evaluation_status"] == "EXCLUDED"
            assert ids["QP-02"]["evaluation_status"] == "ELIGIBLE"
            assert ids["SP-02"]["evaluation_status"] == "ELIGIBLE"
            assert ids["SP-04"]["evaluation_status"] == "EXCLUDED"

            # Include all 23 Market Lab swing strategies
            r_all = client.get("/intel/candidates/RELIANCE?include_market_lab=true&persist=false")
            assert r_all.status_code == 200
            all_cands = r_all.json()["candidates"]
            ml_cands = [c for c in all_cands if c["source_type"] == "market_lab"]
            assert len(ml_cands) == 23
            for mc in ml_cands:
                assert mc["evaluation_status"] == "UNVALUATED"
                assert mc["confidence"] is None
                assert mc["expected_return"] is None

            # SP-05 non-directional risk endpoint
            r_risk = client.get("/intel/risk/RELIANCE")
            assert r_risk.status_code == 200
            risk = r_risk.json()
            assert risk["non_directional"] is True
            assert risk["risk_classification"] in {"LOW", "ELEVATED", "HIGH", "UNAVAILABLE"}
            assert "direction" not in risk

    def test_09_10_11_20_market_endpoint_causal_smart_money_sector_and_fault_isolation(self):
        cfg = _make_config()
        container = build_container(cfg)
        container.engine.sector_adapter = SectorMapAdapter({"RELIANCE": "OIL_GAS"})
        container.engine.research_adapter = ResearchContextAdapter(
            fetcher=lambda _sym: (_ for _ in ()).throw(RuntimeError("Market Lab offline"))
        )
        app = create_app(config=cfg, container=container)
        as_of = "2024-06-01T00:00:00Z"
        with TestClient(app) as client:
            r_mkt = client.get(f"/intel/market/RELIANCE?as_of={as_of}")
            assert r_mkt.status_code == 200
            body = r_mkt.json()
            assert body["status"] == "OK"
            assert body["sector"] == "OIL_GAS"
            assert body["research_context"]["available"] is False
            for sw in body["causal_swings"]:
                assert datetime.fromisoformat(sw["confirmed_at"]) <= datetime.fromisoformat(as_of)

    def test_12_13_selection_eligibility_horizon_and_no_trade(self):
        cfg = _make_config()
        app = create_app(config=cfg)
        with TestClient(app) as client:
            # Incompatible horizon -> NO_TRADE
            r_sel = client.post(
                "/intel/selection/RELIANCE",
                json={
                    "symbol": "RELIANCE",
                    "as_of": "2026-12-04T00:00:00Z",
                    "include_market_lab": True,
                    "compatible_horizons": ["1d"],
                    "max_age_seconds": 86400 * 3650,
                },
            )
            assert r_sel.status_code == 200
            sel = r_sel.json()
            assert sel["action"] in {"SELECT", "NO_TRADE"}
            if sel["selected_candidate"] is not None:
                assert sel["selected_candidate"]["evaluation_status"] == "ELIGIBLE"
                assert sel["selected_candidate"]["prediction_horizon"] == "1d"

            # Impossible freshness window -> guaranteed NO_TRADE
            r_stale = client.post(
                "/intel/selection/RELIANCE",
                json={
                    "symbol": "RELIANCE",
                    "as_of": "2035-01-01T00:00:00Z",
                    "include_market_lab": False,
                    "max_age_seconds": 60.0,
                },
            )
            assert r_stale.status_code == 200
            assert r_stale.json()["action"] == "NO_TRADE"
            assert "NO_ELIGIBLE_CANDIDATES" in r_stale.json()["reason_codes"]

    def test_14_15_16_simulation_bridge_rejection_immutability_and_paper_only(self):
        assert PAPER_TRADING_ONLY is True
        cfg = _make_config()
        app = create_app(config=cfg)
        with TestClient(app) as client:
            # Invalid candidate must be rejected without mutating portfolio cash/shares
            bad_cand = _sample_candidate(validity=False)
            r_bad = client.post(
                "/intel/simulate",
                json={
                    "candidate": bad_cand.model_dump(mode="json"),
                    "fill_price": 1200.0,
                    "initial_capital": 100000.0,
                    "current_cash": 100000.0,
                    "current_shares": 0.0,
                },
            )
            assert r_bad.status_code == 200
            res_bad = r_bad.json()
            assert res_bad["paper_trading_only"] is True
            assert res_bad["approved"] is False
            assert res_bad["executed"] is False
            assert res_bad["portfolio_cash"] == 100000.0
            assert res_bad["portfolio_shares"] == 0.0

            # Valid candidate executes paper order
            good_cand = _sample_candidate(validity=True, direction=1)
            r_good = client.post(
                "/intel/simulate",
                json={
                    "candidate": good_cand.model_dump(mode="json"),
                    "fill_price": 1200.0,
                    "initial_capital": 100000.0,
                    "current_cash": 100000.0,
                    "current_shares": 0.0,
                },
            )
            assert r_good.status_code == 200
            res_good = r_good.json()
            assert res_good["paper_trading_only"] is True
            assert res_good["approved"] is True
            assert res_good["executed"] is True
            assert res_good["portfolio_shares"] > 0.0

        # PAPER_TRADING_ONLY=false must fail startup config validation
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("PAPER_TRADING_ONLY", "false")
            with pytest.raises(ValueError, match="PAPER_TRADING_ONLY"):
                IntelConfig.from_env(env_file=ROOT / ".env.example")

    def test_18_19_redis_ttl_and_db_unavailability_handling(self):
        dummy_redis = _DummyRedis(fail=False)
        rc = RedisCacheClient(None, quote_ttl_seconds=120, client=dummy_redis)
        assert rc.check_health() == "healthy"
        assert rc.set_quote("RELIANCE", {"price": 1250.5}) is True
        assert dummy_redis.store["stratyn:quote:RELIANCE"][0] == 120
        assert rc.get_quote("RELIANCE") == {"price": 1250.5}

        # Redis failure must not crash
        rc_down = RedisCacheClient(None, client=_DummyRedis(fail=True))
        assert rc_down.check_health() == "unavailable"
        assert rc_down.set_quote("RELIANCE", {"price": 1250.5}) is False
        assert rc_down.get_quote("RELIANCE") is None

        # Unreachable DB must return unavailable and not crash
        db_down = TimescaleStorageClient("postgres://stratyn:bad@127.0.0.1:59991/stratyn")
        assert db_down.check_health() == "unavailable"
        assert db_down.persist_candidates([_sample_candidate()]) is False
        db_down.dispose()


class TestH3LiveInfrastructure:
    """Runs against live Docker TimescaleDB & Redis when configured in .env."""

    def test_17_18_live_timescaledb_and_redis_persistence(self):
        env_path = ROOT / ".env"
        if not env_path.exists():
            pytest.skip(".env not present for live DB/Redis test")
        cfg = IntelConfig.from_env(env_path)
        db = TimescaleStorageClient(cfg.database_url)
        rc = RedisCacheClient(cfg.redis_url)
        if db.check_health() != "healthy" or rc.check_health() != "healthy":
            db.dispose()
            pytest.skip("Live TimescaleDB or Redis not reachable")

        cand = _sample_candidate(candidate_id="h3_live_test:SP-02:RELIANCE:1736935200")
        assert db.persist_candidates([cand]) is True
        # Duplicate insert must be idempotent (ON CONFLICT DO NOTHING)
        assert db.persist_candidates([cand]) is True

        assert rc.set_quote("RELIANCE", {"price": 1299.0}, ttl_seconds=15) is True
        assert rc.get_quote("RELIANCE") == {"price": 1299.0}
        db.dispose()
