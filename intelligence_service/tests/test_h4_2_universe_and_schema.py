"""Phase H4.2 Test Suite: Migration 002, NSEUniverseManager, FeedTierAllocator, RestRotationScheduler & Redis."""
from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import text

from intelligence_service.clients.database import TimescaleStorageClient
from intelligence_service.clients.redis_client import RedisCacheClient
from intelligence_service.config import IntelConfig
from intelligence_service.flow_engine import (
    EXPECTED_NSE_EQ_COUNT,
    FeedTierAllocator,
    FlowUniverseCache,
    InstrumentRecord,
    MAX_REST_BATCH_SIZE,
    MAX_WS_INSTRUMENT_KEYS,
    NSEUniverseManager,
    RestRotationScheduler,
)
from intelligence_service.flow_engine.rest_rotation import RateLimitError

ROOT = Path(__file__).resolve().parents[2]
MASTER_PATH = Path(r"D:\tredye-noti-audit\data\upstox-instruments-map.json")
SNAPSHOT_PATH = Path(r"D:\tredye-noti-audit\data\last-live-snapshot.json")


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


class TestH42InstrumentDiscovery:
    def test_01_02_04_05_06_filtering_normalization_duplicates_and_missing(self, tmp_path: Path):
        raw_master = [
            {"segment": "NSE_EQ", "instrument_type": "EQ", "trading_symbol": " reliance ", "instrument_key": "NSE_EQ|INE002A01018", "exchange_token": "2885", "lot_size": 1},
            {"segment": "NSE_EQ", "instrument_type": "EQ", "trading_symbol": "RELIANCE", "instrument_key": "NSE_EQ|INE002A01018", "exchange_token": "2885", "lot_size": 1},  # duplicate
            {"segment": "NSE_FO", "instrument_type": "FUT", "trading_symbol": "RELIANCE25APRFUT", "instrument_key": "NSE_FO|12345"},  # non-EQ excluded
            {"segment": "NSE_EQ", "instrument_type": "BE", "trading_symbol": "SOMEBE", "instrument_key": "NSE_EQ|BE1"},  # non-EQ excluded
            {"segment": "NSE_EQ", "instrument_type": "EQ", "trading_symbol": "", "instrument_key": "NSE_EQ|BAD1"},  # missing symbol -> rejected
            {"segment": "NSE_EQ", "instrument_type": "EQ", "trading_symbol": "NOKEY", "instrument_key": ""},  # missing key -> rejected
        ]
        p = tmp_path / "nse_raw.json"
        p.write_text(json.dumps(raw_master), encoding="utf-8")

        mgr = NSEUniverseManager()
        rep = mgr.discover_from_file(p, expected_count=1)
        assert rep.valid == 1
        assert rep.duplicate == 1
        assert rep.rejected == 2
        assert rep.records[0].symbol_id == "RELIANCE"

        with pytest.raises(ValueError, match="count mismatch"):
            mgr.discover_from_file(p, expected_count=2766)

    def test_03_verified_master_discovers_2766_instruments(self):
        mgr = NSEUniverseManager()
        fo_syms = mgr.load_fo_symbols(SNAPSHOT_PATH)
        assert len(fo_syms) == 218
        rep = mgr.discover_from_file(MASTER_PATH, fo_symbols=fo_syms, expected_count=EXPECTED_NSE_EQ_COUNT)
        assert rep.valid == 2766
        assert rep.duplicate == 0
        assert rep.rejected == 0
        assert sum(1 for r in rep.records if r.is_fo) == 218


class TestH42FeedTierAllocation:
    def test_08_to_14_mutually_exclusive_ws_cap_fo_priority_and_unavailable(self):
        mgr = NSEUniverseManager()
        fo_syms = mgr.load_fo_symbols(SNAPSHOT_PATH)
        records = mgr.discover_from_file(MASTER_PATH, fo_symbols=fo_syms, expected_count=2766).records

        # Add 1 unsupported symbol (non-NSE_EQ key)
        records_plus = list(records) + [
            InstrumentRecord("UNSUP", "BSE_EQ|XYZ", None, "Unsupported", None, 1, is_fo=False, rest_supported=False)
        ]

        # Standard allocation: F&O (218) prioritized into WS_FULL_LIVE (cap 500)
        alloc = FeedTierAllocator(ws_cap=MAX_WS_INSTRUMENT_KEYS).allocate(records_plus, fo_symbols=fo_syms)
        assert len(alloc.ws_full_live) == 500
        assert len(set(alloc.ws_full_live)) == 500
        assert all(s in alloc.ws_full_live for s in fo_syms)
        assert len(alloc.tredye_fo) == 0
        assert len(alloc.rest_poll_rotated) == 2766 - 500
        assert alloc.unavailable == ["UNSUP"]
        assert len(alloc.assignments) == 2767

        # Overlap test: if WS cap is 100, remaining 118 F&O symbols fall into TREDYE_FO
        alloc_100 = FeedTierAllocator(ws_cap=100).allocate(records_plus, fo_symbols=fo_syms)
        assert len(alloc_100.ws_full_live) == 100
        assert len(alloc_100.tredye_fo) == 118
        assert len(alloc_100.rest_poll_rotated) == 2766 - 218
        assert len(set(alloc_100.ws_full_live) & set(alloc_100.tredye_fo)) == 0
        assert len(set(alloc_100.tredye_fo) & set(alloc_100.rest_poll_rotated)) == 0


class TestH42RestRotationScheduler:
    def test_15_to_21_batch_cap_fair_rotation_backoff_suppression_ci_and_shutdown(self):
        with pytest.raises(ValueError, match="batch_size"):
            RestRotationScheduler(["RELIANCE"], lambda b: {}, batch_size=401)

        syms = [f"SYM{i:04d}" for i in range(950)]
        # Disabled in CI by default
        ci_sched = RestRotationScheduler(syms, lambda b: {s: {} for s in b}, live_enabled=False)
        assert ci_sched.poll_once()["status"] == "DISABLED_IN_CI"
        assert ci_sched.metrics.attempts == 0

        # Fair rotation across 950 symbols in batches <= 400
        seen: list[str] = []
        sched = RestRotationScheduler(
            syms,
            lambda b: {s: {"ltp": 100.0} for s in b},
            batch_size=MAX_REST_BATCH_SIZE,
            live_enabled=True,
        )
        for _ in range(3):
            res = sched.poll_once()
            assert res["status"] == "OK"
            assert res["batch_size"] <= 400
            seen.extend(syms[:0])  # no-op
        # Verify cursor wrapped cleanly and covered all 950 symbols across 3 polls (400+400+150=950+)
        assert sched.metrics.successes == 3
        assert all(sched.metrics.symbol_freshness[s] == "LIVE" for s in syms)

        # RateLimit Retry-After + bounded exponential backoff
        now_box = [datetime(2026, 12, 4, 10, 0, tzinfo=timezone.utc)]
        def _rate_limited(_b):
            raise RateLimitError("429", retry_after_sec=12.0)
        rl_sched = RestRotationScheduler(
            ["A", "B"],
            _rate_limited,
            base_backoff_sec=5.0,
            max_backoff_sec=20.0,
            live_enabled=True,
            now_fn=lambda: now_box[0],
        )
        r1 = rl_sched.poll_once()
        assert r1["status"] == "RATE_LIMITED"
        assert r1["retry_after_sec"] == 12.0
        assert rl_sched.poll_once()["status"] == "BACKING_OFF"

        # Duplicate simultaneous batch suppression
        barrier = threading.Event()
        def _slow_fetch(b):
            barrier.wait(timeout=2.0)
            return {s: {} for s in b}
        dup_sched = RestRotationScheduler(["X", "Y"], _slow_fetch, batch_size=2, live_enabled=True)
        t = threading.Thread(target=dup_sched.poll_once)
        t.start()
        time.sleep(0.05)
        dup_res = dup_sched.poll_once()
        barrier.set()
        t.join(timeout=2.0)
        assert dup_res["status"] == "DUPLICATE_SUPPRESSED"
        assert dup_sched.metrics.suppressed_duplicates == 1

        # Graceful shutdown
        stop_sched = RestRotationScheduler(["X"], lambda b: {"X": {}}, poll_interval_sec=1.0, live_enabled=True)
        stop_sched.stop()
        stop_sched.run_loop(max_cycles=5)
        assert stop_sched.metrics.attempts == 0


class TestH42DatabaseAndRedis:
    def test_26_27_redis_ttl_and_outage_isolation(self):
        dummy = _DummyRedis(fail=False)
        rc = RedisCacheClient(None, client=dummy)
        cache = FlowUniverseCache(rc, default_ttl_seconds=180)
        assert cache.set_universe_summary({"valid": 2766}) is True
        assert dummy.store["stratyn:universe:summary"][0] == 180
        assert cache.get_universe_summary() == {"valid": 2766}

        # Outage does not crash
        cache_down = FlowUniverseCache(RedisCacheClient(None, client=_DummyRedis(fail=True)))
        assert cache_down.set_universe_summary({"valid": 2766}) is False
        assert cache_down.get_universe_summary() is None

    def test_22_to_25_live_migration_hypertable_and_idempotent_universe_sync(self):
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
            with db._engine.connect() as conn:
                hts = {
                    r[0]
                    for r in conn.execute(
                        text("SELECT hypertable_name FROM timescaledb_information.hypertables")
                    ).fetchall()
                }
                assert "intraday_flow_snapshots" in hts
                assert "ohlcv_daily" in hts
                mig = conn.execute(
                    text("SELECT version FROM schema_migrations WHERE version='002_market_flow_schema'")
                ).fetchone()
                assert mig is not None
                before_cands = conn.execute(text("SELECT COUNT(*) FROM candidate_signals")).scalar()

            mgr = NSEUniverseManager(db._engine)
            fo_syms = mgr.load_fo_symbols(SNAPSHOT_PATH)
            discovered = mgr.discover_from_file(MASTER_PATH, fo_symbols=fo_syms, expected_count=2766)
            rep1 = mgr.sync_to_db(discovered)
            rep2 = mgr.sync_to_db(discovered)
            assert rep2.inserted == 0
            assert rep2.updated == 2766

            alloc = FeedTierAllocator(ws_cap=500).allocate(discovered.records, fo_symbols=fo_syms)
            persisted = FeedTierAllocator(ws_cap=500).persist_allocations(db._engine, alloc)
            assert persisted == 2766

            with db._engine.connect() as conn:
                reg_count = conn.execute(text("SELECT COUNT(*) FROM nse_universe_registry")).scalar()
                ws_count = conn.execute(
                    text("SELECT COUNT(*) FROM nse_universe_registry WHERE feed_tier='WS_FULL_LIVE'")
                ).scalar()
                rest_count = conn.execute(
                    text("SELECT COUNT(*) FROM nse_universe_registry WHERE feed_tier='REST_POLL_ROTATED'")
                ).scalar()
                after_cands = conn.execute(text("SELECT COUNT(*) FROM candidate_signals")).scalar()
                assert reg_count == 2766
                assert ws_count == 500
                assert rest_count == 2766 - 500
                assert after_cands == before_cands  # existing records preserved

            if rc.check_health() == "healthy":
                fcache = FlowUniverseCache(rc, default_ttl_seconds=60)
                assert fcache.set_tier_counts({"WS_FULL_LIVE": ws_count, "REST_POLL_ROTATED": rest_count}) is True
                assert fcache.get_tier_counts() == {"WS_FULL_LIVE": 500, "REST_POLL_ROTATED": 2266}
        finally:
            db.dispose()
