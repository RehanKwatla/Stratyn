"""Phase G Integration, Contract, Adapter, Market Data, Fault-Isolation & Parity Test Suite."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from integration.candidate_contract import CandidateSignal, SCHEMA_VERSION
from integration.market_data import (
    CanonicalSymbolMapper,
    MarketLabLiveQuoteProvider,
    ParquetHistoricalProvider,
    normalize_ist_to_utc,
    validate_ohlcv_frame,
)
from integration.market_lab_adapters import (
    ResearchContextAdapter,
    SectorMapAdapter,
    SmartMoneyContextAdapter,
    SwingCandidateAdapter,
)
from integration.risk_execution_bridge import PAPER_TRADING_ONLY, RiskExecutionBridge
from integration.stratyn_adapters import (
    MLCandidateAdapter,
    QuantCandidateAdapter,
    RiskIntelligenceAdapter,
    compute_fast_causal_trail_ret_20,
)
from meta_rl.environment.portfolio_manager import PortfolioState
from meta_rl.experts.adapter_registry import ExpertRegistry

ROOT = Path(__file__).resolve().parents[2]


class TestG71CandidateContract:
    def test_valid_serialization_utc_and_none_preservation(self):
        c = CandidateSignal(
            candidate_id="ml:s1:RELIANCE:1",
            source_type="market_lab",
            strategy_id="VCP tightening break",
            model_version="swing_v1",
            symbol="reliance",
            signal_timestamp=datetime(2025, 1, 15, 15, 30),  # naive -> UTC
            data_timestamp=datetime(2025, 1, 15, 15, 30),
            direction=1,
            prediction_horizon="exit_driven",
            validity=True,
            provenance="market_lab:lab/swing.py",
        )
        assert c.schema_version == SCHEMA_VERSION
        assert c.symbol == "RELIANCE"
        assert c.signal_timestamp.tzinfo == timezone.utc
        assert c.confidence is None and c.expected_return is None
        raw = c.to_deterministic_json()
        c2 = CandidateSignal.from_json(raw)
        assert c == c2
        assert c2.is_stale(datetime(2025, 1, 15, 15, 40, tzinfo=timezone.utc), max_age_seconds=300)

    @pytest.mark.parametrize(
        "bad_kwargs",
        [
            {"direction": 2},
            {"prediction_horizon": "99d"},
            {"symbol": "BAD SYMBOL!"},
            {"confidence": float("nan")},
            {"confidence": 1.5},
            {"expected_return": float("inf")},
            {"data_timestamp": datetime(2025, 1, 16, tzinfo=timezone.utc)},
        ],
    )
    def test_invalid_fields_rejected(self, bad_kwargs):
        base = dict(
            candidate_id="id1",
            source_type="quant",
            strategy_id="QP-02",
            model_version="1.0",
            symbol="TCS",
            signal_timestamp=datetime(2025, 1, 15, tzinfo=timezone.utc),
            data_timestamp=datetime(2025, 1, 15, tzinfo=timezone.utc),
            direction=1,
            prediction_horizon="1d",
            validity=True,
            provenance="quant_layer",
        )
        base.update(bad_kwargs)
        with pytest.raises(ValueError):
            CandidateSignal(**base)


@pytest.fixture(scope="module")
def sample_ohlcv():
    prov = ParquetHistoricalProvider(
        ROOT / "artifacts" / "ml" / "v2" / "datasets" / "adjusted_ohlcv_stocks.parquet",
        ROOT / "artifacts" / "ml" / "v2" / "datasets" / "benchmark_nifty50.parquet",
    )
    s = prov.get_ohlcv("RELIANCE.NS", end_date="2025-01-15")
    b = prov.get_index_ohlcv("^NSEI")
    return s.data.tail(350).copy(), b.data[pd.to_datetime(b.data["date"]) <= "2025-01-15"].tail(350).copy()


class TestG72MarketLabAdapters:

    def test_all_23_swing_strategies_generate_candidates(self, sample_ohlcv):
        sdf, ndf = sample_ohlcv
        adp = SwingCandidateAdapter()
        assert len(adp.strategy_names) == 23
        cands = adp.generate("RELIANCE", sdf, ndf)
        assert len(cands) == 23
        assert len({c.strategy_id for c in cands}) == 23
        for c in cands:
            assert c.source_type == "market_lab"
            assert c.prediction_horizon == "exit_driven"
            assert c.confidence is None
            assert c.expected_return is None
            assert c.validity is True

    def test_swing_insufficient_history_and_missing_strategy(self, sample_ohlcv):
        sdf, ndf = sample_ohlcv
        adp = SwingCandidateAdapter()
        short_cands = adp.generate("RELIANCE", sdf.tail(50), ndf.tail(50))
        assert all(not c.validity and c.direction == 0 for c in short_cands)

        miss = adp.generate("RELIANCE", sdf, ndf, strategy_filter=["NON_EXISTENT_STRAT"])
        assert len(miss) == 1 and miss[0].validity is False

    def test_smart_money_causality_filter(self, sample_ohlcv):
        sdf, _ = sample_ohlcv
        sm = SmartMoneyContextAdapter()
        as_of = normalize_ist_to_utc(sdf["date"].iloc[-5])
        sw = sm.get_causal_swings(sdf, as_of=as_of, n=3)
        if not sw.empty:
            for c_at in sw["confirmed_at"]:
                assert normalize_ist_to_utc(c_at) <= as_of

    def test_sector_map_and_research_fault_isolation(self):
        sec = SectorMapAdapter({"RELIANCE": "Refineries", "TCS": "Computers - Software & Consulting"})
        assert sec.get_sector_map()["TCS"] == "Computers - Software & Consulting"
        assert sec.get_industry_factors("Computers - Software & Consulting") is not None

        def broken_fetcher(sym):
            raise TimeoutError("Market Lab offline")

        rc = ResearchContextAdapter(fetcher=broken_fetcher)
        res = rc.get_context("RELIANCE")
        assert res["available"] is False and "Market Lab offline" in res["error"]


class TestG73MarketDataAndNormalization:
    def test_symbol_and_ist_utc_normalization(self):
        m = CanonicalSymbolMapper({"RELIANCE-EQ": "RELIANCE"})
        assert m.to_canonical("RELIANCE.NS") == "RELIANCE"
        assert m.to_canonical("reliance-eq") == "RELIANCE"
        assert m.to_nse_yahoo("RELIANCE") == "RELIANCE.NS"

        utc_dt = normalize_ist_to_utc("2025-01-15 15:30:00", assume_ist_if_naive=True)
        assert utc_dt == datetime(2025, 1, 15, 10, 0, tzinfo=timezone.utc)

    def test_ohlcv_validation_rejects_corrupt_inputs(self):
        bad_ohlc = pd.DataFrame({"date": ["2025-01-01"], "open": [100.0], "high": [95.0], "low": [99.0], "close": [100.0], "volume": [1000]})
        assert validate_ohlcv_frame(bad_ohlc, "TCS").status == "STALE_OR_MISSING_DATA"

        dup_df = pd.DataFrame({"date": ["2025-01-01", "2025-01-01"], "open": [100.0, 100.0], "high": [101.0, 101.0], "low": [99.0, 99.0], "close": [100.0, 100.0], "volume": [100, 100]})
        assert validate_ohlcv_frame(dup_df, "TCS").status == "STALE_OR_MISSING_DATA"

    def test_live_quote_staleness_and_offline_fault_isolation(self):
        stale_ts = (datetime.now(timezone.utc) - timedelta(seconds=600)).isoformat()
        p_stale = MarketLabLiveQuoteProvider(lambda s: {"price": 100.0, "timestamp": stale_ts})
        assert p_stale.get_quote("TCS", max_age_seconds=300).status == "STALE_OR_MISSING_DATA"

        p_down = MarketLabLiveQuoteProvider(lambda s: (_ for _ in ()).throw(ConnectionError("offline")))
        assert p_down.get_quote("TCS").status == "STALE_OR_MISSING_DATA"


class TestG74StratynAdaptersAndBridge:
    def test_stratyn_adapters_fast_trail_parity_and_bridge(self):
        prov = ParquetHistoricalProvider(
            ROOT / "artifacts" / "ml" / "v2" / "datasets" / "adjusted_ohlcv_stocks.parquet",
            ROOT / "artifacts" / "ml" / "v2" / "datasets" / "benchmark_nifty50.parquet",
        )
        s_res = prov.get_ohlcv("RELIANCE", end_date="2024-10-15")
        b_res = prov.get_index_ohlcv("^NSEI")
        sdf = s_res.data
        bdf = b_res.data[pd.to_datetime(b_res.data["date"]) <= "2024-10-15"].copy()

        reg = ExpertRegistry()
        q_adp = QuantCandidateAdapter(reg)
        m_adp = MLCandidateAdapter(reg)
        r_adp = RiskIntelligenceAdapter(reg)

        q_cands = q_adp.generate("RELIANCE", sdf, bdf, s_res.exchange_event_time)
        m_cands = m_adp.generate("RELIANCE", sdf, bdf, s_res.exchange_event_time)
        r_ctx = r_adp.assess("RELIANCE", sdf, bdf, s_res.exchange_event_time)

        assert len(q_cands) == 4 and len(m_cands) == 4
        assert r_ctx.validity is True and r_ctx.risk_classification in ("LOW", "ELEVATED", "HIGH")

        # Fast causal_trail_ret_20 parity check against hybrid_experience_eval30
        exp = pd.read_parquet(ROOT / "Data" / "meta_rl" / "hybrid_experience_eval30.parquet")
        rel = exp[(exp["symbol"] == "RELIANCE") & (pd.to_datetime(exp["date"]) <= "2024-10-15")].sort_values("date").reset_index(drop=True)
        fast = compute_fast_causal_trail_ret_20(rel, {"QP-01": rel["qp_01_proposed_dir"], "SP-03": rel["sp_03_proposed_dir"]})
        assert fast["QP-01"] == pytest.approx(float(rel["causal_trail_ret_20_qp_01"].iloc[-1]), abs=1e-6)
        assert fast["SP-03"] == pytest.approx(float(rel["causal_trail_ret_20_sp_03"].iloc[-1]), abs=1e-6)

        # Bridge & paper-trading-only check
        assert PAPER_TRADING_ONLY is True
        bridge = RiskExecutionBridge()
        p = PortfolioState()
        # Rejected invalid candidate does not mutate portfolio
        bad_c = CandidateSignal(
            candidate_id="bad", source_type="quant", strategy_id="QP-02", model_version="1",
            symbol="RELIANCE", signal_timestamp=s_res.exchange_event_time, data_timestamp=s_res.exchange_event_time,
            direction=1, prediction_horizon="1d", validity=False, provenance="test",
        )
        out_bad = bridge.process_candidate(bad_c, p, 100.0, 100.0)
        assert out_bad.risk_decision.action_taken == "REJECTED"
        assert p.shares == 0.0 and p.cash == pytest.approx(100_000.0)
