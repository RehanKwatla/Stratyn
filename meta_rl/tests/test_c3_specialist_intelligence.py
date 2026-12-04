"""Phase C3 Specialist Intelligence, Signal Alignment & LOO Contribution Tests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from meta_rl.experts.schemas import ACTION_SPACE_MAPPING, RiskSpecialistOutput, SpecialistOutput
from meta_rl.environment.trading_env import EXPERT_KEYS_ORDER
from meta_rl.training.baselines import evaluate_policy_on_split

ROOT = Path(__file__).resolve().parents[2]


class TestC3SpecialistIntelligence:
    def test_specialist_schemas_and_sp05_non_directional_contract(self):
        assert len(EXPERT_KEYS_ORDER) == 8
        assert ACTION_SPACE_MAPPING[8] == "NO_TRADE"
        sig = SpecialistOutput(
            specialist_id="SP-03",
            expert_type="ml_v2",
            name="trend",
            proposed_action="BUY",
            direction=1,
            directional_score=0.4,
            confidence=0.75,
            expected_return=0.02,
            uncertainty=0.25,
        ).validate()
        assert sig.direction == 1

        risk_sig = RiskSpecialistOutput(
            downside_risk=0.03,
            volatility_forecast=0.22,
            tail_loss_prob=0.12,
            high_vol_prob=0.18,
            uncertainty=0.20,
            trade_suitability=0.80,
        ).validate()
        assert risk_sig.specialist_id == "SP-05"
        assert not hasattr(risk_sig, "direction")

    def test_forward_return_alignment_and_zero_leakage_on_test_split(self):
        df = pd.read_parquet(ROOT / "Data" / "meta_rl" / "hybrid_experience_eval30.parquet")
        te = df[df["meta_split"] == "test"].dropna(subset=["next_open", "next2_open", "exec_ret_1d"]).head(500)
        calc = (te["next2_open"] / te["next_open"] - 1.0).to_numpy(dtype=float)
        assert np.allclose(calc, te["exec_ret_1d"].to_numpy(dtype=float), atol=1e-5)

    def test_pairwise_correlation_and_confidence_buckets_well_formed(self):
        df = pd.read_parquet(ROOT / "Data" / "meta_rl" / "hybrid_experience_eval30.parquet")
        te = df[df["meta_split"] == "test"]
        scores = pd.DataFrame({k: te[f"{k}_dir_score"].astype(float) for k in EXPERT_KEYS_ORDER})
        corr = scores.corr()
        assert corr.shape == (8, 8)
        assert np.allclose(np.diag(corr.to_numpy()), 1.0, atol=1e-6)

        for k in EXPERT_KEYS_ORDER:
            c = te[f"{k}_confidence"].astype(float)
            assert np.all(np.isfinite(c))
            assert (c >= 0.0).all() and (c <= 1.0).all()

    def test_deterministic_single_specialist_evaluation(self):
        df = pd.read_parquet(ROOT / "Data" / "meta_rl" / "hybrid_experience_eval30.parquet")
        sub = df[df["symbol"].isin(["RELIANCE", "TCS"])].copy()
        sc = json.loads((ROOT / "meta_rl" / "models" / "final" / "context_scaler.json").read_text(encoding="utf-8"))
        r1, s1 = evaluate_policy_on_split(sub, "test", sc, lambda e, o, m: 6 if m[6] else 8, oneway_cost_bps=15.0, seed=42)
        r2, s2 = evaluate_policy_on_split(sub, "test", sc, lambda e, o, m: 6 if m[6] else 8, oneway_cost_bps=15.0, seed=42)
        assert np.allclose(r1.to_numpy(), r2.to_numpy(), atol=1e-12)
        assert s1["total_trades"] == s2["total_trades"]
