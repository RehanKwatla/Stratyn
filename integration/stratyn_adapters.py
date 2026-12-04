"""G3 STRATYN Specialist Adapters, RiskIntelligenceAdapter (SP-05), and Fast Causal Trail Return."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from integration.candidate_contract import CandidateSignal, EvaluationStatus, HorizonType
from integration.market_data import normalize_ist_to_utc
from meta_rl.experts.adapter_registry import ExpertRegistry

QUANT_ELIGIBILITY: dict[str, EvaluationStatus] = {
    "QP-01": "EXCLUDED",
    "QP-02": "ELIGIBLE",
    "QP-03": "EXCLUDED",
    "QP-04": "RESTRICTED",
}

ML_ELIGIBILITY: dict[str, EvaluationStatus] = {
    "SP-01": "INVESTIGATE",
    "SP-02": "ELIGIBLE",
    "SP-03": "ELIGIBLE",
    "SP-04": "EXCLUDED",
}

ML_NATIVE_HORIZONS: dict[str, HorizonType] = {
    "SP-01": "10d",
    "SP-02": "5d",
    "SP-03": "20d",
    "SP-04": "10d",
}


def compute_fast_causal_trail_ret_20(
    sym_df: pd.DataFrame,
    expert_dir_history: dict[str, pd.Series | np.ndarray] | None = None,
) -> dict[str, float]:
    """G3.5 vectorized O(N) causal 20-bar trailing return per expert (uses oof_experience_generator)."""
    from meta_rl.data.oof_experience_generator import compute_causal_trail_ret_20_at_last

    if sym_df is None or len(sym_df) < 3 or not expert_dir_history:
        return {}
    op = sym_df["adj_open"] if "adj_open" in sym_df.columns else sym_df["open"]
    out: dict[str, float] = {}
    for eid, dirs in expert_dir_history.items():
        if len(dirs) != len(op):
            continue
        out[eid] = compute_causal_trail_ret_20_at_last(op, dirs)
    return out


class QuantCandidateAdapter:
    """Wraps QP-01..QP-04 quant adapters into validated CandidateSignal objects."""

    def __init__(self, registry: ExpertRegistry) -> None:
        self.registry = registry

    def generate(self, symbol: str, sym_df: pd.DataFrame, bench_df: pd.DataFrame, data_ts: datetime) -> list[CandidateSignal]:
        out: list[CandidateSignal] = []
        sig_ts = datetime.now(timezone.utc)
        d_ts = normalize_ist_to_utc(data_ts)
        if sig_ts < d_ts:
            sig_ts = d_ts
        for qid in ("QP-01", "QP-02", "QP-03", "QP-04"):
            adp = self.registry.directional_adapters.get(qid)
            if adp is None:
                continue
            try:
                so = adp.predict(symbol, sym_df, bench_df)
                cand = CandidateSignal(
                    candidate_id=f"quant:{qid}:{symbol}:{int(d_ts.timestamp())}",
                    source_type="quant",
                    strategy_id=qid,
                    model_version=so.source_hash or "quant_v2_2",
                    symbol=symbol,
                    signal_timestamp=sig_ts,
                    data_timestamp=d_ts,
                    direction=int(so.direction) if so.direction in (-1, 0, 1) else 0,
                    prediction_horizon="1d",
                    validity=bool(so.validity),
                    provenance=f"quant_layer:{qid}",
                    signal_strength=so.directional_score,
                    expected_return=so.expected_return,
                    confidence=so.confidence,
                    uncertainty=so.uncertainty,
                    evaluation_status=QUANT_ELIGIBILITY[qid],
                )
            except Exception as exc:
                cand = CandidateSignal(
                    candidate_id=f"quant:{qid}:{symbol}:{int(d_ts.timestamp())}",
                    source_type="quant",
                    strategy_id=qid,
                    model_version="unavailable",
                    symbol=symbol,
                    signal_timestamp=sig_ts,
                    data_timestamp=d_ts,
                    direction=0,
                    prediction_horizon="1d",
                    validity=False,
                    provenance=f"quant_layer:{qid}:error:{type(exc).__name__}",
                    evaluation_status=QUANT_ELIGIBILITY[qid],
                )
            out.append(cand)
        return out


class MLCandidateAdapter:
    """Wraps SP-01..SP-04 ML V2 adapters into validated CandidateSignal objects."""

    def __init__(self, registry: ExpertRegistry) -> None:
        self.registry = registry

    def generate(self, symbol: str, sym_df: pd.DataFrame, bench_df: pd.DataFrame, data_ts: datetime) -> list[CandidateSignal]:
        out: list[CandidateSignal] = []
        sig_ts = datetime.now(timezone.utc)
        d_ts = normalize_ist_to_utc(data_ts)
        if sig_ts < d_ts:
            sig_ts = d_ts
        for sid in ("SP-01", "SP-02", "SP-03", "SP-04"):
            adp = self.registry.directional_adapters.get(sid)
            if adp is None:
                continue
            try:
                so = adp.predict(symbol, sym_df, bench_df)
                cand = CandidateSignal(
                    candidate_id=f"ml_v2:{sid}:{symbol}:{int(d_ts.timestamp())}",
                    source_type="ml_v2",
                    strategy_id=sid,
                    model_version=so.source_hash or "ml_v2",
                    symbol=symbol,
                    signal_timestamp=sig_ts,
                    data_timestamp=d_ts,
                    direction=int(so.direction) if so.direction in (-1, 0, 1) else 0,
                    prediction_horizon=ML_NATIVE_HORIZONS[sid],
                    validity=bool(so.validity),
                    provenance=f"trained_agents_v2:{sid}",
                    signal_strength=so.directional_score,
                    expected_return=so.expected_return,
                    confidence=so.confidence,
                    uncertainty=so.uncertainty,
                    evaluation_status=ML_ELIGIBILITY[sid],
                )
            except Exception as exc:
                cand = CandidateSignal(
                    candidate_id=f"ml_v2:{sid}:{symbol}:{int(d_ts.timestamp())}",
                    source_type="ml_v2",
                    strategy_id=sid,
                    model_version="unavailable",
                    symbol=symbol,
                    signal_timestamp=sig_ts,
                    data_timestamp=d_ts,
                    direction=0,
                    prediction_horizon=ML_NATIVE_HORIZONS[sid],
                    validity=False,
                    provenance=f"trained_agents_v2:{sid}:error:{type(exc).__name__}",
                    evaluation_status=ML_ELIGIBILITY[sid],
                )
            out.append(cand)
        return out


@dataclass
class RiskAssessment:
    """Strictly non-directional SP-05 risk intelligence output."""

    symbol: str
    data_timestamp: datetime
    model_version: str
    validity: bool
    volatility_forecast: float | None
    high_vol_prob: float | None
    tail_loss_prob: float | None
    trade_suitability: float | None
    uncertainty: float | None
    risk_classification: str  # "LOW" | "ELEVATED" | "HIGH" | "UNAVAILABLE"


class RiskIntelligenceAdapter:
    """Wraps SP-05 non-directional risk specialist."""

    def __init__(self, registry: ExpertRegistry) -> None:
        self.registry = registry

    def assess(self, symbol: str, sym_df: pd.DataFrame, bench_df: pd.DataFrame, data_ts: datetime) -> RiskAssessment:
        d_ts = normalize_ist_to_utc(data_ts)
        try:
            rso = self.registry.risk_adapter.predict_risk(symbol, sym_df, bench_df)
            if not rso.validity:
                return RiskAssessment(symbol, d_ts, rso.source_hash or "sp05", False, None, None, None, None, None, "UNAVAILABLE")
            hvp = rso.high_vol_prob
            suit = rso.trade_suitability
            if (hvp is not None and hvp > 0.5) or (suit is not None and suit < 0.5):
                cls = "HIGH"
            elif hvp is not None and hvp > 0.35:
                cls = "ELEVATED"
            else:
                cls = "LOW"
            return RiskAssessment(
                symbol=symbol,
                data_timestamp=d_ts,
                model_version=rso.source_hash or "sp05",
                validity=True,
                volatility_forecast=rso.volatility_forecast,
                high_vol_prob=rso.high_vol_prob,
                tail_loss_prob=rso.tail_loss_prob,
                trade_suitability=rso.trade_suitability,
                uncertainty=rso.uncertainty,
                risk_classification=cls,
            )
        except Exception:
            return RiskAssessment(symbol, d_ts, "unavailable", False, None, None, None, None, None, "UNAVAILABLE")


class CandidateSelectorPort(Protocol):
    SELECTOR_INTERFACE_VERSION: str
    def select(self, candidates: list[CandidateSignal], risk_ctx: RiskAssessment) -> CandidateSignal | None: ...
