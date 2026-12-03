"""Frozen ML V2 adapters for SP-01..SP-04 (directional) and SP-05 (non-directional risk context)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from meta_rl.experts.base_adapter import BaseDirectionalAdapter, BaseRiskAdapter
from meta_rl.experts.schemas import RiskSpecialistOutput, SpecialistOutput
from trained_agents_v2.common.specialist_model import SpecialistV2Model, sha256_bytes_file
from trained_agents_v2.common.specs import SPECIALIST_DIRS

ROOT = Path(__file__).resolve().parents[2]
ML_V2_ROOT = ROOT / "trained_agents_v2"


def _ensure_ohlcv_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure raw/adjusted column aliases exist without altering existing values."""
    w = df.copy()
    cols = {c.lower(): c for c in w.columns}
    for base in ("open", "high", "low", "close", "volume"):
        if base not in cols and f"adj_{base}" in cols:
            w[base] = w[cols[f"adj_{base}"]]
    return w


def _verify_v2_dir_hashes(model_dir: Path) -> dict[str, Any]:
    manifest = json.loads((model_dir / "checkpoint_manifest.json").read_text(encoding="utf-8"))
    expected = manifest["sha256"]
    checks = {}
    all_ok = True
    for key, fname in [("preprocessing", "preprocessing_v2.pkl"), ("calibrators", "calibrators_v2.pkl"), ("config", "config_v2.json")]:
        p = model_dir / fname
        actual = sha256_bytes_file(p)
        ok = actual == expected[key]
        checks[key] = {"expected": expected[key], "actual": actual, "match": ok}
        all_ok = all_ok and ok
    m_file = model_dir / ("model_v2.pkl" if (model_dir / "model_v2.pkl").exists() else "model_v2.pt")
    actual_m = sha256_bytes_file(m_file)
    ok_m = actual_m == expected["model"]
    checks["model"] = {"expected": expected["model"], "actual": actual_m, "match": ok_m}
    all_ok = all_ok and ok_m
    return {"all_hashes_verified": all_ok, "model_sha256": actual_m, "details": checks}


class MLV2DirectionalAdapter(BaseDirectionalAdapter):
    """Read-only, hash-verified adapter around frozen SP-01..SP-04 V2 models."""

    _NAME_MAP = {
        "SP-01": "momentum_ml_v2",
        "SP-02": "mean_reversion_ml_v2",
        "SP-03": "trend_following_ml_v2",
        "SP-04": "breakout_ml_v2",
    }

    def __init__(self, specialist_id: str):
        if specialist_id not in self._NAME_MAP:
            raise ValueError(f"MLV2DirectionalAdapter only supports SP-01..SP-04, got {specialist_id}")
        self.specialist_id = specialist_id
        self.expert_type = "ml_v2"
        self.name = self._NAME_MAP[specialist_id]
        self.model_dir = ML_V2_ROOT / SPECIALIST_DIRS[specialist_id]
        self._integrity = _verify_v2_dir_hashes(self.model_dir)
        if not self._integrity["all_hashes_verified"]:
            raise RuntimeError(f"{specialist_id} hash verification failed!")
        self.model = SpecialistV2Model.load(self.model_dir)
        self.entry_threshold = float(self.model.config.get("entry_threshold", 0.05))

    def verify_integrity(self) -> dict[str, Any]:
        return {"specialist_id": self.specialist_id, **self._integrity}

    def predict(self, symbol: str, stock_df: pd.DataFrame, bench_df: pd.DataFrame | None = None,
                position_state: int = 0) -> SpecialistOutput:
        if bench_df is None or bench_df.empty:
            return SpecialistOutput(
                specialist_id=self.specialist_id, expert_type=self.expert_type, name=self.name,
                proposed_action="ABSTAIN", direction=0, validity=False,
                source_hash=self._integrity["model_sha256"], feature_schema_version=self.model.FEATURE_VERSION,
                error="MISSING_BENCHMARK",
            )
        try:
            out = self.model.predict_from_ohlcv(symbol, _ensure_ohlcv_columns(stock_df), _ensure_ohlcv_columns(bench_df))
            if out.data_quality_status != "OK":
                return SpecialistOutput(
                    specialist_id=self.specialist_id, expert_type=self.expert_type, name=self.name,
                    proposed_action="ABSTAIN", direction=0, validity=False, timestamp=out.timestamp,
                    source_hash=self._integrity["model_sha256"], feature_schema_version=out.feature_version,
                    error=out.data_quality_status,
                )
            ds = float(out.directional_score)
            if ds > self.entry_threshold:
                act = "BUY" if position_state == 0 else "HOLD"
                dval = 1
            elif ds < -self.entry_threshold:
                act = "EXIT" if position_state == 1 else "SELL"
                dval = -1
            else:
                act = "HOLD"
                dval = 0
            return SpecialistOutput(
                specialist_id=self.specialist_id,
                expert_type=self.expert_type,
                name=self.name,
                proposed_action=act,
                direction=dval,
                directional_score=ds,
                confidence=float(out.confidence),
                expected_return=out.expected_return,
                uncertainty=float(out.uncertainty),
                probabilities=out.native_probabilities,
                validity=True,
                timestamp=out.timestamp,
                source_hash=self._integrity["model_sha256"],
                feature_schema_version=out.feature_version,
                diagnostic_metadata={"native_regression": out.native_regression, "trade_suitability": out.trade_suitability},
            ).validate()
        except Exception as exc:
            return SpecialistOutput(
                specialist_id=self.specialist_id, expert_type=self.expert_type, name=self.name,
                proposed_action="ABSTAIN", direction=0, validity=False,
                source_hash=self._integrity["model_sha256"], feature_schema_version=self.model.FEATURE_VERSION,
                error=f"{type(exc).__name__}:{exc}",
            )


class SP05RiskAdapter(BaseRiskAdapter):
    """Strictly non-directional risk & uncertainty adapter for SP-05 Conservative ML V2."""

    def __init__(self):
        self.specialist_id = "SP-05"
        self.model_dir = ML_V2_ROOT / SPECIALIST_DIRS["SP-05"]
        self._integrity = _verify_v2_dir_hashes(self.model_dir)
        if not self._integrity["all_hashes_verified"]:
            raise RuntimeError("SP-05 hash verification failed!")
        self.model = SpecialistV2Model.load(self.model_dir)

    def verify_integrity(self) -> dict[str, Any]:
        return {"specialist_id": self.specialist_id, **self._integrity}

    def predict_risk(self, symbol: str, stock_df: pd.DataFrame, bench_df: pd.DataFrame | None = None) -> RiskSpecialistOutput:
        if bench_df is None or bench_df.empty:
            return RiskSpecialistOutput(
                validity=False, source_hash=self._integrity["model_sha256"],
                feature_schema_version=self.model.FEATURE_VERSION, error="MISSING_BENCHMARK",
            )
        try:
            out = self.model.predict_from_ohlcv(symbol, _ensure_ohlcv_columns(stock_df), _ensure_ohlcv_columns(bench_df))
            if out.data_quality_status != "OK":
                return RiskSpecialistOutput(
                    validity=False, timestamp=out.timestamp, source_hash=self._integrity["model_sha256"],
                    feature_schema_version=out.feature_version, error=out.data_quality_status,
                )
            return RiskSpecialistOutput(
                downside_risk=float(out.native_regression.get("sp05_target_downside_risk_10", out.risk_estimate)),
                volatility_forecast=float(out.native_regression.get("sp05_target_fwd_rv_10", 0.20)),
                tail_loss_prob=float(out.native_probabilities.get("sp05_target_tail_loss_prob", 0.5)),
                high_vol_prob=float(out.native_probabilities.get("sp05_target_high_vol_prob", 0.5)),
                uncertainty=float(out.uncertainty),
                trade_suitability=float(out.trade_suitability),
                validity=True,
                timestamp=out.timestamp,
                source_hash=self._integrity["model_sha256"],
                feature_schema_version=out.feature_version,
                diagnostic_metadata={"native_regression": out.native_regression, "native_probabilities": out.native_probabilities},
            ).validate()
        except Exception as exc:
            return RiskSpecialistOutput(
                validity=False, source_hash=self._integrity["model_sha256"],
                feature_schema_version=self.model.FEATURE_VERSION, error=f"{type(exc).__name__}:{exc}",
            )
