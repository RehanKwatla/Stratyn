"""Isolated specialist adapters for the 4 frozen Quant strategies and 5 V1 ML policies."""

from __future__ import annotations

import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .schemas import DataQualityStatus, StandardizedAction, UnifiedSpecialistOutput

ROOT = Path(r"D:\06_MetaRL")
QUANT_ROOT = ROOT / "quant_layer"
ML_ROOT = ROOT / "trained_agents"

if str(QUANT_ROOT) not in sys.path:
    sys.path.insert(0, str(QUANT_ROOT))

from models.quant_engine.common.base_strategy import BaseStrategy
from models.quant_engine.common.signal_schema import SignalDirection
from models.quant_engine.strategy_orchestrator import StrategyOrchestrator


def _to_utc_ts(df: pd.DataFrame) -> datetime:
    if "timestamp" in df.columns:
        ts = pd.Timestamp(df["timestamp"].iloc[-1]).to_pydatetime()
    elif "date" in df.columns:
        ts = pd.Timestamp(df["date"].iloc[-1]).to_pydatetime()
    else:
        ts = pd.Timestamp(df.index[-1]).to_pydatetime()
    return ts.replace(tzinfo=timezone.utc) if ts.tzinfo is None else ts.astimezone(timezone.utc)


def _format_quant_df(df: pd.DataFrame) -> pd.DataFrame:
    """Format OHLCV DataFrame to Quant Engine expected lowercase + UTC timestamp column."""
    w = df.copy()
    rename = {c: c.lower() for c in w.columns}
    w = w.rename(columns=rename)
    if "timestamp" not in w.columns:
        if "date" in w.columns:
            w["timestamp"] = pd.to_datetime(w["date"], utc=True)
        else:
            w["timestamp"] = pd.to_datetime(w.index, utc=True)
    else:
        w["timestamp"] = pd.to_datetime(w["timestamp"], utc=True)
    if "adj_close" not in w.columns and "close" in w.columns:
        w["adj_close"] = w["close"]
    return w.sort_values("timestamp").reset_index(drop=True)


def _format_ml_df(df: pd.DataFrame) -> pd.DataFrame:
    """Format OHLCV DataFrame to ML expected Title-Case DatetimeIndex."""
    w = df.copy()
    cmap = {c.lower(): c for c in w.columns}
    if "date" in cmap:
        idx = pd.to_datetime(w[cmap["date"]])
    elif "timestamp" in cmap:
        idx = pd.to_datetime(w[cmap["timestamp"]])
    else:
        idx = pd.to_datetime(w.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    out = pd.DataFrame({
        "Open": pd.to_numeric(w[cmap["open"]], errors="coerce").astype(float).values,
        "High": pd.to_numeric(w[cmap["high"]], errors="coerce").astype(float).values,
        "Low": pd.to_numeric(w[cmap["low"]], errors="coerce").astype(float).values,
        "Close": pd.to_numeric(w[cmap.get("adj_close") or cmap["close"]], errors="coerce").astype(float).values,
        "Volume": pd.to_numeric(w[cmap["volume"]], errors="coerce").astype(float).values,
    }, index=pd.DatetimeIndex(idx).normalize())
    return out.sort_index()


class QuantSpecialistAdapter:
    """Wraps a frozen Quant BaseStrategy into UnifiedSpecialistOutput."""

    def __init__(self, component_id: str, strategy: BaseStrategy, config_version: str = "phase_2_2_frozen"):
        self.component_id = component_id
        self.strategy = strategy
        self.config_version = config_version

    def predict(
        self,
        symbol: str,
        stock_df: pd.DataFrame,
        position_state: int = 0,
        hold_on_neutral: bool = True,
    ) -> UnifiedSpecialistOutput:
        t0 = time.perf_counter()
        try:
            qdf = _format_quant_df(stock_df)
            ts = _to_utc_ts(qdf)
            last_row = qdf.iloc[-1]
            if (
                pd.isna(last_row["close"])
                or pd.isna(last_row["open"])
                or pd.isna(last_row["high"])
                or pd.isna(last_row["low"])
                or float(last_row["close"]) <= 0
                or float(last_row["open"]) <= 0
                or float(last_row["high"]) < float(last_row["low"])
            ):
                return UnifiedSpecialistOutput(
                    component_id=self.component_id,
                    component_type="QUANT",
                    timestamp=ts,
                    symbol=symbol,
                    action=StandardizedAction.ABSTAIN,
                    directional_score=0.0,
                    confidence=0.0,
                    expected_return=None,
                    risk_estimate=None,
                    position_state=position_state,
                    data_quality_status=DataQualityStatus.INVALID_DATA,
                    model_or_config_version=self.config_version,
                    inference_latency=(time.perf_counter() - t0) * 1000.0,
                    diagnostic_metadata={"reason": "invalid_ohlc_on_latest_bar"},
                )
            sig = self.strategy.generate_signal(qdf, symbol=symbol)
            lat_ms = (time.perf_counter() - t0) * 1000.0

            if not sig.valid:
                return UnifiedSpecialistOutput(
                    component_id=self.component_id,
                    component_type="QUANT",
                    timestamp=ts,
                    symbol=symbol,
                    action=StandardizedAction.ABSTAIN,
                    directional_score=0.0,
                    confidence=0.0,
                    expected_return=None,
                    risk_estimate=None,
                    position_state=position_state,
                    data_quality_status=DataQualityStatus.INVALID_DATA,
                    model_or_config_version=self.config_version,
                    inference_latency=lat_ms,
                    diagnostic_metadata={"native_signal": sig.model_dump(mode="json"), "reason": sig.metadata.get("reason", "invalid_signal")},
                )

            if sig.direction == SignalDirection.LONG:
                action = StandardizedAction.BUY if position_state == 0 else StandardizedAction.HOLD
            elif sig.direction == SignalDirection.SHORT:
                action = StandardizedAction.EXIT if position_state == 1 else StandardizedAction.SELL
            else:
                action = StandardizedAction.HOLD if (hold_on_neutral or position_state == 0) else StandardizedAction.EXIT

            return UnifiedSpecialistOutput(
                component_id=self.component_id,
                component_type="QUANT",
                timestamp=sig.timestamp,
                symbol=symbol,
                action=action,
                directional_score=float(np.clip(sig.signed_strength, -1.0, 1.0)),
                confidence=float(np.clip(sig.confidence, 0.0, 1.0)),
                expected_return=float(sig.expected_return),
                risk_estimate=float(sig.estimated_risk),
                position_state=position_state,
                data_quality_status=DataQualityStatus.OK,
                model_or_config_version=self.config_version,
                inference_latency=lat_ms,
                diagnostic_metadata={"native_signal": sig.model_dump(mode="json")},
            )
        except Exception as exc:
            lat_ms = (time.perf_counter() - t0) * 1000.0
            ts = _to_utc_ts(stock_df) if stock_df is not None and not stock_df.empty else datetime.now(timezone.utc)
            return UnifiedSpecialistOutput(
                component_id=self.component_id,
                component_type="QUANT",
                timestamp=ts,
                symbol=symbol,
                action=StandardizedAction.ABSTAIN,
                directional_score=0.0,
                confidence=0.0,
                expected_return=None,
                risk_estimate=None,
                position_state=position_state,
                data_quality_status=DataQualityStatus.INFERENCE_ERROR,
                model_or_config_version=self.config_version,
                inference_latency=lat_ms,
                diagnostic_metadata={"error": str(exc)},
            )


class MLSpecialistAdapter:
    """Wraps a frozen V1 ML Policy into UnifiedSpecialistOutput."""

    _ACTION_MAP = {0: StandardizedAction.HOLD, 1: StandardizedAction.BUY, 2: StandardizedAction.SELL, 3: StandardizedAction.EXIT}

    def __init__(self, component_id: str, code_dir: Path, artifact_dir: Path, m_mod: str, f_mod: str, cls_name: str):
        self.component_id = component_id
        self.code_dir = code_dir
        self.artifact_dir = artifact_dir
        sys.path.insert(0, str(code_dir))
        try:
            mod = __import__(m_mod)
            self.feat_mod = __import__(f_mod)
            self.policy = getattr(mod, cls_name).load(artifact_dir, device="cpu")
        finally:
            if sys.path[0] == str(code_dir):
                sys.path.pop(0)
        self.version = str(self.policy.config.get("version", "1.0.0"))

    def predict(
        self,
        symbol: str,
        stock_df: pd.DataFrame,
        benchmark_df: pd.DataFrame | None,
        position_state: int = 0,
        portfolio_state: dict[str, float] | None = None,
    ) -> UnifiedSpecialistOutput:
        t0 = time.perf_counter()
        ts = _to_utc_ts(stock_df) if stock_df is not None and not stock_df.empty else datetime.now(timezone.utc)
        if benchmark_df is None or benchmark_df.empty:
            return UnifiedSpecialistOutput(
                component_id=self.component_id, component_type="ML", timestamp=ts, symbol=symbol,
                action=StandardizedAction.ABSTAIN, directional_score=0.0, confidence=0.0,
                expected_return=None, risk_estimate=None, position_state=position_state,
                data_quality_status=DataQualityStatus.MISSING_BENCHMARK,
                model_or_config_version=self.version, inference_latency=(time.perf_counter() - t0) * 1000.0,
                diagnostic_metadata={"error": "missing_benchmark"}
            )
        try:
            mdf = _format_ml_df(stock_df)
            bdf = _format_ml_df(benchmark_df)
            min_bars = int(self.feat_mod.WARMUP_BARS + self.policy.seq_len)
            if len(mdf) < min_bars:
                return UnifiedSpecialistOutput(
                    component_id=self.component_id, component_type="ML", timestamp=ts, symbol=symbol,
                    action=StandardizedAction.ABSTAIN, directional_score=0.0, confidence=0.0,
                    expected_return=None, risk_estimate=None, position_state=position_state,
                    data_quality_status=DataQualityStatus.INSUFFICIENT_HISTORY,
                    model_or_config_version=self.version, inference_latency=(time.perf_counter() - t0) * 1000.0,
                    diagnostic_metadata={"n_bars": len(mdf), "required_bars": min_bars}
                )
            kwargs: dict[str, Any] = {"position": int(position_state)}
            ps = portfolio_state or {}
            if self.component_id != "SP-01":
                kwargs["unrealized_pnl"] = float(ps.get("unrealized_pnl", 0.0))
                kwargs["holding_bars"] = int(ps.get("holding_bars", 0))
            if self.component_id == "SP-05":
                kwargs["portfolio_drawdown"] = float(ps.get("portfolio_drawdown", 0.0))
                kwargs["gross_exposure"] = float(ps.get("gross_exposure", 0.0))
                kwargs["position_size"] = float(ps.get("position_size", 0.0))
                kwargs["recent_loss"] = float(ps.get("recent_loss", 0.0))

            state = self.policy.state_from_ohlcv(mdf, bdf, **kwargs)
            out = self.policy.predict(state)
            lat_ms = (time.perf_counter() - t0) * 1000.0

            probs = np.asarray(out["action_probs"], dtype=float)
            if not np.all(np.isfinite(probs)) or abs(float(probs.sum()) - 1.0) > 1e-3:
                raise ValueError(f"Invalid probability output: {probs}")

            act_enum = self._ACTION_MAP[int(out["action"])]
            dir_score = float(np.clip(probs[1] - probs[2], -1.0, 1.0))

            v1_warnings = []
            if self.component_id in ("SP-02", "SP-03", "SP-04"):
                v1_warnings.append("V1_UNADJUSTED_TRAINING_DATA_NOT_ECONOMICALLY_VALIDATED")
            if self.component_id == "SP-03":
                v1_warnings.append("V1_29BAR_SEQUENCE_BOUNDARY_OVERLAP")

            return UnifiedSpecialistOutput(
                component_id=self.component_id,
                component_type="ML",
                timestamp=ts,
                symbol=symbol,
                action=act_enum,
                directional_score=dir_score,
                confidence=float(np.clip(out["confidence"], 0.0, 1.0)),
                expected_return=None,
                risk_estimate=None,
                position_state=position_state,
                data_quality_status=DataQualityStatus.OK,
                model_or_config_version=self.version,
                inference_latency=lat_ms,
                diagnostic_metadata={
                    "v1_data_quality_warnings": v1_warnings,
                    "native_output": {
                        "action": int(out["action"]),
                        "action_name": str(out["action_name"]),
                        "action_probs": [float(x) for x in probs],
                        "entropy": float(out["entropy"]),
                    }
                },
            )
        except Exception as exc:
            lat_ms = (time.perf_counter() - t0) * 1000.0
            return UnifiedSpecialistOutput(
                component_id=self.component_id, component_type="ML", timestamp=ts, symbol=symbol,
                action=StandardizedAction.ABSTAIN, directional_score=0.0, confidence=0.0,
                expected_return=None, risk_estimate=None, position_state=position_state,
                data_quality_status=DataQualityStatus.INFERENCE_ERROR,
                model_or_config_version=self.version, inference_latency=lat_ms,
                diagnostic_metadata={"error": str(exc)}
            )


def build_default_adapters() -> tuple[dict[str, QuantSpecialistAdapter], dict[str, MLSpecialistAdapter]]:
    """Instantiate all 4 frozen Quant adapters and all 5 V1 ML adapters."""
    frozen_path = QUANT_ROOT / "artifacts" / "quant" / "phase_2_2" / "calibration" / "frozen_configs.json"
    strats = StrategyOrchestrator.load_frozen_strategies(frozen_path)
    q_map = {}
    id_map = {
        "momentum_quant_v2_2": "QP-01",
        "mean_reversion_quant_v2_2": "QP-02",
        "trend_quant_v2_2": "QP-03",
        "breakout_quant_v2_2": "QP-04",
    }
    for st in strats:
        qid = id_map[st.strategy_id]
        q_map[qid] = QuantSpecialistAdapter(qid, st)

    ml_specs = [
        ("SP-01", ML_ROOT / "01_momentum", ML_ROOT / "01_momentum/sp01_momentum_artifacts", "sp01_model", "sp01_features", "MomentumPolicy"),
        ("SP-02", ML_ROOT / "02_mean_reversion", ML_ROOT / "02_mean_reversion", "sp02_model", "sp02_features", "MeanReversionPolicy"),
        ("SP-03", ML_ROOT / "03_trend_following", ML_ROOT / "03_trend_following/outputs/sp03_trend_following/indian_market_run_001", "sp03_model", "sp03_features", "TrendFollowingPolicy"),
        ("SP-04", ML_ROOT / "04_breakout", ML_ROOT / "04_breakout/outputs/sp04_breakout_policy/indian_market_run_001", "sp04_model", "sp04_features", "BreakoutPolicy"),
        ("SP-05", ML_ROOT / "05_risk_aware", ML_ROOT / "05_risk_aware/outputs/sp05_conservative_policy/indian_market_run_001", "sp05_model", "sp05_features", "ConservativePolicy"),
    ]
    ml_map = {mid: MLSpecialistAdapter(mid, cdir, adir, mm, fm, cn) for mid, cdir, adir, mm, fm, cn in ml_specs}
    return q_map, ml_map
