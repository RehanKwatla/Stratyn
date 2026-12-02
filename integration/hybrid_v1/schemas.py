"""Unified specialist output contract, market context, and Meta-RL state/action schemas for STRATYN Hybrid V1."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StandardizedAction(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"
    EXIT = "EXIT"
    ABSTAIN = "ABSTAIN"


class DataQualityStatus(str, Enum):
    OK = "OK"
    STALE = "STALE"
    INSUFFICIENT_HISTORY = "INSUFFICIENT_HISTORY"
    INVALID_DATA = "INVALID_DATA"
    MISSING_BENCHMARK = "MISSING_BENCHMARK"
    INFERENCE_ERROR = "INFERENCE_ERROR"


class UnifiedSpecialistOutput(BaseModel):
    """Common validated output contract for all 9 STRATYN specialists (4 Quant + 5 ML)."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    component_id: str = Field(..., min_length=1)
    component_type: Literal["QUANT", "ML"]
    timestamp: datetime
    symbol: str = Field(..., min_length=1)
    action: StandardizedAction
    directional_score: float = Field(..., ge=-1.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    expected_return: float | None = Field(default=None)
    risk_estimate: float | None = Field(default=None, ge=0.0)
    position_state: int = Field(..., ge=-1, le=1)
    data_quality_status: DataQualityStatus = DataQualityStatus.OK
    model_or_config_version: str = Field(..., min_length=1)
    inference_latency: float = Field(..., ge=0.0, description="Latency in milliseconds")
    diagnostic_metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("timestamp")
    @classmethod
    def _ensure_utc(cls, v: datetime) -> datetime:
        return v.replace(tzinfo=timezone.utc) if v.tzinfo is None else v.astimezone(timezone.utc)

    @field_validator("directional_score", "confidence", "inference_latency")
    @classmethod
    def _ensure_finite(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("Numeric field must be finite")
        return float(v)

    @field_validator("expected_return", "risk_estimate")
    @classmethod
    def _ensure_opt_finite(cls, v: float | None) -> float | None:
        if v is not None and not math.isfinite(v):
            raise ValueError("Optional numeric field must be finite when provided")
        return float(v) if v is not None else None

    @model_validator(mode="after")
    def _enforce_safety(self) -> "UnifiedSpecialistOutput":
        if self.data_quality_status != DataQualityStatus.OK or self.action == StandardizedAction.ABSTAIN:
            if self.action in (StandardizedAction.BUY, StandardizedAction.SELL):
                raise ValueError("Invalid/abstained output must never emit BUY or SELL")
        if self.action == StandardizedAction.ABSTAIN and abs(self.directional_score) > 1e-12:
            raise ValueError("ABSTAIN output must have directional_score == 0.0")
        return self


class SharedMarketContext(BaseModel):
    """Causal market-level and stock-level context at decision timestamp t."""

    model_config = ConfigDict(extra="forbid")

    symbol: str
    timestamp: datetime
    # Market-level regimes (NIFTY 50)
    market_direction: Literal["Bullish", "Bearish", "Sideways", "Transition"]
    market_volatility: Literal["Low", "Medium", "High"]
    composite_regime: str
    is_transition: bool
    # Stock-level regimes
    trend_strength: Literal["Strong trend", "Weak trend", "No meaningful trend"]
    price_behaviour: Literal["Trending", "Mean-reverting", "Breakout / expansion", "Unstable / transition"]
    liquidity_tier: Literal["High", "Medium", "Low"]
    # Symbol-specific causal context
    last_close: float = Field(..., gt=0.0)
    atr_pct: float | None = Field(default=None, ge=0.0)
    rv_20: float | None = Field(default=None, ge=0.0)
    # Data quality
    data_quality_status: DataQualityStatus = DataQualityStatus.OK
    n_bars: int = Field(..., ge=0)
    stale_bars: int = Field(default=0, ge=0)


class HybridDecisionRecord(BaseModel):
    """Auditable end-to-end decision record from HybridIntelligenceOrchestrator."""

    model_config = ConfigDict(extra="forbid")

    symbol: str
    timestamp: datetime
    fusion_mode: str
    proposed_action: StandardizedAction
    proposed_weight: float
    approved_action: StandardizedAction
    approved_weight: float
    risk_approved: bool
    risk_reasons: list[str] = Field(default_factory=list)
    agreement_ratio: float = Field(..., ge=0.0, le=1.0)
    quant_available: int
    ml_available: int
    directional_ml_available: int = 0
    risk_specialist_assessment: dict[str, Any] = Field(default_factory=dict)
    execution_status: str = "NOT_EXECUTED"
    executed_fill: dict[str, Any] | None = None
    no_trade_reason: str | None = None
    market_context: SharedMarketContext
    specialist_outputs: dict[str, UnifiedSpecialistOutput]


class MetaRLStateContract(BaseModel):
    """Documented state/action interface for future Phase 4 Meta-RL (NOT trained in Phase 3)."""

    model_config = ConfigDict(extra="forbid")

    quant_outputs: dict[str, UnifiedSpecialistOutput]
    ml_outputs: dict[str, UnifiedSpecialistOutput]
    market_context: SharedMarketContext
    portfolio_state: dict[str, float]
    risk_state: dict[str, float]
    specialist_reliability: dict[str, float]
    action_space: list[str] = Field(
        default_factory=lambda: ["SELECT_SPECIALIST", "WEIGHT_SPECIALISTS", "ADJUST_EXPOSURE", "NO_TRADE"]
    )
