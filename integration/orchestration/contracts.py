"""Versioned Phase H5 Orchestration Contracts (Schema 1.0.0, UTC-normalized, None-preserving)."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from integration.candidate_contract import CandidateSignal, SourceType

ORCHESTRATION_SCHEMA_VERSION = "1.0.0"

FreshnessState = Literal["VALID", "STALE", "UNAVAILABLE", "INSUFFICIENT", "INVALID"]
EligibilityState = Literal["ELIGIBLE", "EXCLUDED"]
OrchestrationAction = Literal["BUY", "SELL", "HOLD", "NO_TRADE"]


def ensure_utc(dt: datetime | str) -> datetime:
    if isinstance(dt, str):
        parsed = datetime.fromisoformat(dt.replace("Z", "+00:00"))
    elif isinstance(dt, datetime):
        parsed = dt
    else:
        raise ValueError(f"Invalid datetime type: {type(dt).__name__}")
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


class OrchestrationCandidate(BaseModel):
    model_config = ConfigDict(extra="ignore")

    schema_version: str = ORCHESTRATION_SCHEMA_VERSION
    identity_key: str
    candidate: CandidateSignal
    freshness_status: FreshnessState
    eligibility_status: EligibilityState
    rejection_reasons: list[str] = Field(default_factory=list)


class CandidateAggregationResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    schema_version: str = ORCHESTRATION_SCHEMA_VERSION
    symbol: str
    as_of_utc: datetime
    total_raw: int
    total_unique: int
    eligible_count: int
    bullish_count: int
    bearish_count: int
    neutral_count: int
    unavailable_count: int
    source_distribution: dict[str, int] = Field(default_factory=dict)
    strategy_distribution: dict[str, int] = Field(default_factory=dict)
    freshness_distribution: dict[str, int] = Field(default_factory=dict)
    candidates: list[OrchestrationCandidate] = Field(default_factory=list)

    @field_validator("as_of_utc", mode="before")
    @classmethod
    def _utc(cls, v: Any) -> datetime:
        return ensure_utc(v)


class FeatureProvenance(BaseModel):
    source: str
    unit: str
    timestamp_utc: datetime | None = None
    available: bool
    note: str | None = None


class MarketStateSnapshot(BaseModel):
    model_config = ConfigDict(extra="ignore")

    schema_version: str = ORCHESTRATION_SCHEMA_VERSION
    symbol: str
    as_of_utc: datetime
    ltp: float | None = None
    close: float | None = None
    volatility_forecast: float | None = None
    trend_strength: float | None = None
    momentum: float | None = None
    liquidity_volume: float | None = None
    flow_classification: str | None = None
    cvd: float | None = None
    imbalance: float | None = None
    regime: str | None = None
    data_freshness: FreshnessState = "UNAVAILABLE"
    source_availability: dict[str, str] = Field(default_factory=dict)
    feature_provenance: dict[str, FeatureProvenance] = Field(default_factory=dict)

    @field_validator("as_of_utc", mode="before")
    @classmethod
    def _utc(cls, v: Any) -> datetime:
        return ensure_utc(v)


class MetaPolicyRecommendation(BaseModel):
    model_config = ConfigDict(extra="ignore")

    schema_version: str = ORCHESTRATION_SCHEMA_VERSION
    policy_version: str
    observation_dim: int | None = None
    action_space_size: int = 9
    recommended_strategy: str | None = None
    strategy_weights: dict[str, float] = Field(default_factory=dict)
    no_trade_prob: float | None = None
    used_meta_rl: bool = False
    fallback_used: bool = False
    fallback_reason: str | None = None
    valid: bool = False
    validation_errors: list[str] = Field(default_factory=list)


class StrategyConsensusResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    schema_version: str = ORCHESTRATION_SCHEMA_VERSION
    symbol: str
    action: OrchestrationAction
    selected_strategy: str | None = None
    selected_candidate: CandidateSignal | None = None
    contributing_strategies: list[str] = Field(default_factory=list)
    excluded_strategies: dict[str, list[str]] = Field(default_factory=dict)
    strategy_weights: dict[str, float] = Field(default_factory=dict)
    bullish_score: float = 0.0
    bearish_score: float = 0.0
    disagreement_ratio: float = 0.0
    correlation_note: str = "Source-family equal weighting applied to prevent multi-strategy overcounting."
    reason_codes: list[str] = Field(default_factory=list)


class PositionRecord(BaseModel):
    symbol: str
    direction: Literal[1, -1]
    quantity: float = Field(gt=0.0)
    avg_entry_price: float = Field(gt=0.0)
    current_price: float | None = Field(default=None, gt=0.0)
    sector: str | None = None
    holding_bars: int = Field(default=0, ge=0)


class PortfolioStateSnapshot(BaseModel):
    model_config = ConfigDict(extra="ignore")

    schema_version: str = ORCHESTRATION_SCHEMA_VERSION
    snapshot_id: str
    as_of_utc: datetime
    total_value: float = Field(ge=0.0)
    available_capital: float = Field(ge=0.0)
    reserved_capital: float = Field(default=0.0, ge=0.0)
    positions: dict[str, PositionRecord] = Field(default_factory=dict)
    realized_pnl: float = 0.0
    unrealized_pnl: float = 0.0
    portfolio_drawdown: float = Field(default=0.0, ge=0.0, le=1.0)
    valid: bool = True

    @field_validator("as_of_utc", mode="before")
    @classmethod
    def _utc(cls, v: Any) -> datetime:
        return ensure_utc(v)


class PortfolioConstraints(BaseModel):
    model_config = ConfigDict(extra="ignore")

    config_version: str = "1.0.0"
    # Aligned with meta_rl/environment/risk_controller.py RiskConfig defaults
    max_position_weight: float = Field(default=0.95, gt=0.0, le=1.0)
    max_total_exposure: float = Field(default=0.95, gt=0.0, le=1.0)
    max_sector_exposure: float = Field(default=0.40, gt=0.0, le=1.0)
    max_simultaneous_positions: int = Field(default=10, ge=1)
    min_trade_notional: float = Field(default=100.0, ge=0.0)
    allow_short_selling: bool = False
    short_borrow_available: bool = False
    max_adv_participation: float = Field(default=0.05, gt=0.0, le=1.0)


class AllocationResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    schema_version: str = ORCHESTRATION_SCHEMA_VERSION
    decision_id: str
    portfolio_snapshot_id: str
    approved: bool
    proposed_capital: float = 0.0
    proposed_quantity: float = 0.0
    target_weight: float = 0.0
    capital_before: float
    capital_after: float
    constraints_applied: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    config_version: str = "1.0.0"


class OrchestrationDecision(BaseModel):
    model_config = ConfigDict(extra="ignore")

    schema_version: str = ORCHESTRATION_SCHEMA_VERSION
    decision_id: str
    symbol: str
    action: OrchestrationAction
    paper_trading_only: Literal[True] = True
    selected_strategy: str | None = None
    contributing_strategies: list[str] = Field(default_factory=list)
    strategy_weights: dict[str, float] = Field(default_factory=dict)
    consensus: StrategyConsensusResult
    meta_policy: MetaPolicyRecommendation
    allocation: AllocationResult
    sp05_risk_classification: str | None = None
    risk_approved: bool = False
    risk_reasons: list[str] = Field(default_factory=list)
    executed: bool = False
    execution_status: str = "NOT_EXECUTED"
    decision_timestamp_utc: datetime
    data_freshness: FreshnessState
    source_attribution: dict[str, int] = Field(default_factory=dict)
    explanation: str
    inputs_hash: str
    persisted: bool = False


class DecisionAuditRecord(BaseModel):
    model_config = ConfigDict(extra="ignore")

    decision_id: str
    symbol: str
    action: OrchestrationAction
    paper_trading_only: Literal[True] = True
    inputs_hash: str
    policy_version: str
    config_version: str
    decision_json: dict[str, Any]
    created_at_utc: datetime
