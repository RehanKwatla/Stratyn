"""Pydantic response schemas for STRATYN Python Intelligence Service."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from integration.candidate_contract import CandidateSignal

HealthState = Literal["healthy", "degraded", "unavailable", "unverified"]


class DependencyStatus(BaseModel):
    timescaledb: HealthState
    redis: HealthState
    market_lab: HealthState
    tredye_noti: HealthState = "unavailable"


class HealthResponse(BaseModel):
    status: Literal["healthy", "degraded"]
    service: str = "stratyn-intelligence"
    version: str = "0.1.0"
    paper_trading_only: bool = True
    timestamp_utc: datetime
    checks: DependencyStatus


class CandidatesResponse(BaseModel):
    symbol: str
    as_of_utc: datetime
    count: int
    candidates: list[CandidateSignal]
    persisted: bool = False


class RiskResponse(BaseModel):
    symbol: str
    data_timestamp: datetime
    model_version: str
    validity: bool
    volatility_forecast: float | None
    high_vol_prob: float | None
    tail_loss_prob: float | None
    trade_suitability: float | None
    uncertainty: float | None
    risk_classification: Literal["LOW", "ELEVATED", "HIGH", "UNAVAILABLE"]
    non_directional: bool = True


class SelectionResponse(BaseModel):
    symbol: str
    as_of_utc: datetime
    action: Literal["SELECT", "NO_TRADE"]
    selected_candidate: CandidateSignal | None = None
    reason_codes: list[str] = Field(default_factory=list)
    risk_assessment: RiskResponse
    eligible_count: int = 0


class SimulationResponse(BaseModel):
    paper_trading_only: bool = True
    candidate_id: str
    approved: bool
    action_taken: str
    approved_target_weight: float
    risk_reasons: list[str]
    executed: bool
    side: str
    shares_delta: float
    fill_price: float
    cost_paid: float
    execution_status: str
    portfolio_equity: float
    portfolio_cash: float
    portfolio_shares: float
    persisted: bool = False


class MarketDataResponse(BaseModel):
    status: Literal["OK", "STALE_OR_MISSING_DATA"]
    symbol: str
    provider: str
    adjustment_basis: str
    bars_count: int = 0
    latest_bar: dict[str, Any] | None = None
    sector: str | None = None
    industry_factors: dict[str, Any] | None = None
    causal_swings_count: int = 0
    causal_swings: list[dict[str, Any]] = Field(default_factory=list)
    research_context: dict[str, Any] | None = None
    errors: list[str] = Field(default_factory=list)
