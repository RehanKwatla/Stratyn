"""Pydantic request schemas for STRATYN Python Intelligence Service."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from integration.candidate_contract import CandidateSignal, HorizonType


class SelectionRequest(BaseModel):
    symbol: str = Field(min_length=1)
    as_of: datetime | None = None
    include_market_lab: bool = False
    compatible_horizons: list[HorizonType] | None = None
    max_age_seconds: float = Field(default=86400.0 * 7.0, gt=0.0)


class SimulateRequest(BaseModel):
    candidate: CandidateSignal
    fill_price: float = Field(gt=0.0)
    mark_price: float | None = Field(default=None, gt=0.0)
    initial_capital: float = Field(default=1_000_000.0, gt=0.0)
    current_cash: float | None = Field(default=None, ge=0.0)
    current_shares: float = Field(default=0.0, ge=0.0)
    avg_entry_price: float = Field(default=0.0, ge=0.0)
    holding_bars: int = Field(default=0, ge=0)
    market_bench_dd_60: float = 0.0
    daily_return: float = 0.0
    is_zero_volume: bool = False
    risk_context: dict[str, Any] | None = None
