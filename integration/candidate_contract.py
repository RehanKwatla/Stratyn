"""G2 Common Candidate Signal Contract (Pydantic v2, UTC-normalized, None-preserving)."""
from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "1.0.0"

SourceType = Literal["quant", "ml_v2", "market_lab", "tredye_noti"]
HorizonType = Literal["1d", "5d", "10d", "20d", "exit_driven"]
EvaluationStatus = Literal["ELIGIBLE", "INVESTIGATE", "RESTRICTED", "EXCLUDED", "UNVALUATED"]

_SYMBOL_RE = re.compile(r"^[A-Z0-9^._-]{1,32}$")


def _to_utc(dt: datetime | str) -> datetime:
    if isinstance(dt, str):
        parsed = datetime.fromisoformat(dt.replace("Z", "+00:00"))
    elif isinstance(dt, datetime):
        parsed = dt
    else:
        raise ValueError(f"Invalid timestamp type: {type(dt).__name__}")
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


class CandidateSignal(BaseModel):
    """Standardized candidate representation for Quant, ML V2, and Market Lab strategies."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    schema_version: str = Field(default=SCHEMA_VERSION)
    candidate_id: str = Field(min_length=1)
    source_type: SourceType
    strategy_id: str = Field(min_length=1)
    model_version: str = Field(min_length=1)
    symbol: str = Field(min_length=1)
    signal_timestamp: datetime
    data_timestamp: datetime
    direction: Literal[-1, 0, 1]
    prediction_horizon: HorizonType
    validity: bool
    provenance: str = Field(min_length=1)

    # Strictly optional metadata: NEVER convert missing values to 0.0
    signal_strength: float | None = None
    expected_return: float | None = None
    confidence: float | None = None
    uncertainty: float | None = None
    holding_period: int | None = Field(default=None, ge=1)
    stop_price: float | None = Field(default=None, gt=0.0)
    required_features: list[str] | None = None
    evaluation_status: EvaluationStatus | None = None

    @field_validator("symbol")
    @classmethod
    def _validate_symbol(cls, v: str) -> str:
        up = v.strip().upper()
        if not _SYMBOL_RE.match(up):
            raise ValueError(f"Invalid symbol format: {v!r}")
        return up

    @field_validator("signal_timestamp", "data_timestamp", mode="before")
    @classmethod
    def _normalize_utc_ts(cls, v: Any) -> datetime:
        return _to_utc(v)

    @field_validator("signal_strength", "expected_return", "confidence", "uncertainty", "stop_price")
    @classmethod
    def _ensure_finite_optional(cls, v: float | None) -> float | None:
        if v is not None and not math.isfinite(v):
            raise ValueError(f"Optional numeric field must be finite, got {v}")
        return v

    @model_validator(mode="after")
    def _validate_bounds_and_timestamps(self) -> "CandidateSignal":
        if self.confidence is not None and not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence}")
        if self.uncertainty is not None and not (0.0 <= self.uncertainty <= 1.0):
            raise ValueError(f"uncertainty must be in [0, 1], got {self.uncertainty}")
        if self.signal_strength is not None and not (-1.0 <= self.signal_strength <= 1.0):
            raise ValueError(f"signal_strength must be in [-1, 1], got {self.signal_strength}")
        if self.data_timestamp > self.signal_timestamp:
            raise ValueError("data_timestamp cannot be after signal_timestamp")
        return self

    def is_stale(self, reference_time: datetime, max_age_seconds: float) -> bool:
        ref = _to_utc(reference_time)
        return (ref - self.data_timestamp).total_seconds() > max_age_seconds

    def to_deterministic_json(self) -> str:
        payload = self.model_dump(mode="json")
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_json(cls, raw: str) -> "CandidateSignal":
        return cls.model_validate_json(raw)
