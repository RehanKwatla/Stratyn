"""Standardized typed output contracts for directional experts and SP-05 risk specialist."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

VALID_DIRECTIONAL_ACTIONS = ("BUY", "SELL", "HOLD", "EXIT", "ABSTAIN")

ACTION_SPACE_MAPPING = {
    0: "QP-01",
    1: "QP-02",
    2: "QP-03",
    3: "QP-04",
    4: "SP-01",
    5: "SP-02",
    6: "SP-03",
    7: "SP-04",
    8: "NO_TRADE",
}
EXPERT_TO_ACTION_IDX = {v: k for k, v in ACTION_SPACE_MAPPING.items()}


@dataclass
class SpecialistOutput:
    specialist_id: str
    expert_type: str               # "quant" or "ml_v2"
    name: str
    proposed_action: str           # BUY, SELL, HOLD, EXIT, ABSTAIN
    direction: int                 # +1, -1, 0
    directional_score: float | None = None
    confidence: float | None = None
    expected_return: float | None = None
    uncertainty: float | None = None
    probabilities: dict[str, float] | None = None
    validity: bool = True
    timestamp: str = ""
    source_hash: str = ""
    feature_schema_version: str = ""
    error: str | None = None
    diagnostic_metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> "SpecialistOutput":
        if self.proposed_action not in VALID_DIRECTIONAL_ACTIONS:
            raise ValueError(f"{self.specialist_id}: invalid action {self.proposed_action}")
        if self.directional_score is not None and (not np.isfinite(self.directional_score) or not -1.0 <= self.directional_score <= 1.0):
            raise ValueError(f"{self.specialist_id}: directional_score out of [-1, 1]: {self.directional_score}")
        if self.confidence is not None and (not np.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0):
            raise ValueError(f"{self.specialist_id}: confidence out of [0, 1]: {self.confidence}")
        if self.uncertainty is not None and (not np.isfinite(self.uncertainty) or not 0.0 <= self.uncertainty <= 1.0):
            raise ValueError(f"{self.specialist_id}: uncertainty out of [0, 1]: {self.uncertainty}")
        return self

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RiskSpecialistOutput:
    """Strictly non-directional risk & uncertainty context from SP-05 Conservative ML V2."""
    specialist_id: str = "SP-05"
    downside_risk: float | None = None
    volatility_forecast: float | None = None
    tail_loss_prob: float | None = None
    high_vol_prob: float | None = None
    uncertainty: float | None = None
    trade_suitability: float | None = None
    validity: bool = True
    timestamp: str = ""
    source_hash: str = ""
    feature_schema_version: str = ""
    error: str | None = None
    diagnostic_metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> "RiskSpecialistOutput":
        for k in ("downside_risk", "volatility_forecast", "tail_loss_prob", "high_vol_prob", "uncertainty", "trade_suitability"):
            v = getattr(self, k)
            if v is not None and not np.isfinite(v):
                raise ValueError(f"SP-05: non-finite {k}={v}")
        return self

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
