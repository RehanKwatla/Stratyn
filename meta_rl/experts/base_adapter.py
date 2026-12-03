"""Base adapter interfaces with fail-closed behavior."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import pandas as pd

from meta_rl.experts.schemas import RiskSpecialistOutput, SpecialistOutput


class BaseDirectionalAdapter(ABC):
    specialist_id: str
    expert_type: str
    name: str

    @abstractmethod
    def verify_integrity(self) -> dict[str, Any]:
        ...

    @abstractmethod
    def predict(self, symbol: str, stock_df: pd.DataFrame, bench_df: pd.DataFrame | None = None,
                position_state: int = 0) -> SpecialistOutput:
        ...


class BaseRiskAdapter(ABC):
    specialist_id: str = "SP-05"

    @abstractmethod
    def verify_integrity(self) -> dict[str, Any]:
        ...

    @abstractmethod
    def predict_risk(self, symbol: str, stock_df: pd.DataFrame, bench_df: pd.DataFrame | None = None) -> RiskSpecialistOutput:
        ...
