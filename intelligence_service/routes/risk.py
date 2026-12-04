"""SP-05 Non-Directional Risk Assessment endpoint."""
from __future__ import annotations

from fastapi import APIRouter, Depends

from intelligence_service.dependencies import ServiceContainer, get_container
from intelligence_service.schemas.responses import RiskResponse

router = APIRouter(prefix="/intel", tags=["risk"])


@router.get("/risk/{symbol}", response_model=RiskResponse)
def get_risk(
    symbol: str,
    container: ServiceContainer = Depends(get_container),
) -> RiskResponse:
    ra = container.engine.assess_risk(symbol)
    return RiskResponse(
        symbol=ra.symbol,
        data_timestamp=ra.data_timestamp,
        model_version=ra.model_version,
        validity=ra.validity,
        volatility_forecast=ra.volatility_forecast,
        high_vol_prob=ra.high_vol_prob,
        tail_loss_prob=ra.tail_loss_prob,
        trade_suitability=ra.trade_suitability,
        uncertainty=ra.uncertainty,
        risk_classification=ra.risk_classification,  # type: ignore[arg-type]
        non_directional=True,
    )
