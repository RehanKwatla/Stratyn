"""Candidate selection endpoint."""
from __future__ import annotations

from fastapi import APIRouter, Depends

from intelligence_service.dependencies import ServiceContainer, get_container
from intelligence_service.schemas.requests import SelectionRequest
from intelligence_service.schemas.responses import RiskResponse, SelectionResponse

router = APIRouter(prefix="/intel", tags=["selection"])


@router.post("/selection/{symbol}", response_model=SelectionResponse)
def select_candidate(
    symbol: str,
    payload: SelectionRequest,
    container: ServiceContainer = Depends(get_container),
) -> SelectionResponse:
    canon, data_ts, cands, _ = container.engine.generate_candidates(
        symbol=symbol,
        include_market_lab=payload.include_market_lab,
    )
    ra = container.engine.assess_risk(canon)
    ref_ts = payload.as_of or data_ts
    selected, reasons, eligible_count = container.orchestration.select_candidate(
        candidates=cands,
        risk_ctx=ra,
        as_of=ref_ts,
        compatible_horizons=payload.compatible_horizons,
        max_age_seconds=payload.max_age_seconds,
    )
    risk_resp = RiskResponse(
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
    return SelectionResponse(
        symbol=canon,
        as_of_utc=ref_ts,
        action="SELECT" if selected is not None else "NO_TRADE",
        selected_candidate=selected,
        reason_codes=reasons,
        risk_assessment=risk_resp,
        eligible_count=eligible_count,
    )
