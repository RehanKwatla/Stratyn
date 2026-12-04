"""Candidate generation endpoint."""
from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from intelligence_service.dependencies import ServiceContainer, get_container
from intelligence_service.schemas.responses import CandidatesResponse

router = APIRouter(prefix="/intel", tags=["candidates"])


@router.get("/candidates/{symbol}", response_model=CandidatesResponse)
def get_candidates(
    symbol: str,
    include_market_lab: bool = Query(default=False),
    include_tredye: bool = Query(default=True),
    persist: bool = Query(default=True),
    container: ServiceContainer = Depends(get_container),
) -> CandidatesResponse:
    canon, data_ts, cands, _ = container.engine.generate_candidates(
        symbol=symbol,
        include_market_lab=include_market_lab,
    )
    if include_tredye and container.flow_engine is not None:
        flow_res = container.flow_engine.analyze_symbol(canon, persist=False)
        if flow_res.candidate is not None:
            cands.append(flow_res.candidate)
    persisted = container.storage.persist_candidates(cands) if (persist and cands) else False
    return CandidatesResponse(
        symbol=canon,
        as_of_utc=data_ts,
        count=len(cands),
        candidates=cands,
        persisted=persisted,
    )
