use axum::{
    extract::{Path, Query, State},
    http::HeaderMap,
    Json,
};
use serde::Deserialize;

use crate::{
    clients::python_intel::{
        validate_symbol, CandidatesResponseDto, MarketDataResponseDto, RiskResponseDto,
        SelectionRequestDto, SelectionResponseDto, SimulationRequestDto, SimulationResponseDto,
    },
    error::AppError,
    state::AppState,
};

#[derive(Debug, Deserialize)]
pub struct CandidatesQuery {
    #[serde(default)]
    pub include_market_lab: bool,
}

fn correlation_id(headers: &HeaderMap) -> String {
    headers
        .get("x-request-id")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string())
        .unwrap_or_else(|| uuid::Uuid::new_v4().to_string())
}

pub async fn intel_candidates_handler(
    State(state): State<AppState>,
    Path(symbol): Path<String>,
    Query(query): Query<CandidatesQuery>,
    headers: HeaderMap,
) -> Result<Json<CandidatesResponseDto>, AppError> {
    let canon = validate_symbol(&symbol)?;
    let req_id = correlation_id(&headers);
    let resp = state
        .intel_client
        .get_candidates(&canon, query.include_market_lab, &req_id)
        .await?;
    Ok(Json(resp))
}

pub async fn intel_risk_handler(
    State(state): State<AppState>,
    Path(symbol): Path<String>,
    headers: HeaderMap,
) -> Result<Json<RiskResponseDto>, AppError> {
    let canon = validate_symbol(&symbol)?;
    let req_id = correlation_id(&headers);
    let resp = state.intel_client.get_risk(&canon, &req_id).await?;
    Ok(Json(resp))
}

pub async fn intel_selection_handler(
    State(state): State<AppState>,
    Path(symbol): Path<String>,
    headers: HeaderMap,
    Json(body): Json<SelectionRequestDto>,
) -> Result<Json<SelectionResponseDto>, AppError> {
    let canon = validate_symbol(&symbol)?;
    let req_id = correlation_id(&headers);
    let resp = state
        .intel_client
        .select_candidate(&canon, &body, &req_id)
        .await?;
    Ok(Json(resp))
}

pub async fn intel_simulate_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<SimulationRequestDto>,
) -> Result<Json<SimulationResponseDto>, AppError> {
    let req_id = correlation_id(&headers);
    let resp = state.intel_client.simulate(&body, &req_id).await?;
    Ok(Json(resp))
}

pub async fn intel_market_handler(
    State(state): State<AppState>,
    Path(symbol): Path<String>,
    headers: HeaderMap,
) -> Result<Json<MarketDataResponseDto>, AppError> {
    let canon = validate_symbol(&symbol)?;
    let req_id = correlation_id(&headers);
    let resp = state.intel_client.get_market_data(&canon, &req_id).await?;
    Ok(Json(resp))
}
