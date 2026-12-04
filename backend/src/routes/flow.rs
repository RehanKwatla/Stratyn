use axum::{
    extract::{Path, Query, State},
    http::HeaderMap,
    Json,
};
use chrono::{DateTime, Utc};
use serde::Deserialize;

use crate::{
    clients::python_intel::{
        validate_symbol, FlowHistoryResponseDto, FlowIntelligenceResponseDto,
        SourceAvailabilityResponseDto,
    },
    error::AppError,
    state::AppState,
};

#[derive(Debug, Deserialize)]
pub struct UniverseQueryParams {
    pub q: Option<String>,
    pub feed_tier: Option<String>,
    pub dominance_side: Option<String>,
    pub page: Option<u32>,
    pub page_size: Option<u32>,
}

pub async fn flow_universe_handler(
    State(state): State<AppState>,
    Query(params): Query<UniverseQueryParams>,
    headers: HeaderMap,
) -> Result<Json<serde_json::Value>, AppError> {
    let page = params.page.unwrap_or(1).max(1);
    let page_size = params.page_size.unwrap_or(50).clamp(1, 100);
    let req_id = correlation_id(&headers);
    let resp = state
        .intel_client
        .get_flow_universe(
            params.q.as_deref(),
            params.feed_tier.as_deref(),
            params.dominance_side.as_deref(),
            page,
            page_size,
            &req_id,
        )
        .await?;
    Ok(Json(resp))
}

#[derive(Debug, Deserialize)]
pub struct FlowHistoryParams {
    pub start: Option<String>,
    pub end: Option<String>,
    pub limit: Option<u32>,
}

fn correlation_id(headers: &HeaderMap) -> String {
    headers
        .get("x-request-id")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string())
        .unwrap_or_else(|| uuid::Uuid::new_v4().to_string())
}

pub async fn flow_symbol_handler(
    State(state): State<AppState>,
    Path(symbol): Path<String>,
    headers: HeaderMap,
) -> Result<Json<FlowIntelligenceResponseDto>, AppError> {
    let canon = validate_symbol(&symbol)?;
    let req_id = correlation_id(&headers);
    let resp = state.intel_client.get_flow(&canon, &req_id).await?;
    Ok(Json(resp))
}

pub async fn flow_history_handler(
    State(state): State<AppState>,
    Path(symbol): Path<String>,
    Query(params): Query<FlowHistoryParams>,
    headers: HeaderMap,
) -> Result<Json<FlowHistoryResponseDto>, AppError> {
    let canon = validate_symbol(&symbol)?;

    let start_dt = match &params.start {
        Some(s) => Some(
            DateTime::parse_from_rfc3339(s)
                .map_err(|_| {
                    AppError::InvalidRequest(
                        "Invalid start timestamp (RFC3339 required)".to_string(),
                    )
                })?
                .with_timezone(&Utc),
        ),
        None => None,
    };
    let end_dt = match &params.end {
        Some(e) => Some(
            DateTime::parse_from_rfc3339(e)
                .map_err(|_| {
                    AppError::InvalidRequest("Invalid end timestamp (RFC3339 required)".to_string())
                })?
                .with_timezone(&Utc),
        ),
        None => None,
    };
    if let (Some(s), Some(e)) = (start_dt, end_dt) {
        if s > e {
            return Err(AppError::InvalidRequest("start must be <= end".to_string()));
        }
    }

    let limit = params.limit.unwrap_or(100);
    if limit == 0 || limit > 500 {
        return Err(AppError::InvalidRequest(
            "limit must be between 1 and 500".to_string(),
        ));
    }

    let req_id = correlation_id(&headers);
    let resp = state
        .intel_client
        .get_flow_history(
            &canon,
            params.start.as_deref(),
            params.end.as_deref(),
            limit,
            &req_id,
        )
        .await?;
    Ok(Json(resp))
}

pub async fn sources_symbol_handler(
    State(state): State<AppState>,
    Path(symbol): Path<String>,
    headers: HeaderMap,
) -> Result<Json<SourceAvailabilityResponseDto>, AppError> {
    let canon = validate_symbol(&symbol)?;
    let req_id = correlation_id(&headers);
    let resp = state.intel_client.get_sources(&canon, &req_id).await?;
    Ok(Json(resp))
}
