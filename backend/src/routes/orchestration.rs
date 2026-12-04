use axum::{
    extract::{Path, Query, State},
    http::HeaderMap,
    Json,
};
use serde::Deserialize;
use serde_json::Value;

use crate::{clients::python_intel::validate_symbol, error::AppError, state::AppState};

#[derive(Debug, Deserialize)]
pub struct DecisionsQuery {
    #[serde(default = "default_limit")]
    pub limit: u32,
}

fn default_limit() -> u32 {
    25
}

fn correlation_id(headers: &HeaderMap) -> String {
    headers
        .get("x-request-id")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string())
        .unwrap_or_else(|| uuid::Uuid::new_v4().to_string())
}

pub async fn orchestration_decide_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(mut body): Json<Value>,
) -> Result<Json<Value>, AppError> {
    let sym = body
        .get("symbol")
        .and_then(|v| v.as_str())
        .ok_or_else(|| AppError::InvalidRequest("Missing symbol".to_string()))?;
    let canon = validate_symbol(sym)?;
    if let Some(obj) = body.as_object_mut() {
        obj.insert("symbol".to_string(), Value::String(canon));
    }
    let req_id = correlation_id(&headers);
    let resp = state
        .intel_client
        .orchestration_decide(&body, &req_id)
        .await?;
    Ok(Json(resp))
}

pub async fn orchestration_status_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Value>, AppError> {
    let req_id = correlation_id(&headers);
    let resp = state.intel_client.orchestration_status(&req_id).await?;
    Ok(Json(resp))
}

pub async fn orchestration_decisions_handler(
    State(state): State<AppState>,
    Query(query): Query<DecisionsQuery>,
    headers: HeaderMap,
) -> Result<Json<Value>, AppError> {
    let req_id = correlation_id(&headers);
    let resp = state
        .intel_client
        .orchestration_decisions(query.limit.clamp(1, 200), &req_id)
        .await?;
    Ok(Json(resp))
}

pub async fn orchestration_decision_by_id_handler(
    State(state): State<AppState>,
    Path(decision_id): Path<String>,
    headers: HeaderMap,
) -> Result<Json<Value>, AppError> {
    let req_id = correlation_id(&headers);
    let resp = state
        .intel_client
        .orchestration_decision_by_id(&decision_id, &req_id)
        .await?;
    Ok(Json(resp))
}

pub async fn orchestration_portfolio_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Value>, AppError> {
    let req_id = correlation_id(&headers);
    let resp = state.intel_client.orchestration_portfolio(&req_id).await?;
    Ok(Json(resp))
}
