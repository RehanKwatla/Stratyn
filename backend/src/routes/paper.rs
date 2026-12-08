use axum::{
    extract::{Path, Query, State},
    http::HeaderMap,
    Json,
};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::{clients::python_intel::validate_symbol, error::AppError, state::AppState};

#[derive(Debug, Deserialize)]
pub struct LimitQuery {
    #[serde(default = "default_limit")]
    pub limit: u32,
}

fn default_limit() -> u32 {
    50
}

fn correlation_id(headers: &HeaderMap) -> String {
    headers
        .get("x-request-id")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string())
        .unwrap_or_else(|| uuid::Uuid::new_v4().to_string())
}

pub async fn paper_status_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Value>, AppError> {
    let req_id = correlation_id(&headers);
    Ok(Json(
        state
            .intel_client
            .proxy_get_json("/intel/paper/status", &req_id)
            .await?,
    ))
}

pub async fn paper_portfolio_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Value>, AppError> {
    let req_id = correlation_id(&headers);
    Ok(Json(
        state
            .intel_client
            .proxy_get_json("/intel/paper/portfolio", &req_id)
            .await?,
    ))
}

pub async fn paper_positions_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Value>, AppError> {
    let req_id = correlation_id(&headers);
    Ok(Json(
        state
            .intel_client
            .proxy_get_json("/intel/paper/positions", &req_id)
            .await?,
    ))
}

pub async fn paper_orders_handler(
    State(state): State<AppState>,
    Query(query): Query<LimitQuery>,
    headers: HeaderMap,
) -> Result<Json<Value>, AppError> {
    let req_id = correlation_id(&headers);
    let path = format!("/intel/paper/orders?limit={}", query.limit.clamp(1, 200));
    Ok(Json(
        state.intel_client.proxy_get_json(&path, &req_id).await?,
    ))
}

pub async fn paper_order_detail_handler(
    State(state): State<AppState>,
    Path(order_id): Path<String>,
    headers: HeaderMap,
) -> Result<Json<Value>, AppError> {
    let req_id = correlation_id(&headers);
    let path = format!("/intel/paper/orders/{}", order_id);
    Ok(Json(
        state.intel_client.proxy_get_json(&path, &req_id).await?,
    ))
}

pub async fn paper_fills_handler(
    State(state): State<AppState>,
    Query(query): Query<LimitQuery>,
    headers: HeaderMap,
) -> Result<Json<Value>, AppError> {
    let req_id = correlation_id(&headers);
    let path = format!("/intel/paper/fills?limit={}", query.limit.clamp(1, 200));
    Ok(Json(
        state.intel_client.proxy_get_json(&path, &req_id).await?,
    ))
}

pub async fn paper_trades_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Value>, AppError> {
    let req_id = correlation_id(&headers);
    Ok(Json(
        state
            .intel_client
            .proxy_get_json("/intel/paper/trades", &req_id)
            .await?,
    ))
}

pub async fn paper_performance_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Value>, AppError> {
    let req_id = correlation_id(&headers);
    Ok(Json(
        state
            .intel_client
            .proxy_get_json("/intel/paper/performance", &req_id)
            .await?,
    ))
}

pub async fn paper_market_status_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Value>, AppError> {
    let req_id = correlation_id(&headers);
    Ok(Json(
        state
            .intel_client
            .proxy_get_json("/intel/paper/market-status", &req_id)
            .await?,
    ))
}

pub async fn paper_feed_status_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Value>, AppError> {
    let req_id = correlation_id(&headers);
    Ok(Json(
        state
            .intel_client
            .proxy_get_json("/intel/paper/feed-status", &req_id)
            .await?,
    ))
}

pub async fn paper_start_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Value>, AppError> {
    let req_id = correlation_id(&headers);
    Ok(Json(
        state
            .intel_client
            .proxy_post_json("/intel/paper/start", &json!({}), &req_id)
            .await?,
    ))
}

pub async fn paper_pause_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Value>, AppError> {
    let req_id = correlation_id(&headers);
    Ok(Json(
        state
            .intel_client
            .proxy_post_json("/intel/paper/pause", &json!({}), &req_id)
            .await?,
    ))
}

pub async fn paper_resume_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Value>, AppError> {
    let req_id = correlation_id(&headers);
    Ok(Json(
        state
            .intel_client
            .proxy_post_json("/intel/paper/resume", &json!({}), &req_id)
            .await?,
    ))
}

pub async fn paper_cancel_order_handler(
    State(state): State<AppState>,
    Path(order_id): Path<String>,
    headers: HeaderMap,
) -> Result<Json<Value>, AppError> {
    let req_id = correlation_id(&headers);
    let path = format!("/intel/paper/orders/{}/cancel", order_id);
    Ok(Json(
        state
            .intel_client
            .proxy_post_json(&path, &json!({}), &req_id)
            .await?,
    ))
}

pub async fn paper_execute_decision_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(mut body): Json<Value>,
) -> Result<Json<Value>, AppError> {
    let has_decision_id = body
        .get("decision_id")
        .and_then(|v| v.as_str())
        .map(|s| !s.trim().is_empty())
        .unwrap_or(false);
    let canon_opt = match body.get("symbol").and_then(|v| v.as_str()) {
        Some(sym) => Some(validate_symbol(sym)?),
        None => {
            if !has_decision_id {
                return Err(AppError::InvalidRequest(
                    "Missing decision_id or symbol".to_string(),
                ));
            }
            None
        }
    };
    if let (Some(canon), Some(obj)) = (canon_opt, body.as_object_mut()) {
        obj.insert("symbol".to_string(), Value::String(canon));
    }
    let req_id = correlation_id(&headers);
    Ok(Json(
        state
            .intel_client
            .proxy_post_json("/intel/paper/execute-decision", &body, &req_id)
            .await?,
    ))
}
