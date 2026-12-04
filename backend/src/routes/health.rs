use axum::{extract::State, http::HeaderMap, http::StatusCode, Json};
use chrono::Utc;
use serde::Serialize;

use crate::{clients::probe_tcp_dependency, state::AppState};

#[derive(Debug, Serialize)]
pub struct DependencyChecks {
    pub timescaledb: &'static str,
    pub redis: &'static str,
    pub python_intelligence: &'static str,
    pub market_lab: &'static str,
}

#[derive(Debug, Serialize)]
pub struct HealthResponse {
    pub status: &'static str,
    pub service: &'static str,
    pub version: &'static str,
    pub paper_trading_only: bool,
    pub timestamp_utc: String,
    pub checks: DependencyChecks,
}

#[derive(Debug, Serialize)]
pub struct StatusResponse {
    pub status: &'static str,
    pub gateway: &'static str,
    pub python_intelligence: &'static str,
    pub timescaledb: String,
    pub redis: String,
    pub tredye_noti: String,
    pub service: &'static str,
    pub version: &'static str,
    pub paper_trading_only: bool,
    pub authenticated: bool,
    pub timestamp_utc: String,
}

/// Public health endpoint (`GET /api/v1/health`).
pub async fn health_handler(State(state): State<AppState>) -> (StatusCode, Json<HealthResponse>) {
    let (timescaledb, redis, python_intelligence, market_lab) = tokio::join!(
        probe_tcp_dependency(&state.config.database_url, 250),
        probe_tcp_dependency(&state.config.redis_url, 250),
        probe_tcp_dependency(&state.config.python_intel_url, 250),
        probe_tcp_dependency(&state.config.market_lab_url, 250),
    );

    let overall_status = if timescaledb == "ok" && redis == "ok" {
        "ok"
    } else {
        "degraded"
    };

    let body = HealthResponse {
        status: overall_status,
        service: "stratyn-gateway",
        version: env!("CARGO_PKG_VERSION"),
        paper_trading_only: state.config.paper_trading_only,
        timestamp_utc: Utc::now().to_rfc3339(),
        checks: DependencyChecks {
            timescaledb,
            redis,
            python_intelligence,
            market_lab,
        },
    };

    (StatusCode::OK, Json(body))
}

/// Protected status endpoint (`GET /api/v1/status`) aggregating live Python health.
pub async fn status_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> (StatusCode, Json<StatusResponse>) {
    let req_id = headers
        .get("x-request-id")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string())
        .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());

    match state.intel_client.get_health(&req_id).await {
        Ok(py_health) => {
            let py_status = if py_health.status == "healthy" {
                "HEALTHY"
            } else {
                "DEGRADED"
            };
            let overall = if py_status == "HEALTHY" {
                "HEALTHY"
            } else {
                "DEGRADED"
            };
            (
                StatusCode::OK,
                Json(StatusResponse {
                    status: overall,
                    gateway: "HEALTHY",
                    python_intelligence: py_status,
                    timescaledb: py_health.checks.timescaledb.to_ascii_uppercase(),
                    redis: py_health.checks.redis.to_ascii_uppercase(),
                    tredye_noti: py_health.checks.tredye_noti.to_ascii_uppercase(),
                    service: "stratyn-gateway",
                    version: env!("CARGO_PKG_VERSION"),
                    paper_trading_only: state.config.paper_trading_only
                        && py_health.paper_trading_only,
                    authenticated: true,
                    timestamp_utc: Utc::now().to_rfc3339(),
                }),
            )
        }
        Err(_) => (
            StatusCode::OK,
            Json(StatusResponse {
                status: "DEGRADED",
                gateway: "HEALTHY",
                python_intelligence: "UNAVAILABLE",
                timescaledb: "UNVERIFIED".to_string(),
                redis: "UNVERIFIED".to_string(),
                tredye_noti: "UNVERIFIED".to_string(),
                service: "stratyn-gateway",
                version: env!("CARGO_PKG_VERSION"),
                paper_trading_only: state.config.paper_trading_only,
                authenticated: true,
                timestamp_utc: Utc::now().to_rfc3339(),
            }),
        ),
    }
}
