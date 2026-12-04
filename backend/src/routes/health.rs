use axum::{extract::State, http::StatusCode, Json};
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
    pub service: &'static str,
    pub version: &'static str,
    pub paper_trading_only: bool,
    pub authenticated: bool,
    pub timestamp_utc: String,
}

/// Public health endpoint (`GET /api/v1/health`).
///
/// Probes TCP reachability of TimescaleDB, Redis, Python intelligence, and Market Lab
/// with short timeouts so dependency outages never crash or stall the gateway.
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

/// Protected status endpoint (`GET /api/v1/status`) requiring Bearer authentication.
pub async fn status_handler(State(state): State<AppState>) -> (StatusCode, Json<StatusResponse>) {
    let body = StatusResponse {
        status: "ok",
        service: "stratyn-gateway",
        version: env!("CARGO_PKG_VERSION"),
        paper_trading_only: state.config.paper_trading_only,
        authenticated: true,
        timestamp_utc: Utc::now().to_rfc3339(),
    };

    (StatusCode::OK, Json(body))
}
