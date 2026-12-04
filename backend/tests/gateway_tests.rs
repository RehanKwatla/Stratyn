use std::collections::HashMap;

use axum::{
    body::Body,
    http::{header, Request, StatusCode},
};
use http_body_util::BodyExt;
use serde_json::Value;
use stratyn_backend::{
    build_router,
    config::{AppConfig, ConfigError},
    state::AppState,
};
use tower::ServiceExt;

fn test_config() -> AppConfig {
    AppConfig {
        host: "127.0.0.1".to_string(),
        port: 8080,
        database_url: "postgres://stratyn:stratyn@127.0.0.1:59999/stratyn".to_string(),
        redis_url: "redis://127.0.0.1:59998".to_string(),
        python_intel_url: "http://127.0.0.1:59997".to_string(),
        market_lab_url: "http://127.0.0.1:59996".to_string(),
        api_key: "test-secret-api-key".to_string(),
        paper_trading_only: true,
        frontend_dir: "../frontend".to_string(),
    }
}

async fn response_json(body: Body) -> Value {
    let bytes = body.collect().await.expect("collect body").to_bytes();
    serde_json::from_slice(&bytes).expect("valid json body")
}

#[tokio::test]
async fn test_health_endpoint_returns_expected_json() {
    let app = build_router(AppState::new(test_config()));
    let req = Request::builder()
        .uri("/api/v1/health")
        .body(Body::empty())
        .unwrap();

    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let json = response_json(resp.into_body()).await;
    assert_eq!(json["service"], "stratyn-gateway");
    assert_eq!(json["paper_trading_only"], true);
    assert!(json["version"].is_string());
    assert!(json["timestamp_utc"].is_string());
    assert!(json["checks"]["timescaledb"].is_string());
    assert!(json["checks"]["redis"].is_string());
    assert!(json["checks"]["python_intelligence"].is_string());
    assert!(json["checks"]["market_lab"].is_string());
}

#[tokio::test]
async fn test_health_endpoint_is_public_without_auth() {
    let app = build_router(AppState::new(test_config()));
    let req = Request::builder()
        .uri("/api/v1/health")
        .body(Body::empty())
        .unwrap();

    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
}

#[tokio::test]
async fn test_protected_status_rejects_missing_auth_with_401() {
    let app = build_router(AppState::new(test_config()));
    let req = Request::builder()
        .uri("/api/v1/status")
        .body(Body::empty())
        .unwrap();

    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn test_protected_status_rejects_invalid_bearer_with_401() {
    let app = build_router(AppState::new(test_config()));
    let req = Request::builder()
        .uri("/api/v1/status")
        .header(header::AUTHORIZATION, "Bearer wrong-token")
        .body(Body::empty())
        .unwrap();

    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn test_protected_status_accepts_valid_bearer_with_200() {
    let app = build_router(AppState::new(test_config()));
    let req = Request::builder()
        .uri("/api/v1/status")
        .header(header::AUTHORIZATION, "Bearer test-secret-api-key")
        .body(Body::empty())
        .unwrap();

    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let json = response_json(resp.into_body()).await;
    assert!(json["status"] == "HEALTHY" || json["status"] == "DEGRADED");
    assert_eq!(json["authenticated"], true);
    assert_eq!(json["paper_trading_only"], true);
}

#[test]
fn test_config_rejects_paper_trading_only_false() {
    let mut env_map: HashMap<String, String> = HashMap::new();
    env_map.insert("STRATYN_API_KEY".into(), "abc".into());
    env_map.insert(
        "DATABASE_URL".into(),
        "postgres://u:p@127.0.0.1:5433/db".into(),
    );
    env_map.insert("REDIS_URL".into(), "redis://127.0.0.1:6379".into());
    env_map.insert("PAPER_TRADING_ONLY".into(), "false".into());

    let res = AppConfig::from_map(&env_map);
    assert!(matches!(res, Err(ConfigError::LiveTradingProhibited)));
}

#[test]
fn test_config_fails_safely_when_required_env_missing() {
    let env_map: HashMap<String, String> = HashMap::new();
    let res = AppConfig::from_map(&env_map);
    assert!(matches!(res, Err(ConfigError::MissingVar(_))));
}

#[tokio::test]
async fn test_health_handles_unreachable_dependencies_without_crashing() {
    let app = build_router(AppState::new(test_config()));
    let req = Request::builder()
        .uri("/api/v1/health")
        .body(Body::empty())
        .unwrap();

    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let json = response_json(resp.into_body()).await;
    assert_eq!(json["status"], "degraded");
    assert_eq!(json["checks"]["timescaledb"], "unreachable");
    assert_eq!(json["checks"]["redis"], "unreachable");
}

#[tokio::test]
async fn test_response_includes_request_id_and_structured_error_json() {
    let app = build_router(AppState::new(test_config()));
    let req = Request::builder()
        .uri("/api/v1/status")
        .body(Body::empty())
        .unwrap();

    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    assert!(resp.headers().contains_key("x-request-id"));

    let json = response_json(resp.into_body()).await;
    assert_eq!(json["status"], 401);
    assert_eq!(json["code"], "UNAUTHORIZED");
    assert!(json["message"].is_string());
    assert!(json["timestamp_utc"].is_string());
}

#[test]
fn test_router_and_config_debug_redacts_secrets() {
    let cfg = test_config();
    let debug_str = format!("{:?}", cfg);
    assert!(!debug_str.contains("test-secret-api-key"));
    assert!(debug_str.contains("[REDACTED]"));
}

#[tokio::test]
async fn test_rust_to_python_intel_route_requires_auth_and_circuit_breaks() {
    let app = build_router(AppState::new(test_config()));

    // Must require Bearer auth (never expose Python endpoints publicly)
    let unauth_req = Request::builder()
        .uri("/api/v1/intel/candidates/RELIANCE")
        .body(Body::empty())
        .unwrap();
    let unauth_resp = app.clone().oneshot(unauth_req).await.unwrap();
    assert_eq!(unauth_resp.status(), StatusCode::UNAUTHORIZED);

    // With valid auth and unreachable Python (port 59997), returns 503 ServiceUnavailable cleanly
    let auth_req = Request::builder()
        .uri("/api/v1/intel/candidates/RELIANCE")
        .header(header::AUTHORIZATION, "Bearer test-secret-api-key")
        .body(Body::empty())
        .unwrap();
    let auth_resp = app.oneshot(auth_req).await.unwrap();
    assert_eq!(auth_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
}
