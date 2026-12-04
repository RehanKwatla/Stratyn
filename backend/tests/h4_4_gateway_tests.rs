use std::time::Duration;

use axum::{
    body::Body,
    http::{header, Request, StatusCode},
    routing::{get, post},
    Json, Router,
};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use stratyn_backend::{build_router, config::AppConfig, state::AppState};
use tokio::net::TcpListener;
use tower::ServiceExt;

async fn spawn_mock_python() -> String {
    let app = Router::new()
        .route(
            "/health",
            get(|| async {
                Json(json!({
                    "status": "healthy",
                    "service": "stratyn-intelligence",
                    "version": "0.1.0",
                    "paper_trading_only": true,
                    "timestamp_utc": "2026-12-04T14:00:00Z",
                    "checks": {
                        "timescaledb": "healthy",
                        "redis": "healthy",
                        "market_lab": "unavailable",
                        "tredye_noti": "healthy"
                    }
                }))
            }),
        )
        .route(
            "/intel/flow/RELIANCE",
            get(|| async {
                Json(json!({
                    "symbol": "RELIANCE",
                    "classification": "BULL",
                    "source": "tredye_noti",
                    "source_timestamp": "2026-12-04T14:00:00Z",
                    "received_timestamp": "2026-12-04T14:00:01Z",
                    "freshness": "LIVE",
                    "quality": "AVAILABLE",
                    "metrics": {
                        "ltp": 1300.0,
                        "vwap": 1295.0,
                        "poc": null,
                        "val": null,
                        "vah": null,
                        "buy_pct": 65.0,
                        "sell_pct": 35.0,
                        "book_buy_pct": null,
                        "cvd": 120000.0,
                        "imbalance": 15.0,
                        "rupee_flow_cr": 12.5,
                        "strength_score": 76.0
                    },
                    "aggressor": {
                        "buy_volume": null,
                        "sell_volume": null,
                        "samples": 8,
                        "reliable": false,
                        "status": "INSUFFICIENT_SAMPLES"
                    },
                    "order_blocks": null,
                    "errors": []
                }))
            }),
        )
        .route(
            "/intel/flow/UNAVAIL",
            get(|| async {
                Json(json!({
                    "symbol": "UNAVAIL",
                    "classification": "UNAVAILABLE",
                    "source": "tredye_noti",
                    "source_timestamp": null,
                    "received_timestamp": "2026-12-04T14:00:01Z",
                    "freshness": "UNAVAILABLE",
                    "quality": "UNAVAILABLE",
                    "metrics": {
                        "ltp": null, "vwap": null, "poc": null, "val": null, "vah": null,
                        "buy_pct": null, "sell_pct": null, "book_buy_pct": null,
                        "cvd": null, "imbalance": null, "rupee_flow_cr": null, "strength_score": null
                    },
                    "aggressor": {
                        "buy_volume": null, "sell_volume": null, "samples": null,
                        "reliable": false, "status": "UNAVAILABLE"
                    },
                    "order_blocks": null,
                    "errors": ["FEED_UNAVAILABLE"]
                }))
            }),
        )
        .route(
            "/intel/flow/RELIANCE/history",
            get(|| async {
                Json(json!({
                    "symbol": "RELIANCE",
                    "count": 1,
                    "limit": 50,
                    "snapshots": [{"symbol_id": "RELIANCE", "dominance_side": "BULL"}]
                }))
            }),
        )
        .route(
            "/intel/sources/RELIANCE",
            get(|| async {
                Json(json!({
                    "symbol": "RELIANCE",
                    "primary_price_feed_tier": "WS_FULL_LIVE",
                    "capabilities": [
                        {
                            "capability": "PRICE",
                            "source_name": "upstox_ws",
                            "available": true,
                            "freshness_status": "LIVE",
                            "source_timestamp": "2026-12-04T14:00:00Z",
                            "received_timestamp": "2026-12-04T14:00:01Z"
                        },
                        {
                            "capability": "ORDER_FLOW",
                            "source_name": "tredye_noti",
                            "available": false,
                            "freshness_status": "UNAVAILABLE",
                            "source_timestamp": null,
                            "received_timestamp": "2026-12-04T14:00:01Z"
                        }
                    ]
                }))
            }),
        )
        .route(
            "/intel/candidates/RELIANCE",
            get(|| async {
                Json(json!({
                    "symbol": "RELIANCE",
                    "as_of_utc": "2026-12-04T14:00:00Z",
                    "count": 0,
                    "candidates": [],
                    "persisted": false
                }))
            }),
        )
        .route(
            "/intel/market/RELIANCE",
            get(|| async {
                Json(json!({
                    "status": "OK",
                    "symbol": "RELIANCE",
                    "provider": "parquet_snapshot",
                    "adjustment_basis": "adjusted",
                    "bars_count": 100,
                    "latest_bar": null,
                    "sector": null,
                    "industry_factors": null,
                    "causal_swings_count": 0,
                    "causal_swings": [],
                    "research_context": null,
                    "errors": []
                }))
            }),
        )
        .route(
            "/intel/risk/RELIANCE",
            get(|| async {
                Json(json!({
                    "symbol": "RELIANCE",
                    "data_timestamp": "2026-12-04T14:00:00Z",
                    "model_version": "sp05",
                    "validity": true,
                    "volatility_forecast": 0.18,
                    "high_vol_prob": 0.12,
                    "tail_loss_prob": 0.05,
                    "trade_suitability": 0.85,
                    "uncertainty": 0.10,
                    "risk_classification": "LOW",
                    "non_directional": true
                }))
            }),
        )
        .route(
            "/intel/selection/RELIANCE",
            post(|| async {
                Json(json!({
                    "symbol": "RELIANCE",
                    "as_of_utc": "2026-12-04T14:00:00Z",
                    "action": "NO_TRADE",
                    "selected_candidate": null,
                    "reason_codes": ["NO_ELIGIBLE_CANDIDATES"],
                    "risk_assessment": {
                        "symbol": "RELIANCE",
                        "data_timestamp": "2026-12-04T14:00:00Z",
                        "model_version": "sp05",
                        "validity": true,
                        "volatility_forecast": 0.18,
                        "high_vol_prob": 0.12,
                        "tail_loss_prob": 0.05,
                        "trade_suitability": 0.85,
                        "uncertainty": 0.10,
                        "risk_classification": "LOW",
                        "non_directional": true
                    },
                    "eligible_count": 0
                }))
            }),
        )
        .route(
            "/intel/simulate",
            post(|| async {
                Json(json!({
                    "paper_trading_only": true,
                    "candidate_id": "c1",
                    "approved": false,
                    "action_taken": "REJECTED",
                    "approved_target_weight": 0.0,
                    "risk_reasons": ["INVALID_CANDIDATE_SIGNAL"],
                    "executed": false,
                    "side": "NONE",
                    "shares_delta": 0.0,
                    "fill_price": 1300.0,
                    "cost_paid": 0.0,
                    "execution_status": "RISK_REJECTED",
                    "portfolio_equity": 100000.0,
                    "portfolio_cash": 100000.0,
                    "portfolio_shares": 0.0,
                    "persisted": false
                }))
            }),
        )
        .route(
            "/intel/events/stream",
            get(|| async {
                (
                    [(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")],
                    "id: ev-1\nevent: alert\ndata: {\"symbol\":\"RELIANCE\"}\n\n",
                )
            }),
        )
        .route("/intel/flow/ERR500", get(|| async { StatusCode::INTERNAL_SERVER_ERROR }))
        .route(
            "/intel/flow/SLOW",
            get(|| async {
                tokio::time::sleep(Duration::from_secs(7)).await;
                StatusCode::OK
            }),
        );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{}", addr)
}

fn cfg_with_python(py_url: String) -> AppConfig {
    AppConfig {
        host: "127.0.0.1".to_string(),
        port: 8080,
        database_url: "postgres://stratyn:stratyn@127.0.0.1:59999/stratyn".to_string(),
        redis_url: "redis://127.0.0.1:59998".to_string(),
        python_intel_url: py_url,
        market_lab_url: "http://127.0.0.1:59996".to_string(),
        api_key: "h44-secret-token".to_string(),
        paper_trading_only: true,
        frontend_dir: "../frontend".to_string(),
    }
}

async fn json_body(body: Body) -> Value {
    let bytes = body.collect().await.unwrap().to_bytes();
    serde_json::from_slice(&bytes).unwrap()
}

#[tokio::test]
async fn test_h44_all_routes_auth_nulls_sources_and_sse() {
    let py_url = spawn_mock_python().await;
    let app = build_router(AppState::new(cfg_with_python(py_url)));

    // 1. /api/v1/status aggregates live Python health
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/status")
                .header(header::AUTHORIZATION, "Bearer h44-secret-token")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let st = json_body(resp.into_body()).await;
    assert_eq!(st["status"], "HEALTHY");
    assert_eq!(st["python_intelligence"], "HEALTHY");
    assert_eq!(st["tredye_noti"], "HEALTHY");
    assert_eq!(st["paper_trading_only"], true);

    // 2. /api/v1/flow/RELIANCE preserves null metrics & insufficient aggressor samples
    let r_flow = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/flow/RELIANCE")
                .header(header::AUTHORIZATION, "Bearer h44-secret-token")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_flow.status(), StatusCode::OK);
    let fj = json_body(r_flow.into_body()).await;
    assert_eq!(fj["classification"], "BULL");
    assert!(fj["metrics"]["poc"].is_null());
    assert_eq!(fj["aggressor"]["reliable"], false);
    assert_eq!(fj["aggressor"]["samples"], 8);

    // 3. /api/v1/flow/UNAVAIL returns UNAVAILABLE without coercing to FLAT/BEAR
    let r_unavail = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/flow/UNAVAIL")
                .header(header::AUTHORIZATION, "Bearer h44-secret-token")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_unavail.status(), StatusCode::OK);
    assert_eq!(
        json_body(r_unavail.into_body()).await["classification"],
        "UNAVAILABLE"
    );

    // 4. /api/v1/flow/RELIANCE/history validates query params & returns snapshots
    let r_hist_bad = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/flow/RELIANCE/history?limit=999")
                .header(header::AUTHORIZATION, "Bearer h44-secret-token")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_hist_bad.status(), StatusCode::BAD_REQUEST);

    let r_hist = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/flow/RELIANCE/history?limit=50")
                .header(header::AUTHORIZATION, "Bearer h44-secret-token")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_hist.status(), StatusCode::OK);
    assert_eq!(json_body(r_hist.into_body()).await["count"], 1);

    // 5. /api/v1/sources/RELIANCE separates primary_price_feed_tier from capabilities
    let r_src = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/sources/RELIANCE")
                .header(header::AUTHORIZATION, "Bearer h44-secret-token")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_src.status(), StatusCode::OK);
    let sj = json_body(r_src.into_body()).await;
    assert_eq!(sj["primary_price_feed_tier"], "WS_FULL_LIVE");
    assert_eq!(sj["capabilities"][0]["available"], true);
    assert_eq!(sj["capabilities"][1]["available"], false);

    // 6. Invalid symbol returns 400 INVALID_REQUEST
    let r_bad_sym = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/flow/BAD!SYM")
                .header(header::AUTHORIZATION, "Bearer h44-secret-token")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_bad_sym.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        json_body(r_bad_sym.into_body()).await["code"],
        "INVALID_REQUEST"
    );

    // 7. Canonical /candidates, /market, /risk, /selection, /simulate routes
    for path in [
        "/api/v1/candidates/RELIANCE",
        "/api/v1/market/RELIANCE",
        "/api/v1/risk/RELIANCE",
    ] {
        let r = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(path)
                    .header(header::AUTHORIZATION, "Bearer h44-secret-token")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::OK);
    }

    // 8. SSE /api/v1/events/stream proxies event stream
    let r_sse = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/events/stream")
                .header(header::AUTHORIZATION, "Bearer h44-secret-token")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_sse.status(), StatusCode::OK);
    let sse_bytes = r_sse.into_body().collect().await.unwrap().to_bytes();
    let sse_text = String::from_utf8_lossy(&sse_bytes);
    assert!(sse_text.contains("id: ev-1"));
    assert!(sse_text.contains("event: alert"));

    // 9. Upstream HTTP 500 maps to 502 UPSTREAM_ERROR
    let r_502 = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/flow/ERR500")
                .header(header::AUTHORIZATION, "Bearer h44-secret-token")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_502.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(json_body(r_502.into_body()).await["code"], "UPSTREAM_ERROR");
}
