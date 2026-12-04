use axum::{
    body::Body,
    http::{header, Request, StatusCode},
};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use stratyn_backend::{build_router, config::AppConfig, state::AppState};
use tower::ServiceExt;

fn test_cfg() -> AppConfig {
    AppConfig {
        host: "127.0.0.1".to_string(),
        port: 8080,
        database_url: "postgres://stratyn:stratyn@127.0.0.1:59999/stratyn".to_string(),
        redis_url: "redis://127.0.0.1:59998".to_string(),
        python_intel_url: "http://127.0.0.1:59997".to_string(),
        market_lab_url: "http://127.0.0.1:59996".to_string(),
        api_key: "h45-session-secret".to_string(),
        paper_trading_only: true,
        frontend_dir: "../frontend".to_string(),
    }
}

#[tokio::test]
async fn test_h45_httponly_session_auth_and_static_serving() {
    let app = build_router(AppState::new(test_cfg()));

    // 1. Unauthenticated session status is false
    let r_sess0 = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/auth/session")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_sess0.status(), StatusCode::OK);
    let b0: Value =
        serde_json::from_slice(&r_sess0.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(b0["authenticated"], false);

    // 2. Wrong API key rejected with 401
    let r_bad = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/auth/session")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({"api_key": "wrong"}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_bad.status(), StatusCode::UNAUTHORIZED);

    // 3. Valid API key issues HttpOnly; SameSite=Strict cookie
    let r_ok = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/auth/session")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({"api_key": "h45-session-secret"}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_ok.status(), StatusCode::OK);
    let set_cookie = r_ok
        .headers()
        .get(header::SET_COOKIE)
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();
    assert!(set_cookie.contains("HttpOnly"));
    assert!(set_cookie.contains("SameSite=Strict"));
    let cookie_pair = set_cookie.split(';').next().unwrap().to_string();

    // 4. Protected /api/v1/status accepts the HttpOnly session cookie
    let r_st = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/status")
                .header(header::COOKIE, &cookie_pair)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_st.status(), StatusCode::OK);

    // 5. Cross-origin CSRF POST with valid cookie must be rejected (401)
    let r_csrf = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/selection/RELIANCE")
                .header(header::COOKIE, &cookie_pair)
                .header(header::ORIGIN, "https://evil.example")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"symbol":"RELIANCE"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_csrf.status(), StatusCode::UNAUTHORIZED);

    // 5b. Cookie-authenticated mutation with missing Origin must be rejected (401)
    let r_missing_origin = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/selection/RELIANCE")
                .header(header::COOKIE, &cookie_pair)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"symbol":"RELIANCE"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_missing_origin.status(), StatusCode::UNAUTHORIZED);

    // 5c. Cookie-authenticated mutation with same-origin Origin passes auth/CSRF (hits mock upstream 503)
    let r_same_origin = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/selection/RELIANCE")
                .header(header::COOKIE, &cookie_pair)
                .header(header::ORIGIN, "http://127.0.0.1:8080")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"symbol":"RELIANCE"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_same_origin.status(), StatusCode::SERVICE_UNAVAILABLE);

    // 5d. Non-browser Bearer mutation without Origin passes auth/CSRF (hits mock upstream 503)
    let r_bearer_no_origin = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/selection/RELIANCE")
                .header(header::AUTHORIZATION, "Bearer h45-session-secret")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"symbol":"RELIANCE"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_bearer_no_origin.status(), StatusCode::SERVICE_UNAVAILABLE);

    // 6. Logout invalidates the session cookie
    let r_out = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/v1/auth/logout")
                .header(header::COOKIE, &cookie_pair)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_out.status(), StatusCode::OK);

    let r_after = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/v1/status")
                .header(header::COOKIE, &cookie_pair)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_after.status(), StatusCode::UNAUTHORIZED);

    // 6. Frontend static pages served cleanly
    for page in [
        "/",
        "/universe.html",
        "/flow.html",
        "/stock.html",
        "/risk.html",
        "/paper.html",
        "/events.html",
        "/sources.html",
        "/lab.html",
        "/sector.html",
        "/smart.html",
    ] {
        let rp = app
            .clone()
            .oneshot(Request::builder().uri(page).body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(rp.status(), StatusCode::OK, "failed serving {page}");
    }
}
