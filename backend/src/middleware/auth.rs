use axum::{
    extract::{Request, State},
    http::{
        header::{AUTHORIZATION, COOKIE, HOST, ORIGIN},
        Method,
    },
    middleware::Next,
    response::Response,
};
use std::time::Instant;

use crate::{error::AppError, state::AppState};

pub const SESSION_COOKIE_NAME: &str = "stratyn_session";

/// Extracts `stratyn_session` cookie value from a `Cookie` header.
pub fn extract_session_cookie(headers: &axum::http::HeaderMap) -> Option<String> {
    let raw = headers.get(COOKIE)?.to_str().ok()?;
    for part in raw.split(';') {
        let trimmed = part.trim();
        if let Some(val) = trimmed.strip_prefix(&format!("{SESSION_COOKIE_NAME}=")) {
            if !val.is_empty() {
                return Some(val.to_string());
            }
        }
    }
    None
}

/// Returns true if the request carries a valid `Authorization: Bearer <api_key>` header.
pub fn has_valid_bearer(state: &AppState, headers: &axum::http::HeaderMap) -> bool {
    if let Some(auth_val) = headers.get(AUTHORIZATION).and_then(|v| v.to_str().ok()) {
        if let Some(token) = auth_val.strip_prefix("Bearer ") {
            return constant_time_eq(token.as_bytes(), state.config.api_key.as_bytes());
        }
    }
    false
}

/// Checks if request has a valid Bearer token or non-expired server-side session cookie.
pub fn is_authorized(state: &AppState, headers: &axum::http::HeaderMap) -> bool {
    if has_valid_bearer(state, headers) {
        return true;
    }
    if let Some(sess_id) = extract_session_cookie(headers) {
        if let Ok(mut guard) = state.sessions.lock() {
            let now = Instant::now();
            guard.retain(|_, exp| *exp > now);
            if let Some(exp) = guard.get(&sess_id) {
                if *exp > now {
                    return true;
                }
            }
        }
    }
    false
}

/// Validates that any `Origin` header on state-changing requests matches `Host` or configured host,
/// and rejects cookie-authenticated mutations that omit `Origin` (while preserving Bearer clients).
fn validate_same_origin(state: &AppState, headers: &axum::http::HeaderMap) -> bool {
    let Some(origin_raw) = headers.get(ORIGIN).and_then(|v| v.to_str().ok()) else {
        return has_valid_bearer(state, headers);
    };
    let origin_host_port = origin_raw
        .split_once("://")
        .map(|(_, rest)| rest.split('/').next().unwrap_or(""))
        .unwrap_or(origin_raw);
    if let Some(host_hdr) = headers.get(HOST).and_then(|v| v.to_str().ok()) {
        if origin_host_port.eq_ignore_ascii_case(host_hdr) {
            return true;
        }
    }
    let expected = format!("{}:{}", state.config.host, state.config.port);
    let expected_localhost = format!("localhost:{}", state.config.port);
    origin_host_port.eq_ignore_ascii_case(&expected)
        || origin_host_port.eq_ignore_ascii_case(&expected_localhost)
}

/// Bearer token or HttpOnly session cookie authentication + CSRF Origin check for `/api/v1/*`.
pub async fn require_bearer_auth(
    State(state): State<AppState>,
    request: Request,
    next: Next,
) -> Result<Response, AppError> {
    let method = request.method().clone();
    if matches!(
        method,
        Method::POST | Method::PUT | Method::PATCH | Method::DELETE
    ) && !validate_same_origin(&state, request.headers())
    {
        return Err(AppError::Unauthorized);
    }

    if !is_authorized(&state, request.headers()) {
        return Err(AppError::Unauthorized);
    }
    Ok(next.run(request).await)
}

pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff: u8 = 0;
    for (lhs, rhs) in a.iter().zip(b.iter()) {
        diff |= lhs ^ rhs;
    }
    diff == 0
}
