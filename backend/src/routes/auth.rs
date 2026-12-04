use axum::{
    extract::State,
    http::{header::SET_COOKIE, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use serde::{Deserialize, Serialize};
use std::time::Instant;

use crate::{
    error::AppError,
    middleware::auth::{
        constant_time_eq, extract_session_cookie, is_authorized, SESSION_COOKIE_NAME,
    },
    state::{AppState, SESSION_TTL},
};

#[derive(Debug, Deserialize)]
pub struct CreateSessionRequest {
    pub api_key: String,
}

#[derive(Debug, Serialize)]
pub struct SessionStatusResponse {
    pub authenticated: bool,
    pub paper_trading_only: bool,
}

fn cookie_flags(state: &AppState) -> &'static str {
    let is_loopback =
        state.config.host == "127.0.0.1" || state.config.host.eq_ignore_ascii_case("localhost");
    if is_loopback {
        "HttpOnly; SameSite=Strict; Path=/"
    } else {
        "HttpOnly; SameSite=Strict; Secure; Path=/"
    }
}

pub async fn create_session_handler(
    State(state): State<AppState>,
    Json(body): Json<CreateSessionRequest>,
) -> Result<Response, AppError> {
    if !constant_time_eq(
        body.api_key.trim().as_bytes(),
        state.config.api_key.as_bytes(),
    ) {
        return Err(AppError::Unauthorized);
    }
    let session_id = format!("{}{}", uuid::Uuid::new_v4(), uuid::Uuid::new_v4());
    let now = Instant::now();
    {
        let mut guard = state.sessions.lock().expect("session lock");
        guard.retain(|_, exp| *exp > now);
        if guard.len() > 256 {
            guard.clear();
        }
        guard.insert(session_id.clone(), now + SESSION_TTL);
    }
    let flags = cookie_flags(&state);
    let max_age = SESSION_TTL.as_secs();
    let cookie = format!("{SESSION_COOKIE_NAME}={session_id}; {flags}; Max-Age={max_age}");
    Ok((
        StatusCode::OK,
        [(SET_COOKIE, cookie)],
        Json(SessionStatusResponse {
            authenticated: true,
            paper_trading_only: state.config.paper_trading_only,
        }),
    )
        .into_response())
}

pub async fn session_status_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Json<SessionStatusResponse> {
    Json(SessionStatusResponse {
        authenticated: is_authorized(&state, &headers),
        paper_trading_only: state.config.paper_trading_only,
    })
}

pub async fn logout_session_handler(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Some(sess_id) = extract_session_cookie(&headers) {
        if let Ok(mut guard) = state.sessions.lock() {
            guard.remove(&sess_id);
        }
    }
    let flags = cookie_flags(&state);
    let expired = format!("{SESSION_COOKIE_NAME}=; {flags}; Max-Age=0");
    (
        StatusCode::OK,
        [(SET_COOKIE, expired)],
        Json(SessionStatusResponse {
            authenticated: false,
            paper_trading_only: state.config.paper_trading_only,
        }),
    )
        .into_response()
}
