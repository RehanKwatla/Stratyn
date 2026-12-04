pub mod clients;
pub mod config;
pub mod error;
pub mod middleware;
pub mod routes;
pub mod services;
pub mod state;

use axum::{middleware as axum_middleware, routing::get, Router};
use tower_http::{
    request_id::{MakeRequestUuid, PropagateRequestIdLayer, SetRequestIdLayer},
    services::ServeDir,
    trace::TraceLayer,
};

use crate::{
    middleware::auth::require_bearer_auth,
    routes::health::{health_handler, status_handler},
    state::AppState,
};

/// Build the Axum application router with public health, protected API routes,
/// request-id propagation, structured tracing, and static frontend fallback.
pub fn build_router(state: AppState) -> Router {
    let protected_api = Router::new()
        .route("/status", get(status_handler))
        .route_layer(axum_middleware::from_fn_with_state(
            state.clone(),
            require_bearer_auth,
        ));

    let public_api = Router::new().route("/health", get(health_handler));

    let api_routes = Router::new().merge(public_api).merge(protected_api);

    let static_service = ServeDir::new(&state.config.frontend_dir);

    Router::new()
        .nest("/api/v1", api_routes)
        .fallback_service(static_service)
        .with_state(state)
        .layer(PropagateRequestIdLayer::x_request_id())
        .layer(TraceLayer::new_for_http())
        .layer(SetRequestIdLayer::x_request_id(MakeRequestUuid))
}
