pub mod clients;
pub mod config;
pub mod error;
pub mod middleware;
pub mod routes;
pub mod services;
pub mod state;

use axum::{
    middleware as axum_middleware,
    routing::{get, post},
    Router,
};
use tower_http::{
    request_id::{MakeRequestUuid, PropagateRequestIdLayer, SetRequestIdLayer},
    services::ServeDir,
    trace::TraceLayer,
};

use crate::{
    middleware::auth::require_bearer_auth,
    routes::{
        auth::{create_session_handler, logout_session_handler, session_status_handler},
        events::events_stream_handler,
        flow::{
            flow_history_handler, flow_symbol_handler, flow_universe_handler,
            sources_symbol_handler,
        },
        health::{health_handler, status_handler},
        intel::{
            intel_candidates_handler, intel_market_handler, intel_risk_handler,
            intel_selection_handler, intel_simulate_handler,
        },
        orchestration::{
            orchestration_decide_handler, orchestration_decision_by_id_handler,
            orchestration_decisions_handler, orchestration_portfolio_handler,
            orchestration_status_handler,
        },
        paper::{
            paper_cancel_order_handler, paper_execute_decision_handler, paper_feed_status_handler,
            paper_fills_handler, paper_market_status_handler, paper_order_detail_handler,
            paper_orders_handler, paper_pause_handler, paper_performance_handler,
            paper_portfolio_handler, paper_positions_handler, paper_resume_handler,
            paper_start_handler, paper_status_handler, paper_trades_handler,
        },
    },
    state::AppState,
};

/// Build the Axum application router with public health, protected API routes,
/// request-id propagation, structured tracing, and static frontend fallback.
pub fn build_router(state: AppState) -> Router {
    let protected_api = Router::new()
        .route("/status", get(status_handler))
        // Canonical H4.4 / H4.5 routes
        .route("/flow/universe", get(flow_universe_handler))
        .route("/flow/:symbol", get(flow_symbol_handler))
        .route("/flow/:symbol/history", get(flow_history_handler))
        .route("/sources/:symbol", get(sources_symbol_handler))
        .route("/candidates/:symbol", get(intel_candidates_handler))
        .route("/market/:symbol", get(intel_market_handler))
        .route("/risk/:symbol", get(intel_risk_handler))
        .route("/selection/:symbol", post(intel_selection_handler))
        .route("/simulate", post(intel_simulate_handler))
        .route("/events/stream", get(events_stream_handler))
        // H5 Orchestration routes
        .route("/orchestration/decide", post(orchestration_decide_handler))
        .route("/orchestration/status", get(orchestration_status_handler))
        .route(
            "/orchestration/decisions",
            get(orchestration_decisions_handler),
        )
        .route(
            "/orchestration/decisions/:decision_id",
            get(orchestration_decision_by_id_handler),
        )
        .route(
            "/orchestration/portfolio",
            get(orchestration_portfolio_handler),
        )
        // H6 Live Paper Trading routes
        .route("/paper/status", get(paper_status_handler))
        .route("/paper/portfolio", get(paper_portfolio_handler))
        .route("/paper/positions", get(paper_positions_handler))
        .route("/paper/orders", get(paper_orders_handler))
        .route("/paper/orders/:order_id", get(paper_order_detail_handler))
        .route(
            "/paper/orders/:order_id/cancel",
            post(paper_cancel_order_handler),
        )
        .route("/paper/fills", get(paper_fills_handler))
        .route("/paper/trades", get(paper_trades_handler))
        .route("/paper/performance", get(paper_performance_handler))
        .route("/paper/market-status", get(paper_market_status_handler))
        .route("/paper/feed-status", get(paper_feed_status_handler))
        .route("/paper/start", post(paper_start_handler))
        .route("/paper/pause", post(paper_pause_handler))
        .route("/paper/resume", post(paper_resume_handler))
        .route(
            "/paper/execute-decision",
            post(paper_execute_decision_handler),
        )
        // Backward-compatible H3 aliases
        .route("/intel/candidates/:symbol", get(intel_candidates_handler))
        .route("/intel/risk/:symbol", get(intel_risk_handler))
        .route("/intel/selection/:symbol", post(intel_selection_handler))
        .route("/intel/simulate", post(intel_simulate_handler))
        .route("/intel/market/:symbol", get(intel_market_handler))
        .route_layer(axum_middleware::from_fn_with_state(
            state.clone(),
            require_bearer_auth,
        ));

    let public_api = Router::new()
        .route("/health", get(health_handler))
        .route(
            "/auth/session",
            get(session_status_handler).post(create_session_handler),
        )
        .route("/auth/logout", post(logout_session_handler));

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
