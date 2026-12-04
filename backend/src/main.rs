use std::net::SocketAddr;

use stratyn_backend::{build_router, config::AppConfig, state::AppState};
use tokio::net::TcpListener;
use tracing::info;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt, EnvFilter};

#[tokio::main]
async fn main() {
    dotenvy::dotenv().ok();

    tracing_subscriber::registry()
        .with(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("stratyn_backend=info,tower_http=info")),
        )
        .with(tracing_subscriber::fmt::layer().json())
        .init();

    let config = AppConfig::from_env().unwrap_or_else(|err| {
        tracing::error!(error = %err, "Failed to load STRATYN gateway configuration");
        std::process::exit(1);
    });

    let bind_addr: SocketAddr = format!("{}:{}", config.host, config.port)
        .parse()
        .unwrap_or_else(|err| {
            tracing::error!(error = %err, "Invalid bind address");
            std::process::exit(1);
        });

    let state = AppState::new(config);
    let app = build_router(state);

    let listener = TcpListener::bind(bind_addr).await.unwrap_or_else(|err| {
        tracing::error!(error = %err, %bind_addr, "Failed to bind TCP listener");
        std::process::exit(1);
    });

    info!(%bind_addr, paper_trading_only = true, "STRATYN gateway listening");

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .unwrap_or_else(|err| {
            tracing::error!(error = %err, "Gateway server exited with error");
            std::process::exit(1);
        });
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }

    info!("Shutdown signal received, draining STRATYN gateway");
}
