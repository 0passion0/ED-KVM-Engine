//! Binary entrypoint for the ED-KVM Rust HTTP engine & OpenAI-compatible proxy.

use std::net::SocketAddr;

use tokio::net::TcpListener;
use tracing::{info, warn};
use tracing_subscriber::EnvFilter;

use edkvm_engine::api::{build_router, AppState};
use edkvm_engine::domain::EdkvmConfig;

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sig) => {
                let _ = sig.recv().await;
            }
            Err(_) => {
                std::future::pending::<()>().await;
            }
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => {},
        () = terminate => {},
    }
}

#[tokio::main]
async fn main() {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    tracing_subscriber::fmt().with_env_filter(filter).init();

    let bind_raw =
        std::env::var("EDKVM_BACKEND_ADDR").unwrap_or_else(|_| "127.0.0.1:8080".to_string());
    let addr: SocketAddr = match bind_raw.parse() {
        Ok(addr) => addr,
        Err(err) => {
            warn!(
                "invalid EDKVM_BACKEND_ADDR '{bind_raw}' ({err}), falling back to 127.0.0.1:8080"
            );
            SocketAddr::from(([127, 0, 0, 1], 8080))
        }
    };

    let config = EdkvmConfig {
        enable_wal: true,
        ..EdkvmConfig::default()
    };
    let (state, _worker) = AppState::new(config, true);
    let app = build_router(state);

    let listener = match TcpListener::bind(addr).await {
        Ok(listener) => listener,
        Err(err) => {
            tracing::error!("failed to bind ED-KVM Rust backend on {addr}: {err}");
            std::process::exit(1);
        }
    };

    info!("ED-KVM Rust backend listening on http://{addr}");
    if let Err(err) = axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
    {
        tracing::error!("ED-KVM backend server terminated with error: {err}");
        std::process::exit(1);
    }
}
