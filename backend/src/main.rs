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

/// Load `.env` and `.env.local` prior to spawning worker threads, without overriding existing env vars.
fn load_dotenv_if_present() {
    for rel in [".env", ".env.local"] {
        let Ok(content) = std::fs::read_to_string(rel) else {
            continue;
        };
        for raw_line in content.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((raw_k, raw_v)) = line.split_once('=') else {
                continue;
            };
            let key = raw_k.trim().trim_start_matches("export ").trim();
            if key.is_empty() || std::env::var_os(key).is_some() {
                continue;
            }
            let val = raw_v.trim();
            let unquoted = if (val.starts_with('"') && val.ends_with('"') && val.len() >= 2)
                || (val.starts_with('\'') && val.ends_with('\'') && val.len() >= 2)
            {
                &val[1..val.len() - 1]
            } else {
                val
            };
            std::env::set_var(key, unquoted);
        }
    }
}

fn main() {
    load_dotenv_if_present();
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("failed to build Tokio runtime");
    rt.block_on(async_main());
}

async fn async_main() {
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
        ..EdkvmConfig::from_env_production()
    };
    info!(
        oracle_provider = ?config.oracle_provider,
        openai_model = %config.openai_model,
        enable_l2_sharing = config.enable_l2_global_sharing,
        embedder_configured = !config.embedding_base_url.trim().is_empty(),
        reranker_configured = !config.reranker_base_url.trim().is_empty(),
        "initializing ED-KVM Rust backend"
    );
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
