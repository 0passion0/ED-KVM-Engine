//! Binary entrypoint for the ED-KVM Rust HTTP engine & OpenAI-compatible proxy.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use tokio::net::TcpListener;
use tracing::{error, info, warn};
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

struct ManagedModelChildren(Vec<Child>);

impl ManagedModelChildren {
    fn shutdown_all(&mut self) {
        for mut child in self.0.drain(..) {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Drop for ManagedModelChildren {
    fn drop(&mut self) {
        self.shutdown_all();
    }
}

fn is_loopback_endpoint(raw_url: &str) -> bool {
    let Ok(parsed) = reqwest::Url::parse(raw_url.trim()) else {
        return false;
    };
    matches!(
        parsed.host_str().map(|h| h.to_ascii_lowercase()).as_deref(),
        Some("127.0.0.1" | "localhost" | "::1" | "[::1]" | "0.0.0.0")
    )
}

fn endpoint_port(raw_url: &str, default_port: u16) -> u16 {
    reqwest::Url::parse(raw_url.trim())
        .ok()
        .and_then(|u| u.port_or_known_default())
        .unwrap_or(default_port)
}

fn origin_healthz_url(raw_url: &str) -> Option<String> {
    let parsed = reqwest::Url::parse(raw_url.trim()).ok()?;
    let host = parsed.host_str()?;
    let port_suffix = parsed.port().map(|p| format!(":{p}")).unwrap_or_default();
    Some(format!("{}://{host}{port_suffix}/healthz", parsed.scheme()))
}

fn resolve_benchmark_script(script_name: &str) -> Option<(PathBuf, PathBuf)> {
    let cwd = std::env::current_dir().ok()?;
    let direct = cwd.join("benchmarks").join(script_name);
    if direct.is_file() {
        return Some((cwd, direct));
    }
    if let Some(parent) = cwd.parent() {
        let up = parent.join("benchmarks").join(script_name);
        if up.is_file() {
            return Some((parent.to_path_buf(), up));
        }
    }
    None
}

struct ModelServiceSpec<'a> {
    role: &'a str,
    model: &'a str,
    base_url: &'a str,
    script_name: &'a str,
    default_port: u16,
    port_env_key: &'a str,
    extra_envs: &'a [(&'a str, String)],
    auto_start: bool,
}

async fn ensure_single_model_endpoint(
    client: &reqwest::Client,
    spec: ModelServiceSpec<'_>,
) -> Result<Option<Child>, String> {
    let ModelServiceSpec {
        role,
        model,
        base_url,
        script_name,
        default_port,
        port_env_key,
        extra_envs,
        auto_start,
    } = spec;
    let trimmed = base_url.trim();
    if trimmed.is_empty() {
        return Err(format!(
            "{role} ({model}) endpoint is empty; both BAAI/bge-m3 and BAAI/bge-reranker-v2-m3 must be configured and running."
        ));
    }

    let is_local = is_loopback_endpoint(trimmed);
    let probe_url = origin_healthz_url(trimmed).unwrap_or_else(|| trimmed.to_string());

    if !is_local {
        info!(role, model, url = %trimmed, "using remote model endpoint");
        for attempt in 1..=2 {
            if client.get(&probe_url).send().await.is_ok()
                || client.get(trimmed).send().await.is_ok()
            {
                return Ok(None);
            }
            if attempt < 2 {
                tokio::time::sleep(Duration::from_millis(400)).await;
            }
        }
        return Err(format!(
            "Remote {role} ({model}) service at '{trimmed}' is unreachable."
        ));
    }

    if let Ok(resp) = client.get(&probe_url).send().await {
        if resp.status().is_success() {
            info!(role, model, url = %trimmed, "local model service already healthy");
            return Ok(None);
        }
    }

    if !auto_start {
        return Err(format!(
            "Required local {role} ({model}) service at '{trimmed}' is not running. Start `node benchmarks/{script_name}` first or set EDKVM_AUTO_START_MODELS=true."
        ));
    }

    let (work_dir, script_path) = resolve_benchmark_script(script_name).ok_or_else(|| {
        format!(
            "Unable to locate benchmarks/{script_name} from current directory to auto-start {role} ({model})."
        )
    })?;
    let port = endpoint_port(trimmed, default_port);
    let node_bin = std::env::var("NODE_BINARY")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| "node".to_string());

    info!(role, model, port, script = %script_path.display(), "starting local model service");
    let mut cmd = Command::new(&node_bin);
    cmd.arg(&script_path)
        .current_dir(&work_dir)
        .env(port_env_key, port.to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());
    for (k, v) in extra_envs {
        cmd.env(k, v);
    }
    let mut child = cmd
        .spawn()
        .map_err(|err| format!("Failed to spawn local {role} ({model}) via '{node_bin}': {err}"))?;

    let deadline = Instant::now() + Duration::from_secs(180);
    while Instant::now() < deadline {
        if let Ok(Some(status)) = child.try_wait() {
            return Err(format!(
                "Local {role} ({model}) service exited prematurely with status {status}"
            ));
        }
        if let Ok(resp) = client.get(&probe_url).send().await {
            if resp.status().is_success() {
                info!(role, model, url = %trimmed, "local model service ready");
                return Ok(Some(child));
            }
        }
        tokio::time::sleep(Duration::from_millis(300)).await;
    }

    let _ = child.kill();
    let _ = child.wait();
    Err(format!(
        "Timed out waiting for local {role} ({model}) service on {probe_url}"
    ))
}

async fn ensure_required_model_endpoints(
    config: &EdkvmConfig,
) -> Result<ManagedModelChildren, String> {
    let skip_preflight = std::env::var("EDKVM_SKIP_MODEL_PREFLIGHT")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"));
    if skip_preflight {
        warn!("EDKVM_SKIP_MODEL_PREFLIGHT=true: skipping startup check for embedding/reranker services");
        return Ok(ManagedModelChildren(Vec::new()));
    }

    let auto_start = !std::env::var("EDKVM_AUTO_START_MODELS")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no"));

    let reranker_mode = std::env::var("RERANKER_MODE")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| "ce_only".to_string());

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(3))
        .build()
        .map_err(|err| format!("failed to build model preflight HTTP client: {err}"))?;

    let reranker_envs = [("RERANKER_MODE", reranker_mode)];
    let (embed_res, rerank_res) = tokio::join!(
        ensure_single_model_endpoint(
            &client,
            ModelServiceSpec {
                role: "Embedding",
                model: &config.embedding_model,
                base_url: &config.embedding_base_url,
                script_name: "local_bge_m3_server.mjs",
                default_port: 18090,
                port_env_key: "EMBED_PORT",
                extra_envs: &[],
                auto_start,
            },
        ),
        ensure_single_model_endpoint(
            &client,
            ModelServiceSpec {
                role: "Reranker",
                model: &config.reranker_model,
                base_url: &config.reranker_base_url,
                script_name: "local_onnx_reranker_server.mjs",
                default_port: 18091,
                port_env_key: "RERANKER_PORT",
                extra_envs: &reranker_envs,
                auto_start,
            },
        ),
    );

    let mut children = Vec::new();
    match (embed_res, rerank_res) {
        (Ok(e), Ok(r)) => {
            if let Some(c) = e {
                children.push(c);
            }
            if let Some(c) = r {
                children.push(c);
            }
            Ok(ManagedModelChildren(children))
        }
        (mut e_res, mut r_res) => {
            if let Ok(Some(ref mut c)) = e_res {
                let _ = c.kill();
                let _ = c.wait();
            }
            if let Ok(Some(ref mut c)) = r_res {
                let _ = c.kill();
                let _ = c.wait();
            }
            let err_msg = e_res
                .err()
                .or_else(|| r_res.err())
                .unwrap_or_else(|| "unknown model startup error".to_string());
            Err(err_msg)
        }
    }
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

    let config = EdkvmConfig::from_env_production();
    let mut managed_models = match ensure_required_model_endpoints(&config).await {
        Ok(children) => children,
        Err(err) => {
            error!("{err}");
            std::process::exit(1);
        }
    };

    info!(
        oracle_provider = ?config.oracle_provider,
        openai_model = %config.openai_model,
        encoding_mode = %config.encoding_mode.as_str(),
        enable_l2_sharing = config.enable_l2_global_sharing,
        enable_dag_partial_hit = config.enable_dag_partial_hit,
        enable_semantic_singleflight = config.enable_semantic_singleflight,
        enable_cost_aware_roi_gate = config.enable_cost_aware_roi_gate,
        enable_counterfactual_audit = config.enable_counterfactual_near_miss_audit,
        embedding_model = %config.embedding_model,
        embedding_base_url = %config.embedding_base_url,
        reranker_model = %config.reranker_model,
        reranker_base_url = %config.reranker_base_url,
        sqlite_path = %config.sqlite_path,
        "initializing ED-KVM Rust backend (strongest mode)"
    );
    let (state, _worker) = AppState::new(config, true);
    let app = build_router(state);

    let listener = match TcpListener::bind(addr).await {
        Ok(listener) => listener,
        Err(err) => {
            tracing::error!("failed to bind ED-KVM Rust backend on {addr}: {err}");
            managed_models.shutdown_all();
            std::process::exit(1);
        }
    };

    info!("ED-KVM Rust backend listening on http://{addr}");
    if let Err(err) = axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
    {
        tracing::error!("ED-KVM backend server terminated with error: {err}");
        managed_models.shutdown_all();
        std::process::exit(1);
    }
    managed_models.shutdown_all();
}
