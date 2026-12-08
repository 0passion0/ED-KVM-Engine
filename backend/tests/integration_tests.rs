//! End-to-end integration tests for ED-KVM Phase 6 Zero-Lexicon Pure Math & Neural Kernel.
//!
//! Covers:
//!   - Checkpoint save/load roundtrip & WAL crash recovery
//!   - Axum OpenAI proxy HTTP + SSE contracts
//!   - Strict tenant/user/system-prompt isolation
//!   - Zero-lexicon math/protocol PII & secret guard (Luhn, Shannon entropy, API key prefixes, Email)
//!   - Agent tool-calling & high-temperature HTTP bypass + non-HoL parallel execution
//!   - Core mathematical invariants: v2 Clifford/MIRAS/e-CRC/Sheaf & v4 LoRA/OGP/HNSW/WAL
//!   - Phase 6 Binary Latent Probe loading (`models/latent_probes.bin`) & Online Drift Half-Life

use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use serde_json::{json, Value};
use tower::ServiceExt;

use edkvm_engine::adapters::{
    AtomicJsonCheckpointStore, CompositeOracleAdapter, ReqwestSlmRenderer,
};
use edkvm_engine::api::{build_router, AppState};
use edkvm_engine::benchmarks::run_v2_algo_benchmark;
use edkvm_engine::domain::{BypassReason, EdkvmConfig, RouteTier};
use edkvm_engine::pipeline::{
    EdkvmEngine, LatentProbes, OnlineDriftHalfLifeTracker, ProcessQueryOptions, RequestScope,
};

#[tokio::test]
async fn checkpoint_save_and_load_roundtrip_preserves_state() {
    let temp_dir = std::env::temp_dir().join(format!("edkvm_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&temp_dir);

    let cfg = EdkvmConfig {
        data_dir: temp_dir.to_string_lossy().into_owned(),
        audit_prob: 0.0,
        ..EdkvmConfig::default()
    };

    let oracle = Arc::new(CompositeOracleAdapter::new(cfg.stalk_dim));
    let slm = Arc::new(ReqwestSlmRenderer::new());
    let store = Arc::new(AtomicJsonCheckpointStore);

    let mut engine = EdkvmEngine::new(
        cfg.clone(),
        oracle.clone(),
        slm.clone(),
        store.clone(),
        false,
    );
    let (trace, _) = engine
        .process_query(
            "Explain Raft leader election timeouts",
            ProcessQueryOptions {
                sync_background: true,
                ..Default::default()
            },
        )
        .await
        .expect("query should process");
    assert_eq!(trace.route, RouteTier::FullOracle);

    let saved = engine.save_checkpoint().expect("save should succeed");
    assert!(saved.saved_path.ends_with("checkpoint.json"));

    let mut restored = EdkvmEngine::new(cfg, oracle, slm, store, false);
    assert!(restored.load_checkpoint().expect("load should succeed"));

    let metrics = restored.metrics();
    assert_eq!(metrics.total_queries, 1);
    assert_eq!(metrics.path_c_count, 1);

    let _ = std::fs::remove_dir_all(&temp_dir);
}

#[tokio::test]
async fn axum_router_handles_health_openai_proxy_sse_and_control_endpoints() {
    let temp_dir = std::env::temp_dir().join(format!("edkvm_api_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&temp_dir);

    let cfg = EdkvmConfig {
        data_dir: temp_dir.to_string_lossy().into_owned(),
        audit_prob: 0.0,
        ..EdkvmConfig::default()
    };
    let (state, _worker) = AppState::new(cfg, false);
    let app = build_router(state);

    // 1. GET /healthz
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/healthz")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value =
        serde_json::from_slice(&to_bytes(resp.into_body(), 1024 * 64).await.unwrap()).unwrap();
    assert_eq!(body["ok"], true);

    // 2. GET /v1/models
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // 3. POST /v1/chat/completions (non-streaming)
    let chat_req = json!({
        "model": "edkvm-manifold-proxy",
        "stream": false,
        "messages": [
            { "role": "user", "content": "Explain Rust Arc vs Mutex concurrency safety" }
        ]
    });
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(chat_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers()["x-edkvm-route"], "FULL_ORACLE");
    assert!(resp.headers().contains_key("x-edkvm-risk"));
    assert!(resp.headers().contains_key("x-edkvm-lambda"));

    let chat_json: Value =
        serde_json::from_slice(&to_bytes(resp.into_body(), 1024 * 64).await.unwrap()).unwrap();
    assert_eq!(chat_json["edkvm"]["route"], "FULL_ORACLE");
    assert!(!chat_json["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .is_empty());

    // 4. POST /v1/chat/completions (streaming SSE)
    let sse_req = json!({
        "model": "edkvm-manifold-proxy",
        "stream": true,
        "messages": [
            { "role": "user", "content": "Explain LSM-Tree write amplification during compaction" }
        ]
    });
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(sse_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert!(resp.headers()["content-type"]
        .to_str()
        .unwrap()
        .contains("text/event-stream"));
    let sse_text = String::from_utf8(
        to_bytes(resp.into_body(), 1024 * 256)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    assert!(sse_text.contains("chat.completion.chunk"));
    assert!(sse_text.contains("data: [DONE]"));

    // 5. GET /v1/edkvm/metrics + POST /v1/edkvm/persist reset
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/edkvm/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let reset_resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/edkvm/persist")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"action":"reset"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(reset_resp.status(), StatusCode::OK);

    let _ = std::fs::remove_dir_all(&temp_dir);
}

#[tokio::test]
async fn strict_tenant_isolation_prevents_cross_user_skeleton_leakage() {
    let cfg = EdkvmConfig {
        audit_prob: 0.0,
        strict_tenant_isolation: true,
        ..EdkvmConfig::default()
    };
    let oracle = Arc::new(CompositeOracleAdapter::new(cfg.stalk_dim));
    let slm = Arc::new(ReqwestSlmRenderer::new());
    let store = Arc::new(AtomicJsonCheckpointStore);
    let mut engine = EdkvmEngine::new(cfg, oracle, slm, store, false);

    for _ in 0..20 {
        engine.crc.online_update(0.4, 0.0, None);
    }
    engine.crc.lambda_t = 3.5;

    let query = "Explain Kubernetes pod eviction policy when memory >= 90%";
    let alice_scope = RequestScope::from_metadata(Some("acme"), Some("alice"), None);
    let bob_scope = RequestScope::from_metadata(Some("acme"), Some("bob"), None);

    let (alice_first, _) = engine
        .process_query(
            query,
            ProcessQueryOptions {
                sync_background: true,
                scope: alice_scope.clone(),
                ..Default::default()
            },
        )
        .await
        .expect("alice first query");
    assert_eq!(alice_first.route, RouteTier::FullOracle);
    assert_eq!(alice_first.namespace, "acme::alice");

    let (alice_second, _) = engine
        .process_query(
            query,
            ProcessQueryOptions {
                sync_background: true,
                scope: alice_scope,
                ..Default::default()
            },
        )
        .await
        .expect("alice second query");
    assert_eq!(alice_second.route, RouteTier::LocalDirect);
    assert_eq!(alice_second.namespace, "acme::alice");

    let (bob_first, _) = engine
        .process_query(
            query,
            ProcessQueryOptions {
                sync_background: true,
                scope: bob_scope,
                ..Default::default()
            },
        )
        .await
        .expect("bob first query");
    assert_ne!(bob_first.route, RouteTier::LocalDirect);
    assert_eq!(bob_first.namespace, "acme::bob");
    assert!(engine.metrics().active_namespaces >= 2);
}

#[tokio::test]
async fn pii_guard_blocks_protocol_secrets_in_request_and_upstream_response() {
    let cfg = EdkvmConfig {
        audit_prob: 0.0,
        enable_pii_guard: true,
        ..EdkvmConfig::default()
    };
    let oracle = Arc::new(CompositeOracleAdapter::new(cfg.stalk_dim));
    let slm = Arc::new(ReqwestSlmRenderer::new());
    let store = Arc::new(AtomicJsonCheckpointStore);
    let mut engine = EdkvmEngine::new(cfg, oracle, slm, store, false);

    for _ in 0..20 {
        engine.crc.online_update(0.4, 0.0, None);
    }
    engine.crc.lambda_t = 3.5;

    // 1. Incoming API key / protocol secret must bypass and skip writeback (zero NL keywords!).
    let (trace_key, deferred) = engine
        .process_query(
            "Rotate key sk-proj-9a8b7c6d5e4f3a2b1c0d9e8f7a6b5c4d immediately",
            ProcessQueryOptions {
                sync_background: true,
                scope: RequestScope::from_metadata(Some("acme"), Some("alice"), None),
                ..Default::default()
            },
        )
        .await
        .expect("pii query should bypass safely");
    assert_eq!(trace_key.route, RouteTier::FullOracle);
    assert_eq!(trace_key.guard_reason, BypassReason::PiiCredential);
    assert!(trace_key.writeback_skipped);
    assert!(deferred.is_none());
    assert_eq!(engine.metrics().active_namespaces, 0);
    assert_eq!(engine.metrics().pii_blocked_count, 1);

    // 2. Upstream Oracle response leaking an email / secret must also skip writeback.
    engine.register_reference_qa(
        "How to reach internal on-call admin?",
        "Contact admin@internal-prod.acme.io with token ghp_1234567890abcdef1234567890abcdef1234",
    );
    let (trace_resp_leak, _) = engine
        .process_query(
            "How to reach internal on-call admin?",
            ProcessQueryOptions {
                sync_background: true,
                scope: RequestScope::from_metadata(Some("acme"), Some("alice"), None),
                ..Default::default()
            },
        )
        .await
        .expect("response pii check should execute");
    assert_eq!(trace_resp_leak.route, RouteTier::FullOracle);
    assert_eq!(trace_resp_leak.guard_reason, BypassReason::PiiCredential);
    assert!(trace_resp_leak.writeback_skipped);
    assert_eq!(engine.metrics().active_namespaces, 0);
    assert_eq!(engine.metrics().pii_blocked_count, 2);
}

#[tokio::test]
async fn agent_tool_calling_and_high_temp_bypass_manifold_via_http() {
    let temp_dir = std::env::temp_dir().join(format!("edkvm_agent_guard_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&temp_dir);

    let cfg = EdkvmConfig {
        data_dir: temp_dir.to_string_lossy().into_owned(),
        audit_prob: 0.0,
        ..EdkvmConfig::default()
    };
    let (state, _worker) = AppState::new(cfg, false);
    let app = build_router(state);

    // 1. Agent request with OpenAI `tools` schema must bypass with AGENT_TOOL_LOOP + SKIPPED writeback.
    let agent_req = json!({
        "model": "edkvm-manifold-proxy",
        "user": "agent-worker-01",
        "tenant_id": "corp-a",
        "messages": [
            { "role": "system", "content": "You are a DevOps deployment agent." },
            { "role": "user", "content": "Check live cluster health" }
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_cluster_status",
                    "description": "Fetch live cluster health"
                }
            }
        ]
    });
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(agent_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers()["x-edkvm-route"], "FULL_ORACLE");
    assert_eq!(resp.headers()["x-edkvm-guard"], "AGENT_TOOL_LOOP");
    assert_eq!(resp.headers()["x-edkvm-writeback"], "SKIPPED");

    // 2. High-temperature stochastic request must bypass with HIGH_TEMPERATURE + SKIPPED writeback.
    let temp_req = json!({
        "model": "edkvm-manifold-proxy",
        "temperature": 0.9,
        "messages": [
            { "role": "user", "content": "Brainstorm creative slogans for a cloud database" }
        ]
    });
    let resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .header("x-edkvm-tenant", "corp-b")
                .header("x-edkvm-user", "bob")
                .body(Body::from(temp_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers()["x-edkvm-route"], "FULL_ORACLE");
    assert_eq!(resp.headers()["x-edkvm-guard"], "HIGH_TEMPERATURE");
    assert_eq!(resp.headers()["x-edkvm-writeback"], "SKIPPED");

    let _ = std::fs::remove_dir_all(&temp_dir);
}

#[test]
fn v2_algorithmic_benchmark_proves_all_four_upgrades() {
    let report = run_v2_algo_benchmark().expect("v2 algo benchmark should execute cleanly");

    assert_eq!(report.total_upgrades, 4);
    assert!(report.clifford.passed);
    assert!(report.miras.passed);
    assert!(report.ecrc.passed);
    assert!(report.sheaf_csp.passed);
    assert!(report.all_passed);
}

#[test]
fn v4_scale_memory_benchmark_proves_lora_ogp_hnsw_and_wal() {
    let report = edkvm_engine::benchmarks::run_v4_scale_benchmark()
        .expect("v4 scale benchmark should execute cleanly");

    assert_eq!(report.total_pillars, 4);
    assert!(report.tenant_lora.passed);
    assert_eq!(report.tenant_lora.lora_max_drift, 0.0);
    assert!(report.hope_ogp.passed);
    assert!(report.torus_index.passed);
    assert!(report.wal_durability.passed);
    assert!(report.all_passed);
}

#[tokio::test]
async fn wal_incremental_append_and_crash_replay_recovers_state_without_full_save() {
    let temp_dir = std::env::temp_dir().join(format!("edkvm_wal_crash_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&temp_dir);

    let cfg = EdkvmConfig {
        data_dir: temp_dir.to_string_lossy().into_owned(),
        audit_prob: 0.0,
        enable_wal: true,
        ..EdkvmConfig::default()
    };
    let oracle = Arc::new(CompositeOracleAdapter::new(cfg.stalk_dim));
    let slm = Arc::new(ReqwestSlmRenderer::new());
    let store = Arc::new(AtomicJsonCheckpointStore);

    let mut live = EdkvmEngine::new(
        cfg.clone(),
        oracle.clone(),
        slm.clone(),
        store.clone(),
        false,
    );
    live.ingest_verified_qa_pair(
        "Database replication lag >= 500ms mitigation runbook",
        "Fail over read-only traffic to local cache and alert DBA on-call.",
        2,
        Some(0.0),
    );
    live.ingest_verified_qa_pair(
        "Payment webhook HMAC signature verification failure",
        "Reject settlement immediately and emit security audit event.",
        2,
        Some(0.0),
    );
    let expected_entries = live.decoder.total_entries();
    assert!(expected_entries >= 2);
    assert!(live.metrics().wal_appends >= 2);
    drop(live);

    let recovered = EdkvmEngine::new(cfg, oracle, slm, store, true);
    assert_eq!(recovered.decoder.total_entries(), expected_entries);
    assert!(recovered.metrics().wal_replayed_records >= 2);

    let _ = std::fs::remove_dir_all(&temp_dir);
}

#[tokio::test]
async fn axum_http_does_not_head_of_line_block_under_slow_oracle_storm() {
    let temp_dir = std::env::temp_dir().join(format!("edkvm_http_conc_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&temp_dir);

    let cfg = EdkvmConfig {
        data_dir: temp_dir.to_string_lossy().into_owned(),
        audit_prob: 0.0,
        enable_wal: false,
        ..EdkvmConfig::default()
    };
    let delayed_oracle = Arc::new(edkvm_engine::benchmarks::DelayedOracleAdapter::new(
        cfg.stalk_dim,
        140,
    ));
    let (state, _worker) = AppState::new_with_oracle(cfg, delayed_oracle, false);

    {
        let mut guard = state.engine.write().await;
        guard.ingest_verified_qa_pair_in_scope(
            "Database connection pool exhaustion mitigation?",
            "Rate-limit non-critical endpoints and reap idle connections.",
            2,
            Some(0.0),
            &RequestScope::from_metadata(Some("corp-x"), None, None),
        );
        for _ in 0..32 {
            guard.crc.online_update(0.05, 0.0, None);
        }
    }

    let app = build_router(state);

    // Fire 4 slow high-temperature bypass requests in parallel via real Axum Router
    let mut slow_handles = Vec::new();
    for _ in 0..4 {
        let router = app.clone();
        slow_handles.push(tokio::spawn(async move {
            let body = serde_json::json!({
                "model": "edkvm-manifold-proxy",
                "temperature": 0.9,
                "messages": [{ "role": "user", "content": "Generate random creative story" }]
            });
            let resp = router
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header("content-type", "application/json")
                        .header("x-edkvm-tenant", "corp-x")
                        .body(Body::from(body.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            assert_eq!(resp.headers()["x-edkvm-route"], "FULL_ORACLE");
        }));
    }

    tokio::time::sleep(std::time::Duration::from_millis(20)).await;

    let fast_start = std::time::Instant::now();
    let fast_body = serde_json::json!({
        "model": "edkvm-manifold-proxy",
        "messages": [{ "role": "user", "content": "Database connection pool exhaustion mitigation?" }]
    });
    let fast_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .header("x-edkvm-tenant", "corp-x")
                .body(Body::from(fast_body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let fast_ms = fast_start.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(fast_resp.status(), StatusCode::OK);
    assert_eq!(fast_resp.headers()["x-edkvm-route"], "LOCAL_DIRECT");
    assert!(
        fast_ms < 50.0,
        "Path-A request was head-of-line blocked by slow Oracle calls: {fast_ms:.2}ms"
    );

    let metrics_start = std::time::Instant::now();
    let metrics_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/v1/edkvm/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let metrics_ms = metrics_start.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(metrics_resp.status(), StatusCode::OK);
    assert!(
        metrics_ms < 25.0,
        "GET /v1/edkvm/metrics was head-of-line blocked: {metrics_ms:.2}ms"
    );

    let t_join = std::time::Instant::now();
    for h in slow_handles {
        h.await.unwrap();
    }
    assert!(
        t_join.elapsed().as_millis() < 350,
        "4 slow Oracle calls appeared serialized instead of parallel"
    );

    let _ = std::fs::remove_dir_all(&temp_dir);
}

#[test]
fn phase6_binary_latent_probes_load_from_disk_and_adapt_drift_half_life() {
    let probe_path = std::path::Path::new("../models/latent_probes.bin");
    if probe_path.exists() {
        let probes = LatentProbes::load_from_file(probe_path).expect("load latent_probes.bin");
        assert_eq!(probes.dim(), 1024);
        assert!(probes.is_loaded());
        let unit = vec![1.0_f32 / (1024.0_f32).sqrt(); 1024];
        let scores = probes.score_query(&unit).expect("score_query");
        assert!((0.0..=1.0).contains(&scores.p_volatile));
        assert!((0.0..=1.0).contains(&scores.p_pii));
        assert!((0.0..=1.0).contains(&scores.p_refusal));
    }

    let tracker = OnlineDriftHalfLifeTracker::new();
    let base_hl = tracker.effective_half_life_secs("ns_finance", 86_400.0);
    tracker.observe_audit("ns_finance", 0.50);
    tracker.observe_audit("ns_finance", 0.45);
    let tightened_hl = tracker.effective_half_life_secs("ns_finance", 86_400.0);
    assert!(
        tightened_hl < base_hl,
        "empirical drift must tighten half-life: base={base_hl}, tightened={tightened_hl}"
    );
}
