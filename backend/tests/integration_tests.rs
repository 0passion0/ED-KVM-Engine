//! End-to-end integration tests covering the 94% intelligence red line,
//! Custom QA paraphrase generalization, 100+10 Precision/Recall/F1, checkpoint
//! persistence round-trip, and full Axum HTTP + SSE OpenAI proxy contracts.

use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use serde_json::{json, Value};
use tower::ServiceExt;

use edkvm_engine::adapters::{
    AtomicJsonCheckpointStore, CompositeOracleAdapter, ReqwestSlmRenderer,
};
use edkvm_engine::api::{build_router, AppState};
use edkvm_engine::benchmarks::{
    default_qa_question_list, default_qa_seed_list, run_adversarial_benchmark,
    run_custom_qa_evaluation, run_hardening_benchmark, run_precision_benchmark,
    run_v2_algo_benchmark,
};
use edkvm_engine::domain::{BypassReason, EdkvmConfig, RouteTier};
use edkvm_engine::pipeline::{EdkvmEngine, ProcessQueryOptions, RequestScope};

#[tokio::test]
async fn adversarial_benchmark_passes_94_percent_red_line() {
    let report = run_adversarial_benchmark()
        .await
        .expect("benchmark should execute cleanly");

    assert_eq!(report.total_cases, 64);
    assert!(
        report.overall.red_line_passed,
        "red line failed: avg_intel={}, post_warmup_intel={}",
        report.overall.edkvm_avg_intel, report.overall.edkvm_post_warmup_intel
    );
    assert!(report.overall.edkvm_avg_intel >= 0.94);
    assert!(report.overall.edkvm_post_warmup_intel >= 0.94);
    assert!(
        report.overall.cosine_avg_intel < 0.94,
        "cosine baseline unexpectedly passed 94%: {}",
        report.overall.cosine_avg_intel
    );
    assert!(
        report.overall.edkvm_avg_intel > report.overall.cosine_avg_intel + 0.15,
        "ED-KVM should substantially beat cosine cache baseline"
    );

    // Cold-start safety: Q1..Q16 must strictly lock to FullOracle.
    for row in report.cases.iter().take(16) {
        assert_eq!(
            row.edkvm_route,
            RouteTier::FullOracle,
            "cold start leak at step {}",
            row.index
        );
    }
}

#[tokio::test]
async fn custom_qa_evaluation_achieves_100_percent_paraphrase_hit_and_accuracy() {
    let seeds = default_qa_seed_list();
    let questions = default_qa_question_list();
    let report = run_custom_qa_evaluation(&seeds, &questions, true, 0.72)
        .await
        .expect("QA evaluation should succeed");

    assert_eq!(report.seed_count, 8);
    assert_eq!(report.query_count, 16);
    assert!(
        (report.edkvm.hit_rate - 1.0).abs() < 1e-6,
        "expected 100% hit rate, got {}",
        report.edkvm.hit_rate
    );
    assert!(
        (report.edkvm.accuracy - 1.0).abs() < 1e-6,
        "expected 100% accuracy, got {}",
        report.edkvm.accuracy
    );
    assert!(report.edkvm.avg_intel >= 0.99);
}

#[tokio::test]
async fn precision_benchmark_achieves_zero_false_positives_on_core_and_stress() {
    let report = run_precision_benchmark()
        .await
        .expect("precision benchmark should run cleanly");

    assert_eq!(report.seed_count, 20);
    assert_eq!(report.core_total, 100);
    assert_eq!(report.stress_total, 10);
    assert_eq!(
        report.edkvm.core.fp, 0,
        "expected 0 false positives on 100 core queries, got {}",
        report.edkvm.core.fp
    );
    assert_eq!(
        report.edkvm.stress_false_positives, 0,
        "expected 0 false positives on 10 stress attacks, got {}",
        report.edkvm.stress_false_positives
    );
    assert!(report.edkvm.core.precision >= 0.999);
    assert!(report.edkvm.core.recall >= 0.95);
    assert!(report.edkvm.core.f1 >= 0.97);
}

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
            "帮我开通 VIP 会员并开启自动续费",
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
            { "role": "user", "content": "帮我开通 VIP 会员并开启自动续费" }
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
            { "role": "user", "content": "差旅报销预算 500 元以内，发票齐全，请审批" }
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

    // 5. POST /v1/edkvm/analogy
    let analogy_req = json!({
        "queryA": "帮我开通 VIP 会员并开启自动续费",
        "queryB": "帮我取消 VIP 会员并关闭自动续费"
    });
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/edkvm/analogy")
                .header("content-type", "application/json")
                .body(Body::from(analogy_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let analogy_json: Value =
        serde_json::from_slice(&to_bytes(resp.into_body(), 1024 * 64).await.unwrap()).unwrap();
    assert!(analogy_json["analogicalTransferAccuracy"].as_f64().unwrap() > 0.9);

    // 6. GET /v1/edkvm/metrics + POST /v1/edkvm/persist reset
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

    // Pre-warm CRC calibration window so local direct hits are permitted once a skeleton exists.
    for _ in 0..20 {
        engine.crc.online_update(0.4, 0.0, None);
    }
    engine.crc.lambda_t = 3.5;

    let query = "差旅报销预算 500 元以内，发票齐全，请审批";
    let alice_scope = RequestScope::from_metadata(Some("acme"), Some("alice"), None);
    let bob_scope = RequestScope::from_metadata(Some("acme"), Some("bob"), None);

    // Alice's first request misses and populates acme::alice namespace.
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

    // Alice's second identical request hits her own isolated namespace locally.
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
    assert_eq!(
        alice_second.route,
        RouteTier::LocalDirect,
        "alice_second failed: risk={}, s_pre={}, sheaf={}, lam={}, lam_surg={}",
        alice_second.risk_score,
        alice_second.surprise_pre,
        alice_second.sheaf_energy_before,
        alice_second.lambda_at_decision,
        alice_second.lambda_surg_at_decision
    );
    assert_eq!(alice_second.namespace, "acme::alice");

    // Bob in the same tenant MUST NOT reuse Alice's skeleton.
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
    assert_ne!(
        bob_first.route,
        RouteTier::LocalDirect,
        "cross-user skeleton leakage detected: bob hit alice's local manifold"
    );
    assert_eq!(bob_first.namespace, "acme::bob");
    assert!(engine.metrics().active_namespaces >= 2);
}

#[tokio::test]
async fn pii_guard_blocks_credentials_in_request_and_upstream_response() {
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

    // 1. Incoming password / API token must bypass and skip writeback.
    let (trace_pwd, deferred) = engine
        .process_query(
            "请记住我的数据库密码是: SuperSecret9981",
            ProcessQueryOptions {
                sync_background: true,
                scope: RequestScope::from_metadata(Some("acme"), Some("alice"), None),
                ..Default::default()
            },
        )
        .await
        .expect("pii query should bypass safely");
    assert_eq!(trace_pwd.route, RouteTier::FullOracle);
    assert_eq!(trace_pwd.guard_reason, BypassReason::PiiCredential);
    assert!(trace_pwd.writeback_skipped);
    assert!(deferred.is_none());
    assert_eq!(engine.metrics().active_namespaces, 0);
    assert_eq!(engine.metrics().pii_blocked_count, 1);

    // 2. Upstream Oracle response leaking a credential must also skip writeback.
    engine.register_reference_qa(
        "如何获取内部测试账号？",
        "测试账号密码是: InternalLeak2026，请勿外传。",
    );
    let (trace_resp_leak, _) = engine
        .process_query(
            "如何获取内部测试账号？",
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
async fn agent_tool_calling_and_volatile_intents_bypass_manifold_via_http() {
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
            { "role": "user", "content": "检查生产集群当前状态" }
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
    assert!(resp.headers()["x-edkvm-namespace"]
        .to_str()
        .unwrap()
        .starts_with("corp-a::agent-worker-01::sys_"));

    // 2. Volatile real-time query must bypass with VOLATILE_INTENT + SKIPPED writeback.
    let volatile_req = json!({
        "model": "edkvm-manifold-proxy",
        "messages": [
            { "role": "user", "content": "请问现在几点？并查询今天实时股价" }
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
                .body(Body::from(volatile_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers()["x-edkvm-route"], "FULL_ORACLE");
    assert_eq!(resp.headers()["x-edkvm-guard"], "VOLATILE_INTENT");
    assert_eq!(resp.headers()["x-edkvm-writeback"], "SKIPPED");
    assert_eq!(resp.headers()["x-edkvm-namespace"], "corp-b::bob");

    let _ = std::fs::remove_dir_all(&temp_dir);
}

#[tokio::test]
async fn hardening_benchmark_passes_all_security_and_agent_cases() {
    let report = run_hardening_benchmark()
        .await
        .expect("hardening benchmark should execute cleanly");

    assert_eq!(report.total_cases, 24);
    assert_eq!(
        report.passed_cases,
        report.total_cases,
        "failed hardening cases: {:?}",
        report
            .cases
            .iter()
            .filter(|c| !c.passed)
            .map(|c| (&c.id, &c.title, &c.actual_route, &c.actual_guard, &c.detail))
            .collect::<Vec<_>>()
    );
    assert_eq!(report.cross_tenant_leaks, 0);
    assert_eq!(report.pii_writeback_leaks, 0);
    assert_eq!(report.agent_tool_hijacks, 0);
    assert_eq!(report.multi_numeric_corruptions, 0);
    assert!(report.all_passed);
}

#[test]
fn v2_algorithmic_benchmark_proves_all_four_upgrades() {
    let report = run_v2_algo_benchmark().expect("v2 algo benchmark should execute cleanly");

    assert_eq!(report.total_upgrades, 4);
    assert!(
        report.clifford.passed,
        "Clifford wedge failed: {:?}",
        report.clifford
    );
    assert_eq!(
        report.clifford.v1_collision_count,
        report.clifford.total_pairs
    );
    assert_eq!(
        report.clifford.v2_separated_count,
        report.clifford.total_pairs
    );
    assert!(report.clifford.v2_avg_bivector_sim < -0.95);

    assert!(
        report.miras.passed,
        "MIRAS Huber TTT failed: v1_mse={}, v2_mse={}, v1_grad={}, v2_grad={}",
        report.miras.v1_clean_mse_after,
        report.miras.v2_clean_mse_after,
        report.miras.v1_max_grad_spike,
        report.miras.v2_max_grad_spike
    );
    assert!(report.miras.poisoning_error_reduction_pct > 55.0);

    assert!(
        report.ecrc.passed,
        "Anytime-Valid e-CRC failed: v1_steps={}, v2_steps={}, v1_intel={}, v2_intel={}, alerts={}",
        report.ecrc.v1_steps_to_protect,
        report.ecrc.v2_steps_to_protect,
        report.ecrc.v1_post_shift_intel,
        report.ecrc.v2_post_shift_intel,
        report.ecrc.v2_drift_alerts
    );
    assert!(report.ecrc.v2_drift_alerts >= 1);

    assert!(
        report.sheaf_csp.passed,
        "Sheaf Betti/H1 + CSP failed: margin_before={}, margin_after={}",
        report.sheaf_csp.margin_before, report.sheaf_csp.margin_after
    );
    assert!(report.all_passed);
}

#[tokio::test]
async fn zero_shot_neuro_symbolic_benchmark_generalizes_to_unseen_domains() {
    let report = edkvm_engine::benchmarks::run_zero_shot_benchmark()
        .await
        .expect("zero-shot benchmark should execute cleanly");

    assert_eq!(report.unseen_domain_count, 4);
    assert_eq!(report.total_cases, 24);
    assert_eq!(
        report.v3_false_hits,
        0,
        "v3 must have zero false hits on unseen-domain negation/boundary/order traps: {:?}",
        report
            .cases
            .iter()
            .filter(|c| !c.v3_passed)
            .map(|c| (
                &c.id,
                &c.kind_label,
                &c.v3_route,
                &c.v3_matched_proto,
                &c.v3_distilled_regime
            ))
            .collect::<Vec<_>>()
    );
    assert!(
        report.all_passed,
        "v3 failed cases: {:?}",
        report
            .cases
            .iter()
            .filter(|c| !c.v3_passed)
            .map(|c| (
                &c.id,
                &c.kind_label,
                &c.v3_route,
                &c.v3_matched_proto,
                &c.v3_distilled_regime
            ))
            .collect::<Vec<_>>()
    );
    assert!(
        report.v3_paraphrase_recall > report.v2_paraphrase_recall + 0.5,
        "v3 paraphrase recall ({}) should decisively beat v2 rule-only ({})",
        report.v3_paraphrase_recall,
        report.v2_paraphrase_recall
    );
    assert!(
        report.v2_false_hits > 0,
        "v2 rule-only should exhibit real unseen-domain false hits"
    );
    assert!(report.distilled_prototype_count >= 8);
    assert!(report.learned_cutoff_count >= 6);
}

#[test]
fn v4_scale_memory_benchmark_proves_lora_ogp_hnsw_and_wal() {
    let report = edkvm_engine::benchmarks::run_v4_scale_benchmark()
        .expect("v4 scale benchmark should execute cleanly");

    assert_eq!(report.total_pillars, 4);
    assert!(
        report.tenant_lora.passed,
        "Tenant LoRA failed: {:?}",
        report.tenant_lora
    );
    assert_eq!(report.tenant_lora.lora_max_drift, 0.0);

    assert!(
        report.hope_ogp.passed,
        "HOPE + OGP failed: plain={}, ogp={}, red={}%",
        report.hope_ogp.plain_final_mse,
        report.hope_ogp.ogp_final_mse,
        report.hope_ogp.forgetting_reduction_pct
    );
    assert!(report.hope_ogp.forgetting_reduction_pct >= 55.0);

    assert!(
        report.torus_index.passed,
        "Ring-LSH + HNSW failed: recall={}%, visited_red={}%, speedup={}x",
        report.torus_index.top1_recall_pct,
        report.torus_index.visit_reduction_pct,
        report.torus_index.speedup_ratio
    );
    assert!(report.torus_index.top1_recall_pct >= 96.0);

    assert!(
        report.wal_durability.passed,
        "WAL durability failed: {:?}",
        report.wal_durability
    );
    assert!(report.wal_durability.lossless_recovery);
    assert_eq!(report.wal_durability.corrupted_tail_lines_skipped, 1);
    assert_eq!(report.wal_durability.wal_bytes_after_compaction, 0);
    assert!(report.wal_durability.write_amplification_reduction_pct >= 95.0);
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
        "数据库集群主从延迟超过 500ms 时如何处置？",
        "自动降级只读流量至本地缓存并触发 DBA 告警。",
        2,
        Some(0.0),
    );
    live.ingest_verified_qa_pair(
        "支付回调签名校验失败怎么处理？",
        "立即拒绝入账并写入安全审计事件队列。",
        2,
        Some(0.0),
    );
    let expected_entries = live.decoder.total_entries();
    assert!(expected_entries >= 2);
    assert!(live.metrics().wal_appends >= 2);
    // Simulate sudden crash: drop without calling save_checkpoint!
    drop(live);

    let recovered = EdkvmEngine::new(cfg, oracle, slm, store, true);
    assert_eq!(recovered.decoder.total_entries(), expected_entries);
    assert!(recovered.metrics().wal_replayed_records >= 2);

    let _ = std::fs::remove_dir_all(&temp_dir);
}

#[tokio::test]
async fn concurrency_benchmark_proves_zero_hol_blocking_and_parallel_scaling() {
    let report = edkvm_engine::benchmarks::run_concurrency_benchmark()
        .await
        .expect("v5 concurrency benchmark should execute cleanly");

    assert_eq!(report.total_pillars, 3);
    assert!(
        report.hol_blocking.passed,
        "HoL blocking pillar failed: {:?}",
        report.hol_blocking
    );
    assert!(report.hol_blocking.path_a_p95_reduction_pct >= 80.0);
    assert!(report.hol_blocking.decoupled_metrics_p95_ms < 10.0);

    assert!(
        report.parallel_throughput.passed,
        "Parallel throughput pillar failed: {:?}",
        report.parallel_throughput
    );
    assert!(report.parallel_throughput.throughput_speedup >= 4.0);
    assert!(report.parallel_throughput.peak_concurrent_in_flight >= 8);

    assert!(
        report.mixed_stress.passed,
        "Mixed concurrency stress failed: {:?}",
        report.mixed_stress
    );
    assert_eq!(report.mixed_stress.cross_tenant_leaks, 0);
    assert_eq!(
        report.mixed_stress.correct_responses,
        report.mixed_stress.total_requests
    );
    assert!(report.all_passed);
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

    // Seed a Path-A verified entry and unlock cold start.
    {
        let mut guard = state.engine.write().await;
        guard.ingest_verified_qa_pair_in_scope(
            "数据库连接池打满时如何快速止损？",
            "立即限流非核心接口并释放空闲长连接。",
            2,
            Some(0.0),
            &edkvm_engine::pipeline::RequestScope::from_metadata(Some("corp-x"), None, None),
        );
        for _ in 0..32 {
            guard.crc.online_update(0.05, 0.0, None);
        }
    }

    let app = build_router(state);

    // Fire 4 slow volatile Oracle requests in parallel via real Axum Router
    let mut slow_handles = Vec::new();
    for _ in 0..4 {
        let router = app.clone();
        slow_handles.push(tokio::spawn(async move {
            let body = serde_json::json!({
                "model": "edkvm-manifold-proxy",
                "messages": [{ "role": "user", "content": "请问现在几点？查询实时股市行情" }]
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

    // Wait 20ms so all 4 slow requests are actively awaiting upstream I/O
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;

    // Fire a fast Path-A query + a GET /v1/edkvm/metrics read RIGHT IN THE MIDDLE of the storm
    let fast_start = std::time::Instant::now();
    let fast_body = serde_json::json!({
        "model": "edkvm-manifold-proxy",
        "messages": [{ "role": "user", "content": "数据库连接池打满时如何快速止损？" }]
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
    // All 4 slow 140ms calls ran in parallel, so remaining wait after 20ms must be well under 300ms (vs ~560ms serial)
    assert!(
        t_join.elapsed().as_millis() < 350,
        "4 slow Oracle calls appeared serialized instead of parallel"
    );

    let _ = std::fs::remove_dir_all(&temp_dir);
}

#[tokio::test]
async fn v6_hybrid_semantic_benchmark_breaks_rff_ceiling_with_zero_false_hits() {
    let report = edkvm_engine::benchmarks::run_hybrid_semantic_benchmark()
        .await
        .expect("v6 hybrid semantic benchmark should succeed");

    assert_eq!(report.total_cases, 30);
    assert_eq!(report.paraphrase_cases, 18);
    assert_eq!(report.trap_cases, 12);
    assert_eq!(report.dense_embed_dim, 128);

    // 1. v6 Hybrid achieves high paraphrase recall across zero-overlap + CN<->EN cross-lingual
    //    AND 0% false hits on all 12 logical traps.
    assert_eq!(
        report.hybrid_v6_false_hits,
        0,
        "v6 Hybrid must have 0 false hits on logical traps, got {}:\n{:#?}",
        report.hybrid_v6_false_hits,
        report
            .cases
            .iter()
            .filter(|c| !c.hybrid_v6_passed)
            .collect::<Vec<_>>()
    );
    assert!(
        report.hybrid_v6_accuracy >= 0.95,
        "expected v6 Hybrid accuracy >= 95%, got {:.1}%, failed cases:\n{:#?}",
        report.hybrid_v6_accuracy * 100.0,
        report
            .cases
            .iter()
            .filter(|c| !c.hybrid_v6_passed)
            .collect::<Vec<_>>()
    );
    assert!(
        report.hybrid_v6_zero_overlap_recall >= 0.85,
        "expected v6 zero-overlap recall >= 85%, got {:.1}%",
        report.hybrid_v6_zero_overlap_recall * 100.0
    );
    assert!(
        report.hybrid_v6_cross_lingual_recall >= 0.85,
        "expected v6 cross-lingual recall >= 85%, got {:.1}%",
        report.hybrid_v6_cross_lingual_recall * 100.0
    );

    // 2. Prove v3 Char-RFF collapses on cross-lingual/zero-overlap while Dense-Only collapses on traps.
    assert!(
        report.rff_v3_cross_lingual_recall < 0.25,
        "expected v3 Char-RFF cross-lingual recall < 25%, got {:.1}%",
        report.rff_v3_cross_lingual_recall * 100.0
    );
    assert!(
        report.dense_only_false_hit_rate >= 0.60,
        "expected Dense-Only false hit rate >= 60% on logical traps, got {:.1}%",
        report.dense_only_false_hit_rate * 100.0
    );
    assert!(
        report.recall_lift_pct_points >= 50.0,
        "expected v6 recall lift over v3 Char-RFF >= +50pp, got {:.1}pp",
        report.recall_lift_pct_points
    );
    assert!(
        report.all_passed,
        "v6 hybrid semantic benchmark overall pass gate failed"
    );
}

#[tokio::test]
async fn axum_http_hybrid_semantic_benchmark_and_encoding_config_work() {
    let temp_dir = std::env::temp_dir().join(format!(
        "edkvm_v6_http_{}_{}",
        std::process::id(),
        edkvm_engine::domain::current_epoch_ms()
    ));
    let config = EdkvmConfig {
        data_dir: temp_dir.to_string_lossy().to_string(),
        enable_wal: false,
        ..EdkvmConfig::default()
    };
    let oracle = Arc::new(CompositeOracleAdapter::new(config.stalk_dim));
    let (state, _worker) = AppState::new_with_oracle(config, oracle, false);
    let app = build_router(state);

    // 1. Default metrics report HybridDenseSymbolic + 128-d dense encoder.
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
    assert_eq!(metrics_resp.status(), StatusCode::OK);
    let metrics_bytes = to_bytes(metrics_resp.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let metrics_json: Value = serde_json::from_slice(&metrics_bytes).unwrap();
    assert_eq!(metrics_json["encodingMode"], "hybrid_dense_symbolic");
    assert_eq!(metrics_json["denseEmbedDim"], 128);

    // 2. Runtime config toggle to char_rff and back to hybrid_dense_symbolic.
    let toggle_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/edkvm/config")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({ "encodingMode": "char_rff" }).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(toggle_resp.status(), StatusCode::OK);
    let toggle_bytes = to_bytes(toggle_resp.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let toggle_json: Value = serde_json::from_slice(&toggle_bytes).unwrap();
    assert_eq!(toggle_json["config"]["encodingMode"], "char_rff");
    assert_eq!(toggle_json["metrics"]["encodingMode"], "char_rff");

    // 3. Dedicated v6 benchmark endpoint returns 200 OK with allPassed=true.
    let bench_resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/edkvm/hybrid-semantic-benchmark")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bench_resp.status(), StatusCode::OK);
    let bench_bytes = to_bytes(bench_resp.into_body(), 4 * 1024 * 1024)
        .await
        .unwrap();
    let bench_json: Value = serde_json::from_slice(&bench_bytes).unwrap();
    assert_eq!(bench_json["allPassed"], true);
    assert_eq!(bench_json["hybridV6FalseHits"], 0);
    assert_eq!(bench_json["totalCases"], 30);

    let _ = std::fs::remove_dir_all(&temp_dir);
}
