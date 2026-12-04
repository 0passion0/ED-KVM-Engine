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
    run_custom_qa_evaluation, run_precision_benchmark,
};
use edkvm_engine::domain::{EdkvmConfig, RouteTier};
use edkvm_engine::pipeline::{EdkvmEngine, ProcessQueryOptions};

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
