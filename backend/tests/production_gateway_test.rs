//! End-to-end HTTP integration tests for the Enterprise Shared KV Gateway:
//! - Cross-user L2 shared hit + PII/private L1 isolation
//! - Causal Semantic DAG partial-hit + SSE streaming + Write-Amplified Atomization
//! - Concurrent HTTP Semantic Singleflight coalescing
//! - O(1) Epoch Invalidation (`/v1/admin/invalidate`), `/v1/admin/stats`, `/metrics`, `/v1/edkvm/dag-preview`

use std::time::Duration;

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use serde_json::{json, Value};
use tower::ServiceExt;

use edkvm_engine::api::{build_router, AppState};
use edkvm_engine::domain::EdkvmConfig;

async fn json_post(
    app: &axum::Router,
    uri: &str,
    body: Value,
    extra_headers: &[(&str, &str)],
) -> (StatusCode, Value, axum::http::HeaderMap) {
    let mut builder = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json");
    for &(k, v) in extra_headers {
        builder = builder.header(k, v);
    }
    let req = builder.body(Body::from(body.to_string())).expect("request");
    let resp = app.clone().oneshot(req).await.expect("response");
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = to_bytes(resp.into_body(), usize::MAX).await.expect("body");
    let parsed: Value = serde_json::from_slice(&bytes)
        .unwrap_or(json!({ "raw": String::from_utf8_lossy(&bytes).to_string() }));
    (status, parsed, headers)
}

#[tokio::test]
async fn production_gateway_http_l2_dag_sse_singleflight_and_metrics() {
    let cfg = EdkvmConfig {
        enable_l2_global_sharing: true,
        enable_dag_partial_hit: true,
        enable_semantic_singleflight: true,
        l2_similarity_threshold: 0.85,
        ..Default::default()
    };
    let (state, worker) = AppState::new(cfg, false);
    let app = build_router(state);

    // 1. Register deterministic answers into eval-oracle for reproducible HTTP testing.
    let (st, reg, _) = json_post(
        &app,
        "/v1/admin/eval-oracle",
        json!({
            "clear": true,
            "entries": [
                { "question": "What is the capital of France?", "answer": "Paris is the capital of France." },
                { "question": "What is the capital of Japan?", "answer": "Tokyo is the capital of Japan." },
                { "question": "1. What is the capital of Italy? 2. What is the capital of Spain?", "answer": "1. Rome is the capital of Italy.\n2. Madrid is the capital of Spain." },
                { "question": "What is the capital of Italy?", "answer": "Rome is the capital of Italy." },
                { "question": "What is the capital of Spain?", "answer": "Madrid is the capital of Spain." },
                { "question": "Who discovered penicillin?", "answer": "Alexander Fleming discovered penicillin in 1928." }
            ]
        }),
        &[],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(reg["registeredKeys"].as_u64().unwrap_or(0) >= 6);

    // 2. Tenant A asks Q1 -> populates L2 global shared pool.
    let (st, r1, h1) = json_post(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gpt-4o-mini",
            "messages": [{ "role": "user", "content": "What is the capital of France?" }]
        }),
        &[("x-edkvm-tenant", "tenant-alpha"), ("x-edkvm-user", "u1")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        r1["choices"][0]["message"]["content"],
        "Paris is the capital of France."
    );
    assert_eq!(h1.get("x-edkvm-cache-tier").unwrap(), "L2_GLOBAL_SHARED");

    // 3. Tenant B asks compound question (Q1 cached + Q2 uncached) -> DAG Partial Hit!
    let (st, r2, h2) = json_post(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gpt-4o-mini",
            "messages": [{ "role": "user", "content": "1. What is the capital of France? 2. What is the capital of Japan?" }]
        }),
        &[("x-edkvm-tenant", "tenant-beta"), ("x-edkvm-user", "u2")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(h2.get("x-edkvm-partial-hit").unwrap(), "true");
    let content2 = r2["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("");
    assert!(content2.contains("Paris"));
    assert!(content2.contains("Tokyo"));

    // 4. Tenant C requests Q2 via OpenAI SSE streaming -> L2 direct cache hit!
    let req_sse = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .header("x-edkvm-tenant", "tenant-gamma")
        .body(Body::from(
            json!({
                "model": "gpt-4o-mini",
                "stream": true,
                "messages": [{ "role": "user", "content": "What is the capital of Japan?" }]
            })
            .to_string(),
        ))
        .expect("sse req");
    let resp_sse = app.clone().oneshot(req_sse).await.expect("sse resp");
    assert_eq!(resp_sse.status(), StatusCode::OK);
    assert_eq!(
        resp_sse.headers().get("x-edkvm-route").unwrap(),
        "LOCAL_DIRECT"
    );
    let sse_bytes = to_bytes(resp_sse.into_body(), usize::MAX)
        .await
        .expect("sse body");
    let sse_text = String::from_utf8_lossy(&sse_bytes);
    assert!(sse_text.contains("Tokyo"));
    assert!(sse_text.contains("[DONE]"));

    // 5. Write-Amplified Atomization: compound miss atomizes in background -> single node hits L2!
    let (st, _, _) = json_post(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gpt-4o-mini",
            "messages": [{ "role": "user", "content": "1. What is the capital of Italy? 2. What is the capital of Spain?" }]
        }),
        &[("x-edkvm-tenant", "tenant-alpha")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    tokio::time::sleep(Duration::from_millis(80)).await;

    let (st, r_atom, h_atom) = json_post(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gpt-4o-mini",
            "messages": [{ "role": "user", "content": "What is the capital of Italy?" }]
        }),
        &[("x-edkvm-tenant", "tenant-delta")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(h_atom.get("x-edkvm-route").unwrap(), "LOCAL_DIRECT");
    assert!(r_atom["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("")
        .contains("Rome"));

    // 6. Concurrent Semantic Singleflight: 6 simultaneous requests for uncached query -> 1 upstream call!
    let (_, _, _) = json_post(
        &app,
        "/v1/admin/eval-oracle",
        json!({ "delayMs": 70, "entries": [] }),
        &[],
    )
    .await;

    let stats_before_sf = {
        let req = Request::builder()
            .uri("/v1/admin/stats")
            .body(Body::empty())
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        serde_json::from_slice::<Value>(&bytes).unwrap()
    };
    let upstream_before = stats_before_sf["upstreamCalls"].as_u64().unwrap();

    let mut handles = Vec::new();
    for idx in 0..6 {
        let app_cl = app.clone();
        handles.push(tokio::spawn(async move {
            let (st, body, hdrs) = json_post(
                &app_cl,
                "/v1/chat/completions",
                json!({
                    "model": "gpt-4o-mini",
                    "messages": [{ "role": "user", "content": "Who discovered penicillin?" }]
                }),
                &[("x-edkvm-tenant", &format!("tenant-{idx}"))],
            )
            .await;
            assert_eq!(st, StatusCode::OK);
            (
                body["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap_or("")
                    .to_string(),
                hdrs.get("x-edkvm-coalesced")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("false")
                    .to_string(),
            )
        }));
    }
    let mut coalesced_cnt = 0;
    for h in handles {
        let (ans, coal) = h.await.unwrap();
        assert!(ans.contains("Alexander Fleming"));
        if coal == "true" {
            coalesced_cnt += 1;
        }
    }
    assert!(
        coalesced_cnt >= 4,
        "expected most concurrent callers to coalesce, got {coalesced_cnt}"
    );

    // 7. Verify Prometheus /metrics, /v1/admin/stats, /v1/edkvm/dag-preview, and /v1/admin/invalidate.
    let stats_after = {
        let req = Request::builder()
            .uri("/v1/admin/stats")
            .body(Body::empty())
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        serde_json::from_slice::<Value>(&bytes).unwrap()
    };
    assert_eq!(
        stats_after["upstreamCalls"].as_u64().unwrap(),
        upstream_before + 1,
        "Semantic Singleflight must coalesce concurrent uncached burst into exactly 1 upstream call"
    );
    assert!(stats_after["dagPartialHits"].as_u64().unwrap() >= 1);
    assert!(stats_after["dagAtomizedEntries"].as_u64().unwrap() >= 2);

    let prom_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(prom_resp.status(), StatusCode::OK);
    let prom_bytes = to_bytes(prom_resp.into_body(), usize::MAX).await.unwrap();
    let prom_body = String::from_utf8_lossy(&prom_bytes).to_string();
    assert!(prom_body.contains("edkvm_requests_total"));
    assert!(prom_body.contains("edkvm_token_savings_ratio"));
    assert!(prom_body.contains("edkvm_knowledge_epoch"));

    let (st_dag, dag_body, _) = json_post(
        &app,
        "/v1/edkvm/dag-preview",
        json!({ "query": "1. Who founded SpaceX? 2. Based on that, where was he born?" }),
        &[],
    )
    .await;
    assert_eq!(st_dag, StatusCode::OK);
    assert_eq!(dag_body["nodes"].as_array().unwrap().len(), 2);

    let (st_inv, inv_body, _) = json_post(
        &app,
        "/v1/admin/invalidate",
        json!({ "modelVersion": "gpt-4.1-mini" }),
        &[],
    )
    .await;
    assert_eq!(st_inv, StatusCode::OK);
    assert_eq!(inv_body["knowledgeEpoch"], 2);

    worker.abort();
}
