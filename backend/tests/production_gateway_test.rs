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

#[tokio::test]
async fn phase5_protocol_contract_isolation_and_auto_bypass() {
    let cfg = EdkvmConfig {
        enable_l2_global_sharing: true,
        enable_dag_partial_hit: true,
        enable_semantic_singleflight: true,
        max_cache_temperature: 0.7,
        cache_tool_calls: false,
        ..Default::default()
    };
    let (state, worker) = AppState::new(cfg, false);
    let app = build_router(state);

    let (st, _, _) = json_post(
        &app,
        "/v1/admin/eval-oracle",
        json!({
            "clear": true,
            "entries": [
                {
                    "question": "Return Paris metadata.",
                    "answer": "{\"city\":\"Paris\",\"country\":\"France\"}"
                },
                {
                    "question": "Check weather in Berlin",
                    "answer": "",
                    "finishReason": "tool_calls",
                    "toolCalls": [{
                        "id": "call_weather_1",
                        "type": "function",
                        "function": { "name": "get_weather", "arguments": "{\"city\":\"Berlin\"}" }
                    }]
                }
            ]
        }),
        &[],
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    // 1. Plain text partition
    let (st, _, h_txt1) = json_post(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gpt-4o-mini",
            "messages": [{ "role": "user", "content": "Return Paris metadata." }]
        }),
        &[("x-edkvm-tenant", "t1")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(h_txt1.get("x-edkvm-route").unwrap(), "FULL_ORACLE");

    let (st, _, h_txt2) = json_post(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gpt-4o-mini",
            "messages": [{ "role": "user", "content": "Return Paris metadata." }]
        }),
        &[("x-edkvm-tenant", "t2")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(h_txt2.get("x-edkvm-route").unwrap(), "LOCAL_DIRECT");

    // 2. json_object partition MUST NOT hit plain-text cache!
    let (st, _, h_jo1) = json_post(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gpt-4o-mini",
            "response_format": { "type": "json_object" },
            "messages": [{ "role": "user", "content": "Return Paris metadata." }]
        }),
        &[("x-edkvm-tenant", "t3")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        h_jo1.get("x-edkvm-route").unwrap(),
        "FULL_ORACLE",
        "json_object must not hit plain-text partition"
    );
    assert_ne!(
        h_jo1.get("x-edkvm-namespace").unwrap(),
        h_txt1.get("x-edkvm-namespace").unwrap()
    );

    let (st, _, h_jo2) = json_post(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gpt-4o-mini",
            "response_format": { "type": "json_object" },
            "messages": [{ "role": "user", "content": "Return Paris metadata." }]
        }),
        &[("x-edkvm-tenant", "t4")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(h_jo2.get("x-edkvm-route").unwrap(), "LOCAL_DIRECT");

    // 3. json_schema A vs reordered-key Schema A (MUST HIT) vs Schema B (MUST MISS)
    let schema_a = json!({
        "type": "json_schema",
        "json_schema": {
            "name": "geo_schema",
            "schema": {
                "type": "object",
                "properties": {
                    "city": { "type": "string" },
                    "country": { "type": "string" }
                }
            }
        }
    });
    let schema_a_reordered = json!({
        "json_schema": {
            "schema": {
                "properties": {
                    "country": { "type": "string" },
                    "city": { "type": "string" }
                },
                "type": "object"
            },
            "name": "geo_schema"
        },
        "type": "json_schema"
    });
    let schema_b = json!({
        "type": "json_schema",
        "json_schema": {
            "name": "geo_schema_v2",
            "schema": {
                "type": "object",
                "properties": {
                    "city": { "type": "string" },
                    "population": { "type": "integer" }
                }
            }
        }
    });

    let (st, _, h_sa1) = json_post(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gpt-4o-mini",
            "response_format": schema_a,
            "messages": [{ "role": "user", "content": "Return Paris metadata." }]
        }),
        &[("x-edkvm-tenant", "t5")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(h_sa1.get("x-edkvm-route").unwrap(), "FULL_ORACLE");

    let (st, _, h_sa2) = json_post(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gpt-4o-mini",
            "response_format": schema_a_reordered,
            "messages": [{ "role": "user", "content": "Return Paris metadata." }]
        }),
        &[("x-edkvm-tenant", "t6")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        h_sa2.get("x-edkvm-route").unwrap(),
        "LOCAL_DIRECT",
        "reordered identical json_schema must share canonical SHA-256 partition"
    );

    let (st, _, h_sb) = json_post(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gpt-4o-mini",
            "response_format": schema_b,
            "messages": [{ "role": "user", "content": "Return Paris metadata." }]
        }),
        &[("x-edkvm-tenant", "t7")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        h_sb.get("x-edkvm-route").unwrap(),
        "FULL_ORACLE",
        "different json_schema must isolate into a separate partition"
    );

    // 4. tools request + tool_calls response: returned intact to caller, NEVER cached in L2 by default
    let tool_def = json!([{
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": { "type": "object", "properties": { "city": { "type": "string" } } }
        }
    }]);
    let (st, r_tool1, h_tool1) = json_post(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gpt-4o-mini",
            "tools": tool_def,
            "tool_choice": "auto",
            "messages": [{ "role": "user", "content": "Check weather in Berlin" }]
        }),
        &[("x-edkvm-tenant", "t8")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(r_tool1["choices"][0]["finish_reason"], "tool_calls");
    assert!(r_tool1["choices"][0]["message"]["tool_calls"].is_array());
    assert_eq!(h_tool1.get("x-edkvm-writeback").unwrap(), "SKIPPED");

    let (st, _, h_tool2) = json_post(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gpt-4o-mini",
            "tools": tool_def,
            "tool_choice": "auto",
            "messages": [{ "role": "user", "content": "Check weather in Berlin" }]
        }),
        &[("x-edkvm-tenant", "t9")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        h_tool2.get("x-edkvm-route").unwrap(),
        "FULL_ORACLE",
        "tool_calls must not be cached in L2 when EDKVM_CACHE_TOOL_CALLS=false"
    );

    // 5. Auto-bypass on high temperature (> 0.7), n > 1, and multimodal image_url
    let (st, _, h_temp) = json_post(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gpt-4o-mini",
            "temperature": 0.9,
            "messages": [{ "role": "user", "content": "Return Paris metadata." }]
        }),
        &[("x-edkvm-tenant", "t10")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(h_temp.get("x-edkvm-route").unwrap(), "FULL_ORACLE");
    assert_eq!(h_temp.get("x-edkvm-guard").unwrap(), "HIGH_TEMPERATURE");

    let (st, _, h_n) = json_post(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gpt-4o-mini",
            "n": 2,
            "messages": [{ "role": "user", "content": "Return Paris metadata." }]
        }),
        &[("x-edkvm-tenant", "t11")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(h_n.get("x-edkvm-route").unwrap(), "FULL_ORACLE");
    assert_eq!(h_n.get("x-edkvm-guard").unwrap(), "MULTIPLE_CHOICES_N");

    let (st, _, h_mm) = json_post(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gpt-4o-mini",
            "messages": [{
                "role": "user",
                "content": [
                    { "type": "text", "text": "Return Paris metadata." },
                    { "type": "image_url", "image_url": { "url": "https://example.com/paris.png" } }
                ]
            }]
        }),
        &[("x-edkvm-tenant", "t12")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(h_mm.get("x-edkvm-route").unwrap(), "FULL_ORACLE");
    assert_eq!(h_mm.get("x-edkvm-guard").unwrap(), "MULTIMODAL_INPUT");

    // 6. Verify Prometheus counters exported on /metrics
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
    let prom_body =
        String::from_utf8_lossy(&to_bytes(prom_resp.into_body(), usize::MAX).await.unwrap())
            .to_string();
    assert!(prom_body.contains("edkvm_bypass_reason_total{reason=\"high_temperature\"} 1"));
    assert!(prom_body.contains("edkvm_bypass_reason_total{reason=\"multiple_choices_n\"} 1"));
    assert!(prom_body.contains("edkvm_bypass_reason_total{reason=\"multimodal_input\"} 1"));
    assert!(prom_body.contains("edkvm_l2_write_rejected_total{reason=\"tool_call_response\"}"));

    worker.abort();
}

#[tokio::test]
async fn phase5_l2_write_admission_guard_blocks_polluted_responses() {
    let cfg = EdkvmConfig {
        enable_l2_global_sharing: true,
        enable_dag_partial_hit: true,
        enable_semantic_singleflight: true,
        ..Default::default()
    };
    let (state, worker) = AppState::new(cfg, false);
    let app = build_router(state);

    let (st, _, _) = json_post(
        &app,
        "/v1/admin/eval-oracle",
        json!({
            "clear": true,
            "entries": [
                {
                    "question": "Explain distributed consensus in detail.",
                    "answer": "Raft elects a leader using randomized election timeouts and then...",
                    "finishReason": "length"
                },
                {
                    "question": "Return blank output test.",
                    "answer": "   \n\t  ",
                    "finishReason": "stop"
                },
                {
                    "question": "Give me a leaked secret response test.",
                    "answer": "Here is your API token: sk-proj-9876543210abcdef1234567890abcdef",
                    "finishReason": "stop"
                },
                {
                    "question": "Return broken json payload.",
                    "answer": "Here is your JSON: {broken_json",
                    "finishReason": "stop"
                }
            ]
        }),
        &[],
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    // Helper: fire each poisoned query twice; both must return 200 OK to caller,
    // first must skip writeback, and second must STILL miss (zero L2 pollution!).
    let cases = vec![
        (
            "Explain distributed consensus in detail.",
            None::<Value>,
            "length",
        ),
        ("Return blank output test.", None::<Value>, "stop"),
        (
            "Give me a leaked secret response test.",
            None::<Value>,
            "stop",
        ),
        (
            "Return broken json payload.",
            Some(json!({ "type": "json_object" })),
            "stop",
        ),
    ];

    for (q, rf, expected_fr) in cases {
        for attempt in 0..2 {
            let mut body = json!({
                "model": "gpt-4o-mini",
                "messages": [{ "role": "user", "content": q }]
            });
            if let Some(ref format) = rf {
                body["response_format"] = format.clone();
            }
            let (st, resp_json, hdrs) = json_post(
                &app,
                "/v1/chat/completions",
                body,
                &[("x-edkvm-tenant", "guard-tenant")],
            )
            .await;
            assert_eq!(st, StatusCode::OK);
            assert_eq!(resp_json["choices"][0]["finish_reason"], expected_fr);
            assert_eq!(
                hdrs.get("x-edkvm-route").unwrap(),
                "FULL_ORACLE",
                "attempt {attempt} for `{q}` must not hit polluted L2 cache"
            );
            assert_eq!(
                hdrs.get("x-edkvm-writeback").unwrap(),
                "SKIPPED",
                "attempt {attempt} for `{q}` must skip L2 writeback"
            );
        }
    }

    // Also verify Phase 6 binary latent refusal probe rejection path directly.
    let refusal_verdict = edkvm_engine::pipeline::WriteAdmissionGuard::evaluate_with_probe(
        "Any model refusal text scored by w_refusal probe",
        Some("stop"),
        false,
        false,
        true,
        &EdkvmConfig::default(),
    );
    assert_eq!(
        refusal_verdict,
        edkvm_engine::pipeline::WriteAdmissionVerdict::Rejected(
            edkvm_engine::pipeline::L2WriteRejectionReason::RefusalOrErrorTemplate
        )
    );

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
    let prom_body =
        String::from_utf8_lossy(&to_bytes(prom_resp.into_body(), usize::MAX).await.unwrap())
            .to_string();
    assert!(
        prom_body.contains("edkvm_l2_write_rejected_total{reason=\"non_stop_finish_reason\"} 2")
    );
    assert!(prom_body.contains("edkvm_l2_write_rejected_total{reason=\"empty_or_whitespace\"} 2"));
    assert!(prom_body.contains("edkvm_l2_write_rejected_total{reason=\"contains_pii\"} 2"));
    assert!(prom_body.contains("edkvm_l2_write_rejected_total{reason=\"invalid_json_format\"} 2"));

    worker.abort();
}

#[tokio::test]
async fn phase5_detached_singleflight_leader_drop_mid_stream_does_not_kill_followers() {
    let cfg = EdkvmConfig {
        enable_l2_global_sharing: true,
        enable_dag_partial_hit: true,
        enable_semantic_singleflight: true,
        l2_similarity_threshold: 0.85,
        ..Default::default()
    };
    let (state, worker) = AppState::new(cfg, false);
    let app = build_router(state);

    let expected_answer = "Detached Semantic Singleflight keeps streaming cleanly to all surviving followers even if the triggering leader HTTP client disconnects midway through SSE delivery.";

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local_addr");
    let server_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let base_url = format!("http://{addr}");
    let client = reqwest::Client::new();

    // Register slow eval-oracle answer (250ms upstream latency) so all 5 callers coalesce cleanly.
    let reg_resp = client
        .post(format!("{base_url}/v1/admin/eval-oracle"))
        .json(&json!({
            "clear": true,
            "delayMs": 250,
            "entries": [{
                "question": "How does detached singleflight protect streaming followers?",
                "answer": expected_answer
            }]
        }))
        .send()
        .await
        .expect("register eval oracle");
    assert_eq!(reg_resp.status(), reqwest::StatusCode::OK);

    // Spawn Leader (Request 0): reads ONLY the first SSE data chunk and immediately drops connection!
    let leader_client = client.clone();
    let leader_url = format!("{base_url}/v1/chat/completions");
    let leader_handle = tokio::spawn(async move {
        let mut resp = leader_client
            .post(&leader_url)
            .header("x-edkvm-tenant", "sf-leader")
            .json(&json!({
                "model": "gpt-4o-mini",
                "stream": true,
                "stream_options": { "include_usage": true },
                "messages": [{ "role": "user", "content": "How does detached singleflight protect streaming followers?" }]
            }))
            .send()
            .await
            .expect("leader request");
        assert_eq!(resp.status(), reqwest::StatusCode::OK);
        // Wait for the very first streamed chunk, then drop `resp` immediately mid-stream!
        let first_chunk = resp
            .chunk()
            .await
            .expect("leader first chunk")
            .expect("non-empty first chunk");
        assert!(
            !first_chunk.is_empty(),
            "leader must receive first SSE chunk before disconnecting"
        );
        drop(resp);
    });

    // Give Leader 30ms to register the in-flight slot before launching 4 Followers.
    tokio::time::sleep(Duration::from_millis(30)).await;

    let mut follower_handles = Vec::new();
    for idx in 1..=4 {
        let f_client = client.clone();
        let f_url = format!("{base_url}/v1/chat/completions");
        follower_handles.push(tokio::spawn(async move {
            let resp = f_client
                .post(&f_url)
                .header("x-edkvm-tenant", format!("sf-follower-{idx}"))
                .json(&json!({
                    "model": "gpt-4o-mini",
                    "stream": true,
                    "stream_options": { "include_usage": true },
                    "messages": [{ "role": "user", "content": "How does detached singleflight protect streaming followers?" }]
                }))
                .send()
                .await
                .expect("follower request");
            assert_eq!(resp.status(), reqwest::StatusCode::OK);
            let body = resp.text().await.expect("follower sse body");
            body
        }));
    }

    // Wait for Leader mid-stream drop AND all 4 Followers to finish cleanly.
    leader_handle.await.expect("leader join");
    for (i, fh) in follower_handles.into_iter().enumerate() {
        let sse_body = fh.await.expect("follower join");
        assert!(
            sse_body.contains("[DONE]"),
            "follower {} missing [DONE]: {sse_body}",
            i + 1
        );
        assert!(
            sse_body.contains("\"usage\""),
            "follower {} missing trailing usage chunk: {sse_body}",
            i + 1
        );
        // Reassemble delta.content across all SSE data lines.
        let mut assembled = String::new();
        for line in sse_body.lines() {
            let trimmed = line.trim();
            if let Some(data) = trimmed.strip_prefix("data:") {
                let payload = data.trim();
                if payload == "[DONE]" || payload.is_empty() {
                    continue;
                }
                if let Ok(v) = serde_json::from_str::<Value>(payload) {
                    if let Some(piece) = v["choices"][0]["delta"]["content"].as_str() {
                        assembled.push_str(piece);
                    }
                }
            }
        }
        assert_eq!(
            assembled,
            expected_answer,
            "follower {} did not receive complete streamed answer after leader disconnect",
            i + 1
        );
    }

    // Give detached writeback 80ms to commit L2 entry cleanly.
    tokio::time::sleep(Duration::from_millis(80)).await;

    let stats: Value = client
        .get(format!("{base_url}/v1/admin/stats"))
        .send()
        .await
        .expect("stats")
        .json()
        .await
        .expect("stats json");
    assert_eq!(
        stats["upstreamCalls"].as_u64().unwrap(),
        1,
        "all 5 concurrent streaming requests must coalesce into exactly 1 detached upstream call"
    );

    // 6th subsequent request MUST hit L2 cache cleanly!
    let verify_resp = client
        .post(format!("{base_url}/v1/chat/completions"))
        .header("x-edkvm-tenant", "sf-post-check")
        .json(&json!({
            "model": "gpt-4o-mini",
            "messages": [{ "role": "user", "content": "How does detached singleflight protect streaming followers?" }]
        }))
        .send()
        .await
        .expect("post check");
    assert_eq!(verify_resp.status(), reqwest::StatusCode::OK);
    let verify_ns = verify_resp
        .headers()
        .get("x-edkvm-namespace")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    assert_eq!(
        verify_resp
            .headers()
            .get("x-edkvm-route")
            .and_then(|v| v.to_str().ok()),
        Some("LOCAL_DIRECT"),
        "L2 cache writeback must succeed even after triggering Leader dropped mid-stream"
    );
    let verify_json: Value = verify_resp.json().await.expect("verify json");
    assert_eq!(
        verify_json["choices"][0]["message"]["content"],
        expected_answer
    );

    // 7. Distinct `model` parameters MUST isolate into separate cache partitions.
    let model_resp = client
        .post(format!("{base_url}/v1/chat/completions"))
        .header("x-edkvm-tenant", "sf-post-check")
        .json(&json!({
            "model": "model-alpha",
            "messages": [{ "role": "user", "content": "How does detached singleflight protect streaming followers?" }]
        }))
        .send()
        .await
        .expect("distinct model request");
    assert_eq!(model_resp.status(), reqwest::StatusCode::OK);
    assert_eq!(
        model_resp
            .headers()
            .get("x-edkvm-route")
            .and_then(|v| v.to_str().ok()),
        Some("FULL_ORACLE")
    );
    let model_ns = model_resp
        .headers()
        .get("x-edkvm-namespace")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    assert_ne!(model_ns, verify_ns);

    server_handle.abort();
    worker.abort();
}

#[tokio::test]
async fn sqlite_audit_persists_all_requests_and_supports_sql_queries() {
    let dir = std::env::temp_dir().join(format!(
        "edkvm_pg_sqlite_{}_{}",
        std::process::id(),
        edkvm_engine::domain::current_epoch_ms()
    ));
    let db_path = dir.join("edkvm_audit.db");
    let db_path_str = db_path.to_string_lossy().into_owned();

    let cfg = EdkvmConfig {
        openai_model: "gpt-4o".to_string(),
        enable_l2_global_sharing: true,
        enable_dag_partial_hit: true,
        enable_semantic_singleflight: true,
        sqlite_path: db_path_str.clone(),
        ..Default::default()
    };
    let (state, worker) = AppState::new(cfg, false);
    assert!(state.audit_store.is_enabled());
    let audit_store = std::sync::Arc::clone(&state.audit_store);
    let app = build_router(state);

    let (reg_status, _, _) = json_post(
        &app,
        "/v1/admin/eval-oracle",
        json!({
            "clear": true,
            "entries": [{
                "question": "Explain how SQLite WAL mode improves concurrency.",
                "answer": "SQLite WAL mode lets concurrent readers continue without blocking a single writer."
            }]
        }),
        &[],
    )
    .await;
    assert_eq!(reg_status, StatusCode::OK);

    // 1. Cold miss (FULL_ORACLE)
    let resp1 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .header("x-edkvm-account", "acct-main")
                .header("x-edkvm-tenant", "tenant-x")
                .body(Body::from(
                    json!({
                        "model": "gpt-4o",
                        "messages": [{"role": "user", "content": "Explain how SQLite WAL mode improves concurrency."}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp1.status(), StatusCode::OK);

    // 2. Warm L2 hit (LOCAL_DIRECT)
    let resp2 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .header("x-edkvm-account", "acct-main")
                .header("x-edkvm-tenant", "tenant-y")
                .body(Body::from(
                    json!({
                        "model": "gpt-4o",
                        "messages": [{"role": "user", "content": "Explain how SQLite WAL mode improves concurrency."}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp2.status(), StatusCode::OK);
    let r1_bytes = to_bytes(resp1.into_body(), usize::MAX).await.unwrap();
    let r2_bytes = to_bytes(resp2.into_body(), usize::MAX).await.unwrap();
    let r1_json: Value = serde_json::from_slice(&r1_bytes).unwrap();
    let r2_json: Value = serde_json::from_slice(&r2_bytes).unwrap();
    assert_eq!(
        r2_json["edkvm"]["route"], "LOCAL_DIRECT",
        "r1={r1_json} r2={r2_json}"
    );

    // 3. Query via GET /v1/admin/request-logs
    let logs_resp = app
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/v1/admin/request-logs?account=acct-main&limit=10")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(logs_resp.status(), StatusCode::OK);
    let logs_bytes = to_bytes(logs_resp.into_body(), usize::MAX).await.unwrap();
    let logs_json: Value = serde_json::from_slice(&logs_bytes).unwrap();
    assert_eq!(logs_json["ok"], true);
    assert_eq!(logs_json["sqliteEnabled"], true);
    assert_eq!(logs_json["count"], 2);
    assert_eq!(logs_json["logs"][0]["route"], "LOCAL_DIRECT");
    assert_eq!(logs_json["logs"][0]["account"], "acct-main");
    assert_eq!(logs_json["logs"][0]["realModel"], "gpt-4o");
    assert!(logs_json["logs"][0]["cachedTokens"].as_u64().unwrap() > 0);
    assert!(logs_json["logs"][0]["requestBody"]
        .as_str()
        .unwrap_or("")
        .contains("Explain how SQLite WAL mode improves concurrency."));
    assert!(logs_json["logs"][0]["responseBody"]
        .as_str()
        .unwrap_or("")
        .contains("SQLite WAL mode lets concurrent readers"));
    assert_eq!(logs_json["logs"][1]["route"], "FULL_ORACLE");
    assert!(
        logs_json["logs"][1]["upstreamOutputTokens"]
            .as_u64()
            .unwrap()
            > 0
    );
    assert!(logs_json["logs"][1]["requestBody"]
        .as_str()
        .unwrap_or("")
        .contains("Explain how SQLite WAL mode improves concurrency."));
    assert!(logs_json["logs"][1]["responseBody"]
        .as_str()
        .unwrap_or("")
        .contains("SQLite WAL mode lets concurrent readers"));

    drop(audit_store);
    worker.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn agent_tool_calls_cache_replay_trajectory_and_sse_streaming() {
    let dir = std::env::temp_dir().join(format!(
        "edkvm_tool_cache_test_{}_{}",
        std::process::id(),
        edkvm_engine::domain::current_epoch_ms()
    ));
    let db_path = dir.join("tool_audit.db");
    let cfg = EdkvmConfig {
        openai_model: "gpt-4o".to_string(),
        data_dir: dir.to_string_lossy().to_string(),
        sqlite_path: db_path.to_string_lossy().to_string(),
        cache_tool_calls: true,
        enable_l2_global_sharing: true,
        enable_semantic_singleflight: true,
        reranker_base_url: String::new(),
        embedding_base_url: String::new(),
        ..EdkvmConfig::default()
    };
    let (state, worker) = AppState::new(cfg, false);
    let audit_store = std::sync::Arc::clone(&state.audit_store);
    let app = build_router(state);

    let (reg_status, _, _) = json_post(
        &app,
        "/v1/admin/eval-oracle",
        json!({
            "clear": true,
            "entries": [{
                "question": "Check live status for ORD-2026-881",
                "answer": "",
                "finishReason": "tool_calls",
                "toolCalls": [{
                    "id": "call_oracle_raw_1",
                    "type": "function",
                    "function": {
                        "name": "lookup_live_record",
                        "arguments": "{\"order_id\":\"ORD-2026-881\"}"
                    }
                }]
            }]
        }),
        &[],
    )
    .await;
    assert_eq!(reg_status, StatusCode::OK);

    let tools_schema = json!([{
        "type": "function",
        "function": {
            "name": "lookup_live_record",
            "description": "Lookup order status",
            "parameters": { "type": "object", "properties": { "order_id": { "type": "string" } } }
        }
    }]);

    // 1. Streaming request with tools -> Oracle emits tool_calls -> SSE includes delta.tool_calls + finish_reason="tool_calls"
    let r1 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "gpt-4o",
                        "stream": true,
                        "tools": tools_schema,
                        "messages": [{"role": "user", "content": "Check live status for ORD-2026-881"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r1.status(), StatusCode::OK);
    let r1_route = r1
        .headers()
        .get("x-edkvm-route")
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();
    assert_eq!(r1_route, "FULL_ORACLE");
    let r1_sse =
        String::from_utf8(to_bytes(r1.into_body(), usize::MAX).await.unwrap().to_vec()).unwrap();
    assert!(
        r1_sse.contains("lookup_live_record") && r1_sse.contains("\"tool_calls\""),
        "first SSE must include tool_calls delta: {r1_sse}"
    );

    // 2. Repeat exact tool-producing request -> hits LOCAL_DIRECT and replays SSE delta.tool_calls with fresh call_edkvm_* ID!
    let r2 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "gpt-4o",
                        "stream": true,
                        "tools": tools_schema,
                        "messages": [{"role": "user", "content": "Check live status for ORD-2026-881"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r2.status(), StatusCode::OK);
    let r2_route = r2
        .headers()
        .get("x-edkvm-route")
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();
    assert_eq!(r2_route, "LOCAL_DIRECT");
    let r2_sse =
        String::from_utf8(to_bytes(r2.into_body(), usize::MAX).await.unwrap().to_vec()).unwrap();
    assert!(
        r2_sse.contains("call_edkvm_") && r2_sse.contains("lookup_live_record"),
        "cached SSE must replay fresh call_edkvm_* tool_calls: {r2_sse}"
    );

    // 3. Tool observation loop (`role: "tool"`) uses exact canonical trajectory cache:
    //    - 1st call misses (`FULL_ORACLE`, `MISS_TRAJECTORY`)
    //    - 2nd call with different ephemeral call_id & identical tool content hits (`LOCAL_DIRECT`, `HIT_TRAJECTORY_EXACT`)
    //    - 3rd call with modified tool content misses (`FULL_ORACLE`, `MISS_TRAJECTORY`)
    let obs_body = |call_id: &str, tool_content: &str| {
        json!({
            "model": "gpt-4o",
            "tools": tools_schema,
            "messages": [
                {"role": "user", "content": "Check live status for ORD-2026-881"},
                {"role": "assistant", "content": null, "tool_calls": [{
                    "id": call_id,
                    "type": "function",
                    "function": {"name": "lookup_live_record", "arguments": "{\"order_id\":\"ORD-2026-881\"}"}
                }]},
                {"role": "tool", "tool_call_id": call_id, "content": tool_content}
            ]
        })
    };

    let (st3, j3, _) = json_post(
        &app,
        "/v1/chat/completions",
        obs_body("call_run_1", "status=DELIVERED"),
        &[],
    )
    .await;
    assert_eq!(st3, StatusCode::OK);
    assert_eq!(j3["edkvm"]["route"], "FULL_ORACLE");
    assert_eq!(j3["edkvm"]["decision_stage"], "MISS_TRAJECTORY");

    let (st4, j4, _) = json_post(
        &app,
        "/v1/chat/completions",
        obs_body("call_run_2", "status=DELIVERED"),
        &[],
    )
    .await;
    assert_eq!(st4, StatusCode::OK);
    assert_eq!(j4["edkvm"]["route"], "LOCAL_DIRECT");
    assert_eq!(j4["edkvm"]["decision_stage"], "HIT_TRAJECTORY_EXACT");

    let (st5, j5, _) = json_post(
        &app,
        "/v1/chat/completions",
        obs_body("call_run_3", "status=CANCELLED"),
        &[],
    )
    .await;
    assert_eq!(st5, StatusCode::OK);
    assert_eq!(j5["edkvm"]["route"], "FULL_ORACLE");
    assert_eq!(j5["edkvm"]["decision_stage"], "MISS_TRAJECTORY");

    drop(audit_store);
    worker.abort();
    let _ = std::fs::remove_dir_all(&dir);
}
