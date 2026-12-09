//! End-to-End Integration Tests for Agent Deep Cost Reduction & Tool-Level Reuse:
//! 1. Cross-Context Canonical Tool-Result Cache (`POST /v1/edkvm/tools/lookup` & `/store`),
//!    Passive Observation Harvesting from `role: tool` turns, Tenant/User Isolation, and
//!    Allowlist/Denylist + PII Guards.
//! 2. Tier-1.5 Cross-Context Suffix Tool-Loop Synthesis Cache (`HIT_TOOL_SUFFIX_SYNTHESIS`)
//!    across differing outer conversation histories (both sync and SSE streaming), with JSON
//!    argument & JSON tool-output key-order invariance and strict sensitivity to changed outputs.
//! 3. Prefix-Safe Multi-Turn Agent Context Compaction on cache miss (verifying exact upstream
//!    payloads: untouched `system` prefix, atomic recent `assistant(tool_calls)->tool` window,
//!    duplicate tool observation deduplication, structured JSON digest compaction, and real
//!    AdminStats + Prometheus `/metrics` accounting).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use serde_json::{json, Value};
use tower::ServiceExt;

use edkvm_engine::api::{build_router, AppState};
use edkvm_engine::domain::{EdkvmConfig, EdkvmResult, OracleProvider};
use edkvm_engine::ports::{OraclePort, OracleResult, OracleRuntimeConfig, UpstreamChatContext};

/// Capturing mock Oracle that records every `UpstreamChatContext` forwarded by the gateway.
struct CapturingAgentOracle {
    calls: AtomicUsize,
    captured_contexts: Mutex<Vec<Option<UpstreamChatContext>>>,
}

impl CapturingAgentOracle {
    fn new() -> Self {
        Self {
            calls: AtomicUsize::new(0),
            captured_contexts: Mutex::new(Vec::new()),
        }
    }

    fn call_count(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn last_context(&self) -> Option<UpstreamChatContext> {
        self.captured_contexts
            .lock()
            .expect("lock")
            .last()
            .cloned()
            .flatten()
    }

    fn synthesize_answer(&self, prompt: &str, ctx: Option<&UpstreamChatContext>) -> OracleResult {
        let trailing_tool = ctx
            .and_then(|c| {
                c.messages
                    .iter()
                    .rev()
                    .find(|m| m.get("role").and_then(|v| v.as_str()) == Some("tool"))
                    .and_then(|m| m.get("content").and_then(|v| v.as_str()))
            })
            .unwrap_or("");
        let answer = if !trailing_tool.is_empty() {
            format!("Synthesized agent report for [{prompt}] using observation: {trailing_tool}")
        } else {
            format!("Direct upstream response for: {prompt}")
        };
        OracleResult {
            text: answer,
            conclusion_code: "MOCK_OK".to_string(),
            slots: BTreeMap::new(),
            reasoning_steps: Vec::new(),
            tokens_used: 96,
            provider_used: OracleProvider::Mock,
            tool_calls: None,
            finish_reason: Some("stop".to_string()),
            prompt_tokens: None,
            completion_tokens: Some(32),
            upstream_cached_tokens: 0,
            upstream_ttft_ms: 4.0,
            upstream_total_ms: 8.0,
        }
    }
}

#[async_trait]
impl OraclePort for CapturingAgentOracle {
    async fn call(
        &self,
        prompt: &str,
        config: &OracleRuntimeConfig,
        reference_qa: &BTreeMap<String, String>,
    ) -> EdkvmResult<OracleResult> {
        self.call_with_context(prompt, None, config, reference_qa)
            .await
    }

    fn evaluate_mock(
        &self,
        prompt: &str,
        _reference_qa: &BTreeMap<String, String>,
    ) -> OracleResult {
        self.synthesize_answer(prompt, None)
    }

    async fn call_with_context(
        &self,
        prompt: &str,
        upstream_context: Option<&UpstreamChatContext>,
        _config: &OracleRuntimeConfig,
        _reference_qa: &BTreeMap<String, String>,
    ) -> EdkvmResult<OracleResult> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.captured_contexts
            .lock()
            .expect("lock")
            .push(upstream_context.cloned());
        Ok(self.synthesize_answer(prompt, upstream_context))
    }

    async fn call_with_context_stream(
        &self,
        prompt: &str,
        upstream_context: Option<&UpstreamChatContext>,
        _config: &OracleRuntimeConfig,
        _reference_qa: &BTreeMap<String, String>,
        chunk_tx: tokio::sync::mpsc::UnboundedSender<String>,
    ) -> EdkvmResult<OracleResult> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.captured_contexts
            .lock()
            .expect("lock")
            .push(upstream_context.cloned());
        let res = self.synthesize_answer(prompt, upstream_context);
        let _ = chunk_tx.send(res.text.clone());
        Ok(res)
    }
}

async fn json_post(
    app: &axum::Router,
    uri: &str,
    body: Value,
    extra_headers: &[(&str, &str)],
) -> (StatusCode, Value) {
    let mut req = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json");
    for (k, v) in extra_headers {
        req = req.header(*k, *v);
    }
    let resp = app
        .clone()
        .oneshot(req.body(Body::from(body.to_string())).expect("body"))
        .await
        .expect("oneshot");
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), 4 * 1024 * 1024)
        .await
        .expect("bytes");
    let json: Value = serde_json::from_slice(&bytes).unwrap_or(json!({}));
    (status, json)
}

async fn raw_get(app: &axum::Router, uri: &str) -> (StatusCode, String) {
    let req = Request::builder()
        .method("GET")
        .uri(uri)
        .body(Body::empty())
        .expect("req");
    let resp = app.clone().oneshot(req).await.expect("oneshot");
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), 4 * 1024 * 1024)
        .await
        .expect("bytes");
    (status, String::from_utf8_lossy(&bytes).to_string())
}

fn base_agent_config() -> EdkvmConfig {
    EdkvmConfig {
        cache_tool_calls: true,
        enable_tool_result_cache: true,
        enable_tool_suffix_synthesis_cache: true,
        enable_agent_context_compaction: true,
        agent_compaction_keep_recent_messages: 4,
        agent_compaction_tool_max_chars: 400,
        agent_compaction_assistant_max_chars: 600,
        cache_tool_denylist: vec!["delete_cluster".to_string(), "drop_table".to_string()],
        enable_l2_global_sharing: true,
        enable_pii_guard: true,
        enable_wal: false,
        ..Default::default()
    }
}

#[tokio::test]
async fn test_passive_tool_harvesting_canonical_lookup_isolation_and_guards() {
    let oracle = Arc::new(CapturingAgentOracle::new());
    let (state, _worker) = AppState::new_with_oracle(base_agent_config(), oracle.clone(), false);
    let app = build_router(state);

    let tools_schema = json!([{
        "type": "function",
        "function": {
            "name": "get_service_topology",
            "description": "Fetch read-only service dependency graph",
            "parameters": {
                "type": "object",
                "properties": {
                    "region": {"type": "string"},
                    "env": {"type": "string"}
                }
            }
        }
    }]);

    // 1. Agent executes a shared worker trajectory containing a completed read-tool observation.
    let (st, _) = json_post(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gpt-4o-mini",
            "temperature": 0.0,
            "tools": tools_schema,
            "messages": [
                {"role": "system", "content": "SRE assistant"},
                {"role": "user", "content": "Inspect prod topology in us-east-1"},
                {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_topo_1",
                        "type": "function",
                        "function": {
                            "name": "get_service_topology",
                            "arguments": "{\"region\":\"us-east-1\",\"env\":\"prod\"}"
                        }
                    }]
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_topo_1",
                    "content": "{\"services\":[\"gateway\",\"payments\",\"ledger\"],\"healthy\":true}"
                }
            ]
        }),
        &[("x-edkvm-tenant", "acme-corp")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(oracle.call_count(), 1);

    // 2. Completely separate caller queries `/v1/edkvm/tools/lookup` with REORDERED JSON keys!
    let (st_l, body_l) = json_post(
        &app,
        "/v1/edkvm/tools/lookup",
        json!({
            "toolName": "get_service_topology",
            "arguments": {"env": "prod", "region": "us-east-1"},
            "tenantId": "acme-corp",
            "userId": "bob"
        }),
        &[],
    )
    .await;
    assert_eq!(st_l, StatusCode::OK);
    assert_eq!(body_l["hit"], json!(true));
    assert_eq!(
        body_l["result"].as_str().unwrap(),
        "{\"services\":[\"gateway\",\"payments\",\"ledger\"],\"healthy\":true}"
    );
    assert_eq!(
        body_l["canonicalArguments"].as_str().unwrap(),
        "{\"env\":\"prod\",\"region\":\"us-east-1\"}"
    );

    // 3. Different tenant MUST NOT see acme-corp's cached tool result (strict tenant isolation).
    let (st_other, body_other) = json_post(
        &app,
        "/v1/edkvm/tools/lookup",
        json!({
            "toolName": "get_service_topology",
            "arguments": "{\"env\": \"prod\", \"region\": \"us-east-1\"}",
            "tenantId": "rival-inc"
        }),
        &[],
    )
    .await;
    assert_eq!(st_other, StatusCode::OK);
    assert_eq!(body_other["hit"], json!(false));

    // 4. Explicit store of a denylisted mutating tool MUST be blocked by policy guard.
    let (st_deny, body_deny) = json_post(
        &app,
        "/v1/edkvm/tools/store",
        json!({
            "toolName": "delete_cluster",
            "arguments": {"clusterId": "prod-9"},
            "result": "{\"deleted\":true}",
            "tenantId": "acme-corp",
            "shared": true
        }),
        &[],
    )
    .await;
    assert_eq!(st_deny, StatusCode::OK);
    assert_eq!(body_deny["stored"], json!(false));
    assert_eq!(body_deny["reason"], json!("tool_policy_blocked"));

    // 5. Explicit store containing PII/secret credentials MUST be rejected.
    let (st_pii, body_pii) = json_post(
        &app,
        "/v1/edkvm/tools/store",
        json!({
            "toolName": "get_service_topology",
            "arguments": {"env": "staging"},
            "result": "API token sk-1234567890abcdefghijklmnop leaked",
            "tenantId": "acme-corp",
            "shared": true
        }),
        &[],
    )
    .await;
    assert_eq!(st_pii, StatusCode::OK);
    assert_eq!(body_pii["stored"], json!(false));
    assert_eq!(body_pii["reason"], json!("contains_pii"));
}

#[tokio::test]
async fn test_cross_context_suffix_tool_loop_synthesis_sync_and_streaming() {
    let oracle = Arc::new(CapturingAgentOracle::new());
    let (state, _worker) = AppState::new_with_oracle(base_agent_config(), oracle.clone(), false);
    let app = build_router(state);

    let tools_schema = json!([{
        "type": "function",
        "function": {
            "name": "lookup_slo",
            "description": "Lookup service SLO metrics",
            "parameters": {"type": "object"}
        }
    }]);

    // 1. Conversation A warms exact trajectory + suffix synthesis cache.
    let (st_a, body_a) = json_post(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gpt-4o-mini",
            "temperature": 0.0,
            "tools": tools_schema,
            "messages": [
                {"role": "system", "content": "You are an SRE reliability assistant."},
                {"role": "user", "content": "How many pods are in staging?"},
                {"role": "assistant", "content": "Staging currently runs 6 pods."},
                {"role": "user", "content": "Summarize payment service SLO status for the last 7 days."},
                {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_conv_a_1",
                        "type": "function",
                        "function": {
                            "name": "lookup_slo",
                            "arguments": "{\"service\":\"payments\",\"window\":\"7d\"}"
                        }
                    }]
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_conv_a_1",
                    "content": "{\"availability\":99.98,\"error_budget_remaining\":0.74}"
                }
            ]
        }),
        &[("x-edkvm-tenant", "finops")],
    )
    .await;
    assert_eq!(st_a, StatusCode::OK);
    assert_eq!(oracle.call_count(), 1);
    assert_eq!(body_a["edkvm"]["route"], json!("FULL_ORACLE"));
    let expected_answer = body_a["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_string();

    // 2. Conversation B has COMPLETELY DIFFERENT earlier turns, reordered JSON args, different
    //    tool_call_id, AND reordered JSON keys in the tool observation -> MUST HIT via suffix cache!
    let (st_b, body_b) = json_post(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gpt-4o-mini",
            "temperature": 0.0,
            "tools": tools_schema,
            "messages": [
                {"role": "system", "content": "You are an SRE reliability assistant."},
                {"role": "user", "content": "Completely different topic: explain Raft consensus."},
                {"role": "assistant", "content": "Raft uses leader election and replicated logs."},
                {"role": "user", "content": "Another unrelated turn about TLS 1.3 handshake."},
                {"role": "assistant", "content": "TLS 1.3 completes in 1-RTT."},
                {"role": "user", "content": "Summarize payment service SLO status for the last 7 days."},
                {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_conv_b_999",
                        "type": "function",
                        "function": {
                            "name": "lookup_slo",
                            "arguments": "{ \"window\": \"7d\", \"service\": \"payments\" }"
                        }
                    }]
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_conv_b_999",
                    "content": "{ \"error_budget_remaining\": 0.74, \"availability\": 99.98 }"
                }
            ]
        }),
        &[("x-edkvm-tenant", "finops")],
    )
    .await;
    assert_eq!(st_b, StatusCode::OK);
    assert_eq!(
        oracle.call_count(),
        1,
        "cross-context suffix hit must not invoke upstream oracle"
    );
    assert_eq!(body_b["edkvm"]["route"], json!("LOCAL_DIRECT"));
    assert_eq!(
        body_b["edkvm"]["decision_stage"],
        json!("HIT_TOOL_SUFFIX_SYNTHESIS")
    );
    assert_eq!(
        body_b["choices"][0]["message"]["content"].as_str().unwrap(),
        expected_answer
    );

    // 3. Conversation C uses SSE streaming with another different earlier history -> immediate SSE hit!
    let req_stream = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .header("x-edkvm-tenant", "finops")
        .body(Body::from(
            json!({
                "model": "gpt-4o-mini",
                "temperature": 0.0,
                "stream": true,
                "tools": tools_schema,
                "messages": [
                    {"role": "system", "content": "You are an SRE reliability assistant."},
                    {"role": "user", "content": "Streaming thread opener"},
                    {"role": "assistant", "content": "Ready."},
                    {"role": "user", "content": "Summarize payment service SLO status for the last 7 days."},
                    {
                        "role": "assistant",
                        "content": null,
                        "tool_calls": [{
                            "id": "call_stream_77",
                            "type": "function",
                            "function": {
                                "name": "lookup_slo",
                                "arguments": "{\"window\":\"7d\",\"service\":\"payments\"}"
                            }
                        }]
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_stream_77",
                        "content": "{\"availability\":99.98,\"error_budget_remaining\":0.74}"
                    }
                ]
            })
            .to_string(),
        ))
        .expect("req");
    let resp_stream = app.clone().oneshot(req_stream).await.expect("oneshot");
    assert_eq!(resp_stream.status(), StatusCode::OK);
    assert_eq!(
        resp_stream
            .headers()
            .get("x-edkvm-route")
            .and_then(|v| v.to_str().ok()),
        Some("LOCAL_DIRECT")
    );
    let sse_bytes = to_bytes(resp_stream.into_body(), 4 * 1024 * 1024)
        .await
        .expect("sse bytes");
    let sse_text = String::from_utf8_lossy(&sse_bytes);
    let mut assembled = String::new();
    for line in sse_text.lines() {
        if let Some(data) = line.strip_prefix("data: ") {
            if data == "[DONE]" {
                continue;
            }
            if let Ok(chunk) = serde_json::from_str::<Value>(data) {
                if let Some(piece) = chunk["choices"][0]["delta"]["content"].as_str() {
                    assembled.push_str(piece);
                }
            }
        }
    }
    assert_eq!(assembled, expected_answer);
    assert_eq!(oracle.call_count(), 1);
    let (st_mid, mid_raw) = raw_get(&app, "/v1/admin/stats").await;
    assert_eq!(st_mid, StatusCode::OK);
    let mid_stats: Value = serde_json::from_str(&mid_raw).expect("stats json");
    assert_eq!(mid_stats["toolSuffixSynthesisHits"], json!(2));

    // 4. Conversation D changes the tool observation value -> MUST MISS and call upstream!
    let (st_d, body_d) = json_post(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gpt-4o-mini",
            "temperature": 0.0,
            "tools": tools_schema,
            "messages": [
                {"role": "system", "content": "You are an SRE reliability assistant."},
                {"role": "user", "content": "Different earlier chat"},
                {"role": "assistant", "content": "Acknowledged."},
                {"role": "user", "content": "Summarize payment service SLO status for the last 7 days."},
                {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_conv_d_1",
                        "type": "function",
                        "function": {
                            "name": "lookup_slo",
                            "arguments": "{\"service\":\"payments\",\"window\":\"7d\"}"
                        }
                    }]
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_conv_d_1",
                    "content": "{\"availability\":98.50,\"error_budget_remaining\":0.12}"
                }
            ]
        }),
        &[("x-edkvm-tenant", "finops")],
    )
    .await;
    assert_eq!(st_d, StatusCode::OK);
    assert_eq!(oracle.call_count(), 2);
    assert_eq!(body_d["edkvm"]["route"], json!("FULL_ORACLE"));
}

#[tokio::test]
async fn test_prefix_safe_multi_turn_context_compaction_and_prometheus_metrics() {
    let oracle = Arc::new(CapturingAgentOracle::new());
    let (state, _worker) = AppState::new_with_oracle(base_agent_config(), oracle.clone(), false);
    let app = build_router(state);

    let large_tool_json = json!({
        "cluster": "prod-us-east-1",
        "namespace": "checkout",
        "instances": (0..80)
            .map(|i| format!("pod-checkout-worker-{i:03}-ready-az1"))
            .collect::<Vec<_>>(),
        "latency_ms": {"p50": 11.2, "p95": 34.8, "p99": 67.5},
        "healthy_count": 80
    })
    .to_string();
    let verbose_old_assistant =
        "Detailed incident checklist item for legacy cluster audit. ".repeat(35);
    let sys_msg = json!({"role": "system", "content": "Immutable SRE system prompt prefix v42."});

    let messages = vec![
        sys_msg.clone(),
        // Old turn 1 (identical tool output to turn 2 -> should be deduplicated)
        json!({"role": "user", "content": "Dump checkout cluster pods for first check"}),
        json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [{
                "id": "call_old_1",
                "type": "function",
                "function": {"name": "list_pods", "arguments": "{\"ns\":\"checkout\"}"}
            }]
        }),
        json!({"role": "tool", "tool_call_id": "call_old_1", "content": large_tool_json.clone()}),
        json!({"role": "assistant", "content": verbose_old_assistant.clone()}),
        // Old turn 2 (oversized tool JSON -> should be compacted to structural JSON digest)
        json!({"role": "user", "content": "Re-verify checkout pods after rollout"}),
        json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [{
                "id": "call_old_2",
                "type": "function",
                "function": {"name": "list_pods", "arguments": "{\"ns\":\"checkout\"}"}
            }]
        }),
        json!({"role": "tool", "tool_call_id": "call_old_2", "content": large_tool_json.clone()}),
        json!({"role": "assistant", "content": "Rollout verified with 80 pods."}),
        // Recent active exchange (must be forwarded 100% verbatim!)
        json!({"role": "user", "content": "Now summarize current billing queue depth"}),
        json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [{
                "id": "call_recent_3",
                "type": "function",
                "function": {"name": "get_queue_depth", "arguments": "{\"queue\":\"billing\"}"}
            }]
        }),
        json!({"role": "tool", "tool_call_id": "call_recent_3", "content": "{\"queue\":\"billing\",\"depth\":17}"}),
    ];

    let (st, _) = json_post(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gpt-4o",
            "temperature": 0.0,
            "messages": messages
        }),
        &[("x-edkvm-tenant", "ops-team")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(oracle.call_count(), 1);

    // Inspect the exact compacted message array forwarded to upstream oracle!
    let captured = oracle
        .last_context()
        .expect("upstream context should be captured");
    assert_eq!(captured.messages.len(), messages.len());
    // 1. System prefix preserved byte-for-byte
    assert_eq!(captured.messages[0], sys_msg);
    // 2. Old duplicate tool message deduplicated with reference to call_old_2
    let old1 = captured.messages[3]["content"].as_str().unwrap();
    assert!(
        old1.contains("ED-KVM compacted duplicate tool observation")
            && old1.contains("tool_call_id=call_old_2"),
        "old1={old1}"
    );
    // 3. Verbose older assistant reply compacted
    let old_asst = captured.messages[4]["content"].as_str().unwrap();
    assert!(
        old_asst.len() < verbose_old_assistant.len()
            && old_asst.contains("ED-KVM compacted assistant"),
        "old_asst={old_asst}"
    );
    // 4. Old large tool JSON compacted into structural digest keeping top-level keys
    let old2 = captured.messages[7]["content"].as_str().unwrap();
    assert!(
        old2.len() < large_tool_json.len()
            && old2.contains("ED-KVM tool json digest")
            && old2.contains("instances[len=80]"),
        "old2={old2}"
    );
    // 5. Recent assistant(tool_calls) + tool pair preserved 100% verbatim
    assert_eq!(captured.messages[10]["role"], messages[10]["role"]);
    assert_eq!(
        captured.messages[10]["tool_calls"],
        messages[10]["tool_calls"]
    );
    assert_eq!(captured.messages[11], messages[11]);

    // Verify AdminStatsSnapshot & Prometheus /metrics expose all 5 new Agent metrics.
    let (st_stats, stats_raw) = raw_get(&app, "/v1/admin/stats").await;
    assert_eq!(st_stats, StatusCode::OK);
    let stats: Value = serde_json::from_str(&stats_raw).expect("stats json");
    assert!(
        stats["agentContextCompactions"].as_u64().unwrap_or(0) >= 1,
        "stats={stats}"
    );
    assert!(
        stats["agentContextTokensSaved"].as_u64().unwrap_or(0) > 500,
        "stats={stats}"
    );
    assert!(
        stats["toolResultCacheStores"].as_u64().unwrap_or(0) >= 2,
        "stats={stats}"
    );

    let (st_prom, prom_text) = raw_get(&app, "/metrics").await;
    assert_eq!(st_prom, StatusCode::OK);
    for metric in [
        "edkvm_tool_result_cache_hits_total",
        "edkvm_tool_result_cache_stores_total",
        "edkvm_tool_suffix_synthesis_hits_total",
        "edkvm_agent_context_compactions_total",
        "edkvm_agent_context_tokens_saved_total",
    ] {
        assert!(
            prom_text.contains(metric),
            "Prometheus output missing {metric}"
        );
    }
}
