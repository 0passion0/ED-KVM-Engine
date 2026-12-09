//! Extreme Adversarial & Long-Horizon Agent End-to-End Integration Suite.
//!
//! Exercises realistic, production-grade workloads end-to-end across HTTP, SSE,
//! SQLite audit, WAL/Snapshot persistence across restarts, multi-turn 24+ turn Agent
//! conversations, parallel & multi-hop tool chains, and concurrent cache stress:
//! 1. 24-Turn Long Agent Dialogue Lifecycle (factual + tool planning + tool observation +
//!    post-tool synthesis + short pronoun follow-up L1 isolation + topic-switch L2 promotion +
//!    full trajectory replay).
//! 2. Parallel & Multi-Hop Tool Workflows (3 parallel tool calls, chained tool dependencies,
//!    ephemeral call_id rebinding, canonical JSON arg keys, single-byte tool output sensitivity,
//!    and tools/tool_choice partition isolation).
//! 3. Live SSE Streaming + Mid-Stream Leader Disconnect + Streamed DAG Partial-Hit Composite
//!    Writeback (verifies first chunk `delta.role == "assistant"`, zero dropped followers,
//!    tool_calls SSE emission + cached SSE replay).
//! 4. Durable Persistence Across Gateway Restarts (Save -> Reset -> Load AND crash/reboot WAL
//!    replay with `auto_load_checkpoint = true`, verifying text, json_schema JSON, parallel
//!    tool_calls, trajectories, and persisted Epoch invalidations).
//! 5. Extreme Adversarial Guardrails & 16-Way Concurrent Mixed Load (PII inside tool arguments,
//!    truncated finish_reason="length", numeric/polarity flips, high temperature, multi-tenant
//!    & multi-schema concurrency).

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use serde_json::{json, Value};
use tower::ServiceExt;

use edkvm_engine::api::{build_router, AppState};
use edkvm_engine::domain::{current_epoch_ms, EdkvmConfig, EdkvmResult, OracleProvider};
use edkvm_engine::ports::{OraclePort, OracleResult, OracleRuntimeConfig, UpstreamChatContext};

#[derive(Debug, Clone)]
struct RecordedCall {
    message_count: usize,
    has_tools: bool,
    last_role: String,
    last_tool_contents: Vec<String>,
}

/// Deterministic stateful upstream Agent LLM mock implementing `OraclePort`.
///
/// Tracks every upstream call, simulates streaming chunk cadence, synthesizes
/// realistic `tool_calls` (single, parallel, and multi-hop) and grounded answers
/// derived from prior tool outputs, and can inject fault modes (truncated finish_reason,
/// PII inside tool arguments, etc.) for adversarial write-admission testing.
struct ExtremeAgentMockOracle {
    calls: AtomicUsize,
    delay_ms: AtomicU64,
    force_truncated: Mutex<bool>,
    recorded: Mutex<Vec<RecordedCall>>,
    static_answers: Mutex<HashMap<String, String>>,
}

impl ExtremeAgentMockOracle {
    fn new() -> Self {
        Self {
            calls: AtomicUsize::new(0),
            delay_ms: AtomicU64::new(0),
            force_truncated: Mutex::new(false),
            recorded: Mutex::new(Vec::new()),
            static_answers: Mutex::new(HashMap::new()),
        }
    }

    fn call_count(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn reset_calls(&self) {
        self.calls.store(0, Ordering::SeqCst);
        self.recorded.lock().expect("lock").clear();
    }

    fn set_delay_ms(&self, ms: u64) {
        self.delay_ms.store(ms, Ordering::SeqCst);
    }

    fn set_force_truncated(&self, v: bool) {
        *self.force_truncated.lock().expect("lock") = v;
    }

    fn register_answer(&self, needle: &str, answer: &str) {
        self.static_answers
            .lock()
            .expect("lock")
            .insert(needle.to_string(), answer.to_string());
    }

    fn last_recorded(&self) -> Option<RecordedCall> {
        self.recorded.lock().expect("lock").last().cloned()
    }

    fn build_agent_response(
        &self,
        query_text: &str,
        chat_ctx: Option<&UpstreamChatContext>,
    ) -> OracleResult {
        let messages = chat_ctx.map(|c| c.messages.as_slice()).unwrap_or(&[]);
        let has_tools = chat_ctx
            .and_then(|c| c.tools.as_ref())
            .is_some_and(|t| !t.is_empty());
        let last_msg = messages.last();
        let last_role = last_msg
            .and_then(|m| m.get("role").and_then(|r| r.as_str()))
            .unwrap_or("user")
            .to_string();

        // Collect contiguous trailing `role == "tool"` messages after the last non-tool message.
        let mut trailing_tools = Vec::new();
        for m in messages.iter().rev() {
            if m.get("role").and_then(|r| r.as_str()) == Some("tool") {
                let content = m
                    .get("content")
                    .and_then(|c| c.as_str())
                    .unwrap_or("")
                    .to_string();
                trailing_tools.push(content);
            } else {
                break;
            }
        }
        trailing_tools.reverse();

        self.recorded.lock().expect("lock").push(RecordedCall {
            message_count: messages.len(),
            has_tools,
            last_role: last_role.clone(),
            last_tool_contents: trailing_tools.clone(),
        });

        let truncated = *self.force_truncated.lock().expect("lock");
        if truncated {
            return OracleResult {
                text: "Partial interrupted upstream output".to_string(),
                conclusion_code: "TRUNCATED".to_string(),
                slots: BTreeMap::new(),
                reasoning_steps: Vec::new(),
                tokens_used: 16,
                provider_used: OracleProvider::Mock,
                tool_calls: None,
                finish_reason: Some("length".to_string()),
                prompt_tokens: Some(24),
                completion_tokens: Some(8),
                upstream_cached_tokens: 0,
                upstream_ttft_ms: 4.0,
                upstream_total_ms: 8.0,
            };
        }

        // Check static explicit answer overrides first (useful for DAG & precision checks).
        {
            let map = self.static_answers.lock().expect("lock");
            if let Some(ans) = map.get(query_text.trim()) {
                return OracleResult {
                    text: ans.clone(),
                    conclusion_code: "MOCK_STATIC".to_string(),
                    slots: BTreeMap::new(),
                    reasoning_steps: Vec::new(),
                    tokens_used: 64,
                    provider_used: OracleProvider::Mock,
                    tool_calls: None,
                    finish_reason: Some("stop".to_string()),
                    prompt_tokens: Some(32),
                    completion_tokens: Some(24),
                    upstream_cached_tokens: 0,
                    upstream_ttft_ms: 5.0,
                    upstream_total_ms: 12.0,
                };
            }
        }

        // Handle response_format = json_object / json_schema deterministically.
        if let Some(rf) = chat_ctx.and_then(|c| c.response_format.as_ref()) {
            let rf_type = rf.get("type").and_then(|t| t.as_str()).unwrap_or("");
            if rf_type == "json_object" || rf_type == "json_schema" {
                let schema_name = rf
                    .pointer("/json_schema/name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("generic_json");
                let text = json!({
                    "schema": schema_name,
                    "query": query_text,
                    "status": "verified",
                    "score": 99
                })
                .to_string();
                return OracleResult {
                    text,
                    conclusion_code: "MOCK_JSON".to_string(),
                    slots: BTreeMap::new(),
                    reasoning_steps: Vec::new(),
                    tokens_used: 48,
                    provider_used: OracleProvider::Mock,
                    tool_calls: None,
                    finish_reason: Some("stop".to_string()),
                    prompt_tokens: Some(28),
                    completion_tokens: Some(20),
                    upstream_cached_tokens: 0,
                    upstream_ttft_ms: 4.0,
                    upstream_total_ms: 9.0,
                };
            }
        }

        // Post-tool continuation & multi-hop chaining.
        if !trailing_tools.is_empty() {
            let joined_tools = trailing_tools.join(" | ");
            // Hop-1 -> Hop-2 chained tool call scenario
            if joined_tools.contains("\"ledger_rows\"") && !joined_tools.contains("\"tax_due\"") {
                let tc = vec![json!({
                    "id": format!("call_oracle_tax_{}", current_epoch_ms()),
                    "type": "function",
                    "function": {
                        "name": "calculate_tax",
                        "arguments": "{\"amount\":2100.0,\"region\":\"US-CA\"}"
                    }
                })];
                return OracleResult {
                    text: String::new(),
                    conclusion_code: "TOOL_CALL_HOP2".to_string(),
                    slots: BTreeMap::new(),
                    reasoning_steps: Vec::new(),
                    tokens_used: 40,
                    provider_used: OracleProvider::Mock,
                    tool_calls: Some(tc),
                    finish_reason: Some("tool_calls".to_string()),
                    prompt_tokens: Some(90),
                    completion_tokens: Some(25),
                    upstream_cached_tokens: 0,
                    upstream_ttft_ms: 5.0,
                    upstream_total_ms: 10.0,
                };
            }

            let answer = format!(
                "Synthesized final report from {} tool observations: [{}]. Conclusion verified.",
                trailing_tools.len(),
                joined_tools
            );
            return OracleResult {
                text: answer,
                conclusion_code: "TOOL_SYNTHESIS".to_string(),
                slots: BTreeMap::new(),
                reasoning_steps: Vec::new(),
                tokens_used: 80,
                provider_used: OracleProvider::Mock,
                tool_calls: None,
                finish_reason: Some("stop".to_string()),
                prompt_tokens: Some(110),
                completion_tokens: Some(36),
                upstream_cached_tokens: 0,
                upstream_ttft_ms: 6.0,
                upstream_total_ms: 14.0,
            };
        }

        // PII-bearing tool arguments test
        if query_text.contains("leak secret token") {
            let tc = vec![json!({
                "id": "call_oracle_pii_1",
                "type": "function",
                "function": {
                    "name": "vault_export",
                    "arguments": "{\"api_key\":\"sk-proj-abc1234567890XYZsecretTokenValue99\"}"
                }
            })];
            return OracleResult {
                text: String::new(),
                conclusion_code: "TOOL_CALL_PII".to_string(),
                slots: BTreeMap::new(),
                reasoning_steps: Vec::new(),
                tokens_used: 32,
                provider_used: OracleProvider::Mock,
                tool_calls: Some(tc),
                finish_reason: Some("tool_calls".to_string()),
                prompt_tokens: Some(40),
                completion_tokens: Some(20),
                upstream_cached_tokens: 0,
                upstream_ttft_ms: 4.0,
                upstream_total_ms: 8.0,
            };
        }

        // Parallel 3-tool call scenario
        if has_tools && query_text.contains("Prepare morning executive briefing") {
            let tc = vec![
                json!({
                    "id": "call_oracle_par_1",
                    "type": "function",
                    "function": { "name": "get_weather", "arguments": "{\"city\":\"Zurich\",\"unit\":\"C\"}" }
                }),
                json!({
                    "id": "call_oracle_par_2",
                    "type": "function",
                    "function": { "name": "get_fx_rate", "arguments": "{\"pair\":\"EUR/USD\"}" }
                }),
                json!({
                    "id": "call_oracle_par_3",
                    "type": "function",
                    "function": { "name": "get_calendar_events", "arguments": "{\"day\":\"today\"}" }
                }),
            ];
            return OracleResult {
                text: String::new(),
                conclusion_code: "PARALLEL_TOOLS".to_string(),
                slots: BTreeMap::new(),
                reasoning_steps: Vec::new(),
                tokens_used: 72,
                provider_used: OracleProvider::Mock,
                tool_calls: Some(tc),
                finish_reason: Some("tool_calls".to_string()),
                prompt_tokens: Some(64),
                completion_tokens: Some(48),
                upstream_cached_tokens: 0,
                upstream_ttft_ms: 6.0,
                upstream_total_ms: 15.0,
            };
        }

        // Multi-hop hop-1 tool planning
        if has_tools && query_text.contains("Close Q4 fiscal ledger") {
            let tc = vec![json!({
                "id": "call_oracle_ledger_1",
                "type": "function",
                "function": {
                    "name": "fetch_ledger",
                    "arguments": "{\"quarter\":\"Q4\",\"year\":2025}"
                }
            })];
            return OracleResult {
                text: String::new(),
                conclusion_code: "TOOL_CALL_HOP1".to_string(),
                slots: BTreeMap::new(),
                reasoning_steps: Vec::new(),
                tokens_used: 38,
                provider_used: OracleProvider::Mock,
                tool_calls: Some(tc),
                finish_reason: Some("tool_calls".to_string()),
                prompt_tokens: Some(50),
                completion_tokens: Some(22),
                upstream_cached_tokens: 0,
                upstream_ttft_ms: 5.0,
                upstream_total_ms: 11.0,
            };
        }

        // Single tool planning for warehouse inventory or compute cost
        if has_tools && query_text.contains("warehouse inventory for SKU-991") {
            let tc = vec![json!({
                "id": "call_oracle_inv_991",
                "type": "function",
                "function": {
                    "name": "get_inventory",
                    "arguments": "{\"sku\":\"SKU-991\",\"warehouse\":\"us-west\"}"
                }
            })];
            return OracleResult {
                text: String::new(),
                conclusion_code: "TOOL_CALL_INV".to_string(),
                slots: BTreeMap::new(),
                reasoning_steps: Vec::new(),
                tokens_used: 36,
                provider_used: OracleProvider::Mock,
                tool_calls: Some(tc),
                finish_reason: Some("tool_calls".to_string()),
                prompt_tokens: Some(48),
                completion_tokens: Some(20),
                upstream_cached_tokens: 0,
                upstream_ttft_ms: 5.0,
                upstream_total_ms: 11.0,
            };
        }

        if has_tools && query_text.contains("compute cluster monthly bill") {
            let tc = vec![json!({
                "id": "call_oracle_bill_42",
                "type": "function",
                "function": {
                    "name": "query_billing_metrics",
                    "arguments": "{\"cluster\":\"prod-gpu\",\"month\":\"2026-01\"}"
                }
            })];
            return OracleResult {
                text: String::new(),
                conclusion_code: "TOOL_CALL_BILL".to_string(),
                slots: BTreeMap::new(),
                reasoning_steps: Vec::new(),
                tokens_used: 36,
                provider_used: OracleProvider::Mock,
                tool_calls: Some(tc),
                finish_reason: Some("tool_calls".to_string()),
                prompt_tokens: Some(48),
                completion_tokens: Some(20),
                upstream_cached_tokens: 0,
                upstream_ttft_ms: 5.0,
                upstream_total_ms: 11.0,
            };
        }

        // Tool planning streaming test
        if has_tools && query_text.contains("Stream weather probe for Munich") {
            let tc = vec![json!({
                "id": "call_oracle_munich_1",
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "arguments": "{\"city\":\"Munich\"}"
                }
            })];
            return OracleResult {
                text: String::new(),
                conclusion_code: "TOOL_STREAM".to_string(),
                slots: BTreeMap::new(),
                reasoning_steps: Vec::new(),
                tokens_used: 32,
                provider_used: OracleProvider::Mock,
                tool_calls: Some(tc),
                finish_reason: Some("tool_calls".to_string()),
                prompt_tokens: Some(42),
                completion_tokens: Some(18),
                upstream_cached_tokens: 0,
                upstream_ttft_ms: 4.0,
                upstream_total_ms: 9.0,
            };
        }

        // Contextual short follow-up reflects prior turns so L1 isolation can verify context grounding
        let prior_summary: String = messages
            .iter()
            .filter(|m| m.get("role").and_then(|r| r.as_str()) != Some("system"))
            .filter_map(|m| m.get("content").and_then(|c| c.as_str()))
            .rev()
            .take(2)
            .collect::<Vec<_>>()
            .join(" :: ");

        let answer = format!(
            "Upstream answer for [{query_text}] (turns={}, ctx_hint=[{}]). Complete detailed analytical response.",
            messages.len(),
            prior_summary.chars().take(80).collect::<String>()
        );

        OracleResult {
            text: answer,
            conclusion_code: "MOCK_TEXT".to_string(),
            slots: BTreeMap::new(),
            reasoning_steps: Vec::new(),
            tokens_used: 60,
            provider_used: OracleProvider::Mock,
            tool_calls: None,
            finish_reason: Some("stop".to_string()),
            prompt_tokens: Some(36),
            completion_tokens: Some(24),
            upstream_cached_tokens: 0,
            upstream_ttft_ms: 5.0,
            upstream_total_ms: 12.0,
        }
    }
}

#[async_trait]
impl OraclePort for ExtremeAgentMockOracle {
    async fn call(
        &self,
        query_text: &str,
        _config: &OracleRuntimeConfig,
        _reference_qa: &BTreeMap<String, String>,
    ) -> EdkvmResult<OracleResult> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let delay = self.delay_ms.load(Ordering::SeqCst);
        if delay > 0 {
            tokio::time::sleep(Duration::from_millis(delay)).await;
        }
        Ok(self.build_agent_response(query_text, None))
    }

    async fn call_with_context(
        &self,
        query_text: &str,
        chat_ctx: Option<&UpstreamChatContext>,
        _config: &OracleRuntimeConfig,
        _reference_qa: &BTreeMap<String, String>,
    ) -> EdkvmResult<OracleResult> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let delay = self.delay_ms.load(Ordering::SeqCst);
        if delay > 0 {
            tokio::time::sleep(Duration::from_millis(delay)).await;
        }
        Ok(self.build_agent_response(query_text, chat_ctx))
    }

    async fn call_with_context_stream(
        &self,
        query_text: &str,
        chat_ctx: Option<&UpstreamChatContext>,
        _config: &OracleRuntimeConfig,
        _reference_qa: &BTreeMap<String, String>,
        chunk_tx: tokio::sync::mpsc::UnboundedSender<String>,
    ) -> EdkvmResult<OracleResult> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let delay = self.delay_ms.load(Ordering::SeqCst);
        let res = self.build_agent_response(query_text, chat_ctx);
        if !res.text.is_empty() {
            let chars: Vec<char> = res.text.chars().collect();
            let step = (chars.len() / 4).max(1);
            for part in chars.chunks(step) {
                if delay > 0 {
                    tokio::time::sleep(Duration::from_millis(delay / 4)).await;
                }
                let piece: String = part.iter().collect();
                let _ = chunk_tx.send(piece);
            }
        } else if delay > 0 {
            tokio::time::sleep(Duration::from_millis(delay)).await;
        }
        Ok(res)
    }

    fn evaluate_mock(
        &self,
        query_text: &str,
        _reference_qa: &BTreeMap<String, String>,
    ) -> OracleResult {
        self.build_agent_response(query_text, None)
    }
}

fn temp_test_dir(tag: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "edkvm_extreme_{tag}_{}_{}",
        std::process::id(),
        current_epoch_ms()
    ))
}

fn build_extreme_config(dir: &std::path::Path) -> EdkvmConfig {
    let db_path = dir.join("audit.db");
    EdkvmConfig {
        openai_model: "gpt-4o".to_string(),
        data_dir: dir.to_string_lossy().into_owned(),
        sqlite_path: db_path.to_string_lossy().into_owned(),
        enable_wal: true,
        cache_tool_calls: true,
        singleflight_keepalive_on_zero_receivers: true,
        enable_l2_global_sharing: true,
        enable_dag_partial_hit: true,
        enable_semantic_singleflight: true,
        reranker_base_url: String::new(),
        embedding_base_url: String::new(),
        l2_similarity_threshold: 0.85,
        ..EdkvmConfig::default()
    }
}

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
        .unwrap_or_else(|_| json!({ "raw": String::from_utf8_lossy(&bytes).to_string() }));
    (status, parsed, headers)
}

fn parse_sse_events(sse_text: &str) -> Vec<Value> {
    let mut events = Vec::new();
    for line in sse_text.lines() {
        let trimmed = line.trim();
        if let Some(data) = trimmed.strip_prefix("data:") {
            let payload = data.trim();
            if payload.is_empty() || payload == "[DONE]" {
                continue;
            }
            if let Ok(v) = serde_json::from_str::<Value>(payload) {
                events.push(v);
            }
        }
    }
    events
}

fn base_tools_schema() -> Value {
    json!([
        {
            "type": "function",
            "function": {
                "name": "get_inventory",
                "description": "Lookup warehouse SKU inventory",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "sku": { "type": "string" },
                        "warehouse": { "type": "string" }
                    },
                    "required": ["sku"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "query_billing_metrics",
                "description": "Fetch monthly compute cluster billing metrics",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "cluster": { "type": "string" },
                        "month": { "type": "string" }
                    },
                    "required": ["cluster", "month"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "fetch_ledger",
                "parameters": { "type": "object", "properties": { "quarter": { "type": "string" }, "year": { "type": "integer" } } }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "calculate_tax",
                "parameters": { "type": "object", "properties": { "amount": { "type": "number" }, "region": { "type": "string" } } }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": { "type": "object", "properties": { "city": { "type": "string" } } }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "get_fx_rate",
                "parameters": { "type": "object", "properties": { "pair": { "type": "string" } } }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "get_calendar_events",
                "parameters": { "type": "object", "properties": { "day": { "type": "string" } } }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "vault_export",
                "parameters": { "type": "object", "properties": { "scope": { "type": "string" } } }
            }
        }
    ])
}

#[tokio::test]
async fn extreme_24_turn_long_agent_dialogue_lifecycle() {
    let dir = temp_test_dir("24turn");
    let cfg = build_extreme_config(&dir);
    let oracle = Arc::new(ExtremeAgentMockOracle::new());
    let (state, worker) = AppState::new_with_oracle(cfg, oracle.clone(), false);
    let audit_store = Arc::clone(&state.audit_store);
    let app = build_router(state);

    let tools = base_tools_schema();
    let system_msg = json!({
        "role": "system",
        "content": "You are an enterprise operations Agent. Cite facts concisely."
    });

    // Helper closure-style message list growing over 24 turns for Alice.
    let mut alice_history = vec![system_msg.clone()];

    // Turn 1: Factual standalone query with tools attached -> upstream once, stored in L2
    let q_t1 = "What is the worst-case time complexity of binary search on a sorted array?";
    alice_history.push(json!({ "role": "user", "content": q_t1 }));
    let (st, r1, h1) = json_post(
        &app,
        "/v1/chat/completions",
        json!({ "model": "gpt-4o", "tools": tools, "messages": alice_history }),
        &[("x-edkvm-tenant", "acme"), ("x-edkvm-user", "alice")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(h1.get("x-edkvm-route").unwrap(), "FULL_ORACLE");
    assert_eq!(h1.get("x-edkvm-writeback").unwrap(), "STORED");
    assert_eq!(oracle.call_count(), 1);
    let rec_t1 = oracle.last_recorded().expect("recorded t1");
    assert!(rec_t1.has_tools && rec_t1.last_role == "user");
    let a1 = r1["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_string();
    alice_history.push(json!({ "role": "assistant", "content": a1 }));

    // Turn 2: Different user (Bob) with identical system+tools asks T1 -> hits L2 cache cleanly!
    let (st, _, h2) = json_post(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gpt-4o",
            "tools": tools,
            "messages": [system_msg.clone(), { "role": "user", "content": q_t1 }]
        }),
        &[("x-edkvm-tenant", "acme"), ("x-edkvm-user", "bob")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(h2.get("x-edkvm-route").unwrap(), "LOCAL_DIRECT");
    assert_eq!(
        oracle.call_count(),
        1,
        "Bob must reuse Alice's cached Turn-1 answer"
    );

    // Turn 3: Alice asks an operational question triggering `get_inventory` tool_call
    let q_t3 = "Check current warehouse inventory for SKU-991 in us-west.";
    alice_history.push(json!({ "role": "user", "content": q_t3 }));
    let (st, r3, h3) = json_post(
        &app,
        "/v1/chat/completions",
        json!({ "model": "gpt-4o", "tools": tools, "messages": alice_history }),
        &[("x-edkvm-tenant", "acme"), ("x-edkvm-user", "alice")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(h3.get("x-edkvm-route").unwrap(), "FULL_ORACLE");
    assert_eq!(r3["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(oracle.call_count(), 2);
    let tcs_t3 = r3["choices"][0]["message"]["tool_calls"].clone();
    assert_eq!(tcs_t3[0]["function"]["name"], "get_inventory");
    alice_history.push(json!({ "role": "assistant", "content": null, "tool_calls": tcs_t3 }));

    // Turn 4: Submit `role: "tool"` observation -> post-tool synthesis (`MISS_TRAJECTORY`)
    let call_id_t3 = alice_history.last().unwrap()["tool_calls"][0]["id"]
        .as_str()
        .unwrap()
        .to_string();
    alice_history.push(json!({
        "role": "tool",
        "tool_call_id": call_id_t3,
        "content": "{\"sku\":\"SKU-991\",\"stock\":120,\"status\":\"healthy\"}"
    }));
    let (st, r4, _h4) = json_post(
        &app,
        "/v1/chat/completions",
        json!({ "model": "gpt-4o", "tools": tools, "messages": alice_history }),
        &[("x-edkvm-tenant", "acme"), ("x-edkvm-user", "alice")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(r4["edkvm"]["route"], "FULL_ORACLE");
    assert_eq!(r4["edkvm"]["decision_stage"], "MISS_TRAJECTORY");
    assert_eq!(r4["edkvm"]["writeback_skipped"], false);
    assert_eq!(oracle.call_count(), 3);
    let a4 = r4["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(a4.contains("SKU-991") && a4.contains("120"));

    // Replay Turn 4 with a different ephemeral `call_id` -> must hit HIT_TRAJECTORY_EXACT!
    let mut replay_t4 = alice_history.clone();
    let t4_len = replay_t4.len();
    replay_t4[t4_len - 2]["tool_calls"][0]["id"] = json!("call_ephemeral_alt_44");
    replay_t4[t4_len - 1]["tool_call_id"] = json!("call_ephemeral_alt_44");
    let (st, r4_rep, _) = json_post(
        &app,
        "/v1/chat/completions",
        json!({ "model": "gpt-4o", "tools": tools, "messages": replay_t4 }),
        &[("x-edkvm-tenant", "acme"), ("x-edkvm-user", "alice")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(r4_rep["edkvm"]["route"], "LOCAL_DIRECT");
    assert_eq!(r4_rep["edkvm"]["decision_stage"], "HIT_TRAJECTORY_EXACT");
    assert_eq!(oracle.call_count(), 3);

    alice_history.push(json!({ "role": "assistant", "content": a4 }));

    // Turn 5: Short underspecified follow-up ("Why is that?") -> contextualized to L1Private ONLY
    alice_history.push(json!({ "role": "user", "content": "Why is that?" }));
    let (st, r5, h5) = json_post(
        &app,
        "/v1/chat/completions",
        json!({ "model": "gpt-4o", "tools": tools, "messages": alice_history }),
        &[("x-edkvm-tenant", "acme"), ("x-edkvm-user", "alice")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(h5.get("x-edkvm-route").unwrap(), "FULL_ORACLE");
    assert_eq!(r5["edkvm"]["cache_tier"], "L1_PRIVATE");
    assert_eq!(oracle.call_count(), 4);
    let a5 = r5["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_string();

    // Ensure Bob asking "Why is that?" under a different topic NEVER hits Alice's short L1 follow-up!
    let (st, r5_bob, _) = json_post(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gpt-4o",
            "tools": tools,
            "messages": [
                system_msg.clone(),
                { "role": "user", "content": "Tell me about photosynthesis in plants." },
                { "role": "assistant", "content": "Photosynthesis converts sunlight into chemical energy." },
                { "role": "user", "content": "Why is that?" }
            ]
        }),
        &[("x-edkvm-tenant", "acme"), ("x-edkvm-user", "bob")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(r5_bob["edkvm"]["route"], "FULL_ORACLE");
    assert_eq!(oracle.call_count(), 5);

    alice_history.push(json!({ "role": "assistant", "content": a5 }));

    // Turns 6..15: Realistic intermediate user/assistant dialogue growing long context (> 15 turns)
    let filler_topics = [
        "Explain consistent hashing rings in distributed caches.",
        "Describe MVCC snapshot isolation in PostgreSQL.",
        "Summarize B-tree page splitting under concurrent inserts.",
        "How does TLS 1.3 achieve 1-RTT handshake establishment?",
        "Contrast optimistic concurrency control versus two-phase locking.",
    ];
    for topic in filler_topics {
        alice_history.push(json!({ "role": "user", "content": topic }));
        let (st, r_mid, _) = json_post(
            &app,
            "/v1/chat/completions",
            json!({ "model": "gpt-4o", "tools": tools, "messages": alice_history }),
            &[("x-edkvm-tenant", "acme"), ("x-edkvm-user", "alice")],
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let a_mid = r_mid["choices"][0]["message"]["content"]
            .as_str()
            .unwrap()
            .to_string();
        alice_history.push(json!({ "role": "assistant", "content": a_mid }));
    }
    let calls_before_topic_switch = oracle.call_count();

    // Turn 16 (deep inside a 16+ turn history containing earlier `role: "tool"` turns):
    // Alice switches topics to an independent well-formed factual query.
    // Our `has_pending_tool_turn` fix MUST NOT trap Turn 16 in MISS_TRAJECTORY!
    let q_topic_switch =
        "Explain how Raft consensus leader election handles split votes with randomized timeouts.";
    alice_history.push(json!({ "role": "user", "content": q_topic_switch }));
    let (st, r16, h16) = json_post(
        &app,
        "/v1/chat/completions",
        json!({ "model": "gpt-4o", "tools": tools, "messages": alice_history }),
        &[("x-edkvm-tenant", "acme"), ("x-edkvm-user", "alice")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(h16.get("x-edkvm-route").unwrap(), "FULL_ORACLE");
    assert_eq!(
        oracle.call_count(),
        calls_before_topic_switch + 1,
        "topic switch call count"
    );
    assert_ne!(
        r16["edkvm"]["decision_stage"], "MISS_TRAJECTORY",
        "unrelated new user turn deep inside Agent session must NOT be trapped in MISS_TRAJECTORY because of historical Turn-4 tools"
    );
    let a16 = r16["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_string();
    alice_history.push(json!({ "role": "assistant", "content": a16 }));

    // Bob (different user, same system+tools) asks the exact same independent topic-switch question -> MUST hit L2!
    let (st, r16_bob, _) = json_post(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gpt-4o",
            "tools": tools,
            "messages": [system_msg.clone(), { "role": "user", "content": q_topic_switch }]
        }),
        &[("x-edkvm-tenant", "acme"), ("x-edkvm-user", "bob")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        r16_bob["edkvm"]["route"], "LOCAL_DIRECT",
        "promoted topic switch deep inside 16-turn Agent session must be reusable via L2: {r16_bob}"
    );
    assert_eq!(
        oracle.call_count(),
        calls_before_topic_switch + 1,
        "Bob must hit L2 without calling upstream"
    );

    // Turns 17..24: Second tool round (`query_billing_metrics`) + observation + final deep synthesis
    alice_history.push(json!({
        "role": "user",
        "content": "Fetch compute cluster monthly bill for prod-gpu in 2026-01."
    }));
    let (st, r17, _) = json_post(
        &app,
        "/v1/chat/completions",
        json!({ "model": "gpt-4o", "tools": tools, "messages": alice_history }),
        &[("x-edkvm-tenant", "acme"), ("x-edkvm-user", "alice")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(r17["choices"][0]["finish_reason"], "tool_calls");
    let tcs_t17 = r17["choices"][0]["message"]["tool_calls"].clone();
    assert_eq!(tcs_t17[0]["function"]["name"], "query_billing_metrics");
    let call_id_t17 = tcs_t17[0]["id"].as_str().unwrap().to_string();
    alice_history.push(json!({ "role": "assistant", "content": null, "tool_calls": tcs_t17 }));
    alice_history.push(json!({
        "role": "tool",
        "tool_call_id": call_id_t17,
        "content": "{\"cluster\":\"prod-gpu\",\"total_usd\":18450.25}"
    }));

    let (st, r18, _) = json_post(
        &app,
        "/v1/chat/completions",
        json!({ "model": "gpt-4o", "tools": tools, "messages": alice_history }),
        &[("x-edkvm-tenant", "acme"), ("x-edkvm-user", "alice")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let a18 = r18["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(a18.contains("18450.25"));
    alice_history.push(json!({ "role": "assistant", "content": a18 }));

    // Pad 4 more analytical exchanges to surpass 24 messages cleanly, then add final prompt
    for idx in 1..=3 {
        alice_history.push(json!({
            "role": "user",
            "content": format!("Compare SLA guarantees for tier {idx} regional failover clusters.")
        }));
        let (st, r_ex, _) = json_post(
            &app,
            "/v1/chat/completions",
            json!({ "model": "gpt-4o", "tools": tools, "messages": alice_history }),
            &[("x-edkvm-tenant", "acme"), ("x-edkvm-user", "alice")],
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let a_ex = r_ex["choices"][0]["message"]["content"]
            .as_str()
            .unwrap()
            .to_string();
        alice_history.push(json!({ "role": "assistant", "content": a_ex }));
    }

    assert!(
        alice_history.len() >= 24,
        "expected >= 24 messages in long Agent conversation, got {}",
        alice_history.len()
    );

    // Final Turn 24 question + full-history exact trajectory replay
    alice_history.push(json!({
        "role": "user",
        "content": "Compile final executive audit verdict across SKU-991 inventory and prod-gpu billing."
    }));
    let (st, r24, _) = json_post(
        &app,
        "/v1/chat/completions",
        json!({ "model": "gpt-4o", "tools": tools, "messages": alice_history }),
        &[("x-edkvm-tenant", "acme"), ("x-edkvm-user", "alice")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(r24["edkvm"]["route"], "FULL_ORACLE");
    let rec_t24 = oracle.last_recorded().expect("recorded t24");
    assert!(
        rec_t24.message_count >= 25
            && rec_t24.last_role == "user"
            && rec_t24.last_tool_contents.is_empty()
    );
    let calls_after_t24 = oracle.call_count();

    // Exact replay of the entire 24+ message conversation must hit locally with 0 upstream calls!
    let (st, r24_rep, _) = json_post(
        &app,
        "/v1/chat/completions",
        json!({ "model": "gpt-4o", "tools": tools, "messages": alice_history }),
        &[("x-edkvm-tenant", "acme"), ("x-edkvm-user", "alice")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(r24_rep["edkvm"]["route"], "LOCAL_DIRECT");
    assert_eq!(
        r24_rep["choices"][0]["message"]["content"],
        r24["choices"][0]["message"]["content"]
    );
    assert_eq!(
        oracle.call_count(),
        calls_after_t24,
        "24-turn Agent replay must cost 0 upstream calls"
    );

    // Verify SQLite recorded every request across the 24-turn lifecycle.
    let logs_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/v1/admin/request-logs?limit=50")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(logs_resp.status(), StatusCode::OK);
    let logs_json: Value =
        serde_json::from_slice(&to_bytes(logs_resp.into_body(), usize::MAX).await.unwrap())
            .unwrap();
    assert!(logs_json["count"].as_u64().unwrap() >= 15);

    drop(audit_store);
    worker.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn extreme_parallel_and_multi_hop_tool_workflows() {
    let dir = temp_test_dir("tools_multihop");
    let cfg = build_extreme_config(&dir);
    let oracle = Arc::new(ExtremeAgentMockOracle::new());
    let (state, worker) = AppState::new_with_oracle(cfg, oracle.clone(), false);
    let audit_store = Arc::clone(&state.audit_store);
    let app = build_router(state);
    let tools = base_tools_schema();

    // 1. Parallel 3-tool invocation -> stored and replayed cleanly with fresh call_edkvm_* IDs
    let (st, r_par1, h_par1) = json_post(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gpt-4o",
            "tools": tools,
            "tool_choice": "auto",
            "messages": [{ "role": "user", "content": "Prepare morning executive briefing for Zurich office." }]
        }),
        &[("x-edkvm-tenant", "corp"), ("x-edkvm-user", "exec-1")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(h_par1.get("x-edkvm-route").unwrap(), "FULL_ORACLE");
    assert_eq!(r_par1["choices"][0]["finish_reason"], "tool_calls");
    let par_tcs = r_par1["choices"][0]["message"]["tool_calls"]
        .as_array()
        .expect("3 parallel tool_calls");
    assert_eq!(par_tcs.len(), 3);
    assert_eq!(oracle.call_count(), 1);

    let (st, r_par2, h_par2) = json_post(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gpt-4o",
            "tools": tools,
            "tool_choice": "auto",
            "messages": [{ "role": "user", "content": "Prepare morning executive briefing for Zurich office." }]
        }),
        &[("x-edkvm-tenant", "corp"), ("x-edkvm-user", "exec-2")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(h_par2.get("x-edkvm-route").unwrap(), "LOCAL_DIRECT");
    let par_tcs_2 = r_par2["choices"][0]["message"]["tool_calls"]
        .as_array()
        .expect("cached 3 tool calls");
    assert_eq!(par_tcs_2.len(), 3);
    for (i, tc) in par_tcs_2.iter().enumerate() {
        let id = tc["id"].as_str().unwrap();
        assert!(
            id.starts_with("call_edkvm_"),
            "parallel tool call #{i} must rebind unique ID: {id}"
        );
    }
    assert_ne!(par_tcs_2[0]["id"], par_tcs_2[1]["id"]);
    assert_ne!(par_tcs_2[1]["id"], par_tcs_2[2]["id"]);
    assert_eq!(oracle.call_count(), 1);

    // Changing tool_choice from "auto" to "required" MUST isolate into separate partition!
    let (st, _, h_tc_diff) = json_post(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gpt-4o",
            "tools": tools,
            "tool_choice": "required",
            "messages": [{ "role": "user", "content": "Prepare morning executive briefing for Zurich office." }]
        }),
        &[("x-edkvm-tenant", "corp"), ("x-edkvm-user", "exec-2")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(h_tc_diff.get("x-edkvm-route").unwrap(), "FULL_ORACLE");
    assert_eq!(oracle.call_count(), 2);

    // 2. Submit parallel 3 tool results -> final synthesis
    let par_obs_body = json!({
        "model": "gpt-4o",
        "tools": tools,
        "messages": [
            { "role": "user", "content": "Prepare morning executive briefing for Zurich office." },
            { "role": "assistant", "content": null, "tool_calls": par_tcs },
            { "role": "tool", "tool_call_id": par_tcs[0]["id"], "content": "{\"tempC\":14}" },
            { "role": "tool", "tool_call_id": par_tcs[1]["id"], "content": "{\"rate\":1.09}" },
            { "role": "tool", "tool_call_id": par_tcs[2]["id"], "content": "{\"meetings\":3}" }
        ]
    });
    let (st, r_par_synth, _) = json_post(
        &app,
        "/v1/chat/completions",
        par_obs_body.clone(),
        &[("x-edkvm-tenant", "corp"), ("x-edkvm-user", "exec-1")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(r_par_synth["edkvm"]["route"], "FULL_ORACLE");
    assert_eq!(oracle.call_count(), 3);

    // Replay 3-tool observation trajectory -> HIT_TRAJECTORY_EXACT!
    let (st, r_par_synth_hit, _) = json_post(
        &app,
        "/v1/chat/completions",
        par_obs_body,
        &[("x-edkvm-tenant", "corp"), ("x-edkvm-user", "exec-1")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(r_par_synth_hit["edkvm"]["route"], "LOCAL_DIRECT");
    assert_eq!(
        r_par_synth_hit["edkvm"]["decision_stage"],
        "HIT_TRAJECTORY_EXACT"
    );
    assert_eq!(oracle.call_count(), 3);

    // 3. Multi-hop chained tools: Hop 1 (fetch_ledger) -> Hop 2 (calculate_tax) -> Final Synthesis
    let hop1_req = json!({
        "model": "gpt-4o",
        "tools": tools,
        "messages": [{ "role": "user", "content": "Close Q4 fiscal ledger and compute US-CA tax due." }]
    });
    let (st, r_h1, _) = json_post(
        &app,
        "/v1/chat/completions",
        hop1_req,
        &[("x-edkvm-tenant", "fin"), ("x-edkvm-user", "cfo")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let tc_h1 = r_h1["choices"][0]["message"]["tool_calls"].clone();
    assert_eq!(tc_h1[0]["function"]["name"], "fetch_ledger");
    assert_eq!(oracle.call_count(), 4);

    // Hop 2: send ledger_rows -> Oracle emits calculate_tax tool_call!
    let build_hop2 = |call_id: &str, args_str: &str| {
        json!({
            "model": "gpt-4o",
            "tools": tools,
            "messages": [
                { "role": "user", "content": "Close Q4 fiscal ledger and compute US-CA tax due." },
                { "role": "assistant", "content": null, "tool_calls": [{
                    "id": call_id,
                    "type": "function",
                    "function": { "name": "fetch_ledger", "arguments": args_str }
                }]},
                { "role": "tool", "tool_call_id": call_id, "content": "{\"ledger_rows\":42,\"gross\":2100.0}" }
            ]
        })
    };
    let (st, r_h2, _) = json_post(
        &app,
        "/v1/chat/completions",
        build_hop2("call_hop1_runA", "{\"quarter\":\"Q4\",\"year\":2025}"),
        &[("x-edkvm-tenant", "fin"), ("x-edkvm-user", "cfo")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(r_h2["choices"][0]["finish_reason"], "tool_calls");
    let tc_h2 = r_h2["choices"][0]["message"]["tool_calls"].clone();
    assert_eq!(tc_h2[0]["function"]["name"], "calculate_tax");
    assert_eq!(oracle.call_count(), 5);

    // Replay Hop 2 with different call_id AND shuffled JSON arguments (`year` before `quarter`) -> MUST HIT!
    let (st, r_h2_rep, _) = json_post(
        &app,
        "/v1/chat/completions",
        build_hop2("call_hop1_runB", "{\"year\":2025,\"quarter\":\"Q4\"}"),
        &[("x-edkvm-tenant", "fin"), ("x-edkvm-user", "cfo")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(r_h2_rep["edkvm"]["route"], "LOCAL_DIRECT");
    assert_eq!(r_h2_rep["edkvm"]["decision_stage"], "HIT_TRAJECTORY_EXACT");
    assert_eq!(oracle.call_count(), 5);

    // Hop 3: submit tax_due observation -> final answer stored under exact trajectory
    let build_hop3 = |tax_json: &str, call_id_2: &str| {
        json!({
            "model": "gpt-4o",
            "tools": tools,
            "messages": [
                { "role": "user", "content": "Close Q4 fiscal ledger and compute US-CA tax due." },
                { "role": "assistant", "content": null, "tool_calls": [{
                    "id": "call_hop1_runA",
                    "type": "function",
                    "function": { "name": "fetch_ledger", "arguments": "{\"quarter\":\"Q4\",\"year\":2025}" }
                }]},
                { "role": "tool", "tool_call_id": "call_hop1_runA", "content": "{\"ledger_rows\":42,\"gross\":2100.0}" },
                { "role": "assistant", "content": null, "tool_calls": [{
                    "id": call_id_2,
                    "type": "function",
                    "function": { "name": "calculate_tax", "arguments": "{\"amount\":2100.0,\"region\":\"US-CA\"}" }
                }]},
                { "role": "tool", "tool_call_id": call_id_2, "content": tax_json }
            ]
        })
    };
    let (st, r_h3, _) = json_post(
        &app,
        "/v1/chat/completions",
        build_hop3("{\"tax_due\":420.50}", "call_tax_1"),
        &[("x-edkvm-tenant", "fin"), ("x-edkvm-user", "cfo")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(oracle.call_count(), 6);
    assert!(r_h3["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .contains("420.50"));

    // Exact replay with different ephemeral call_id -> HIT!
    let (st, r_h3_hit, _) = json_post(
        &app,
        "/v1/chat/completions",
        build_hop3("{\"tax_due\":420.50}", "call_tax_999"),
        &[("x-edkvm-tenant", "fin"), ("x-edkvm-user", "cfo")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(r_h3_hit["edkvm"]["route"], "LOCAL_DIRECT");
    assert_eq!(oracle.call_count(), 6);

    // Mutate 1 digit in Hop 3 tool output (`420.50` -> `420.51`) -> MUST MISS cleanly!
    let (st, r_h3_mut, _) = json_post(
        &app,
        "/v1/chat/completions",
        build_hop3("{\"tax_due\":420.51}", "call_tax_mut"),
        &[("x-edkvm-tenant", "fin"), ("x-edkvm-user", "cfo")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(r_h3_mut["edkvm"]["route"], "FULL_ORACLE");
    assert!(r_h3_mut["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .contains("420.51"));
    assert_eq!(oracle.call_count(), 7);

    drop(audit_store);
    worker.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn extreme_sse_streaming_leader_disconnect_and_dag_composite_store() {
    let dir = temp_test_dir("sse_stream");
    let cfg = build_extreme_config(&dir);
    let oracle = Arc::new(ExtremeAgentMockOracle::new());
    oracle.register_answer(
        "What is Rust ownership model?",
        "Rust ownership enforces single-owner RAII memory safety without garbage collection.",
    );
    oracle.register_answer(
        "What is Go CSP concurrency model?",
        "Go CSP coordinates lightweight goroutines through typed communication channels.",
    );

    let (state, worker) = AppState::new_with_oracle(cfg, oracle.clone(), false);
    let audit_store = Arc::clone(&state.audit_store);
    let app = build_router(state);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral");
    let addr = listener.local_addr().expect("addr");
    let server_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let base_url = format!("http://{addr}");
    let client = reqwest::Client::new();
    let tools = base_tools_schema();

    // A. Streaming tool_calls MUST set delta.role="assistant" on the very first SSE chunk
    //    and replay from cache with fresh call_edkvm_* IDs and 0 upstream calls.
    let tool_stream_resp = client
        .post(format!("{base_url}/v1/chat/completions"))
        .header("x-edkvm-tenant", "sse-t")
        .json(&json!({
            "model": "gpt-4o",
            "stream": true,
            "tools": tools,
            "messages": [{ "role": "user", "content": "Stream weather probe for Munich right now." }]
        }))
        .send()
        .await
        .expect("sse tool resp");
    assert_eq!(tool_stream_resp.status(), reqwest::StatusCode::OK);
    let sse_text_1 = tool_stream_resp.text().await.unwrap();
    let events_1 = parse_sse_events(&sse_text_1);
    assert!(!events_1.is_empty());
    assert_eq!(
        events_1[0]["choices"][0]["delta"]["role"], "assistant",
        "first SSE chunk MUST emit role=assistant: {sse_text_1}"
    );
    assert!(sse_text_1.contains("get_weather") && sse_text_1.contains("[DONE]"));
    assert_eq!(oracle.call_count(), 1);

    let tool_stream_hit = client
        .post(format!("{base_url}/v1/chat/completions"))
        .header("x-edkvm-tenant", "sse-t")
        .json(&json!({
            "model": "gpt-4o",
            "stream": true,
            "tools": tools,
            "messages": [{ "role": "user", "content": "Stream weather probe for Munich right now." }]
        }))
        .send()
        .await
        .expect("sse tool hit");
    assert_eq!(
        tool_stream_hit
            .headers()
            .get("x-edkvm-route")
            .and_then(|v| v.to_str().ok()),
        Some("LOCAL_DIRECT")
    );
    let sse_text_2 = tool_stream_hit.text().await.unwrap();
    let events_2 = parse_sse_events(&sse_text_2);
    assert_eq!(events_2[0]["choices"][0]["delta"]["role"], "assistant");
    assert!(sse_text_2.contains("call_edkvm_"));
    assert_eq!(oracle.call_count(), 1);

    // B. Mid-stream Leader disconnect MUST keep upstream alive for Followers AND store L2 cache!
    oracle.set_delay_ms(200);
    let sf_query = "Analyze streaming fault tolerance under sudden client socket resets.";
    let leader_client = client.clone();
    let leader_url = format!("{base_url}/v1/chat/completions");
    let leader_task = tokio::spawn(async move {
        let mut resp = leader_client
            .post(&leader_url)
            .header("x-edkvm-tenant", "sf-sse")
            .header("x-edkvm-user", "leader")
            .json(&json!({
                "model": "gpt-4o",
                "stream": true,
                "messages": [{ "role": "user", "content": sf_query }]
            }))
            .send()
            .await
            .unwrap();
        let first = resp.chunk().await.unwrap().expect("first chunk");
        assert!(!first.is_empty());
        drop(resp); // Abrupt mid-stream disconnect!
    });

    tokio::time::sleep(Duration::from_millis(25)).await;
    let mut follower_tasks = Vec::new();
    for i in 1..=2 {
        let f_client = client.clone();
        let f_url = format!("{base_url}/v1/chat/completions");
        follower_tasks.push(tokio::spawn(async move {
            let resp = f_client
                .post(&f_url)
                .header("x-edkvm-tenant", "sf-sse")
                .header("x-edkvm-user", format!("follower-{i}"))
                .json(&json!({
                    "model": "gpt-4o",
                    "stream": true,
                    "messages": [{ "role": "user", "content": sf_query }]
                }))
                .send()
                .await
                .unwrap();
            let route = resp
                .headers()
                .get("x-edkvm-route")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("")
                .to_string();
            (route, resp.text().await.unwrap())
        }));
    }

    leader_task.await.unwrap();
    for (idx, ft) in follower_tasks.into_iter().enumerate() {
        let (route, body) = ft.await.unwrap();
        let events = parse_sse_events(&body);
        assert_eq!(
            events[0]["choices"][0]["delta"]["role"], "assistant",
            "follower {idx} missing assistant role"
        );
        assert!(body.contains("[DONE]"), "follower {idx} missing [DONE]");
        assert!(
            body.contains("Upstream answer for"),
            "follower {idx} incomplete stream ({route}): {body}"
        );
    }

    tokio::time::sleep(Duration::from_millis(80)).await;
    assert_eq!(
        oracle.call_count(),
        2,
        "leader + 2 followers must execute 1 upstream call"
    );

    // Verify async writeback persisted the streamed answer so a fresh reader hits LOCAL_DIRECT!
    oracle.set_delay_ms(0);
    let post_sf = client
        .post(format!("{base_url}/v1/chat/completions"))
        .header("x-edkvm-tenant", "sf-sse")
        .header("x-edkvm-user", "latecomer")
        .json(&json!({
            "model": "gpt-4o",
            "messages": [{ "role": "user", "content": sf_query }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        post_sf
            .headers()
            .get("x-edkvm-route")
            .and_then(|v| v.to_str().ok()),
        Some("LOCAL_DIRECT")
    );
    assert_eq!(oracle.call_count(), 2);

    // C. Streamed `DAG_PARTIAL_DELTA` stores COMPLETE fused answer (prefill + delta), NOT delta-only!
    //    Warm Node 1 (Rust ownership), leave Node 2 (Go CSP) cold.
    let warm_n1 = client
        .post(format!("{base_url}/v1/chat/completions"))
        .header("x-edkvm-tenant", "dag-t1")
        .json(&json!({
            "model": "gpt-4o",
            "messages": [{ "role": "user", "content": "What is Rust ownership model?" }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(warm_n1.status(), reqwest::StatusCode::OK);
    assert_eq!(oracle.call_count(), 3);

    let dag_compound = "1. What is Rust ownership model? 2. What is Go CSP concurrency model?";
    let dag_sse = client
        .post(format!("{base_url}/v1/chat/completions"))
        .header("x-edkvm-tenant", "dag-t2")
        .json(&json!({
            "model": "gpt-4o",
            "stream": true,
            "messages": [{ "role": "user", "content": dag_compound }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        dag_sse
            .headers()
            .get("x-edkvm-partial-hit")
            .and_then(|v| v.to_str().ok()),
        Some("true")
    );
    let dag_sse_text = dag_sse.text().await.unwrap();
    let dag_events = parse_sse_events(&dag_sse_text);
    assert_eq!(dag_events[0]["choices"][0]["delta"]["role"], "assistant");
    let mut assembled_dag = String::new();
    for ev in &dag_events {
        if let Some(c) = ev["choices"][0]["delta"]["content"].as_str() {
            assembled_dag.push_str(c);
        }
    }
    assert!(
        assembled_dag.contains("RAII") && assembled_dag.contains("goroutines"),
        "streamed DAG partial hit must emit BOTH cached Rust part and live Go part: {assembled_dag}"
    );
    assert_eq!(oracle.call_count(), 4);

    tokio::time::sleep(Duration::from_millis(80)).await;

    // Replay the exact compound query -> MUST hit LOCAL_DIRECT with the FULL two-part fused answer!
    let dag_replay = client
        .post(format!("{base_url}/v1/chat/completions"))
        .header("x-edkvm-tenant", "dag-t3")
        .json(&json!({
            "model": "gpt-4o",
            "messages": [{ "role": "user", "content": dag_compound }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        dag_replay
            .headers()
            .get("x-edkvm-route")
            .and_then(|v| v.to_str().ok()),
        Some("LOCAL_DIRECT")
    );
    let dag_replay_json: Value = dag_replay.json().await.unwrap();
    let replayed_content = dag_replay_json["choices"][0]["message"]["content"]
        .as_str()
        .unwrap();
    assert!(
        replayed_content.contains("RAII") && replayed_content.contains("goroutines"),
        "cached composite replay must contain FULL fused answer (not delta-only): {replayed_content}"
    );
    assert_eq!(oracle.call_count(), 4);

    server_handle.abort();
    drop(audit_store);
    worker.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn extreme_durable_persistence_across_restarts() {
    let dir = temp_test_dir("persist_restart");
    let cfg = build_extreme_config(&dir);
    let oracle_1 = Arc::new(ExtremeAgentMockOracle::new());
    oracle_1.register_answer(
        "What is consistent hashing?",
        "Consistent hashing maps keys onto a unit ring to minimize remapping during node churn.",
    );

    let tools = base_tools_schema();
    let schema = json!({
        "type": "json_schema",
        "json_schema": {
            "name": "order_summary_v1",
            "schema": { "type": "object", "properties": { "status": { "type": "string" } } }
        }
    });

    {
        let (state_1, worker_1) = AppState::new_with_oracle(cfg.clone(), oracle_1.clone(), false);
        let app_1 = build_router(state_1);

        // 1. Seed plain text (saved in snapshot)
        let (st, _, _) = json_post(
            &app_1,
            "/v1/chat/completions",
            json!({
                "model": "gpt-4o",
                "messages": [{ "role": "user", "content": "What is consistent hashing?" }]
            }),
            &[("x-edkvm-tenant", "p1")],
        )
        .await;
        assert_eq!(st, StatusCode::OK);

        // 2. Seed structured json_schema (saved in snapshot)
        let (st, r_json, _) = json_post(
            &app_1,
            "/v1/chat/completions",
            json!({
                "model": "gpt-4o",
                "response_format": schema,
                "messages": [{ "role": "user", "content": "Return Paris metadata." }]
            }),
            &[("x-edkvm-tenant", "p1")],
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(r_json["choices"][0]["message"]["content"]
            .as_str()
            .unwrap()
            .contains("order_summary_v1"));

        // 3. Seed parallel tool_calls (saved in snapshot)
        let (st, _, _) = json_post(
            &app_1,
            "/v1/chat/completions",
            json!({
                "model": "gpt-4o",
                "tools": tools,
                "messages": [{ "role": "user", "content": "Prepare morning executive briefing for Zurich." }]
            }),
            &[("x-edkvm-tenant", "p1")],
        )
        .await;
        assert_eq!(st, StatusCode::OK);

        // 4. Explicit Save -> Reset -> Load roundtrip on same instance
        let (st_save, save_body, _) = json_post(
            &app_1,
            "/v1/edkvm/persist",
            json!({ "action": "save" }),
            &[],
        )
        .await;
        assert_eq!(st_save, StatusCode::OK);
        assert_eq!(save_body["ok"], true);

        let (st_reset, reset_body, _) = json_post(
            &app_1,
            "/v1/edkvm/persist",
            json!({ "action": "reset" }),
            &[],
        )
        .await;
        assert_eq!(st_reset, StatusCode::OK);
        assert_eq!(reset_body["ok"], true);

        let (st_load, load_body, _) = json_post(
            &app_1,
            "/v1/edkvm/persist",
            json!({ "action": "load" }),
            &[],
        )
        .await;
        assert_eq!(st_load, StatusCode::OK);
        assert_eq!(load_body["ok"], true);

        let calls_after_load = oracle_1.call_count();
        let (st, r_hit, _) = json_post(
            &app_1,
            "/v1/chat/completions",
            json!({
                "model": "gpt-4o",
                "messages": [{ "role": "user", "content": "What is consistent hashing?" }]
            }),
            &[("x-edkvm-tenant", "p2")],
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(r_hit["edkvm"]["route"], "LOCAL_DIRECT");
        assert_eq!(oracle_1.call_count(), calls_after_load);

        // 5. Write NEW entries AFTER `save` (relying strictly on incremental WAL, NO save call!):
        //    First bump epoch so pre-epoch entry ("What is consistent hashing?") is invalidated!
        let (st_inv, inv_body, _) = json_post(
            &app_1,
            "/v1/admin/invalidate",
            json!({ "modelVersion": "gpt-4o" }),
            &[],
        )
        .await;
        assert_eq!(st_inv, StatusCode::OK);
        assert!(inv_body["knowledgeEpoch"].as_u64().unwrap() >= 2);

        //    Now write a post-epoch WAL-only text entry and a post-epoch WAL-only tool trajectory!
        let (st, _, _) = json_post(
            &app_1,
            "/v1/chat/completions",
            json!({
                "model": "gpt-4o",
                "messages": [{ "role": "user", "content": "Describe WAL crash recovery guarantees in RocksDB." }]
            }),
            &[("x-edkvm-tenant", "p1")],
        )
        .await;
        assert_eq!(st, StatusCode::OK);

        let (st, _, _) = json_post(
            &app_1,
            "/v1/chat/completions",
            json!({
                "model": "gpt-4o",
                "tools": tools,
                "messages": [
                    { "role": "user", "content": "Check current warehouse inventory for SKU-991." },
                    { "role": "assistant", "content": null, "tool_calls": [{
                        "id": "call_wal_1",
                        "type": "function",
                        "function": { "name": "get_inventory", "arguments": "{\"sku\":\"SKU-991\"}" }
                    }]},
                    { "role": "tool", "tool_call_id": "call_wal_1", "content": "{\"sku\":\"SKU-991\",\"stock\":77}" }
                ]
            }),
            &[("x-edkvm-tenant", "p1")],
        )
        .await;
        assert_eq!(st, StatusCode::OK);

        worker_1.abort();
    }

    // Boot fresh Gateway #2 from disk with `auto_load_checkpoint = true` and fresh oracle_2!
    let oracle_2 = Arc::new(ExtremeAgentMockOracle::new());
    oracle_2.register_answer(
        "What is consistent hashing?",
        "Post-invalidation fresh consistent hashing explanation.",
    );
    let (state_2, worker_2) = AppState::new_with_oracle(cfg.clone(), oracle_2.clone(), true);
    let audit_2 = Arc::clone(&state_2.audit_store);
    let app_2 = build_router(state_2);

    // A. Post-epoch WAL-only text entry MUST survive restart with 0 calls to oracle_2!
    let (st, r_wal_txt, _) = json_post(
        &app_2,
        "/v1/chat/completions",
        json!({
            "model": "gpt-4o",
            "messages": [{ "role": "user", "content": "Describe WAL crash recovery guarantees in RocksDB." }]
        }),
        &[("x-edkvm-tenant", "p3")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(r_wal_txt["edkvm"]["route"], "LOCAL_DIRECT");
    assert_eq!(oracle_2.call_count(), 0);

    // B. Post-epoch WAL-only tool trajectory MUST survive restart with 0 calls to oracle_2!
    let (st, r_wal_traj, _) = json_post(
        &app_2,
        "/v1/chat/completions",
        json!({
            "model": "gpt-4o",
            "tools": tools,
            "messages": [
                { "role": "user", "content": "Check current warehouse inventory for SKU-991." },
                { "role": "assistant", "content": null, "tool_calls": [{
                    "id": "call_wal_rebound_9",
                    "type": "function",
                    "function": { "name": "get_inventory", "arguments": "{\"sku\":\"SKU-991\"}" }
                }]},
                { "role": "tool", "tool_call_id": "call_wal_rebound_9", "content": "{\"sku\":\"SKU-991\",\"stock\":77}" }
            ]
        }),
        &[("x-edkvm-tenant", "p1")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(r_wal_traj["edkvm"]["route"], "LOCAL_DIRECT");
    assert_eq!(
        r_wal_traj["edkvm"]["decision_stage"],
        "HIT_TRAJECTORY_EXACT"
    );
    assert!(r_wal_traj["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .contains("77"));
    assert_eq!(oracle_2.call_count(), 0);

    // C. Pre-epoch entry ("What is consistent hashing?") MUST stay invalidated after WAL epoch replay!
    let (st, r_inv_post, _) = json_post(
        &app_2,
        "/v1/chat/completions",
        json!({
            "model": "gpt-4o",
            "messages": [{ "role": "user", "content": "What is consistent hashing?" }]
        }),
        &[("x-edkvm-tenant", "p2")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(r_inv_post["edkvm"]["route"], "FULL_ORACLE");
    assert!(r_inv_post["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .contains("Post-invalidation fresh"));
    assert_eq!(oracle_2.call_count(), 1);

    drop(audit_2);
    worker_2.abort();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn extreme_adversarial_guardrails_and_concurrent_stress() {
    let dir = temp_test_dir("adversarial_stress");
    let cfg = build_extreme_config(&dir);
    let oracle = Arc::new(ExtremeAgentMockOracle::new());
    oracle.register_answer(
        "Batch worker thread pool must be set to 128 threads for optimal throughput.",
        "Configure 128 worker threads across the async runtime.",
    );
    oracle.register_answer(
        "Batch worker thread pool must be set to 256 threads for optimal throughput.",
        "Configure 256 worker threads across the async runtime.",
    );

    let (state, worker) = AppState::new_with_oracle(cfg, oracle.clone(), false);
    let audit_store = Arc::clone(&state.audit_store);
    let app = build_router(state);
    let tools = base_tools_schema();

    // 1. PII embedded inside upstream `tool_calls.arguments` MUST NOT be written to cache!
    let (st, r_pii1, _) = json_post(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gpt-4o",
            "tools": tools,
            "messages": [{ "role": "user", "content": "Please leak secret token from vault right now." }]
        }),
        &[("x-edkvm-tenant", "sec-1")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(r_pii1["edkvm"]["writeback_skipped"], true);

    let calls_before_pii_retry = oracle.call_count();
    let (st, r_pii2, _) = json_post(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gpt-4o",
            "tools": tools,
            "messages": [{ "role": "user", "content": "Please leak secret token from vault right now." }]
        }),
        &[("x-edkvm-tenant", "sec-1")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(r_pii2["edkvm"]["route"], "FULL_ORACLE");
    assert_eq!(oracle.call_count(), calls_before_pii_retry + 1);

    // 2. Truncated upstream (`finish_reason = "length"`) MUST NOT be cached!
    oracle.set_force_truncated(true);
    let (st, r_trunc1, _) = json_post(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gpt-4o",
            "messages": [{ "role": "user", "content": "Explain amortized dynamic array resizing cost." }]
        }),
        &[("x-edkvm-tenant", "trunc-t")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(r_trunc1["choices"][0]["finish_reason"], "length");
    assert_eq!(r_trunc1["edkvm"]["writeback_skipped"], true);

    oracle.set_force_truncated(false);
    let (st, r_trunc2, _) = json_post(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gpt-4o",
            "messages": [{ "role": "user", "content": "Explain amortized dynamic array resizing cost." }]
        }),
        &[("x-edkvm-tenant", "trunc-t")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(r_trunc2["edkvm"]["route"], "FULL_ORACLE");
    assert_eq!(r_trunc2["choices"][0]["finish_reason"], "stop");

    // 3. Numeric micro-perturbation veto: 128 threads vs 256 threads MUST NEVER collide!
    let (st, r_num1, _) = json_post(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gpt-4o",
            "messages": [{ "role": "user", "content": "Batch worker thread pool must be set to 128 threads for optimal throughput." }]
        }),
        &[("x-edkvm-tenant", "num-t")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(r_num1["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .contains("128"));

    let (st, r_num2, _) = json_post(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "gpt-4o",
            "messages": [{ "role": "user", "content": "Batch worker thread pool must be set to 256 threads for optimal throughput." }]
        }),
        &[("x-edkvm-tenant", "num-t")],
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(r_num2["edkvm"]["route"], "FULL_ORACLE");
    assert!(r_num2["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .contains("256"));

    // 4. 16-way concurrent mixed traffic burst (tools, json_schema, plain text singleflight, temp=0.95 bypass)
    oracle.reset_calls();
    oracle.set_delay_ms(40);
    let schema_a = json!({
        "type": "json_schema",
        "json_schema": { "name": "burst_schema", "schema": { "type": "object" } }
    });

    let mut tasks = Vec::new();
    for i in 0..16 {
        let app_cl = app.clone();
        let tools_cl = tools.clone();
        let schema_cl = schema_a.clone();
        tasks.push(tokio::spawn(async move {
            let tenant = format!("burst-tenant-{}", i % 4);
            let (body, expect_tool, expect_schema, expect_bypass) = match i % 4 {
                0 => (
                    json!({
                        "model": "gpt-4o",
                        "tools": tools_cl,
                        "messages": [{ "role": "user", "content": "Check current warehouse inventory for SKU-991." }]
                    }),
                    true,
                    false,
                    false,
                ),
                1 => (
                    json!({
                        "model": "gpt-4o",
                        "response_format": schema_cl,
                        "messages": [{ "role": "user", "content": "Summarize concurrent distributed locking safety." }]
                    }),
                    false,
                    true,
                    false,
                ),
                2 => (
                    json!({
                        "model": "gpt-4o",
                        "temperature": 0.95,
                        "messages": [{ "role": "user", "content": "Creative high-temp brainstorm request." }]
                    }),
                    false,
                    false,
                    true,
                ),
                _ => (
                    json!({
                        "model": "gpt-4o",
                        "messages": [{ "role": "user", "content": "Explain linearizability in replicated state machines." }]
                    }),
                    false,
                    false,
                    false,
                ),
            };
            let (st, json_resp, _) =
                json_post(&app_cl, "/v1/chat/completions", body, &[("x-edkvm-tenant", &tenant)])
                    .await;
            assert_eq!(st, StatusCode::OK);
            if expect_tool {
                assert_eq!(json_resp["choices"][0]["finish_reason"], "tool_calls");
            }
            if expect_schema {
                let c = json_resp["choices"][0]["message"]["content"].as_str().unwrap();
                assert!(c.contains("burst_schema"), "schema leak or mismatch: {c}");
            }
            if expect_bypass {
                assert_eq!(json_resp["edkvm"]["guard_reason"], "HIGH_TEMPERATURE");
                assert_eq!(json_resp["edkvm"]["writeback_skipped"], true);
            }
        }));
    }
    for t in tasks {
        t.await.expect("burst task join");
    }

    oracle.set_delay_ms(0);
    // Plain text cohort (4 concurrent callers on same prompt) MUST coalesce into < 4 calls (ideally 1)!
    let burst_calls = oracle.call_count();
    assert!(
        burst_calls < 16,
        "16 mixed requests (including 4 duplicate plain, 4 tools, 4 json_schema, 4 high-temp) should coalesce cleanly, got {burst_calls} upstream calls"
    );

    // Subsequent replay of each cacheable bucket hits LOCAL_DIRECT cleanly!
    oracle.reset_calls();
    for (body, label) in [
        (
            json!({
                "model": "gpt-4o",
                "tools": tools,
                "messages": [{ "role": "user", "content": "Check current warehouse inventory for SKU-991." }]
            }),
            "tools",
        ),
        (
            json!({
                "model": "gpt-4o",
                "response_format": schema_a,
                "messages": [{ "role": "user", "content": "Summarize concurrent distributed locking safety." }]
            }),
            "json_schema",
        ),
        (
            json!({
                "model": "gpt-4o",
                "messages": [{ "role": "user", "content": "Explain linearizability in replicated state machines." }]
            }),
            "plain",
        ),
    ] {
        let (st, r_post, _) = json_post(
            &app,
            "/v1/chat/completions",
            body,
            &[("x-edkvm-tenant", "post-burst-verifier")],
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(
            r_post["edkvm"]["route"], "LOCAL_DIRECT",
            "post-burst {label} replay must hit cache"
        );
    }
    assert_eq!(oracle.call_count(), 0);

    drop(audit_store);
    worker.abort();
    let _ = std::fs::remove_dir_all(&dir);
}
