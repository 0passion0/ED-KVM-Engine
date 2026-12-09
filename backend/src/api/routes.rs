//! Axum HTTP router implementing the OpenAI-compatible proxy and ED-KVM control plane.

use std::convert::Infallible;
use std::time::Instant;

use axum::{
    extract::{Query, State},
    http::{header, HeaderMap, HeaderName, HeaderValue, Method, StatusCode},
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    routing::{get, post},
    Json, Router,
};
use futures::stream;
use tower_http::cors::{Any, CorsLayer};

use crate::adapters::{
    estimate_cost_and_savings_usd, ApiRequestLogRecord, RequestLogQuery, SqliteAuditStore,
};
use crate::api::dto::{
    AnalogyRequest, AnalogyResponse, ChatChoice, ChatChunkChoice, ChatChunkDelta,
    ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, ChatResponseMessage,
    ChatUsage, ConfigUpdateResponse, DagPreviewRequest, EdkvmResponseMeta,
    EvalOracleRegisterRequest, EvalOracleRegisterResponse, HealthResponse, InteractiveQueryRequest,
    InteractiveQueryResponse, InvalidateRequest, InvalidateResponse, LatestBenchmarkResponse,
    ModelDescriptor, ModelListResponse, PersistAction, PersistRequest, PersistResponse,
    PrecisionPresetResponse, QaEvalPresetResponse, QaEvalRequest, QaPresetQuestionItem,
    QaPresetSeedItem, ShadowAuditRequest, ShadowAuditResponse, ToolResultLookupRequest,
    ToolResultStoreRequest, TracesQueryParams, TracesResponse,
};
use crate::api::state::AppState;
use crate::benchmarks::{
    default_qa_question_list, default_qa_seed_list, long_engineering_80_questions,
    long_engineering_qa_list, normalize_qa_inputs, production_stress_pairs,
    run_adversarial_benchmark, run_concurrency_benchmark, run_custom_qa_evaluation,
    run_hardening_benchmark, run_hybrid_semantic_benchmark, run_precision_benchmark,
    run_v2_algo_benchmark, run_v4_scale_benchmark, run_zero_shot_benchmark, AlgoV2BenchmarkReport,
    ConcurrencyBenchmarkReport, HardeningBenchmarkReport, HybridSemanticBenchmarkReport,
    PrecisionBenchmarkReport, QaEvalReport, ScaleMemoryV4Report, ZeroShotBenchmarkReport,
};
use crate::domain::{
    current_epoch_ms, BenchmarkReport, BypassReason, EdkvmConfig, EdkvmError, EdkvmMetrics,
    EdkvmResult, PartialEdkvmConfig, RouteTier,
};
use std::collections::VecDeque;

use crate::pipeline::{
    process_query_decoupled, AdminStatsSnapshot, DagPreviewDiagnostics, EvalOracleEntry,
    ProcessQueryOptions, RequestScope, SharedStreamPlan, SharedStreamSubscription,
    SingleflightEvent,
};
use crate::ports::UpstreamChatContext;

const HEADER_ROUTE: HeaderName = HeaderName::from_static("x-edkvm-route");
const HEADER_RISK: HeaderName = HeaderName::from_static("x-edkvm-risk");
const HEADER_LAMBDA: HeaderName = HeaderName::from_static("x-edkvm-lambda");
const HEADER_TOKENS_SAVED: HeaderName = HeaderName::from_static("x-edkvm-tokens-saved");
const HEADER_NAMESPACE: HeaderName = HeaderName::from_static("x-edkvm-namespace");
const HEADER_GUARD: HeaderName = HeaderName::from_static("x-edkvm-guard");
const HEADER_WRITEBACK: HeaderName = HeaderName::from_static("x-edkvm-writeback");
const HEADER_CACHE_TIER: HeaderName = HeaderName::from_static("x-edkvm-cache-tier");
const HEADER_PARTIAL_HIT: HeaderName = HeaderName::from_static("x-edkvm-partial-hit");
const HEADER_COALESCED: HeaderName = HeaderName::from_static("x-edkvm-coalesced");
const HEADER_OUTPUT_SAVED: HeaderName = HeaderName::from_static("x-edkvm-output-tokens-saved");
const HEADER_DAG_DECISION: HeaderName = HeaderName::from_static("x-edkvm-dag-decision");
const HEADER_UPSTREAM_CACHED: HeaderName =
    HeaderName::from_static("x-edkvm-upstream-cached-tokens");
const HEADER_MIDDLEWARE_MS: HeaderName = HeaderName::from_static("x-edkvm-middleware-ms");
const HEADER_EMBED_MS: HeaderName = HeaderName::from_static("x-edkvm-embed-ms");
const HEADER_RERANK_MS: HeaderName = HeaderName::from_static("x-edkvm-rerank-ms");
const HEADER_UPSTREAM_TTFT_MS: HeaderName = HeaderName::from_static("x-edkvm-upstream-ttft-ms");
const HEADER_UPSTREAM_TOTAL_MS: HeaderName = HeaderName::from_static("x-edkvm-upstream-total-ms");
const HEADER_TENANT_REQ: HeaderName = HeaderName::from_static("x-edkvm-tenant");
const HEADER_USER_REQ: HeaderName = HeaderName::from_static("x-edkvm-user");
const HEADER_ACCOUNT_REQ: HeaderName = HeaderName::from_static("x-edkvm-account");
const HEADER_MODE_REQ: HeaderName = HeaderName::from_static("x-edkvm-mode");
const HEADER_API_KEY: HeaderName = HeaderName::from_static("x-api-key");

fn route_wire_str(route: RouteTier) -> &'static str {
    match route {
        RouteTier::LocalDirect => "LOCAL_DIRECT",
        RouteTier::SurgicalPatch => "SURGICAL_PATCH",
        RouteTier::FullOracle => "FULL_ORACLE",
    }
}

#[allow(clippy::too_many_arguments)]
fn attach_edkvm_headers(
    headers: &mut HeaderMap,
    route: RouteTier,
    risk_score: f64,
    lambda: f64,
    tokens_saved: usize,
    namespace: &str,
    guard_reason: BypassReason,
    writeback_skipped: bool,
) {
    if let Ok(val) = HeaderValue::from_str(route_wire_str(route)) {
        headers.insert(HEADER_ROUTE, val);
    }
    if let Ok(val) = HeaderValue::from_str(&risk_score.to_string()) {
        headers.insert(HEADER_RISK, val);
    }
    if let Ok(val) = HeaderValue::from_str(&lambda.to_string()) {
        headers.insert(HEADER_LAMBDA, val);
    }
    if let Ok(val) = HeaderValue::from_str(&tokens_saved.to_string()) {
        headers.insert(HEADER_TOKENS_SAVED, val);
    }
    if let Ok(val) = HeaderValue::from_str(namespace) {
        headers.insert(HEADER_NAMESPACE, val);
    }
    if let Ok(val) = HeaderValue::from_str(guard_reason.as_str()) {
        headers.insert(HEADER_GUARD, val);
    }
    let wb = if writeback_skipped {
        "SKIPPED"
    } else {
        "STORED"
    };
    if let Ok(val) = HeaderValue::from_str(wb) {
        headers.insert(HEADER_WRITEBACK, val);
    }
}

#[allow(clippy::too_many_arguments)]
fn attach_shared_gateway_headers(
    headers: &mut HeaderMap,
    route: RouteTier,
    risk_score: f64,
    lambda_t: f64,
    tokens_saved_est: usize,
    namespace: &str,
    guard_reason: BypassReason,
    writeback_skipped: bool,
    cache_tier: &str,
    was_partial_hit: bool,
    was_coalesced: bool,
    output_tokens_saved_est: usize,
    dag_decision: Option<&str>,
    upstream_cached_tokens: usize,
    middleware_overhead_ms: f64,
    embed_ms: f64,
    rerank_ms: f64,
    upstream_ttft_ms: f64,
    upstream_total_ms: f64,
) {
    attach_edkvm_headers(
        headers,
        route,
        risk_score,
        lambda_t,
        tokens_saved_est,
        namespace,
        guard_reason,
        writeback_skipped,
    );
    if let Ok(v) = HeaderValue::from_str(cache_tier) {
        headers.insert(HEADER_CACHE_TIER, v);
    }
    if let Ok(v) = HeaderValue::from_str(if was_partial_hit { "true" } else { "false" }) {
        headers.insert(HEADER_PARTIAL_HIT, v);
    }
    if let Ok(v) = HeaderValue::from_str(if was_coalesced { "true" } else { "false" }) {
        headers.insert(HEADER_COALESCED, v);
    }
    if let Ok(v) = HeaderValue::from_str(&output_tokens_saved_est.to_string()) {
        headers.insert(HEADER_OUTPUT_SAVED, v);
    }
    if let Some(dd) = dag_decision {
        if let Ok(v) = HeaderValue::from_str(dd) {
            headers.insert(HEADER_DAG_DECISION, v);
        }
    }
    if upstream_cached_tokens > 0 {
        if let Ok(v) = HeaderValue::from_str(&upstream_cached_tokens.to_string()) {
            headers.insert(HEADER_UPSTREAM_CACHED, v);
        }
    }
    if let Ok(v) = HeaderValue::from_str(&format!("{middleware_overhead_ms:.2}")) {
        headers.insert(HEADER_MIDDLEWARE_MS, v);
    }
    if let Ok(v) = HeaderValue::from_str(&format!("{embed_ms:.2}")) {
        headers.insert(HEADER_EMBED_MS, v);
    }
    if let Ok(v) = HeaderValue::from_str(&format!("{rerank_ms:.2}")) {
        headers.insert(HEADER_RERANK_MS, v);
    }
    if upstream_ttft_ms > 0.0 {
        if let Ok(v) = HeaderValue::from_str(&format!("{upstream_ttft_ms:.2}")) {
            headers.insert(HEADER_UPSTREAM_TTFT_MS, v);
        }
    }
    if upstream_total_ms > 0.0 {
        if let Ok(v) = HeaderValue::from_str(&format!("{upstream_total_ms:.2}")) {
            headers.insert(HEADER_UPSTREAM_TOTAL_MS, v);
        }
    }
}

/// Build the complete Axum router with CORS and trace middleware.
pub fn build_router(state: AppState) -> Router {
    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods([Method::GET, Method::POST, Method::OPTIONS])
        .allow_headers([
            header::CONTENT_TYPE,
            header::AUTHORIZATION,
            HEADER_API_KEY,
            HEADER_TENANT_REQ,
            HEADER_USER_REQ,
            HEADER_ACCOUNT_REQ,
            HEADER_MODE_REQ,
        ])
        .expose_headers([
            HEADER_ROUTE,
            HEADER_RISK,
            HEADER_LAMBDA,
            HEADER_TOKENS_SAVED,
            HEADER_NAMESPACE,
            HEADER_GUARD,
            HEADER_WRITEBACK,
            HEADER_CACHE_TIER,
            HEADER_PARTIAL_HIT,
            HEADER_COALESCED,
            HEADER_OUTPUT_SAVED,
            HEADER_DAG_DECISION,
            HEADER_UPSTREAM_CACHED,
            HEADER_MIDDLEWARE_MS,
            HEADER_EMBED_MS,
            HEADER_RERANK_MS,
            HEADER_UPSTREAM_TTFT_MS,
            HEADER_UPSTREAM_TOTAL_MS,
        ]);

    Router::new()
        .route("/healthz", get(healthz))
        .route("/metrics", get(prometheus_metrics))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/admin/stats", get(get_admin_stats))
        .route("/v1/admin/request-logs", get(get_admin_request_logs))
        .route("/v1/admin/invalidate", post(admin_invalidate))
        .route("/v1/admin/eval-oracle", post(admin_register_eval_oracle))
        .route("/v1/admin/shadow-audit", post(admin_shadow_audit))
        .route("/v1/edkvm/metrics", get(get_metrics))
        .route("/v1/edkvm/traces", get(get_traces))
        .route("/v1/edkvm/query", post(run_query))
        .route("/v1/edkvm/dag-preview", post(preview_dag))
        .route("/v1/edkvm/benchmark", post(run_benchmark))
        .route("/v1/edkvm/benchmark/latest", get(get_latest_benchmark))
        .route("/v1/edkvm/qa-eval/preset", get(get_qa_preset))
        .route("/v1/edkvm/qa-eval", post(run_qa_eval))
        .route(
            "/v1/edkvm/precision-benchmark/preset",
            get(get_precision_preset),
        )
        .route("/v1/edkvm/precision-benchmark", post(run_precision))
        .route("/v1/edkvm/hardening-benchmark", post(run_hardening))
        .route("/v1/edkvm/v2-algo-benchmark", post(run_v2_algo))
        .route("/v1/edkvm/zero-shot-benchmark", post(run_zero_shot))
        .route("/v1/edkvm/v4-scale-benchmark", post(run_v4_scale))
        .route("/v1/edkvm/concurrency-benchmark", post(run_concurrency))
        .route(
            "/v1/edkvm/hybrid-semantic-benchmark",
            post(run_hybrid_semantic),
        )
        .route("/v1/edkvm/analogy", post(run_analogy))
        .route("/v1/edkvm/config", get(get_config).post(update_config))
        .route("/v1/edkvm/persist", post(handle_persist))
        .route("/v1/edkvm/tools/lookup", post(lookup_tool_result_cache))
        .route("/v1/edkvm/tools/store", post(store_tool_result_cache))
        .layer(cors)
        .with_state(state)
}

async fn healthz() -> Json<HealthResponse> {
    Json(HealthResponse { ok: true })
}

async fn list_models() -> Json<ModelListResponse> {
    Json(ModelListResponse {
        object: "list",
        data: vec![ModelDescriptor {
            id: "edkvm-manifold-proxy",
            object: "model",
            created: current_epoch_ms() / 1000,
            owned_by: "ed-kvm-middleware",
        }],
    })
}

fn verify_api_key_if_enforced(state: &AppState, headers: &HeaderMap) -> Result<String, Response> {
    let auth_hdr = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok());
    let key_hdr = headers.get(&HEADER_API_KEY).and_then(|v| v.to_str().ok());
    match state.shared_gateway.auth.verify(auth_hdr, key_hdr) {
        Ok(caller) => Ok(caller),
        Err(msg) => Err((
            StatusCode::UNAUTHORIZED,
            Json(serde_json::json!({
                "error": { "message": msg, "type": "authentication_error" }
            })),
        )
            .into_response()),
    }
}

fn format_tool_calls_sse_deltas(tool_calls: &[serde_json::Value]) -> Vec<serde_json::Value> {
    tool_calls
        .iter()
        .enumerate()
        .map(|(idx, tc)| {
            let mut obj = tc.as_object().cloned().unwrap_or_default();
            obj.insert("index".to_string(), serde_json::json!(idx));
            if !obj.contains_key("type") {
                obj.insert(
                    "type".to_string(),
                    serde_json::Value::String("function".to_string()),
                );
            }
            if !obj.contains_key("id") {
                obj.insert(
                    "id".to_string(),
                    serde_json::Value::String(format!("call_edkvm_sse_{idx}")),
                );
            }
            serde_json::Value::Object(obj)
        })
        .collect()
}

fn build_sse_response(
    completion_id: String,
    created: u64,
    model_id: String,
    text: &str,
    tool_calls: Option<&[serde_json::Value]>,
    finish_reason: &str,
    usage: Option<ChatUsage>,
) -> Response {
    let chars: Vec<char> = text.chars().collect();
    let has_tools = tool_calls.is_some_and(|tcs| !tcs.is_empty());
    let mut events: Vec<Result<Event, Infallible>> = Vec::new();
    let mut role_sent = false;
    if chars.is_empty() && !has_tools {
        role_sent = true;
        let chunk = ChatCompletionChunk {
            id: completion_id.clone(),
            object: "chat.completion.chunk",
            created,
            model: model_id.clone(),
            choices: vec![ChatChunkChoice {
                index: 0,
                delta: ChatChunkDelta {
                    role: Some("assistant".to_string()),
                    content: Some(String::new()),
                    tool_calls: None,
                },
                finish_reason: None,
            }],
            usage: None,
        };
        if let Ok(json) = serde_json::to_string(&chunk) {
            events.push(Ok(Event::default().data(json)));
        }
    } else if !chars.is_empty() {
        for (idx, part) in chars.chunks(16).enumerate() {
            let piece: String = part.iter().collect();
            let role = if idx == 0 {
                role_sent = true;
                Some("assistant".to_string())
            } else {
                None
            };
            let chunk = ChatCompletionChunk {
                id: completion_id.clone(),
                object: "chat.completion.chunk",
                created,
                model: model_id.clone(),
                choices: vec![ChatChunkChoice {
                    index: 0,
                    delta: ChatChunkDelta {
                        role,
                        content: Some(piece),
                        tool_calls: None,
                    },
                    finish_reason: None,
                }],
                usage: None,
            };
            if let Ok(json) = serde_json::to_string(&chunk) {
                events.push(Ok(Event::default().data(json)));
            }
        }
    }
    if let Some(tcs) = tool_calls.filter(|t| !t.is_empty()) {
        let role = (!role_sent).then(|| "assistant".to_string());
        let tc_chunk = ChatCompletionChunk {
            id: completion_id.clone(),
            object: "chat.completion.chunk",
            created,
            model: model_id.clone(),
            choices: vec![ChatChunkChoice {
                index: 0,
                delta: ChatChunkDelta {
                    role,
                    content: None,
                    tool_calls: Some(format_tool_calls_sse_deltas(tcs)),
                },
                finish_reason: None,
            }],
            usage: None,
        };
        if let Ok(json) = serde_json::to_string(&tc_chunk) {
            events.push(Ok(Event::default().data(json)));
        }
    }
    let stop_chunk = ChatCompletionChunk {
        id: completion_id.clone(),
        object: "chat.completion.chunk",
        created,
        model: model_id.clone(),
        choices: vec![ChatChunkChoice {
            index: 0,
            delta: ChatChunkDelta::default(),
            finish_reason: Some(finish_reason.to_string()),
        }],
        usage: None,
    };
    if let Ok(json) = serde_json::to_string(&stop_chunk) {
        events.push(Ok(Event::default().data(json)));
    }
    if let Some(u) = usage {
        let usage_chunk = ChatCompletionChunk {
            id: completion_id,
            object: "chat.completion.chunk",
            created,
            model: model_id,
            choices: Vec::new(),
            usage: Some(u),
        };
        if let Ok(json) = serde_json::to_string(&usage_chunk) {
            events.push(Ok(Event::default().data(json)));
        }
    }
    events.push(Ok(Event::default().data("[DONE]")));
    Sse::new(stream::iter(events))
        .keep_alive(KeepAlive::default())
        .into_response()
}

const MAX_AUDIT_BODY_BYTES: usize = 512 * 1024;

fn truncate_audit_text(mut text: String) -> String {
    if text.len() <= MAX_AUDIT_BODY_BYTES {
        return text;
    }
    let mut cut = MAX_AUDIT_BODY_BYTES;
    while cut > 0 && !text.is_char_boundary(cut) {
        cut -= 1;
    }
    let orig_len = text.len();
    text.truncate(cut);
    text.push_str(&format!("\n...[truncated {orig_len} -> {cut} bytes]"));
    text
}

fn serialize_audit_json<T: serde::Serialize>(value: &T) -> Option<String> {
    serde_json::to_string(value).ok().map(truncate_audit_text)
}

struct ChatAuditBase {
    audit_store: std::sync::Arc<SqliteAuditStore>,
    request_id: String,
    created_at_ms: i64,
    started_at: Instant,
    stream: bool,
    requested_model: String,
    real_model: String,
    account: String,
    tenant_id: String,
    user_id: String,
    input_price_per_1m: f64,
    output_price_per_1m: f64,
    request_body: Option<String>,
}

fn resolve_account_name(
    headers: &HeaderMap,
    caller_id: &str,
    user: Option<&str>,
    tenant: Option<&str>,
) -> String {
    if let Some(acc) = headers
        .get(&HEADER_ACCOUNT_REQ)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return acc.to_string();
    }
    if caller_id.starts_with("key:") {
        return caller_id.to_string();
    }
    if let Some(u) = user.map(str::trim).filter(|s| !s.is_empty()) {
        return u.to_string();
    }
    if let Some(t) = tenant.map(str::trim).filter(|s| !s.is_empty()) {
        return t.to_string();
    }
    "default".to_string()
}

fn record_shared_outcome_audit(
    base: &ChatAuditBase,
    outcome: &crate::pipeline::SharedGatewayOutcome,
    finish_reason: Option<&str>,
    ttft_ms: f64,
    response_body: Option<String>,
) {
    if !base.audit_store.is_enabled() {
        return;
    }
    let (cost_usd, savings_usd) = estimate_cost_and_savings_usd(
        outcome.upstream_prompt_tokens,
        outcome.upstream_output_tokens,
        outcome.tokens_saved_est,
        outcome.output_tokens_saved_est,
        base.input_price_per_1m,
        base.output_price_per_1m,
    );
    base.audit_store.record(ApiRequestLogRecord {
        id: 0,
        request_id: base.request_id.clone(),
        created_at_ms: base.created_at_ms,
        method: "POST".to_string(),
        endpoint: "/v1/chat/completions".to_string(),
        protocol: "openai".to_string(),
        status_code: 200,
        stream: base.stream,
        requested_model: base.requested_model.clone(),
        real_model: base.real_model.clone(),
        account: base.account.clone(),
        tenant_id: base.tenant_id.clone(),
        user_id: base.user_id.clone(),
        namespace: outcome.namespace.clone(),
        prompt_tokens: outcome
            .prompt_tokens_est
            .max(outcome.upstream_prompt_tokens)
            .max(outcome.upstream_cached_tokens),
        completion_tokens: outcome.output_tokens_est,
        cached_tokens: outcome.tokens_saved_est.max(outcome.upstream_cached_tokens),
        output_tokens_saved: outcome.output_tokens_saved_est,
        upstream_prompt_tokens: outcome.upstream_prompt_tokens,
        upstream_output_tokens: outcome.upstream_output_tokens,
        path_b_anchor_tokens: outcome.path_b_anchor_tokens,
        total_tokens: outcome.upstream_prompt_tokens + outcome.upstream_output_tokens,
        latency_ms: base.started_at.elapsed().as_secs_f64() * 1000.0,
        ttft_ms,
        route: route_wire_str(outcome.route).to_string(),
        cache_tier: outcome.cache_tier.as_str().to_string(),
        decision_stage: outcome.decision_stage.to_string(),
        guard_reason: outcome.guard_reason.as_str().to_string(),
        writeback_skipped: outcome.writeback_skipped,
        was_partial_hit: outcome.was_partial_hit,
        was_coalesced: outcome.was_coalesced,
        was_decontextualized: outcome.was_decontextualized,
        fail_open_triggered: outcome.fail_open_triggered,
        roi_gate_bypassed: outcome.roi_gate_bypassed,
        reranker_triggered: outcome.reranker_triggered,
        reranker_score: outcome.reranker_score,
        similarity_score: outcome.similarity_score,
        risk_score: outcome.risk_score,
        lambda_t: outcome.lambda_t,
        dag_node_count: outcome.dag_node_count,
        dag_cached_nodes: outcome.dag_cached_nodes,
        dag_miss_nodes: outcome.dag_miss_nodes,
        dag_decision: outcome.dag_decision.map(str::to_string),
        finish_reason: finish_reason.map(str::to_string),
        error_message: None,
        estimated_cost_usd: cost_usd,
        estimated_savings_usd: savings_usd,
        upstream_cached_tokens: outcome.upstream_cached_tokens,
        middleware_overhead_ms: outcome.middleware_overhead_ms,
        embed_ms: outcome.embed_ms,
        rerank_ms: outcome.rerank_ms,
        upstream_ttft_ms: outcome.upstream_ttft_ms,
        upstream_total_ms: outcome.upstream_total_ms,
        request_body: base.request_body.clone(),
        response_body,
    });
}

fn record_error_audit(base: &ChatAuditBase, status_code: u16, error_message: String) {
    if !base.audit_store.is_enabled() {
        return;
    }
    let elapsed_ms = base.started_at.elapsed().as_secs_f64() * 1000.0;
    let err_response_body = serialize_audit_json(&serde_json::json!({
        "error": {
            "status": status_code,
            "message": error_message.clone(),
        }
    }));
    base.audit_store.record(ApiRequestLogRecord {
        id: 0,
        request_id: base.request_id.clone(),
        created_at_ms: base.created_at_ms,
        method: "POST".to_string(),
        endpoint: "/v1/chat/completions".to_string(),
        protocol: "openai".to_string(),
        status_code,
        stream: base.stream,
        requested_model: base.requested_model.clone(),
        real_model: base.real_model.clone(),
        account: base.account.clone(),
        tenant_id: base.tenant_id.clone(),
        user_id: base.user_id.clone(),
        namespace: "error".to_string(),
        prompt_tokens: 0,
        completion_tokens: 0,
        cached_tokens: 0,
        output_tokens_saved: 0,
        upstream_prompt_tokens: 0,
        upstream_output_tokens: 0,
        path_b_anchor_tokens: 0,
        total_tokens: 0,
        latency_ms: elapsed_ms,
        ttft_ms: elapsed_ms,
        route: "ERROR".to_string(),
        cache_tier: "none".to_string(),
        decision_stage: "error".to_string(),
        guard_reason: "NONE".to_string(),
        writeback_skipped: true,
        was_partial_hit: false,
        was_coalesced: false,
        was_decontextualized: false,
        fail_open_triggered: false,
        roi_gate_bypassed: false,
        reranker_triggered: false,
        reranker_score: None,
        similarity_score: 0.0,
        risk_score: 1.0,
        lambda_t: 0.0,
        dag_node_count: 0,
        dag_cached_nodes: 0,
        dag_miss_nodes: 0,
        dag_decision: None,
        finish_reason: Some("error".to_string()),
        error_message: Some(error_message),
        estimated_cost_usd: 0.0,
        estimated_savings_usd: 0.0,
        upstream_cached_tokens: 0,
        middleware_overhead_ms: elapsed_ms,
        embed_ms: 0.0,
        rerank_ms: 0.0,
        upstream_ttft_ms: 0.0,
        upstream_total_ms: 0.0,
        request_body: base.request_body.clone(),
        response_body: err_response_body,
    });
}

/// Live SSE response subscribed to a detached `SemanticSingleflight` Leader or direct live stream.
///
/// Dropping this HTTP response mid-stream cleanly drops only this subscriber's `broadcast::Receiver`,
/// leaving the detached Leader task, surviving Followers, and L2 cache writeback intact.
fn build_live_singleflight_sse_response(
    completion_id: String,
    created: u64,
    model_id: String,
    sub: SharedStreamSubscription,
    audit_base: ChatAuditBase,
) -> Response {
    struct LiveSseState {
        rx: tokio::sync::broadcast::Receiver<SingleflightEvent>,
        pending_tail: VecDeque<Event>,
        done: bool,
        audit_recorded: bool,
        first_chunk_ms: Option<f64>,
        completion_id: String,
        created: u64,
        model_id: String,
        include_usage: bool,
        was_coalesced: bool,
        was_partial_hit: bool,
        was_decontextualized: bool,
        fail_open_triggered: bool,
        reranker_triggered: bool,
        reranker_score: Option<f64>,
        writeback_skipped: bool,
        decision_stage: &'static str,
        dag_node_count: usize,
        dag_cached_nodes: usize,
        dag_miss_nodes: usize,
        dag_decision: Option<&'static str>,
        route: RouteTier,
        cache_tier: crate::pipeline::CacheTier,
        namespace: String,
        guard_reason: BypassReason,
        risk_score: f64,
        lambda_t: f64,
        prompt_tokens_est: usize,
        middleware_overhead_ms: f64,
        embed_ms: f64,
        rerank_ms: f64,
        singleflight: std::sync::Arc<crate::pipeline::SemanticSingleflight>,
        prefill_prefix: String,
        sent_role: bool,
        audit_base: ChatAuditBase,
    }

    let mut pending_tail = VecDeque::new();
    let has_prefill = !sub.prefill_chunks.is_empty();
    let mut prefill_prefix = String::new();
    let mut sent_role = false;
    for piece in sub.prefill_chunks {
        prefill_prefix.push_str(&piece);
        let role = (!sent_role).then(|| {
            sent_role = true;
            "assistant".to_string()
        });
        let chunk = ChatCompletionChunk {
            id: completion_id.clone(),
            object: "chat.completion.chunk",
            created,
            model: model_id.clone(),
            choices: vec![ChatChunkChoice {
                index: 0,
                delta: ChatChunkDelta {
                    role,
                    content: Some(piece),
                    ..Default::default()
                },
                finish_reason: None,
            }],
            usage: None,
        };
        if let Ok(json) = serde_json::to_string(&chunk) {
            pending_tail.push_back(Event::default().data(json));
        }
    }
    let first_chunk_ms =
        has_prefill.then(|| audit_base.started_at.elapsed().as_secs_f64() * 1000.0);

    let init_state = LiveSseState {
        rx: sub.rx,
        pending_tail,
        done: false,
        audit_recorded: false,
        first_chunk_ms,
        completion_id,
        created,
        model_id,
        include_usage: sub.include_usage,
        was_coalesced: sub.was_coalesced,
        was_partial_hit: sub.was_partial_hit,
        was_decontextualized: sub.was_decontextualized,
        fail_open_triggered: sub.fail_open_triggered,
        reranker_triggered: sub.reranker_triggered,
        reranker_score: sub.reranker_score,
        writeback_skipped: sub.writeback_skipped,
        decision_stage: sub.decision_stage,
        dag_node_count: sub.dag_node_count,
        dag_cached_nodes: sub.dag_cached_nodes,
        dag_miss_nodes: sub.dag_miss_nodes,
        dag_decision: sub.dag_decision,
        route: sub.route,
        cache_tier: sub.cache_tier,
        namespace: sub.namespace,
        guard_reason: sub.guard_reason,
        risk_score: sub.risk_score,
        lambda_t: sub.lambda_t,
        prompt_tokens_est: sub.prompt_tokens_est,
        middleware_overhead_ms: sub.middleware_overhead_ms,
        embed_ms: sub.embed_ms,
        rerank_ms: sub.rerank_ms,
        singleflight: sub.singleflight,
        prefill_prefix,
        sent_role,
        audit_base,
    };

    let event_stream = stream::unfold(init_state, |mut st| async move {
        loop {
            if let Some(ev) = st.pending_tail.pop_front() {
                return Some((Ok::<Event, Infallible>(ev), st));
            }
            if st.done {
                return None;
            }
            match st.rx.recv().await {
                Ok(SingleflightEvent::Chunk(piece)) => {
                    if st.first_chunk_ms.is_none() {
                        st.first_chunk_ms =
                            Some(st.audit_base.started_at.elapsed().as_secs_f64() * 1000.0);
                    }
                    let role = (!st.sent_role).then(|| {
                        st.sent_role = true;
                        "assistant".to_string()
                    });
                    let chunk = ChatCompletionChunk {
                        id: st.completion_id.clone(),
                        object: "chat.completion.chunk",
                        created: st.created,
                        model: st.model_id.clone(),
                        choices: vec![ChatChunkChoice {
                            index: 0,
                            delta: ChatChunkDelta {
                                role,
                                content: Some(piece),
                                ..Default::default()
                            },
                            finish_reason: None,
                        }],
                        usage: None,
                    };
                    if let Ok(json) = serde_json::to_string(&chunk) {
                        return Some((Ok::<Event, Infallible>(Event::default().data(json)), st));
                    }
                }
                Ok(SingleflightEvent::Complete(payload)) => {
                    st.done = true;
                    if st.was_coalesced {
                        st.singleflight
                            .record_saved_tokens(payload.prompt_tokens + payload.output_tokens);
                    }
                    let finish_reason = payload.finish_reason.clone().unwrap_or_else(|| {
                        if payload.tool_calls.is_some() {
                            "tool_calls".to_string()
                        } else {
                            "stop".to_string()
                        }
                    });
                    if let Some(tcs) = payload.tool_calls.as_ref().filter(|v| !v.is_empty()) {
                        let role = (!st.sent_role).then(|| {
                            st.sent_role = true;
                            "assistant".to_string()
                        });
                        let tc_chunk = ChatCompletionChunk {
                            id: st.completion_id.clone(),
                            object: "chat.completion.chunk",
                            created: st.created,
                            model: st.model_id.clone(),
                            choices: vec![ChatChunkChoice {
                                index: 0,
                                delta: ChatChunkDelta {
                                    role,
                                    content: None,
                                    tool_calls: Some(format_tool_calls_sse_deltas(tcs)),
                                },
                                finish_reason: None,
                            }],
                            usage: None,
                        };
                        if let Ok(json) = serde_json::to_string(&tc_chunk) {
                            st.pending_tail.push_back(Event::default().data(json));
                        }
                    }
                    let reported_prompt = if payload.prompt_tokens > 0 {
                        payload.prompt_tokens.max(payload.upstream_cached_tokens)
                    } else {
                        st.prompt_tokens_est.max(payload.upstream_cached_tokens)
                    };
                    if !st.audit_recorded && st.audit_base.audit_store.is_enabled() {
                        st.audit_recorded = true;
                        let latency_ms = st.audit_base.started_at.elapsed().as_secs_f64() * 1000.0;
                        let ttft_ms = st.first_chunk_ms.unwrap_or(latency_ms);
                        let (up_in, up_out, cached, out_saved, stage) = if st.was_coalesced {
                            (
                                0,
                                0,
                                reported_prompt + payload.output_tokens,
                                payload.output_tokens,
                                "SINGLEFLIGHT_COALESCED",
                            )
                        } else {
                            (
                                reported_prompt,
                                payload.output_tokens,
                                payload.upstream_cached_tokens,
                                0,
                                st.decision_stage,
                            )
                        };
                        let (cost_usd, savings_usd) = estimate_cost_and_savings_usd(
                            up_in,
                            up_out,
                            cached,
                            out_saved,
                            st.audit_base.input_price_per_1m,
                            st.audit_base.output_price_per_1m,
                        );
                        let full_stream_content = if st.prefill_prefix.is_empty() {
                            payload.answer.clone()
                        } else {
                            format!("{}{}", st.prefill_prefix, payload.answer)
                        };
                        let stream_response_body = serialize_audit_json(&serde_json::json!({
                            "id": st.completion_id,
                            "object": "chat.completion.stream",
                            "created": st.created,
                            "model": st.model_id,
                            "choices": [{
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": full_stream_content,
                                    "tool_calls": payload.tool_calls,
                                },
                                "finish_reason": finish_reason,
                            }],
                            "usage": {
                                "prompt_tokens": reported_prompt,
                                "completion_tokens": payload.output_tokens,
                                "total_tokens": up_in + up_out,
                                "prompt_tokens_details": {
                                    "cached_tokens": payload.upstream_cached_tokens
                                }
                            }
                        }));
                        st.audit_base.audit_store.record(ApiRequestLogRecord {
                            id: 0,
                            request_id: st.audit_base.request_id.clone(),
                            created_at_ms: st.audit_base.created_at_ms,
                            method: "POST".to_string(),
                            endpoint: "/v1/chat/completions".to_string(),
                            protocol: "openai".to_string(),
                            status_code: 200,
                            stream: true,
                            requested_model: st.audit_base.requested_model.clone(),
                            real_model: st.audit_base.real_model.clone(),
                            account: st.audit_base.account.clone(),
                            tenant_id: st.audit_base.tenant_id.clone(),
                            user_id: st.audit_base.user_id.clone(),
                            namespace: st.namespace.clone(),
                            prompt_tokens: reported_prompt,
                            completion_tokens: payload.output_tokens,
                            cached_tokens: cached,
                            output_tokens_saved: out_saved,
                            upstream_prompt_tokens: up_in,
                            upstream_output_tokens: up_out,
                            path_b_anchor_tokens: 0,
                            total_tokens: up_in + up_out,
                            latency_ms,
                            ttft_ms,
                            route: route_wire_str(st.route).to_string(),
                            cache_tier: st.cache_tier.as_str().to_string(),
                            decision_stage: stage.to_string(),
                            guard_reason: st.guard_reason.as_str().to_string(),
                            writeback_skipped: st.writeback_skipped || !payload.writeback_admitted,
                            was_partial_hit: st.was_partial_hit,
                            was_coalesced: st.was_coalesced,
                            was_decontextualized: st.was_decontextualized,
                            fail_open_triggered: st.fail_open_triggered,
                            roi_gate_bypassed: false,
                            reranker_triggered: st.reranker_triggered,
                            reranker_score: st.reranker_score,
                            similarity_score: 0.0,
                            risk_score: st.risk_score,
                            lambda_t: st.lambda_t,
                            dag_node_count: st.dag_node_count,
                            dag_cached_nodes: st.dag_cached_nodes,
                            dag_miss_nodes: st.dag_miss_nodes,
                            dag_decision: st.dag_decision.map(str::to_string),
                            finish_reason: Some(finish_reason.clone()),
                            error_message: None,
                            estimated_cost_usd: cost_usd,
                            estimated_savings_usd: savings_usd,
                            upstream_cached_tokens: payload.upstream_cached_tokens,
                            middleware_overhead_ms: st.middleware_overhead_ms,
                            embed_ms: st.embed_ms,
                            rerank_ms: st.rerank_ms,
                            upstream_ttft_ms: payload.upstream_ttft_ms,
                            upstream_total_ms: payload.upstream_total_ms,
                            request_body: st.audit_base.request_body.clone(),
                            response_body: stream_response_body,
                        });
                    }
                    let stop_delta = if !st.sent_role {
                        st.sent_role = true;
                        ChatChunkDelta {
                            role: Some("assistant".to_string()),
                            ..Default::default()
                        }
                    } else {
                        ChatChunkDelta::default()
                    };
                    let stop_chunk = ChatCompletionChunk {
                        id: st.completion_id.clone(),
                        object: "chat.completion.chunk",
                        created: st.created,
                        model: st.model_id.clone(),
                        choices: vec![ChatChunkChoice {
                            index: 0,
                            delta: stop_delta,
                            finish_reason: Some(finish_reason),
                        }],
                        usage: None,
                    };
                    if let Ok(json) = serde_json::to_string(&stop_chunk) {
                        st.pending_tail.push_back(Event::default().data(json));
                    }
                    if st.include_usage {
                        let usage_chunk = ChatCompletionChunk {
                            id: st.completion_id.clone(),
                            object: "chat.completion.chunk",
                            created: st.created,
                            model: st.model_id.clone(),
                            choices: Vec::new(),
                            usage: Some(ChatUsage {
                                prompt_tokens: reported_prompt,
                                completion_tokens: payload.output_tokens,
                                total_tokens: reported_prompt + payload.output_tokens,
                            }),
                        };
                        if let Ok(json) = serde_json::to_string(&usage_chunk) {
                            st.pending_tail.push_back(Event::default().data(json));
                        }
                    }
                    st.pending_tail.push_back(Event::default().data("[DONE]"));
                }
                Ok(SingleflightEvent::Error(err_msg)) => {
                    st.done = true;
                    if !st.audit_recorded {
                        st.audit_recorded = true;
                        record_error_audit(&st.audit_base, 502, err_msg.clone());
                    }
                    let err_json = serde_json::json!({
                        "error": {
                            "message": err_msg,
                            "type": "upstream_stream_error"
                        }
                    })
                    .to_string();
                    st.pending_tail.push_back(Event::default().data(err_json));
                    st.pending_tail.push_back(Event::default().data("[DONE]"));
                }
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                    continue;
                }
                Err(tokio::sync::broadcast::error::RecvError::Closed) => {
                    st.done = true;
                    if !st.audit_recorded {
                        st.audit_recorded = true;
                        record_error_audit(
                            &st.audit_base,
                            499,
                            "singleflight broadcast stream closed".to_string(),
                        );
                    }
                    st.pending_tail.push_back(Event::default().data("[DONE]"));
                }
            }
        }
    });

    Sse::new(event_stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}

async fn chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<ChatCompletionRequest>,
) -> EdkvmResult<Response> {
    let req_start = Instant::now();
    let req_now_ms = current_epoch_ms();
    let req_stream = req.stream.unwrap_or(false);
    let request_body_audit = state
        .audit_store
        .is_enabled()
        .then(|| serialize_audit_json(&req))
        .flatten();
    let raw_req_model = req
        .model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("edkvm-manifold-proxy")
        .to_string();

    // 1. Optional API Key auth & per-caller token-bucket rate limiter.
    let caller_id = match verify_api_key_if_enforced(&state, &headers) {
        Ok(id) => id,
        Err(resp) => {
            let err_base = ChatAuditBase {
                audit_store: std::sync::Arc::clone(&state.audit_store),
                request_id: format!("chatcmpl-err-{req_now_ms}"),
                created_at_ms: req_now_ms as i64,
                started_at: req_start,
                stream: req_stream,
                requested_model: raw_req_model.clone(),
                real_model: raw_req_model,
                account: resolve_account_name(
                    &headers,
                    "anonymous",
                    req.user.as_deref(),
                    req.tenant_id.as_deref(),
                ),
                tenant_id: req
                    .tenant_id
                    .clone()
                    .unwrap_or_else(|| "default".to_string()),
                user_id: req.user.clone().unwrap_or_else(|| "default".to_string()),
                input_price_per_1m: 0.0,
                output_price_per_1m: 0.0,
                request_body: request_body_audit,
            };
            record_error_audit(
                &err_base,
                StatusCode::UNAUTHORIZED.as_u16(),
                "authentication_error".to_string(),
            );
            return Ok(resp);
        }
    };
    if !state.shared_gateway.rate_limiter.allow(&caller_id) {
        let err_base = ChatAuditBase {
            audit_store: std::sync::Arc::clone(&state.audit_store),
            request_id: format!("chatcmpl-err-{req_now_ms}"),
            created_at_ms: req_now_ms as i64,
            started_at: req_start,
            stream: req_stream,
            requested_model: raw_req_model.clone(),
            real_model: raw_req_model,
            account: resolve_account_name(
                &headers,
                &caller_id,
                req.user.as_deref(),
                req.tenant_id.as_deref(),
            ),
            tenant_id: req
                .tenant_id
                .clone()
                .unwrap_or_else(|| "default".to_string()),
            user_id: req.user.clone().unwrap_or_else(|| "default".to_string()),
            input_price_per_1m: 0.0,
            output_price_per_1m: 0.0,
            request_body: request_body_audit,
        };
        record_error_audit(
            &err_base,
            StatusCode::TOO_MANY_REQUESTS.as_u16(),
            "rate limit exceeded".to_string(),
        );
        return Ok((
            StatusCode::TOO_MANY_REQUESTS,
            Json(serde_json::json!({
                "error": {
                    "message": "rate limit exceeded",
                    "type": "rate_limit_error"
                }
            })),
        )
            .into_response());
    }

    if req.messages.is_empty() {
        return Err(EdkvmError::InvalidInput(
            "messages array is required and must be non-empty".into(),
        ));
    }

    let system_prompt: String = req
        .messages
        .iter()
        .filter(|m| m.role == "system" || m.role == "developer")
        .filter_map(|m| m.content.as_ref().map(|c| c.to_plain_text()))
        .filter(|s| !s.trim().is_empty())
        .collect::<Vec<_>>()
        .join("\n");

    let has_tools = req.tools.as_ref().is_some_and(|t| !t.is_empty());
    let has_multimodal = req
        .messages
        .iter()
        .any(|m| m.content.as_ref().is_some_and(|c| c.is_multimodal()));
    let include_usage = req
        .stream_options
        .as_ref()
        .and_then(|v| v.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let last_user_idx = req.messages.iter().rposition(|m| m.role == "user");
    let tail_start_idx = last_user_idx.map_or(0, |idx| idx + 1);
    let has_tool_messages = req.messages[tail_start_idx..]
        .iter()
        .any(|m| m.role == "tool" || m.tool_call_id.is_some() || m.tool_calls.is_some());
    let query_text = match last_user_idx {
        Some(idx) => req.messages[idx]
            .content
            .as_ref()
            .map(|c| c.to_plain_text())
            .unwrap_or_default(),
        None => req
            .messages
            .last()
            .and_then(|m| m.content.as_ref().map(|c| c.to_plain_text()))
            .unwrap_or_default(),
    };

    if query_text.trim().is_empty() && !has_tool_messages && !has_multimodal {
        return Err(EdkvmError::InvalidInput("Empty prompt content".into()));
    }

    let prior_turns: Vec<String> = req
        .messages
        .iter()
        .enumerate()
        .filter(|(idx, m)| {
            Some(*idx) != last_user_idx && m.role != "system" && m.role != "developer"
        })
        .filter_map(|(_, m)| {
            let txt = m
                .content
                .as_ref()
                .map(|c| c.to_plain_text())
                .unwrap_or_default();
            let trimmed = txt.trim();
            let tc_summary = m
                .tool_calls
                .as_ref()
                .filter(|tcs| !tcs.is_empty())
                .map(|tcs| {
                    let parts: Vec<String> = tcs
                        .iter()
                        .map(|tc| {
                            let name = tc
                                .pointer("/function/name")
                                .and_then(|v| v.as_str())
                                .unwrap_or("fn");
                            let args = tc
                                .pointer("/function/arguments")
                                .and_then(|v| v.as_str())
                                .unwrap_or("");
                            format!("{name}({args})")
                        })
                        .collect();
                    format!("tool_calls[{}]", parts.join(","))
                });
            match (trimmed.is_empty(), tc_summary) {
                (false, Some(tc)) => Some(format!("{}:{trimmed} {tc}", m.role)),
                (false, None) => Some(format!("{}:{trimmed}", m.role)),
                (true, Some(tc)) => Some(format!("{}:{tc}", m.role)),
                (true, None) => None,
            }
        })
        .collect();

    let header_tenant = headers
        .get(&HEADER_TENANT_REQ)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let header_user = headers
        .get(&HEADER_USER_REQ)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let header_shared_mode = headers
        .get(&HEADER_MODE_REQ)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.eq_ignore_ascii_case("shared"));

    let (cfg_snapshot, ref_qa) = {
        let engine = state.engine.read().await;
        (engine.config.clone(), engine.reference_qa_arc())
    };
    let requested_upstream_model = req
        .model
        .as_deref()
        .map(str::trim)
        .filter(|m| !m.is_empty() && *m != "edkvm-manifold-proxy")
        .map(str::to_string);
    let effective_upstream_model = requested_upstream_model
        .clone()
        .unwrap_or_else(|| cfg_snapshot.openai_model.clone());
    let model_id = requested_upstream_model
        .clone()
        .unwrap_or_else(|| "edkvm-manifold-proxy".to_string());

    let tenant = req.tenant_id.as_deref().or(header_tenant.as_deref());
    let user = req.user.as_deref().or(header_user.as_deref());
    let mut scope = RequestScope::from_metadata(
        tenant,
        user,
        if system_prompt.is_empty() {
            None
        } else {
            Some(system_prompt.as_str())
        },
    );
    scope.has_tools = has_tools;
    scope.has_tool_messages = has_tool_messages;
    scope.apply_protocol_contract(
        req.response_format.as_ref(),
        req.tools.as_deref(),
        req.tool_choice.as_ref(),
        req.temperature,
        req.n,
        has_multimodal,
    );
    let partition_model = requested_upstream_model
        .as_deref()
        .filter(|m| *m != cfg_snapshot.openai_model.trim());
    scope.set_requested_model(partition_model);
    if !prior_turns.is_empty() {
        scope.multi_turn_context = Some(prior_turns.join(" | "));
    }

    let raw_messages: Vec<serde_json::Value> = req
        .messages
        .iter()
        .filter_map(|m| serde_json::to_value(m).ok())
        .collect();
    let derived_prompt_cache_key = req.prompt_cache_key.clone().or_else(|| {
        if cfg_snapshot.auto_prompt_cache_key {
            let tools_fp = scope.tools_fingerprint.as_deref().unwrap_or("notools");
            let seed = format!(
                "{}::{}::{}::{}",
                tenant.unwrap_or("default"),
                effective_upstream_model,
                scope.system_fingerprint,
                tools_fp
            );
            Some(format!(
                "edkvm-pk-{:08x}",
                crate::core::fhrr::fnv1a32(&seed)
            ))
        } else {
            None
        }
    });
    let upstream_context = Some(UpstreamChatContext {
        model: Some(effective_upstream_model.clone()),
        messages: raw_messages,
        tools: req.tools.clone(),
        tool_choice: req.tool_choice.clone(),
        response_format: req.response_format.clone(),
        temperature: req.temperature,
        max_tokens: req.max_tokens,
        max_completion_tokens: req.max_completion_tokens,
        top_p: req.top_p,
        stop: req.stop.clone(),
        seed: req.seed,
        presence_penalty: req.presence_penalty,
        frequency_penalty: req.frequency_penalty,
        reasoning_effort: req.reasoning_effort.clone(),
        n: req.n,
        stream_options: req.stream_options.clone(),
        user: user.map(str::to_string),
        prompt_cache_key: derived_prompt_cache_key,
        parallel_tool_calls: req.parallel_tool_calls,
        extra_body: req.extra.clone(),
    });

    let effective_query = if query_text.trim().is_empty() {
        if has_multimodal {
            "[multimodal_input]"
        } else {
            "[tool_continuation]"
        }
    } else {
        query_text.trim()
    };

    let account_name = resolve_account_name(&headers, &caller_id, user, tenant);
    let tenant_label = tenant.unwrap_or("default").to_string();
    let user_label = user.unwrap_or("default").to_string();

    // Route through Enterprise SharedKvGateway (L1/L2 + Causal DAG + Semantic Singleflight)
    // whenever L2 global sharing is enabled or caller passes `X-EDKVM-Mode: shared`.
    if cfg_snapshot.enable_l2_global_sharing || header_shared_mode {
        let mut eff_cfg = cfg_snapshot;
        if header_shared_mode {
            eff_cfg.enable_l2_global_sharing = true;
        }
        let now_ms = current_epoch_ms();
        let completion_id = format!("chatcmpl-l2-{now_ms}");
        let created = now_ms / 1000;
        let audit_base = ChatAuditBase {
            audit_store: std::sync::Arc::clone(&state.audit_store),
            request_id: completion_id.clone(),
            created_at_ms: now_ms as i64,
            started_at: req_start,
            stream: req_stream,
            requested_model: raw_req_model.clone(),
            real_model: effective_upstream_model.clone(),
            account: account_name.clone(),
            tenant_id: tenant_label.clone(),
            user_id: user_label.clone(),
            input_price_per_1m: eff_cfg.input_price_per_1m,
            output_price_per_1m: eff_cfg.output_price_per_1m,
            request_body: request_body_audit.clone(),
        };

        if req_stream {
            let plan = match state
                .shared_gateway
                .handle_chat_query_stream(
                    effective_query,
                    &scope,
                    upstream_context.as_ref(),
                    include_usage,
                    &eff_cfg,
                    &ref_qa,
                )
                .await
            {
                Ok(p) => p,
                Err(err) => {
                    record_error_audit(&audit_base, 502, err.to_string());
                    return Err(err);
                }
            };
            match plan {
                SharedStreamPlan::Immediate(outcome) => {
                    let finish_reason = outcome.finish_reason.clone().unwrap_or_else(|| {
                        if outcome.tool_calls.is_some() {
                            "tool_calls".to_string()
                        } else {
                            "stop".to_string()
                        }
                    });
                    let ttft_ms = req_start.elapsed().as_secs_f64() * 1000.0;
                    let usage_opt = include_usage.then_some(ChatUsage {
                        prompt_tokens: outcome.prompt_tokens_est,
                        completion_tokens: outcome.output_tokens_est.max(4),
                        total_tokens: outcome.upstream_prompt_tokens
                            + outcome.upstream_output_tokens,
                    });
                    let immediate_response_body = serialize_audit_json(&serde_json::json!({
                        "id": completion_id,
                        "object": "chat.completion.stream",
                        "created": created,
                        "model": model_id,
                        "choices": [{
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": outcome.response_text,
                                "tool_calls": outcome.tool_calls,
                            },
                            "finish_reason": finish_reason,
                        }],
                        "usage": {
                            "prompt_tokens": outcome.prompt_tokens_est,
                            "completion_tokens": outcome.output_tokens_est.max(4),
                            "total_tokens": outcome.upstream_prompt_tokens + outcome.upstream_output_tokens,
                        },
                    }));
                    record_shared_outcome_audit(
                        &audit_base,
                        &outcome,
                        Some(&finish_reason),
                        ttft_ms,
                        immediate_response_body,
                    );
                    let mut response = build_sse_response(
                        completion_id,
                        created,
                        model_id,
                        &outcome.response_text,
                        outcome.tool_calls.as_deref(),
                        &finish_reason,
                        usage_opt,
                    );
                    attach_shared_gateway_headers(
                        response.headers_mut(),
                        outcome.route,
                        outcome.risk_score,
                        outcome.lambda_t,
                        outcome.tokens_saved_est,
                        &outcome.namespace,
                        outcome.guard_reason,
                        outcome.writeback_skipped,
                        outcome.cache_tier.as_str(),
                        outcome.was_partial_hit,
                        outcome.was_coalesced,
                        outcome.output_tokens_saved_est,
                        outcome.dag_decision,
                        outcome.upstream_cached_tokens,
                        outcome.middleware_overhead_ms,
                        outcome.embed_ms,
                        outcome.rerank_ms,
                        outcome.upstream_ttft_ms,
                        outcome.upstream_total_ms,
                    );
                    return Ok(response);
                }
                SharedStreamPlan::LiveSingleflight(sub) => {
                    let route = sub.route;
                    let risk_score = sub.risk_score;
                    let lambda_t = sub.lambda_t;
                    let namespace = sub.namespace.clone();
                    let guard_reason = sub.guard_reason;
                    let cache_tier = sub.cache_tier;
                    let was_coalesced = sub.was_coalesced;
                    let was_partial_hit = sub.was_partial_hit;
                    let writeback_skipped = sub.writeback_skipped;
                    let dag_decision = sub.dag_decision;
                    let middleware_overhead_ms = sub.middleware_overhead_ms;
                    let embed_ms = sub.embed_ms;
                    let rerank_ms = sub.rerank_ms;
                    let mut response = build_live_singleflight_sse_response(
                        completion_id,
                        created,
                        model_id,
                        sub,
                        audit_base,
                    );
                    attach_shared_gateway_headers(
                        response.headers_mut(),
                        route,
                        risk_score,
                        lambda_t,
                        0,
                        &namespace,
                        guard_reason,
                        writeback_skipped,
                        cache_tier.as_str(),
                        was_partial_hit,
                        was_coalesced,
                        0,
                        dag_decision,
                        0,
                        middleware_overhead_ms,
                        embed_ms,
                        rerank_ms,
                        0.0,
                        0.0,
                    );
                    return Ok(response);
                }
            }
        }

        let outcome = match state
            .shared_gateway
            .handle_chat_query(
                effective_query,
                &scope,
                upstream_context.as_ref(),
                &eff_cfg,
                &ref_qa,
            )
            .await
        {
            Ok(out) => out,
            Err(err) => {
                record_error_audit(&audit_base, 502, err.to_string());
                return Err(err);
            }
        };

        let finish_reason = outcome.finish_reason.clone().unwrap_or_else(|| {
            if outcome.tool_calls.is_some() {
                "tool_calls".to_string()
            } else {
                "stop".to_string()
            }
        });
        let ttft_ms = req_start.elapsed().as_secs_f64() * 1000.0;
        let payload = ChatCompletionResponse {
            id: completion_id,
            object: "chat.completion",
            created,
            model: model_id,
            choices: vec![ChatChoice {
                index: 0,
                message: ChatResponseMessage {
                    role: "assistant",
                    content: outcome.response_text.clone(),
                    tool_calls: outcome.tool_calls.clone(),
                },
                finish_reason: finish_reason.clone(),
            }],
            usage: ChatUsage {
                prompt_tokens: outcome
                    .prompt_tokens_est
                    .max(outcome.upstream_prompt_tokens)
                    .max(outcome.upstream_cached_tokens),
                completion_tokens: outcome.output_tokens_est.max(4),
                total_tokens: outcome.upstream_prompt_tokens + outcome.upstream_output_tokens,
            },
            edkvm: EdkvmResponseMeta {
                route: outcome.route,
                risk_score: outcome.risk_score,
                lambda_t: outcome.lambda_t,
                sheaf_energy: outcome.risk_score,
                tokens_saved: outcome.tokens_saved_est,
                namespace: outcome.namespace.clone(),
                guard_reason: outcome.guard_reason,
                writeback_skipped: outcome.writeback_skipped,
                cache_tier: Some(outcome.cache_tier.as_str().to_string()),
                partial_hit: Some(outcome.was_partial_hit),
                coalesced: Some(outcome.was_coalesced),
                decontextualized: Some(outcome.was_decontextualized),
                similarity_score: Some(outcome.similarity_score),
                output_tokens_saved: Some(outcome.output_tokens_saved_est),
                dag_cached_nodes: Some(outcome.dag_cached_nodes),
                dag_total_nodes: Some(outcome.dag_node_count),
                decision_stage: Some(outcome.decision_stage.to_string()),
                reranker_triggered: Some(outcome.reranker_triggered),
                reranker_score: outcome.reranker_score,
                path_b_anchor_tokens: Some(outcome.path_b_anchor_tokens),
                roi_gate_bypassed: Some(outcome.roi_gate_bypassed),
                dag_decision: outcome.dag_decision.map(str::to_string),
                middleware_overhead_ms: Some(outcome.middleware_overhead_ms),
                embed_ms: Some(outcome.embed_ms),
                rerank_ms: Some(outcome.rerank_ms),
                upstream_ttft_ms: (outcome.upstream_ttft_ms > 0.0)
                    .then_some(outcome.upstream_ttft_ms),
                upstream_total_ms: (outcome.upstream_total_ms > 0.0)
                    .then_some(outcome.upstream_total_ms),
                upstream_cached_tokens: Some(outcome.upstream_cached_tokens),
            },
        };
        let response_body = audit_base
            .audit_store
            .is_enabled()
            .then(|| serialize_audit_json(&payload))
            .flatten();
        record_shared_outcome_audit(
            &audit_base,
            &outcome,
            Some(&finish_reason),
            ttft_ms,
            response_body,
        );
        let mut response = (StatusCode::OK, Json(payload)).into_response();

        attach_shared_gateway_headers(
            response.headers_mut(),
            outcome.route,
            outcome.risk_score,
            outcome.lambda_t,
            outcome.tokens_saved_est,
            &outcome.namespace,
            outcome.guard_reason,
            outcome.writeback_skipped,
            outcome.cache_tier.as_str(),
            outcome.was_partial_hit,
            outcome.was_coalesced,
            outcome.output_tokens_saved_est,
            outcome.dag_decision,
            outcome.upstream_cached_tokens,
            outcome.middleware_overhead_ms,
            outcome.embed_ms,
            outcome.rerank_ms,
            outcome.upstream_ttft_ms,
            outcome.upstream_total_ms,
        );
        return Ok(response);
    }

    let (trace, deferred) = match process_query_decoupled(
        &state.engine,
        effective_query,
        ProcessQueryOptions {
            sync_background: false,
            scope,
            upstream_context,
            ..Default::default()
        },
    )
    .await
    {
        Ok(res) => res,
        Err(err) => {
            let err_base = ChatAuditBase {
                audit_store: std::sync::Arc::clone(&state.audit_store),
                request_id: format!("chatcmpl-err-{req_now_ms}"),
                created_at_ms: req_now_ms as i64,
                started_at: req_start,
                stream: req_stream,
                requested_model: raw_req_model.clone(),
                real_model: effective_upstream_model,
                account: account_name,
                tenant_id: tenant_label,
                user_id: user_label,
                input_price_per_1m: cfg_snapshot.input_price_per_1m,
                output_price_per_1m: cfg_snapshot.output_price_per_1m,
                request_body: request_body_audit,
            };
            record_error_audit(&err_base, 502, err.to_string());
            return Err(err);
        }
    };
    state.dispatch_evolution(deferred);

    let completion_id = format!("chatcmpl-{}", trace.trace_id);
    let created = trace.timestamp / 1000;
    let completion_tokens = crate::adapters::estimate_tokens(&trace.response_text);
    let finish_reason = if trace.tool_calls.is_some() {
        "tool_calls".to_string()
    } else {
        "stop".to_string()
    };
    if state.audit_store.is_enabled() {
        let elapsed_ms = req_start.elapsed().as_secs_f64() * 1000.0;
        let is_hit = matches!(trace.route, RouteTier::LocalDirect);
        let up_in = if is_hit { 0 } else { trace.tokens_prompt_est };
        let up_out = if is_hit { 0 } else { completion_tokens };
        let out_saved = if is_hit { completion_tokens } else { 0 };
        let (cost_usd, savings_usd) = estimate_cost_and_savings_usd(
            up_in,
            up_out,
            trace.tokens_saved_est,
            out_saved,
            cfg_snapshot.input_price_per_1m,
            cfg_snapshot.output_price_per_1m,
        );
        let legacy_response_body = serialize_audit_json(&serde_json::json!({
            "id": completion_id,
            "object": if req_stream { "chat.completion.stream" } else { "chat.completion" },
            "created": created,
            "model": model_id,
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": trace.response_text,
                    "tool_calls": trace.tool_calls,
                },
                "finish_reason": finish_reason,
            }],
            "usage": {
                "prompt_tokens": trace.tokens_prompt_est,
                "completion_tokens": completion_tokens.max(4),
                "total_tokens": trace.tokens_oracle_used,
            },
        }));
        state.audit_store.record(ApiRequestLogRecord {
            id: 0,
            request_id: completion_id.clone(),
            created_at_ms: trace.timestamp as i64,
            method: "POST".to_string(),
            endpoint: "/v1/chat/completions".to_string(),
            protocol: "openai".to_string(),
            status_code: 200,
            stream: req_stream,
            requested_model: raw_req_model,
            real_model: effective_upstream_model,
            account: account_name,
            tenant_id: tenant_label,
            user_id: user_label,
            namespace: trace.namespace.clone(),
            prompt_tokens: trace.tokens_prompt_est,
            completion_tokens,
            cached_tokens: trace.tokens_saved_est,
            output_tokens_saved: out_saved,
            upstream_prompt_tokens: up_in,
            upstream_output_tokens: up_out,
            path_b_anchor_tokens: 0,
            total_tokens: trace.tokens_oracle_used,
            latency_ms: elapsed_ms,
            ttft_ms: elapsed_ms,
            route: route_wire_str(trace.route).to_string(),
            cache_tier: "l1_private".to_string(),
            decision_stage: "legacy_engine".to_string(),
            guard_reason: trace.guard_reason.as_str().to_string(),
            writeback_skipped: trace.writeback_skipped,
            was_partial_hit: false,
            was_coalesced: false,
            was_decontextualized: false,
            fail_open_triggered: false,
            roi_gate_bypassed: false,
            reranker_triggered: false,
            reranker_score: None,
            similarity_score: 0.0,
            risk_score: trace.risk_score,
            lambda_t: trace.lambda_at_decision,
            dag_node_count: 1,
            dag_cached_nodes: usize::from(is_hit),
            dag_miss_nodes: usize::from(!is_hit),
            dag_decision: None,
            finish_reason: Some(finish_reason.clone()),
            error_message: None,
            estimated_cost_usd: cost_usd,
            estimated_savings_usd: savings_usd,
            upstream_cached_tokens: 0,
            middleware_overhead_ms: elapsed_ms,
            embed_ms: 0.0,
            rerank_ms: 0.0,
            upstream_ttft_ms: 0.0,
            upstream_total_ms: 0.0,
            request_body: request_body_audit,
            response_body: legacy_response_body,
        });
    }

    if req_stream {
        let usage_opt = include_usage.then_some(ChatUsage {
            prompt_tokens: trace.tokens_prompt_est,
            completion_tokens: completion_tokens.max(4),
            total_tokens: trace.tokens_oracle_used,
        });
        let mut response = build_sse_response(
            completion_id,
            created,
            model_id,
            &trace.response_text,
            trace.tool_calls.as_deref(),
            &finish_reason,
            usage_opt,
        );
        attach_edkvm_headers(
            response.headers_mut(),
            trace.route,
            trace.risk_score,
            trace.lambda_at_decision,
            trace.tokens_saved_est,
            &trace.namespace,
            trace.guard_reason,
            trace.writeback_skipped,
        );
        return Ok(response);
    }

    let payload = ChatCompletionResponse {
        id: completion_id,
        object: "chat.completion",
        created,
        model: model_id,
        choices: vec![ChatChoice {
            index: 0,
            message: ChatResponseMessage {
                role: "assistant",
                content: trace.response_text,
                tool_calls: trace.tool_calls,
            },
            finish_reason,
        }],
        usage: ChatUsage {
            prompt_tokens: trace.tokens_prompt_est,
            completion_tokens: completion_tokens.max(4),
            total_tokens: trace.tokens_oracle_used,
        },
        edkvm: EdkvmResponseMeta {
            route: trace.route,
            risk_score: trace.risk_score,
            lambda_t: trace.lambda_at_decision,
            sheaf_energy: trace.sheaf_energy_after,
            tokens_saved: trace.tokens_saved_est,
            namespace: trace.namespace.clone(),
            guard_reason: trace.guard_reason,
            writeback_skipped: trace.writeback_skipped,
            cache_tier: None,
            partial_hit: None,
            coalesced: None,
            decontextualized: None,
            similarity_score: None,
            output_tokens_saved: None,
            dag_cached_nodes: None,
            dag_total_nodes: None,
            decision_stage: None,
            reranker_triggered: None,
            reranker_score: None,
            path_b_anchor_tokens: None,
            roi_gate_bypassed: None,
            dag_decision: None,
            middleware_overhead_ms: None,
            embed_ms: None,
            rerank_ms: None,
            upstream_ttft_ms: None,
            upstream_total_ms: None,
            upstream_cached_tokens: None,
        },
    };

    let mut response = (StatusCode::OK, Json(payload)).into_response();
    attach_edkvm_headers(
        response.headers_mut(),
        trace.route,
        trace.risk_score,
        trace.lambda_at_decision,
        trace.tokens_saved_est,
        &trace.namespace,
        trace.guard_reason,
        trace.writeback_skipped,
    );
    Ok(response)
}

async fn prometheus_metrics(State(state): State<AppState>) -> Response {
    let body = state
        .shared_gateway
        .render_prometheus_metrics_with_namespaces();
    (
        StatusCode::OK,
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
        .into_response()
}

async fn get_admin_stats(State(state): State<AppState>) -> Json<AdminStatsSnapshot> {
    Json(state.shared_gateway.admin_stats())
}

async fn get_admin_request_logs(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<RequestLogQuery>,
) -> Response {
    if let Err(resp) = verify_api_key_if_enforced(&state, &headers) {
        return resp;
    }
    match state.audit_store.query_logs(&query) {
        Ok(logs) => (
            StatusCode::OK,
            Json(serde_json::json!({
                "ok": true,
                "sqliteEnabled": state.audit_store.is_enabled(),
                "dbPath": state.audit_store.db_path(),
                "count": logs.len(),
                "logs": logs,
            })),
        )
            .into_response(),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({
                "ok": false,
                "error": err.to_string(),
            })),
        )
            .into_response(),
    }
}

async fn admin_invalidate(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<InvalidateRequest>,
) -> Response {
    if let Err(resp) = verify_api_key_if_enforced(&state, &headers) {
        return resp;
    }
    let target_ns = req
        .namespace
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let target_key = req
        .key
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    if let (Some(ns), Some(key)) = (&target_ns, &target_key) {
        let removed = state.shared_gateway.invalidate_key(ns, key).await;
        let stats = state.shared_gateway.admin_stats();
        return Json(InvalidateResponse {
            ok: true,
            knowledge_epoch: stats.lifecycle.knowledge_epoch,
            active_model_version: stats.lifecycle.active_model_version,
            reset_all: false,
            invalidated_namespace: Some(ns.clone()),
            invalidated_key: Some(key.clone()),
            removed_entries: usize::from(removed),
        })
        .into_response();
    }

    if let Some(ns) = &target_ns {
        let removed = state.shared_gateway.invalidate_namespace(ns).await;
        let stats = state.shared_gateway.admin_stats();
        return Json(InvalidateResponse {
            ok: true,
            knowledge_epoch: stats.lifecycle.knowledge_epoch,
            active_model_version: stats.lifecycle.active_model_version,
            reset_all: false,
            invalidated_namespace: Some(ns.clone()),
            invalidated_key: None,
            removed_entries: removed,
        })
        .into_response();
    }

    if req.reset_all {
        state.shared_gateway.reset().await;
    }
    let epoch = state
        .shared_gateway
        .invalidate_epoch(req.model_version.clone())
        .await;
    let stats = state.shared_gateway.admin_stats();
    Json(InvalidateResponse {
        ok: true,
        knowledge_epoch: epoch,
        active_model_version: stats.lifecycle.active_model_version,
        reset_all: req.reset_all,
        invalidated_namespace: None,
        invalidated_key: None,
        removed_entries: 0,
    })
    .into_response()
}

async fn admin_register_eval_oracle(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<EvalOracleRegisterRequest>,
) -> Response {
    if let Err(resp) = verify_api_key_if_enforced(&state, &headers) {
        return resp;
    }
    if req.clear {
        state.shared_gateway.clear_eval_oracle();
    }
    let entries: Vec<(String, EvalOracleEntry)> = req
        .entries
        .into_iter()
        .map(|p| {
            (
                p.question,
                EvalOracleEntry {
                    answer: p.answer,
                    finish_reason: p.finish_reason.or_else(|| Some("stop".to_string())),
                    tool_calls: p.tool_calls,
                },
            )
        })
        .collect();
    let count = state
        .shared_gateway
        .register_eval_oracle_entries(entries, req.delay_ms);
    Json(EvalOracleRegisterResponse {
        ok: true,
        registered_keys: count,
    })
    .into_response()
}

async fn admin_shadow_audit(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<ShadowAuditRequest>,
) -> Response {
    if let Err(resp) = verify_api_key_if_enforced(&state, &headers) {
        return resp;
    }
    let path = match req
        .hit_path
        .as_deref()
        .unwrap_or("ce_reranked")
        .to_ascii_lowercase()
        .as_str()
    {
        "fast" | "fast_no_ce" | "hit_fast_high_sim" | "hit_fast_roi_bypass" => {
            crate::core::crc::HitRoutePath::FastNoCe
        }
        _ => crate::core::crc::HitRoutePath::CeReranked,
    };
    let (updated_lambda, conditional_crc) = state.shared_gateway.record_namespace_hit_shadow_loss(
        &req.namespace,
        path,
        req.risk_score,
        req.loss,
    );
    Json(ShadowAuditResponse {
        ok: true,
        namespace: req.namespace,
        updated_lambda,
        conditional_crc,
    })
    .into_response()
}

async fn preview_dag(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<DagPreviewRequest>,
) -> EdkvmResult<Json<DagPreviewDiagnostics>> {
    let trimmed = req.query.trim();
    if trimmed.is_empty() {
        return Err(EdkvmError::InvalidInput("query is required".into()));
    }
    let header_tenant = headers
        .get(&HEADER_TENANT_REQ)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let header_user = headers
        .get(&HEADER_USER_REQ)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let mut scope = RequestScope::from_metadata(
        req.tenant_id.as_deref().or(header_tenant.as_deref()),
        req.user_id.as_deref().or(header_user.as_deref()),
        req.system_prompt.as_deref(),
    );
    let mut cfg = state.engine.read().await.config.clone();
    if headers
        .get(&HEADER_MODE_REQ)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.eq_ignore_ascii_case("shared"))
    {
        cfg.enable_l2_global_sharing = true;
    }
    let partition_model =
        req.model.as_deref().map(str::trim).filter(|m| {
            !m.is_empty() && *m != "edkvm-manifold-proxy" && *m != cfg.openai_model.trim()
        });
    scope.set_requested_model(partition_model);
    if req.system_prompt.is_some() {
        scope.apply_protocol_contract(None, None, None, None, None, false);
    }
    Ok(Json(
        state
            .shared_gateway
            .diagnose_dag(trimmed, &scope, &cfg)
            .await,
    ))
}

async fn get_metrics(State(state): State<AppState>) -> Json<EdkvmMetrics> {
    let engine = state.engine.read().await;
    Json(engine.metrics())
}

async fn get_traces(
    State(state): State<AppState>,
    Query(params): Query<TracesQueryParams>,
) -> Json<TracesResponse> {
    let limit = params.limit.unwrap_or(25).clamp(1, 60);
    let engine = state.engine.read().await;
    Json(TracesResponse {
        traces: engine.recent_traces(limit),
    })
}

async fn run_query(
    State(state): State<AppState>,
    Json(req): Json<InteractiveQueryRequest>,
) -> EdkvmResult<Json<InteractiveQueryResponse>> {
    let trimmed = req.query.trim();
    if trimmed.is_empty() {
        return Err(EdkvmError::InvalidInput("Query text is required.".into()));
    }
    let sync_background = req.sync_background.unwrap_or(true);
    let scope = RequestScope::from_metadata(
        req.tenant_id.as_deref(),
        req.user_id.as_deref(),
        req.system_prompt.as_deref(),
    );

    let (trace, deferred) = process_query_decoupled(
        &state.engine,
        trimmed,
        ProcessQueryOptions {
            sync_background,
            scope,
            ..Default::default()
        },
    )
    .await?;
    state.dispatch_evolution(deferred);
    let metrics = {
        let engine = state.engine.read().await;
        engine.metrics()
    };

    Ok(Json(InteractiveQueryResponse { trace, metrics }))
}

async fn run_benchmark(State(state): State<AppState>) -> EdkvmResult<Json<BenchmarkReport>> {
    let report = run_adversarial_benchmark().await?;
    {
        let mut latest = state.last_benchmark.write().await;
        *latest = Some(report.clone());
    }
    Ok(Json(report))
}

async fn get_latest_benchmark(State(state): State<AppState>) -> Json<LatestBenchmarkResponse> {
    let latest = state.last_benchmark.read().await.clone();
    Json(LatestBenchmarkResponse { report: latest })
}

async fn get_qa_preset() -> Json<QaEvalPresetResponse> {
    let qa_list = default_qa_seed_list()
        .into_iter()
        .map(|item| QaPresetSeedItem {
            question: item.question,
            answer: item.answer,
        })
        .collect();
    let question_list = default_qa_question_list()
        .into_iter()
        .map(|item| QaPresetQuestionItem {
            question: item.question,
            expected_qa_index: item.expected_qa_index,
        })
        .collect();
    Json(QaEvalPresetResponse {
        qa_list,
        question_list,
    })
}

async fn run_qa_eval(Json(req): Json<QaEvalRequest>) -> EdkvmResult<Json<QaEvalReport>> {
    let raw_qa = req.qa_list.or(req.qa_list_camel).unwrap_or_default();
    let raw_questions = req
        .question_list
        .or(req.question_list_camel)
        .unwrap_or_default();

    let (qa_list, question_list) = if !raw_qa.is_empty() && !raw_questions.is_empty() {
        normalize_qa_inputs(&raw_qa, &raw_questions)
    } else {
        (default_qa_seed_list(), default_qa_question_list())
    };

    let pre_warm = req.pre_warm_crc.unwrap_or(true);
    let cosine_thresh = req.cosine_threshold.unwrap_or(0.72).clamp(0.1, 0.99);
    let report =
        run_custom_qa_evaluation(&qa_list, &question_list, pre_warm, cosine_thresh).await?;
    Ok(Json(report))
}

async fn get_precision_preset() -> Json<PrecisionPresetResponse> {
    let seeds = long_engineering_qa_list();
    let variants = long_engineering_80_questions();
    let stress = production_stress_pairs();
    Json(PrecisionPresetResponse {
        seed_count: seeds.len(),
        core_query_count: seeds.len() + variants.len(),
        stress_count: stress.len(),
    })
}

async fn run_precision() -> EdkvmResult<Json<PrecisionBenchmarkReport>> {
    let report = run_precision_benchmark().await?;
    Ok(Json(report))
}

async fn run_hardening() -> EdkvmResult<Json<HardeningBenchmarkReport>> {
    let report = run_hardening_benchmark().await?;
    Ok(Json(report))
}

async fn run_v2_algo() -> EdkvmResult<Json<AlgoV2BenchmarkReport>> {
    let report = run_v2_algo_benchmark()?;
    Ok(Json(report))
}

async fn run_zero_shot() -> EdkvmResult<Json<ZeroShotBenchmarkReport>> {
    let report = run_zero_shot_benchmark().await?;
    Ok(Json(report))
}

async fn run_v4_scale() -> EdkvmResult<Json<ScaleMemoryV4Report>> {
    let report = run_v4_scale_benchmark()?;
    Ok(Json(report))
}

async fn run_concurrency() -> EdkvmResult<Json<ConcurrencyBenchmarkReport>> {
    let report = run_concurrency_benchmark().await?;
    Ok(Json(report))
}

async fn run_hybrid_semantic() -> EdkvmResult<Json<HybridSemanticBenchmarkReport>> {
    let report = run_hybrid_semantic_benchmark().await?;
    Ok(Json(report))
}

async fn run_analogy(
    State(state): State<AppState>,
    Json(req): Json<AnalogyRequest>,
) -> EdkvmResult<Json<AnalogyResponse>> {
    let qa = req.query_a.trim();
    let qb = req.query_b.trim();
    if qa.is_empty() || qb.is_empty() {
        return Err(EdkvmError::InvalidInput(
            "Both queryA and queryB are required.".into(),
        ));
    }
    let engine = state.engine.read().await;
    Ok(Json(engine.run_algebra_diagnostics(qa, qb)))
}

async fn get_config(State(state): State<AppState>) -> Json<EdkvmConfig> {
    let engine = state.engine.read().await;
    Json(engine.config.clone())
}

async fn update_config(
    State(state): State<AppState>,
    Json(partial): Json<PartialEdkvmConfig>,
) -> Json<ConfigUpdateResponse> {
    let (config, metrics) = {
        let mut engine = state.engine.write().await;
        let config = engine.update_config(partial);
        let metrics = engine.metrics();
        (config, metrics)
    };
    state.shared_gateway.sync_config(&config);
    if !config.openai_model.trim().is_empty()
        && state
            .shared_gateway
            .admin_stats()
            .lifecycle
            .active_model_version
            != config.openai_model
    {
        state
            .shared_gateway
            .invalidate_epoch(Some(config.openai_model.clone()))
            .await;
    }
    Json(ConfigUpdateResponse { config, metrics })
}

async fn handle_persist(
    State(state): State<AppState>,
    Json(req): Json<PersistRequest>,
) -> EdkvmResult<Json<PersistResponse>> {
    match req.action {
        PersistAction::Save => {
            let (saved, cfg, metrics) = {
                let mut engine = state.engine.write().await;
                let saved = engine.save_checkpoint()?;
                (saved, engine.config.clone(), engine.metrics())
            };
            state.shared_gateway.save_snapshot(&cfg).await?;
            Ok(Json(PersistResponse {
                ok: true,
                action: PersistAction::Save,
                saved_path: Some(saved.saved_path),
                saved_at: Some(saved.saved_at),
                metrics,
            }))
        }
        PersistAction::Load => {
            let (loaded, cfg, metrics) = {
                let mut engine = state.engine.write().await;
                let loaded = engine.load_checkpoint()?;
                (loaded, engine.config.clone(), engine.metrics())
            };
            let restored = state.shared_gateway.load_snapshot(&cfg).await?;
            Ok(Json(PersistResponse {
                ok: loaded || restored > 0,
                action: PersistAction::Load,
                saved_path: None,
                saved_at: None,
                metrics,
            }))
        }
        PersistAction::Reset => {
            let metrics = {
                let mut engine = state.engine.write().await;
                engine.reset();
                engine.metrics()
            };
            state.shared_gateway.reset().await;
            Ok(Json(PersistResponse {
                ok: true,
                action: PersistAction::Reset,
                saved_path: None,
                saved_at: None,
                metrics,
            }))
        }
    }
}

async fn lookup_tool_result_cache(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<ToolResultLookupRequest>,
) -> Response {
    if let Err(resp) = verify_api_key_if_enforced(&state, &headers) {
        return resp;
    }
    let tool_name = req.tool_name.trim();
    if tool_name.is_empty() || tool_name.len() > 256 {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({
                "error": { "message": "toolName must be a non-empty string (<= 256 chars)", "type": "invalid_request_error" }
            })),
        )
            .into_response();
    }
    let raw_args = crate::pipeline::agent_opt::canonicalize_tool_arguments_value(&req.arguments);
    let tenant_id = req.tenant_id.or_else(|| {
        headers
            .get(&HEADER_TENANT_REQ)
            .or_else(|| headers.get("x-tenant-id"))
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    });
    let user_id = req.user_id.or_else(|| {
        headers
            .get(&HEADER_USER_REQ)
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    });
    let cfg = { state.engine.read().await.config.clone() };
    let outcome = state
        .shared_gateway
        .lookup_tool_result(
            tool_name,
            &raw_args,
            tenant_id.as_deref(),
            user_id.as_deref(),
            req.shared,
            &cfg,
        )
        .await;
    Json(outcome).into_response()
}

async fn store_tool_result_cache(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<ToolResultStoreRequest>,
) -> Response {
    if let Err(resp) = verify_api_key_if_enforced(&state, &headers) {
        return resp;
    }
    let tool_name = req.tool_name.trim();
    if tool_name.is_empty() || tool_name.len() > 256 {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({
                "error": { "message": "toolName must be a non-empty string (<= 256 chars)", "type": "invalid_request_error" }
            })),
        )
            .into_response();
    }
    let raw_args = crate::pipeline::agent_opt::canonicalize_tool_arguments_value(&req.arguments);
    let result_str = match &req.result {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Null => String::new(),
        other => crate::pipeline::canonical_json_string(other),
    };
    let tenant_id = req.tenant_id.or_else(|| {
        headers
            .get(&HEADER_TENANT_REQ)
            .or_else(|| headers.get("x-tenant-id"))
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    });
    let user_id = req.user_id.or_else(|| {
        headers
            .get(&HEADER_USER_REQ)
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    });
    let cfg = { state.engine.read().await.config.clone() };
    let outcome = state
        .shared_gateway
        .store_tool_result(
            tool_name,
            &raw_args,
            &result_str,
            tenant_id.as_deref(),
            user_id.as_deref(),
            req.shared,
            req.ttl_secs,
            &cfg,
        )
        .await;
    Json(outcome).into_response()
}
