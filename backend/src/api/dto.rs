//! Request and response DTOs for the OpenAI-compatible HTTP proxy and ED-KVM control plane.

use serde::{Deserialize, Serialize};

use crate::domain::{
    BenchmarkReport, BypassReason, EdkvmConfig, EdkvmMetrics, QueryTrace, RouteTier,
};
use crate::pipeline::AnalogyDiagnostics;

/// Health probe payload returned by `GET /healthz`.
#[derive(Debug, Clone, Serialize)]
pub struct HealthResponse {
    pub ok: bool,
}

/// Model descriptor matching OpenAI `/v1/models` format.
#[derive(Debug, Clone, Serialize)]
pub struct ModelDescriptor {
    pub id: &'static str,
    pub object: &'static str,
    pub created: u64,
    pub owned_by: &'static str,
}

/// Response payload for `GET /v1/models`.
#[derive(Debug, Clone, Serialize)]
pub struct ModelListResponse {
    pub object: &'static str,
    pub data: Vec<ModelDescriptor>,
}

/// Text or multimodal part inside OpenAI chat message content arrays.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatContentPart {
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(
        flatten,
        default,
        skip_serializing_if = "std::collections::BTreeMap::is_empty"
    )]
    pub extra: std::collections::BTreeMap<String, serde_json::Value>,
}

/// String or structured content array inside a chat message.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ChatContentInput {
    Text(String),
    Parts(Vec<ChatContentPart>),
}

impl ChatContentInput {
    /// Borrow text representation without consuming.
    pub fn to_plain_text(&self) -> String {
        match self {
            Self::Text(s) => s.clone(),
            Self::Parts(parts) => parts
                .iter()
                .filter_map(|p| p.text.clone())
                .collect::<Vec<_>>()
                .join(" "),
        }
    }

    /// True if any part represents non-text multimodal payload (`image_url`, `input_audio`, `audio`, `video`, etc.).
    pub fn is_multimodal(&self) -> bool {
        match self {
            Self::Text(_) => false,
            Self::Parts(parts) => parts.iter().any(|p| {
                let non_text_kind = p.kind.as_deref().is_some_and(|k| {
                    let lower = k.trim().to_ascii_lowercase();
                    !lower.is_empty() && lower != "text" && lower != "input_text"
                });
                let has_media_field = p.extra.keys().any(|k| {
                    matches!(
                        k.as_str(),
                        "image_url" | "input_audio" | "audio" | "video_url" | "file" | "image"
                    )
                });
                non_text_kind || has_media_field
            }),
        }
    }
}

/// Incoming OpenAI chat message entry supporting system, user, assistant, and tool messages.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessageInput {
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<ChatContentInput>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<serde_json::Value>>,
    #[serde(
        flatten,
        default,
        skip_serializing_if = "std::collections::BTreeMap::is_empty"
    )]
    pub extra: std::collections::BTreeMap<String, serde_json::Value>,
}

/// Incoming `POST /v1/chat/completions` payload supporting OpenAI protocol contracts, Agent tools & tenant scoping.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(default)]
    pub messages: Vec<ChatMessageInput>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<serde_json::Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_completion_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,
    #[serde(default, alias = "tenantId", skip_serializing_if = "Option::is_none")]
    pub tenant_id: Option<String>,
    #[serde(
        flatten,
        default,
        skip_serializing_if = "std::collections::BTreeMap::is_empty"
    )]
    pub extra: std::collections::BTreeMap<String, serde_json::Value>,
}

/// Assistant message returned inside `ChatCompletionResponse`.
#[derive(Debug, Clone, Serialize)]
pub struct ChatResponseMessage {
    pub role: &'static str,
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<serde_json::Value>>,
}

/// Choice item returned inside non-streaming chat completion.
#[derive(Debug, Clone, Serialize)]
pub struct ChatChoice {
    pub index: usize,
    pub message: ChatResponseMessage,
    pub finish_reason: String,
}

/// Token accounting summary matching OpenAI `usage`.
#[derive(Debug, Clone, Serialize)]
pub struct ChatUsage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

/// ED-KVM telemetry metadata attached to OpenAI responses.
#[derive(Debug, Clone, Serialize)]
pub struct EdkvmResponseMeta {
    pub route: RouteTier,
    pub risk_score: f64,
    pub lambda_t: f64,
    pub sheaf_energy: f64,
    pub tokens_saved: usize,
    pub namespace: String,
    pub guard_reason: BypassReason,
    pub writeback_skipped: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_tier: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub partial_hit: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub coalesced: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decontextualized: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub similarity_score: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_tokens_saved: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dag_cached_nodes: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dag_total_nodes: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decision_stage: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reranker_triggered: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reranker_score: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path_b_anchor_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub roi_gate_bypassed: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dag_decision: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub middleware_overhead_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embed_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rerank_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub upstream_ttft_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub upstream_total_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub upstream_cached_tokens: Option<usize>,
}

/// Non-streaming `POST /v1/chat/completions` JSON response.
#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: ChatUsage,
    pub edkvm: EdkvmResponseMeta,
}

/// Streaming SSE delta object.
#[derive(Debug, Clone, Default, Serialize)]
pub struct ChatChunkDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<serde_json::Value>>,
}

/// Streaming SSE choice object.
#[derive(Debug, Clone, Serialize)]
pub struct ChatChunkChoice {
    pub index: usize,
    pub delta: ChatChunkDelta,
    pub finish_reason: Option<String>,
}

/// Streaming SSE chunk emitted for `stream: true`.
#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<ChatUsage>,
}

/// Query string parameters for `GET /v1/edkvm/traces`.
#[derive(Debug, Clone, Deserialize)]
pub struct TracesQueryParams {
    pub limit: Option<usize>,
}

/// Response payload for `GET /v1/edkvm/traces`.
#[derive(Debug, Clone, Serialize)]
pub struct TracesResponse {
    pub traces: Vec<QueryTrace>,
}

/// Interactive query request for `POST /v1/edkvm/query`.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InteractiveQueryRequest {
    pub query: String,
    pub sync_background: Option<bool>,
    pub tenant_id: Option<String>,
    pub user_id: Option<String>,
    pub system_prompt: Option<String>,
}

/// Interactive query response combining execution trace and updated metrics.
#[derive(Debug, Clone, Serialize)]
pub struct InteractiveQueryResponse {
    pub trace: QueryTrace,
    pub metrics: EdkvmMetrics,
}

/// Response wrapper for `GET /v1/edkvm/benchmark/latest`.
#[derive(Debug, Clone, Serialize)]
pub struct LatestBenchmarkResponse {
    pub report: Option<BenchmarkReport>,
}

/// Preset seed item returned by `GET /v1/edkvm/qa-eval/preset`.
#[derive(Debug, Clone, Serialize)]
pub struct QaPresetSeedItem {
    #[serde(rename = "问题")]
    pub question: String,
    #[serde(rename = "模型回答")]
    pub answer: String,
}

/// Preset question item returned by `GET /v1/edkvm/qa-eval/preset`.
#[derive(Debug, Clone, Serialize)]
pub struct QaPresetQuestionItem {
    #[serde(rename = "问题")]
    pub question: String,
    #[serde(rename = "expectedQaIndex", skip_serializing_if = "Option::is_none")]
    pub expected_qa_index: Option<usize>,
}

/// Preset payload for `GET /v1/edkvm/qa-eval/preset`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct QaEvalPresetResponse {
    pub qa_list: Vec<QaPresetSeedItem>,
    pub question_list: Vec<QaPresetQuestionItem>,
}

/// Flexible request body accepted by `POST /v1/edkvm/qa-eval`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct QaEvalRequest {
    #[serde(default)]
    pub qa_list: Option<Vec<serde_json::Value>>,
    #[serde(rename = "qaList", default)]
    pub qa_list_camel: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    pub question_list: Option<Vec<serde_json::Value>>,
    #[serde(rename = "questionList", default)]
    pub question_list_camel: Option<Vec<serde_json::Value>>,
    #[serde(rename = "preWarmCrc", default)]
    pub pre_warm_crc: Option<bool>,
    #[serde(rename = "cosineThreshold", default)]
    pub cosine_threshold: Option<f64>,
}

/// Preset counts returned by `GET /v1/edkvm/precision-benchmark/preset`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PrecisionPresetResponse {
    pub seed_count: usize,
    pub core_query_count: usize,
    pub stress_count: usize,
}

/// Request payload for `POST /v1/edkvm/analogy`.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AnalogyRequest {
    pub query_a: String,
    pub query_b: String,
}

/// Response wrapper for `POST /v1/edkvm/config`.
#[derive(Debug, Clone, Serialize)]
pub struct ConfigUpdateResponse {
    pub config: EdkvmConfig,
    pub metrics: EdkvmMetrics,
}

/// Checkpoint persistence action verb.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PersistAction {
    Save,
    Load,
    Reset,
}

/// Request payload for `POST /v1/edkvm/persist`.
#[derive(Debug, Clone, Deserialize)]
pub struct PersistRequest {
    pub action: PersistAction,
}

/// Response payload for `POST /v1/edkvm/persist`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PersistResponse {
    pub ok: bool,
    pub action: PersistAction,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub saved_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub saved_at: Option<u64>,
    pub metrics: EdkvmMetrics,
}

/// Request payload for `POST /v1/admin/invalidate`.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InvalidateRequest {
    pub model_version: Option<String>,
    #[serde(default)]
    pub reset_all: bool,
    /// Optional target namespace for surgical eviction without bumping the global epoch.
    #[serde(default)]
    pub namespace: Option<String>,
    /// Optional target key (normalized query or trajectory key) inside `namespace` for single-entry eviction.
    #[serde(default)]
    pub key: Option<String>,
}

/// Response payload for `POST /v1/admin/invalidate`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct InvalidateResponse {
    pub ok: bool,
    pub knowledge_epoch: u64,
    pub active_model_version: String,
    pub reset_all: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub invalidated_namespace: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub invalidated_key: Option<String>,
    pub removed_entries: usize,
}

/// Request payload for `POST /v1/edkvm/dag-preview`.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DagPreviewRequest {
    pub query: String,
    #[serde(default)]
    pub tenant_id: Option<String>,
    #[serde(default)]
    pub user_id: Option<String>,
    #[serde(default)]
    pub system_prompt: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
}

/// Single Ground-Truth entry registered into the offline real-dataset evaluation Oracle.
#[derive(Debug, Clone, Deserialize)]
pub struct EvalOraclePair {
    pub question: String,
    pub answer: String,
    #[serde(default, alias = "finishReason")]
    pub finish_reason: Option<String>,
    #[serde(default, alias = "toolCalls")]
    pub tool_calls: Option<Vec<serde_json::Value>>,
}

/// Request payload for `POST /v1/admin/eval-oracle`.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvalOracleRegisterRequest {
    #[serde(default)]
    pub clear: bool,
    #[serde(default)]
    pub entries: Vec<EvalOraclePair>,
    pub delay_ms: Option<u64>,
}

/// Response payload for `POST /v1/admin/eval-oracle`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EvalOracleRegisterResponse {
    pub ok: bool,
    pub registered_keys: usize,
}

/// Request payload for `POST /v1/admin/shadow-audit` (Phase 4 Per-Namespace Hit-Only OCRC feedback).
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ShadowAuditRequest {
    pub namespace: String,
    #[serde(default)]
    pub hit_path: Option<String>,
    pub risk_score: f64,
    pub loss: f64,
}

/// Response payload for `POST /v1/admin/shadow-audit`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ShadowAuditResponse {
    pub ok: bool,
    pub namespace: String,
    pub updated_lambda: f64,
    pub conditional_crc: crate::core::crc::ConditionalCrcStatus,
}

/// Request payload for `POST /v1/edkvm/tools/lookup`.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolResultLookupRequest {
    #[serde(alias = "tool_name")]
    pub tool_name: String,
    #[serde(default)]
    pub arguments: serde_json::Value,
    #[serde(default, alias = "tenant_id")]
    pub tenant_id: Option<String>,
    #[serde(default, alias = "user_id")]
    pub user_id: Option<String>,
    #[serde(default)]
    pub shared: bool,
}

/// Request payload for `POST /v1/edkvm/tools/store`.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolResultStoreRequest {
    #[serde(alias = "tool_name")]
    pub tool_name: String,
    #[serde(default)]
    pub arguments: serde_json::Value,
    pub result: serde_json::Value,
    #[serde(default, alias = "tenant_id")]
    pub tenant_id: Option<String>,
    #[serde(default, alias = "user_id")]
    pub user_id: Option<String>,
    #[serde(default)]
    pub shared: bool,
    #[serde(default, alias = "ttl_secs")]
    pub ttl_secs: Option<f64>,
}

/// Re-export for route type signatures.
pub type AnalogyResponse = AnalogyDiagnostics;
