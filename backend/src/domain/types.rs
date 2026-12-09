//! Domain models, configuration objects, and API data transfer types.
//! Field names match the canonical JSON wire protocol consumed by the SPA client.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Typed constraint edge connecting subproblem nodes in a cellular sheaf.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EdgeType {
    NumericBound,
    Negation,
    CausalPrecond,
    EntityCoref,
}

impl EdgeType {
    /// All canonical edge types in deterministic iteration order.
    pub const ALL: [Self; 4] = [
        Self::NumericBound,
        Self::Negation,
        Self::CausalPrecond,
        Self::EntityCoref,
    ];

    /// Stable string identifier matching serialized JSON and telemetry labels.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NumericBound => "numeric_bound",
            Self::Negation => "negation",
            Self::CausalPrecond => "causal_precond",
            Self::EntityCoref => "entity_coref",
        }
    }
}

/// Isolated fast-weight memory shard domain identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DomainShardId {
    Subscription,
    Finance,
    Devops,
    Policy,
    General,
}

impl DomainShardId {
    /// Canonical list of all isolated domain shards.
    pub const ALL: [Self; 5] = [
        Self::Subscription,
        Self::Finance,
        Self::Devops,
        Self::Policy,
        Self::General,
    ];

    /// Stable lowercase domain identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Subscription => "subscription",
            Self::Finance => "finance",
            Self::Devops => "devops",
            Self::Policy => "policy",
            Self::General => "general",
        }
    }
}

/// Three-tier Conformal Risk Control routing outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum RouteTier {
    LocalDirect,
    SurgicalPatch,
    FullOracle,
}

/// Reason a request bypassed manifold caching/writeback for safety or Agent state integrity.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum BypassReason {
    #[default]
    None,
    PiiCredential,
    VolatileIntent,
    AgentToolLoop,
    MultiNumericGuard,
    HighTemperature,
    MultipleChoicesN,
    MultimodalInput,
}

impl BypassReason {
    /// Canonical uppercase wire string for HTTP headers and logs.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "NONE",
            Self::PiiCredential => "PII_CREDENTIAL",
            Self::VolatileIntent => "VOLATILE_INTENT",
            Self::AgentToolLoop => "AGENT_TOOL_LOOP",
            Self::MultiNumericGuard => "MULTI_NUMERIC_GUARD",
            Self::HighTemperature => "HIGH_TEMPERATURE",
            Self::MultipleChoicesN => "MULTIPLE_CHOICES_N",
            Self::MultimodalInput => "MULTIMODAL_INPUT",
        }
    }

    /// Lowercase Prometheus label value for `edkvm_bypass_reason_total{reason="..."}`.
    pub const fn prom_label(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::PiiCredential => "pii_credential",
            Self::VolatileIntent => "volatile_intent",
            Self::AgentToolLoop => "agent_tool_loop",
            Self::MultiNumericGuard => "multi_numeric_guard",
            Self::HighTemperature => "high_temperature",
            Self::MultipleChoicesN => "multiple_choices_n",
            Self::MultimodalInput => "multimodal_input",
        }
    }

    /// True whenever the request triggered an explicit bypass guard.
    pub const fn is_bypassed(self) -> bool {
        !matches!(self, Self::None)
    }
}

fn default_true() -> bool {
    true
}

fn default_namespace() -> String {
    "public::default".to_string()
}

/// Upstream LLM Oracle provider protocol selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OracleProvider {
    Mock,
    Openai,
    Gemini,
    Anthropic,
}

/// Local lightweight natural language renderer mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecoderMode {
    Skeleton,
    LocalSlm,
}

/// Semantic encoding mode for unseen-domain zero-shot generalization & prototype matching.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EncodingMode {
    /// Legacy v3 character n-gram Bochner RFF baseline.
    CharRff,
    /// v6 Hybrid Lightweight Dense Semantic Vector (S^{127}) + Complex-Symbolic FHRR/Clifford Fiber.
    #[default]
    HybridDenseSymbolic,
}

impl EncodingMode {
    /// Stable lowercase wire label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CharRff => "char_rff",
            Self::HybridDenseSymbolic => "hybrid_dense_symbolic",
        }
    }
}

/// Numeric comparison operator used for boundary-sensitive clauses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NumericComparator {
    #[serde(rename = "<=")]
    Le,
    #[serde(rename = ">=")]
    Ge,
    #[serde(rename = "<")]
    Lt,
    #[serde(rename = ">")]
    Gt,
    #[serde(rename = "==")]
    Eq,
    #[serde(rename = "!=")]
    Ne,
}

impl NumericComparator {
    /// String operator representation.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Le => "<=",
            Self::Ge => ">=",
            Self::Lt => "<",
            Self::Gt => ">",
            Self::Eq => "==",
            Self::Ne => "!=",
        }
    }
}

/// Structured logical clause encoded into FHRR unit torus space.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Clause {
    pub role: String,
    pub value: String,
    pub polarity: u8,
    pub weight: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub numeric_value: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub comparator: Option<NumericComparator>,
}

/// Subproblem vertex inside topology graph G = (V, E).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SubtaskNode {
    pub id: usize,
    pub label: String,
    pub domain: DomainShardId,
    pub clauses: Vec<Clause>,
    pub canonical_key: String,
}

/// Typed logical constraint edge linking two subproblem vertices.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SheafEdge {
    pub id: String,
    pub u: usize,
    pub v: usize,
    pub edge_type: EdgeType,
    pub label: String,
    pub constraint_expr: String,
}

/// Subproblem decomposition graph for a single user query.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct QueryGraph {
    pub query_text: String,
    pub domain: DomainShardId,
    pub nodes: Vec<SubtaskNode>,
    pub edges: Vec<SheafEdge>,
    pub global_clauses: Vec<Clause>,
    pub intent_signature: String,
}

/// JSON-compatible slot value stored inside a Dual-Track Reasoning Skeleton.
pub type SlotValue = serde_json::Value;

/// Track 2 structured reasoning skeleton paired with continuous manifold vectors.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ReasoningSkeleton {
    pub skeleton_id: String,
    pub domain: DomainShardId,
    pub intent_key: String,
    pub action: String,
    pub entity: String,
    pub polarity: u8,
    pub conclusion_code: String,
    pub slots: BTreeMap<String, SlotValue>,
    pub reasoning_steps: Vec<String>,
    pub template_text: String,
    pub verified_by_oracle: bool,
    pub confidence: f64,
    pub updated_at: u64,
}

/// Per-edge cohomology obstruction diagnostic entry.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EdgeObstructionDetail {
    pub edge_id: String,
    pub u: usize,
    pub v: usize,
    pub edge_type: EdgeType,
    pub label: String,
    pub energy: f64,
    pub is_gap: bool,
}

/// Single step of boundary-pinned sheaf heat diffusion convergence.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiffusionStepLog {
    pub step: usize,
    pub total_energy: f64,
}

fn default_e_value() -> f64 {
    1.0
}

fn default_e_threshold() -> f64 {
    20.0
}

/// Snapshot of Online Conformal Risk Control (CRC/OCRC + Anytime-Valid e-CRC) calibration status.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CrcStatus {
    pub alpha: f64,
    pub target_intelligence: f64,
    #[serde(rename = "lambdaT")]
    pub lambda_t: f64,
    pub lambda_max: f64,
    pub lambda_surg: f64,
    pub surg_ratio: f64,
    pub step_size: f64,
    pub calib_count: usize,
    #[serde(rename = "minCalibN")]
    pub min_calib_n: usize,
    pub cold_start_locked: bool,
    pub empirical_risk_at_lambda: f64,
    pub conformal_upper_bound: f64,
    #[serde(default = "default_e_value")]
    pub e_value: f64,
    #[serde(default = "default_e_threshold")]
    pub e_threshold: f64,
    #[serde(default)]
    pub drift_alerts: usize,
    #[serde(default = "default_true")]
    pub anytime_valid_cert_ok: bool,
}

/// Node trace telemetry exposed to UI topology visualizer.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NodeTraceSummary {
    pub id: usize,
    pub label: String,
    pub surprise: f64,
    pub holo_sim: f64,
    pub conclusion_code: String,
    pub is_gap_node: bool,
}

/// Complete 5-stage execution trace for an interactive or proxy query.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct QueryTrace {
    pub trace_id: String,
    pub timestamp: u64,
    pub query_text: String,
    pub domain: DomainShardId,
    pub route: RouteTier,
    pub latency_ms: f64,
    pub risk_score: f64,
    pub surprise_pre: f64,
    pub sheaf_energy_before: f64,
    pub sheaf_energy_after: f64,
    pub lambda_at_decision: f64,
    pub lambda_surg_at_decision: f64,
    pub cold_start_locked: bool,
    pub tokens_prompt_est: usize,
    pub tokens_oracle_used: usize,
    pub tokens_saved_est: usize,
    pub clauses: Vec<Clause>,
    pub phase_preview: Vec<f64>,
    pub nodes: Vec<NodeTraceSummary>,
    pub edge_obstructions: Vec<EdgeObstructionDetail>,
    pub diffusion_curve: Vec<DiffusionStepLog>,
    pub patch_query: Option<String>,
    pub patch_response: Option<String>,
    pub dual_track_slots: BTreeMap<String, SlotValue>,
    pub reasoning_steps: Vec<String>,
    pub response_text: String,
    pub shadow_audited: bool,
    pub audit_divergence: Option<f64>,
    pub equivalent_intel: Option<f64>,
    #[serde(default = "default_namespace")]
    pub namespace: String,
    #[serde(default)]
    pub guard_reason: BypassReason,
    #[serde(default)]
    pub writeback_skipped: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<serde_json::Value>>,
}

/// Per-domain TTT shard telemetry summary.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DomainShardStats {
    pub domain: DomainShardId,
    pub update_count: usize,
    pub avg_surprise: f64,
    pub last_forget_alpha: f64,
    pub last_grad_norm: f64,
    pub skeleton_count: usize,
}

/// Live engine observability metrics returned by `GET /v1/edkvm/metrics`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EdkvmMetrics {
    pub total_queries: usize,
    #[serde(rename = "pathACount")]
    pub path_a_count: usize,
    #[serde(rename = "pathBCount")]
    pub path_b_count: usize,
    #[serde(rename = "pathCCount")]
    pub path_c_count: usize,
    pub local_direct_hit_rate: f64,
    pub surgical_patch_rate: f64,
    pub full_oracle_rate: f64,
    pub total_prompt_tokens_est: usize,
    pub total_oracle_tokens_used: usize,
    pub token_savings_ratio: f64,
    pub rolling_measured_intelligence: f64,
    pub shadow_audit_count: usize,
    pub avg_latency_ms: f64,
    pub crc: CrcStatus,
    pub shards: Vec<DomainShardStats>,
    pub persistence_path: String,
    pub last_checkpoint_at: Option<u64>,
    pub oracle_provider: OracleProvider,
    pub decoder_mode: DecoderMode,
    #[serde(default)]
    pub guard_bypass_count: usize,
    #[serde(default)]
    pub pii_blocked_count: usize,
    #[serde(default)]
    pub active_namespaces: usize,
    #[serde(default)]
    pub distilled_prototype_count: usize,
    #[serde(default)]
    pub tenant_lora_adapters: usize,
    #[serde(default)]
    pub ogp_protected_directions: usize,
    #[serde(default)]
    pub torus_index_entries: usize,
    #[serde(default)]
    pub wal_appends: usize,
    #[serde(default)]
    pub wal_bytes_written: u64,
    #[serde(default)]
    pub wal_compactions: usize,
    #[serde(default)]
    pub wal_replayed_records: usize,
    #[serde(default)]
    pub concurrent_in_flight: usize,
    #[serde(default)]
    pub peak_concurrent_in_flight: usize,
    #[serde(default)]
    pub avg_lock_wait_us: f64,
    #[serde(default)]
    pub avg_lock_hold_us: f64,
    #[serde(default)]
    pub max_lock_hold_us: f64,
    #[serde(default)]
    pub rw_read_acquisitions: u64,
    #[serde(default)]
    pub rw_write_acquisitions: u64,
    #[serde(default)]
    pub io_time_unlocked_ms: f64,
    #[serde(default)]
    pub encoding_mode: EncodingMode,
    #[serde(default)]
    pub dense_embed_dim: usize,
    #[serde(default)]
    pub online_aligned_terms: usize,
}

/// Complete engine runtime configuration with invariant clamping.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EdkvmConfig {
    pub fhrr_dim: usize,
    pub stalk_dim: usize,
    pub edge_dim: usize,
    pub hidden_dim: usize,
    pub alpha: f64,
    pub lambda_max: f64,
    pub surg_ratio: f64,
    pub crc_step_size: f64,
    pub w1: f64,
    pub w2: f64,
    pub edge_thresh: f64,
    pub audit_prob: f64,
    pub oracle_provider: OracleProvider,
    pub openai_base_url: String,
    pub openai_model: String,
    pub decoder_mode: DecoderMode,
    pub local_decoder_base_url: String,
    pub local_decoder_model: String,
    pub data_dir: String,
    #[serde(default = "default_true")]
    pub strict_tenant_isolation: bool,
    #[serde(default = "default_true")]
    pub enable_pii_guard: bool,
    #[serde(default = "default_true")]
    pub bypass_volatile_intents: bool,
    #[serde(default = "default_true")]
    pub enable_zero_shot_distillation: bool,
    #[serde(default)]
    pub enable_wal: bool,
    #[serde(default)]
    pub encoding_mode: EncodingMode,
    #[serde(default)]
    pub embedding_base_url: String,
    #[serde(default = "default_embedding_model")]
    pub embedding_model: String,
    #[serde(default)]
    pub embed_model_id: String,
    #[serde(default)]
    pub embed_vector_dim: usize,
    #[serde(default = "default_true")]
    pub hnsw_storage_fp16: bool,
    #[serde(default)]
    pub enable_l2_global_sharing: bool,
    #[serde(default = "default_true")]
    pub enable_dag_partial_hit: bool,
    #[serde(default = "default_true")]
    pub enable_semantic_singleflight: bool,
    #[serde(default = "default_l2_capacity")]
    pub l2_capacity: usize,
    #[serde(default = "default_l2_similarity_threshold")]
    pub l2_similarity_threshold: f64,
    #[serde(default)]
    pub postgres_url: String,
    #[serde(default)]
    pub redis_url: String,
    #[serde(default)]
    pub sqlite_path: String,
    #[serde(default = "default_rate_limit_rps")]
    pub rate_limit_rps: u32,
    #[serde(default)]
    pub reranker_base_url: String,
    #[serde(default)]
    pub onnx_model_path: String,
    #[serde(default)]
    pub onnx_tokenizer_path: String,
    #[serde(default = "default_reranker_model")]
    pub reranker_model: String,
    #[serde(default = "default_reranker_grey_low")]
    pub reranker_grey_low: f64,
    #[serde(default = "default_reranker_grey_high")]
    pub reranker_grey_high: f64,
    #[serde(default = "default_reranker_top_k")]
    pub reranker_top_k: usize,
    #[serde(default = "default_reranker_timeout_ms")]
    pub reranker_timeout_ms: u64,
    #[serde(default = "default_reranker_max_length")]
    pub reranker_max_length: usize,
    #[serde(default)]
    pub reranker_platt_bias: Option<f64>,
    #[serde(default)]
    pub reranker_platt_temp: Option<f64>,
    #[serde(default)]
    pub reranker_bidirectional: Option<bool>,
    #[serde(default = "default_crc_risk_threshold")]
    pub crc_risk_threshold: f64,
    #[serde(default = "default_crc_alpha_hit")]
    pub crc_alpha_hit: f64,
    #[serde(default = "default_crc_fast_risk_threshold")]
    pub crc_fast_risk_threshold: f64,
    #[serde(default = "default_true")]
    pub enable_cost_aware_roi_gate: bool,
    #[serde(default = "default_input_price_per_1m")]
    pub input_price_per_1m: f64,
    #[serde(default = "default_output_price_per_1m")]
    pub output_price_per_1m: f64,
    #[serde(default = "default_rerank_cost_per_1m")]
    pub rerank_cost_per_1m: f64,
    #[serde(default = "default_roi_safety_multiplier")]
    pub roi_safety_multiplier: f64,
    #[serde(default = "default_roi_default_output_tokens")]
    pub roi_default_output_tokens: f64,
    #[serde(default = "default_fusion_w_ce")]
    pub fusion_w_ce: f64,
    #[serde(default = "default_fusion_w_cosine")]
    pub fusion_w_cosine: f64,
    #[serde(default = "default_fusion_w_entity")]
    pub fusion_w_entity: f64,
    #[serde(default = "default_fusion_w_clifford")]
    pub fusion_w_clifford: f64,
    #[serde(default = "default_fusion_w_interrogative")]
    pub fusion_w_interrogative: f64,
    #[serde(default = "default_fusion_w_decay")]
    pub fusion_w_decay: f64,
    #[serde(default = "default_fusion_w_sparse")]
    pub fusion_w_sparse: f64,
    #[serde(default = "default_max_cache_temperature")]
    pub max_cache_temperature: f64,
    #[serde(default)]
    pub cache_tool_calls: bool,
    #[serde(default = "default_near_miss_audit_delta")]
    pub near_miss_audit_delta: f64,
    #[serde(default = "default_true")]
    pub enable_counterfactual_near_miss_audit: bool,
    #[serde(default)]
    pub singleflight_keepalive_on_zero_receivers: bool,
    #[serde(default = "default_latent_probes_path")]
    pub latent_probes_path: String,
    #[serde(default = "default_nli_contra_threshold")]
    pub nli_contra_threshold: f64,
    #[serde(default = "default_stage2_early_exit_contra")]
    pub stage2_early_exit_contra: f64,
    #[serde(default = "default_stage2_early_exit_entail")]
    pub stage2_early_exit_entail: f64,
    #[serde(default = "default_stage2_top2_margin")]
    pub stage2_top2_margin: f64,
    #[serde(default = "default_cache_lookup_budget_ms")]
    pub cache_lookup_budget_ms: u64,
    #[serde(default)]
    pub auto_prompt_cache_key: bool,
    #[serde(default)]
    pub enable_tool_partial_delta_hint: bool,
    #[serde(default)]
    pub cache_tool_allowlist: Vec<String>,
    #[serde(default)]
    pub cache_tool_denylist: Vec<String>,
    #[serde(default = "default_wal_compact_ops")]
    pub wal_compact_ops: usize,
    #[serde(default)]
    pub shadow_audit_sample_rate: f64,
    #[serde(default = "default_true")]
    pub shadow_auto_heal_enabled: bool,
    #[serde(default = "default_shadow_heal_divergence_threshold")]
    pub shadow_heal_divergence_threshold: f64,
    #[serde(default = "default_true")]
    pub shadow_heal_in_place_refresh: bool,
    #[serde(default = "default_true")]
    pub enable_tool_result_cache: bool,
    #[serde(default = "default_true")]
    pub enable_tool_suffix_synthesis_cache: bool,
    #[serde(default = "default_true")]
    pub enable_agent_context_compaction: bool,
    #[serde(default = "default_agent_compaction_keep_recent_messages")]
    pub agent_compaction_keep_recent_messages: usize,
    #[serde(default = "default_agent_compaction_tool_max_chars")]
    pub agent_compaction_tool_max_chars: usize,
    #[serde(default = "default_agent_compaction_assistant_max_chars")]
    pub agent_compaction_assistant_max_chars: usize,
}

fn default_embedding_model() -> String {
    "BAAI/bge-m3".to_string()
}

fn default_l2_capacity() -> usize {
    10_000
}

fn default_l2_similarity_threshold() -> f64 {
    0.86
}

fn default_rate_limit_rps() -> u32 {
    200
}

fn default_reranker_model() -> String {
    "BAAI/bge-reranker-v2-m3".to_string()
}

fn default_reranker_grey_low() -> f64 {
    0.78
}

fn default_reranker_grey_high() -> f64 {
    0.95
}

fn default_reranker_top_k() -> usize {
    2
}

fn default_reranker_timeout_ms() -> u64 {
    150
}

fn default_reranker_max_length() -> usize {
    160
}

fn default_crc_risk_threshold() -> f64 {
    0.16
}

fn default_crc_alpha_hit() -> f64 {
    0.05
}

fn default_crc_fast_risk_threshold() -> f64 {
    0.16
}

fn default_input_price_per_1m() -> f64 {
    2.50
}

fn default_output_price_per_1m() -> f64 {
    10.00
}

fn default_rerank_cost_per_1m() -> f64 {
    45.0
}

fn default_roi_safety_multiplier() -> f64 {
    1.5
}

fn default_roi_default_output_tokens() -> f64 {
    180.0
}

fn default_fusion_w_ce() -> f64 {
    0.48
}

fn default_fusion_w_cosine() -> f64 {
    0.12
}

fn default_fusion_w_entity() -> f64 {
    0.14
}

fn default_fusion_w_clifford() -> f64 {
    0.18
}

fn default_fusion_w_interrogative() -> f64 {
    0.05
}

fn default_fusion_w_decay() -> f64 {
    0.03
}

fn default_fusion_w_sparse() -> f64 {
    0.06
}

fn default_max_cache_temperature() -> f64 {
    0.7
}

fn default_near_miss_audit_delta() -> f64 {
    0.35
}

fn default_latent_probes_path() -> String {
    "./models/latent_probes.bin".to_string()
}

fn default_nli_contra_threshold() -> f64 {
    0.48
}

fn default_stage2_early_exit_contra() -> f64 {
    0.35
}

fn default_stage2_early_exit_entail() -> f64 {
    0.40
}

fn default_stage2_top2_margin() -> f64 {
    0.04
}

fn default_cache_lookup_budget_ms() -> u64 {
    2_000
}

fn default_wal_compact_ops() -> usize {
    2_000
}

fn default_shadow_heal_divergence_threshold() -> f64 {
    0.35
}

fn default_agent_compaction_keep_recent_messages() -> usize {
    6
}

fn default_agent_compaction_tool_max_chars() -> usize {
    600
}

fn default_agent_compaction_assistant_max_chars() -> usize {
    1_200
}

fn env_nonempty(key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

fn env_csv_list(key: &str) -> Vec<String> {
    env_nonempty(key)
        .map(|raw| {
            raw.split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default()
}

fn env_parse<T: std::str::FromStr>(key: &str) -> Option<T> {
    env_nonempty(key).and_then(|v| v.parse::<T>().ok())
}

fn env_bool_opt(key: &str) -> Option<bool> {
    env_nonempty(key).and_then(|v| match v.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    })
}

fn env_bool(key: &str, default: bool) -> bool {
    env_bool_opt(key).unwrap_or(default)
}

fn parse_oracle_provider_env() -> Option<OracleProvider> {
    env_nonempty("EDKVM_ORACLE_PROVIDER").and_then(|v| match v.to_ascii_lowercase().as_str() {
        "mock" => Some(OracleProvider::Mock),
        "openai" | "openai_compatible" | "vllm" | "ollama" => Some(OracleProvider::Openai),
        "gemini" => Some(OracleProvider::Gemini),
        "anthropic" | "claude" => Some(OracleProvider::Anthropic),
        _ => None,
    })
}

fn infer_oracle_provider_from_keys() -> OracleProvider {
    if env_nonempty("OPENAI_API_KEY").is_some() {
        OracleProvider::Openai
    } else if env_nonempty("GEMINI_API_KEY").is_some_and(|k| k != "MY_GEMINI_API_KEY") {
        OracleProvider::Gemini
    } else if env_nonempty("ANTHROPIC_API_KEY").is_some() {
        OracleProvider::Anthropic
    } else {
        OracleProvider::Mock
    }
}

impl Default for EdkvmConfig {
    fn default() -> Self {
        let embedding_model =
            env_nonempty("EMBEDDING_MODEL").unwrap_or_else(default_embedding_model);
        let embed_model_id =
            env_nonempty("EDKVM_EMBED_MODEL_ID").unwrap_or_else(|| embedding_model.clone());
        let mut cfg = Self {
            fhrr_dim: 256,
            stalk_dim: 48,
            edge_dim: 12,
            hidden_dim: 96,
            alpha: 0.05,
            lambda_max: 4.0,
            surg_ratio: 2.35,
            crc_step_size: 0.08,
            w1: 1.0,
            w2: 0.65,
            edge_thresh: 0.14,
            audit_prob: 0.04,
            oracle_provider: parse_oracle_provider_env().unwrap_or(OracleProvider::Mock),
            openai_base_url: env_nonempty("OPENAI_BASE_URL")
                .unwrap_or_else(|| "https://api.openai.com/v1".to_string()),
            openai_model: env_nonempty("OPENAI_MODEL").unwrap_or_else(|| "gpt-4o-mini".to_string()),
            decoder_mode: DecoderMode::Skeleton,
            local_decoder_base_url: std::env::var("LOCAL_DECODER_BASE_URL").unwrap_or_default(),
            local_decoder_model: env_nonempty("LOCAL_DECODER_MODEL")
                .unwrap_or_else(|| "qwen2.5:1.5b".to_string()),
            data_dir: env_nonempty("EDKVM_DATA_DIR").unwrap_or_else(|| "./data/edkvm".to_string()),
            strict_tenant_isolation: true,
            enable_pii_guard: true,
            bypass_volatile_intents: true,
            enable_zero_shot_distillation: true,
            enable_wal: false,
            encoding_mode: EncodingMode::HybridDenseSymbolic,
            embedding_base_url: std::env::var("EMBEDDING_BASE_URL").unwrap_or_default(),
            embedding_model,
            embed_model_id,
            embed_vector_dim: env_parse("EDKVM_EMBED_VECTOR_DIM").unwrap_or(0),
            hnsw_storage_fp16: env_bool("EDKVM_HNSW_STORAGE_FP16", true),
            enable_l2_global_sharing: env_bool("EDKVM_ENABLE_L2_SHARING", false),
            enable_dag_partial_hit: true,
            enable_semantic_singleflight: true,
            l2_capacity: env_parse("EDKVM_L2_CAPACITY").unwrap_or_else(default_l2_capacity),
            l2_similarity_threshold: env_parse("EDKVM_L2_SIMILARITY_THRESHOLD")
                .unwrap_or_else(default_l2_similarity_threshold),
            postgres_url: std::env::var("DATABASE_URL").unwrap_or_default(),
            redis_url: std::env::var("REDIS_URL").unwrap_or_default(),
            sqlite_path: std::env::var("EDKVM_SQLITE_PATH").unwrap_or_default(),
            rate_limit_rps: env_parse("EDKVM_RATE_LIMIT_RPS")
                .unwrap_or_else(default_rate_limit_rps),
            reranker_base_url: std::env::var("RERANKER_BASE_URL").unwrap_or_default(),
            onnx_model_path: std::env::var("EDKVM_ONNX_MODEL_PATH").unwrap_or_default(),
            onnx_tokenizer_path: std::env::var("EDKVM_ONNX_TOKENIZER_PATH").unwrap_or_default(),
            reranker_model: env_nonempty("RERANKER_MODEL").unwrap_or_else(default_reranker_model),
            reranker_grey_low: env_parse("EDKVM_RERANKER_GREY_LOW")
                .unwrap_or_else(default_reranker_grey_low),
            reranker_grey_high: env_parse("EDKVM_RERANKER_GREY_HIGH")
                .unwrap_or_else(default_reranker_grey_high),
            reranker_top_k: env_parse("EDKVM_RERANKER_TOP_K")
                .unwrap_or_else(default_reranker_top_k),
            reranker_timeout_ms: env_parse("EDKVM_RERANKER_TIMEOUT_MS")
                .unwrap_or_else(default_reranker_timeout_ms),
            reranker_max_length: env_parse("EDKVM_RERANKER_MAX_LENGTH")
                .unwrap_or_else(default_reranker_max_length),
            reranker_platt_bias: env_parse("EDKVM_RERANKER_PLATT_BIAS"),
            reranker_platt_temp: env_parse("EDKVM_RERANKER_PLATT_TEMP"),
            reranker_bidirectional: env_bool_opt("EDKVM_RERANKER_BIDIRECTIONAL"),
            crc_risk_threshold: env_parse("EDKVM_CRC_RISK_THRESHOLD")
                .unwrap_or_else(default_crc_risk_threshold),
            crc_alpha_hit: env_parse("EDKVM_CRC_ALPHA_HIT").unwrap_or_else(default_crc_alpha_hit),
            crc_fast_risk_threshold: env_parse("EDKVM_CRC_FAST_RISK_THRESHOLD")
                .unwrap_or_else(default_crc_fast_risk_threshold),
            enable_cost_aware_roi_gate: true,
            input_price_per_1m: env_parse("EDKVM_INPUT_PRICE_PER_1M")
                .unwrap_or_else(default_input_price_per_1m),
            output_price_per_1m: env_parse("EDKVM_OUTPUT_PRICE_PER_1M")
                .unwrap_or_else(default_output_price_per_1m),
            rerank_cost_per_1m: env_parse("EDKVM_RERANK_COST_PER_1M")
                .unwrap_or_else(default_rerank_cost_per_1m),
            roi_safety_multiplier: env_parse("EDKVM_ROI_SAFETY_MULTIPLIER")
                .unwrap_or_else(default_roi_safety_multiplier),
            roi_default_output_tokens: default_roi_default_output_tokens(),
            fusion_w_ce: default_fusion_w_ce(),
            fusion_w_cosine: default_fusion_w_cosine(),
            fusion_w_entity: default_fusion_w_entity(),
            fusion_w_clifford: default_fusion_w_clifford(),
            fusion_w_interrogative: default_fusion_w_interrogative(),
            fusion_w_decay: default_fusion_w_decay(),
            fusion_w_sparse: default_fusion_w_sparse(),
            max_cache_temperature: env_parse("EDKVM_MAX_CACHE_TEMPERATURE")
                .unwrap_or_else(default_max_cache_temperature),
            cache_tool_calls: env_bool("EDKVM_CACHE_TOOL_CALLS", false),
            near_miss_audit_delta: env_parse("EDKVM_NEAR_MISS_AUDIT_DELTA")
                .unwrap_or_else(default_near_miss_audit_delta),
            enable_counterfactual_near_miss_audit: env_bool(
                "EDKVM_ENABLE_COUNTERFACTUAL_NEAR_MISS_AUDIT",
                true,
            ),
            singleflight_keepalive_on_zero_receivers: env_bool(
                "EDKVM_SINGLEFLIGHT_KEEPALIVE",
                false,
            ),
            latent_probes_path: env_nonempty("EDKVM_LATENT_PROBES_PATH")
                .unwrap_or_else(default_latent_probes_path),
            nli_contra_threshold: env_parse("EDKVM_NLI_CONTRA_THRESHOLD")
                .unwrap_or_else(default_nli_contra_threshold),
            stage2_early_exit_contra: env_parse("EDKVM_STAGE2_EARLY_EXIT_CONTRA")
                .unwrap_or_else(default_stage2_early_exit_contra),
            stage2_early_exit_entail: env_parse("EDKVM_STAGE2_EARLY_EXIT_ENTAIL")
                .unwrap_or_else(default_stage2_early_exit_entail),
            stage2_top2_margin: env_parse("EDKVM_STAGE2_TOP2_MARGIN")
                .unwrap_or_else(default_stage2_top2_margin),
            cache_lookup_budget_ms: env_parse("EDKVM_CACHE_LOOKUP_BUDGET_MS")
                .unwrap_or_else(default_cache_lookup_budget_ms),
            auto_prompt_cache_key: env_bool("EDKVM_AUTO_PROMPT_CACHE_KEY", false),
            enable_tool_partial_delta_hint: env_bool("EDKVM_ENABLE_TOOL_PARTIAL_DELTA_HINT", false),
            cache_tool_allowlist: env_csv_list("EDKVM_CACHE_TOOL_ALLOWLIST"),
            cache_tool_denylist: env_csv_list("EDKVM_CACHE_TOOL_DENYLIST"),
            wal_compact_ops: env_parse("EDKVM_WAL_COMPACT_OPS")
                .unwrap_or_else(default_wal_compact_ops),
            shadow_audit_sample_rate: env_parse("EDKVM_SHADOW_AUDIT_SAMPLE_RATE").unwrap_or(0.0),
            shadow_auto_heal_enabled: env_bool("EDKVM_SHADOW_AUTO_HEAL_ENABLED", true),
            shadow_heal_divergence_threshold: env_parse("EDKVM_SHADOW_HEAL_DIVERGENCE_THRESHOLD")
                .unwrap_or_else(default_shadow_heal_divergence_threshold),
            shadow_heal_in_place_refresh: env_bool("EDKVM_SHADOW_HEAL_IN_PLACE_REFRESH", true),
            enable_tool_result_cache: env_bool("EDKVM_ENABLE_TOOL_RESULT_CACHE", true),
            enable_tool_suffix_synthesis_cache: env_bool(
                "EDKVM_ENABLE_TOOL_SUFFIX_SYNTHESIS_CACHE",
                true,
            ),
            enable_agent_context_compaction: env_bool(
                "EDKVM_ENABLE_AGENT_CONTEXT_COMPACTION",
                true,
            ),
            agent_compaction_keep_recent_messages: env_parse("EDKVM_AGENT_COMPACTION_KEEP_RECENT")
                .unwrap_or_else(default_agent_compaction_keep_recent_messages),
            agent_compaction_tool_max_chars: env_parse("EDKVM_AGENT_COMPACTION_TOOL_MAX_CHARS")
                .unwrap_or_else(default_agent_compaction_tool_max_chars),
            agent_compaction_assistant_max_chars: env_parse(
                "EDKVM_AGENT_COMPACTION_ASSISTANT_MAX_CHARS",
            )
            .unwrap_or_else(default_agent_compaction_assistant_max_chars),
        };
        cfg.clamp_invariants();
        cfg
    }
}

impl EdkvmConfig {
    /// Production runtime configuration used by `edkvm-server` in strongest mode:
    /// - Defaults embedding (`BAAI/bge-m3`) and reranker (`BAAI/bge-reranker-v2-m3`) to local
    ///   endpoints (`http://127.0.0.1:18090/v1` and `http://127.0.0.1:18091`) unless overridden
    ///   with remote URLs via `EMBEDDING_BASE_URL` / `RERANKER_BASE_URL`.
    /// - Enables full-capability pipeline features (HybridDenseSymbolic, L2 global sharing,
    ///   Causal DAG partial hits, Semantic Singleflight, Cost-Aware VoI ROI Gate, Counterfactual
    ///   Near-Miss OCRC Audit, bidirectional Cross-Encoder verification, WAL persistence).
    /// - Automatically infers `OracleProvider` from configured API keys when unset.
    pub fn from_env_production() -> Self {
        let mut cfg = Self::default();
        if parse_oracle_provider_env().is_none() {
            cfg.oracle_provider = infer_oracle_provider_from_keys();
        }
        cfg.embedding_base_url = env_nonempty("EMBEDDING_BASE_URL")
            .unwrap_or_else(|| "http://127.0.0.1:18090/v1".to_string());
        cfg.embed_model_id =
            env_nonempty("EDKVM_EMBED_MODEL_ID").unwrap_or_else(|| "bge-m3-1024".to_string());
        if env_parse::<usize>("EDKVM_EMBED_VECTOR_DIM").is_none() {
            cfg.embed_vector_dim = 1024;
        }
        cfg.reranker_base_url = env_nonempty("RERANKER_BASE_URL")
            .unwrap_or_else(|| "http://127.0.0.1:18091".to_string());
        cfg.reranker_bidirectional = env_bool_opt("EDKVM_RERANKER_BIDIRECTIONAL").or(Some(true));
        cfg.enable_wal = env_bool("EDKVM_ENABLE_WAL", true);
        cfg.encoding_mode = EncodingMode::HybridDenseSymbolic;
        cfg.enable_l2_global_sharing = env_bool("EDKVM_ENABLE_L2_SHARING", true);
        cfg.enable_dag_partial_hit = env_bool("EDKVM_ENABLE_DAG_PARTIAL_HIT", true);
        cfg.enable_semantic_singleflight = env_bool("EDKVM_ENABLE_SEMANTIC_SINGLEFLIGHT", true);
        cfg.enable_cost_aware_roi_gate = env_bool("EDKVM_ENABLE_COST_AWARE_ROI_GATE", true);
        cfg.enable_counterfactual_near_miss_audit =
            env_bool("EDKVM_ENABLE_COUNTERFACTUAL_NEAR_MISS_AUDIT", true);
        cfg.l2_similarity_threshold = env_parse("EDKVM_L2_SIMILARITY_THRESHOLD").unwrap_or(0.78);
        cfg.reranker_grey_low = env_parse("EDKVM_RERANKER_GREY_LOW").unwrap_or(0.78);
        cfg.reranker_grey_high = env_parse("EDKVM_RERANKER_GREY_HIGH").unwrap_or(0.96);
        cfg.reranker_timeout_ms = env_parse("EDKVM_RERANKER_TIMEOUT_MS").unwrap_or(500);
        cfg.crc_risk_threshold = env_parse("EDKVM_CRC_RISK_THRESHOLD").unwrap_or(0.22);
        cfg.crc_fast_risk_threshold = env_parse("EDKVM_CRC_FAST_RISK_THRESHOLD").unwrap_or(0.12);
        cfg.cache_lookup_budget_ms = env_parse("EDKVM_CACHE_LOOKUP_BUDGET_MS").unwrap_or(220);
        cfg.auto_prompt_cache_key = env_bool("EDKVM_AUTO_PROMPT_CACHE_KEY", true);
        cfg.cache_tool_calls = env_bool("EDKVM_CACHE_TOOL_CALLS", true);
        cfg.singleflight_keepalive_on_zero_receivers =
            env_bool("EDKVM_SINGLEFLIGHT_KEEPALIVE", true);
        cfg.enable_tool_partial_delta_hint = env_bool("EDKVM_ENABLE_TOOL_PARTIAL_DELTA_HINT", true);
        cfg.wal_compact_ops = env_parse("EDKVM_WAL_COMPACT_OPS").unwrap_or(1_500);
        cfg.shadow_audit_sample_rate = env_parse("EDKVM_SHADOW_AUDIT_SAMPLE_RATE").unwrap_or(0.02);
        cfg.shadow_auto_heal_enabled = env_bool("EDKVM_SHADOW_AUTO_HEAL_ENABLED", true);
        cfg.shadow_heal_divergence_threshold = env_parse("EDKVM_SHADOW_HEAL_DIVERGENCE_THRESHOLD")
            .unwrap_or_else(default_shadow_heal_divergence_threshold);
        cfg.shadow_heal_in_place_refresh = env_bool("EDKVM_SHADOW_HEAL_IN_PLACE_REFRESH", true);
        cfg.enable_tool_result_cache = env_bool("EDKVM_ENABLE_TOOL_RESULT_CACHE", true);
        cfg.enable_tool_suffix_synthesis_cache =
            env_bool("EDKVM_ENABLE_TOOL_SUFFIX_SYNTHESIS_CACHE", true);
        cfg.enable_agent_context_compaction =
            env_bool("EDKVM_ENABLE_AGENT_CONTEXT_COMPACTION", true);
        cfg.agent_compaction_keep_recent_messages = env_parse("EDKVM_AGENT_COMPACTION_KEEP_RECENT")
            .unwrap_or_else(default_agent_compaction_keep_recent_messages);
        cfg.agent_compaction_tool_max_chars = env_parse("EDKVM_AGENT_COMPACTION_TOOL_MAX_CHARS")
            .unwrap_or_else(default_agent_compaction_tool_max_chars);
        cfg.agent_compaction_assistant_max_chars =
            env_parse("EDKVM_AGENT_COMPACTION_ASSISTANT_MAX_CHARS")
                .unwrap_or_else(default_agent_compaction_assistant_max_chars);
        cfg.sqlite_path = env_nonempty("EDKVM_SQLITE_PATH").unwrap_or_else(|| {
            format!(
                "{}/edkvm_audit.db",
                cfg.data_dir.trim_end_matches(['/', '\\'])
            )
        });
        cfg.clamp_invariants();
        cfg
    }
    /// Canonical active embedding model identifier used to isolate L1/WAL/pgvector spaces.
    pub fn effective_embed_model_id(&self) -> String {
        if !self.embed_model_id.trim().is_empty() {
            self.embed_model_id.trim().to_string()
        } else if !self.embedding_model.trim().is_empty() {
            self.embedding_model.trim().to_string()
        } else {
            "local-dense-128d".to_string()
        }
    }

    /// Clamp tunable conformal and threshold hyperparameters into mathematically safe bounds.
    pub fn clamp_invariants(&mut self) {
        self.alpha = self.alpha.clamp(0.01, 0.49);
        self.lambda_max = self.lambda_max.max(0.1);
        self.surg_ratio = self.surg_ratio.max(1.1);
        self.crc_step_size = self.crc_step_size.max(0.001);
        self.edge_thresh = self.edge_thresh.max(0.001);
        self.audit_prob = self.audit_prob.clamp(0.0, 1.0);
        self.l2_capacity = self.l2_capacity.clamp(16, 1_000_000);
        self.l2_similarity_threshold = self.l2_similarity_threshold.clamp(0.50, 0.995);
        self.rate_limit_rps = self.rate_limit_rps.clamp(1, 100_000);
        self.reranker_grey_low = self.reranker_grey_low.clamp(0.55, 0.96);
        self.reranker_grey_high = self
            .reranker_grey_high
            .clamp(self.reranker_grey_low + 0.02, 0.995);
        self.reranker_top_k = self.reranker_top_k.clamp(1, 10);
        self.reranker_timeout_ms = self.reranker_timeout_ms.clamp(5, 5_000);
        self.reranker_max_length = self.reranker_max_length.clamp(64, 512);
        if let Some(t) = self.reranker_platt_temp {
            self.reranker_platt_temp = Some(t.clamp(0.05, 50.0));
        }
        self.crc_risk_threshold = self.crc_risk_threshold.clamp(0.03, 0.85);
        self.crc_alpha_hit = self.crc_alpha_hit.clamp(0.01, 0.25);
        self.crc_fast_risk_threshold = self.crc_fast_risk_threshold.clamp(0.03, 0.85);
        self.input_price_per_1m = self.input_price_per_1m.clamp(0.0, 500.0);
        self.output_price_per_1m = self.output_price_per_1m.clamp(0.0, 1_000.0);
        self.rerank_cost_per_1m = self.rerank_cost_per_1m.clamp(0.0, 500.0);
        self.roi_safety_multiplier = self.roi_safety_multiplier.clamp(1.0, 10.0);
        self.roi_default_output_tokens = self.roi_default_output_tokens.clamp(8.0, 8_192.0);
        self.fusion_w_ce = self.fusion_w_ce.clamp(0.0, 1.0);
        self.fusion_w_cosine = self.fusion_w_cosine.clamp(0.0, 1.0);
        self.fusion_w_entity = self.fusion_w_entity.clamp(0.0, 1.0);
        self.fusion_w_clifford = self.fusion_w_clifford.clamp(0.0, 1.0);
        self.fusion_w_interrogative = self.fusion_w_interrogative.clamp(0.0, 1.0);
        self.fusion_w_decay = self.fusion_w_decay.clamp(0.0, 1.0);
        self.fusion_w_sparse = self.fusion_w_sparse.clamp(0.0, 1.0);
        self.max_cache_temperature = self.max_cache_temperature.clamp(0.0, 2.0);
        self.near_miss_audit_delta = self.near_miss_audit_delta.clamp(0.02, 0.85);
        self.nli_contra_threshold = self.nli_contra_threshold.clamp(0.15, 0.95);
        self.stage2_early_exit_contra = self.stage2_early_exit_contra.clamp(0.10, 0.95);
        self.stage2_early_exit_entail = self.stage2_early_exit_entail.clamp(0.01, 0.85);
        self.stage2_top2_margin = self.stage2_top2_margin.clamp(0.0, 0.25);
        self.cache_lookup_budget_ms = self.cache_lookup_budget_ms.clamp(20, 30_000);
        self.wal_compact_ops = self.wal_compact_ops.clamp(16, 100_000);
        self.shadow_audit_sample_rate = self.shadow_audit_sample_rate.clamp(0.0, 1.0);
        self.shadow_heal_divergence_threshold =
            self.shadow_heal_divergence_threshold.clamp(0.05, 0.95);
        self.agent_compaction_keep_recent_messages =
            self.agent_compaction_keep_recent_messages.clamp(2, 32);
        self.agent_compaction_tool_max_chars =
            self.agent_compaction_tool_max_chars.clamp(200, 16_000);
        self.agent_compaction_assistant_max_chars =
            self.agent_compaction_assistant_max_chars.clamp(400, 24_000);
    }
}

/// Partial update payload accepted by `POST /v1/edkvm/config`.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PartialEdkvmConfig {
    pub alpha: Option<f64>,
    pub lambda_max: Option<f64>,
    pub surg_ratio: Option<f64>,
    pub crc_step_size: Option<f64>,
    pub w1: Option<f64>,
    pub w2: Option<f64>,
    pub edge_thresh: Option<f64>,
    pub audit_prob: Option<f64>,
    pub oracle_provider: Option<OracleProvider>,
    pub openai_base_url: Option<String>,
    pub openai_model: Option<String>,
    pub decoder_mode: Option<DecoderMode>,
    pub local_decoder_base_url: Option<String>,
    pub local_decoder_model: Option<String>,
    pub strict_tenant_isolation: Option<bool>,
    pub enable_pii_guard: Option<bool>,
    pub bypass_volatile_intents: Option<bool>,
    pub enable_zero_shot_distillation: Option<bool>,
    pub enable_wal: Option<bool>,
    pub encoding_mode: Option<EncodingMode>,
    pub embedding_base_url: Option<String>,
    pub embedding_model: Option<String>,
    pub embed_model_id: Option<String>,
    pub embed_vector_dim: Option<usize>,
    pub hnsw_storage_fp16: Option<bool>,
    pub enable_l2_global_sharing: Option<bool>,
    pub enable_dag_partial_hit: Option<bool>,
    pub enable_semantic_singleflight: Option<bool>,
    pub l2_capacity: Option<usize>,
    pub l2_similarity_threshold: Option<f64>,
    pub postgres_url: Option<String>,
    pub redis_url: Option<String>,
    pub rate_limit_rps: Option<u32>,
    pub reranker_base_url: Option<String>,
    pub onnx_model_path: Option<String>,
    pub onnx_tokenizer_path: Option<String>,
    pub reranker_model: Option<String>,
    pub reranker_grey_low: Option<f64>,
    pub reranker_grey_high: Option<f64>,
    pub reranker_top_k: Option<usize>,
    pub reranker_timeout_ms: Option<u64>,
    pub reranker_max_length: Option<usize>,
    pub reranker_platt_bias: Option<f64>,
    pub reranker_platt_temp: Option<f64>,
    pub reranker_bidirectional: Option<bool>,
    pub crc_risk_threshold: Option<f64>,
    pub crc_alpha_hit: Option<f64>,
    pub crc_fast_risk_threshold: Option<f64>,
    pub enable_cost_aware_roi_gate: Option<bool>,
    pub input_price_per_1m: Option<f64>,
    pub output_price_per_1m: Option<f64>,
    pub rerank_cost_per_1m: Option<f64>,
    pub roi_safety_multiplier: Option<f64>,
    pub roi_default_output_tokens: Option<f64>,
    pub fusion_w_ce: Option<f64>,
    pub fusion_w_cosine: Option<f64>,
    pub fusion_w_entity: Option<f64>,
    pub fusion_w_clifford: Option<f64>,
    pub fusion_w_interrogative: Option<f64>,
    pub fusion_w_decay: Option<f64>,
    pub fusion_w_sparse: Option<f64>,
    pub max_cache_temperature: Option<f64>,
    pub cache_tool_calls: Option<bool>,
    pub near_miss_audit_delta: Option<f64>,
    pub enable_counterfactual_near_miss_audit: Option<bool>,
    pub singleflight_keepalive_on_zero_receivers: Option<bool>,
    pub latent_probes_path: Option<String>,
    pub nli_contra_threshold: Option<f64>,
    pub stage2_early_exit_contra: Option<f64>,
    pub stage2_early_exit_entail: Option<f64>,
    pub stage2_top2_margin: Option<f64>,
    pub cache_lookup_budget_ms: Option<u64>,
    pub auto_prompt_cache_key: Option<bool>,
    pub enable_tool_partial_delta_hint: Option<bool>,
    pub cache_tool_allowlist: Option<Vec<String>>,
    pub cache_tool_denylist: Option<Vec<String>>,
    pub wal_compact_ops: Option<usize>,
    pub shadow_audit_sample_rate: Option<f64>,
    pub shadow_auto_heal_enabled: Option<bool>,
    pub shadow_heal_divergence_threshold: Option<f64>,
    pub shadow_heal_in_place_refresh: Option<bool>,
    pub enable_tool_result_cache: Option<bool>,
    pub enable_tool_suffix_synthesis_cache: Option<bool>,
    pub enable_agent_context_compaction: Option<bool>,
    pub agent_compaction_keep_recent_messages: Option<usize>,
    pub agent_compaction_tool_max_chars: Option<usize>,
    pub agent_compaction_assistant_max_chars: Option<usize>,
}

/// Adversarial benchmark dimension label.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BenchmarkCategory {
    SynonymParaphrase,
    NegationFlip,
    NumericBoundary,
    MultiConstraint,
}

impl BenchmarkCategory {
    /// Human-readable Chinese label matching the UI matrix.
    pub const fn label(self) -> &'static str {
        match self {
            Self::SynonymParaphrase => "同义改写复用",
            Self::NegationFlip => "否定词极性反转",
            Self::NumericBoundary => "数值边界敏感",
            Self::MultiConstraint => "多跳约束组合",
        }
    }
}

/// Benchmark test case descriptor.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BenchmarkCase {
    pub id: String,
    pub index: usize,
    pub category: BenchmarkCategory,
    pub domain: DomainShardId,
    pub query: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pair_of: Option<String>,
    pub expected_decision: String,
    pub expected_polarity: u8,
}

/// Per-case comparison result inside `BenchmarkReport`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BenchmarkCaseResult {
    pub id: String,
    pub index: usize,
    pub category: BenchmarkCategory,
    pub domain: DomainShardId,
    pub query: String,
    pub oracle_answer: String,
    pub cosine_cache_hit: bool,
    pub cosine_cache_sim: f64,
    pub cosine_divergence: f64,
    pub cosine_intel: f64,
    pub edkvm_route: RouteTier,
    pub edkvm_risk: f64,
    pub edkvm_lambda: f64,
    pub edkvm_divergence: f64,
    pub edkvm_intel: f64,
    pub edkvm_tokens_saved: usize,
}

/// Per-category aggregate metrics for the 64-case adversarial benchmark.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CategorySummary {
    pub category: BenchmarkCategory,
    pub label: String,
    pub count: usize,
    pub cosine_hit_rate: f64,
    pub cosine_avg_intel: f64,
    pub cosine_collapse_rate: f64,
    pub edkvm_local_rate: f64,
    pub edkvm_surgical_rate: f64,
    pub edkvm_oracle_rate: f64,
    pub edkvm_avg_intel: f64,
    pub edkvm_collapse_rate: f64,
}

/// Overall metrics section inside `BenchmarkReport`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BenchmarkOverall {
    pub cosine_hit_rate: f64,
    pub cosine_avg_intel: f64,
    pub cosine_collapse_rate: f64,
    pub edkvm_hit_or_surgical_rate: f64,
    pub edkvm_local_direct_rate: f64,
    pub edkvm_surgical_rate: f64,
    pub edkvm_oracle_rate: f64,
    pub edkvm_avg_intel: f64,
    pub edkvm_post_warmup_local_rate: f64,
    pub edkvm_post_warmup_intel: f64,
    pub edkvm_token_savings_ratio: f64,
    pub red_line_passed: bool,
}

/// Step-by-step online trajectory sample.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrajectoryPoint {
    pub step: usize,
    pub cosine_rolling_intel: f64,
    pub edkvm_rolling_intel: f64,
    pub edkvm_cumulative_hit_rate: f64,
    #[serde(rename = "lambdaT")]
    pub lambda_t: f64,
    pub risk_score: f64,
    pub route: RouteTier,
}

/// Full 64-case adversarial comparison report.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BenchmarkReport {
    pub run_id: String,
    pub timestamp: u64,
    pub total_cases: usize,
    pub duration_ms: f64,
    pub overall: BenchmarkOverall,
    pub by_category: Vec<CategorySummary>,
    pub trajectory: Vec<TrajectoryPoint>,
    pub cases: Vec<BenchmarkCaseResult>,
}

/// Helper to return current epoch milliseconds cleanly without panicking.
pub fn current_epoch_ms() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Round floating-point telemetry values cleanly to N decimal digits.
pub fn round_n(value: f64, decimals: u32) -> f64 {
    let factor = 10_f64.powi(decimals as i32);
    (value * factor).round() / factor
}
