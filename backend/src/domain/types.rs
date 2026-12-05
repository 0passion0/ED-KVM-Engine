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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum BypassReason {
    #[default]
    None,
    PiiCredential,
    VolatileIntent,
    AgentToolLoop,
    MultiNumericGuard,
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
    #[serde(default = "default_rate_limit_rps")]
    pub rate_limit_rps: u32,
}

fn default_embedding_model() -> String {
    "bge-small-zh-v1.5".to_string()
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

impl Default for EdkvmConfig {
    fn default() -> Self {
        let enable_l2_global_sharing = std::env::var("EDKVM_ENABLE_L2_SHARING")
            .ok()
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
            .unwrap_or(false);
        let rate_limit_rps = std::env::var("EDKVM_RATE_LIMIT_RPS")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or_else(default_rate_limit_rps);
        Self {
            fhrr_dim: 256,
            stalk_dim: 48,
            edge_dim: 12,
            hidden_dim: 96,
            alpha: 0.06,
            lambda_max: 4.0,
            surg_ratio: 2.35,
            crc_step_size: 0.08,
            w1: 1.0,
            w2: 0.65,
            edge_thresh: 0.14,
            audit_prob: 0.06,
            oracle_provider: OracleProvider::Mock,
            openai_base_url: std::env::var("OPENAI_BASE_URL")
                .unwrap_or_else(|_| "https://api.openai.com/v1".to_string()),
            openai_model: std::env::var("OPENAI_MODEL")
                .unwrap_or_else(|_| "gpt-4o-mini".to_string()),
            decoder_mode: DecoderMode::Skeleton,
            local_decoder_base_url: std::env::var("LOCAL_DECODER_BASE_URL").unwrap_or_default(),
            local_decoder_model: std::env::var("LOCAL_DECODER_MODEL")
                .unwrap_or_else(|_| "qwen2.5:1.5b".to_string()),
            data_dir: std::env::var("EDKVM_DATA_DIR")
                .unwrap_or_else(|_| "./data/edkvm".to_string()),
            strict_tenant_isolation: true,
            enable_pii_guard: true,
            bypass_volatile_intents: true,
            enable_zero_shot_distillation: true,
            enable_wal: false,
            encoding_mode: EncodingMode::HybridDenseSymbolic,
            embedding_base_url: std::env::var("EMBEDDING_BASE_URL").unwrap_or_default(),
            embedding_model: std::env::var("EMBEDDING_MODEL")
                .unwrap_or_else(|_| default_embedding_model()),
            enable_l2_global_sharing,
            enable_dag_partial_hit: true,
            enable_semantic_singleflight: true,
            l2_capacity: default_l2_capacity(),
            l2_similarity_threshold: default_l2_similarity_threshold(),
            postgres_url: std::env::var("DATABASE_URL").unwrap_or_default(),
            redis_url: std::env::var("REDIS_URL").unwrap_or_default(),
            rate_limit_rps,
        }
    }
}

impl EdkvmConfig {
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
    pub enable_l2_global_sharing: Option<bool>,
    pub enable_dag_partial_hit: Option<bool>,
    pub enable_semantic_singleflight: Option<bool>,
    pub l2_capacity: Option<usize>,
    pub l2_similarity_threshold: Option<f64>,
    pub postgres_url: Option<String>,
    pub redis_url: Option<String>,
    pub rate_limit_rps: Option<u32>,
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
