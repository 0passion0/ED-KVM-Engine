//! Enterprise Shared Production KV Gateway (`SharedKvGateway`).
//!
//! Orchestrates all Phase 1 + Phase 2 high-dimensional architectural upgrades in one lock-free,
//! Fail-Open pipeline:
//! 1. **Four-Dimensional Epistemic Scope** (`L1Private`, `L2GlobalShared`, `Bypass`, temporal
//!    half-life decay, multi-turn decontextualization promotion, content-style decoupling).
//! 2. **Causal Semantic DAG + Topological Wavefront Partial-Hit + VoI Delta Router +
//!    Dual-Track Fusion + Async Write-Amplified Atomization**.
//! 3. **Semantic Singleflight** (Ring-LSH + complex polarity coalescing across concurrent misses).
//! 4. **Phase 2 Dual Hard-Veto + 6D Continuous Soft Risk Vector + Grey-Zone ONNX Cross-Encoder
//!    and CRC Risk Fusion**, backed by **Redis Streams + Global Epoch Lease** cluster sync,
//!    W-TinyLFU governance, and Prometheus observability.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use dashmap::DashMap;
use serde::{Deserialize, Serialize};
use tokio::task::JoinHandle;

use crate::adapters::checkpoint::AtomicJsonCheckpointStore;
use crate::adapters::embedder::{CompositeDenseEmbedder, HybridEmbeddingResult};
use crate::adapters::oracle::{estimate_chat_context_tokens, estimate_tokens};
use crate::adapters::storage::{
    cosine_sim_f32, CacheEntryRecord, ClusterSyncEvent, InMemoryL2StorageBackend,
    PostgresPgVectorBackend, ReconciliationOutcome, RedisSyncBus, RedisSyncStats, StorageBackend,
};
use crate::core::crc::{
    ConditionalCrcStatus, ConditionalHitCrcController, ConformalRiskController, HitRoutePath,
};
use crate::core::fhrr::fnv1a32;
use crate::core::wtinylfu::LifecycleStats;
use crate::domain::{
    current_epoch_ms, round_n, BypassReason, CrcStatus, EdkvmConfig, EdkvmError, EdkvmResult,
    RouteTier,
};
use crate::pipeline::agent_opt::{
    compact_upstream_context_if_needed, compute_suffix_tool_loop_key,
    compute_tool_result_cache_key, extract_completed_tool_observations,
    is_single_tool_name_permitted,
};
pub use crate::pipeline::dag::{
    atomize_full_response, CausalDagDecomposer, CausalQueryDag, DependencyEdgeKind, VoIConfig,
    VoIDecision, VoIDeltaRouter,
};
use crate::pipeline::epistemic::{
    assess_epistemic_scope, CacheTier, EpistemicAssessment, TemporalHalfLife,
};
use crate::pipeline::fusion::DualTrackFusionEngine;
use crate::pipeline::guard::{
    compute_canonical_trajectory_key, compute_soft_risk_vector, evaluate_hard_vetoes,
    extract_symbolic_fingerprint, extract_symbolic_fingerprint_with_sparse,
    rebind_fresh_tool_call_ids, HardVetoReason, L2WriteRejectionReason, RequestScope,
    RiskFusionWeights, SecurityGuard, SoftRiskVector, SymbolicFingerprint, WriteAdmissionGuard,
    WriteAdmissionVerdict,
};
use crate::pipeline::judge::IntelligenceJudge;
use crate::pipeline::latent_probes::{LatentProbes, OnlineDriftHalfLifeTracker};
use crate::pipeline::reranker::{GreyZoneReranker, RerankerConfig, RerankerStats};
use crate::pipeline::resilience::{
    retry_with_backoff, ApiKeyAuthenticator, CircuitBreaker, CircuitBreakerSnapshot,
    TokenBucketLimiter,
};
use crate::pipeline::roi_gate::{CostAwareRoiGate, RoiGateConfig, RoiGateStats};
use crate::pipeline::singleflight::{
    await_singleflight_completion, FlightTicket, InFlightSignature, SemanticSingleflight,
    SingleflightEvent, SingleflightPayload, SingleflightStats,
};
use crate::pipeline::subword_math::{
    extract_diff_window_pair, fallback_sparse_tokens, sparse_tokens_from_map,
};
use crate::ports::{
    CheckpointStore, DenseEmbedderPort, EmbedderRuntimeConfig, OraclePort, OracleRuntimeConfig,
    SlmRendererPort, UpstreamChatContext,
};

const SHARED_CACHE_SNAPSHOT_FILE: &str = "shared_cache_snapshot.json";
const SHARED_CACHE_WAL_FILE: &str = "shared_cache.wal.jsonl";
const B64_TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn encode_f16_vec_b64(vec: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(vec.len() * 2);
    for &v in vec {
        let bits = half::f16::from_f32(v).to_le_bytes();
        bytes.extend_from_slice(&bits);
    }
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0];
        let b1 = if chunk.len() > 1 { chunk[1] } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] } else { 0 };
        let n = ((b0 as u32) << 16) | ((b1 as u32) << 8) | (b2 as u32);
        out.push(B64_TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(B64_TABLE[((n >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(B64_TABLE[((n >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(B64_TABLE[(n & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn decode_b64_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

fn decode_f16_vec_b64(encoded: &str) -> Option<Vec<f32>> {
    let raw = encoded.as_bytes();
    if !raw.len().is_multiple_of(4) {
        return None;
    }
    let mut bytes = Vec::with_capacity((raw.len() / 4) * 3);
    for chunk in raw.as_chunks::<4>().0 {
        let v0 = decode_b64_val(chunk[0])?;
        let v1 = decode_b64_val(chunk[1])?;
        let pad2 = chunk[2] == b'=';
        let pad3 = chunk[3] == b'=';
        let v2 = if pad2 { 0 } else { decode_b64_val(chunk[2])? };
        let v3 = if pad3 { 0 } else { decode_b64_val(chunk[3])? };
        let n = ((v0 as u32) << 18) | ((v1 as u32) << 12) | ((v2 as u32) << 6) | (v3 as u32);
        bytes.push(((n >> 16) & 0xFF) as u8);
        if !pad2 {
            bytes.push(((n >> 8) & 0xFF) as u8);
        }
        if !pad3 {
            bytes.push((n & 0xFF) as u8);
        }
    }
    if !bytes.len().is_multiple_of(2) {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.as_chunks::<2>().0 {
        out.push(half::f16::from_le_bytes([pair[0], pair[1]]).to_f32());
    }
    Some(out)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct CompactSnapshotRecord {
    key: String,
    namespace: String,
    tier: CacheTier,
    normalized_query: String,
    answer: String,
    embedding_f16_b64: String,
    #[serde(default)]
    embed_model_id: String,
    #[serde(default)]
    vector_dim: usize,
    #[serde(default)]
    sparse_weights: BTreeMap<String, f32>,
    #[serde(default)]
    sparse_tokens: Vec<crate::pipeline::subword_math::SparseToken>,
    half_life: crate::pipeline::epistemic::TemporalHalfLife,
    half_life_secs: f64,
    created_at_ms: u64,
    knowledge_epoch: u64,
    model_version: String,
    prompt_tokens: usize,
    output_tokens: usize,
    symbolic_json: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<serde_json::Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    finish_reason: Option<String>,
}

impl From<CacheEntryRecord> for CompactSnapshotRecord {
    fn from(r: CacheEntryRecord) -> Self {
        let dim = if r.vector_dim > 0 {
            r.vector_dim
        } else {
            r.embedding.len()
        };
        Self {
            key: r.key,
            namespace: r.namespace,
            tier: r.tier,
            normalized_query: r.normalized_query,
            answer: r.answer,
            embedding_f16_b64: encode_f16_vec_b64(&r.embedding),
            embed_model_id: r.embed_model_id,
            vector_dim: dim,
            sparse_weights: r.sparse_weights,
            sparse_tokens: r.sparse_tokens,
            half_life: r.half_life,
            half_life_secs: r.half_life_secs,
            created_at_ms: r.created_at_ms,
            knowledge_epoch: r.knowledge_epoch,
            model_version: r.model_version,
            prompt_tokens: r.prompt_tokens,
            output_tokens: r.output_tokens,
            symbolic_json: r.symbolic_json,
            tool_calls: r.tool_calls,
            finish_reason: r.finish_reason,
        }
    }
}

impl CompactSnapshotRecord {
    fn into_cache_entry_record(self) -> Option<CacheEntryRecord> {
        let embedding = decode_f16_vec_b64(&self.embedding_f16_b64)?;
        let vector_dim = if self.vector_dim > 0 {
            self.vector_dim
        } else {
            embedding.len()
        };
        Some(CacheEntryRecord {
            key: self.key,
            namespace: self.namespace,
            tier: self.tier,
            normalized_query: self.normalized_query,
            answer: self.answer,
            embedding,
            embed_model_id: self.embed_model_id,
            vector_dim,
            sparse_weights: self.sparse_weights,
            sparse_tokens: self.sparse_tokens,
            half_life: self.half_life,
            half_life_secs: self.half_life_secs,
            created_at_ms: self.created_at_ms,
            knowledge_epoch: self.knowledge_epoch,
            model_version: self.model_version,
            prompt_tokens: self.prompt_tokens,
            output_tokens: self.output_tokens,
            symbolic_json: self.symbolic_json,
            tool_calls: self.tool_calls,
            finish_reason: self.finish_reason,
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct SharedCacheSnapshotPayload {
    version: u32,
    saved_at: u64,
    embed_model_id: String,
    vector_dim: usize,
    knowledge_epoch: u64,
    model_version: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    records: Vec<CacheEntryRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    compact_records: Vec<CompactSnapshotRecord>,
}

impl SharedCacheSnapshotPayload {
    fn into_records(self) -> Vec<CacheEntryRecord> {
        if !self.compact_records.is_empty() {
            self.compact_records
                .into_iter()
                .filter_map(CompactSnapshotRecord::into_cache_entry_record)
                .collect()
        } else {
            self.records
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum SharedCacheWalOp {
    Put {
        saved_at: u64,
        record: Box<CacheEntryRecord>,
    },
    InvalidateEpoch {
        saved_at: u64,
        new_epoch: u64,
        model_version: Option<String>,
    },
    InvalidateNamespace {
        saved_at: u64,
        namespace: String,
    },
    InvalidateKey {
        saved_at: u64,
        namespace: String,
        key: String,
    },
    Reset {
        saved_at: u64,
    },
}

#[derive(Debug, Clone)]
struct WalPersistenceConfig {
    enable_wal: bool,
    data_dir: String,
    embed_model_id: String,
    vector_dim: usize,
    compact_ops: usize,
}

enum WalCommand {
    Append {
        data_dir: String,
        line: serde_json::Value,
        ack: tokio::sync::oneshot::Sender<()>,
    },
    Flush(tokio::sync::oneshot::Sender<()>),
}

fn tool_calls_pii_payload(tool_calls: &[serde_json::Value]) -> String {
    let mut buf = String::new();
    for tc in tool_calls {
        if let Some(func) = tc.get("function") {
            if let Some(name) = func.get("name").and_then(|v| v.as_str()) {
                buf.push_str(name);
                buf.push(' ');
            }
            if let Some(args) = func.get("arguments") {
                if let Some(s) = args.as_str() {
                    buf.push_str(s);
                } else if let Ok(s) = serde_json::to_string(args) {
                    buf.push_str(&s);
                }
                buf.push('\n');
            }
        }
    }
    buf
}

fn append_wal_batch(batch: &[(String, serde_json::Value)]) {
    use std::io::Write;
    let mut grouped: BTreeMap<&str, Vec<&serde_json::Value>> = BTreeMap::new();
    for (dir, val) in batch {
        grouped.entry(dir.as_str()).or_default().push(val);
    }
    for (dir, lines) in grouped {
        if dir.trim().is_empty() {
            continue;
        }
        let dir_path = std::path::Path::new(dir);
        if std::fs::create_dir_all(dir_path).is_err() {
            continue;
        }
        let wal_path = dir_path.join(SHARED_CACHE_WAL_FILE);
        let Ok(file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&wal_path)
        else {
            continue;
        };
        let mut writer = std::io::BufWriter::new(file);
        for val in lines {
            if let Ok(line) = serde_json::to_string(val) {
                let _ = writeln!(writer, "{line}");
            }
        }
        let _ = writer.flush();
    }
}

async fn write_compact_snapshot_to_disk(
    storage: &Arc<dyn StorageBackend>,
    data_dir: &str,
    embed_model_id: &str,
    vector_dim: usize,
    truncate_wal: bool,
) -> EdkvmResult<String> {
    let records = storage.snapshot_records().await;
    let lifecycle = storage.lifecycle_stats();
    let saved_at = current_epoch_ms();
    let compact_records: Vec<CompactSnapshotRecord> = records
        .into_iter()
        .map(CompactSnapshotRecord::from)
        .collect();
    let payload = SharedCacheSnapshotPayload {
        version: 2,
        saved_at,
        embed_model_id: embed_model_id.to_string(),
        vector_dim,
        knowledge_epoch: lifecycle.knowledge_epoch,
        model_version: lifecycle.active_model_version,
        records: Vec::new(),
        compact_records,
    };
    let value = serde_json::to_value(payload).map_err(|err| {
        EdkvmError::PersistenceFailure(format!("failed to encode shared cache snapshot: {err}"))
    })?;
    let dir_owned = data_dir.to_string();
    tokio::task::spawn_blocking(move || {
        let store = AtomicJsonCheckpointStore;
        let path = store.save_json(&dir_owned, SHARED_CACHE_SNAPSHOT_FILE, &value)?;
        if truncate_wal {
            let _ = store.truncate_wal(&dir_owned, SHARED_CACHE_WAL_FILE);
        }
        Ok(path)
    })
    .await
    .map_err(|err| {
        EdkvmError::PersistenceFailure(format!("shared cache snapshot task panicked: {err}"))
    })?
}

/// Detailed miss-stage attribution counters for anti-overfitting analysis & production observability.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RejectionBreakdown {
    pub hard_veto_numeric: u64,
    pub hard_veto_polarity: u64,
    pub grey_zone_ce_reject: u64,
    pub crc_risk_reject: u64,
    pub below_similarity_floor: u64,
}

/// Complete outcome returned by `SharedKvGateway::handle_chat_query`.
#[derive(Debug, Clone)]
pub struct SharedGatewayOutcome {
    pub response_text: String,
    pub route: RouteTier,
    pub cache_tier: CacheTier,
    pub namespace: String,
    pub guard_reason: BypassReason,
    pub writeback_skipped: bool,
    pub was_partial_hit: bool,
    pub was_coalesced: bool,
    pub was_decontextualized: bool,
    pub dag_node_count: usize,
    pub dag_cached_nodes: usize,
    pub dag_miss_nodes: usize,
    pub similarity_score: f64,
    pub risk_score: f64,
    pub lambda_t: f64,
    pub prompt_tokens_est: usize,
    pub output_tokens_est: usize,
    pub upstream_prompt_tokens: usize,
    pub upstream_output_tokens: usize,
    pub upstream_cached_tokens: usize,
    pub path_b_anchor_tokens: usize,
    pub tokens_saved_est: usize,
    pub output_tokens_saved_est: usize,
    pub latency_ms: f64,
    pub middleware_overhead_ms: f64,
    pub embed_ms: f64,
    pub rerank_ms: f64,
    pub upstream_ttft_ms: f64,
    pub upstream_total_ms: f64,
    pub tool_calls: Option<Vec<serde_json::Value>>,
    pub finish_reason: Option<String>,
    pub fail_open_triggered: bool,
    pub decision_stage: &'static str,
    pub reranker_triggered: bool,
    pub reranker_score: Option<f64>,
    pub roi_gate_bypassed: bool,
    pub dag_decision: Option<&'static str>,
    pub hit_storage_namespace: Option<String>,
    pub hit_key: Option<String>,
}

fn shared_atomic_namespace(scope: &RequestScope) -> String {
    if scope.system_fingerprint == "default" {
        format!("global::l2_shared{}", scope.protocol_partition_suffix())
    } else {
        format!(
            "global::l2_shared::{}{}",
            scope.system_fingerprint,
            scope.protocol_partition_suffix()
        )
    }
}

fn normalize_dag_fallback_reason(raw: &str) -> &'static str {
    match raw {
        "SYNTHESIS_COHERENCE_OBSTRUCTION" => "synthesis_blocked",
        "NEGATIVE_VOI_NET_GAIN" => "voi_negative",
        "ZERO_ATOMIC_HITS" => "zero_atomic_hits",
        _ => "subquery_miss",
    }
}

/// Live SSE subscription backed by a detached `SemanticSingleflight` or direct live stream task.
pub struct SharedStreamSubscription {
    pub prefill_chunks: Vec<String>,
    pub rx: tokio::sync::broadcast::Receiver<SingleflightEvent>,
    pub route: RouteTier,
    pub cache_tier: CacheTier,
    pub namespace: String,
    pub guard_reason: BypassReason,
    pub decision_stage: &'static str,
    pub writeback_skipped: bool,
    pub was_partial_hit: bool,
    pub was_coalesced: bool,
    pub was_decontextualized: bool,
    pub fail_open_triggered: bool,
    pub reranker_triggered: bool,
    pub reranker_score: Option<f64>,
    pub dag_node_count: usize,
    pub dag_cached_nodes: usize,
    pub dag_miss_nodes: usize,
    pub dag_decision: Option<&'static str>,
    pub risk_score: f64,
    pub lambda_t: f64,
    pub prompt_tokens_est: usize,
    pub middleware_overhead_ms: f64,
    pub embed_ms: f64,
    pub rerank_ms: f64,
    pub include_usage: bool,
    pub singleflight: Arc<SemanticSingleflight>,
}

/// Streaming execution plan returned by `SharedKvGateway::handle_chat_query_stream`.
pub enum SharedStreamPlan {
    /// Already resolved in memory (cache hit or full DAG local assembly) — stream immediately.
    Immediate(SharedGatewayOutcome),
    /// Live upstream SSE stream (direct bypass, budget fail-open, DAG delta, or singleflight leader/follower).
    LiveSingleflight(SharedStreamSubscription),
}

/// Rich offline evaluation Oracle entry supporting finish_reason & tool_calls fault-injection.
#[derive(Debug, Clone)]
pub struct EvalOracleEntry {
    pub answer: String,
    pub finish_reason: Option<String>,
    pub tool_calls: Option<Vec<serde_json::Value>>,
}

/// Comprehensive production observability snapshot returned by `GET /v1/admin/stats`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AdminStatsSnapshot {
    pub backend_mode: String,
    pub redis_sync_enabled: bool,
    pub redis_published_events: u64,
    pub redis_publish_errors: u64,
    pub redis_sync: RedisSyncStats,
    pub total_requests: u64,
    pub l1_private_hits: u64,
    pub l2_global_hits: u64,
    pub full_cache_hit_rate: f64,
    pub dag_partial_hits: u64,
    pub dag_full_assembly_hits: u64,
    pub dag_partial_delta_hits: u64,
    pub dag_composed_hits: u64,
    pub dag_partial_hit_rate: f64,
    pub dag_atomized_entries: u64,
    pub dag_fallback_breakdown: BTreeMap<String, u64>,
    pub decontextualized_promotions: u64,
    pub symbolic_guard_rejections: u64,
    pub rejection_breakdown: RejectionBreakdown,
    pub bypass_reason_breakdown: BTreeMap<String, u64>,
    pub l2_write_rejected_breakdown: BTreeMap<String, u64>,
    pub reranker: RerankerStats,
    pub roi_gate: RoiGateStats,
    pub rerank_bypassed_roi_total: u64,
    pub bypass_requests: u64,
    pub upstream_calls: u64,
    pub fail_open_fallbacks: u64,
    pub total_prompt_tokens_est: u64,
    pub total_output_tokens_est: u64,
    pub upstream_prompt_tokens: u64,
    pub upstream_output_tokens: u64,
    pub path_b_anchor_prompt_tokens: u64,
    pub input_token_savings_ratio: f64,
    pub output_token_savings_ratio: f64,
    pub total_token_savings_ratio: f64,
    pub avg_latency_ms: f64,
    pub singleflight: SingleflightStats,
    pub lifecycle: LifecycleStats,
    pub crc: CrcStatus,
    pub conditional_crc: ConditionalCrcStatus,
    pub rolling_shadow_quality: f64,
    pub shadow_audit_count: u64,
    pub online_shadow_audits_sampled: u64,
    pub shadow_auto_heals_refreshed: u64,
    pub shadow_auto_heals_evicted: u64,
    pub wal_compactions: u64,
    pub wal_ops_pending: u64,
    pub indexed_lsh_namespaces: usize,
    pub indexed_sparse_namespaces: usize,
    pub hybrid_sparse_rescues: u64,
    pub hybrid_rrf_promotions: u64,
    pub zero_embed_exact_hits: u64,
    pub embedder: crate::adapters::embedder::EmbedderStats,
    pub tool_policy_blocked: u64,
    pub tool_hit_counts: BTreeMap<String, u64>,
    pub tool_result_cache_hits: u64,
    pub tool_result_cache_stores: u64,
    pub tool_suffix_synthesis_hits: u64,
    pub agent_context_compactions: u64,
    pub agent_context_tokens_saved: u64,
    pub rate_limiter_rejected: u64,
    pub embedding_breaker: CircuitBreakerSnapshot,
    pub storage_breaker: CircuitBreakerSnapshot,
}

/// Outcome returned by `SharedKvGateway::lookup_tool_result` (`POST /v1/edkvm/tools/lookup`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolResultLookupOutcome {
    pub hit: bool,
    pub tool_name: String,
    pub canonical_arguments: String,
    pub cache_key: String,
    pub namespace: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cached_at_ms: Option<u64>,
    pub policy_blocked: bool,
}

/// Outcome returned by `SharedKvGateway::store_tool_result` (`POST /v1/edkvm/tools/store`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolResultStoreOutcome {
    pub stored: bool,
    pub tool_name: String,
    pub canonical_arguments: String,
    pub cache_key: String,
    pub namespace: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Near-miss candidate preserved for zero-extra-cost Counterfactual Near-Miss Auditing.
#[derive(Debug, Clone)]
struct NearMissCandidate {
    cached_answer: String,
    fused_risk: f64,
    raw_ce_logit: Option<f64>,
    hit_path: HitRoutePath,
}

/// Per-node diagnostic trace emitted by `POST /v1/edkvm/dag-preview` and gateway debug logs.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DagNodeDiagnostic {
    pub id: usize,
    pub raw_clause: String,
    pub cleaned_atom_query: String,
    pub edge_kind: String,
    pub dependency_predecessors: Vec<usize>,
    pub lookup_namespace: String,
    pub top1_sim: f64,
    pub top1_candidate_query: Option<String>,
    pub risk_score: f64,
    pub active_lambda: f64,
    pub reranker_triggered: bool,
    pub reranker_score: Option<f64>,
    pub hit_status: String,
    pub reject_reason: Option<String>,
    pub global_l2_top1_sim: Option<f64>,
    pub global_l2_top1_query: Option<String>,
}

/// Diagnostic payload returned by `POST /v1/edkvm/dag-preview` (backward-compatible with `CausalQueryDag`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DagPreviewDiagnostics {
    #[serde(flatten)]
    pub dag: CausalQueryDag,
    pub effective_namespace: String,
    pub cache_tier: String,
    pub node_diagnostics: Vec<DagNodeDiagnostic>,
    pub dag_decision: String,
    pub dag_fallback_reason: Option<String>,
}

/// Internal result of probing L1/L2 storage for an atomic query.
struct AtomicLookupOutcome {
    hit: Option<(CacheEntryRecord, f64, f64)>, // (record, raw_cosine, fused_risk)
    hit_path: HitRoutePath,
    decision_stage: &'static str,
    reranker_triggered: bool,
    reranker_score: Option<f64>,
    rerank_ms: f64,
    roi_gate_bypassed: bool,
    best_fused_risk: f64,
    active_lambda: f64,
    top1_sim: f64,
    top1_candidate_query: Option<String>,
    near_miss: Option<NearMissCandidate>,
}

/// Upstream Oracle response bundle.
#[derive(Debug, Clone)]
struct UpstreamCallResult {
    answer: String,
    prompt_tokens: usize,
    output_tokens: usize,
    finish_reason: Option<String>,
    tool_calls: Option<Vec<serde_json::Value>>,
    upstream_cached_tokens: usize,
    upstream_ttft_ms: f64,
    upstream_total_ms: f64,
}

/// Optional background DAG atomization task attached to a detached streaming leader.
struct DetachedAtomizeContext {
    dag: CausalQueryDag,
    node_volatile: Vec<bool>,
    assessment: EpistemicAssessment,
    atomic_ns: String,
    expects_json: bool,
    model_version: String,
}

/// Context moved into a detached Singleflight Leader task so cache writeback & counterfactual
/// near-miss auditing complete safely even if the triggering HTTP client disconnects mid-stream.
struct DetachedWritebackContext {
    assessment: EpistemicAssessment,
    shared_atomic_ns: Option<String>,
    effective_query: String,
    embedding: Vec<f32>,
    sparse_weights: BTreeMap<String, f32>,
    fp: SymbolicFingerprint,
    expects_json: bool,
    model_version: String,
    near_miss: Option<NearMissCandidate>,
    write_atomic: bool,
    trajectory_target: Option<(String, String)>,
    suffix_trajectory_target: Option<(String, String)>,
    atomize_dag: Option<DetachedAtomizeContext>,
}

fn is_transient_oracle_error(err: &crate::domain::EdkvmError) -> bool {
    let msg = err.to_string().to_ascii_lowercase();
    let is_4xx_client = msg.contains("http 400")
        || msg.contains("http 401")
        || msg.contains("http 403")
        || msg.contains("http 404")
        || msg.contains("http 422")
        || msg.contains("invalid_request")
        || msg.contains("bad request")
        || msg.contains("unauthorized");
    !is_4xx_client
}

fn resolve_active_model(
    scope: &RequestScope,
    upstream_context: Option<&UpstreamChatContext>,
    config: &EdkvmConfig,
) -> String {
    upstream_context
        .and_then(|c| c.model.as_deref())
        .map(str::trim)
        .filter(|m| !m.is_empty() && *m != "edkvm-manifold-proxy")
        .map(str::to_string)
        .or_else(|| scope.active_model_label().map(str::to_string))
        .unwrap_or_else(|| config.openai_model.clone())
}

fn build_delta_upstream_context(
    outer: Option<&UpstreamChatContext>,
    delta_prompt: &str,
    active_model: &str,
) -> Option<UpstreamChatContext> {
    let ctx = outer?;
    let mut messages: Vec<serde_json::Value> = ctx
        .messages
        .iter()
        .filter(|m| {
            matches!(
                m.get("role").and_then(|r| r.as_str()),
                Some("system" | "developer")
            )
        })
        .cloned()
        .collect();
    messages.push(serde_json::json!({
        "role": "user",
        "content": delta_prompt
    }));
    Some(UpstreamChatContext {
        model: Some(
            ctx.model
                .clone()
                .filter(|m| !m.trim().is_empty())
                .unwrap_or_else(|| active_model.to_string()),
        ),
        messages,
        tools: None,
        tool_choice: None,
        response_format: None,
        temperature: ctx.temperature,
        max_tokens: ctx.max_tokens,
        max_completion_tokens: ctx.max_completion_tokens,
        top_p: ctx.top_p,
        stop: ctx.stop.clone(),
        seed: ctx.seed,
        presence_penalty: ctx.presence_penalty,
        frequency_penalty: ctx.frequency_penalty,
        reasoning_effort: ctx.reasoning_effort.clone(),
        n: None,
        stream_options: ctx.stream_options.clone(),
        user: ctx.user.clone(),
        prompt_cache_key: ctx.prompt_cache_key.clone(),
        parallel_tool_calls: ctx.parallel_tool_calls,
        extra_body: ctx.extra_body.clone(),
    })
}

/// Prefix-safe partial-hit context for tool-enabled Agent turns (P0-4 + P0-5):
/// keeps `system + tools + all prior turns` byte-for-byte identical so upstream native Prefix
/// KV Cache remains warm, and appends compact verified static anchors ONLY to the final user turn.
fn build_prefix_safe_tool_delta_context(
    outer: Option<&UpstreamChatContext>,
    dag: &CausalQueryDag,
    cached_answers: &BTreeMap<usize, String>,
    hit_nodes: &[usize],
) -> Option<UpstreamChatContext> {
    let ctx = outer?;
    if hit_nodes.is_empty() || ctx.messages.is_empty() {
        return None;
    }
    let mut anchor_lines = Vec::new();
    for (idx, &nid) in hit_nodes.iter().enumerate() {
        if let (Some(node), Some(ans)) = (dag.nodes.get(nid), cached_answers.get(&nid)) {
            let trimmed: String = ans.trim().chars().take(280).collect();
            if !trimmed.is_empty() {
                anchor_lines.push(format!(
                    "{}. {} => {}",
                    idx + 1,
                    node.normalized_query,
                    trimmed
                ));
            }
        }
    }
    if anchor_lines.is_empty() {
        return None;
    }
    let mut cloned = ctx.clone();
    if let Some(last_user) = cloned
        .messages
        .iter_mut()
        .rev()
        .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))
    {
        if let Some(orig) = last_user.get("content").and_then(|c| c.as_str()) {
            let suffix = format!(
                "{orig}\n\n[Verified static context anchors (reuse directly if applicable)]:\n{}",
                anchor_lines.join("\n")
            );
            last_user["content"] = serde_json::Value::String(suffix);
            return Some(cloned);
        }
    }
    None
}

/// Normalize a query into a canonical exact-match lookup key.
pub fn canonical_cache_key(text: &str) -> String {
    text.trim()
        .to_ascii_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn alphanumeric_cache_key(text: &str) -> String {
    text.chars()
        .filter(|c| c.is_alphanumeric() || c.is_whitespace())
        .collect::<String>()
        .to_ascii_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn reranker_config_from(cfg: &EdkvmConfig) -> RerankerConfig {
    RerankerConfig {
        base_url: cfg.reranker_base_url.clone(),
        onnx_model_path: cfg.onnx_model_path.clone(),
        onnx_tokenizer_path: cfg.onnx_tokenizer_path.clone(),
        model_name: cfg.reranker_model.clone(),
        grey_low: cfg.reranker_grey_low,
        grey_high: cfg.reranker_grey_high,
        top_k: cfg.reranker_top_k,
        timeout_ms: cfg.reranker_timeout_ms,
        max_length: cfg.reranker_max_length,
        platt_bias: cfg.reranker_platt_bias,
        platt_temp: cfg.reranker_platt_temp,
        bidirectional: cfg.reranker_bidirectional,
        early_exit_contra: cfg.stage2_early_exit_contra,
        early_exit_entail: cfg.stage2_early_exit_entail,
    }
}

fn roi_gate_config_from(cfg: &EdkvmConfig) -> RoiGateConfig {
    RoiGateConfig {
        enabled: cfg.enable_cost_aware_roi_gate,
        input_price_per_1m: cfg.input_price_per_1m,
        output_price_per_1m: cfg.output_price_per_1m,
        rerank_cost_per_1m: cfg.rerank_cost_per_1m,
        safety_multiplier: cfg.roi_safety_multiplier,
        default_output_tokens: cfg.roi_default_output_tokens,
    }
}

fn fusion_weights_from(cfg: &EdkvmConfig) -> RiskFusionWeights {
    RiskFusionWeights::from_config(cfg)
}

struct SharedTelemetryCounters {
    total_requests: AtomicU64,
    l1_private_hits: AtomicU64,
    l2_global_hits: AtomicU64,
    dag_partial_hits: AtomicU64,
    dag_full_assembly_hits: AtomicU64,
    dag_partial_delta_hits: AtomicU64,
    dag_atomized_entries: AtomicU64,
    dag_fallback_counts: DashMap<String, u64>,
    decontextualized_promotions: AtomicU64,
    symbolic_guard_rejections: AtomicU64,
    hard_veto_numeric: AtomicU64,
    hard_veto_polarity: AtomicU64,
    grey_zone_ce_reject: AtomicU64,
    crc_risk_reject: AtomicU64,
    below_similarity_floor: AtomicU64,
    bypass_requests: AtomicU64,
    upstream_calls: AtomicU64,
    fail_open_fallbacks: AtomicU64,
    total_prompt_tokens_est: AtomicU64,
    total_output_tokens_est: AtomicU64,
    upstream_prompt_tokens: AtomicU64,
    upstream_output_tokens: AtomicU64,
    path_b_anchor_prompt_tokens: AtomicU64,
    total_latency_us: AtomicU64,
    shadow_audit_count: AtomicU64,
    shadow_quality_sum_bp: AtomicU64, // basis points (0..10000 per audit)
    online_shadow_audits_sampled: AtomicU64,
    shadow_auto_heals_refreshed: AtomicU64,
    shadow_auto_heals_evicted: AtomicU64,
    zero_embed_exact_hits: AtomicU64,
    tool_policy_blocked: AtomicU64,
    tool_hit_counts: DashMap<String, u64>,
    tool_result_cache_hits: AtomicU64,
    tool_result_cache_stores: AtomicU64,
    tool_suffix_synthesis_hits: AtomicU64,
    agent_context_compactions: AtomicU64,
    agent_context_tokens_saved: AtomicU64,
    bypass_reason_counts: DashMap<BypassReason, u64>,
    l2_write_rejected_counts: DashMap<L2WriteRejectionReason, u64>,
}

impl Default for SharedTelemetryCounters {
    fn default() -> Self {
        Self {
            total_requests: AtomicU64::new(0),
            l1_private_hits: AtomicU64::new(0),
            l2_global_hits: AtomicU64::new(0),
            dag_partial_hits: AtomicU64::new(0),
            dag_full_assembly_hits: AtomicU64::new(0),
            dag_partial_delta_hits: AtomicU64::new(0),
            dag_atomized_entries: AtomicU64::new(0),
            dag_fallback_counts: DashMap::new(),
            decontextualized_promotions: AtomicU64::new(0),
            symbolic_guard_rejections: AtomicU64::new(0),
            hard_veto_numeric: AtomicU64::new(0),
            hard_veto_polarity: AtomicU64::new(0),
            grey_zone_ce_reject: AtomicU64::new(0),
            crc_risk_reject: AtomicU64::new(0),
            below_similarity_floor: AtomicU64::new(0),
            bypass_requests: AtomicU64::new(0),
            upstream_calls: AtomicU64::new(0),
            fail_open_fallbacks: AtomicU64::new(0),
            total_prompt_tokens_est: AtomicU64::new(0),
            total_output_tokens_est: AtomicU64::new(0),
            upstream_prompt_tokens: AtomicU64::new(0),
            upstream_output_tokens: AtomicU64::new(0),
            path_b_anchor_prompt_tokens: AtomicU64::new(0),
            total_latency_us: AtomicU64::new(0),
            shadow_audit_count: AtomicU64::new(0),
            shadow_quality_sum_bp: AtomicU64::new(0),
            online_shadow_audits_sampled: AtomicU64::new(0),
            shadow_auto_heals_refreshed: AtomicU64::new(0),
            shadow_auto_heals_evicted: AtomicU64::new(0),
            zero_embed_exact_hits: AtomicU64::new(0),
            tool_policy_blocked: AtomicU64::new(0),
            tool_hit_counts: DashMap::new(),
            tool_result_cache_hits: AtomicU64::new(0),
            tool_result_cache_stores: AtomicU64::new(0),
            tool_suffix_synthesis_hits: AtomicU64::new(0),
            agent_context_compactions: AtomicU64::new(0),
            agent_context_tokens_saved: AtomicU64::new(0),
            bypass_reason_counts: DashMap::new(),
            l2_write_rejected_counts: DashMap::new(),
        }
    }
}

/// Enterprise Production Shared KV Gateway.
pub struct SharedKvGateway {
    storage: Arc<dyn StorageBackend>,
    redis_bus: Arc<RedisSyncBus>,
    embedder: Arc<CompositeDenseEmbedder>,
    reranker: Arc<GreyZoneReranker>,
    singleflight: Arc<SemanticSingleflight>,
    oracle: Arc<dyn OraclePort>,
    slm: Arc<dyn SlmRendererPort>,
    pub auth: ApiKeyAuthenticator,
    pub rate_limiter: TokenBucketLimiter,
    embedding_breaker: CircuitBreaker,
    storage_breaker: CircuitBreaker,
    crc: RwLock<ConformalRiskController>,
    conditional_crc: RwLock<ConditionalHitCrcController>,
    roi_gate: CostAwareRoiGate,
    roi_gate_enabled: AtomicBool,
    last_reranker_cfg: RwLock<RerankerConfig>,
    counters: SharedTelemetryCounters,
    /// Optional deterministic Ground-Truth Oracle map for reproducible `--mode offline-real-data`
    /// evaluation over real public datasets (still executes full HTTP, real BGE embeddings,
    /// real ONNX Cross-Encoder, DAG, Singleflight, and storage!).
    eval_oracle_map: DashMap<String, EvalOracleEntry>,
    /// Optional simulated upstream latency (ms) used to verify concurrent Singleflight coalescing.
    eval_oracle_delay_ms: AtomicU64,
    /// Phase 6 zero-lexicon 12KB binary latent linear probes (`w_volatile`, `w_pii`, `w_refusal`).
    probes: Arc<LatentProbes>,
    /// Phase 6 empirical shadow-audit drift half-life tracker (zero temporal lexicons).
    drift_tracker: OnlineDriftHalfLifeTracker,
    /// Snapshot & WAL persistence settings (shared with async batched WAL worker).
    persistence_cfg: Arc<RwLock<WalPersistenceConfig>>,
    /// Dedicated background WAL batch writer + auto-compactor channel (lazily spawned on Tokio).
    wal_worker: std::sync::Mutex<Option<tokio::sync::mpsc::UnboundedSender<WalCommand>>>,
    wal_ops_pending: Arc<AtomicU64>,
    wal_ops_since_compaction: Arc<AtomicU64>,
    wal_compactions: Arc<AtomicU64>,
    compaction_in_flight: Arc<AtomicBool>,
    /// Bounded concurrency limiter & stride sequence for online shadow audit sampling on cache hits.
    shadow_audit_permits: Arc<tokio::sync::Semaphore>,
    shadow_audit_seq: AtomicU64,
}

impl SharedKvGateway {
    /// Construct the production `SharedKvGateway` from `EdkvmConfig` and ports.
    pub fn new(
        config: &EdkvmConfig,
        oracle: Arc<dyn OraclePort>,
        slm: Arc<dyn SlmRendererPort>,
    ) -> Self {
        let hot_l1 = Arc::new(InMemoryL2StorageBackend::with_embed_config(
            config.l2_capacity,
            config.openai_model.clone(),
            config.effective_embed_model_id(),
            config.embed_vector_dim,
            config.hnsw_storage_fp16,
        ));
        let storage: Arc<dyn StorageBackend> = if config.postgres_url.trim().is_empty() {
            hot_l1
        } else {
            Arc::new(PostgresPgVectorBackend::new(
                hot_l1,
                config.postgres_url.clone(),
            ))
        };
        let redis_bus = Arc::new(RedisSyncBus::new(
            config.redis_url.clone(),
            "edkvm:events:stream",
        ));
        let crc = ConformalRiskController::new(
            config.alpha,
            config.lambda_max,
            config.crc_step_size,
            config.surg_ratio,
            512,
        );
        let conditional_crc = ConditionalHitCrcController::new(
            config.crc_alpha_hit,
            config.crc_risk_threshold,
            config.crc_fast_risk_threshold,
        );
        Self {
            storage,
            redis_bus,
            embedder: Arc::new(CompositeDenseEmbedder::new()),
            reranker: Arc::new(GreyZoneReranker::new()),
            singleflight: Arc::new(SemanticSingleflight::new()),
            oracle,
            slm,
            auth: ApiKeyAuthenticator::from_env(),
            rate_limiter: TokenBucketLimiter::new(config.rate_limit_rps),
            embedding_breaker: CircuitBreaker::new(5, Duration::from_secs(20)),
            storage_breaker: CircuitBreaker::new(5, Duration::from_secs(20)),
            crc: RwLock::new(crc),
            conditional_crc: RwLock::new(conditional_crc),
            roi_gate: CostAwareRoiGate::new(),
            roi_gate_enabled: AtomicBool::new(config.enable_cost_aware_roi_gate),
            last_reranker_cfg: RwLock::new(reranker_config_from(config)),
            counters: SharedTelemetryCounters::default(),
            eval_oracle_map: DashMap::new(),
            eval_oracle_delay_ms: AtomicU64::new(0),
            probes: Arc::new(LatentProbes::load_default(&config.latent_probes_path)),
            drift_tracker: OnlineDriftHalfLifeTracker::new(),
            persistence_cfg: Arc::new(RwLock::new(WalPersistenceConfig {
                enable_wal: config.enable_wal,
                data_dir: config.data_dir.clone(),
                embed_model_id: config.effective_embed_model_id(),
                vector_dim: config.embed_vector_dim,
                compact_ops: config.wal_compact_ops,
            })),
            wal_worker: std::sync::Mutex::new(None),
            wal_ops_pending: Arc::new(AtomicU64::new(0)),
            wal_ops_since_compaction: Arc::new(AtomicU64::new(0)),
            wal_compactions: Arc::new(AtomicU64::new(0)),
            compaction_in_flight: Arc::new(AtomicBool::new(false)),
            shadow_audit_permits: Arc::new(tokio::sync::Semaphore::new(4)),
            shadow_audit_seq: AtomicU64::new(0),
        }
    }

    /// Spawn the background Redis Streams consumer + Epoch Lease heartbeat task (no-op in standalone mode).
    pub fn spawn_cluster_sync_loop(&self, interval: Duration) -> Option<JoinHandle<()>> {
        self.redis_bus
            .spawn_background_sync(Arc::clone(&self.storage), interval)
    }

    /// Execute one deterministic Redis Streams + Epoch Lease reconciliation pass (used by heartbeat & tests).
    pub async fn reconcile_cluster_sync(&self) -> ReconciliationOutcome {
        self.redis_bus.reconcile_once(&self.storage).await
    }

    /// Register Ground-Truth Oracle answers for real-dataset offline evaluation.
    pub fn register_eval_oracle(
        &self,
        entries: Vec<(String, String)>,
        delay_ms: Option<u64>,
    ) -> usize {
        let rich = entries
            .into_iter()
            .map(|(q, answer)| {
                (
                    q,
                    EvalOracleEntry {
                        answer,
                        finish_reason: Some("stop".to_string()),
                        tool_calls: None,
                    },
                )
            })
            .collect();
        self.register_eval_oracle_entries(rich, delay_ms)
    }

    /// Register rich Ground-Truth Oracle entries with explicit `finish_reason` and `tool_calls`.
    pub fn register_eval_oracle_entries(
        &self,
        entries: Vec<(String, EvalOracleEntry)>,
        delay_ms: Option<u64>,
    ) -> usize {
        for (q, entry) in entries {
            let key = canonical_cache_key(&q);
            if !key.is_empty() {
                self.eval_oracle_map.insert(key, entry.clone());
            }
            let alt_key = alphanumeric_cache_key(&q);
            if !alt_key.is_empty() {
                self.eval_oracle_map.insert(alt_key, entry);
            }
        }
        if let Some(d) = delay_ms {
            self.eval_oracle_delay_ms
                .store(d.min(5000), Ordering::Relaxed);
        }
        self.eval_oracle_map.len()
    }

    /// Clear registered eval oracle entries.
    pub fn clear_eval_oracle(&self) {
        self.eval_oracle_map.clear();
        self.eval_oracle_delay_ms.store(0, Ordering::Relaxed);
    }

    /// Update rate limiter RPS, embed scope, reranker config, ROI gate, and Conditional-on-Hit CRC dynamically.
    pub fn sync_config(&self, config: &EdkvmConfig) {
        self.rate_limiter.set_rate(config.rate_limit_rps);
        self.storage.set_embed_scope(
            &config.effective_embed_model_id(),
            config.embed_vector_dim,
            config.hnsw_storage_fp16,
        );
        self.roi_gate_enabled
            .store(config.enable_cost_aware_roi_gate, Ordering::Relaxed);
        if let Ok(mut crc) = self.crc.write() {
            crc.alpha = config.alpha;
            crc.lambda_max = config.lambda_max;
            crc.surg_ratio = config.surg_ratio;
            crc.step_size = config.crc_step_size;
        }
        if let Ok(mut ccrc) = self.conditional_crc.write() {
            ccrc.sync_thresholds(
                config.crc_alpha_hit,
                config.crc_risk_threshold,
                config.crc_fast_risk_threshold,
            );
        }
        if let Ok(mut rc) = self.last_reranker_cfg.write() {
            *rc = reranker_config_from(config);
        }
        if let Ok(mut pc) = self.persistence_cfg.write() {
            pc.enable_wal = config.enable_wal;
            pc.data_dir = config.data_dir.clone();
            pc.embed_model_id = config.effective_embed_model_id();
            pc.vector_dim = config.embed_vector_dim;
            pc.compact_ops = config.wal_compact_ops;
        }
    }

    fn wal_target(&self) -> Option<String> {
        let guard = self.persistence_cfg.read().ok()?;
        (guard.enable_wal && !guard.data_dir.trim().is_empty()).then(|| guard.data_dir.clone())
    }

    fn ensure_wal_sender(&self) -> Option<tokio::sync::mpsc::UnboundedSender<WalCommand>> {
        let mut slot = self.wal_worker.lock().ok()?;
        if let Some(ref tx) = *slot {
            if !tx.is_closed() {
                return Some(tx.clone());
            }
        }
        if tokio::runtime::Handle::try_current().is_err() {
            return None;
        }
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<WalCommand>();
        let storage = Arc::clone(&self.storage);
        let persistence_cfg = Arc::clone(&self.persistence_cfg);
        let wal_ops_pending = Arc::clone(&self.wal_ops_pending);
        let wal_ops_since_compaction = Arc::clone(&self.wal_ops_since_compaction);
        let wal_compactions = Arc::clone(&self.wal_compactions);
        let compaction_in_flight = Arc::clone(&self.compaction_in_flight);

        tokio::spawn(async move {
            while let Some(first) = rx.recv().await {
                let mut batch: Vec<(String, serde_json::Value)> = Vec::new();
                let mut acks: Vec<tokio::sync::oneshot::Sender<()>> = Vec::new();
                let mut flushers: Vec<tokio::sync::oneshot::Sender<()>> = Vec::new();
                match first {
                    WalCommand::Append {
                        data_dir,
                        line,
                        ack,
                    } => {
                        batch.push((data_dir, line));
                        acks.push(ack);
                    }
                    WalCommand::Flush(done) => flushers.push(done),
                }
                while batch.len() < 128 {
                    match rx.try_recv() {
                        Ok(WalCommand::Append {
                            data_dir,
                            line,
                            ack,
                        }) => {
                            batch.push((data_dir, line));
                            acks.push(ack);
                        }
                        Ok(WalCommand::Flush(done)) => flushers.push(done),
                        Err(_) => break,
                    }
                }
                if !batch.is_empty() {
                    let count = batch.len() as u64;
                    let _ = tokio::task::spawn_blocking(move || {
                        append_wal_batch(&batch);
                    })
                    .await;
                    let _ =
                        wal_ops_pending.try_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                            Some(cur.saturating_sub(count))
                        });
                    for ack in acks {
                        let _ = ack.send(());
                    }
                    let ops_now =
                        wal_ops_since_compaction.fetch_add(count, Ordering::Relaxed) + count;
                    let cfg_opt = persistence_cfg.read().ok().map(|g| g.clone());
                    if let Some(cfg) = cfg_opt {
                        let threshold = cfg.compact_ops.max(16) as u64;
                        if cfg.enable_wal
                            && !cfg.data_dir.trim().is_empty()
                            && ops_now >= threshold
                            && compaction_in_flight
                                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                                .is_ok()
                        {
                            let res = write_compact_snapshot_to_disk(
                                &storage,
                                &cfg.data_dir,
                                &cfg.embed_model_id,
                                cfg.vector_dim,
                                true,
                            )
                            .await;
                            if res.is_ok() {
                                wal_ops_since_compaction.store(0, Ordering::Relaxed);
                                wal_compactions.fetch_add(1, Ordering::Relaxed);
                            }
                            compaction_in_flight.store(false, Ordering::Release);
                        }
                    }
                }
                for done in flushers {
                    let _ = done.send(());
                }
            }
        });

        *slot = Some(tx.clone());
        Some(tx)
    }

    /// Wait until all queued async WAL appends and any triggered auto-compaction have committed.
    pub async fn flush_wal(&self) {
        let tx_opt = self
            .wal_worker
            .lock()
            .ok()
            .and_then(|g| g.clone())
            .filter(|tx| !tx.is_closed());
        if let Some(tx) = tx_opt {
            let (done_tx, done_rx) = tokio::sync::oneshot::channel();
            if tx.send(WalCommand::Flush(done_tx)).is_ok() {
                let _ = done_rx.await;
            }
        }
    }

    async fn append_wal_record_if_enabled(&self, op: SharedCacheWalOp) {
        let Some(data_dir) = self.wal_target() else {
            return;
        };
        let Ok(val) = serde_json::to_value(&op) else {
            return;
        };
        if let Some(tx) = self.ensure_wal_sender() {
            let (ack_tx, ack_rx) = tokio::sync::oneshot::channel();
            self.wal_ops_pending.fetch_add(1, Ordering::Relaxed);
            if tx
                .send(WalCommand::Append {
                    data_dir: data_dir.clone(),
                    line: val.clone(),
                    ack: ack_tx,
                })
                .is_ok()
            {
                let _ = ack_rx.await;
                return;
            }
            let _ = self
                .wal_ops_pending
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                    Some(cur.saturating_sub(1))
                });
        }
        let _ = tokio::task::spawn_blocking(move || {
            let store = AtomicJsonCheckpointStore;
            let _ = store.append_wal_line(&data_dir, SHARED_CACHE_WAL_FILE, &val);
        })
        .await;
    }

    /// Persist all L1/L2 cached records (answers, FP16 embeddings, sparse tokens, tool_calls, trajectories)
    /// atomically to `shared_cache_snapshot.json` (compact v2 format) and truncate `shared_cache.wal.jsonl`.
    pub async fn save_snapshot(&self, config: &EdkvmConfig) -> EdkvmResult<String> {
        let data_dir = config.data_dir.trim().to_string();
        if data_dir.is_empty() {
            return Err(EdkvmError::InvalidInput(
                "data_dir must be non-empty to save shared cache snapshot".into(),
            ));
        }
        self.flush_wal().await;
        let path = write_compact_snapshot_to_disk(
            &self.storage,
            &data_dir,
            &config.effective_embed_model_id(),
            config.embed_vector_dim,
            config.enable_wal,
        )
        .await?;
        self.wal_ops_since_compaction.store(0, Ordering::Relaxed);
        Ok(path)
    }

    /// Synchronously restore `shared_cache_snapshot.json` (v1 or compact v2) and replay incremental WAL entries on boot.
    pub fn load_snapshot_sync(&self, config: &EdkvmConfig) -> EdkvmResult<usize> {
        let data_dir = config.data_dir.trim();
        if data_dir.is_empty() {
            return Ok(0);
        }
        let store = AtomicJsonCheckpointStore;
        let active_embed_id = config.effective_embed_model_id();
        let active_dim = config.embed_vector_dim;
        let mut base_saved_at = 0_u64;
        let mut restored = 0_usize;

        if let Some(raw) = store.load_json(data_dir, SHARED_CACHE_SNAPSHOT_FILE)? {
            if let Ok(payload) = serde_json::from_value::<SharedCacheSnapshotPayload>(raw) {
                let embed_compatible = (payload.embed_model_id.is_empty()
                    || payload.embed_model_id == active_embed_id)
                    && (payload.vector_dim == 0
                        || active_dim == 0
                        || payload.vector_dim == active_dim);
                if (payload.version == 1 || payload.version == 2) && embed_compatible {
                    base_saved_at = payload.saved_at;
                    let mv = (!payload.model_version.trim().is_empty())
                        .then(|| payload.model_version.clone());
                    if payload.knowledge_epoch > self.storage.lifecycle_stats().knowledge_epoch {
                        let _ = self
                            .storage
                            .sync_remote_epoch_sync(payload.knowledge_epoch, mv);
                    }
                    restored += self.storage.restore_records_sync(payload.into_records());
                }
            }
        }

        let (wal_lines, _) = store.read_wal_lines(data_dir, SHARED_CACHE_WAL_FILE)?;
        let mut wal_replayed = 0_u64;
        for line in wal_lines {
            let Ok(op) = serde_json::from_value::<SharedCacheWalOp>(line) else {
                continue;
            };
            match op {
                SharedCacheWalOp::Put { saved_at, record } => {
                    if saved_at >= base_saved_at {
                        restored += self.storage.restore_records_sync(vec![*record]);
                        wal_replayed += 1;
                    }
                }
                SharedCacheWalOp::InvalidateEpoch {
                    saved_at,
                    new_epoch,
                    model_version,
                } => {
                    if saved_at >= base_saved_at {
                        let _ = self
                            .storage
                            .sync_remote_epoch_sync(new_epoch, model_version);
                        wal_replayed += 1;
                    }
                }
                SharedCacheWalOp::InvalidateNamespace {
                    saved_at,
                    namespace,
                } => {
                    if saved_at >= base_saved_at {
                        let removed = self.storage.invalidate_namespace_sync(&namespace);
                        restored = restored.saturating_sub(removed);
                        wal_replayed += 1;
                    }
                }
                SharedCacheWalOp::InvalidateKey {
                    saved_at,
                    namespace,
                    key,
                } => {
                    if saved_at >= base_saved_at {
                        if self.storage.invalidate_key_sync(&namespace, &key) {
                            restored = restored.saturating_sub(1);
                        }
                        wal_replayed += 1;
                    }
                }
                SharedCacheWalOp::Reset { saved_at } => {
                    if saved_at >= base_saved_at {
                        self.storage.clear_sync();
                        restored = 0;
                        wal_replayed += 1;
                    }
                }
            }
        }
        self.wal_ops_since_compaction
            .store(wal_replayed, Ordering::Relaxed);
        Ok(restored)
    }

    /// Asynchronously reload `shared_cache_snapshot.json` (v1 or compact v2) and incremental WAL entries.
    pub async fn load_snapshot(&self, config: &EdkvmConfig) -> EdkvmResult<usize> {
        let cfg = config.clone();
        let data_dir = cfg.data_dir.trim().to_string();
        if data_dir.is_empty() {
            return Ok(0);
        }
        self.flush_wal().await;
        let active_embed_id = cfg.effective_embed_model_id();
        let active_dim = cfg.embed_vector_dim;

        let (snap_opt, wal_lines) = tokio::task::spawn_blocking(move || {
            let store = AtomicJsonCheckpointStore;
            let snap = store.load_json(&data_dir, SHARED_CACHE_SNAPSHOT_FILE)?;
            let (wal, _) = store.read_wal_lines(&data_dir, SHARED_CACHE_WAL_FILE)?;
            Ok::<_, EdkvmError>((snap, wal))
        })
        .await
        .map_err(|err| {
            EdkvmError::PersistenceFailure(format!("shared cache load task panicked: {err}"))
        })??;

        let mut base_saved_at = 0_u64;
        let mut restored = 0_usize;

        if let Some(raw) = snap_opt {
            if let Ok(payload) = serde_json::from_value::<SharedCacheSnapshotPayload>(raw) {
                let embed_compatible = (payload.embed_model_id.is_empty()
                    || payload.embed_model_id == active_embed_id)
                    && (payload.vector_dim == 0
                        || active_dim == 0
                        || payload.vector_dim == active_dim);
                if (payload.version == 1 || payload.version == 2) && embed_compatible {
                    base_saved_at = payload.saved_at;
                    let mv = (!payload.model_version.trim().is_empty())
                        .then(|| payload.model_version.clone());
                    if payload.knowledge_epoch > self.storage.lifecycle_stats().knowledge_epoch {
                        let _ = self
                            .storage
                            .sync_remote_epoch(payload.knowledge_epoch, mv)
                            .await;
                    }
                    restored += self.storage.restore_records(payload.into_records()).await;
                }
            }
        }

        let mut wal_replayed = 0_u64;
        for line in wal_lines {
            let Ok(op) = serde_json::from_value::<SharedCacheWalOp>(line) else {
                continue;
            };
            match op {
                SharedCacheWalOp::Put { saved_at, record } => {
                    if saved_at >= base_saved_at {
                        restored += self.storage.restore_records(vec![*record]).await;
                        wal_replayed += 1;
                    }
                }
                SharedCacheWalOp::InvalidateEpoch {
                    saved_at,
                    new_epoch,
                    model_version,
                } => {
                    if saved_at >= base_saved_at {
                        let _ = self
                            .storage
                            .sync_remote_epoch(new_epoch, model_version)
                            .await;
                        wal_replayed += 1;
                    }
                }
                SharedCacheWalOp::InvalidateNamespace {
                    saved_at,
                    namespace,
                } => {
                    if saved_at >= base_saved_at {
                        let removed = self.storage.invalidate_namespace(&namespace).await;
                        restored = restored.saturating_sub(removed);
                        wal_replayed += 1;
                    }
                }
                SharedCacheWalOp::InvalidateKey {
                    saved_at,
                    namespace,
                    key,
                } => {
                    if saved_at >= base_saved_at {
                        if self.storage.invalidate_key(&namespace, &key).await {
                            restored = restored.saturating_sub(1);
                        }
                        wal_replayed += 1;
                    }
                }
                SharedCacheWalOp::Reset { saved_at } => {
                    if saved_at >= base_saved_at {
                        self.storage.clear().await;
                        restored = 0;
                        wal_replayed += 1;
                    }
                }
            }
        }
        self.wal_ops_since_compaction
            .store(wal_replayed, Ordering::Relaxed);
        Ok(restored)
    }

    fn paired_mirror_namespace(namespace: &str) -> Option<String> {
        if let Some(rest) = namespace.strip_prefix("l2_global::shared") {
            Some(format!("global::l2_shared{rest}"))
        } else {
            namespace
                .strip_prefix("global::l2_shared")
                .map(|rest| format!("l2_global::shared{rest}"))
        }
    }

    /// Surgical O(K) namespace eviction without bumping the global knowledge epoch.
    pub async fn invalidate_namespace(&self, namespace: &str) -> usize {
        let ns = namespace.trim();
        if ns.is_empty() {
            return 0;
        }
        let mut removed = self.storage.invalidate_namespace(ns).await;
        self.append_wal_record_if_enabled(SharedCacheWalOp::InvalidateNamespace {
            saved_at: current_epoch_ms(),
            namespace: ns.to_string(),
        })
        .await;
        if let Some(mirror_ns) = Self::paired_mirror_namespace(ns) {
            removed += self.storage.invalidate_namespace(&mirror_ns).await;
            self.append_wal_record_if_enabled(SharedCacheWalOp::InvalidateNamespace {
                saved_at: current_epoch_ms(),
                namespace: mirror_ns,
            })
            .await;
        }
        self.flush_wal().await;
        self.redis_bus
            .publish(&ClusterSyncEvent::InvalidateEpoch {
                new_epoch: self.storage.lifecycle_stats().knowledge_epoch,
                model_version: None,
                namespace: Some(ns.to_string()),
            })
            .await;
        removed
    }

    /// Surgical O(1) single-key eviction within `namespace` (canonicalizes raw query keys unless `traj::`).
    pub async fn invalidate_key(&self, namespace: &str, raw_key: &str) -> bool {
        let ns = namespace.trim();
        let trimmed = raw_key.trim();
        if ns.is_empty() || trimmed.is_empty() {
            return false;
        }
        let mirror_opt = Self::paired_mirror_namespace(ns);
        let resolved_key = if trimmed.starts_with("traj::") {
            trimmed.to_string()
        } else {
            let exact_removed = self.storage.invalidate_key(ns, trimmed).await;
            let mirror_exact = if let Some(ref mns) = mirror_opt {
                self.storage.invalidate_key(mns, trimmed).await
            } else {
                false
            };
            if exact_removed || mirror_exact {
                self.append_wal_record_if_enabled(SharedCacheWalOp::InvalidateKey {
                    saved_at: current_epoch_ms(),
                    namespace: ns.to_string(),
                    key: trimmed.to_string(),
                })
                .await;
                if let Some(mns) = mirror_opt {
                    self.append_wal_record_if_enabled(SharedCacheWalOp::InvalidateKey {
                        saved_at: current_epoch_ms(),
                        namespace: mns,
                        key: trimmed.to_string(),
                    })
                    .await;
                }
                self.flush_wal().await;
                return true;
            }
            canonical_cache_key(trimmed)
        };
        if resolved_key.is_empty() {
            return false;
        }
        let removed_primary = self.storage.invalidate_key(ns, &resolved_key).await;
        self.append_wal_record_if_enabled(SharedCacheWalOp::InvalidateKey {
            saved_at: current_epoch_ms(),
            namespace: ns.to_string(),
            key: resolved_key.clone(),
        })
        .await;
        let removed_mirror = if let Some(mns) = mirror_opt {
            let r = self.storage.invalidate_key(&mns, &resolved_key).await;
            self.append_wal_record_if_enabled(SharedCacheWalOp::InvalidateKey {
                saved_at: current_epoch_ms(),
                namespace: mns,
                key: resolved_key,
            })
            .await;
            r
        } else {
            false
        };
        self.flush_wal().await;
        removed_primary || removed_mirror
    }

    /// Atomically refresh a cached entry in-place across its primary namespace and any paired
    /// L2/atomic mirror namespace, persist the updated record to WAL, and notify cluster peers.
    #[allow(clippy::too_many_arguments)]
    async fn refresh_cached_entry_with_mirror(
        &self,
        namespace: &str,
        key: &str,
        new_answer: String,
        new_tool_calls: Option<Vec<serde_json::Value>>,
        new_finish_reason: Option<String>,
        new_output_tokens: usize,
    ) -> bool {
        let now_ms = current_epoch_ms();
        let mut refreshed_any = false;
        let mirror_opt = Self::paired_mirror_namespace(namespace);
        if let Some(updated) = self
            .storage
            .refresh_entry(
                namespace,
                key,
                new_answer.clone(),
                new_tool_calls.clone(),
                new_finish_reason.clone(),
                new_output_tokens,
                now_ms,
            )
            .await
        {
            refreshed_any = true;
            if updated.tier == CacheTier::L2GlobalShared {
                self.redis_bus
                    .publish(&ClusterSyncEvent::Upsert {
                        key: updated.key.clone(),
                        namespace: updated.namespace.clone(),
                        knowledge_epoch: updated.knowledge_epoch,
                    })
                    .await;
            }
            self.append_wal_record_if_enabled(SharedCacheWalOp::Put {
                saved_at: now_ms,
                record: Box::new(updated),
            })
            .await;
        }
        if let Some(mirror_ns) = mirror_opt {
            if let Some(updated_mirror) = self
                .storage
                .refresh_entry(
                    &mirror_ns,
                    key,
                    new_answer,
                    new_tool_calls,
                    new_finish_reason,
                    new_output_tokens,
                    now_ms,
                )
                .await
            {
                refreshed_any = true;
                self.append_wal_record_if_enabled(SharedCacheWalOp::Put {
                    saved_at: now_ms,
                    record: Box::new(updated_mirror),
                })
                .await;
            }
        }
        if refreshed_any {
            self.flush_wal().await;
        }
        refreshed_any
    }

    /// One-click O(1) knowledge-epoch invalidation backed by Redis atomic Epoch Lease + Redis Streams.
    pub async fn invalidate_epoch(&self, new_model_version: Option<String>) -> u64 {
        let local_epoch = self
            .storage
            .invalidate_epoch(new_model_version.clone())
            .await;
        let effective_epoch = if let Some(remote_ep) = self.redis_bus.bump_remote_epoch(None).await
        {
            if remote_ep > local_epoch {
                self.storage
                    .sync_remote_epoch(remote_ep, new_model_version.clone())
                    .await;
                remote_ep
            } else {
                local_epoch
            }
        } else {
            local_epoch
        };

        self.append_wal_record_if_enabled(SharedCacheWalOp::InvalidateEpoch {
            saved_at: current_epoch_ms(),
            new_epoch: effective_epoch,
            model_version: new_model_version.clone(),
        })
        .await;
        self.flush_wal().await;

        self.redis_bus
            .publish(&ClusterSyncEvent::InvalidateEpoch {
                new_epoch: effective_epoch,
                model_version: new_model_version,
                namespace: None,
            })
            .await;
        effective_epoch
    }

    /// Reset cache storage and telemetry counters cleanly.
    pub async fn reset(&self) {
        self.storage.clear().await;
        self.singleflight.reset_stats();
        self.embedder.reset_stats();
        self.embedder.clear_cache();
        self.reranker.reset_stats();
        self.roi_gate.reset();
        self.redis_bus.reset_stats();
        if let Ok(mut crc) = self.crc.write() {
            *crc = ConformalRiskController::new(
                crc.alpha,
                crc.lambda_max,
                crc.step_size,
                crc.surg_ratio,
                512,
            );
        }
        if let Ok(mut ccrc) = self.conditional_crc.write() {
            ccrc.reset_audit_state();
        }
        self.counters.total_requests.store(0, Ordering::Relaxed);
        self.counters.l1_private_hits.store(0, Ordering::Relaxed);
        self.counters.l2_global_hits.store(0, Ordering::Relaxed);
        self.counters.dag_partial_hits.store(0, Ordering::Relaxed);
        self.counters
            .dag_full_assembly_hits
            .store(0, Ordering::Relaxed);
        self.counters
            .dag_partial_delta_hits
            .store(0, Ordering::Relaxed);
        self.counters
            .dag_atomized_entries
            .store(0, Ordering::Relaxed);
        self.counters.dag_fallback_counts.clear();
        self.counters
            .decontextualized_promotions
            .store(0, Ordering::Relaxed);
        self.counters
            .symbolic_guard_rejections
            .store(0, Ordering::Relaxed);
        self.counters.hard_veto_numeric.store(0, Ordering::Relaxed);
        self.counters.hard_veto_polarity.store(0, Ordering::Relaxed);
        self.counters
            .grey_zone_ce_reject
            .store(0, Ordering::Relaxed);
        self.counters.crc_risk_reject.store(0, Ordering::Relaxed);
        self.counters
            .below_similarity_floor
            .store(0, Ordering::Relaxed);
        self.counters.bypass_requests.store(0, Ordering::Relaxed);
        self.counters.upstream_calls.store(0, Ordering::Relaxed);
        self.counters
            .fail_open_fallbacks
            .store(0, Ordering::Relaxed);
        self.counters
            .total_prompt_tokens_est
            .store(0, Ordering::Relaxed);
        self.counters
            .total_output_tokens_est
            .store(0, Ordering::Relaxed);
        self.counters
            .upstream_prompt_tokens
            .store(0, Ordering::Relaxed);
        self.counters
            .upstream_output_tokens
            .store(0, Ordering::Relaxed);
        self.counters
            .path_b_anchor_prompt_tokens
            .store(0, Ordering::Relaxed);
        self.counters.total_latency_us.store(0, Ordering::Relaxed);
        self.counters.shadow_audit_count.store(0, Ordering::Relaxed);
        self.counters
            .shadow_quality_sum_bp
            .store(0, Ordering::Relaxed);
        self.counters
            .online_shadow_audits_sampled
            .store(0, Ordering::Relaxed);
        self.counters
            .shadow_auto_heals_refreshed
            .store(0, Ordering::Relaxed);
        self.counters
            .shadow_auto_heals_evicted
            .store(0, Ordering::Relaxed);
        self.counters
            .zero_embed_exact_hits
            .store(0, Ordering::Relaxed);
        self.counters
            .tool_policy_blocked
            .store(0, Ordering::Relaxed);
        self.counters.tool_hit_counts.clear();
        self.counters
            .tool_result_cache_hits
            .store(0, Ordering::Relaxed);
        self.counters
            .tool_result_cache_stores
            .store(0, Ordering::Relaxed);
        self.counters
            .tool_suffix_synthesis_hits
            .store(0, Ordering::Relaxed);
        self.counters
            .agent_context_compactions
            .store(0, Ordering::Relaxed);
        self.counters
            .agent_context_tokens_saved
            .store(0, Ordering::Relaxed);
        self.counters.bypass_reason_counts.clear();
        self.counters.l2_write_rejected_counts.clear();
    }

    /// Compute full-resolution Dense + Sparse hybrid embedding with Fail-Open circuit breaker protection
    /// and elapsed wall-clock timing in milliseconds.
    async fn embed_hybrid_timed(
        &self,
        text: &str,
        config: &EdkvmConfig,
    ) -> (HybridEmbeddingResult, bool, f64) {
        let t_emb = Instant::now();
        let emb_cfg = EmbedderRuntimeConfig {
            embedding_base_url: config.embedding_base_url.clone(),
            embedding_model: config.embedding_model.clone(),
        };
        if !config.embedding_base_url.trim().is_empty() && self.embedding_breaker.allow_call() {
            let res = self.embedder.embed_hybrid_normalized(text, &emb_cfg).await;
            let elapsed_ms = t_emb.elapsed().as_secs_f64() * 1000.0;
            if res.used_remote {
                self.embedding_breaker.record_success();
                return (res, false, elapsed_ms);
            }
            self.embedding_breaker.record_failure();
            return (res, true, elapsed_ms);
        }
        let local_cfg = EmbedderRuntimeConfig {
            embedding_base_url: String::new(),
            embedding_model: config.embedding_model.clone(),
        };
        let res = self
            .embedder
            .embed_hybrid_normalized(text, &local_cfg)
            .await;
        let elapsed_ms = t_emb.elapsed().as_secs_f64() * 1000.0;
        (
            res,
            !config.embedding_base_url.trim().is_empty(),
            elapsed_ms,
        )
    }

    async fn embed_hybrid_fail_open(
        &self,
        text: &str,
        config: &EdkvmConfig,
    ) -> (HybridEmbeddingResult, bool) {
        let (res, fail_open, _) = self.embed_hybrid_timed(text, config).await;
        (res, fail_open)
    }

    /// True batched Dense + Sparse hybrid embedding for multiple clauses/texts in a single HTTP roundtrip.
    async fn embed_hybrid_batch_fail_open(
        &self,
        texts: &[String],
        config: &EdkvmConfig,
    ) -> (Vec<HybridEmbeddingResult>, bool, f64) {
        if texts.is_empty() {
            return (Vec::new(), false, 0.0);
        }
        let t_emb = Instant::now();
        let emb_cfg = EmbedderRuntimeConfig {
            embedding_base_url: config.embedding_base_url.clone(),
            embedding_model: config.embedding_model.clone(),
        };
        if !config.embedding_base_url.trim().is_empty() && self.embedding_breaker.allow_call() {
            let results = self
                .embedder
                .embed_hybrid_batch_normalized(texts, &emb_cfg)
                .await;
            let elapsed_ms = t_emb.elapsed().as_secs_f64() * 1000.0;
            if results.iter().all(|r| r.used_remote) {
                self.embedding_breaker.record_success();
                return (results, false, elapsed_ms);
            }
            self.embedding_breaker.record_failure();
            return (results, true, elapsed_ms);
        }
        let local_cfg = EmbedderRuntimeConfig {
            embedding_base_url: String::new(),
            embedding_model: config.embedding_model.clone(),
        };
        let results = self
            .embedder
            .embed_hybrid_batch_normalized(texts, &local_cfg)
            .await;
        let elapsed_ms = t_emb.elapsed().as_secs_f64() * 1000.0;
        (
            results,
            !config.embedding_base_url.trim().is_empty(),
            elapsed_ms,
        )
    }

    /// Phase 3/4 Atomic Cache Probe:
    ///   Stage 0: O(1) Exact normalized key match (`HIT_EXACT`)
    ///   Stage 1: Dense top-K recall + Hard Vetoes (numeric+unit, polarity/double-neg, exclusion constraint)
    ///   Stage 2: Continuous Soft Risk Vector + PAWS `I_swap` + Dense/Sparse lexical overlap + Short-Query guard
    ///   Stage 2.5: Clean High-Cosine Fast-Path (`>= grey_high`) gated by per-namespace `lambda_fast`
    ///   Stage 3: Cost-Aware VoI ROI Gate + Grey-Zone ONNX Cross-Encoder (`bge-reranker-v2-m3`, Fail-Open)
    ///   Stage 4: Per-Namespace Conditional-on-Hit Selective Risk Control (`lambda_ce` vs `lambda_fast`)
    #[allow(clippy::too_many_arguments)]
    async fn lookup_atomic_with_options(
        &self,
        namespace: &str,
        query: &str,
        embedding: &[f32],
        query_sparse: &BTreeMap<String, f32>,
        fp: &SymbolicFingerprint,
        input_tokens: usize,
        active_model: &str,
        config: &EdkvmConfig,
        record_metrics: bool,
        diag_zero_floor: bool,
        scored_ce_queries: &mut std::collections::HashSet<String>,
    ) -> AtomicLookupOutcome {
        if !self.storage_breaker.allow_call() {
            return AtomicLookupOutcome {
                hit: None,
                hit_path: HitRoutePath::FastNoCe,
                decision_stage: "MISS_STORAGE_FAIL_OPEN",
                reranker_triggered: false,
                reranker_score: None,
                rerank_ms: 0.0,
                roi_gate_bypassed: false,
                best_fused_risk: 1.0,
                active_lambda: config.crc_risk_threshold,
                top1_sim: 0.0,
                top1_candidate_query: None,
                near_miss: None,
            };
        }

        // Stage 0: Exact O(1) match.
        let key = canonical_cache_key(query);
        if let Some(exact) = self.storage.get_exact(namespace, &key).await {
            self.storage_breaker.record_success();
            let exact_q = exact.normalized_query.clone();
            return AtomicLookupOutcome {
                hit: Some((exact, 1.0, 0.0)),
                hit_path: HitRoutePath::FastNoCe,
                decision_stage: "HIT_EXACT",
                reranker_triggered: false,
                reranker_score: None,
                rerank_ms: 0.0,
                roi_gate_bypassed: false,
                best_fused_risk: 0.0,
                active_lambda: config.crc_fast_risk_threshold,
                top1_sim: 1.0,
                top1_candidate_query: Some(exact_q),
                near_miss: None,
            };
        }

        let rerank_cfg = reranker_config_from(config);
        let ce_enabled = GreyZoneReranker::is_configured(&rerank_cfg);
        let search_floor = if diag_zero_floor {
            0.0
        } else if ce_enabled {
            rerank_cfg.grey_low
        } else {
            config.l2_similarity_threshold
        };

        let candidates = self
            .storage
            .search_candidates_hybrid(
                namespace,
                embedding,
                query_sparse,
                &fp.sparse_tokens,
                8,
                search_floor,
            )
            .await;
        self.storage_breaker.record_success();

        let top1_raw_sim = candidates.first().map(|c| c.raw_cosine).unwrap_or(0.0);
        let top1_raw_query = candidates
            .first()
            .map(|c| c.record.normalized_query.clone());

        if candidates.is_empty() {
            if record_metrics {
                self.counters
                    .below_similarity_floor
                    .fetch_add(1, Ordering::Relaxed);
            }
            return AtomicLookupOutcome {
                hit: None,
                hit_path: HitRoutePath::FastNoCe,
                decision_stage: "MISS_BELOW_SIM_FLOOR",
                reranker_triggered: false,
                reranker_score: None,
                rerank_ms: 0.0,
                roi_gate_bypassed: false,
                best_fused_risk: 1.0,
                active_lambda: config.crc_risk_threshold,
                top1_sim: 0.0,
                top1_candidate_query: None,
                near_miss: None,
            };
        }

        // Stage 1 + 2: Pure-Math Hard Veto + Native Sparse Salient Diff + Weighted Kendall-Tau.
        struct EvaluatedCandidate {
            record: CacheEntryRecord,
            raw_cosine: f64,
            soft_risk: SoftRiskVector,
            needs_ce: bool,
            nli_vetoed: bool,
            raw_ce_logit: Option<f64>,
        }

        let mut survivors: Vec<EvaluatedCandidate> = Vec::new();
        let mut first_veto = HardVetoReason::None;

        for cand in candidates {
            let mut cand_fp: SymbolicFingerprint = serde_json::from_str(&cand.record.symbolic_json)
                .unwrap_or_else(|_| extract_symbolic_fingerprint(&cand.record.normalized_query));
            if cand_fp.sparse_tokens.is_empty() {
                if !cand.record.sparse_tokens.is_empty() {
                    cand_fp.sparse_tokens = cand.record.sparse_tokens.clone();
                } else if !cand.record.sparse_weights.is_empty() {
                    cand_fp.sparse_tokens = sparse_tokens_from_map(&cand.record.sparse_weights);
                } else {
                    cand_fp.sparse_tokens = fallback_sparse_tokens(&cand.record.normalized_query);
                }
            }
            let veto = evaluate_hard_vetoes(fp, &cand_fp);
            if veto.is_vetoed() {
                if !first_veto.is_vetoed() {
                    first_veto = veto;
                }
                if record_metrics {
                    self.counters
                        .symbolic_guard_rejections
                        .fetch_add(1, Ordering::Relaxed);
                }
                continue;
            }

            let soft = compute_soft_risk_vector(fp, &cand_fp, cand.raw_cosine, cand.decay_weight);
            let needs_ce = GreyZoneReranker::should_trigger(
                cand.raw_cosine,
                soft.needs_structural_rerank(),
                &rerank_cfg,
            );
            survivors.push(EvaluatedCandidate {
                record: cand.record,
                raw_cosine: cand.raw_cosine,
                soft_risk: soft,
                needs_ce,
                nli_vetoed: false,
                raw_ce_logit: None,
            });
        }

        if survivors.is_empty() {
            let stage = match first_veto {
                HardVetoReason::NumericMismatch => {
                    if record_metrics {
                        self.counters
                            .hard_veto_numeric
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    "MISS_HARD_VETO_NUMERIC"
                }
                HardVetoReason::NliContradiction => {
                    if record_metrics {
                        self.counters
                            .hard_veto_polarity
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    "MISS_HARD_VETO_NLI_CONTRADICTION"
                }
                HardVetoReason::None => {
                    if record_metrics {
                        self.counters
                            .below_similarity_floor
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    "MISS_BELOW_SIM_FLOOR"
                }
            };
            return AtomicLookupOutcome {
                hit: None,
                hit_path: HitRoutePath::FastNoCe,
                decision_stage: stage,
                reranker_triggered: false,
                reranker_score: None,
                rerank_ms: 0.0,
                roi_gate_bypassed: false,
                best_fused_risk: 1.0,
                active_lambda: config.crc_risk_threshold,
                top1_sim: top1_raw_sim,
                top1_candidate_query: top1_raw_query,
                near_miss: None,
            };
        }

        let weights = fusion_weights_from(config);
        let (lambda_ce, lambda_fast, ns_platt) = self
            .conditional_crc
            .read()
            .map(|c| {
                (
                    c.threshold_for_namespace(namespace, HitRoutePath::CeReranked),
                    c.threshold_for_namespace(namespace, HitRoutePath::FastNoCe),
                    c.namespace_platt_shift(namespace),
                )
            })
            .unwrap_or((
                config.crc_risk_threshold,
                config.crc_fast_risk_threshold,
                None,
            ));

        // Stage 2.5 Fast-Path Skip: ONLY when #1 survivor has ZERO salient subword perturbation
        // and ZERO order/numeric swap (`!needs_ce`) and `raw_cosine >= fast_sim_floor`.
        if let Some(top) = survivors.first() {
            let fast_sim_floor = if ce_enabled {
                rerank_cfg.grey_high.max(config.l2_similarity_threshold)
            } else {
                config.l2_similarity_threshold
            };
            if !top.needs_ce && top.raw_cosine >= fast_sim_floor {
                let risk = top.soft_risk.fused_risk(&weights);
                if risk <= lambda_fast {
                    return AtomicLookupOutcome {
                        hit: Some((top.record.clone(), top.raw_cosine, risk)),
                        hit_path: HitRoutePath::FastNoCe,
                        decision_stage: "HIT_FAST_HIGH_SIM",
                        reranker_triggered: false,
                        reranker_score: None,
                        rerank_ms: 0.0,
                        roi_gate_bypassed: false,
                        best_fused_risk: risk,
                        active_lambda: lambda_fast,
                        top1_sim: top.raw_cosine,
                        top1_candidate_query: Some(top.record.normalized_query.clone()),
                        near_miss: None,
                    };
                }
            }
        }

        // Stage 3: Cost-Aware VoI Dynamic Rerank Gate + Stage 2 Bidirectional Multilingual NLI / CE
        // with pure-codepoint Diff-Window extraction for long prompts (> 220 chars).
        let mut reranker_triggered = false;
        let mut roi_gate_bypassed = false;
        let mut best_ce_score: Option<f64> = None;
        let mut rerank_ms = 0.0_f64;

        if ce_enabled {
            let ce_min_risk_gate = if config.enable_counterfactual_near_miss_audit {
                (lambda_ce + config.near_miss_audit_delta).min(0.45)
            } else {
                lambda_ce
            };
            // Phase 6.5 Optimization 2: Sort Stage-2 eligible survivors by Dense + Sparse combined score
            // and strictly prioritize Top-1 first (never batch Top-2/Top-3 blindly!).
            let combined_rank_score = |c: &EvaluatedCandidate| -> f64 {
                c.raw_cosine
                    - 0.12 * c.soft_risk.sparse_salient_diff
                    - 0.10 * c.soft_risk.kendall_order_inversion
            };
            let mut ce_ranked: Vec<(usize, f64)> = survivors
                .iter()
                .enumerate()
                .filter(|(_, c)| {
                    if c.raw_cosine < rerank_cfg.grey_low {
                        return false;
                    }
                    // Deduplicate mirrored L1/L2 candidates already rejected by Stage-2 in this request.
                    if scored_ce_queries.contains(&canonical_cache_key(&c.record.normalized_query))
                    {
                        return false;
                    }
                    let wants_ce = c.needs_ce
                        || (c.raw_cosine >= rerank_cfg.grey_high
                            && c.soft_risk.fused_risk(&weights) > lambda_fast);
                    if !wants_ce {
                        return false;
                    }
                    let min_r = c.soft_risk.min_possible_ce_risk(&weights);
                    min_r <= lambda_ce || min_r <= ce_min_risk_gate
                })
                .map(|(i, c)| (i, combined_rank_score(c)))
                .collect();
            ce_ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            ce_ranked.truncate(rerank_cfg.top_k.min(2));

            if let Some(&(top1_slot, top1_rank)) = ce_ranked.first() {
                let top_ce_sim = survivors[top1_slot].raw_cosine;
                let top1_force_nli = survivors[top1_slot]
                    .soft_risk
                    .requires_forced_nli(top_ce_sim);
                let roi_cfg = roi_gate_config_from(config);
                let roi_decision = if record_metrics && !(top1_force_nli && top_ce_sim >= 0.88) {
                    self.roi_gate.evaluate(
                        namespace,
                        active_model,
                        top_ce_sim,
                        rerank_cfg.grey_low,
                        rerank_cfg.grey_high,
                        input_tokens,
                        &roi_cfg,
                    )
                } else {
                    crate::pipeline::roi_gate::RoiGateDecision {
                        allow_rerank: true,
                        p_hit_est: 1.0,
                        expected_api_savings_usd: 1.0,
                        required_threshold_usd: 0.0,
                        output_tokens_ema: 180.0,
                    }
                };

                if !roi_decision.allow_rerank {
                    roi_gate_bypassed = true;
                } else {
                    reranker_triggered = true;
                    let use_bidirectional = GreyZoneReranker::should_use_bidirectional(&rerank_cfg);
                    let global_bias = rerank_cfg.platt_bias.unwrap_or(0.0);
                    let global_temp = rerank_cfg.platt_temp.unwrap_or(1.0).max(0.05);

                    // Helper to score a single candidate with compact 180-char Diff-Windowing.
                    let mut slots_to_try = vec![top1_slot];
                    let top2_candidate = ce_ranked.get(1).copied();
                    let mut idx_pos = 0;

                    while idx_pos < slots_to_try.len() {
                        let slot = slots_to_try[idx_pos];
                        idx_pos += 1;

                        let cand_text = survivors[slot].record.normalized_query.as_str();
                        scored_ce_queries.insert(canonical_cache_key(cand_text));
                        let (dq_vec, dc_vec, has_dw) = if let Some((wq, wc)) =
                            extract_diff_window_pair(query, cand_text, 180)
                        {
                            (vec![wq], vec![wc], true)
                        } else {
                            (Vec::new(), Vec::new(), false)
                        };
                        let force_nli = survivors[slot]
                            .soft_risk
                            .requires_forced_nli(survivors[slot].raw_cosine)
                            || has_dw;
                        let dq_opt = has_dw.then_some(dq_vec.as_slice());
                        let dc_opt = has_dw.then_some(dc_vec.as_slice());

                        let single_cand = [cand_text];
                        let t_rr = Instant::now();
                        let scored_opt = self
                            .reranker
                            .score_top_k_detailed(
                                query,
                                &single_cand,
                                &rerank_cfg,
                                use_bidirectional,
                                force_nli,
                                dq_opt,
                                dc_opt,
                            )
                            .await;
                        rerank_ms += t_rr.elapsed().as_secs_f64() * 1000.0;
                        if let Some(scores) = scored_opt {
                            if let Some(ce_sc) = scores.into_iter().next() {
                                survivors[slot].raw_ce_logit = ce_sc.raw_logit;
                                let early_exited = ce_sc.early_exit.is_some();
                                let (fwd_e, bwd_e, max_c) = if !early_exited {
                                    if let (Some(shift), Some(raw_logit)) =
                                        (ns_platt, ce_sc.raw_logit)
                                    {
                                        let norm_logit = (raw_logit - global_bias) / global_temp;
                                        let p_ns = shift.apply(norm_logit);
                                        (p_ns, p_ns, (1.0 - p_ns).clamp(0.0, 1.0))
                                    } else {
                                        (
                                            ce_sc.forward_entailment,
                                            ce_sc.backward_entailment,
                                            ce_sc.max_contradiction,
                                        )
                                    }
                                } else {
                                    (
                                        ce_sc.forward_entailment,
                                        ce_sc.backward_entailment,
                                        ce_sc.max_contradiction,
                                    )
                                };
                                let eff_score =
                                    survivors[slot].soft_risk.apply_cross_encoder_score(
                                        fwd_e,
                                        bwd_e,
                                        max_c,
                                        ce_sc.is_symmetric_relevance,
                                    );
                                survivors[slot]
                                    .soft_risk
                                    .apply_nli_verdict(ce_sc.nli_contra_max, ce_sc.nli_entail_min);
                                if ce_sc.early_exit.as_deref() == Some("contra_fwd")
                                    || ce_sc
                                        .nli_contra_max
                                        .is_some_and(|c| c >= config.nli_contra_threshold)
                                {
                                    survivors[slot].nli_vetoed = true;
                                }
                                best_ce_score = Some(
                                    best_ce_score
                                        .map(|prev| prev.max(eff_score))
                                        .unwrap_or(eff_score),
                                );

                                // Check if Top-1 already passed Stage-2 + Conditional CRC!
                                let passed = !survivors[slot].nli_vetoed
                                    && survivors[slot].soft_risk.fused_risk(&weights) <= lambda_ce;
                                if passed {
                                    // Top-1 HIT -> strictly skip Top-2!
                                    break;
                                }
                                // Top-1 MISSED -> marginally trigger Top-2 ONLY if within delta < stage2_top2_margin (0.04)
                                if idx_pos == 1 {
                                    if let Some((top2_slot, top2_rank)) = top2_candidate {
                                        if (top1_rank - top2_rank) < config.stage2_top2_margin
                                            && survivors[top2_slot].raw_cosine
                                                >= rerank_cfg.grey_low
                                        {
                                            slots_to_try.push(top2_slot);
                                        }
                                    }
                                }
                            }
                        } else {
                            if record_metrics {
                                self.counters
                                    .fail_open_fallbacks
                                    .fetch_add(1, Ordering::Relaxed);
                            }
                            // Fail-open on timeout/error -> do not burn another Stage-2 timeout on Top-2!
                            break;
                        }
                    }
                }
            }
        }

        // Stage 4: Conditional-on-Hit CRC Unified Risk Fusion (strictly blocking NLI-vetoed candidates).
        let is_safe_no_ce = |cand: &EvaluatedCandidate| -> bool {
            if cand.nli_vetoed {
                return false;
            }
            if !ce_enabled {
                cand.raw_cosine >= config.l2_similarity_threshold
                    && cand.soft_risk.kendall_order_inversion < 0.12
                    && cand.soft_risk.numeric_order_risk <= 0.0
            } else if roi_gate_bypassed {
                cand.raw_cosine >= 0.94 && !cand.soft_risk.needs_structural_rerank()
            } else {
                cand.raw_cosine >= rerank_cfg.grey_high && !cand.needs_ce
            }
        };

        let mut best_eligible: Option<(usize, f64, HitRoutePath, f64, bool)> = None;
        let mut best_any_idx = 0_usize;
        let mut best_any_risk = f64::MAX;
        let mut any_nli_vetoed = false;

        for (idx, cand) in survivors.iter().enumerate() {
            if cand.nli_vetoed {
                any_nli_vetoed = true;
            }
            let risk = if cand.nli_vetoed {
                1.0
            } else {
                cand.soft_risk.fused_risk(&weights)
            };
            if risk < best_any_risk {
                best_any_risk = risk;
                best_any_idx = idx;
            }
            if cand.nli_vetoed {
                continue;
            }
            let ce_ran = cand.soft_risk.cross_encoder_risk.is_some();
            let eligible = if ce_ran {
                Some((HitRoutePath::CeReranked, lambda_ce, true))
            } else if is_safe_no_ce(cand) {
                Some((HitRoutePath::FastNoCe, lambda_fast, false))
            } else {
                None
            };
            if let Some((path, thresh, used_ce)) = eligible {
                let is_better = match best_eligible {
                    None => true,
                    Some((_, prev_risk, _, prev_thresh, _)) => {
                        let cur_passes = risk <= thresh;
                        let prev_passes = prev_risk <= prev_thresh;
                        (cur_passes && !prev_passes)
                            || (cur_passes == prev_passes && risk < prev_risk)
                    }
                };
                if is_better {
                    best_eligible = Some((idx, risk, path, thresh, used_ce));
                }
            }
        }

        let (chosen_idx, best_risk, hit_path, effective_threshold, ce_ran_on_chosen) =
            if let Some((idx, risk, path, thresh, used_ce)) = best_eligible {
                (idx, risk, path, thresh, used_ce)
            } else {
                (
                    best_any_idx,
                    best_any_risk,
                    HitRoutePath::FastNoCe,
                    -1.0,
                    false,
                )
            };
        let chosen = &survivors[chosen_idx];

        let tool_call_equiv_ok = if chosen.record.tool_calls.is_some() {
            if ce_ran_on_chosen {
                chosen.raw_cosine >= 0.90
                    && best_risk <= 0.12
                    && chosen.soft_risk.uncovered_mass_a <= 0.30
            } else {
                chosen.raw_cosine >= 0.94
                    && best_risk <= 0.10
                    && chosen.soft_risk.uncovered_mass_a <= 0.15
            }
        } else {
            true
        };

        if !chosen.nli_vetoed && best_risk <= effective_threshold && tool_call_equiv_ok {
            let stage = if ce_ran_on_chosen {
                "HIT_GREY_ZONE_CE"
            } else if roi_gate_bypassed {
                "HIT_FAST_ROI_BYPASS"
            } else {
                "HIT_FAST_HIGH_SIM"
            };
            let chosen_ce = chosen.soft_risk.cross_encoder_risk.map(|r| 1.0 - r);
            let chosen_q = chosen.record.normalized_query.clone();
            let chosen_sim = chosen.raw_cosine;
            return AtomicLookupOutcome {
                hit: Some((chosen.record.clone(), chosen_sim, best_risk)),
                hit_path,
                decision_stage: stage,
                reranker_triggered,
                reranker_score: chosen_ce.or(best_ce_score),
                rerank_ms,
                roi_gate_bypassed,
                best_fused_risk: best_risk,
                active_lambda: effective_threshold,
                top1_sim: chosen_sim,
                top1_candidate_query: Some(chosen_q),
                near_miss: None,
            };
        }

        let active_lambda = if ce_ran_on_chosen {
            lambda_ce
        } else {
            lambda_fast
        };
        let near_miss = if !chosen.nli_vetoed
            && config.enable_counterfactual_near_miss_audit
            && ce_ran_on_chosen
            && best_risk > active_lambda
            && best_risk <= active_lambda + config.near_miss_audit_delta
        {
            Some(NearMissCandidate {
                cached_answer: chosen.record.answer.clone(),
                fused_risk: best_risk,
                raw_ce_logit: chosen.raw_ce_logit,
                hit_path: HitRoutePath::CeReranked,
            })
        } else if !chosen.nli_vetoed
            && config.enable_counterfactual_near_miss_audit
            && !ce_ran_on_chosen
            && best_risk > active_lambda
            && best_risk <= active_lambda + config.near_miss_audit_delta
        {
            Some(NearMissCandidate {
                cached_answer: chosen.record.answer.clone(),
                fused_risk: best_risk,
                raw_ce_logit: None,
                hit_path: HitRoutePath::FastNoCe,
            })
        } else {
            None
        };

        if record_metrics {
            self.counters
                .symbolic_guard_rejections
                .fetch_add(1, Ordering::Relaxed);
        }
        let stage = if any_nli_vetoed && best_eligible.is_none() {
            if record_metrics {
                self.counters
                    .hard_veto_polarity
                    .fetch_add(1, Ordering::Relaxed);
            }
            "MISS_HARD_VETO_NLI_CONTRADICTION"
        } else if chosen.raw_cosine < search_floor
            || (diag_zero_floor
                && chosen.raw_cosine
                    < if ce_enabled {
                        rerank_cfg.grey_low
                    } else {
                        config.l2_similarity_threshold
                    })
        {
            if record_metrics {
                self.counters
                    .below_similarity_floor
                    .fetch_add(1, Ordering::Relaxed);
            }
            "MISS_BELOW_SIM_FLOOR"
        } else if roi_gate_bypassed {
            if record_metrics {
                self.counters
                    .crc_risk_reject
                    .fetch_add(1, Ordering::Relaxed);
            }
            "MISS_ROI_GATE_BYPASS"
        } else if let Some(ce_r) = chosen.soft_risk.cross_encoder_risk {
            if ce_r >= 0.30 {
                if record_metrics {
                    self.counters
                        .grey_zone_ce_reject
                        .fetch_add(1, Ordering::Relaxed);
                }
                "MISS_GREY_ZONE_CE_REJECT"
            } else {
                if record_metrics {
                    self.counters
                        .crc_risk_reject
                        .fetch_add(1, Ordering::Relaxed);
                }
                "MISS_CRC_RISK_REJECT"
            }
        } else {
            if record_metrics {
                self.counters
                    .crc_risk_reject
                    .fetch_add(1, Ordering::Relaxed);
            }
            "MISS_CRC_RISK_REJECT"
        };

        AtomicLookupOutcome {
            hit: None,
            hit_path,
            decision_stage: stage,
            reranker_triggered,
            reranker_score: best_ce_score,
            rerank_ms,
            roi_gate_bypassed,
            best_fused_risk: best_risk.min(1.0),
            active_lambda,
            top1_sim: top1_raw_sim.max(chosen.raw_cosine),
            top1_candidate_query: Some(chosen.record.normalized_query.clone()),
            near_miss,
        }
    }

    /// Store an atomic Q&A entry into L1/L2 storage after enforcing Phase 5 `WriteAdmissionGuard`,
    /// recording rejection telemetry on polluted/incomplete/malformed outputs, and publishing upserts.
    #[allow(clippy::too_many_arguments)]
    async fn store_atomic(
        &self,
        assessment: &EpistemicAssessment,
        query: &str,
        answer: &str,
        finish_reason: Option<&str>,
        has_tool_calls: bool,
        tool_calls: Option<&[serde_json::Value]>,
        expects_json: bool,
        embedding: Vec<f32>,
        sparse_weights: BTreeMap<String, f32>,
        fp: &SymbolicFingerprint,
        model_version: &str,
        prompt_tokens: usize,
        output_tokens: usize,
        config: &EdkvmConfig,
    ) -> bool {
        self.store_atomic_in_namespace(
            &assessment.effective_namespace,
            assessment.tier,
            assessment.half_life,
            assessment.half_life_secs,
            query,
            answer,
            finish_reason,
            has_tool_calls,
            tool_calls,
            expects_json,
            embedding,
            sparse_weights,
            fp,
            model_version,
            prompt_tokens,
            output_tokens,
            config,
        )
        .await
    }

    /// Persist into the request's primary namespace and mirror into `shared_atomic_ns` when distinct.
    #[allow(clippy::too_many_arguments)]
    async fn store_atomic_with_shared_mirror(
        &self,
        assessment: &EpistemicAssessment,
        shared_atomic_ns: Option<&str>,
        mirror_only_if_primary_ok: bool,
        query: &str,
        answer: &str,
        finish_reason: Option<&str>,
        has_tool_calls: bool,
        tool_calls: Option<&[serde_json::Value]>,
        expects_json: bool,
        embedding: Vec<f32>,
        sparse_weights: BTreeMap<String, f32>,
        fp: &SymbolicFingerprint,
        model_version: &str,
        prompt_tokens: usize,
        output_tokens: usize,
        config: &EdkvmConfig,
    ) -> (bool, bool) {
        let primary_ok = self
            .store_atomic(
                assessment,
                query,
                answer,
                finish_reason,
                has_tool_calls,
                tool_calls,
                expects_json,
                embedding.clone(),
                sparse_weights.clone(),
                fp,
                model_version,
                prompt_tokens,
                output_tokens,
                config,
            )
            .await;

        let should_mirror = shared_atomic_ns
            .filter(|ns| *ns != assessment.effective_namespace.as_str())
            .filter(|_| !mirror_only_if_primary_ok || primary_ok);
        let shared_ok = if let Some(shared_ns) = should_mirror {
            self.store_atomic_in_namespace(
                shared_ns,
                CacheTier::L2GlobalShared,
                assessment.half_life,
                assessment.half_life_secs,
                query,
                answer,
                finish_reason,
                has_tool_calls,
                tool_calls,
                expects_json,
                embedding,
                sparse_weights,
                fp,
                model_version,
                prompt_tokens,
                output_tokens,
                config,
            )
            .await
        } else {
            false
        };
        (primary_ok, shared_ok)
    }

    #[allow(clippy::too_many_arguments)]
    async fn store_atomic_in_namespace(
        &self,
        target_namespace: &str,
        tier: CacheTier,
        half_life: crate::pipeline::epistemic::TemporalHalfLife,
        half_life_secs: f64,
        query: &str,
        answer: &str,
        finish_reason: Option<&str>,
        has_tool_calls: bool,
        tool_calls: Option<&[serde_json::Value]>,
        expects_json: bool,
        embedding: Vec<f32>,
        sparse_weights: BTreeMap<String, f32>,
        fp: &SymbolicFingerprint,
        model_version: &str,
        prompt_tokens: usize,
        output_tokens: usize,
        config: &EdkvmConfig,
    ) -> bool {
        if tier == CacheTier::Bypass {
            return false;
        }
        // Phase 6 Zero-Lexicon WriteAdmissionGuard: protocol checks + binary `w_refusal` hyperplane probe.
        let latent_refusal = if self.probes.is_loaded()
            && embedding.len() == self.probes.dim()
            && !answer.trim().is_empty()
        {
            let prefix: String = answer.trim().chars().take(400).collect();
            let (resp_hybrid, _) = self.embed_hybrid_fail_open(&prefix, config).await;
            self.probes
                .score_response_refusal(&resp_hybrid.dense)
                .is_some_and(|(_, is_ref)| is_ref)
        } else {
            false
        };
        match WriteAdmissionGuard::evaluate_with_probe(
            answer,
            finish_reason,
            has_tool_calls,
            expects_json,
            latent_refusal,
            config,
        ) {
            WriteAdmissionVerdict::Admitted => {}
            WriteAdmissionVerdict::Rejected(reason) => {
                *self
                    .counters
                    .l2_write_rejected_counts
                    .entry(reason)
                    .or_insert(0) += 1;
                return false;
            }
        }
        if let Some(tcs) = tool_calls.filter(|s| !s.is_empty()) {
            if !WriteAdmissionGuard::is_tool_calls_permitted(tcs, config) {
                self.counters
                    .tool_policy_blocked
                    .fetch_add(1, Ordering::Relaxed);
                *self
                    .counters
                    .l2_write_rejected_counts
                    .entry(L2WriteRejectionReason::ToolPolicyBlocked)
                    .or_insert(0) += 1;
                return false;
            }
            if config.enable_pii_guard {
                let serialized_tools = tool_calls_pii_payload(tcs);
                if SecurityGuard::inspect_response(&serialized_tools, config) != BypassReason::None
                {
                    *self
                        .counters
                        .l2_write_rejected_counts
                        .entry(L2WriteRejectionReason::ContainsPii)
                        .or_insert(0) += 1;
                    return false;
                }
            }
        }
        let key = canonical_cache_key(query);
        if key.is_empty() {
            return false;
        }
        let symbolic_json = serde_json::to_string(fp).unwrap_or_else(|_| "{}".to_string());
        let vector_dim = embedding.len();
        let eff_half_life_secs = self
            .drift_tracker
            .effective_half_life_secs(target_namespace, half_life_secs);
        let rec = CacheEntryRecord {
            key: key.clone(),
            namespace: target_namespace.to_string(),
            tier,
            normalized_query: query.trim().to_string(),
            answer: answer.to_string(),
            embedding,
            embed_model_id: config.effective_embed_model_id(),
            vector_dim,
            sparse_weights,
            sparse_tokens: fp.sparse_tokens.clone(),
            half_life,
            half_life_secs: eff_half_life_secs,
            created_at_ms: current_epoch_ms(),
            knowledge_epoch: self.storage.lifecycle_stats().knowledge_epoch.max(1),
            model_version: model_version.to_string(),
            prompt_tokens,
            output_tokens,
            symbolic_json,
            tool_calls: tool_calls.filter(|s| !s.is_empty()).map(|s| s.to_vec()),
            finish_reason: finish_reason.map(str::to_string),
        };
        let epoch = rec.knowledge_epoch;
        let ns = rec.namespace.clone();
        let wal_rec = self.wal_target().is_some().then(|| rec.clone());
        let admitted = self.storage.put(rec).await;
        if admitted {
            if let Some(record) = wal_rec {
                self.append_wal_record_if_enabled(SharedCacheWalOp::Put {
                    saved_at: current_epoch_ms(),
                    record: Box::new(record),
                })
                .await;
            }
        }
        if admitted && tier == CacheTier::L2GlobalShared {
            self.redis_bus
                .publish(&ClusterSyncEvent::Upsert {
                    key,
                    namespace: ns,
                    knowledge_epoch: epoch,
                })
                .await;
        }
        admitted
    }

    /// Execute zero-extra-cost Counterfactual Near-Miss Auditing by comparing the rejected
    /// cached candidate `y_hat` against the already-returned Oracle response `y*`.
    fn run_counterfactual_near_miss_audit(
        &self,
        namespace: &str,
        near_miss: &NearMissCandidate,
        oracle_answer: &str,
        config: &EdkvmConfig,
    ) {
        if !config.enable_counterfactual_near_miss_audit || oracle_answer.trim().is_empty() {
            return;
        }
        let d_intel =
            IntelligenceJudge.evaluate_divergence(&near_miss.cached_answer, oracle_answer);
        if let Ok(mut ccrc) = self.conditional_crc.write() {
            ccrc.record_counterfactual_near_miss(
                namespace,
                near_miss.hit_path,
                near_miss.fused_risk,
                d_intel,
                near_miss.raw_ce_logit,
                config.reranker_platt_bias,
                config.reranker_platt_temp,
                None,
            );
        }
    }

    /// Invoke upstream Oracle (or registered real-dataset eval Oracle) with transient-only retry.
    async fn call_upstream_oracle(
        &self,
        prompt: &str,
        upstream_context: Option<&UpstreamChatContext>,
        config: &EdkvmConfig,
        reference_qa: &Arc<BTreeMap<String, String>>,
    ) -> EdkvmResult<UpstreamCallResult> {
        let t_up = Instant::now();
        self.counters.upstream_calls.fetch_add(1, Ordering::Relaxed);

        let compacted_owned = upstream_context
            .and_then(|ctx| compact_upstream_context_if_needed(ctx, config))
            .map(|res| {
                self.counters
                    .agent_context_compactions
                    .fetch_add(1, Ordering::Relaxed);
                self.counters
                    .agent_context_tokens_saved
                    .fetch_add(res.tokens_saved as u64, Ordering::Relaxed);
                res.compacted
            });
        let effective_context = compacted_owned.as_ref().or(upstream_context);

        let delay = self.eval_oracle_delay_ms.load(Ordering::Relaxed);
        if delay > 0 {
            tokio::time::sleep(Duration::from_millis(delay)).await;
        }

        if !self.eval_oracle_map.is_empty() {
            let key = canonical_cache_key(prompt);
            if let Some(entry) = self.eval_oracle_map.get(&key) {
                let e = entry.value().clone();
                let ptok = estimate_chat_context_tokens(prompt, effective_context).max(6);
                let otok = estimate_tokens(&e.answer).max(4);
                let elapsed = round_n(t_up.elapsed().as_secs_f64() * 1000.0, 2);
                return Ok(UpstreamCallResult {
                    answer: e.answer,
                    prompt_tokens: ptok,
                    output_tokens: otok,
                    finish_reason: e.finish_reason,
                    tool_calls: e.tool_calls,
                    upstream_cached_tokens: 0,
                    upstream_ttft_ms: elapsed,
                    upstream_total_ms: elapsed,
                });
            }
            let alt = alphanumeric_cache_key(prompt);
            if let Some(entry) = self.eval_oracle_map.get(&alt) {
                let e = entry.value().clone();
                let ptok = estimate_chat_context_tokens(prompt, effective_context).max(6);
                let otok = estimate_tokens(&e.answer).max(4);
                let elapsed = round_n(t_up.elapsed().as_secs_f64() * 1000.0, 2);
                return Ok(UpstreamCallResult {
                    answer: e.answer,
                    prompt_tokens: ptok,
                    output_tokens: otok,
                    finish_reason: e.finish_reason,
                    tool_calls: e.tool_calls,
                    upstream_cached_tokens: 0,
                    upstream_ttft_ms: elapsed,
                    upstream_total_ms: elapsed,
                });
            }
            if let Some(delta_ans) = self.resolve_eval_delta_prompt(prompt) {
                let ptok = estimate_chat_context_tokens(prompt, effective_context).max(6);
                let otok = estimate_tokens(&delta_ans).max(4);
                let elapsed = round_n(t_up.elapsed().as_secs_f64() * 1000.0, 2);
                return Ok(UpstreamCallResult {
                    answer: delta_ans,
                    prompt_tokens: ptok,
                    output_tokens: otok,
                    finish_reason: Some("stop".to_string()),
                    tool_calls: None,
                    upstream_cached_tokens: 0,
                    upstream_ttft_ms: elapsed,
                    upstream_total_ms: elapsed,
                });
            }
        }

        let active_model = effective_context
            .and_then(|c| c.model.as_deref())
            .map(str::trim)
            .filter(|m| !m.is_empty() && *m != "edkvm-manifold-proxy")
            .unwrap_or(&config.openai_model);
        let oracle_cfg = OracleRuntimeConfig {
            provider: config.oracle_provider,
            openai_base_url: config.openai_base_url.clone(),
            openai_model: active_model.to_string(),
        };
        // Retry at most once and strictly on transient transport/5xx errors (never 4xx).
        let res = match self
            .oracle
            .call_with_context(prompt, effective_context, &oracle_cfg, reference_qa)
            .await
        {
            Ok(ok) => ok,
            Err(err) if is_transient_oracle_error(&err) => {
                retry_with_backoff(1, Duration::from_millis(80), |_| {
                    self.oracle.call_with_context(
                        prompt,
                        effective_context,
                        &oracle_cfg,
                        reference_qa,
                    )
                })
                .await?
            }
            Err(err) => return Err(err),
        };
        let fallback_ptok = estimate_chat_context_tokens(prompt, effective_context).max(6);
        let ptok = res
            .prompt_tokens
            .unwrap_or(fallback_ptok)
            .max(res.upstream_cached_tokens);
        let otok = res
            .completion_tokens
            .unwrap_or_else(|| estimate_tokens(&res.text).max(4));
        let measured_total = round_n(t_up.elapsed().as_secs_f64() * 1000.0, 2);
        let upstream_total_ms = if res.upstream_total_ms > 0.0 {
            res.upstream_total_ms
        } else {
            measured_total
        };
        let upstream_ttft_ms = if res.upstream_ttft_ms > 0.0 {
            res.upstream_ttft_ms
        } else {
            upstream_total_ms
        };
        Ok(UpstreamCallResult {
            answer: res.text,
            prompt_tokens: ptok,
            output_tokens: otok,
            finish_reason: res.finish_reason,
            tool_calls: res.tool_calls,
            upstream_cached_tokens: res.upstream_cached_tokens,
            upstream_ttft_ms,
            upstream_total_ms,
        })
    }

    async fn call_upstream_oracle_stream(
        &self,
        prompt: &str,
        upstream_context: Option<&UpstreamChatContext>,
        config: &EdkvmConfig,
        reference_qa: &Arc<BTreeMap<String, String>>,
        chunk_tx: tokio::sync::mpsc::UnboundedSender<String>,
    ) -> EdkvmResult<UpstreamCallResult> {
        if !self.eval_oracle_map.is_empty() || self.eval_oracle_delay_ms.load(Ordering::Relaxed) > 0
        {
            let res = self
                .call_upstream_oracle(prompt, upstream_context, config, reference_qa)
                .await?;
            if !res.answer.is_empty() {
                let _ = chunk_tx.send(res.answer.clone());
            }
            return Ok(res);
        }

        let t_up = Instant::now();
        self.counters.upstream_calls.fetch_add(1, Ordering::Relaxed);
        let compacted_owned = upstream_context
            .and_then(|ctx| compact_upstream_context_if_needed(ctx, config))
            .map(|res| {
                self.counters
                    .agent_context_compactions
                    .fetch_add(1, Ordering::Relaxed);
                self.counters
                    .agent_context_tokens_saved
                    .fetch_add(res.tokens_saved as u64, Ordering::Relaxed);
                res.compacted
            });
        let effective_context = compacted_owned.as_ref().or(upstream_context);
        let active_model = effective_context
            .and_then(|c| c.model.as_deref())
            .map(str::trim)
            .filter(|m| !m.is_empty() && *m != "edkvm-manifold-proxy")
            .unwrap_or(&config.openai_model);
        let oracle_cfg = OracleRuntimeConfig {
            provider: config.oracle_provider,
            openai_base_url: config.openai_base_url.clone(),
            openai_model: active_model.to_string(),
        };
        let res = self
            .oracle
            .call_with_context_stream(
                prompt,
                effective_context,
                &oracle_cfg,
                reference_qa,
                chunk_tx,
            )
            .await?;
        let fallback_ptok = estimate_chat_context_tokens(prompt, effective_context).max(6);
        let ptok = res
            .prompt_tokens
            .unwrap_or(fallback_ptok)
            .max(res.upstream_cached_tokens);
        let otok = res
            .completion_tokens
            .unwrap_or_else(|| estimate_tokens(&res.text).max(4));
        let measured_total = round_n(t_up.elapsed().as_secs_f64() * 1000.0, 2);
        let upstream_total_ms = if res.upstream_total_ms > 0.0 {
            res.upstream_total_ms
        } else {
            measured_total
        };
        let upstream_ttft_ms = if res.upstream_ttft_ms > 0.0 {
            res.upstream_ttft_ms
        } else {
            upstream_total_ms
        };
        Ok(UpstreamCallResult {
            answer: res.text,
            prompt_tokens: ptok,
            output_tokens: otok,
            finish_reason: res.finish_reason,
            tool_calls: res.tool_calls,
            upstream_cached_tokens: res.upstream_cached_tokens,
            upstream_ttft_ms,
            upstream_total_ms,
        })
    }

    fn trajectory_namespace_and_key(
        scope: &RequestScope,
        effective_namespace: &str,
        upstream_context: Option<&UpstreamChatContext>,
    ) -> Option<(String, String)> {
        let ctx = upstream_context?;
        if ctx.messages.is_empty() {
            return None;
        }
        let traj_ns = format!("traj::{effective_namespace}");
        let traj_key = compute_canonical_trajectory_key(
            &ctx.messages,
            scope.tools_fingerprint.as_deref(),
            &scope.system_fingerprint,
        );
        Some((traj_ns, traj_key))
    }

    fn suffix_trajectory_namespace_and_key(
        scope: &RequestScope,
        assessment: &EpistemicAssessment,
        upstream_context: Option<&UpstreamChatContext>,
        config: &EdkvmConfig,
    ) -> Option<(String, String)> {
        if !config.enable_tool_suffix_synthesis_cache
            || !config.cache_tool_calls
            || assessment.tier == CacheTier::Bypass
            || assessment.needs_context_disambiguation()
        {
            return None;
        }
        let ctx = upstream_context?;
        let (suffix_key, invoked_tools) = compute_suffix_tool_loop_key(
            &ctx.messages,
            scope.tools_fingerprint.as_deref(),
            &scope.system_fingerprint,
        )?;
        if invoked_tools.is_empty()
            || !invoked_tools
                .iter()
                .all(|t| is_single_tool_name_permitted(t, config))
        {
            return None;
        }
        let suffix_ns = format!("tsuf::{}", assessment.effective_namespace);
        Some((suffix_ns, suffix_key))
    }

    fn tool_result_namespace(
        tenant_id: Option<&str>,
        user_id: Option<&str>,
        shared: bool,
        tool_name: &str,
    ) -> String {
        let tenant = tenant_id
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_ascii_lowercase)
            .unwrap_or_else(|| "public".to_string());
        let norm_tool = tool_name.trim().to_ascii_lowercase();
        if shared {
            format!("tool_res::t:{tenant}::shared::{norm_tool}")
        } else if let Some(user) = user_id
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("default"))
            .map(str::to_ascii_lowercase)
        {
            format!("tool_res::t:{tenant}::u:{user}::{norm_tool}")
        } else {
            format!("tool_res::t:{tenant}::shared::{norm_tool}")
        }
    }

    /// Cross-context canonical tool-result cache lookup (`POST /v1/edkvm/tools/lookup`).
    pub async fn lookup_tool_result(
        &self,
        tool_name: &str,
        raw_arguments: &str,
        tenant_id: Option<&str>,
        user_id: Option<&str>,
        shared: bool,
        config: &EdkvmConfig,
    ) -> ToolResultLookupOutcome {
        let norm_tool = tool_name.trim().to_ascii_lowercase();
        let (cache_key, canonical_arguments) =
            compute_tool_result_cache_key(&norm_tool, raw_arguments);
        let primary_ns = Self::tool_result_namespace(tenant_id, user_id, shared, &norm_tool);
        if !config.enable_tool_result_cache {
            return ToolResultLookupOutcome {
                hit: false,
                tool_name: norm_tool,
                canonical_arguments,
                cache_key,
                namespace: primary_ns,
                result: None,
                cached_at_ms: None,
                policy_blocked: false,
            };
        }
        if !is_single_tool_name_permitted(&norm_tool, config) {
            return ToolResultLookupOutcome {
                hit: false,
                tool_name: norm_tool,
                canonical_arguments,
                cache_key,
                namespace: primary_ns,
                result: None,
                cached_at_ms: None,
                policy_blocked: true,
            };
        }
        let shared_ns = Self::tool_result_namespace(tenant_id, None, true, &norm_tool);
        let mut hit_rec = self.storage.get_exact(&primary_ns, &cache_key).await;
        if hit_rec.is_none() && primary_ns != shared_ns && config.enable_l2_global_sharing {
            hit_rec = self.storage.get_exact(&shared_ns, &cache_key).await;
        }
        if let Some(rec) = hit_rec {
            self.counters
                .tool_result_cache_hits
                .fetch_add(1, Ordering::Relaxed);
            *self
                .counters
                .tool_hit_counts
                .entry(norm_tool.clone())
                .or_insert(0) += 1;
            return ToolResultLookupOutcome {
                hit: true,
                tool_name: norm_tool,
                canonical_arguments,
                cache_key,
                namespace: rec.namespace,
                result: Some(rec.answer),
                cached_at_ms: Some(rec.created_at_ms),
                policy_blocked: false,
            };
        }
        ToolResultLookupOutcome {
            hit: false,
            tool_name: norm_tool,
            canonical_arguments,
            cache_key,
            namespace: primary_ns,
            result: None,
            cached_at_ms: None,
            policy_blocked: false,
        }
    }

    /// Store a canonicalized read-tool result into the cross-context tool-result cache
    /// (`POST /v1/edkvm/tools/store` and passive observation harvesting).
    #[allow(clippy::too_many_arguments)]
    pub async fn store_tool_result(
        &self,
        tool_name: &str,
        raw_arguments: &str,
        result_content: &str,
        tenant_id: Option<&str>,
        user_id: Option<&str>,
        shared: bool,
        ttl_secs: Option<f64>,
        config: &EdkvmConfig,
    ) -> ToolResultStoreOutcome {
        let norm_tool = tool_name.trim().to_ascii_lowercase();
        let (cache_key, canonical_arguments) =
            compute_tool_result_cache_key(&norm_tool, raw_arguments);
        let ns = Self::tool_result_namespace(tenant_id, user_id, shared, &norm_tool);

        if !config.enable_tool_result_cache {
            return ToolResultStoreOutcome {
                stored: false,
                tool_name: norm_tool,
                canonical_arguments,
                cache_key,
                namespace: ns,
                reason: Some("tool_result_cache_disabled".to_string()),
            };
        }
        if !is_single_tool_name_permitted(&norm_tool, config) {
            self.counters
                .tool_policy_blocked
                .fetch_add(1, Ordering::Relaxed);
            *self
                .counters
                .l2_write_rejected_counts
                .entry(L2WriteRejectionReason::ToolPolicyBlocked)
                .or_insert(0) += 1;
            return ToolResultStoreOutcome {
                stored: false,
                tool_name: norm_tool,
                canonical_arguments,
                cache_key,
                namespace: ns,
                reason: Some("tool_policy_blocked".to_string()),
            };
        }
        let trimmed_result = result_content.trim();
        if trimmed_result.is_empty() {
            return ToolResultStoreOutcome {
                stored: false,
                tool_name: norm_tool,
                canonical_arguments,
                cache_key,
                namespace: ns,
                reason: Some("empty_result".to_string()),
            };
        }
        if config.enable_pii_guard
            && (SecurityGuard::inspect_response(trimmed_result, config) != BypassReason::None
                || SecurityGuard::inspect_response(&canonical_arguments, config)
                    != BypassReason::None)
        {
            *self
                .counters
                .l2_write_rejected_counts
                .entry(L2WriteRejectionReason::ContainsPii)
                .or_insert(0) += 1;
            return ToolResultStoreOutcome {
                stored: false,
                tool_name: norm_tool,
                canonical_arguments,
                cache_key,
                namespace: ns,
                reason: Some("contains_pii".to_string()),
            };
        }

        let dim = self.embedder.dim().max(config.embed_vector_dim).max(1);
        let mut sentinel_emb = vec![0.0_f32; dim];
        sentinel_emb[0] = 1.0;
        let half_life_secs = ttl_secs
            .filter(|s| s.is_finite() && *s > 0.0)
            .unwrap_or_else(|| TemporalHalfLife::Medium.half_life_secs());
        let tier = if shared || user_id.is_none() {
            CacheTier::L2GlobalShared
        } else {
            CacheTier::L1Private
        };
        let lifecycle = self.storage.lifecycle_stats();
        let active_model_version = if lifecycle.active_model_version.trim().is_empty() {
            config.openai_model.clone()
        } else {
            lifecycle.active_model_version
        };
        let rec = CacheEntryRecord {
            key: cache_key.clone(),
            namespace: ns.clone(),
            tier,
            normalized_query: format!("{norm_tool}({canonical_arguments})"),
            answer: trimmed_result.to_string(),
            embedding: sentinel_emb,
            embed_model_id: config.effective_embed_model_id(),
            vector_dim: dim,
            sparse_weights: BTreeMap::new(),
            sparse_tokens: Vec::new(),
            half_life: TemporalHalfLife::Medium,
            half_life_secs,
            created_at_ms: current_epoch_ms(),
            knowledge_epoch: lifecycle.knowledge_epoch.max(1),
            model_version: active_model_version,
            prompt_tokens: estimate_tokens(&canonical_arguments),
            output_tokens: estimate_tokens(trimmed_result),
            symbolic_json: "{}".to_string(),
            tool_calls: None,
            finish_reason: Some("tool_result".to_string()),
        };
        let wal_rec = self.wal_target().is_some().then(|| rec.clone());
        let admitted = self.storage.put(rec).await;
        if admitted {
            self.counters
                .tool_result_cache_stores
                .fetch_add(1, Ordering::Relaxed);
            if let Some(record) = wal_rec {
                self.append_wal_record_if_enabled(SharedCacheWalOp::Put {
                    saved_at: current_epoch_ms(),
                    record: Box::new(record),
                })
                .await;
            }
        }
        ToolResultStoreOutcome {
            stored: admitted,
            tool_name: norm_tool,
            canonical_arguments,
            cache_key,
            namespace: ns,
            reason: (!admitted).then(|| "storage_evicted_or_rejected".to_string()),
        }
    }

    /// Passively harvest completed `(assistant.tool_calls -> role:tool)` pairs from an incoming
    /// Agent trajectory so read-tool outputs become reusable via `/v1/edkvm/tools/lookup`.
    async fn harvest_tool_observations(
        &self,
        scope: &RequestScope,
        upstream_context: Option<&UpstreamChatContext>,
        config: &EdkvmConfig,
    ) {
        if !config.enable_tool_result_cache {
            return;
        }
        let Some(ctx) = upstream_context else {
            return;
        };
        let observations = extract_completed_tool_observations(&ctx.messages);
        if observations.is_empty() {
            return;
        }
        let tenant_opt = (!scope.tenant_id.trim().is_empty()).then_some(scope.tenant_id.as_str());
        let user_opt = (!scope.user_id.trim().is_empty() && scope.user_id != "default")
            .then_some(scope.user_id.as_str());
        let shared = user_opt.is_none();
        for obs in observations {
            if !is_single_tool_name_permitted(&obs.tool_name, config) {
                continue;
            }
            let _ = self
                .store_tool_result(
                    &obs.tool_name,
                    &obs.canonical_args,
                    &obs.result_content,
                    tenant_opt,
                    user_opt,
                    shared,
                    None,
                    config,
                )
                .await;
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn try_lookup_exact_trajectory(
        &self,
        traj_ns: &str,
        traj_key: &str,
        prompt_tokens_est: usize,
        t0: Instant,
        tier: CacheTier,
        logical_namespace: &str,
        config: &EdkvmConfig,
    ) -> Option<SharedGatewayOutcome> {
        self.try_lookup_trajectory_with_stage(
            traj_ns,
            traj_key,
            prompt_tokens_est,
            t0,
            tier,
            logical_namespace,
            "HIT_TRAJECTORY_EXACT",
            config,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn try_lookup_trajectory_with_stage(
        &self,
        traj_ns: &str,
        traj_key: &str,
        prompt_tokens_est: usize,
        t0: Instant,
        tier: CacheTier,
        logical_namespace: &str,
        decision_stage: &'static str,
        config: &EdkvmConfig,
    ) -> Option<SharedGatewayOutcome> {
        let rec = self.storage.get_exact(traj_ns, traj_key).await?;
        let active_embed_id = config.effective_embed_model_id();
        if !rec.embed_model_id.is_empty() && rec.embed_model_id != active_embed_id {
            return None;
        }
        match tier {
            CacheTier::L1Private => {
                self.counters
                    .l1_private_hits
                    .fetch_add(1, Ordering::Relaxed);
            }
            CacheTier::L2GlobalShared => {
                self.counters.l2_global_hits.fetch_add(1, Ordering::Relaxed);
            }
            CacheTier::Bypass => {}
        }
        if decision_stage == "HIT_TOOL_SUFFIX_SYNTHESIS" {
            self.counters
                .tool_suffix_synthesis_hits
                .fetch_add(1, Ordering::Relaxed);
        }
        let out_est = rec.output_tokens.max(estimate_tokens(&rec.answer).max(4));
        let replayed_tools = rec
            .tool_calls
            .as_deref()
            .map(|tcs| rebind_fresh_tool_call_ids(tcs, current_epoch_ms()));
        let finish_reason = rec.finish_reason.clone().or_else(|| {
            if replayed_tools.is_some() {
                Some("tool_calls".to_string())
            } else {
                Some("stop".to_string())
            }
        });
        self.roi_gate
            .observe_output_tokens(logical_namespace, out_est);
        self.record_token_totals(prompt_tokens_est, out_est, 0, 0, t0);
        let latency_ms = round_n(t0.elapsed().as_secs_f64() * 1000.0, 2);
        Some(SharedGatewayOutcome {
            response_text: rec.answer,
            route: RouteTier::LocalDirect,
            cache_tier: tier,
            namespace: logical_namespace.to_string(),
            guard_reason: BypassReason::None,
            writeback_skipped: false,
            was_partial_hit: false,
            was_coalesced: false,
            was_decontextualized: false,
            dag_node_count: 1,
            dag_cached_nodes: 1,
            dag_miss_nodes: 0,
            similarity_score: 1.0,
            risk_score: 0.0,
            lambda_t: config.crc_risk_threshold,
            prompt_tokens_est,
            output_tokens_est: out_est,
            upstream_prompt_tokens: 0,
            upstream_output_tokens: 0,
            upstream_cached_tokens: 0,
            path_b_anchor_tokens: 0,
            tokens_saved_est: prompt_tokens_est + out_est,
            output_tokens_saved_est: out_est,
            latency_ms,
            middleware_overhead_ms: latency_ms,
            embed_ms: 0.0,
            rerank_ms: 0.0,
            upstream_ttft_ms: 0.0,
            upstream_total_ms: 0.0,
            tool_calls: replayed_tools,
            finish_reason,
            fail_open_triggered: false,
            decision_stage,
            reranker_triggered: false,
            reranker_score: None,
            roi_gate_bypassed: false,
            dag_decision: None,
            hit_storage_namespace: Some(rec.namespace),
            hit_key: Some(rec.key),
        })
    }

    /// Stage-0 Zero-Embed O(1) exact cache pre-check executed BEFORE calling remote ONNX embedding.
    ///
    /// Safety invariant:
    ///   - Only fires when `assessment.tier != CacheTier::Bypass` and `effective_query == raw_user_query`.
    ///   - Every entry stored in `self.storage` already passed `SecurityGuard`, `LatentProbes`, and
    ///     `WriteAdmissionGuard` on admission.
    ///   - `self.storage.get_exact` enforces `embed_model_id`, `vector_dim`, `knowledge_epoch`,
    ///     `model_version`, and `temporal_decay_weight >= 0.25`.
    ///   - Eliminates 25-80ms remote ONNX embedding latency on exact repeats (`embed_ms = 0.0`).
    #[allow(clippy::too_many_arguments)]
    async fn try_zero_embed_exact_hit(
        self: &Arc<Self>,
        assessment: &EpistemicAssessment,
        scope: &RequestScope,
        effective_query: &str,
        raw_user_query: &str,
        prompt_tokens_est: usize,
        t0: Instant,
        prior_embed_ms: f64,
        config: &EdkvmConfig,
        reference_qa: &Arc<BTreeMap<String, String>>,
    ) -> Option<SharedGatewayOutcome> {
        if assessment.tier == CacheTier::Bypass || effective_query != raw_user_query {
            return None;
        }
        if !self.storage_breaker.allow_call() {
            return None;
        }
        let key = canonical_cache_key(effective_query);
        let primary_ns = &assessment.effective_namespace;
        let atomic_ns = shared_atomic_namespace(scope);
        let allow_shared =
            Self::can_probe_shared_atomic(assessment, false, effective_query, config)
                && atomic_ns != *primary_ns;

        let hit_rec = if allow_shared {
            let (p_exact, s_exact) = tokio::join!(
                self.storage.get_exact(primary_ns, &key),
                self.storage.get_exact(&atomic_ns, &key)
            );
            p_exact.or(s_exact)?
        } else {
            self.storage.get_exact(primary_ns, &key).await?
        };
        self.storage_breaker.record_success();

        match assessment.tier {
            CacheTier::L1Private => {
                self.counters
                    .l1_private_hits
                    .fetch_add(1, Ordering::Relaxed);
            }
            CacheTier::L2GlobalShared => {
                self.counters.l2_global_hits.fetch_add(1, Ordering::Relaxed);
            }
            CacheTier::Bypass => {}
        }
        self.counters
            .zero_embed_exact_hits
            .fetch_add(1, Ordering::Relaxed);

        let out_est = hit_rec
            .output_tokens
            .max(estimate_tokens(&hit_rec.answer).max(4));
        self.roi_gate
            .observe_output_tokens(&assessment.effective_namespace, out_est);
        self.maybe_spawn_hit_shadow_audit(
            &assessment.effective_namespace,
            HitRoutePath::FastNoCe,
            0.0,
            effective_query,
            &hit_rec.answer,
            config,
            reference_qa,
        );
        self.record_token_totals(prompt_tokens_est, out_est, 0, 0, t0);
        let latency_ms = round_n(t0.elapsed().as_secs_f64() * 1000.0, 2);
        let replayed_tool_calls = hit_rec
            .tool_calls
            .as_deref()
            .map(|tcs| rebind_fresh_tool_call_ids(tcs, current_epoch_ms()));
        let replayed_finish = hit_rec.finish_reason.clone().or_else(|| {
            if replayed_tool_calls.is_some() {
                Some("tool_calls".to_string())
            } else {
                Some("stop".to_string())
            }
        });

        Some(SharedGatewayOutcome {
            response_text: hit_rec.answer,
            route: RouteTier::LocalDirect,
            cache_tier: assessment.tier,
            namespace: assessment.effective_namespace.clone(),
            guard_reason: BypassReason::None,
            writeback_skipped: false,
            was_partial_hit: false,
            was_coalesced: false,
            was_decontextualized: assessment.was_decontextualized,
            dag_node_count: 1,
            dag_cached_nodes: 1,
            dag_miss_nodes: 0,
            similarity_score: 1.0,
            risk_score: 0.0,
            lambda_t: config.crc_fast_risk_threshold,
            prompt_tokens_est,
            output_tokens_est: out_est,
            upstream_prompt_tokens: 0,
            upstream_output_tokens: 0,
            upstream_cached_tokens: 0,
            path_b_anchor_tokens: 0,
            tokens_saved_est: prompt_tokens_est + out_est,
            output_tokens_saved_est: out_est,
            latency_ms,
            middleware_overhead_ms: latency_ms,
            embed_ms: round_n(prior_embed_ms, 2),
            rerank_ms: 0.0,
            upstream_ttft_ms: 0.0,
            upstream_total_ms: 0.0,
            tool_calls: replayed_tool_calls,
            finish_reason: replayed_finish,
            fail_open_triggered: false,
            decision_stage: "HIT_EXACT_ZERO_EMBED",
            reranker_triggered: false,
            reranker_score: None,
            roi_gate_bypassed: false,
            dag_decision: None,
            hit_storage_namespace: Some(hit_rec.namespace),
            hit_key: Some(hit_rec.key),
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn store_exact_trajectory(
        &self,
        traj_ns: &str,
        traj_key: &str,
        tier: CacheTier,
        half_life: crate::pipeline::epistemic::TemporalHalfLife,
        half_life_secs: f64,
        query: &str,
        answer: &str,
        finish_reason: Option<&str>,
        has_tool_calls: bool,
        tool_calls: Option<&[serde_json::Value]>,
        expects_json: bool,
        model_version: &str,
        prompt_tokens: usize,
        output_tokens: usize,
        config: &EdkvmConfig,
    ) -> bool {
        if tier == CacheTier::Bypass {
            return false;
        }
        match WriteAdmissionGuard::evaluate(
            answer,
            finish_reason,
            has_tool_calls,
            expects_json,
            config,
        ) {
            WriteAdmissionVerdict::Admitted => {}
            WriteAdmissionVerdict::Rejected(reason) => {
                *self
                    .counters
                    .l2_write_rejected_counts
                    .entry(reason)
                    .or_insert(0) += 1;
                return false;
            }
        }
        if let Some(tcs) = tool_calls.filter(|s| !s.is_empty()) {
            if !WriteAdmissionGuard::is_tool_calls_permitted(tcs, config) {
                self.counters
                    .tool_policy_blocked
                    .fetch_add(1, Ordering::Relaxed);
                *self
                    .counters
                    .l2_write_rejected_counts
                    .entry(L2WriteRejectionReason::ToolPolicyBlocked)
                    .or_insert(0) += 1;
                return false;
            }
            if config.enable_pii_guard {
                let serialized_tools = tool_calls_pii_payload(tcs);
                if SecurityGuard::inspect_response(&serialized_tools, config) != BypassReason::None
                {
                    *self
                        .counters
                        .l2_write_rejected_counts
                        .entry(L2WriteRejectionReason::ContainsPii)
                        .or_insert(0) += 1;
                    return false;
                }
            }
        }
        let dim = self.embedder.dim().max(config.embed_vector_dim).max(1);
        let mut sentinel_emb = vec![0.0_f32; dim];
        sentinel_emb[0] = 1.0;
        let rec = CacheEntryRecord {
            key: traj_key.to_string(),
            namespace: traj_ns.to_string(),
            tier,
            normalized_query: query.trim().to_string(),
            answer: answer.to_string(),
            embedding: sentinel_emb,
            embed_model_id: config.effective_embed_model_id(),
            vector_dim: dim,
            sparse_weights: BTreeMap::new(),
            sparse_tokens: Vec::new(),
            half_life,
            half_life_secs,
            created_at_ms: current_epoch_ms(),
            knowledge_epoch: self.storage.lifecycle_stats().knowledge_epoch.max(1),
            model_version: model_version.to_string(),
            prompt_tokens,
            output_tokens,
            symbolic_json: "{}".to_string(),
            tool_calls: tool_calls.filter(|s| !s.is_empty()).map(|s| s.to_vec()),
            finish_reason: finish_reason.map(str::to_string),
        };
        let wal_rec = self.wal_target().is_some().then(|| rec.clone());
        let admitted = self.storage.put(rec).await;
        if admitted {
            if let Some(record) = wal_rec {
                self.append_wal_record_if_enabled(SharedCacheWalOp::Put {
                    saved_at: current_epoch_ms(),
                    record: Box::new(record),
                })
                .await;
            }
        }
        admitted
    }

    async fn maybe_promote_topic_switch_assessment(
        &self,
        raw_query: &str,
        scope: &RequestScope,
        config: &EdkvmConfig,
        assessment: &mut EpistemicAssessment,
    ) -> f64 {
        if scope.has_tool_messages
            || assessment.tier != CacheTier::L1Private
            || assessment.needs_context_disambiguation()
            || !config.enable_l2_global_sharing
        {
            return 0.0;
        }
        let q_trimmed = raw_query.trim();
        if q_trimmed.chars().count() < 6 {
            return 0.0;
        }
        let Some(ctx) = scope.multi_turn_context.as_deref() else {
            return 0.0;
        };
        let last_turn = ctx
            .rsplit(" | ")
            .next()
            .map(str::trim)
            .unwrap_or("")
            .trim_start_matches("user:")
            .trim_start_matches("assistant:")
            .trim_start_matches("tool:")
            .trim();
        if last_turn.is_empty() {
            return 0.0;
        }
        let tail_ctx: String = last_turn
            .chars()
            .rev()
            .take(220)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        let batch_inputs = vec![q_trimmed.to_string(), tail_ctx];
        let (embs, _, emb_ms) = self
            .embed_hybrid_batch_fail_open(&batch_inputs, config)
            .await;
        if embs.len() == 2 {
            let topic_cos = cosine_sim_f32(&embs[0].dense, &embs[1].dense);
            if topic_cos < 0.45 {
                assessment.tier = CacheTier::L2GlobalShared;
                assessment.content_key_query = q_trimmed.to_string();
                assessment.contextualized_query = None;
                assessment.effective_namespace = shared_atomic_namespace(scope);
                assessment.was_decontextualized = true;
                assessment.taint_reason = None;
            }
        }
        emb_ms
    }

    fn resolve_eval_delta_prompt(&self, delta_prompt: &str) -> Option<String> {
        let candidate_tail = if let Some((_, tail)) = delta_prompt.split_once("\n\n") {
            if delta_prompt
                .trim_start()
                .starts_with("[Read-Only Context Anchors]:")
            {
                Some(tail.trim())
            } else {
                None
            }
        } else {
            None
        }
        .or_else(|| {
            delta_prompt
                .split_once("unanswered question concisely:\n")
                .map(|(_, t)| t.trim())
        });

        if let Some(q) = candidate_tail {
            if let Some(ans) = self
                .eval_oracle_map
                .get(&canonical_cache_key(q))
                .or_else(|| self.eval_oracle_map.get(&alphanumeric_cache_key(q)))
            {
                return Some(ans.value().answer.clone());
            }
        }

        let multi_tail = candidate_tail.or_else(|| {
            delta_prompt
                .split_once("preserving numbering:\n")
                .map(|(_, t)| t.trim())
        });
        if let Some(tail) = multi_tail {
            let mut lines = Vec::new();
            let mut matched = 0_usize;
            for (idx, line) in tail.lines().enumerate() {
                let stripped = line.trim().trim_start_matches(|c: char| {
                    c.is_ascii_digit() || c == '.' || c == ')' || c == ' '
                });
                if stripped.is_empty() {
                    continue;
                }
                if let Some(ans) = self
                    .eval_oracle_map
                    .get(&canonical_cache_key(stripped))
                    .or_else(|| self.eval_oracle_map.get(&alphanumeric_cache_key(stripped)))
                {
                    lines.push(format!("{}. {}", idx + 1, ans.value().answer));
                    matched += 1;
                }
            }
            if matched > 0 {
                return Some(lines.join("\n"));
            }
        }
        None
    }

    /// Spawn a detached `SemanticSingleflight` Leader task decoupled from the triggering HTTP handler.
    /// Monitors `guard.receiver_count()` so dropping the Leader HTTP client mid-stream NEVER aborts
    /// surviving Followers or cache writeback; cancels upstream only when `receiver_count() == 0`
    /// and `singleflight_keepalive_on_zero_receivers == false`.
    #[allow(clippy::too_many_arguments)]
    fn spawn_detached_singleflight_leader(
        self: &Arc<Self>,
        guard: crate::pipeline::singleflight::LeaderGuard,
        upstream_prompt: String,
        upstream_context: Option<UpstreamChatContext>,
        config: EdkvmConfig,
        reference_qa: Arc<BTreeMap<String, String>>,
        writeback_ctx: Option<DetachedWritebackContext>,
    ) {
        let gw = Arc::clone(self);
        tokio::spawn(async move {
            let keepalive = config.singleflight_keepalive_on_zero_receivers;
            let delay = gw.eval_oracle_delay_ms.load(Ordering::Relaxed);

            // Fast path: if eval_oracle_map has an entry AND simulated delay > 0, stream it in 4
            // incremental chunks while checking `receiver_count()` so mid-stream Leader drop
            // fault-injection tests can drop the Leader HTTP future after receiving Chunk 1!
            let resolved: EdkvmResult<UpstreamCallResult> = if delay > 0
                && !gw.eval_oracle_map.is_empty()
            {
                let key = canonical_cache_key(&upstream_prompt);
                let alt = alphanumeric_cache_key(&upstream_prompt);
                let maybe_entry = gw
                    .eval_oracle_map
                    .get(&key)
                    .or_else(|| gw.eval_oracle_map.get(&alt))
                    .map(|e| e.value().clone());
                if let Some(entry) = maybe_entry {
                    gw.counters.upstream_calls.fetch_add(1, Ordering::Relaxed);
                    let chars: Vec<char> = entry.answer.chars().collect();
                    let n_chunks = 4_usize;
                    let step_ms = (delay / n_chunks as u64).max(10);
                    let chunk_len = chars.len().div_ceil(n_chunks).max(1);
                    let mut cancelled = false;
                    for (ci, chunk) in chars.chunks(chunk_len).enumerate() {
                        if guard.receiver_count() == 0 && !keepalive {
                            cancelled = true;
                            break;
                        }
                        if ci > 0 {
                            tokio::time::sleep(Duration::from_millis(step_ms)).await;
                        }
                        if guard.receiver_count() == 0 && !keepalive {
                            cancelled = true;
                            break;
                        }
                        let piece: String = chunk.iter().collect();
                        guard.send_chunk(piece);
                    }
                    if cancelled {
                        guard.complete_err("all singleflight subscribers disconnected".to_string());
                        return;
                    }
                    let ptok =
                        estimate_chat_context_tokens(&upstream_prompt, upstream_context.as_ref())
                            .max(6);
                    let otok = estimate_tokens(&entry.answer).max(4);
                    Ok(UpstreamCallResult {
                        answer: entry.answer,
                        prompt_tokens: ptok,
                        output_tokens: otok,
                        finish_reason: entry.finish_reason,
                        tool_calls: entry.tool_calls,
                        upstream_cached_tokens: 0,
                        upstream_ttft_ms: step_ms as f64,
                        upstream_total_ms: delay as f64,
                    })
                } else {
                    gw.call_upstream_oracle(
                        &upstream_prompt,
                        upstream_context.as_ref(),
                        &config,
                        &reference_qa,
                    )
                    .await
                }
            } else {
                let (chunk_tx, mut chunk_rx) = tokio::sync::mpsc::unbounded_channel::<String>();
                let relay_guard = &guard;
                let oracle_fut = gw.call_upstream_oracle_stream(
                    &upstream_prompt,
                    upstream_context.as_ref(),
                    &config,
                    &reference_qa,
                    chunk_tx,
                );
                let relay_fut = async move {
                    while let Some(piece) = chunk_rx.recv().await {
                        if relay_guard.receiver_count() == 0 && !keepalive {
                            return false;
                        }
                        relay_guard.send_chunk(piece);
                    }
                    true
                };
                let (res, keep_going) = tokio::join!(oracle_fut, relay_fut);
                if !keep_going && !keepalive {
                    guard.complete_err("all singleflight subscribers disconnected".to_string());
                    return;
                }
                res
            };

            match resolved {
                Ok(res) => {
                    if guard.receiver_count() == 0 && !keepalive {
                        guard.complete_err("all singleflight subscribers disconnected".to_string());
                        return;
                    }
                    let out_est = estimate_tokens(&res.answer).max(res.output_tokens).max(4);
                    let has_tools = res.tool_calls.as_ref().is_some_and(|tc| !tc.is_empty());
                    let fallback_model = config.openai_model.clone();
                    let (wb_admitted, sf_model) = if let Some(wb) = writeback_ctx {
                        let mv = wb.model_version.clone();
                        let atomic_ok = if wb.write_atomic {
                            let (ok, _) = gw
                                .store_atomic_with_shared_mirror(
                                    &wb.assessment,
                                    wb.shared_atomic_ns.as_deref(),
                                    true,
                                    &wb.effective_query,
                                    &res.answer,
                                    res.finish_reason.as_deref(),
                                    has_tools,
                                    res.tool_calls.as_deref(),
                                    wb.expects_json,
                                    wb.embedding,
                                    wb.sparse_weights,
                                    &wb.fp,
                                    &mv,
                                    res.prompt_tokens,
                                    out_est,
                                    &config,
                                )
                                .await;
                            ok
                        } else {
                            false
                        };
                        let traj_ok = if let Some((ref t_ns, ref t_key)) = wb.trajectory_target {
                            gw.store_exact_trajectory(
                                t_ns,
                                t_key,
                                wb.assessment.tier,
                                wb.assessment.half_life,
                                wb.assessment.half_life_secs,
                                &wb.effective_query,
                                &res.answer,
                                res.finish_reason.as_deref(),
                                has_tools,
                                res.tool_calls.as_deref(),
                                wb.expects_json,
                                &mv,
                                res.prompt_tokens,
                                out_est,
                                &config,
                            )
                            .await
                        } else {
                            false
                        };
                        let suffix_ok =
                            if let Some((ref s_ns, ref s_key)) = wb.suffix_trajectory_target {
                                gw.store_exact_trajectory(
                                    s_ns,
                                    s_key,
                                    wb.assessment.tier,
                                    wb.assessment.half_life,
                                    wb.assessment.half_life_secs,
                                    &wb.effective_query,
                                    &res.answer,
                                    res.finish_reason.as_deref(),
                                    has_tools,
                                    res.tool_calls.as_deref(),
                                    wb.expects_json,
                                    &mv,
                                    res.prompt_tokens,
                                    out_est,
                                    &config,
                                )
                                .await
                            } else {
                                false
                            };
                        let traj_ok = traj_ok || suffix_ok;
                        if let Some(ref nm) = wb.near_miss {
                            gw.run_counterfactual_near_miss_audit(
                                &wb.assessment.effective_namespace,
                                nm,
                                &res.answer,
                                &config,
                            );
                        }
                        if (atomic_ok || traj_ok) && !has_tools {
                            if let Some(atom_ctx) = wb.atomize_dag {
                                gw.spawn_background_atomize(
                                    atom_ctx,
                                    res.answer.clone(),
                                    config.clone(),
                                );
                            }
                        }
                        gw.roi_gate
                            .observe_output_tokens(&wb.assessment.effective_namespace, out_est);
                        (atomic_ok || traj_ok, mv)
                    } else {
                        (false, fallback_model)
                    };
                    guard.complete_ok(SingleflightPayload {
                        answer: res.answer,
                        prompt_tokens: res.prompt_tokens,
                        output_tokens: res.output_tokens,
                        model: sf_model,
                        finish_reason: res.finish_reason,
                        tool_calls: res.tool_calls,
                        writeback_admitted: wb_admitted,
                        upstream_cached_tokens: res.upstream_cached_tokens,
                        upstream_ttft_ms: res.upstream_ttft_ms,
                        upstream_total_ms: res.upstream_total_ms,
                    });
                }
                Err(err) => {
                    guard.complete_err(err.to_string());
                }
            }
        });
    }

    /// Spawn a background task to atomize a full compound Oracle response into reusable L1/L2
    /// sub-clauses while strictly skipping volatile/PII nodes.
    fn spawn_background_atomize(
        self: &Arc<Self>,
        atom_ctx: DetachedAtomizeContext,
        answer: String,
        config: EdkvmConfig,
    ) {
        let atoms = atomize_full_response(&atom_ctx.dag, &answer);
        if atoms.is_empty() {
            return;
        }
        let gw = Arc::clone(self);
        tokio::spawn(async move {
            let mut safe_atoms = Vec::new();
            for (idx, (aq, aa)) in atoms.into_iter().enumerate() {
                if atom_ctx.node_volatile.get(idx).copied().unwrap_or(false) {
                    continue;
                }
                safe_atoms.push((aq, aa));
            }
            if safe_atoms.is_empty() {
                return;
            }
            let queries: Vec<String> = safe_atoms.iter().map(|(q, _)| q.clone()).collect();
            let (hybrids, _, _) = gw.embed_hybrid_batch_fail_open(&queries, &config).await;
            for ((aq, aa), ahybrid) in safe_atoms.into_iter().zip(hybrids) {
                if let Some(ps) = gw.probes.score_query(&ahybrid.dense) {
                    if (config.enable_pii_guard && ps.is_pii)
                        || (config.bypass_volatile_intents && ps.is_volatile)
                    {
                        continue;
                    }
                }
                let afp = extract_symbolic_fingerprint_with_sparse(&aq, ahybrid.sparse_tokens);
                let ap_tok = estimate_tokens(&aq).max(6);
                let aa_tok = estimate_tokens(&aa).max(4);
                let share_atom = SharedKvGateway::can_probe_shared_atomic(
                    &atom_ctx.assessment,
                    false,
                    &aq,
                    &config,
                );
                let (primary_ok, shared_ok) = gw
                    .store_atomic_with_shared_mirror(
                        &atom_ctx.assessment,
                        share_atom.then_some(atom_ctx.atomic_ns.as_str()),
                        false,
                        &aq,
                        &aa,
                        Some("stop"),
                        false,
                        None,
                        atom_ctx.expects_json,
                        ahybrid.dense,
                        ahybrid.sparse,
                        &afp,
                        &atom_ctx.model_version,
                        ap_tok,
                        aa_tok,
                        &config,
                    )
                    .await;
                if primary_ok || shared_ok {
                    gw.counters
                        .dag_atomized_entries
                        .fetch_add(1, Ordering::Relaxed);
                }
            }
        });
    }

    /// Spawn a dedicated live SSE upstream stream without singleflight coalescing (used for
    /// Bypass, LatentProbe bypass, budget fail-open, non-singleflight misses, and prefix-safe
    /// tool partial-hit streaming so `stream: true` NEVER degrades into blocking fake-streaming).
    #[allow(clippy::too_many_arguments)]
    fn spawn_direct_live_stream(
        self: &Arc<Self>,
        upstream_prompt: String,
        upstream_context: Option<UpstreamChatContext>,
        config: EdkvmConfig,
        reference_qa: Arc<BTreeMap<String, String>>,
        writeback_ctx: Option<DetachedWritebackContext>,
        prefill_chunks: Vec<String>,
        route: RouteTier,
        cache_tier: CacheTier,
        namespace: String,
        guard_reason: BypassReason,
        decision_stage: &'static str,
        writeback_skipped: bool,
        was_partial_hit: bool,
        was_decontextualized: bool,
        fail_open_triggered: bool,
        reranker_triggered: bool,
        reranker_score: Option<f64>,
        dag_node_count: usize,
        dag_cached_nodes: usize,
        dag_miss_nodes: usize,
        dag_decision: Option<&'static str>,
        risk_score: f64,
        lambda_t: f64,
        prompt_tokens_est: usize,
        middleware_overhead_ms: f64,
        embed_ms: f64,
        rerank_ms: f64,
        include_usage: bool,
    ) -> SharedStreamSubscription {
        let (tx, rx) = tokio::sync::broadcast::channel::<SingleflightEvent>(128);
        let gw = Arc::clone(self);
        let prefill_joined = prefill_chunks.concat();
        let keepalive = config.singleflight_keepalive_on_zero_receivers;
        let fallback_model = upstream_context
            .as_ref()
            .and_then(|c| c.model.clone())
            .filter(|m| !m.trim().is_empty())
            .unwrap_or_else(|| config.openai_model.clone());
        tokio::spawn(async move {
            let (chunk_tx, mut chunk_rx) = tokio::sync::mpsc::unbounded_channel::<String>();
            let tx_relay = tx.clone();
            let oracle_fut = gw.call_upstream_oracle_stream(
                &upstream_prompt,
                upstream_context.as_ref(),
                &config,
                &reference_qa,
                chunk_tx,
            );
            let relay_fut = async move {
                while let Some(piece) = chunk_rx.recv().await {
                    if tx_relay.receiver_count() == 0 && !keepalive {
                        return false;
                    }
                    let _ = tx_relay.send(SingleflightEvent::Chunk(piece));
                }
                true
            };
            let (res, _) = tokio::join!(oracle_fut, relay_fut);
            match res {
                Ok(up) => {
                    let has_tools = up.tool_calls.as_ref().is_some_and(|tc| !tc.is_empty());
                    let full_wb_answer = if !prefill_joined.is_empty() && !has_tools {
                        format!("{prefill_joined}{}", up.answer)
                    } else {
                        up.answer.clone()
                    };
                    let out_est = estimate_tokens(&up.answer).max(up.output_tokens).max(4);
                    let full_out_est = estimate_tokens(&full_wb_answer).max(out_est);
                    let mut wb_admitted = false;
                    let mut sf_model = fallback_model;
                    if let Some(wb) = writeback_ctx {
                        sf_model = wb.model_version.clone();
                        let atomic_ok = if wb.write_atomic {
                            let (ok, _) = gw
                                .store_atomic_with_shared_mirror(
                                    &wb.assessment,
                                    wb.shared_atomic_ns.as_deref(),
                                    true,
                                    &wb.effective_query,
                                    &full_wb_answer,
                                    up.finish_reason.as_deref(),
                                    has_tools,
                                    up.tool_calls.as_deref(),
                                    wb.expects_json,
                                    wb.embedding,
                                    wb.sparse_weights,
                                    &wb.fp,
                                    &sf_model,
                                    up.prompt_tokens,
                                    full_out_est,
                                    &config,
                                )
                                .await;
                            ok
                        } else {
                            false
                        };
                        let traj_ok = if let Some((ref t_ns, ref t_key)) = wb.trajectory_target {
                            gw.store_exact_trajectory(
                                t_ns,
                                t_key,
                                wb.assessment.tier,
                                wb.assessment.half_life,
                                wb.assessment.half_life_secs,
                                &wb.effective_query,
                                &full_wb_answer,
                                up.finish_reason.as_deref(),
                                has_tools,
                                up.tool_calls.as_deref(),
                                wb.expects_json,
                                &sf_model,
                                up.prompt_tokens,
                                full_out_est,
                                &config,
                            )
                            .await
                        } else {
                            false
                        };
                        let suffix_ok =
                            if let Some((ref s_ns, ref s_key)) = wb.suffix_trajectory_target {
                                gw.store_exact_trajectory(
                                    s_ns,
                                    s_key,
                                    wb.assessment.tier,
                                    wb.assessment.half_life,
                                    wb.assessment.half_life_secs,
                                    &wb.effective_query,
                                    &full_wb_answer,
                                    up.finish_reason.as_deref(),
                                    has_tools,
                                    up.tool_calls.as_deref(),
                                    wb.expects_json,
                                    &sf_model,
                                    up.prompt_tokens,
                                    full_out_est,
                                    &config,
                                )
                                .await
                            } else {
                                false
                            };
                        let traj_ok = traj_ok || suffix_ok;
                        if let Some(ref nm) = wb.near_miss {
                            gw.run_counterfactual_near_miss_audit(
                                &wb.assessment.effective_namespace,
                                nm,
                                &full_wb_answer,
                                &config,
                            );
                        }
                        if (atomic_ok || traj_ok) && !has_tools {
                            if let Some(atom_ctx) = wb.atomize_dag {
                                gw.spawn_background_atomize(
                                    atom_ctx,
                                    full_wb_answer,
                                    config.clone(),
                                );
                            }
                        }
                        gw.roi_gate
                            .observe_output_tokens(&wb.assessment.effective_namespace, out_est);
                        wb_admitted = atomic_ok || traj_ok;
                    }
                    let _ = tx.send(SingleflightEvent::Complete(SingleflightPayload {
                        answer: up.answer,
                        prompt_tokens: up.prompt_tokens,
                        output_tokens: up.output_tokens,
                        model: sf_model,
                        finish_reason: up.finish_reason,
                        tool_calls: up.tool_calls,
                        writeback_admitted: wb_admitted,
                        upstream_cached_tokens: up.upstream_cached_tokens,
                        upstream_ttft_ms: up.upstream_ttft_ms,
                        upstream_total_ms: up.upstream_total_ms,
                    }));
                }
                Err(err) => {
                    let _ = tx.send(SingleflightEvent::Error(err.to_string()));
                }
            }
        });
        SharedStreamSubscription {
            prefill_chunks,
            rx,
            route,
            cache_tier,
            namespace,
            guard_reason,
            decision_stage,
            writeback_skipped,
            was_partial_hit,
            was_coalesced: false,
            was_decontextualized,
            fail_open_triggered,
            reranker_triggered,
            reranker_score,
            dag_node_count,
            dag_cached_nodes,
            dag_miss_nodes,
            dag_decision,
            risk_score,
            lambda_t,
            prompt_tokens_est,
            middleware_overhead_ms,
            embed_ms,
            rerank_ms,
            include_usage,
            singleflight: Arc::clone(&self.singleflight),
        }
    }

    /// Execute an atomic miss through Detached Semantic Singleflight so concurrent paraphrased
    /// requests across different users trigger only 1 upstream call, and dropping the triggering
    /// Leader HTTP client never kills surviving Followers or L2 cache writeback.
    #[allow(clippy::too_many_arguments)]
    async fn resolve_with_singleflight(
        self: &Arc<Self>,
        assessment: &EpistemicAssessment,
        query: &str,
        upstream_prompt: &str,
        embedding: &[f32],
        fp: &SymbolicFingerprint,
        upstream_context: Option<&UpstreamChatContext>,
        config: &EdkvmConfig,
        reference_qa: &Arc<BTreeMap<String, String>>,
        writeback_ctx: Option<DetachedWritebackContext>,
    ) -> EdkvmResult<(UpstreamCallResult, bool, bool)> {
        if !config.enable_semantic_singleflight || assessment.tier == CacheTier::Bypass {
            let res = self
                .call_upstream_oracle(upstream_prompt, upstream_context, config, reference_qa)
                .await?;
            let has_tools = res.tool_calls.as_ref().is_some_and(|tc| !tc.is_empty());
            let wb_ok = if let Some(wb) = writeback_ctx {
                let atomic_ok = if wb.write_atomic {
                    let (ok, _) = self
                        .store_atomic_with_shared_mirror(
                            &wb.assessment,
                            wb.shared_atomic_ns.as_deref(),
                            true,
                            &wb.effective_query,
                            &res.answer,
                            res.finish_reason.as_deref(),
                            has_tools,
                            res.tool_calls.as_deref(),
                            wb.expects_json,
                            wb.embedding,
                            wb.sparse_weights,
                            &wb.fp,
                            &wb.model_version,
                            res.prompt_tokens,
                            res.output_tokens,
                            config,
                        )
                        .await;
                    ok
                } else {
                    false
                };
                let traj_ok = if let Some((ref t_ns, ref t_key)) = wb.trajectory_target {
                    self.store_exact_trajectory(
                        t_ns,
                        t_key,
                        wb.assessment.tier,
                        wb.assessment.half_life,
                        wb.assessment.half_life_secs,
                        &wb.effective_query,
                        &res.answer,
                        res.finish_reason.as_deref(),
                        has_tools,
                        res.tool_calls.as_deref(),
                        wb.expects_json,
                        &wb.model_version,
                        res.prompt_tokens,
                        res.output_tokens,
                        config,
                    )
                    .await
                } else {
                    false
                };
                let suffix_ok = if let Some((ref s_ns, ref s_key)) = wb.suffix_trajectory_target {
                    self.store_exact_trajectory(
                        s_ns,
                        s_key,
                        wb.assessment.tier,
                        wb.assessment.half_life,
                        wb.assessment.half_life_secs,
                        &wb.effective_query,
                        &res.answer,
                        res.finish_reason.as_deref(),
                        has_tools,
                        res.tool_calls.as_deref(),
                        wb.expects_json,
                        &wb.model_version,
                        res.prompt_tokens,
                        res.output_tokens,
                        config,
                    )
                    .await
                } else {
                    false
                };
                let traj_ok = traj_ok || suffix_ok;
                if let Some(ref nm) = wb.near_miss {
                    self.run_counterfactual_near_miss_audit(
                        &wb.assessment.effective_namespace,
                        nm,
                        &res.answer,
                        config,
                    );
                }
                atomic_ok || traj_ok
            } else {
                false
            };
            return Ok((res, false, wb_ok));
        }

        let bucket_key = SemanticSingleflight::compute_lsh_bucket_key(
            &assessment.effective_namespace,
            embedding,
            u64::from(fp.polarity_mask),
            fp.numeric_sig,
        );
        let sym_hash = fnv1a32(&format!(
            "{}::{:?}::{:?}",
            fp.numeric_sig, fp.math_operators, fp.numbers
        )) as u64;
        let sig = InFlightSignature {
            bucket_key,
            canonical_query: canonical_cache_key(query),
            embedding: embedding.to_vec(),
            symbolic_hash: sym_hash,
        };
        let sf_thresh = config.l2_similarity_threshold.max(0.86);
        let q_vec = embedding.to_vec();

        match self.singleflight.acquire(sig, |leader| {
            leader.symbolic_hash == sym_hash
                && cosine_sim_f32(&leader.embedding, &q_vec) >= sf_thresh
        }) {
            FlightTicket::Leader(guard, rx) => {
                self.spawn_detached_singleflight_leader(
                    guard,
                    upstream_prompt.to_string(),
                    upstream_context.cloned(),
                    config.clone(),
                    Arc::clone(reference_qa),
                    writeback_ctx,
                );
                let payload = await_singleflight_completion(rx).await.map_err(|e| {
                    crate::domain::EdkvmError::Internal(format!("singleflight leader failed: {e}"))
                })?;
                Ok((
                    UpstreamCallResult {
                        answer: payload.answer,
                        prompt_tokens: payload.prompt_tokens,
                        output_tokens: payload.output_tokens,
                        finish_reason: payload.finish_reason,
                        tool_calls: payload.tool_calls,
                        upstream_cached_tokens: payload.upstream_cached_tokens,
                        upstream_ttft_ms: payload.upstream_ttft_ms,
                        upstream_total_ms: payload.upstream_total_ms,
                    },
                    false,
                    payload.writeback_admitted,
                ))
            }
            FlightTicket::Follower(_, rx) => match await_singleflight_completion(rx).await {
                Ok(payload) => {
                    self.singleflight
                        .record_saved_tokens(payload.prompt_tokens + payload.output_tokens);
                    Ok((
                        UpstreamCallResult {
                            answer: payload.answer,
                            prompt_tokens: 0,
                            output_tokens: 0,
                            finish_reason: payload.finish_reason,
                            tool_calls: payload.tool_calls,
                            upstream_cached_tokens: 0,
                            upstream_ttft_ms: 0.0,
                            upstream_total_ms: 0.0,
                        },
                        true,
                        payload.writeback_admitted,
                    ))
                }
                Err(_) => {
                    self.counters
                        .fail_open_fallbacks
                        .fetch_add(1, Ordering::Relaxed);
                    let res = self
                        .call_upstream_oracle(
                            upstream_prompt,
                            upstream_context,
                            config,
                            reference_qa,
                        )
                        .await?;
                    Ok((res, false, false))
                }
            },
        }
    }

    fn can_probe_shared_atomic(
        assessment: &EpistemicAssessment,
        has_predecessors: bool,
        _resolved_q: &str,
        config: &EdkvmConfig,
    ) -> bool {
        if !config.enable_l2_global_sharing {
            return false;
        }
        match assessment.tier {
            CacheTier::L2GlobalShared => true,
            CacheTier::L1Private => !has_predecessors,
            CacheTier::Bypass => false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn lookup_atomic_with_shared_fallback(
        &self,
        assessment: &EpistemicAssessment,
        scope: &RequestScope,
        query: &str,
        embedding: &[f32],
        query_sparse: &BTreeMap<String, f32>,
        fp: &SymbolicFingerprint,
        input_tokens: usize,
        has_predecessors: bool,
        config: &EdkvmConfig,
        record_metrics: bool,
        diag_zero_floor: bool,
    ) -> (AtomicLookupOutcome, String) {
        let primary_ns = &assessment.effective_namespace;
        let atomic_ns = shared_atomic_namespace(scope);
        let active_model = scope.active_model_label().unwrap_or(&config.openai_model);
        let allow_shared =
            Self::can_probe_shared_atomic(assessment, has_predecessors, query, config)
                && atomic_ns != *primary_ns;

        // Fast-path Stage-0 concurrent exact probe across L1 + L2 before any vector or CE work.
        if allow_shared && self.storage_breaker.allow_call() {
            let key = canonical_cache_key(query);
            let (p_exact, s_exact) = tokio::join!(
                self.storage.get_exact(primary_ns, &key),
                self.storage.get_exact(&atomic_ns, &key)
            );
            if let Some(exact) = p_exact {
                self.storage_breaker.record_success();
                let exact_q = exact.normalized_query.clone();
                return (
                    AtomicLookupOutcome {
                        hit: Some((exact, 1.0, 0.0)),
                        hit_path: HitRoutePath::FastNoCe,
                        decision_stage: "HIT_EXACT",
                        reranker_triggered: false,
                        reranker_score: None,
                        rerank_ms: 0.0,
                        roi_gate_bypassed: false,
                        best_fused_risk: 0.0,
                        active_lambda: config.crc_fast_risk_threshold,
                        top1_sim: 1.0,
                        top1_candidate_query: Some(exact_q),
                        near_miss: None,
                    },
                    primary_ns.clone(),
                );
            }
            if let Some(exact) = s_exact {
                self.storage_breaker.record_success();
                let exact_q = exact.normalized_query.clone();
                return (
                    AtomicLookupOutcome {
                        hit: Some((exact, 1.0, 0.0)),
                        hit_path: HitRoutePath::FastNoCe,
                        decision_stage: "HIT_EXACT",
                        reranker_triggered: false,
                        reranker_score: None,
                        rerank_ms: 0.0,
                        roi_gate_bypassed: false,
                        best_fused_risk: 0.0,
                        active_lambda: config.crc_fast_risk_threshold,
                        top1_sim: 1.0,
                        top1_candidate_query: Some(exact_q),
                        near_miss: None,
                    },
                    atomic_ns,
                );
            }
        }

        let mut scored_ce_queries = std::collections::HashSet::new();
        let primary_out = self
            .lookup_atomic_with_options(
                primary_ns,
                query,
                embedding,
                query_sparse,
                fp,
                input_tokens,
                active_model,
                config,
                record_metrics && !allow_shared,
                diag_zero_floor,
                &mut scored_ce_queries,
            )
            .await;

        if primary_out.hit.is_some() || !allow_shared {
            return (primary_out, primary_ns.clone());
        }

        let mut shared_out = self
            .lookup_atomic_with_options(
                &atomic_ns,
                query,
                embedding,
                query_sparse,
                fp,
                input_tokens,
                active_model,
                config,
                record_metrics,
                diag_zero_floor,
                &mut scored_ce_queries,
            )
            .await;

        let total_rerank_ms = primary_out.rerank_ms + shared_out.rerank_ms;
        shared_out.rerank_ms = total_rerank_ms;
        if primary_out.reranker_triggered {
            shared_out.reranker_triggered = true;
            if shared_out.reranker_score.is_none() {
                shared_out.reranker_score = primary_out.reranker_score;
            }
        }

        if shared_out.hit.is_some()
            || shared_out.top1_sim > primary_out.top1_sim + 1e-6
            || (!primary_out.reranker_triggered && shared_out.top1_sim >= primary_out.top1_sim)
        {
            (shared_out, atomic_ns)
        } else {
            let mut p_out = primary_out;
            p_out.rerank_ms = total_rerank_ms;
            (p_out, primary_ns.clone())
        }
    }

    /// Preview the Causal Semantic DAG decomposition & VoI routing plan for diagnostics.
    pub fn preview_dag(&self, query: &str) -> CausalQueryDag {
        CausalDagDecomposer::decompose(query)
    }

    /// Run full read-only per-node DAG lookup diagnostics for `POST /v1/edkvm/dag-preview`.
    pub async fn diagnose_dag(
        &self,
        query: &str,
        scope: &RequestScope,
        config: &EdkvmConfig,
    ) -> DagPreviewDiagnostics {
        let assessment = assess_epistemic_scope(query, scope, config);
        // P0-1: DAG decomposition ALWAYS runs strictly on `raw_user_query` (never `[ctx]`).
        let dag = CausalDagDecomposer::decompose(&assessment.raw_user_query);
        let atomic_ns = shared_atomic_namespace(scope);
        let waves = dag.topological_wavefronts();
        let mut hit_mask = vec![false; dag.nodes.len()];
        let mut cached_answers: BTreeMap<usize, String> = BTreeMap::new();
        let mut diagnostics: Vec<Option<DagNodeDiagnostic>> = vec![None; dag.nodes.len()];

        // P0-3: Batch-embed all initial node queries in ONE roundtrip.
        let initial_queries: Vec<String> = dag
            .nodes
            .iter()
            .map(|n| n.normalized_query.clone())
            .collect();
        let (initial_hybrids, _, _) = self
            .embed_hybrid_batch_fail_open(&initial_queries, config)
            .await;
        let mut precomputed: BTreeMap<String, HybridEmbeddingResult> =
            initial_queries.into_iter().zip(initial_hybrids).collect();

        for wave in waves {
            for node_id in wave {
                let node = &dag.nodes[node_id];
                let preds = dag.premise_predecessors(node_id);
                let edge_kind = dag
                    .edges
                    .iter()
                    .find(|e| e.to == node_id)
                    .map(|e| match e.kind {
                        DependencyEdgeKind::Independent => "independent",
                        DependencyEdgeKind::CorefPremise => "coref_premise",
                        DependencyEdgeKind::Synthesis => "synthesis",
                    })
                    .unwrap_or("root")
                    .to_string();

                let mut resolved_q = node.normalized_query.clone();
                for &pred in &preds {
                    if let Some(pred_ans) = cached_answers.get(&pred) {
                        let marker = format!("#{}", pred + 1);
                        if resolved_q.contains(&marker) {
                            resolved_q = resolved_q.replace(&marker, pred_ans.trim());
                        }
                    }
                }

                let hybrid = if let Some(h) = precomputed.remove(&resolved_q) {
                    h
                } else {
                    self.embed_hybrid_fail_open(&resolved_q, config).await.0
                };
                let fp = extract_symbolic_fingerprint_with_sparse(
                    &resolved_q,
                    hybrid.sparse_tokens.clone(),
                );
                let (sub_probe, used_ns) = self
                    .lookup_atomic_with_shared_fallback(
                        &assessment,
                        scope,
                        &resolved_q,
                        &hybrid.dense,
                        &hybrid.sparse,
                        &fp,
                        node.estimated_prompt_tokens.max(6),
                        !preds.is_empty(),
                        config,
                        false,
                        true,
                    )
                    .await;

                let (global_l2_top1_sim, global_l2_top1_query) = if used_ns != atomic_ns {
                    let global_cands = self
                        .storage
                        .search_candidates(&atomic_ns, &hybrid.dense, 1, 0.0)
                        .await;
                    (
                        global_cands.first().map(|c| round_n(c.raw_cosine, 4)),
                        global_cands
                            .first()
                            .map(|c| c.record.normalized_query.clone()),
                    )
                } else {
                    (None, None)
                };

                let hit_status = if let Some((rec, _, _)) = &sub_probe.hit {
                    hit_mask[node_id] = true;
                    cached_answers.insert(node_id, rec.answer.clone());
                    sub_probe.decision_stage.to_string()
                } else {
                    "MISS".to_string()
                };
                let reject_reason = if sub_probe.hit.is_none() {
                    Some(sub_probe.decision_stage.to_string())
                } else {
                    None
                };

                diagnostics[node_id] = Some(DagNodeDiagnostic {
                    id: node_id,
                    raw_clause: node.raw_text.clone(),
                    cleaned_atom_query: resolved_q,
                    edge_kind,
                    dependency_predecessors: preds,
                    lookup_namespace: used_ns,
                    top1_sim: round_n(sub_probe.top1_sim, 4),
                    top1_candidate_query: sub_probe.top1_candidate_query,
                    risk_score: round_n(sub_probe.best_fused_risk, 4),
                    active_lambda: round_n(sub_probe.active_lambda, 4),
                    reranker_triggered: sub_probe.reranker_triggered,
                    reranker_score: sub_probe.reranker_score.map(|s| round_n(s, 4)),
                    hit_status,
                    reject_reason,
                    global_l2_top1_sim,
                    global_l2_top1_query,
                });
            }
        }

        let (dag_decision, dag_fallback_reason) = if !dag.is_compound {
            (
                "FALLBACK_FULL_ORACLE".to_string(),
                Some("not_compound".to_string()),
            )
        } else {
            let decision = VoIDeltaRouter::evaluate(&dag, &hit_mask, VoIConfig::default());
            match &decision {
                VoIDecision::AllCached { .. } => ("DAG_FULL_ASSEMBLY".to_string(), None),
                VoIDecision::DeltaPartialHit { .. } => ("DAG_PARTIAL_DELTA".to_string(), None),
                VoIDecision::FullBypassWithAtomization { reason, .. } => (
                    "FALLBACK_FULL_ORACLE".to_string(),
                    Some(normalize_dag_fallback_reason(reason).to_string()),
                ),
            }
        };

        let node_diagnostics: Vec<DagNodeDiagnostic> = diagnostics.into_iter().flatten().collect();

        tracing::info!(
            target: "edkvm::dag_diag",
            namespace = %assessment.effective_namespace,
            dag_decision = %dag_decision,
            dag_fallback_reason = ?dag_fallback_reason,
            nodes = ?node_diagnostics,
            "DAG preview diagnostic trace"
        );

        DagPreviewDiagnostics {
            dag,
            effective_namespace: assessment.effective_namespace,
            cache_tier: assessment.tier.as_str().to_string(),
            node_diagnostics,
            dag_decision,
            dag_fallback_reason,
        }
    }

    /// Batched, wavefront-parallel, per-node volatile-safe DAG probe shared by streaming and non-streaming paths.
    #[allow(clippy::too_many_arguments)]
    async fn probe_compound_dag(
        &self,
        mut dag: CausalQueryDag,
        assessment: &EpistemicAssessment,
        scope: &RequestScope,
        config: &EdkvmConfig,
        initial_ce_triggered: bool,
        initial_roi_bypassed: bool,
    ) -> (
        CausalQueryDag,
        VoIDecision,
        Vec<bool>,
        bool,
        bool,
        BTreeMap<usize, String>,
        usize,
        BTreeMap<usize, Vec<f32>>,
        BTreeMap<usize, BTreeMap<String, f32>>,
        BTreeMap<usize, SymbolicFingerprint>,
        f64,
        bool,
        bool,
        f64,
        f64,
    ) {
        let mut total_embed_ms = 0.0_f64;
        let mut total_rerank_ms = 0.0_f64;

        // Collect all node queries (+ optional geometric coref concats) for ONE batched HTTP call (P0-3).
        let needs_geo_coref = dag
            .nodes
            .iter()
            .skip(1)
            .any(|n| !n.has_coref_premise && n.normalized_query.chars().count() <= 30);
        let mut batch_texts: Vec<String> = dag
            .nodes
            .iter()
            .map(|n| n.normalized_query.clone())
            .collect();
        let mut concat_indices: Vec<Option<usize>> = vec![None; dag.nodes.len()];
        if needs_geo_coref {
            for (idx, n) in dag.nodes.iter().enumerate() {
                if idx > 0 && !n.has_coref_premise && n.normalized_query.chars().count() <= 30 {
                    concat_indices[idx] = Some(batch_texts.len());
                    batch_texts.push(format!(
                        "{} {}",
                        dag.nodes[idx - 1].normalized_query,
                        n.normalized_query
                    ));
                }
            }
        }
        let (batch_hybrids, _, b_ms) = self
            .embed_hybrid_batch_fail_open(&batch_texts, config)
            .await;
        total_embed_ms += b_ms;

        if needs_geo_coref && batch_hybrids.len() >= dag.nodes.len() {
            let geo_embs: Vec<Vec<f32>> = batch_hybrids
                .iter()
                .take(dag.nodes.len())
                .map(|h| h.dense.clone())
                .collect();
            let geo_sparse: Vec<_> = batch_hybrids
                .iter()
                .take(dag.nodes.len())
                .map(|h| h.sparse_tokens.clone())
                .collect();
            let geo_ctx_embs: Vec<Option<Vec<f32>>> = concat_indices
                .iter()
                .map(|opt_i| opt_i.and_then(|i| batch_hybrids.get(i).map(|h| h.dense.clone())))
                .collect();
            dag.refine_edges_geometrically(&geo_embs, &geo_ctx_embs, &geo_sparse);
        }

        let mut precomputed: BTreeMap<String, HybridEmbeddingResult> = BTreeMap::new();
        for (q, h) in batch_texts.into_iter().zip(batch_hybrids) {
            precomputed.entry(q).or_insert(h);
        }

        let waves = dag.topological_wavefronts();
        let mut hit_mask = vec![false; dag.nodes.len()];
        let mut node_volatile = vec![false; dag.nodes.len()];
        let mut any_node_volatile = false;
        let mut any_node_pii = false;
        let mut cached_answers: BTreeMap<usize, String> = BTreeMap::new();
        let mut cached_output_tokens = 0_usize;
        let mut node_embs: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
        let mut node_sparses: BTreeMap<usize, BTreeMap<String, f32>> = BTreeMap::new();
        let mut node_fps: BTreeMap<usize, SymbolicFingerprint> = BTreeMap::new();
        let mut min_hit_score = 1.0_f64;
        let mut any_ce_triggered = initial_ce_triggered;
        let mut any_roi_bypassed = initial_roi_bypassed;

        for wave in waves {
            // Resolve text for all nodes in this wavefront and batch-embed any newly rewritten clauses.
            let mut wave_items: Vec<(usize, String, Vec<usize>, usize)> =
                Vec::with_capacity(wave.len());
            let mut missing_texts: Vec<String> = Vec::new();
            for node_id in wave {
                let node = &dag.nodes[node_id];
                let preds = dag.premise_predecessors(node_id);
                let mut resolved_q = node.normalized_query.clone();
                for &pred in &preds {
                    if let Some(pred_ans) = cached_answers.get(&pred) {
                        let marker = format!("#{}", pred + 1);
                        if resolved_q.contains(&marker) {
                            resolved_q = resolved_q.replace(&marker, pred_ans.trim());
                        }
                    }
                }
                if !precomputed.contains_key(&resolved_q) {
                    missing_texts.push(resolved_q.clone());
                }
                wave_items.push((
                    node_id,
                    resolved_q,
                    preds,
                    node.estimated_prompt_tokens.max(6),
                ));
            }
            if !missing_texts.is_empty() {
                let (extra_hybrids, _, e_ms) = self
                    .embed_hybrid_batch_fail_open(&missing_texts, config)
                    .await;
                total_embed_ms += e_ms;
                for (q, h) in missing_texts.into_iter().zip(extra_hybrids) {
                    precomputed.entry(q).or_insert(h);
                }
            }

            // Prepare per-node latent probe check & concurrent L1/L2 lookup futures within this wavefront.
            let mut probe_futs = Vec::new();
            for (node_id, resolved_q, preds, est_tok) in wave_items {
                let hybrid =
                    precomputed
                        .remove(&resolved_q)
                        .unwrap_or_else(|| HybridEmbeddingResult {
                            dense: vec![0.0_f32; self.embedder.dim().max(1)],
                            sparse: BTreeMap::new(),
                            sparse_tokens: Vec::new(),
                            embed_model_id: "fallback".to_string(),
                            used_remote: false,
                            used_remote_sparse: false,
                        });
                let mut is_node_vol = false;
                let mut is_node_pii = false;
                if let Some(ps) = self.probes.score_query(&hybrid.dense) {
                    if config.enable_pii_guard && ps.is_pii {
                        is_node_pii = true;
                        any_node_pii = true;
                    }
                    if config.bypass_volatile_intents && ps.is_volatile {
                        is_node_vol = true;
                        any_node_volatile = true;
                    }
                }
                let fp = extract_symbolic_fingerprint_with_sparse(
                    &resolved_q,
                    hybrid.sparse_tokens.clone(),
                );
                if is_node_vol || is_node_pii {
                    node_volatile[node_id] = true;
                    node_embs.insert(node_id, hybrid.dense);
                    node_sparses.insert(node_id, hybrid.sparse);
                    node_fps.insert(node_id, fp);
                    continue;
                }
                probe_futs.push(async move {
                    let (sub_probe, probe_ns) = self
                        .lookup_atomic_with_shared_fallback(
                            assessment,
                            scope,
                            &resolved_q,
                            &hybrid.dense,
                            &hybrid.sparse,
                            &fp,
                            est_tok,
                            !preds.is_empty(),
                            config,
                            true,
                            false,
                        )
                        .await;
                    (node_id, resolved_q, hybrid, fp, sub_probe, probe_ns)
                });
            }

            let wave_results = futures::future::join_all(probe_futs).await;
            for (node_id, resolved_q, hybrid, fp, sub_probe, probe_ns) in wave_results {
                any_ce_triggered |= sub_probe.reranker_triggered;
                any_roi_bypassed |= sub_probe.roi_gate_bypassed;
                total_rerank_ms += sub_probe.rerank_ms;
                let hit_flag = sub_probe.hit.is_some();
                tracing::info!(
                    target: "edkvm::dag_diag",
                    node_id = node_id,
                    raw_clause = %dag.nodes[node_id].raw_text,
                    cleaned_atom_query = %resolved_q,
                    namespace = %probe_ns,
                    top1_sim = round_n(sub_probe.top1_sim, 4),
                    top1_cand = ?sub_probe.top1_candidate_query,
                    risk_score = round_n(sub_probe.best_fused_risk, 4),
                    active_lambda = round_n(sub_probe.active_lambda, 4),
                    hit_status = if hit_flag { sub_probe.decision_stage } else { "MISS" },
                    reject_reason = if hit_flag { "NONE" } else { sub_probe.decision_stage },
                    "DAG node probe"
                );
                if let Some((rec, score, _)) = sub_probe.hit {
                    hit_mask[node_id] = true;
                    min_hit_score = min_hit_score.min(score);
                    cached_output_tokens +=
                        rec.output_tokens.max(estimate_tokens(&rec.answer).max(4));
                    cached_answers.insert(node_id, rec.answer);
                }
                node_embs.insert(node_id, hybrid.dense);
                node_sparses.insert(node_id, hybrid.sparse);
                node_fps.insert(node_id, fp);
            }
        }

        let decision = VoIDeltaRouter::evaluate(&dag, &hit_mask, VoIConfig::default());
        (
            dag,
            decision,
            node_volatile,
            any_node_volatile,
            any_node_pii,
            cached_answers,
            cached_output_tokens,
            node_embs,
            node_sparses,
            node_fps,
            min_hit_score,
            any_ce_triggered,
            any_roi_bypassed,
            total_embed_ms,
            total_rerank_ms,
        )
    }

    fn record_tool_call_hits(&self, tool_calls: Option<&[serde_json::Value]>) {
        let Some(tcs) = tool_calls.filter(|s| !s.is_empty()) else {
            return;
        };
        for tc in tcs {
            if let Some(name) = tc
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|n| n.as_str())
                .map(str::trim)
                .filter(|n| !n.is_empty())
            {
                *self
                    .counters
                    .tool_hit_counts
                    .entry(name.to_string())
                    .or_insert(0) += 1;
            }
        }
    }

    fn maybe_spawn_online_shadow_audit(
        self: &Arc<Self>,
        raw_query: &str,
        expects_json: bool,
        outcome: &SharedGatewayOutcome,
        upstream_context: Option<&UpstreamChatContext>,
        config: &EdkvmConfig,
        reference_qa: &Arc<BTreeMap<String, String>>,
    ) {
        if outcome.route != RouteTier::LocalDirect {
            return;
        }
        let rate = config.shadow_audit_sample_rate.clamp(0.0, 1.0);
        if rate <= 0.0 {
            return;
        }
        let cached_payload = if !outcome.response_text.trim().is_empty() {
            outcome.response_text.clone()
        } else if let Some(ref tcs) = outcome.tool_calls {
            serde_json::to_string(tcs).unwrap_or_default()
        } else {
            return;
        };
        if cached_payload.trim().is_empty() {
            return;
        }
        let seq = self.shadow_audit_seq.fetch_add(1, Ordering::Relaxed);
        let stride = (1.0 / rate).round().max(1.0) as u64;
        if rate < 1.0 && !seq.is_multiple_of(stride) {
            return;
        }
        let Ok(permit) = Arc::clone(&self.shadow_audit_permits).try_acquire_owned() else {
            return;
        };
        let gw = Arc::clone(self);
        let query = raw_query.to_string();
        let ctx = upstream_context.cloned();
        let cfg = config.clone();
        let ref_qa = Arc::clone(reference_qa);
        let namespace = outcome.namespace.clone();
        let hit_storage_namespace = outcome.hit_storage_namespace.clone();
        let hit_key = outcome.hit_key.clone();
        let risk_score = outcome.risk_score;
        let hit_path = if outcome.reranker_triggered {
            HitRoutePath::CeReranked
        } else {
            HitRoutePath::FastNoCe
        };
        tokio::spawn(async move {
            let _permit = permit;
            struct LiveShadowSample {
                answer: String,
                tool_calls: Option<Vec<serde_json::Value>>,
                finish_reason: Option<String>,
                output_tokens: usize,
            }

            let live_sample: Option<LiveShadowSample> = if !gw.eval_oracle_map.is_empty() {
                let key = canonical_cache_key(&query);
                let alt = alphanumeric_cache_key(&query);
                gw.eval_oracle_map
                    .get(&key)
                    .or_else(|| gw.eval_oracle_map.get(&alt))
                    .map(|e| {
                        let out_tok = estimate_tokens(&e.answer).max(4);
                        let finish = e.finish_reason.clone().or_else(|| {
                            if e.tool_calls.as_ref().is_some_and(|tc| !tc.is_empty()) {
                                Some("tool_calls".to_string())
                            } else {
                                Some("stop".to_string())
                            }
                        });
                        LiveShadowSample {
                            answer: e.answer.clone(),
                            tool_calls: e.tool_calls.clone(),
                            finish_reason: finish,
                            output_tokens: out_tok,
                        }
                    })
            } else {
                let active_model = ctx
                    .as_ref()
                    .and_then(|c| c.model.as_deref())
                    .map(str::trim)
                    .filter(|m| !m.is_empty() && *m != "edkvm-manifold-proxy")
                    .unwrap_or(&cfg.openai_model);
                let oracle_cfg = OracleRuntimeConfig {
                    provider: cfg.oracle_provider,
                    openai_base_url: cfg.openai_base_url.clone(),
                    openai_model: active_model.to_string(),
                };
                match tokio::time::timeout(
                    Duration::from_secs(15),
                    gw.oracle
                        .call_with_context(&query, ctx.as_ref(), &oracle_cfg, &ref_qa),
                )
                .await
                {
                    Ok(Ok(live)) => {
                        let out_tok = live
                            .completion_tokens
                            .unwrap_or_else(|| estimate_tokens(&live.text).max(4));
                        let finish = live.finish_reason.or_else(|| {
                            if live.tool_calls.as_ref().is_some_and(|tc| !tc.is_empty()) {
                                Some("tool_calls".to_string())
                            } else {
                                Some("stop".to_string())
                            }
                        });
                        Some(LiveShadowSample {
                            answer: live.text,
                            tool_calls: live.tool_calls,
                            finish_reason: finish,
                            output_tokens: out_tok,
                        })
                    }
                    _ => None,
                }
            };

            if let Some(sample) = live_sample {
                let live_truth = if !sample.answer.trim().is_empty() {
                    sample.answer.clone()
                } else if let Some(ref tcs) = sample.tool_calls {
                    serde_json::to_string(tcs).unwrap_or_default()
                } else {
                    String::new()
                };
                if live_truth.trim().is_empty() {
                    return;
                }
                let quality = gw.record_hit_shadow_quality_for_namespace(
                    &namespace,
                    hit_path,
                    risk_score,
                    &cached_payload,
                    &live_truth,
                );
                gw.counters
                    .online_shadow_audits_sampled
                    .fetch_add(1, Ordering::Relaxed);

                let divergence = (1.0 - quality).clamp(0.0, 1.0);
                if cfg.shadow_auto_heal_enabled
                    && divergence >= cfg.shadow_heal_divergence_threshold
                {
                    if let (Some(h_ns), Some(h_key)) = (hit_storage_namespace, hit_key) {
                        let has_tools = sample.tool_calls.as_ref().is_some_and(|tc| !tc.is_empty());
                        let can_refresh = if cfg.shadow_heal_in_place_refresh {
                            let verdict = WriteAdmissionGuard::evaluate(
                                &sample.answer,
                                sample.finish_reason.as_deref(),
                                has_tools,
                                expects_json,
                                &cfg,
                            );
                            let base_ok = matches!(verdict, WriteAdmissionVerdict::Admitted);
                            let pii_ok = if cfg.enable_pii_guard {
                                SecurityGuard::inspect_response(&sample.answer, &cfg)
                                    == BypassReason::None
                            } else {
                                true
                            };
                            let tools_ok =
                                match sample.tool_calls.as_deref().filter(|s| !s.is_empty()) {
                                    Some(tcs) => {
                                        WriteAdmissionGuard::is_tool_calls_permitted(tcs, &cfg)
                                            && (!cfg.enable_pii_guard
                                                || SecurityGuard::inspect_response(
                                                    &tool_calls_pii_payload(tcs),
                                                    &cfg,
                                                ) == BypassReason::None)
                                    }
                                    None => true,
                                };
                            base_ok && pii_ok && tools_ok
                        } else {
                            false
                        };

                        if can_refresh {
                            if gw
                                .refresh_cached_entry_with_mirror(
                                    &h_ns,
                                    &h_key,
                                    sample.answer,
                                    sample.tool_calls,
                                    sample.finish_reason,
                                    sample.output_tokens,
                                )
                                .await
                            {
                                gw.counters
                                    .shadow_auto_heals_refreshed
                                    .fetch_add(1, Ordering::Relaxed);
                            }
                        } else if gw.invalidate_key(&h_ns, &h_key).await {
                            gw.counters
                                .shadow_auto_heals_evicted
                                .fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            }
        });
    }

    /// Main production request pipeline for `POST /v1/chat/completions`.
    ///
    /// Guarantees strict **Fail-Open**: any internal embedding/reranker/storage error gracefully
    /// degrades to transparent upstream passthrough without failing the user request.
    pub async fn handle_chat_query(
        self: &Arc<Self>,
        raw_query: &str,
        scope: &RequestScope,
        upstream_context: Option<&UpstreamChatContext>,
        config: &EdkvmConfig,
        reference_qa: &Arc<BTreeMap<String, String>>,
    ) -> EdkvmResult<SharedGatewayOutcome> {
        let outcome = self
            .handle_chat_query_inner(raw_query, scope, upstream_context, config, reference_qa)
            .await?;
        if outcome.route == RouteTier::LocalDirect {
            self.record_tool_call_hits(outcome.tool_calls.as_deref());
            self.maybe_spawn_online_shadow_audit(
                raw_query,
                scope.expects_json,
                &outcome,
                upstream_context,
                config,
                reference_qa,
            );
        }
        Ok(outcome)
    }

    async fn handle_chat_query_inner(
        self: &Arc<Self>,
        raw_query: &str,
        scope: &RequestScope,
        upstream_context: Option<&UpstreamChatContext>,
        config: &EdkvmConfig,
        reference_qa: &Arc<BTreeMap<String, String>>,
    ) -> EdkvmResult<SharedGatewayOutcome> {
        let t0 = Instant::now();
        self.counters.total_requests.fetch_add(1, Ordering::Relaxed);

        let mut assessment = assess_epistemic_scope(raw_query, scope, config);
        let prompt_tokens_est = estimate_chat_context_tokens(raw_query, upstream_context).max(6);
        let mut total_embed_ms = 0.0_f64;

        // 1. Hard Bypass path (PII/credentials, Agent tool loops when disabled, high temperature, n>1, multimodal, volatile).
        if assessment.tier == CacheTier::Bypass {
            self.counters
                .bypass_requests
                .fetch_add(1, Ordering::Relaxed);
            let mut guard_reason = SecurityGuard::inspect_request(raw_query, scope, config);
            if guard_reason == BypassReason::None
                && assessment
                    .taint_reason
                    .as_deref()
                    .is_some_and(|r| r.contains("VOLATILE"))
            {
                guard_reason = BypassReason::VolatileIntent;
            }
            *self
                .counters
                .bypass_reason_counts
                .entry(guard_reason)
                .or_insert(0) += 1;
            let mw_ms = round_n(t0.elapsed().as_secs_f64() * 1000.0, 2);
            let up = self
                .call_upstream_oracle(raw_query, upstream_context, config, reference_qa)
                .await?;
            let latency_ms = round_n(t0.elapsed().as_secs_f64() * 1000.0, 2);
            let reported_prompt = if up.prompt_tokens > 0 {
                up.prompt_tokens.max(up.upstream_cached_tokens)
            } else {
                prompt_tokens_est.max(up.upstream_cached_tokens)
            };
            self.record_token_totals(
                reported_prompt,
                up.output_tokens,
                up.prompt_tokens,
                up.output_tokens,
                t0,
            );
            return Ok(SharedGatewayOutcome {
                response_text: up.answer,
                route: RouteTier::FullOracle,
                cache_tier: CacheTier::Bypass,
                namespace: assessment.effective_namespace,
                guard_reason,
                writeback_skipped: true,
                was_partial_hit: false,
                was_coalesced: false,
                was_decontextualized: assessment.was_decontextualized,
                dag_node_count: 1,
                dag_cached_nodes: 0,
                dag_miss_nodes: 1,
                similarity_score: 0.0,
                risk_score: 1.0,
                lambda_t: config.crc_risk_threshold,
                prompt_tokens_est: reported_prompt,
                output_tokens_est: up.output_tokens,
                upstream_prompt_tokens: up.prompt_tokens,
                upstream_output_tokens: up.output_tokens,
                upstream_cached_tokens: up.upstream_cached_tokens,
                path_b_anchor_tokens: 0,
                tokens_saved_est: 0,
                output_tokens_saved_est: 0,
                latency_ms,
                middleware_overhead_ms: mw_ms,
                embed_ms: 0.0,
                rerank_ms: 0.0,
                upstream_ttft_ms: up.upstream_ttft_ms,
                upstream_total_ms: up.upstream_total_ms,
                tool_calls: up.tool_calls,
                finish_reason: up.finish_reason,
                fail_open_triggered: false,
                decision_stage: "BYPASS",
                reranker_triggered: false,
                reranker_score: None,
                roi_gate_bypassed: false,
                dag_decision: None,
                hit_storage_namespace: None,
                hit_key: None,
            });
        }

        // Passive Cross-Context Tool-Result Harvesting on Agent `role: tool` trajectories.
        if scope.has_tool_messages && config.enable_tool_result_cache {
            self.harvest_tool_observations(scope, upstream_context, config)
                .await;
        }

        // Tier 1 Exact Trajectory Cache + Tier 1.5 Cross-Context Suffix Tool-Loop Synthesis Cache.
        if scope.has_tool_messages && config.cache_tool_calls {
            if let Some((traj_ns, traj_key)) = Self::trajectory_namespace_and_key(
                scope,
                &assessment.effective_namespace,
                upstream_context,
            ) {
                if let Some(hit) = self
                    .try_lookup_exact_trajectory(
                        &traj_ns,
                        &traj_key,
                        prompt_tokens_est,
                        t0,
                        assessment.tier,
                        &assessment.effective_namespace,
                        config,
                    )
                    .await
                {
                    return Ok(hit);
                }
                let suffix_target = Self::suffix_trajectory_namespace_and_key(
                    scope,
                    &assessment,
                    upstream_context,
                    config,
                );
                if let Some((ref s_ns, ref s_key)) = suffix_target {
                    if let Some(hit) = self
                        .try_lookup_trajectory_with_stage(
                            s_ns,
                            s_key,
                            prompt_tokens_est,
                            t0,
                            assessment.tier,
                            &assessment.effective_namespace,
                            "HIT_TOOL_SUFFIX_SYNTHESIS",
                            config,
                        )
                        .await
                    {
                        return Ok(hit);
                    }
                }
                let mw_ms = round_n(t0.elapsed().as_secs_f64() * 1000.0, 2);
                let up = self
                    .call_upstream_oracle(raw_query, upstream_context, config, reference_qa)
                    .await?;
                let out_est = estimate_tokens(&up.answer).max(up.output_tokens).max(4);
                let has_tools = up.tool_calls.as_ref().is_some_and(|tc| !tc.is_empty());
                let active_model = resolve_active_model(scope, upstream_context, config);
                let exact_ok = self
                    .store_exact_trajectory(
                        &traj_ns,
                        &traj_key,
                        assessment.tier,
                        assessment.half_life,
                        assessment.half_life_secs,
                        raw_query,
                        &up.answer,
                        up.finish_reason.as_deref(),
                        has_tools,
                        up.tool_calls.as_deref(),
                        scope.expects_json,
                        &active_model,
                        up.prompt_tokens,
                        out_est,
                        config,
                    )
                    .await;
                let suffix_ok = if let Some((ref s_ns, ref s_key)) = suffix_target {
                    self.store_exact_trajectory(
                        s_ns,
                        s_key,
                        assessment.tier,
                        assessment.half_life,
                        assessment.half_life_secs,
                        raw_query,
                        &up.answer,
                        up.finish_reason.as_deref(),
                        has_tools,
                        up.tool_calls.as_deref(),
                        scope.expects_json,
                        &active_model,
                        up.prompt_tokens,
                        out_est,
                        config,
                    )
                    .await
                } else {
                    false
                };
                let wb_ok = exact_ok || suffix_ok;
                let reported_prompt = if up.prompt_tokens > 0 {
                    up.prompt_tokens.max(up.upstream_cached_tokens)
                } else {
                    prompt_tokens_est.max(up.upstream_cached_tokens)
                };
                self.roi_gate
                    .observe_output_tokens(&assessment.effective_namespace, out_est);
                self.record_token_totals(
                    reported_prompt,
                    out_est,
                    up.prompt_tokens,
                    up.output_tokens,
                    t0,
                );
                let latency_ms = round_n(t0.elapsed().as_secs_f64() * 1000.0, 2);
                return Ok(SharedGatewayOutcome {
                    response_text: up.answer,
                    route: RouteTier::FullOracle,
                    cache_tier: assessment.tier,
                    namespace: assessment.effective_namespace,
                    guard_reason: BypassReason::None,
                    writeback_skipped: !wb_ok,
                    was_partial_hit: false,
                    was_coalesced: false,
                    was_decontextualized: assessment.was_decontextualized,
                    dag_node_count: 1,
                    dag_cached_nodes: 0,
                    dag_miss_nodes: 1,
                    similarity_score: 0.0,
                    risk_score: 0.0,
                    lambda_t: config.crc_risk_threshold,
                    prompt_tokens_est: reported_prompt,
                    output_tokens_est: out_est,
                    upstream_prompt_tokens: up.prompt_tokens,
                    upstream_output_tokens: up.output_tokens,
                    upstream_cached_tokens: up.upstream_cached_tokens,
                    path_b_anchor_tokens: 0,
                    tokens_saved_est: 0,
                    output_tokens_saved_est: 0,
                    latency_ms,
                    middleware_overhead_ms: mw_ms,
                    embed_ms: 0.0,
                    rerank_ms: 0.0,
                    upstream_ttft_ms: up.upstream_ttft_ms,
                    upstream_total_ms: up.upstream_total_ms,
                    tool_calls: up.tool_calls,
                    finish_reason: up.finish_reason,
                    fail_open_triggered: false,
                    decision_stage: "MISS_TRAJECTORY",
                    reranker_triggered: false,
                    reranker_score: None,
                    roi_gate_bypassed: false,
                    dag_decision: None,
                    hit_storage_namespace: None,
                    hit_key: None,
                });
            }
        }

        // Exact multi-turn trajectory lookup + geometric Topic-Switch L2 Promotion.
        if !scope.has_tool_messages && scope.multi_turn_context.is_some() {
            if let Some((traj_ns, traj_key)) = Self::trajectory_namespace_and_key(
                scope,
                &assessment.effective_namespace,
                upstream_context,
            ) {
                if let Some(hit) = self
                    .try_lookup_exact_trajectory(
                        &traj_ns,
                        &traj_key,
                        prompt_tokens_est,
                        t0,
                        assessment.tier,
                        &assessment.effective_namespace,
                        config,
                    )
                    .await
                {
                    return Ok(hit);
                }
            }
            total_embed_ms += self
                .maybe_promote_topic_switch_assessment(raw_query, scope, config, &mut assessment)
                .await;
        }
        if assessment.was_decontextualized && assessment.tier == CacheTier::L2GlobalShared {
            self.counters
                .decontextualized_promotions
                .fetch_add(1, Ordering::Relaxed);
        }

        let effective_query = assessment.content_key_query.as_str();
        let raw_user_query = assessment.raw_user_query.as_str();

        // 1.5 Stage-0 Zero-Embed O(1) exact pre-check (skips ONNX embedding entirely on exact repeats).
        if let Some(exact_hit) = self
            .try_zero_embed_exact_hit(
                &assessment,
                scope,
                effective_query,
                raw_user_query,
                prompt_tokens_est,
                t0,
                total_embed_ms,
                config,
                reference_qa,
            )
            .await
        {
            return Ok(exact_hit);
        }

        // 2. Full-Query Embedding + Phase 6 Post-Embedding Latent Probes STRICTLY on `raw_user_query` (P0-1).
        let (full_hybrid, raw_emb_dense, emb_fail_open, q_emb_ms) =
            if effective_query == raw_user_query {
                let (h, fo, ms) = self.embed_hybrid_timed(effective_query, config).await;
                let rd = h.dense.clone();
                (h, rd, fo, ms)
            } else {
                let pair = vec![effective_query.to_string(), raw_user_query.to_string()];
                let (mut hs, fo, ms) = self.embed_hybrid_batch_fail_open(&pair, config).await;
                let raw_h = hs.pop().unwrap_or_else(|| HybridEmbeddingResult {
                    dense: vec![0.0_f32; self.embedder.dim().max(1)],
                    sparse: BTreeMap::new(),
                    sparse_tokens: Vec::new(),
                    embed_model_id: "fallback".to_string(),
                    used_remote: false,
                    used_remote_sparse: false,
                });
                let eff_h = hs.pop().unwrap_or_else(|| raw_h.clone());
                (eff_h, raw_h.dense, fo, ms)
            };
        total_embed_ms += q_emb_ms;
        if emb_fail_open {
            self.counters
                .fail_open_fallbacks
                .fetch_add(1, Ordering::Relaxed);
        }

        let mut raw_probe_volatile = false;
        if let Some(probe_scores) = self.probes.score_query(&raw_emb_dense) {
            let is_pii = config.enable_pii_guard && probe_scores.is_pii;
            let is_vol = config.bypass_volatile_intents && probe_scores.is_volatile;
            let compound_dag_candidate = !is_pii
                && is_vol
                && config.enable_dag_partial_hit
                && !scope.expects_json
                && CausalDagDecomposer::decompose(raw_user_query).is_compound;
            if is_pii || (is_vol && !compound_dag_candidate) {
                let guard_reason = if is_pii {
                    BypassReason::PiiCredential
                } else {
                    BypassReason::VolatileIntent
                };
                self.counters
                    .bypass_requests
                    .fetch_add(1, Ordering::Relaxed);
                *self
                    .counters
                    .bypass_reason_counts
                    .entry(guard_reason)
                    .or_insert(0) += 1;
                let mw_ms = round_n(t0.elapsed().as_secs_f64() * 1000.0, 2);
                let up = self
                    .call_upstream_oracle(raw_query, upstream_context, config, reference_qa)
                    .await?;
                let latency_ms = round_n(t0.elapsed().as_secs_f64() * 1000.0, 2);
                let reported_prompt = if up.prompt_tokens > 0 {
                    up.prompt_tokens.max(up.upstream_cached_tokens)
                } else {
                    prompt_tokens_est.max(up.upstream_cached_tokens)
                };
                self.record_token_totals(
                    reported_prompt,
                    up.output_tokens,
                    up.prompt_tokens,
                    up.output_tokens,
                    t0,
                );
                return Ok(SharedGatewayOutcome {
                    response_text: up.answer,
                    route: RouteTier::FullOracle,
                    cache_tier: CacheTier::Bypass,
                    namespace: assessment.effective_namespace,
                    guard_reason,
                    writeback_skipped: true,
                    was_partial_hit: false,
                    was_coalesced: false,
                    was_decontextualized: assessment.was_decontextualized,
                    dag_node_count: 1,
                    dag_cached_nodes: 0,
                    dag_miss_nodes: 1,
                    similarity_score: 0.0,
                    risk_score: 1.0,
                    lambda_t: config.crc_risk_threshold,
                    prompt_tokens_est: reported_prompt,
                    output_tokens_est: up.output_tokens,
                    upstream_prompt_tokens: up.prompt_tokens,
                    upstream_output_tokens: up.output_tokens,
                    upstream_cached_tokens: up.upstream_cached_tokens,
                    path_b_anchor_tokens: 0,
                    tokens_saved_est: 0,
                    output_tokens_saved_est: 0,
                    latency_ms,
                    middleware_overhead_ms: mw_ms,
                    embed_ms: round_n(total_embed_ms, 2),
                    rerank_ms: 0.0,
                    upstream_ttft_ms: up.upstream_ttft_ms,
                    upstream_total_ms: up.upstream_total_ms,
                    tool_calls: up.tool_calls,
                    finish_reason: up.finish_reason,
                    fail_open_triggered: emb_fail_open,
                    decision_stage: "BYPASS_LATENT_PROBE",
                    reranker_triggered: false,
                    reranker_score: None,
                    roi_gate_bypassed: false,
                    dag_decision: None,
                    hit_storage_namespace: None,
                    hit_key: None,
                });
            }
            raw_probe_volatile = is_vol;
        }

        let full_fp = extract_symbolic_fingerprint_with_sparse(
            effective_query,
            full_hybrid.sparse_tokens.clone(),
        );
        // Never serve full-query cache hit if the query was flagged volatile (must run per-node DAG!).
        let full_probe = if raw_probe_volatile {
            AtomicLookupOutcome {
                hit: None,
                hit_path: HitRoutePath::FastNoCe,
                decision_stage: "BYPASS_LATENT_PROBE",
                reranker_triggered: false,
                reranker_score: None,
                rerank_ms: 0.0,
                roi_gate_bypassed: false,
                best_fused_risk: 1.0,
                active_lambda: config.crc_risk_threshold,
                top1_sim: 0.0,
                top1_candidate_query: None,
                near_miss: None,
            }
        } else {
            self.lookup_atomic_with_shared_fallback(
                &assessment,
                scope,
                effective_query,
                &full_hybrid.dense,
                &full_hybrid.sparse,
                &full_fp,
                prompt_tokens_est,
                false,
                config,
                true,
                false,
            )
            .await
            .0
        };

        self.handle_chat_query_prepared(
            t0,
            raw_query,
            scope,
            upstream_context,
            config,
            reference_qa,
            assessment,
            prompt_tokens_est,
            full_hybrid,
            emb_fail_open,
            full_fp,
            full_probe,
            total_embed_ms,
            raw_probe_volatile,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn handle_chat_query_prepared(
        self: &Arc<Self>,
        t0: Instant,
        raw_query: &str,
        scope: &RequestScope,
        upstream_context: Option<&UpstreamChatContext>,
        config: &EdkvmConfig,
        reference_qa: &Arc<BTreeMap<String, String>>,
        assessment: EpistemicAssessment,
        prompt_tokens_est: usize,
        full_hybrid: crate::adapters::embedder::HybridEmbeddingResult,
        emb_fail_open: bool,
        full_fp: SymbolicFingerprint,
        full_probe: AtomicLookupOutcome,
        mut total_embed_ms: f64,
        raw_probe_volatile: bool,
    ) -> EdkvmResult<SharedGatewayOutcome> {
        let effective_query = assessment.content_key_query.as_str();
        let raw_user_query = assessment.raw_user_query.as_str();
        let atomic_ns = shared_atomic_namespace(scope);
        let active_model = resolve_active_model(scope, upstream_context, config);
        let full_emb = full_hybrid.dense;
        let full_sparse = full_hybrid.sparse;
        let mut total_rerank_ms = full_probe.rerank_ms;

        if let Some((hit_rec, raw_cos, fused_risk)) = full_probe.hit {
            match assessment.tier {
                CacheTier::L1Private => {
                    self.counters
                        .l1_private_hits
                        .fetch_add(1, Ordering::Relaxed);
                }
                CacheTier::L2GlobalShared => {
                    self.counters.l2_global_hits.fetch_add(1, Ordering::Relaxed);
                }
                CacheTier::Bypass => {}
            }
            let out_est = hit_rec
                .output_tokens
                .max(estimate_tokens(&hit_rec.answer).max(4));
            self.roi_gate
                .observe_output_tokens(&assessment.effective_namespace, out_est);
            self.maybe_spawn_hit_shadow_audit(
                &assessment.effective_namespace,
                full_probe.hit_path,
                fused_risk,
                effective_query,
                &hit_rec.answer,
                config,
                reference_qa,
            );
            self.record_token_totals(prompt_tokens_est, out_est, 0, 0, t0);
            let latency_ms = round_n(t0.elapsed().as_secs_f64() * 1000.0, 2);
            let replayed_tool_calls = hit_rec
                .tool_calls
                .as_deref()
                .map(|tcs| rebind_fresh_tool_call_ids(tcs, current_epoch_ms()));
            let replayed_finish = hit_rec.finish_reason.clone().or_else(|| {
                if replayed_tool_calls.is_some() {
                    Some("tool_calls".to_string())
                } else {
                    Some("stop".to_string())
                }
            });
            return Ok(SharedGatewayOutcome {
                response_text: hit_rec.answer,
                route: RouteTier::LocalDirect,
                cache_tier: assessment.tier,
                namespace: assessment.effective_namespace,
                guard_reason: BypassReason::None,
                writeback_skipped: false,
                was_partial_hit: false,
                was_coalesced: false,
                was_decontextualized: assessment.was_decontextualized,
                dag_node_count: 1,
                dag_cached_nodes: 1,
                dag_miss_nodes: 0,
                similarity_score: round_n(raw_cos, 4),
                risk_score: round_n(fused_risk, 4),
                lambda_t: full_probe.active_lambda,
                prompt_tokens_est,
                output_tokens_est: out_est,
                upstream_prompt_tokens: 0,
                upstream_output_tokens: 0,
                upstream_cached_tokens: 0,
                path_b_anchor_tokens: 0,
                tokens_saved_est: prompt_tokens_est + out_est,
                output_tokens_saved_est: out_est,
                latency_ms,
                middleware_overhead_ms: latency_ms,
                embed_ms: round_n(total_embed_ms, 2),
                rerank_ms: round_n(total_rerank_ms, 2),
                upstream_ttft_ms: 0.0,
                upstream_total_ms: 0.0,
                tool_calls: replayed_tool_calls,
                finish_reason: replayed_finish,
                fail_open_triggered: emb_fail_open,
                decision_stage: full_probe.decision_stage,
                reranker_triggered: full_probe.reranker_triggered,
                reranker_score: full_probe.reranker_score,
                roi_gate_bypassed: full_probe.roi_gate_bypassed,
                dag_decision: None,
                hit_storage_namespace: Some(hit_rec.namespace),
                hit_key: Some(hit_rec.key),
            });
        }

        // 3. Causal Semantic DAG Decomposition strictly on `raw_user_query` (P0-1) + Batched Wavefront Lookup (P0-3/P0-4).
        if config.enable_dag_partial_hit && !scope.expects_json {
            let dag = CausalDagDecomposer::decompose(raw_user_query);
            if dag.is_compound && dag.nodes.len() >= 2 {
                let (
                    dag,
                    decision,
                    node_volatile,
                    any_node_volatile,
                    any_node_pii,
                    cached_answers,
                    cached_output_tokens,
                    mut node_embs,
                    mut node_sparses,
                    mut node_fps,
                    min_hit_score,
                    any_ce_triggered,
                    any_roi_bypassed,
                    dag_emb_ms,
                    dag_rerank_ms,
                ) = self
                    .probe_compound_dag(
                        dag,
                        &assessment,
                        scope,
                        config,
                        full_probe.reranker_triggered,
                        full_probe.roi_gate_bypassed,
                    )
                    .await;
                total_embed_ms += dag_emb_ms;
                total_rerank_ms += dag_rerank_ms;

                if any_node_pii {
                    self.counters
                        .bypass_requests
                        .fetch_add(1, Ordering::Relaxed);
                    *self
                        .counters
                        .bypass_reason_counts
                        .entry(BypassReason::PiiCredential)
                        .or_insert(0) += 1;
                    let mw_ms = round_n(t0.elapsed().as_secs_f64() * 1000.0, 2);
                    let up = self
                        .call_upstream_oracle(raw_query, upstream_context, config, reference_qa)
                        .await?;
                    let latency_ms = round_n(t0.elapsed().as_secs_f64() * 1000.0, 2);
                    let reported_prompt = if up.prompt_tokens > 0 {
                        up.prompt_tokens.max(up.upstream_cached_tokens)
                    } else {
                        prompt_tokens_est.max(up.upstream_cached_tokens)
                    };
                    self.record_token_totals(
                        reported_prompt,
                        up.output_tokens,
                        up.prompt_tokens,
                        up.output_tokens,
                        t0,
                    );
                    return Ok(SharedGatewayOutcome {
                        response_text: up.answer,
                        route: RouteTier::FullOracle,
                        cache_tier: CacheTier::Bypass,
                        namespace: assessment.effective_namespace,
                        guard_reason: BypassReason::PiiCredential,
                        writeback_skipped: true,
                        was_partial_hit: false,
                        was_coalesced: false,
                        was_decontextualized: assessment.was_decontextualized,
                        dag_node_count: dag.nodes.len(),
                        dag_cached_nodes: 0,
                        dag_miss_nodes: dag.nodes.len(),
                        similarity_score: 0.0,
                        risk_score: 1.0,
                        lambda_t: config.crc_risk_threshold,
                        prompt_tokens_est: reported_prompt,
                        output_tokens_est: up.output_tokens,
                        upstream_prompt_tokens: up.prompt_tokens,
                        upstream_output_tokens: up.output_tokens,
                        upstream_cached_tokens: up.upstream_cached_tokens,
                        path_b_anchor_tokens: 0,
                        tokens_saved_est: 0,
                        output_tokens_saved_est: 0,
                        latency_ms,
                        middleware_overhead_ms: mw_ms,
                        embed_ms: round_n(total_embed_ms, 2),
                        rerank_ms: round_n(total_rerank_ms, 2),
                        upstream_ttft_ms: up.upstream_ttft_ms,
                        upstream_total_ms: up.upstream_total_ms,
                        tool_calls: up.tool_calls,
                        finish_reason: up.finish_reason,
                        fail_open_triggered: emb_fail_open,
                        decision_stage: "BYPASS_LATENT_PROBE",
                        reranker_triggered: any_ce_triggered,
                        reranker_score: full_probe.reranker_score,
                        roi_gate_bypassed: any_roi_bypassed,
                        dag_decision: Some("FALLBACK_FULL_ORACLE"),
                        hit_storage_namespace: None,
                        hit_key: None,
                    });
                }

                let skip_composite_writeback = raw_probe_volatile || any_node_volatile;
                match &decision {
                    VoIDecision::AllCached {
                        hit_nodes,
                        net_gain_tokens,
                    } => {
                        tracing::info!(
                            target: "edkvm::dag_diag",
                            dag_decision = "DAG_FULL_ASSEMBLY",
                            dag_fallback_reason = "NONE",
                            hit_nodes = ?hit_nodes,
                            net_gain_tokens = round_n(*net_gain_tokens, 2),
                            "DAG VoI decision"
                        );
                    }
                    VoIDecision::DeltaPartialHit {
                        hit_nodes,
                        miss_nodes,
                        net_gain_tokens,
                        coherence_energy,
                    } => {
                        tracing::info!(
                            target: "edkvm::dag_diag",
                            dag_decision = "DAG_PARTIAL_DELTA",
                            dag_fallback_reason = "NONE",
                            hit_nodes = ?hit_nodes,
                            miss_nodes = ?miss_nodes,
                            net_gain_tokens = round_n(*net_gain_tokens, 2),
                            coherence_energy = round_n(*coherence_energy, 4),
                            "DAG VoI decision"
                        );
                    }
                    VoIDecision::FullBypassWithAtomization {
                        reason,
                        net_gain_tokens,
                        coherence_energy,
                    } => {
                        tracing::info!(
                            target: "edkvm::dag_diag",
                            dag_decision = "FALLBACK_FULL_ORACLE",
                            dag_fallback_reason = %normalize_dag_fallback_reason(reason),
                            net_gain_tokens = round_n(*net_gain_tokens, 2),
                            coherence_energy = round_n(*coherence_energy, 4),
                            "DAG VoI decision"
                        );
                    }
                }
                match decision {
                    VoIDecision::AllCached { hit_nodes, .. } => {
                        let fused = DualTrackFusionEngine::fuse_with_optional_slm(
                            &dag,
                            &cached_answers,
                            hit_nodes.len(),
                            0,
                            Some(self.slm.as_ref()),
                            &config.local_decoder_base_url,
                            &config.local_decoder_model,
                        )
                        .await;
                        match assessment.tier {
                            CacheTier::L1Private => {
                                self.counters
                                    .l1_private_hits
                                    .fetch_add(1, Ordering::Relaxed);
                            }
                            CacheTier::L2GlobalShared => {
                                self.counters.l2_global_hits.fetch_add(1, Ordering::Relaxed);
                            }
                            CacheTier::Bypass => {}
                        }
                        self.counters
                            .dag_full_assembly_hits
                            .fetch_add(1, Ordering::Relaxed);
                        self.counters
                            .dag_partial_hits
                            .fetch_add(1, Ordering::Relaxed);
                        let out_est = estimate_tokens(&fused.text).max(cached_output_tokens);
                        if !skip_composite_writeback {
                            let _ = self
                                .store_atomic(
                                    &assessment,
                                    effective_query,
                                    &fused.text,
                                    Some("stop"),
                                    false,
                                    None,
                                    scope.expects_json,
                                    full_emb,
                                    full_sparse,
                                    &full_fp,
                                    &active_model,
                                    prompt_tokens_est,
                                    out_est,
                                    config,
                                )
                                .await;
                        }
                        self.roi_gate
                            .observe_output_tokens(&assessment.effective_namespace, out_est);
                        self.record_token_totals(prompt_tokens_est, out_est, 0, 0, t0);
                        let latency_ms = round_n(t0.elapsed().as_secs_f64() * 1000.0, 2);
                        return Ok(SharedGatewayOutcome {
                            response_text: fused.text,
                            route: RouteTier::LocalDirect,
                            cache_tier: assessment.tier,
                            namespace: assessment.effective_namespace,
                            guard_reason: BypassReason::None,
                            writeback_skipped: skip_composite_writeback,
                            was_partial_hit: true,
                            was_coalesced: false,
                            was_decontextualized: assessment.was_decontextualized,
                            dag_node_count: dag.nodes.len(),
                            dag_cached_nodes: hit_nodes.len(),
                            dag_miss_nodes: 0,
                            similarity_score: round_n(min_hit_score, 4),
                            risk_score: round_n((1.0 - min_hit_score).max(0.0), 4),
                            lambda_t: full_probe.active_lambda,
                            prompt_tokens_est,
                            output_tokens_est: out_est,
                            upstream_prompt_tokens: 0,
                            upstream_output_tokens: 0,
                            upstream_cached_tokens: 0,
                            path_b_anchor_tokens: 0,
                            tokens_saved_est: prompt_tokens_est + out_est,
                            output_tokens_saved_est: out_est,
                            latency_ms,
                            middleware_overhead_ms: latency_ms,
                            embed_ms: round_n(total_embed_ms, 2),
                            rerank_ms: round_n(total_rerank_ms, 2),
                            upstream_ttft_ms: 0.0,
                            upstream_total_ms: 0.0,
                            tool_calls: None,
                            finish_reason: Some("stop".to_string()),
                            fail_open_triggered: emb_fail_open,
                            decision_stage: "DAG_FULL_ASSEMBLY",
                            reranker_triggered: any_ce_triggered,
                            reranker_score: full_probe.reranker_score,
                            roi_gate_bypassed: any_roi_bypassed,
                            dag_decision: Some("DAG_FULL_ASSEMBLY"),
                            hit_storage_namespace: None,
                            hit_key: None,
                        });
                    }
                    VoIDecision::DeltaPartialHit {
                        hit_nodes,
                        miss_nodes,
                        ..
                    } => {
                        // Tool-enabled partial-hit path (P0-4 + P0-5): preserve system + tools + prior turns prefix!
                        if scope.has_tools {
                            let prefix_tool_ctx = if config.enable_tool_partial_delta_hint
                                && upstream_context
                                    .and_then(|c| c.tool_choice.as_ref())
                                    .and_then(|v| v.as_str())
                                    != Some("required")
                            {
                                build_prefix_safe_tool_delta_context(
                                    upstream_context,
                                    &dag,
                                    &cached_answers,
                                    &hit_nodes,
                                )
                            } else {
                                None
                            };
                            let used_prefix_hint = prefix_tool_ctx.is_some();
                            let call_ctx = prefix_tool_ctx.as_ref().or(upstream_context);
                            let mw_ms = round_n(t0.elapsed().as_secs_f64() * 1000.0, 2);
                            let up = self
                                .call_upstream_oracle(raw_query, call_ctx, config, reference_qa)
                                .await?;
                            let out_est = estimate_tokens(&up.answer).max(up.output_tokens).max(4);
                            let up_has_tools =
                                up.tool_calls.as_ref().is_some_and(|tc| !tc.is_empty());
                            let reported_prompt = if up.prompt_tokens > 0 {
                                up.prompt_tokens.max(up.upstream_cached_tokens)
                            } else {
                                prompt_tokens_est.max(up.upstream_cached_tokens)
                            };
                            let wb_ok = if !skip_composite_writeback {
                                let shared_ns_mirror = (assessment.tier
                                    == CacheTier::L2GlobalShared
                                    && atomic_ns != assessment.effective_namespace)
                                    .then_some(atomic_ns.as_str());
                                let (atomic_ok, _) = self
                                    .store_atomic_with_shared_mirror(
                                        &assessment,
                                        shared_ns_mirror,
                                        true,
                                        effective_query,
                                        &up.answer,
                                        up.finish_reason.as_deref(),
                                        up_has_tools,
                                        up.tool_calls.as_deref(),
                                        scope.expects_json,
                                        full_emb,
                                        full_sparse,
                                        &full_fp,
                                        &active_model,
                                        reported_prompt,
                                        out_est,
                                        config,
                                    )
                                    .await;
                                let traj_ok = if scope.multi_turn_context.is_some() {
                                    if let Some((t_ns, t_key)) = Self::trajectory_namespace_and_key(
                                        scope,
                                        &assessment.effective_namespace,
                                        upstream_context,
                                    ) {
                                        self.store_exact_trajectory(
                                            &t_ns,
                                            &t_key,
                                            assessment.tier,
                                            assessment.half_life,
                                            assessment.half_life_secs,
                                            effective_query,
                                            &up.answer,
                                            up.finish_reason.as_deref(),
                                            up_has_tools,
                                            up.tool_calls.as_deref(),
                                            scope.expects_json,
                                            &active_model,
                                            reported_prompt,
                                            out_est,
                                            config,
                                        )
                                        .await
                                    } else {
                                        false
                                    }
                                } else {
                                    false
                                };
                                atomic_ok || traj_ok
                            } else {
                                false
                            };
                            if used_prefix_hint {
                                self.counters
                                    .dag_partial_delta_hits
                                    .fetch_add(1, Ordering::Relaxed);
                                self.counters
                                    .dag_partial_hits
                                    .fetch_add(1, Ordering::Relaxed);
                            }
                            self.roi_gate
                                .observe_output_tokens(&assessment.effective_namespace, out_est);
                            self.record_token_totals(
                                reported_prompt,
                                out_est,
                                up.prompt_tokens,
                                up.output_tokens,
                                t0,
                            );
                            let latency_ms = round_n(t0.elapsed().as_secs_f64() * 1000.0, 2);
                            return Ok(SharedGatewayOutcome {
                                response_text: up.answer,
                                route: if used_prefix_hint {
                                    RouteTier::SurgicalPatch
                                } else {
                                    RouteTier::FullOracle
                                },
                                cache_tier: assessment.tier,
                                namespace: assessment.effective_namespace,
                                guard_reason: BypassReason::None,
                                writeback_skipped: skip_composite_writeback || !wb_ok,
                                was_partial_hit: used_prefix_hint,
                                was_coalesced: false,
                                was_decontextualized: assessment.was_decontextualized,
                                dag_node_count: dag.nodes.len(),
                                dag_cached_nodes: hit_nodes.len(),
                                dag_miss_nodes: miss_nodes.len(),
                                similarity_score: round_n(min_hit_score, 4),
                                risk_score: round_n(dag.coherence_energy, 4),
                                lambda_t: full_probe.active_lambda,
                                prompt_tokens_est: reported_prompt,
                                output_tokens_est: out_est,
                                upstream_prompt_tokens: up.prompt_tokens,
                                upstream_output_tokens: up.output_tokens,
                                upstream_cached_tokens: up.upstream_cached_tokens,
                                path_b_anchor_tokens: 0,
                                tokens_saved_est: 0,
                                output_tokens_saved_est: 0,
                                latency_ms,
                                middleware_overhead_ms: mw_ms,
                                embed_ms: round_n(total_embed_ms, 2),
                                rerank_ms: round_n(total_rerank_ms, 2),
                                upstream_ttft_ms: up.upstream_ttft_ms,
                                upstream_total_ms: up.upstream_total_ms,
                                tool_calls: up.tool_calls,
                                finish_reason: up.finish_reason,
                                fail_open_triggered: emb_fail_open,
                                decision_stage: if used_prefix_hint {
                                    "DAG_TOOL_PREFIX_DELTA"
                                } else {
                                    "FALLBACK_FULL_ORACLE"
                                },
                                reranker_triggered: any_ce_triggered,
                                reranker_score: full_probe.reranker_score,
                                roi_gate_bypassed: any_roi_bypassed,
                                dag_decision: Some(if used_prefix_hint {
                                    "DAG_TOOL_PREFIX_DELTA"
                                } else {
                                    "FALLBACK_FULL_ORACLE"
                                }),
                                hit_storage_namespace: None,
                                hit_key: None,
                            });
                        }

                        let delta_prompt = DualTrackFusionEngine::build_delta_prompt(
                            &dag,
                            &cached_answers,
                            &miss_nodes,
                        );
                        let miss_only_tokens: usize = miss_nodes
                            .iter()
                            .filter_map(|&id| dag.nodes.get(id))
                            .map(|n| n.estimated_prompt_tokens)
                            .sum();
                        let delta_prompt_tokens = estimate_tokens(&delta_prompt).max(6);
                        let anchor_overhead = delta_prompt_tokens.saturating_sub(miss_only_tokens);

                        let (delta_hybrid, _, d_emb_ms) =
                            self.embed_hybrid_timed(&delta_prompt, config).await;
                        total_embed_ms += d_emb_ms;
                        let delta_emb = delta_hybrid.dense;
                        let delta_fp = extract_symbolic_fingerprint_with_sparse(
                            &delta_prompt,
                            delta_hybrid.sparse_tokens,
                        );
                        let delta_ctx = build_delta_upstream_context(
                            upstream_context,
                            &delta_prompt,
                            &active_model,
                        );
                        let mw_ms = round_n(t0.elapsed().as_secs_f64() * 1000.0, 2);
                        let (delta_res, was_coalesced, _) = self
                            .resolve_with_singleflight(
                                &assessment,
                                &delta_prompt,
                                &delta_prompt,
                                &delta_emb,
                                &delta_fp,
                                delta_ctx.as_ref(),
                                config,
                                reference_qa,
                                None,
                            )
                            .await?;

                        if !was_coalesced && anchor_overhead > 0 {
                            self.counters
                                .path_b_anchor_prompt_tokens
                                .fetch_add(anchor_overhead as u64, Ordering::Relaxed);
                        }

                        let delta_parts = DualTrackFusionEngine::split_delta_response(
                            &miss_nodes,
                            &delta_res.answer,
                        );
                        let has_tools = delta_res
                            .tool_calls
                            .as_ref()
                            .is_some_and(|tc| !tc.is_empty());
                        let mut resolved_all = cached_answers.clone();
                        for (&mid, ans) in &delta_parts {
                            resolved_all.insert(mid, ans.clone());
                            if node_volatile.get(mid).copied().unwrap_or(false) {
                                continue;
                            }
                            if let Some(node) = dag.nodes.get(mid) {
                                let emb =
                                    node_embs.remove(&mid).unwrap_or_else(|| delta_emb.clone());
                                let sp = node_sparses.remove(&mid).unwrap_or_default();
                                let fp = node_fps.remove(&mid).unwrap_or_else(|| {
                                    extract_symbolic_fingerprint(&node.normalized_query)
                                });
                                let node_preds = dag.premise_predecessors(mid);
                                let share_atom = Self::can_probe_shared_atomic(
                                    &assessment,
                                    !node_preds.is_empty(),
                                    &node.normalized_query,
                                    config,
                                );
                                let atom_out = estimate_tokens(ans).max(4);
                                let _ = self
                                    .store_atomic_with_shared_mirror(
                                        &assessment,
                                        share_atom.then_some(atomic_ns.as_str()),
                                        false,
                                        &node.normalized_query,
                                        ans,
                                        delta_res.finish_reason.as_deref(),
                                        has_tools,
                                        delta_res.tool_calls.as_deref(),
                                        scope.expects_json,
                                        emb,
                                        sp,
                                        &fp,
                                        &active_model,
                                        node.estimated_prompt_tokens,
                                        atom_out,
                                        config,
                                    )
                                    .await;
                            }
                        }

                        let fused = DualTrackFusionEngine::fuse_with_optional_slm(
                            &dag,
                            &resolved_all,
                            hit_nodes.len(),
                            miss_nodes.len(),
                            Some(self.slm.as_ref()),
                            &config.local_decoder_base_url,
                            &config.local_decoder_model,
                        )
                        .await;
                        let total_out_est = estimate_tokens(&fused.text)
                            .max(cached_output_tokens + delta_res.output_tokens);
                        let reported_prompt =
                            prompt_tokens_est.max(delta_res.upstream_cached_tokens);
                        let out_saved = total_out_est.saturating_sub(delta_res.output_tokens);
                        let total_saved = (reported_prompt + total_out_est)
                            .saturating_sub(delta_res.prompt_tokens + delta_res.output_tokens);

                        if !skip_composite_writeback {
                            let _ = self
                                .store_atomic(
                                    &assessment,
                                    effective_query,
                                    &fused.text,
                                    delta_res.finish_reason.as_deref(),
                                    has_tools,
                                    delta_res.tool_calls.as_deref(),
                                    scope.expects_json,
                                    full_emb,
                                    full_sparse,
                                    &full_fp,
                                    &active_model,
                                    reported_prompt,
                                    total_out_est,
                                    config,
                                )
                                .await;
                            if scope.multi_turn_context.is_some() {
                                if let Some((t_ns, t_key)) = Self::trajectory_namespace_and_key(
                                    scope,
                                    &assessment.effective_namespace,
                                    upstream_context,
                                ) {
                                    let _ = self
                                        .store_exact_trajectory(
                                            &t_ns,
                                            &t_key,
                                            assessment.tier,
                                            assessment.half_life,
                                            assessment.half_life_secs,
                                            effective_query,
                                            &fused.text,
                                            delta_res.finish_reason.as_deref(),
                                            has_tools,
                                            delta_res.tool_calls.as_deref(),
                                            scope.expects_json,
                                            &active_model,
                                            reported_prompt,
                                            total_out_est,
                                            config,
                                        )
                                        .await;
                                }
                            }
                        }

                        self.counters
                            .dag_partial_delta_hits
                            .fetch_add(1, Ordering::Relaxed);
                        self.counters
                            .dag_partial_hits
                            .fetch_add(1, Ordering::Relaxed);
                        self.roi_gate
                            .observe_output_tokens(&assessment.effective_namespace, total_out_est);
                        self.record_token_totals(
                            reported_prompt,
                            total_out_est,
                            delta_res.prompt_tokens,
                            delta_res.output_tokens,
                            t0,
                        );
                        let latency_ms = round_n(t0.elapsed().as_secs_f64() * 1000.0, 2);
                        return Ok(SharedGatewayOutcome {
                            response_text: fused.text,
                            route: RouteTier::SurgicalPatch,
                            cache_tier: assessment.tier,
                            namespace: assessment.effective_namespace,
                            guard_reason: BypassReason::None,
                            writeback_skipped: skip_composite_writeback,
                            was_partial_hit: true,
                            was_coalesced,
                            was_decontextualized: assessment.was_decontextualized,
                            dag_node_count: dag.nodes.len(),
                            dag_cached_nodes: hit_nodes.len(),
                            dag_miss_nodes: miss_nodes.len(),
                            similarity_score: round_n(min_hit_score, 4),
                            risk_score: round_n(dag.coherence_energy, 4),
                            lambda_t: full_probe.active_lambda,
                            prompt_tokens_est: reported_prompt,
                            output_tokens_est: total_out_est,
                            upstream_prompt_tokens: delta_res.prompt_tokens,
                            upstream_output_tokens: delta_res.output_tokens,
                            upstream_cached_tokens: delta_res.upstream_cached_tokens,
                            path_b_anchor_tokens: if was_coalesced { 0 } else { anchor_overhead },
                            tokens_saved_est: total_saved,
                            output_tokens_saved_est: out_saved,
                            latency_ms,
                            middleware_overhead_ms: mw_ms,
                            embed_ms: round_n(total_embed_ms, 2),
                            rerank_ms: round_n(total_rerank_ms, 2),
                            upstream_ttft_ms: delta_res.upstream_ttft_ms,
                            upstream_total_ms: delta_res.upstream_total_ms,
                            tool_calls: delta_res.tool_calls,
                            finish_reason: delta_res.finish_reason,
                            fail_open_triggered: emb_fail_open,
                            decision_stage: "DAG_PARTIAL_DELTA",
                            reranker_triggered: any_ce_triggered,
                            reranker_score: full_probe.reranker_score,
                            roi_gate_bypassed: any_roi_bypassed,
                            dag_decision: Some("DAG_PARTIAL_DELTA"),
                            hit_storage_namespace: None,
                            hit_key: None,
                        });
                    }
                    VoIDecision::FullBypassWithAtomization { reason, .. } => {
                        let norm_reason = normalize_dag_fallback_reason(&reason);
                        *self
                            .counters
                            .dag_fallback_counts
                            .entry(norm_reason.to_string())
                            .or_insert(0) += 1;

                        let trajectory_target = scope.multi_turn_context.as_ref().and_then(|_| {
                            Self::trajectory_namespace_and_key(
                                scope,
                                &assessment.effective_namespace,
                                upstream_context,
                            )
                        });
                        let wb_ctx =
                            (!skip_composite_writeback).then(|| DetachedWritebackContext {
                                assessment: assessment.clone(),
                                shared_atomic_ns: (assessment.tier == CacheTier::L2GlobalShared
                                    && atomic_ns != assessment.effective_namespace)
                                    .then_some(atomic_ns.clone()),
                                effective_query: effective_query.to_string(),
                                embedding: full_emb.clone(),
                                sparse_weights: full_sparse.clone(),
                                fp: full_fp.clone(),
                                expects_json: scope.expects_json,
                                model_version: active_model.clone(),
                                near_miss: full_probe.near_miss.clone(),
                                write_atomic: true,
                                trajectory_target,
                                suffix_trajectory_target: None,
                                atomize_dag: None,
                            });
                        let mw_ms = round_n(t0.elapsed().as_secs_f64() * 1000.0, 2);
                        let (up, was_coalesced, wb_ok) = self
                            .resolve_with_singleflight(
                                &assessment,
                                effective_query,
                                raw_query,
                                &full_emb,
                                &full_fp,
                                upstream_context,
                                config,
                                reference_qa,
                                wb_ctx,
                            )
                            .await?;

                        let out_est = estimate_tokens(&up.answer).max(up.output_tokens).max(4);
                        let has_tools = up.tool_calls.as_ref().is_some_and(|tc| !tc.is_empty());
                        if wb_ok && !has_tools {
                            self.spawn_background_atomize(
                                DetachedAtomizeContext {
                                    dag: dag.clone(),
                                    node_volatile,
                                    assessment: assessment.clone(),
                                    atomic_ns: atomic_ns.clone(),
                                    expects_json: scope.expects_json,
                                    model_version: active_model.clone(),
                                },
                                up.answer.clone(),
                                config.clone(),
                            );
                        }

                        let reported_prompt = if up.prompt_tokens > 0 {
                            up.prompt_tokens.max(up.upstream_cached_tokens)
                        } else {
                            prompt_tokens_est.max(up.upstream_cached_tokens)
                        };
                        let tokens_saved = if was_coalesced {
                            reported_prompt + out_est
                        } else {
                            0
                        };
                        let out_saved = if was_coalesced { out_est } else { 0 };
                        self.roi_gate
                            .observe_output_tokens(&assessment.effective_namespace, out_est);
                        self.record_token_totals(
                            reported_prompt,
                            out_est,
                            up.prompt_tokens,
                            up.output_tokens,
                            t0,
                        );
                        let latency_ms = round_n(t0.elapsed().as_secs_f64() * 1000.0, 2);
                        return Ok(SharedGatewayOutcome {
                            response_text: up.answer,
                            route: if was_coalesced {
                                RouteTier::LocalDirect
                            } else {
                                RouteTier::FullOracle
                            },
                            cache_tier: assessment.tier,
                            namespace: assessment.effective_namespace,
                            guard_reason: BypassReason::None,
                            writeback_skipped: skip_composite_writeback || !wb_ok,
                            was_partial_hit: false,
                            was_coalesced,
                            was_decontextualized: assessment.was_decontextualized,
                            dag_node_count: dag.nodes.len(),
                            dag_cached_nodes: 0,
                            dag_miss_nodes: dag.nodes.len(),
                            similarity_score: 0.0,
                            risk_score: round_n(dag.coherence_energy.max(0.5), 4),
                            lambda_t: full_probe.active_lambda,
                            prompt_tokens_est: reported_prompt,
                            output_tokens_est: out_est,
                            upstream_prompt_tokens: up.prompt_tokens,
                            upstream_output_tokens: up.output_tokens,
                            upstream_cached_tokens: up.upstream_cached_tokens,
                            path_b_anchor_tokens: 0,
                            tokens_saved_est: tokens_saved,
                            output_tokens_saved_est: out_saved,
                            latency_ms,
                            middleware_overhead_ms: mw_ms,
                            embed_ms: round_n(total_embed_ms, 2),
                            rerank_ms: round_n(total_rerank_ms, 2),
                            upstream_ttft_ms: up.upstream_ttft_ms,
                            upstream_total_ms: up.upstream_total_ms,
                            tool_calls: up.tool_calls,
                            finish_reason: up.finish_reason,
                            fail_open_triggered: emb_fail_open,
                            decision_stage: if was_coalesced {
                                "HIT_SINGLEFLIGHT"
                            } else {
                                full_probe.decision_stage
                            },
                            reranker_triggered: any_ce_triggered,
                            reranker_score: full_probe.reranker_score,
                            roi_gate_bypassed: any_roi_bypassed,
                            dag_decision: Some("FALLBACK_FULL_ORACLE"),
                            hit_storage_namespace: None,
                            hit_key: None,
                        });
                    }
                }
            }
        }

        // 4. Atomic Miss -> Detached Semantic Singleflight -> Upstream Oracle -> Store in L1/L2 + Near-Miss Audit.
        let shared_ns_mirror = (assessment.tier == CacheTier::L2GlobalShared
            && atomic_ns != assessment.effective_namespace)
            .then_some(atomic_ns);
        let trajectory_target = scope.multi_turn_context.as_ref().and_then(|_| {
            Self::trajectory_namespace_and_key(
                scope,
                &assessment.effective_namespace,
                upstream_context,
            )
        });
        let wb_ctx = (!raw_probe_volatile).then(|| DetachedWritebackContext {
            assessment: assessment.clone(),
            shared_atomic_ns: shared_ns_mirror,
            effective_query: effective_query.to_string(),
            embedding: full_emb.clone(),
            sparse_weights: full_sparse,
            fp: full_fp.clone(),
            expects_json: scope.expects_json,
            model_version: active_model,
            near_miss: full_probe.near_miss,
            write_atomic: true,
            trajectory_target,
            suffix_trajectory_target: None,
            atomize_dag: None,
        });
        let mw_ms = round_n(t0.elapsed().as_secs_f64() * 1000.0, 2);
        let (up, was_coalesced, wb_ok) = self
            .resolve_with_singleflight(
                &assessment,
                effective_query,
                raw_query,
                &full_emb,
                &full_fp,
                upstream_context,
                config,
                reference_qa,
                wb_ctx,
            )
            .await?;

        let out_est = estimate_tokens(&up.answer).max(up.output_tokens).max(4);
        let reported_prompt = if up.prompt_tokens > 0 {
            up.prompt_tokens.max(up.upstream_cached_tokens)
        } else {
            prompt_tokens_est.max(up.upstream_cached_tokens)
        };
        let tokens_saved = if was_coalesced {
            reported_prompt + out_est
        } else {
            0
        };
        let out_saved = if was_coalesced { out_est } else { 0 };
        self.roi_gate
            .observe_output_tokens(&assessment.effective_namespace, out_est);
        self.record_token_totals(
            reported_prompt,
            out_est,
            up.prompt_tokens,
            up.output_tokens,
            t0,
        );
        let latency_ms = round_n(t0.elapsed().as_secs_f64() * 1000.0, 2);

        Ok(SharedGatewayOutcome {
            response_text: up.answer,
            route: if was_coalesced {
                RouteTier::LocalDirect
            } else {
                RouteTier::FullOracle
            },
            cache_tier: assessment.tier,
            namespace: assessment.effective_namespace,
            guard_reason: BypassReason::None,
            writeback_skipped: raw_probe_volatile || !wb_ok,
            was_partial_hit: false,
            was_coalesced,
            was_decontextualized: assessment.was_decontextualized,
            dag_node_count: 1,
            dag_cached_nodes: usize::from(was_coalesced),
            dag_miss_nodes: usize::from(!was_coalesced),
            similarity_score: if was_coalesced { 1.0 } else { 0.0 },
            risk_score: if was_coalesced {
                0.0
            } else {
                round_n(full_probe.best_fused_risk, 4)
            },
            lambda_t: full_probe.active_lambda,
            prompt_tokens_est: reported_prompt,
            output_tokens_est: out_est,
            upstream_prompt_tokens: up.prompt_tokens,
            upstream_output_tokens: up.output_tokens,
            upstream_cached_tokens: up.upstream_cached_tokens,
            path_b_anchor_tokens: 0,
            tokens_saved_est: tokens_saved,
            output_tokens_saved_est: out_saved,
            latency_ms,
            middleware_overhead_ms: mw_ms,
            embed_ms: round_n(total_embed_ms, 2),
            rerank_ms: round_n(total_rerank_ms, 2),
            upstream_ttft_ms: up.upstream_ttft_ms,
            upstream_total_ms: up.upstream_total_ms,
            tool_calls: up.tool_calls,
            finish_reason: up.finish_reason,
            fail_open_triggered: emb_fail_open,
            decision_stage: if was_coalesced {
                "HIT_SINGLEFLIGHT"
            } else {
                full_probe.decision_stage
            },
            reranker_triggered: full_probe.reranker_triggered,
            reranker_score: full_probe.reranker_score,
            roi_gate_bypassed: full_probe.roi_gate_bypassed,
            dag_decision: None,
            hit_storage_namespace: None,
            hit_key: None,
        })
    }

    /// Streaming entrypoint for `POST /v1/chat/completions` (`stream: true`).
    ///
    /// **P0-2 Guarantee**: NEVER degrades any upstream path (`Bypass`, `LatentProbe`, compound DAG
    /// miss/partial-hit, budget fail-open, or `!enable_semantic_singleflight`) into blocking
    /// fake-streaming. Every upstream path streams live SSE chunks as soon as upstream emits them.
    #[allow(clippy::too_many_arguments)]
    pub async fn handle_chat_query_stream(
        self: &Arc<Self>,
        raw_query: &str,
        scope: &RequestScope,
        upstream_context: Option<&UpstreamChatContext>,
        include_usage: bool,
        config: &EdkvmConfig,
        reference_qa: &Arc<BTreeMap<String, String>>,
    ) -> EdkvmResult<SharedStreamPlan> {
        let plan = self
            .handle_chat_query_stream_inner(
                raw_query,
                scope,
                upstream_context,
                include_usage,
                config,
                reference_qa,
            )
            .await?;
        if let SharedStreamPlan::Immediate(ref outcome) = plan {
            if outcome.route == RouteTier::LocalDirect {
                self.record_tool_call_hits(outcome.tool_calls.as_deref());
                self.maybe_spawn_online_shadow_audit(
                    raw_query,
                    scope.expects_json,
                    outcome,
                    upstream_context,
                    config,
                    reference_qa,
                );
            }
        }
        Ok(plan)
    }

    #[allow(clippy::too_many_arguments)]
    async fn handle_chat_query_stream_inner(
        self: &Arc<Self>,
        raw_query: &str,
        scope: &RequestScope,
        upstream_context: Option<&UpstreamChatContext>,
        include_usage: bool,
        config: &EdkvmConfig,
        reference_qa: &Arc<BTreeMap<String, String>>,
    ) -> EdkvmResult<SharedStreamPlan> {
        let t0 = Instant::now();
        let assessment = assess_epistemic_scope(raw_query, scope, config);
        let prompt_tokens_est = estimate_chat_context_tokens(raw_query, upstream_context).max(6);

        // 1. Hard Bypass -> immediate live upstream stream (<2 ms middleware overhead, zero blocking!).
        if assessment.tier == CacheTier::Bypass {
            self.counters.total_requests.fetch_add(1, Ordering::Relaxed);
            self.counters
                .bypass_requests
                .fetch_add(1, Ordering::Relaxed);
            let mut guard_reason = SecurityGuard::inspect_request(raw_query, scope, config);
            if guard_reason == BypassReason::None
                && assessment
                    .taint_reason
                    .as_deref()
                    .is_some_and(|r| r.contains("VOLATILE"))
            {
                guard_reason = BypassReason::VolatileIntent;
            }
            *self
                .counters
                .bypass_reason_counts
                .entry(guard_reason)
                .or_insert(0) += 1;
            let mw_ms = round_n(t0.elapsed().as_secs_f64() * 1000.0, 2);
            return Ok(SharedStreamPlan::LiveSingleflight(
                self.spawn_direct_live_stream(
                    raw_query.to_string(),
                    upstream_context.cloned(),
                    config.clone(),
                    Arc::clone(reference_qa),
                    None,
                    Vec::new(),
                    RouteTier::FullOracle,
                    CacheTier::Bypass,
                    assessment.effective_namespace,
                    guard_reason,
                    "BYPASS",
                    true,
                    false,
                    assessment.was_decontextualized,
                    false,
                    false,
                    None,
                    1,
                    0,
                    1,
                    None,
                    1.0,
                    config.crc_risk_threshold,
                    prompt_tokens_est,
                    mw_ms,
                    0.0,
                    0.0,
                    include_usage,
                ),
            ));
        }

        // Passive Cross-Context Tool-Result Harvesting on streaming Agent `role: tool` loops.
        if scope.has_tool_messages && config.enable_tool_result_cache {
            self.harvest_tool_observations(scope, upstream_context, config)
                .await;
        }

        // 2. Tier 1 Exact Trajectory Cache + Tier 1.5 Cross-Context Suffix Tool-Loop Synthesis Cache.
        if scope.has_tool_messages && config.cache_tool_calls {
            if let Some((traj_ns, traj_key)) = Self::trajectory_namespace_and_key(
                scope,
                &assessment.effective_namespace,
                upstream_context,
            ) {
                if let Some(hit) = self
                    .try_lookup_exact_trajectory(
                        &traj_ns,
                        &traj_key,
                        prompt_tokens_est,
                        t0,
                        assessment.tier,
                        &assessment.effective_namespace,
                        config,
                    )
                    .await
                {
                    self.counters.total_requests.fetch_add(1, Ordering::Relaxed);
                    return Ok(SharedStreamPlan::Immediate(hit));
                }
                let suffix_target = Self::suffix_trajectory_namespace_and_key(
                    scope,
                    &assessment,
                    upstream_context,
                    config,
                );
                if let Some((ref s_ns, ref s_key)) = suffix_target {
                    if let Some(hit) = self
                        .try_lookup_trajectory_with_stage(
                            s_ns,
                            s_key,
                            prompt_tokens_est,
                            t0,
                            assessment.tier,
                            &assessment.effective_namespace,
                            "HIT_TOOL_SUFFIX_SYNTHESIS",
                            config,
                        )
                        .await
                    {
                        self.counters.total_requests.fetch_add(1, Ordering::Relaxed);
                        return Ok(SharedStreamPlan::Immediate(hit));
                    }
                }
                self.counters.total_requests.fetch_add(1, Ordering::Relaxed);
                let active_model = resolve_active_model(scope, upstream_context, config);
                let dim = self.embedder.dim().max(config.embed_vector_dim).max(1);
                let mut sentinel_emb = vec![0.0_f32; dim];
                sentinel_emb[0] = 1.0;
                let wb_ctx = DetachedWritebackContext {
                    assessment: assessment.clone(),
                    shared_atomic_ns: None,
                    effective_query: raw_query.trim().to_string(),
                    embedding: sentinel_emb.clone(),
                    sparse_weights: BTreeMap::new(),
                    fp: SymbolicFingerprint::default(),
                    expects_json: scope.expects_json,
                    model_version: active_model,
                    near_miss: None,
                    write_atomic: false,
                    trajectory_target: Some((traj_ns.clone(), traj_key.clone())),
                    suffix_trajectory_target: suffix_target,
                    atomize_dag: None,
                };
                let mw_ms = round_n(t0.elapsed().as_secs_f64() * 1000.0, 2);
                if !config.enable_semantic_singleflight {
                    return Ok(SharedStreamPlan::LiveSingleflight(
                        self.spawn_direct_live_stream(
                            raw_query.to_string(),
                            upstream_context.cloned(),
                            config.clone(),
                            Arc::clone(reference_qa),
                            Some(wb_ctx),
                            Vec::new(),
                            RouteTier::FullOracle,
                            assessment.tier,
                            assessment.effective_namespace,
                            BypassReason::None,
                            "MISS_TRAJECTORY",
                            false,
                            false,
                            assessment.was_decontextualized,
                            false,
                            false,
                            None,
                            1,
                            0,
                            1,
                            None,
                            0.0,
                            config.crc_risk_threshold,
                            prompt_tokens_est,
                            mw_ms,
                            0.0,
                            0.0,
                            include_usage,
                        ),
                    ));
                }
                let sym_hash = fnv1a32(&traj_key) as u64;
                let sig = InFlightSignature {
                    bucket_key: traj_ns,
                    canonical_query: traj_key.clone(),
                    embedding: sentinel_emb,
                    symbolic_hash: sym_hash,
                };
                match self.singleflight.acquire(sig, |leader| {
                    leader.symbolic_hash == sym_hash && leader.canonical_query == traj_key
                }) {
                    FlightTicket::Leader(guard, rx) => {
                        self.spawn_detached_singleflight_leader(
                            guard,
                            raw_query.to_string(),
                            upstream_context.cloned(),
                            config.clone(),
                            Arc::clone(reference_qa),
                            Some(wb_ctx),
                        );
                        return Ok(SharedStreamPlan::LiveSingleflight(
                            SharedStreamSubscription {
                                prefill_chunks: Vec::new(),
                                rx,
                                route: RouteTier::FullOracle,
                                cache_tier: assessment.tier,
                                namespace: assessment.effective_namespace,
                                guard_reason: BypassReason::None,
                                decision_stage: "MISS_TRAJECTORY",
                                writeback_skipped: false,
                                was_partial_hit: false,
                                was_coalesced: false,
                                was_decontextualized: assessment.was_decontextualized,
                                fail_open_triggered: false,
                                reranker_triggered: false,
                                reranker_score: None,
                                dag_node_count: 1,
                                dag_cached_nodes: 0,
                                dag_miss_nodes: 1,
                                dag_decision: None,
                                risk_score: 0.0,
                                lambda_t: config.crc_risk_threshold,
                                prompt_tokens_est,
                                middleware_overhead_ms: mw_ms,
                                embed_ms: 0.0,
                                rerank_ms: 0.0,
                                include_usage,
                                singleflight: Arc::clone(&self.singleflight),
                            },
                        ));
                    }
                    FlightTicket::Follower(prefill_chunks, rx) => {
                        return Ok(SharedStreamPlan::LiveSingleflight(
                            SharedStreamSubscription {
                                prefill_chunks,
                                rx,
                                route: RouteTier::LocalDirect,
                                cache_tier: assessment.tier,
                                namespace: assessment.effective_namespace,
                                guard_reason: BypassReason::None,
                                decision_stage: "HIT_SINGLEFLIGHT",
                                writeback_skipped: false,
                                was_partial_hit: false,
                                was_coalesced: true,
                                was_decontextualized: assessment.was_decontextualized,
                                fail_open_triggered: false,
                                reranker_triggered: false,
                                reranker_score: None,
                                dag_node_count: 1,
                                dag_cached_nodes: 1,
                                dag_miss_nodes: 0,
                                dag_decision: None,
                                risk_score: 0.0,
                                lambda_t: config.crc_risk_threshold,
                                prompt_tokens_est,
                                middleware_overhead_ms: mw_ms,
                                embed_ms: 0.0,
                                rerank_ms: 0.0,
                                include_usage,
                                singleflight: Arc::clone(&self.singleflight),
                            },
                        ));
                    }
                }
            }
        }

        // 3. Hard-budgeted lookup phase (P0-2): if sidecar/lookup exceeds `cache_lookup_budget_ms`,
        // fail open IMMEDIATELY into a live upstream SSE stream without blocking TTFT!
        enum StreamLookupResult {
            ImmediateHit(SharedGatewayOutcome),
            LatentBypass {
                guard_reason: BypassReason,
                assessment: EpistemicAssessment,
                emb_fail_open: bool,
                total_embed_ms: f64,
                total_rerank_ms: f64,
                dag_node_count: usize,
                any_ce_triggered: bool,
                reranker_score: Option<f64>,
            },
            FullAtomicHit {
                assessment: EpistemicAssessment,
                full_hybrid: HybridEmbeddingResult,
                emb_fail_open: bool,
                full_fp: SymbolicFingerprint,
                full_probe: AtomicLookupOutcome,
                total_embed_ms: f64,
            },
            DagAllCached {
                assessment: EpistemicAssessment,
                dag: CausalQueryDag,
                hit_nodes: Vec<usize>,
                cached_answers: BTreeMap<usize, String>,
                cached_output_tokens: usize,
                min_hit_score: f64,
                full_hybrid: HybridEmbeddingResult,
                full_fp: SymbolicFingerprint,
                full_probe: AtomicLookupOutcome,
                emb_fail_open: bool,
                any_ce_triggered: bool,
                any_roi_bypassed: bool,
                skip_composite_writeback: bool,
                total_embed_ms: f64,
                total_rerank_ms: f64,
            },
            DagDeltaPartialHit {
                assessment: EpistemicAssessment,
                dag: CausalQueryDag,
                node_volatile: Vec<bool>,
                hit_nodes: Vec<usize>,
                miss_nodes: Vec<usize>,
                cached_answers: BTreeMap<usize, String>,
                full_hybrid: HybridEmbeddingResult,
                full_fp: SymbolicFingerprint,
                full_probe: AtomicLookupOutcome,
                emb_fail_open: bool,
                any_ce_triggered: bool,
                skip_composite_writeback: bool,
                total_embed_ms: f64,
                total_rerank_ms: f64,
            },
            DagFullBypass {
                assessment: EpistemicAssessment,
                dag: CausalQueryDag,
                node_volatile: Vec<bool>,
                norm_reason: &'static str,
                full_hybrid: HybridEmbeddingResult,
                full_fp: SymbolicFingerprint,
                full_probe: AtomicLookupOutcome,
                emb_fail_open: bool,
                any_ce_triggered: bool,
                skip_composite_writeback: bool,
                total_embed_ms: f64,
                total_rerank_ms: f64,
            },
            AtomicMiss {
                assessment: EpistemicAssessment,
                full_hybrid: HybridEmbeddingResult,
                full_fp: SymbolicFingerprint,
                full_probe: AtomicLookupOutcome,
                emb_fail_open: bool,
                raw_probe_volatile: bool,
                total_embed_ms: f64,
                total_rerank_ms: f64,
            },
        }

        let budget_ms = config.cache_lookup_budget_ms.max(20);
        let fallback_ns = assessment.effective_namespace.clone();
        let fallback_tier = assessment.tier;
        let fallback_dectx = assessment.was_decontextualized;

        let lookup_fut = async {
            let mut assessment = assessment;
            let mut total_embed_ms = 0.0_f64;

            // Exact multi-turn trajectory check + Topic-Switch L2 Promotion.
            if !scope.has_tool_messages && scope.multi_turn_context.is_some() {
                if let Some((traj_ns, traj_key)) = Self::trajectory_namespace_and_key(
                    scope,
                    &assessment.effective_namespace,
                    upstream_context,
                ) {
                    if let Some(hit) = self
                        .try_lookup_exact_trajectory(
                            &traj_ns,
                            &traj_key,
                            prompt_tokens_est,
                            t0,
                            assessment.tier,
                            &assessment.effective_namespace,
                            config,
                        )
                        .await
                    {
                        return StreamLookupResult::ImmediateHit(hit);
                    }
                }
                total_embed_ms += self
                    .maybe_promote_topic_switch_assessment(
                        raw_query,
                        scope,
                        config,
                        &mut assessment,
                    )
                    .await;
            }

            let effective_query = assessment.content_key_query.as_str();
            let raw_user_query = assessment.raw_user_query.as_str();

            // Stage-0 Zero-Embed O(1) exact pre-check for streaming requests.
            if let Some(exact_hit) = self
                .try_zero_embed_exact_hit(
                    &assessment,
                    scope,
                    effective_query,
                    raw_user_query,
                    prompt_tokens_est,
                    t0,
                    total_embed_ms,
                    config,
                    reference_qa,
                )
                .await
            {
                return StreamLookupResult::ImmediateHit(exact_hit);
            }

            let (full_hybrid, raw_emb_dense, emb_fail_open, q_emb_ms) =
                if effective_query == raw_user_query {
                    let (h, fo, ms) = self.embed_hybrid_timed(effective_query, config).await;
                    let rd = h.dense.clone();
                    (h, rd, fo, ms)
                } else {
                    let pair = vec![effective_query.to_string(), raw_user_query.to_string()];
                    let (mut hs, fo, ms) = self.embed_hybrid_batch_fail_open(&pair, config).await;
                    let raw_h = hs.pop().unwrap_or_else(|| HybridEmbeddingResult {
                        dense: vec![0.0_f32; self.embedder.dim().max(1)],
                        sparse: BTreeMap::new(),
                        sparse_tokens: Vec::new(),
                        embed_model_id: "fallback".to_string(),
                        used_remote: false,
                        used_remote_sparse: false,
                    });
                    let eff_h = hs.pop().unwrap_or_else(|| raw_h.clone());
                    (eff_h, raw_h.dense, fo, ms)
                };
            total_embed_ms += q_emb_ms;

            let mut raw_probe_volatile = false;
            if let Some(probe_scores) = self.probes.score_query(&raw_emb_dense) {
                let is_pii = config.enable_pii_guard && probe_scores.is_pii;
                let is_vol = config.bypass_volatile_intents && probe_scores.is_volatile;
                let compound_dag_candidate = !is_pii
                    && is_vol
                    && config.enable_dag_partial_hit
                    && !scope.expects_json
                    && CausalDagDecomposer::decompose(raw_user_query).is_compound;
                if is_pii || (is_vol && !compound_dag_candidate) {
                    return StreamLookupResult::LatentBypass {
                        guard_reason: if is_pii {
                            BypassReason::PiiCredential
                        } else {
                            BypassReason::VolatileIntent
                        },
                        assessment,
                        emb_fail_open,
                        total_embed_ms,
                        total_rerank_ms: 0.0,
                        dag_node_count: 1,
                        any_ce_triggered: false,
                        reranker_score: None,
                    };
                }
                raw_probe_volatile = is_vol;
            }

            let full_fp = extract_symbolic_fingerprint_with_sparse(
                effective_query,
                full_hybrid.sparse_tokens.clone(),
            );
            let full_probe = if raw_probe_volatile {
                AtomicLookupOutcome {
                    hit: None,
                    hit_path: HitRoutePath::FastNoCe,
                    decision_stage: "BYPASS_LATENT_PROBE",
                    reranker_triggered: false,
                    reranker_score: None,
                    rerank_ms: 0.0,
                    roi_gate_bypassed: false,
                    best_fused_risk: 1.0,
                    active_lambda: config.crc_risk_threshold,
                    top1_sim: 0.0,
                    top1_candidate_query: None,
                    near_miss: None,
                }
            } else {
                self.lookup_atomic_with_shared_fallback(
                    &assessment,
                    scope,
                    effective_query,
                    &full_hybrid.dense,
                    &full_hybrid.sparse,
                    &full_fp,
                    prompt_tokens_est,
                    false,
                    config,
                    true,
                    false,
                )
                .await
                .0
            };

            let mut total_rerank_ms = full_probe.rerank_ms;
            if full_probe.hit.is_some() {
                return StreamLookupResult::FullAtomicHit {
                    assessment,
                    full_hybrid,
                    emb_fail_open,
                    full_fp,
                    full_probe,
                    total_embed_ms,
                };
            }

            if config.enable_dag_partial_hit && !scope.expects_json {
                let dag = CausalDagDecomposer::decompose(raw_user_query);
                if dag.is_compound && dag.nodes.len() >= 2 {
                    let (
                        dag,
                        decision,
                        node_volatile,
                        any_node_volatile,
                        any_node_pii,
                        cached_answers,
                        cached_output_tokens,
                        _node_embs,
                        _node_sparses,
                        _node_fps,
                        min_hit_score,
                        any_ce_triggered,
                        any_roi_bypassed,
                        dag_emb_ms,
                        dag_rerank_ms,
                    ) = self
                        .probe_compound_dag(
                            dag,
                            &assessment,
                            scope,
                            config,
                            full_probe.reranker_triggered,
                            full_probe.roi_gate_bypassed,
                        )
                        .await;
                    total_embed_ms += dag_emb_ms;
                    total_rerank_ms += dag_rerank_ms;

                    if any_node_pii {
                        return StreamLookupResult::LatentBypass {
                            guard_reason: BypassReason::PiiCredential,
                            assessment,
                            emb_fail_open,
                            total_embed_ms,
                            total_rerank_ms,
                            dag_node_count: dag.nodes.len(),
                            any_ce_triggered,
                            reranker_score: full_probe.reranker_score,
                        };
                    }
                    let skip_composite_writeback = raw_probe_volatile || any_node_volatile;
                    return match decision {
                        VoIDecision::AllCached { hit_nodes, .. } => {
                            StreamLookupResult::DagAllCached {
                                assessment,
                                dag,
                                hit_nodes,
                                cached_answers,
                                cached_output_tokens,
                                min_hit_score,
                                full_hybrid,
                                full_fp,
                                full_probe,
                                emb_fail_open,
                                any_ce_triggered,
                                any_roi_bypassed,
                                skip_composite_writeback,
                                total_embed_ms,
                                total_rerank_ms,
                            }
                        }
                        VoIDecision::DeltaPartialHit {
                            hit_nodes,
                            miss_nodes,
                            ..
                        } => StreamLookupResult::DagDeltaPartialHit {
                            assessment,
                            dag,
                            node_volatile,
                            hit_nodes,
                            miss_nodes,
                            cached_answers,
                            full_hybrid,
                            full_fp,
                            full_probe,
                            emb_fail_open,
                            any_ce_triggered,
                            skip_composite_writeback,
                            total_embed_ms,
                            total_rerank_ms,
                        },
                        VoIDecision::FullBypassWithAtomization { reason, .. } => {
                            StreamLookupResult::DagFullBypass {
                                assessment,
                                dag,
                                node_volatile,
                                norm_reason: normalize_dag_fallback_reason(&reason),
                                full_hybrid,
                                full_fp,
                                full_probe,
                                emb_fail_open,
                                any_ce_triggered,
                                skip_composite_writeback,
                                total_embed_ms,
                                total_rerank_ms,
                            }
                        }
                    };
                }
            }

            StreamLookupResult::AtomicMiss {
                assessment,
                full_hybrid,
                full_fp,
                full_probe,
                emb_fail_open,
                raw_probe_volatile,
                total_embed_ms,
                total_rerank_ms,
            }
        };

        let lookup_res =
            match tokio::time::timeout(Duration::from_millis(budget_ms), lookup_fut).await {
                Ok(res) => res,
                Err(_) => {
                    self.counters.total_requests.fetch_add(1, Ordering::Relaxed);
                    self.counters
                        .fail_open_fallbacks
                        .fetch_add(1, Ordering::Relaxed);
                    let mw_ms = round_n(t0.elapsed().as_secs_f64() * 1000.0, 2);
                    tracing::warn!(
                        budget_ms = budget_ms,
                        elapsed_ms = mw_ms,
                        "cache lookup exceeded budget; failing open to live upstream SSE stream"
                    );
                    return Ok(SharedStreamPlan::LiveSingleflight(
                        self.spawn_direct_live_stream(
                            raw_query.to_string(),
                            upstream_context.cloned(),
                            config.clone(),
                            Arc::clone(reference_qa),
                            None,
                            Vec::new(),
                            RouteTier::FullOracle,
                            fallback_tier,
                            fallback_ns,
                            BypassReason::None,
                            "MISS_BUDGET_BYPASS",
                            true,
                            false,
                            fallback_dectx,
                            true,
                            false,
                            None,
                            1,
                            0,
                            1,
                            None,
                            1.0,
                            config.crc_risk_threshold,
                            prompt_tokens_est,
                            mw_ms,
                            0.0,
                            0.0,
                            include_usage,
                        ),
                    ));
                }
            };

        match lookup_res {
            StreamLookupResult::ImmediateHit(hit) => {
                self.counters.total_requests.fetch_add(1, Ordering::Relaxed);
                Ok(SharedStreamPlan::Immediate(hit))
            }
            StreamLookupResult::LatentBypass {
                guard_reason,
                assessment,
                emb_fail_open,
                total_embed_ms,
                total_rerank_ms,
                dag_node_count,
                any_ce_triggered,
                reranker_score,
            } => {
                self.counters.total_requests.fetch_add(1, Ordering::Relaxed);
                self.counters
                    .bypass_requests
                    .fetch_add(1, Ordering::Relaxed);
                *self
                    .counters
                    .bypass_reason_counts
                    .entry(guard_reason)
                    .or_insert(0) += 1;
                if emb_fail_open {
                    self.counters
                        .fail_open_fallbacks
                        .fetch_add(1, Ordering::Relaxed);
                }
                let mw_ms = round_n(t0.elapsed().as_secs_f64() * 1000.0, 2);
                Ok(SharedStreamPlan::LiveSingleflight(
                    self.spawn_direct_live_stream(
                        raw_query.to_string(),
                        upstream_context.cloned(),
                        config.clone(),
                        Arc::clone(reference_qa),
                        None,
                        Vec::new(),
                        RouteTier::FullOracle,
                        CacheTier::Bypass,
                        assessment.effective_namespace,
                        guard_reason,
                        "BYPASS_LATENT_PROBE",
                        true,
                        false,
                        assessment.was_decontextualized,
                        emb_fail_open,
                        any_ce_triggered,
                        reranker_score,
                        dag_node_count,
                        0,
                        dag_node_count,
                        None,
                        1.0,
                        config.crc_risk_threshold,
                        prompt_tokens_est,
                        mw_ms,
                        round_n(total_embed_ms, 2),
                        round_n(total_rerank_ms, 2),
                        include_usage,
                    ),
                ))
            }
            StreamLookupResult::FullAtomicHit {
                assessment,
                full_hybrid,
                emb_fail_open,
                full_fp,
                full_probe,
                total_embed_ms,
            } => {
                self.counters.total_requests.fetch_add(1, Ordering::Relaxed);
                if assessment.was_decontextualized && assessment.tier == CacheTier::L2GlobalShared {
                    self.counters
                        .decontextualized_promotions
                        .fetch_add(1, Ordering::Relaxed);
                }
                if emb_fail_open {
                    self.counters
                        .fail_open_fallbacks
                        .fetch_add(1, Ordering::Relaxed);
                }
                let outcome = self
                    .handle_chat_query_prepared(
                        t0,
                        raw_query,
                        scope,
                        upstream_context,
                        config,
                        reference_qa,
                        assessment,
                        prompt_tokens_est,
                        full_hybrid,
                        emb_fail_open,
                        full_fp,
                        full_probe,
                        total_embed_ms,
                        false,
                    )
                    .await?;
                Ok(SharedStreamPlan::Immediate(outcome))
            }
            StreamLookupResult::DagAllCached {
                assessment,
                dag,
                hit_nodes,
                cached_answers,
                cached_output_tokens,
                min_hit_score,
                full_hybrid,
                full_fp,
                full_probe,
                emb_fail_open,
                any_ce_triggered,
                any_roi_bypassed,
                skip_composite_writeback,
                total_embed_ms,
                total_rerank_ms,
            } => {
                self.counters.total_requests.fetch_add(1, Ordering::Relaxed);
                if assessment.was_decontextualized && assessment.tier == CacheTier::L2GlobalShared {
                    self.counters
                        .decontextualized_promotions
                        .fetch_add(1, Ordering::Relaxed);
                }
                if emb_fail_open {
                    self.counters
                        .fail_open_fallbacks
                        .fetch_add(1, Ordering::Relaxed);
                }
                let fused = DualTrackFusionEngine::fuse_with_optional_slm(
                    &dag,
                    &cached_answers,
                    hit_nodes.len(),
                    0,
                    Some(self.slm.as_ref()),
                    &config.local_decoder_base_url,
                    &config.local_decoder_model,
                )
                .await;
                match assessment.tier {
                    CacheTier::L1Private => {
                        self.counters
                            .l1_private_hits
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    CacheTier::L2GlobalShared => {
                        self.counters.l2_global_hits.fetch_add(1, Ordering::Relaxed);
                    }
                    CacheTier::Bypass => {}
                }
                self.counters
                    .dag_full_assembly_hits
                    .fetch_add(1, Ordering::Relaxed);
                self.counters
                    .dag_partial_hits
                    .fetch_add(1, Ordering::Relaxed);
                let out_est = estimate_tokens(&fused.text).max(cached_output_tokens);
                let active_model = resolve_active_model(scope, upstream_context, config);
                if !skip_composite_writeback {
                    let _ = self
                        .store_atomic(
                            &assessment,
                            assessment.content_key_query.as_str(),
                            &fused.text,
                            Some("stop"),
                            false,
                            None,
                            scope.expects_json,
                            full_hybrid.dense,
                            full_hybrid.sparse,
                            &full_fp,
                            &active_model,
                            prompt_tokens_est,
                            out_est,
                            config,
                        )
                        .await;
                }
                self.roi_gate
                    .observe_output_tokens(&assessment.effective_namespace, out_est);
                self.record_token_totals(prompt_tokens_est, out_est, 0, 0, t0);
                let latency_ms = round_n(t0.elapsed().as_secs_f64() * 1000.0, 2);
                Ok(SharedStreamPlan::Immediate(SharedGatewayOutcome {
                    response_text: fused.text,
                    route: RouteTier::LocalDirect,
                    cache_tier: assessment.tier,
                    namespace: assessment.effective_namespace,
                    guard_reason: BypassReason::None,
                    writeback_skipped: skip_composite_writeback,
                    was_partial_hit: true,
                    was_coalesced: false,
                    was_decontextualized: assessment.was_decontextualized,
                    dag_node_count: dag.nodes.len(),
                    dag_cached_nodes: hit_nodes.len(),
                    dag_miss_nodes: 0,
                    similarity_score: round_n(min_hit_score, 4),
                    risk_score: round_n((1.0 - min_hit_score).max(0.0), 4),
                    lambda_t: full_probe.active_lambda,
                    prompt_tokens_est,
                    output_tokens_est: out_est,
                    upstream_prompt_tokens: 0,
                    upstream_output_tokens: 0,
                    upstream_cached_tokens: 0,
                    path_b_anchor_tokens: 0,
                    tokens_saved_est: prompt_tokens_est + out_est,
                    output_tokens_saved_est: out_est,
                    latency_ms,
                    middleware_overhead_ms: latency_ms,
                    embed_ms: round_n(total_embed_ms, 2),
                    rerank_ms: round_n(total_rerank_ms, 2),
                    upstream_ttft_ms: 0.0,
                    upstream_total_ms: 0.0,
                    tool_calls: None,
                    finish_reason: Some("stop".to_string()),
                    fail_open_triggered: emb_fail_open,
                    decision_stage: "DAG_FULL_ASSEMBLY",
                    reranker_triggered: any_ce_triggered,
                    reranker_score: full_probe.reranker_score,
                    roi_gate_bypassed: any_roi_bypassed,
                    dag_decision: Some("DAG_FULL_ASSEMBLY"),
                    hit_storage_namespace: None,
                    hit_key: None,
                }))
            }
            StreamLookupResult::DagDeltaPartialHit {
                assessment,
                dag,
                node_volatile,
                hit_nodes,
                miss_nodes,
                cached_answers,
                full_hybrid,
                full_fp,
                full_probe,
                emb_fail_open,
                any_ce_triggered,
                skip_composite_writeback,
                total_embed_ms,
                total_rerank_ms,
            } => {
                self.counters.total_requests.fetch_add(1, Ordering::Relaxed);
                if emb_fail_open {
                    self.counters
                        .fail_open_fallbacks
                        .fetch_add(1, Ordering::Relaxed);
                }
                let active_model = resolve_active_model(scope, upstream_context, config);
                let atomic_ns = shared_atomic_namespace(scope);
                let dag_len = dag.nodes.len();
                let dag_energy = dag.coherence_energy;
                let mw_ms = round_n(t0.elapsed().as_secs_f64() * 1000.0, 2);
                if scope.has_tools {
                    let prefix_tool_ctx = if config.enable_tool_partial_delta_hint
                        && upstream_context
                            .and_then(|c| c.tool_choice.as_ref())
                            .and_then(|v| v.as_str())
                            != Some("required")
                    {
                        build_prefix_safe_tool_delta_context(
                            upstream_context,
                            &dag,
                            &cached_answers,
                            &hit_nodes,
                        )
                    } else {
                        None
                    };
                    let used_prefix_hint = prefix_tool_ctx.is_some();
                    if used_prefix_hint {
                        self.counters
                            .dag_partial_delta_hits
                            .fetch_add(1, Ordering::Relaxed);
                        self.counters
                            .dag_partial_hits
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    let trajectory_target = scope.multi_turn_context.as_ref().and_then(|_| {
                        Self::trajectory_namespace_and_key(
                            scope,
                            &assessment.effective_namespace,
                            upstream_context,
                        )
                    });
                    let wb_ctx = (!skip_composite_writeback).then(|| DetachedWritebackContext {
                        assessment: assessment.clone(),
                        shared_atomic_ns: (assessment.tier == CacheTier::L2GlobalShared
                            && atomic_ns != assessment.effective_namespace)
                            .then_some(atomic_ns.clone()),
                        effective_query: assessment.content_key_query.clone(),
                        embedding: full_hybrid.dense.clone(),
                        sparse_weights: full_hybrid.sparse.clone(),
                        fp: full_fp.clone(),
                        expects_json: scope.expects_json,
                        model_version: active_model.clone(),
                        near_miss: full_probe.near_miss.clone(),
                        write_atomic: true,
                        trajectory_target,
                        suffix_trajectory_target: None,
                        atomize_dag: Some(DetachedAtomizeContext {
                            dag,
                            node_volatile,
                            assessment: assessment.clone(),
                            atomic_ns,
                            expects_json: scope.expects_json,
                            model_version: active_model,
                        }),
                    });
                    return Ok(SharedStreamPlan::LiveSingleflight(
                        self.spawn_direct_live_stream(
                            raw_query.to_string(),
                            prefix_tool_ctx.or_else(|| upstream_context.cloned()),
                            config.clone(),
                            Arc::clone(reference_qa),
                            wb_ctx,
                            Vec::new(),
                            if used_prefix_hint {
                                RouteTier::SurgicalPatch
                            } else {
                                RouteTier::FullOracle
                            },
                            assessment.tier,
                            assessment.effective_namespace,
                            BypassReason::None,
                            if used_prefix_hint {
                                "DAG_TOOL_PREFIX_DELTA"
                            } else {
                                "FALLBACK_FULL_ORACLE"
                            },
                            skip_composite_writeback,
                            used_prefix_hint,
                            assessment.was_decontextualized,
                            emb_fail_open,
                            any_ce_triggered,
                            full_probe.reranker_score,
                            dag_len,
                            hit_nodes.len(),
                            miss_nodes.len(),
                            Some(if used_prefix_hint {
                                "DAG_TOOL_PREFIX_DELTA"
                            } else {
                                "FALLBACK_FULL_ORACLE"
                            }),
                            round_n(dag_energy, 4),
                            full_probe.active_lambda,
                            prompt_tokens_est,
                            mw_ms,
                            round_n(total_embed_ms, 2),
                            round_n(total_rerank_ms, 2),
                            include_usage,
                        ),
                    ));
                }

                // Tool-free streaming partial-hit: emit cached static answers as immediate prefill
                // chunks and stream ONLY the delta prompt live from upstream!
                let delta_prompt =
                    DualTrackFusionEngine::build_delta_prompt(&dag, &cached_answers, &miss_nodes);
                let delta_ctx =
                    build_delta_upstream_context(upstream_context, &delta_prompt, &active_model);
                let mut prefill_chunks = Vec::new();
                for &nid in &hit_nodes {
                    if let Some(ans) = cached_answers.get(&nid) {
                        let trimmed = ans.trim();
                        if !trimmed.is_empty() {
                            prefill_chunks.push(format!("{trimmed}\n\n"));
                        }
                    }
                }
                let trajectory_target = scope.multi_turn_context.as_ref().and_then(|_| {
                    Self::trajectory_namespace_and_key(
                        scope,
                        &assessment.effective_namespace,
                        upstream_context,
                    )
                });
                let wb_ctx = (!skip_composite_writeback).then(|| DetachedWritebackContext {
                    assessment: assessment.clone(),
                    shared_atomic_ns: (assessment.tier == CacheTier::L2GlobalShared
                        && atomic_ns != assessment.effective_namespace)
                        .then_some(atomic_ns.clone()),
                    effective_query: assessment.content_key_query.clone(),
                    embedding: full_hybrid.dense.clone(),
                    sparse_weights: full_hybrid.sparse.clone(),
                    fp: full_fp.clone(),
                    expects_json: scope.expects_json,
                    model_version: active_model.clone(),
                    near_miss: full_probe.near_miss.clone(),
                    write_atomic: true,
                    trajectory_target,
                    suffix_trajectory_target: None,
                    atomize_dag: Some(DetachedAtomizeContext {
                        dag,
                        node_volatile,
                        assessment: assessment.clone(),
                        atomic_ns,
                        expects_json: scope.expects_json,
                        model_version: active_model,
                    }),
                });
                self.counters
                    .dag_partial_delta_hits
                    .fetch_add(1, Ordering::Relaxed);
                self.counters
                    .dag_partial_hits
                    .fetch_add(1, Ordering::Relaxed);
                Ok(SharedStreamPlan::LiveSingleflight(
                    self.spawn_direct_live_stream(
                        delta_prompt,
                        delta_ctx,
                        config.clone(),
                        Arc::clone(reference_qa),
                        wb_ctx,
                        prefill_chunks,
                        RouteTier::SurgicalPatch,
                        assessment.tier,
                        assessment.effective_namespace,
                        BypassReason::None,
                        "DAG_PARTIAL_DELTA",
                        skip_composite_writeback,
                        true,
                        assessment.was_decontextualized,
                        emb_fail_open,
                        any_ce_triggered,
                        full_probe.reranker_score,
                        dag_len,
                        hit_nodes.len(),
                        miss_nodes.len(),
                        Some("DAG_PARTIAL_DELTA"),
                        round_n(dag_energy, 4),
                        full_probe.active_lambda,
                        prompt_tokens_est,
                        mw_ms,
                        round_n(total_embed_ms, 2),
                        round_n(total_rerank_ms, 2),
                        include_usage,
                    ),
                ))
            }
            StreamLookupResult::DagFullBypass {
                assessment,
                dag,
                node_volatile,
                norm_reason,
                full_hybrid,
                full_fp,
                full_probe,
                emb_fail_open,
                any_ce_triggered,
                skip_composite_writeback,
                total_embed_ms,
                total_rerank_ms,
            } => {
                self.counters.total_requests.fetch_add(1, Ordering::Relaxed);
                if emb_fail_open {
                    self.counters
                        .fail_open_fallbacks
                        .fetch_add(1, Ordering::Relaxed);
                }
                *self
                    .counters
                    .dag_fallback_counts
                    .entry(norm_reason.to_string())
                    .or_insert(0) += 1;
                let effective_query = assessment.content_key_query.clone();
                let atomic_ns = shared_atomic_namespace(scope);
                let active_model = resolve_active_model(scope, upstream_context, config);
                let dag_len = dag.nodes.len();
                let dag_energy = dag.coherence_energy;
                let trajectory_target = scope.multi_turn_context.as_ref().and_then(|_| {
                    Self::trajectory_namespace_and_key(
                        scope,
                        &assessment.effective_namespace,
                        upstream_context,
                    )
                });
                let wb_ctx = (!skip_composite_writeback).then(|| DetachedWritebackContext {
                    assessment: assessment.clone(),
                    shared_atomic_ns: (assessment.tier == CacheTier::L2GlobalShared
                        && atomic_ns != assessment.effective_namespace)
                        .then_some(atomic_ns.clone()),
                    effective_query: effective_query.clone(),
                    embedding: full_hybrid.dense.clone(),
                    sparse_weights: full_hybrid.sparse.clone(),
                    fp: full_fp.clone(),
                    expects_json: scope.expects_json,
                    model_version: active_model.clone(),
                    near_miss: full_probe.near_miss.clone(),
                    write_atomic: true,
                    trajectory_target,
                    suffix_trajectory_target: None,
                    atomize_dag: Some(DetachedAtomizeContext {
                        dag,
                        node_volatile,
                        assessment: assessment.clone(),
                        atomic_ns,
                        expects_json: scope.expects_json,
                        model_version: active_model,
                    }),
                });
                let mw_ms = round_n(t0.elapsed().as_secs_f64() * 1000.0, 2);
                if !config.enable_semantic_singleflight || skip_composite_writeback {
                    return Ok(SharedStreamPlan::LiveSingleflight(
                        self.spawn_direct_live_stream(
                            raw_query.to_string(),
                            upstream_context.cloned(),
                            config.clone(),
                            Arc::clone(reference_qa),
                            wb_ctx,
                            Vec::new(),
                            RouteTier::FullOracle,
                            assessment.tier,
                            assessment.effective_namespace,
                            BypassReason::None,
                            full_probe.decision_stage,
                            skip_composite_writeback,
                            false,
                            assessment.was_decontextualized,
                            emb_fail_open,
                            any_ce_triggered,
                            full_probe.reranker_score,
                            dag_len,
                            0,
                            dag_len,
                            Some("FALLBACK_FULL_ORACLE"),
                            round_n(dag_energy.max(0.5), 4),
                            full_probe.active_lambda,
                            prompt_tokens_est,
                            mw_ms,
                            round_n(total_embed_ms, 2),
                            round_n(total_rerank_ms, 2),
                            include_usage,
                        ),
                    ));
                }

                let bucket_key = SemanticSingleflight::compute_lsh_bucket_key(
                    &assessment.effective_namespace,
                    &full_hybrid.dense,
                    u64::from(full_fp.polarity_mask),
                    full_fp.numeric_sig,
                );
                let sym_hash = fnv1a32(&format!(
                    "{}::{:?}::{:?}",
                    full_fp.numeric_sig, full_fp.math_operators, full_fp.numbers
                )) as u64;
                let sig = InFlightSignature {
                    bucket_key,
                    canonical_query: canonical_cache_key(&effective_query),
                    embedding: full_hybrid.dense.clone(),
                    symbolic_hash: sym_hash,
                };
                let sf_thresh = config.l2_similarity_threshold.max(0.86);
                let q_vec = full_hybrid.dense;
                match self.singleflight.acquire(sig, |leader| {
                    leader.symbolic_hash == sym_hash
                        && cosine_sim_f32(&leader.embedding, &q_vec) >= sf_thresh
                }) {
                    FlightTicket::Leader(guard, rx) => {
                        self.spawn_detached_singleflight_leader(
                            guard,
                            raw_query.to_string(),
                            upstream_context.cloned(),
                            config.clone(),
                            Arc::clone(reference_qa),
                            wb_ctx,
                        );
                        Ok(SharedStreamPlan::LiveSingleflight(
                            SharedStreamSubscription {
                                prefill_chunks: Vec::new(),
                                rx,
                                route: RouteTier::FullOracle,
                                cache_tier: assessment.tier,
                                namespace: assessment.effective_namespace,
                                guard_reason: BypassReason::None,
                                decision_stage: full_probe.decision_stage,
                                writeback_skipped: false,
                                was_partial_hit: false,
                                was_coalesced: false,
                                was_decontextualized: assessment.was_decontextualized,
                                fail_open_triggered: emb_fail_open,
                                reranker_triggered: any_ce_triggered,
                                reranker_score: full_probe.reranker_score,
                                dag_node_count: dag_len,
                                dag_cached_nodes: 0,
                                dag_miss_nodes: dag_len,
                                dag_decision: Some("FALLBACK_FULL_ORACLE"),
                                risk_score: round_n(dag_energy.max(0.5), 4),
                                lambda_t: full_probe.active_lambda,
                                prompt_tokens_est,
                                middleware_overhead_ms: mw_ms,
                                embed_ms: round_n(total_embed_ms, 2),
                                rerank_ms: round_n(total_rerank_ms, 2),
                                include_usage,
                                singleflight: Arc::clone(&self.singleflight),
                            },
                        ))
                    }
                    FlightTicket::Follower(prefill_chunks, rx) => Ok(
                        SharedStreamPlan::LiveSingleflight(SharedStreamSubscription {
                            prefill_chunks,
                            rx,
                            route: RouteTier::LocalDirect,
                            cache_tier: assessment.tier,
                            namespace: assessment.effective_namespace,
                            guard_reason: BypassReason::None,
                            decision_stage: "HIT_SINGLEFLIGHT",
                            writeback_skipped: false,
                            was_partial_hit: false,
                            was_coalesced: true,
                            was_decontextualized: assessment.was_decontextualized,
                            fail_open_triggered: emb_fail_open,
                            reranker_triggered: any_ce_triggered,
                            reranker_score: full_probe.reranker_score,
                            dag_node_count: dag_len,
                            dag_cached_nodes: dag_len,
                            dag_miss_nodes: 0,
                            dag_decision: Some("FALLBACK_FULL_ORACLE"),
                            risk_score: 0.0,
                            lambda_t: full_probe.active_lambda,
                            prompt_tokens_est,
                            middleware_overhead_ms: mw_ms,
                            embed_ms: round_n(total_embed_ms, 2),
                            rerank_ms: round_n(total_rerank_ms, 2),
                            include_usage,
                            singleflight: Arc::clone(&self.singleflight),
                        }),
                    ),
                }
            }
            StreamLookupResult::AtomicMiss {
                assessment,
                full_hybrid,
                full_fp,
                full_probe,
                emb_fail_open,
                raw_probe_volatile,
                total_embed_ms,
                total_rerank_ms,
            } => {
                self.counters.total_requests.fetch_add(1, Ordering::Relaxed);
                if emb_fail_open {
                    self.counters
                        .fail_open_fallbacks
                        .fetch_add(1, Ordering::Relaxed);
                }
                let effective_query = assessment.content_key_query.clone();
                let atomic_ns = shared_atomic_namespace(scope);
                let active_model = resolve_active_model(scope, upstream_context, config);
                let trajectory_target = scope.multi_turn_context.as_ref().and_then(|_| {
                    Self::trajectory_namespace_and_key(
                        scope,
                        &assessment.effective_namespace,
                        upstream_context,
                    )
                });
                let wb_ctx = (!raw_probe_volatile).then(|| DetachedWritebackContext {
                    assessment: assessment.clone(),
                    shared_atomic_ns: (assessment.tier == CacheTier::L2GlobalShared
                        && atomic_ns != assessment.effective_namespace)
                        .then_some(atomic_ns),
                    effective_query: effective_query.clone(),
                    embedding: full_hybrid.dense.clone(),
                    sparse_weights: full_hybrid.sparse.clone(),
                    fp: full_fp.clone(),
                    expects_json: scope.expects_json,
                    model_version: active_model,
                    near_miss: full_probe.near_miss.clone(),
                    write_atomic: true,
                    trajectory_target,
                    suffix_trajectory_target: None,
                    atomize_dag: None,
                });
                let mw_ms = round_n(t0.elapsed().as_secs_f64() * 1000.0, 2);
                if !config.enable_semantic_singleflight || raw_probe_volatile {
                    return Ok(SharedStreamPlan::LiveSingleflight(
                        self.spawn_direct_live_stream(
                            raw_query.to_string(),
                            upstream_context.cloned(),
                            config.clone(),
                            Arc::clone(reference_qa),
                            wb_ctx,
                            Vec::new(),
                            RouteTier::FullOracle,
                            assessment.tier,
                            assessment.effective_namespace,
                            BypassReason::None,
                            full_probe.decision_stage,
                            raw_probe_volatile,
                            false,
                            assessment.was_decontextualized,
                            emb_fail_open,
                            full_probe.reranker_triggered,
                            full_probe.reranker_score,
                            1,
                            0,
                            1,
                            None,
                            round_n(full_probe.best_fused_risk, 4),
                            full_probe.active_lambda,
                            prompt_tokens_est,
                            mw_ms,
                            round_n(total_embed_ms, 2),
                            round_n(total_rerank_ms, 2),
                            include_usage,
                        ),
                    ));
                }

                let bucket_key = SemanticSingleflight::compute_lsh_bucket_key(
                    &assessment.effective_namespace,
                    &full_hybrid.dense,
                    u64::from(full_fp.polarity_mask),
                    full_fp.numeric_sig,
                );
                let sym_hash = fnv1a32(&format!(
                    "{}::{:?}::{:?}",
                    full_fp.numeric_sig, full_fp.math_operators, full_fp.numbers
                )) as u64;
                let sig = InFlightSignature {
                    bucket_key,
                    canonical_query: canonical_cache_key(&effective_query),
                    embedding: full_hybrid.dense.clone(),
                    symbolic_hash: sym_hash,
                };
                let sf_thresh = config.l2_similarity_threshold.max(0.86);
                let q_vec = full_hybrid.dense;

                match self.singleflight.acquire(sig, |leader| {
                    leader.symbolic_hash == sym_hash
                        && cosine_sim_f32(&leader.embedding, &q_vec) >= sf_thresh
                }) {
                    FlightTicket::Leader(guard, rx) => {
                        self.spawn_detached_singleflight_leader(
                            guard,
                            raw_query.to_string(),
                            upstream_context.cloned(),
                            config.clone(),
                            Arc::clone(reference_qa),
                            wb_ctx,
                        );
                        Ok(SharedStreamPlan::LiveSingleflight(
                            SharedStreamSubscription {
                                prefill_chunks: Vec::new(),
                                rx,
                                route: RouteTier::FullOracle,
                                cache_tier: assessment.tier,
                                namespace: assessment.effective_namespace,
                                guard_reason: BypassReason::None,
                                decision_stage: full_probe.decision_stage,
                                writeback_skipped: false,
                                was_partial_hit: false,
                                was_coalesced: false,
                                was_decontextualized: assessment.was_decontextualized,
                                fail_open_triggered: emb_fail_open,
                                reranker_triggered: full_probe.reranker_triggered,
                                reranker_score: full_probe.reranker_score,
                                dag_node_count: 1,
                                dag_cached_nodes: 0,
                                dag_miss_nodes: 1,
                                dag_decision: None,
                                risk_score: round_n(full_probe.best_fused_risk, 4),
                                lambda_t: full_probe.active_lambda,
                                prompt_tokens_est,
                                middleware_overhead_ms: mw_ms,
                                embed_ms: round_n(total_embed_ms, 2),
                                rerank_ms: round_n(total_rerank_ms, 2),
                                include_usage,
                                singleflight: Arc::clone(&self.singleflight),
                            },
                        ))
                    }
                    FlightTicket::Follower(prefill_chunks, rx) => Ok(
                        SharedStreamPlan::LiveSingleflight(SharedStreamSubscription {
                            prefill_chunks,
                            rx,
                            route: RouteTier::LocalDirect,
                            cache_tier: assessment.tier,
                            namespace: assessment.effective_namespace,
                            guard_reason: BypassReason::None,
                            decision_stage: "HIT_SINGLEFLIGHT",
                            writeback_skipped: false,
                            was_partial_hit: false,
                            was_coalesced: true,
                            was_decontextualized: assessment.was_decontextualized,
                            fail_open_triggered: emb_fail_open,
                            reranker_triggered: full_probe.reranker_triggered,
                            reranker_score: full_probe.reranker_score,
                            dag_node_count: 1,
                            dag_cached_nodes: 1,
                            dag_miss_nodes: 0,
                            dag_decision: None,
                            risk_score: 0.0,
                            lambda_t: full_probe.active_lambda,
                            prompt_tokens_est,
                            middleware_overhead_ms: mw_ms,
                            embed_ms: round_n(total_embed_ms, 2),
                            rerank_ms: round_n(total_rerank_ms, 2),
                            include_usage,
                            singleflight: Arc::clone(&self.singleflight),
                        }),
                    ),
                }
            }
        }
    }

    /// Spawn an async Hit-Only Shadow Audit when `audit_prob > 0` (strictly on cache hits, never on misses)
    /// so Per-Namespace Conditional-on-Hit CRC & Ville Betting E-Process remain immune to denominator dilution.
    #[allow(clippy::too_many_arguments)]
    fn maybe_spawn_hit_shadow_audit(
        self: &Arc<Self>,
        namespace: &str,
        path: HitRoutePath,
        risk_score: f64,
        query: &str,
        cached_answer: &str,
        config: &EdkvmConfig,
        reference_qa: &Arc<BTreeMap<String, String>>,
    ) {
        if config.audit_prob <= 0.0 {
            return;
        }
        let h = fnv1a32(&format!("{query}::{cached_answer}")) as f64 / (u32::MAX as f64);
        if h >= config.audit_prob {
            return;
        }
        if !self.eval_oracle_map.is_empty() {
            let key = canonical_cache_key(query);
            let truth = self
                .eval_oracle_map
                .get(&key)
                .or_else(|| self.eval_oracle_map.get(&alphanumeric_cache_key(query)))
                .map(|v| v.value().answer.clone());
            if let Some(oracle_truth) = truth {
                self.record_hit_shadow_quality_for_namespace(
                    namespace,
                    path,
                    risk_score,
                    cached_answer,
                    &oracle_truth,
                );
            }
            return;
        }
        let _ = reference_qa;
    }

    /// Record an explicit Hit-Only Shadow Audit loss observation for a specific `namespace`
    /// (invoked by online Shadow Audit workers and `POST /v1/admin/shadow-audit`).
    pub fn record_namespace_hit_shadow_loss(
        &self,
        namespace: &str,
        path: HitRoutePath,
        risk_score: f64,
        observed_loss: f64,
    ) -> (f64, ConditionalCrcStatus) {
        let clamped_loss = observed_loss.clamp(0.0, 1.0);
        let qual = (1.0 - clamped_loss).clamp(0.0, 1.0);
        let (updated_lambda, status) = if let Ok(mut ccrc) = self.conditional_crc.write() {
            let lam = ccrc.record_hit_audit_for_namespace(
                namespace,
                path,
                risk_score,
                clamped_loss,
                None,
            );
            (lam, ccrc.status())
        } else {
            (
                0.16,
                ConditionalHitCrcController::new(0.05, 0.16, 0.16).status(),
            )
        };
        if let Ok(mut crc) = self.crc.write() {
            crc.online_update(risk_score, clamped_loss, None);
        }
        self.drift_tracker.observe_audit(namespace, clamped_loss);
        self.counters
            .shadow_audit_count
            .fetch_add(1, Ordering::Relaxed);
        self.counters
            .shadow_quality_sum_bp
            .fetch_add((qual * 10_000.0).round() as u64, Ordering::Relaxed);
        (updated_lambda, status)
    }

    /// Record a Hit-Only Shadow Audit observation for a specific `namespace` by comparing
    /// cached answer against Oracle truth.
    pub fn record_hit_shadow_quality_for_namespace(
        &self,
        namespace: &str,
        path: HitRoutePath,
        risk_score: f64,
        candidate: &str,
        oracle_truth: &str,
    ) -> f64 {
        let loss = IntelligenceJudge.evaluate_divergence(candidate, oracle_truth);
        let _ = self.record_namespace_hit_shadow_loss(namespace, path, risk_score, loss);
        (1.0 - loss).clamp(0.0, 1.0)
    }

    /// Record a Hit-Only Shadow Audit observation into both Conditional-on-Hit CRC (independent CE/Fast
    /// paths + Hit-Only Ville E-Process) and legacy marginal telemetry.
    pub fn record_hit_shadow_quality(
        &self,
        path: HitRoutePath,
        risk_score: f64,
        candidate: &str,
        oracle_truth: &str,
    ) -> f64 {
        self.record_hit_shadow_quality_for_namespace("", path, risk_score, candidate, oracle_truth)
    }

    fn record_token_totals(
        &self,
        prompt_est: usize,
        output_est: usize,
        up_prompt: usize,
        up_output: usize,
        t0: Instant,
    ) {
        self.counters
            .total_prompt_tokens_est
            .fetch_add(prompt_est as u64, Ordering::Relaxed);
        self.counters
            .total_output_tokens_est
            .fetch_add(output_est as u64, Ordering::Relaxed);
        self.counters
            .upstream_prompt_tokens
            .fetch_add(up_prompt as u64, Ordering::Relaxed);
        self.counters
            .upstream_output_tokens
            .fetch_add(up_output as u64, Ordering::Relaxed);
        self.counters
            .total_latency_us
            .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
    }

    /// Snapshot full enterprise admin statistics (`GET /v1/admin/stats`).
    pub fn admin_stats(&self) -> AdminStatsSnapshot {
        let total = self.counters.total_requests.load(Ordering::Relaxed);
        let l1 = self.counters.l1_private_hits.load(Ordering::Relaxed);
        let l2 = self.counters.l2_global_hits.load(Ordering::Relaxed);
        let dag_full = self.counters.dag_full_assembly_hits.load(Ordering::Relaxed);
        let dag_delta = self.counters.dag_partial_delta_hits.load(Ordering::Relaxed);
        let dag_composed = dag_full + dag_delta;
        let dag_partial = self
            .counters
            .dag_partial_hits
            .load(Ordering::Relaxed)
            .max(dag_composed);
        let sf = self.singleflight.stats();
        let full_hits = l1 + l2 + sf.follower_coalesced_hits;

        let tot_p = self
            .counters
            .total_prompt_tokens_est
            .load(Ordering::Relaxed);
        let tot_o = self
            .counters
            .total_output_tokens_est
            .load(Ordering::Relaxed);
        let up_p = self.counters.upstream_prompt_tokens.load(Ordering::Relaxed);
        let up_o = self.counters.upstream_output_tokens.load(Ordering::Relaxed);

        let in_save = if tot_p > 0 {
            1.0 - (up_p as f64 / tot_p as f64)
        } else {
            0.0
        };
        let out_save = if tot_o > 0 {
            1.0 - (up_o as f64 / tot_o as f64)
        } else {
            0.0
        };
        let tot_all = tot_p + tot_o;
        let tot_save = if tot_all > 0 {
            1.0 - ((up_p + up_o) as f64 / tot_all as f64)
        } else {
            0.0
        };

        let avg_latency_ms = if total > 0 {
            (self.counters.total_latency_us.load(Ordering::Relaxed) as f64 / total as f64) / 1000.0
        } else {
            0.0
        };

        let audit_cnt = self.counters.shadow_audit_count.load(Ordering::Relaxed);
        let rolling_shadow_quality = if audit_cnt > 0 {
            (self.counters.shadow_quality_sum_bp.load(Ordering::Relaxed) as f64
                / (audit_cnt as f64 * 10_000.0))
                .clamp(0.0, 1.0)
        } else {
            1.0
        };

        let crc_status =
            self.crc.read().map(|c| c.status()).unwrap_or_else(|_| {
                ConformalRiskController::new(0.045, 4.0, 0.08, 2.35, 512).status()
            });
        let conditional_crc_status = self
            .conditional_crc
            .read()
            .map(|c| c.status())
            .unwrap_or_else(|_| ConditionalHitCrcController::new(0.05, 0.16, 0.16).status());

        let redis_sync = self.redis_bus.sync_stats();
        let rc = self
            .last_reranker_cfg
            .read()
            .map(|g| g.clone())
            .unwrap_or_default();
        let reranker_stats = self.reranker.stats(&rc);
        let roi_gate_stats = self
            .roi_gate
            .stats(self.roi_gate_enabled.load(Ordering::Relaxed));
        let rerank_bypassed_roi_total = roi_gate_stats.bypassed_roi_total;

        let bypass_reason_breakdown: BTreeMap<String, u64> = self
            .counters
            .bypass_reason_counts
            .iter()
            .map(|e| (e.key().prom_label().to_string(), *e.value()))
            .collect();
        let l2_write_rejected_breakdown: BTreeMap<String, u64> = self
            .counters
            .l2_write_rejected_counts
            .iter()
            .map(|e| (e.key().as_str().to_string(), *e.value()))
            .collect();
        let dag_fallback_breakdown: BTreeMap<String, u64> = self
            .counters
            .dag_fallback_counts
            .iter()
            .map(|e| (e.key().clone(), *e.value()))
            .collect();

        AdminStatsSnapshot {
            backend_mode: self.storage.backend_mode().to_string(),
            redis_sync_enabled: redis_sync.enabled,
            redis_published_events: redis_sync.published_events,
            redis_publish_errors: redis_sync.publish_errors,
            redis_sync,
            total_requests: total,
            l1_private_hits: l1,
            l2_global_hits: l2,
            full_cache_hit_rate: if total > 0 {
                round_n(full_hits as f64 / total as f64, 4)
            } else {
                0.0
            },
            dag_partial_hits: dag_partial,
            dag_full_assembly_hits: dag_full,
            dag_partial_delta_hits: dag_delta,
            dag_composed_hits: dag_composed,
            dag_partial_hit_rate: if total > 0 {
                round_n(dag_partial as f64 / total as f64, 4)
            } else {
                0.0
            },
            dag_atomized_entries: self.counters.dag_atomized_entries.load(Ordering::Relaxed),
            dag_fallback_breakdown,
            decontextualized_promotions: self
                .counters
                .decontextualized_promotions
                .load(Ordering::Relaxed),
            symbolic_guard_rejections: self
                .counters
                .symbolic_guard_rejections
                .load(Ordering::Relaxed),
            rejection_breakdown: RejectionBreakdown {
                hard_veto_numeric: self.counters.hard_veto_numeric.load(Ordering::Relaxed),
                hard_veto_polarity: self.counters.hard_veto_polarity.load(Ordering::Relaxed),
                grey_zone_ce_reject: self.counters.grey_zone_ce_reject.load(Ordering::Relaxed),
                crc_risk_reject: self.counters.crc_risk_reject.load(Ordering::Relaxed),
                below_similarity_floor: self
                    .counters
                    .below_similarity_floor
                    .load(Ordering::Relaxed),
            },
            bypass_reason_breakdown,
            l2_write_rejected_breakdown,
            reranker: reranker_stats,
            roi_gate: roi_gate_stats,
            rerank_bypassed_roi_total,
            bypass_requests: self.counters.bypass_requests.load(Ordering::Relaxed),
            upstream_calls: self.counters.upstream_calls.load(Ordering::Relaxed),
            fail_open_fallbacks: self.counters.fail_open_fallbacks.load(Ordering::Relaxed),
            total_prompt_tokens_est: tot_p,
            total_output_tokens_est: tot_o,
            upstream_prompt_tokens: up_p,
            upstream_output_tokens: up_o,
            path_b_anchor_prompt_tokens: self
                .counters
                .path_b_anchor_prompt_tokens
                .load(Ordering::Relaxed),
            input_token_savings_ratio: round_n(in_save.clamp(0.0, 1.0), 4),
            output_token_savings_ratio: round_n(out_save.clamp(0.0, 1.0), 4),
            total_token_savings_ratio: round_n(tot_save.clamp(0.0, 1.0), 4),
            avg_latency_ms: round_n(avg_latency_ms, 3),
            singleflight: sf,
            lifecycle: self.storage.lifecycle_stats(),
            crc: crc_status,
            conditional_crc: conditional_crc_status,
            rolling_shadow_quality: round_n(rolling_shadow_quality, 4),
            shadow_audit_count: audit_cnt,
            online_shadow_audits_sampled: self
                .counters
                .online_shadow_audits_sampled
                .load(Ordering::Relaxed),
            shadow_auto_heals_refreshed: self
                .counters
                .shadow_auto_heals_refreshed
                .load(Ordering::Relaxed),
            shadow_auto_heals_evicted: self
                .counters
                .shadow_auto_heals_evicted
                .load(Ordering::Relaxed),
            wal_compactions: self.wal_compactions.load(Ordering::Relaxed),
            wal_ops_pending: self.wal_ops_pending.load(Ordering::Relaxed),
            indexed_lsh_namespaces: self.storage.indexed_lsh_namespaces(),
            indexed_sparse_namespaces: self.storage.indexed_sparse_namespaces(),
            hybrid_sparse_rescues: self.storage.hybrid_sparse_rescues(),
            hybrid_rrf_promotions: self.storage.hybrid_rrf_promotions(),
            zero_embed_exact_hits: self.counters.zero_embed_exact_hits.load(Ordering::Relaxed),
            embedder: self.embedder.stats(),
            tool_policy_blocked: self.counters.tool_policy_blocked.load(Ordering::Relaxed),
            tool_hit_counts: self
                .counters
                .tool_hit_counts
                .iter()
                .map(|e| (e.key().clone(), *e.value()))
                .collect(),
            tool_result_cache_hits: self.counters.tool_result_cache_hits.load(Ordering::Relaxed),
            tool_result_cache_stores: self
                .counters
                .tool_result_cache_stores
                .load(Ordering::Relaxed),
            tool_suffix_synthesis_hits: self
                .counters
                .tool_suffix_synthesis_hits
                .load(Ordering::Relaxed),
            agent_context_compactions: self
                .counters
                .agent_context_compactions
                .load(Ordering::Relaxed),
            agent_context_tokens_saved: self
                .counters
                .agent_context_tokens_saved
                .load(Ordering::Relaxed),
            rate_limiter_rejected: self.rate_limiter.rejected_total(),
            embedding_breaker: self.embedding_breaker.snapshot(),
            storage_breaker: self.storage_breaker.snapshot(),
        }
    }

    /// Render Prometheus text exposition format (`GET /metrics`).
    pub fn render_prometheus_metrics(&self) -> String {
        let s = self.admin_stats();
        let mut out = format!(
            "# HELP edkvm_requests_total Total chat completion requests handled by SharedKvGateway\n\
             # TYPE edkvm_requests_total counter\n\
             edkvm_requests_total {}\n\
             # HELP edkvm_cache_hits_total Cache hits partitioned by tier\n\
             # TYPE edkvm_cache_hits_total counter\n\
             edkvm_cache_hits_total{{tier=\"l1_private\"}} {}\n\
             edkvm_cache_hits_total{{tier=\"l2_global\"}} {}\n\
             edkvm_cache_hits_total{{tier=\"dag_partial\"}} {}\n\
             edkvm_cache_hits_total{{tier=\"dag_full_assembly\"}} {}\n\
             edkvm_cache_hits_total{{tier=\"dag_partial_delta\"}} {}\n\
             edkvm_cache_hits_total{{tier=\"singleflight_coalesced\"}} {}\n\
             # HELP edkvm_dag_full_assembly_hits_total Compound queries resolved with zero upstream calls via DAG full assembly\n\
             # TYPE edkvm_dag_full_assembly_hits_total counter\n\
             edkvm_dag_full_assembly_hits_total {}\n\
             # HELP edkvm_dag_partial_delta_hits_total Compound queries resolved via partial delta upstream dispatch\n\
             # TYPE edkvm_dag_partial_delta_hits_total counter\n\
             edkvm_dag_partial_delta_hits_total {}\n\
             # HELP edkvm_upstream_calls_total Actual upstream LLM invocations\n\
             # TYPE edkvm_upstream_calls_total counter\n\
             edkvm_upstream_calls_total {}\n\
             # HELP edkvm_symbolic_guard_rejections_total Total rejected semantic cache candidates\n\
             # TYPE edkvm_symbolic_guard_rejections_total counter\n\
             edkvm_symbolic_guard_rejections_total {}\n\
             # HELP edkvm_hard_veto_total Candidates rejected by Phase 2/3 hard logical vetoes\n\
             # TYPE edkvm_hard_veto_total counter\n\
             edkvm_hard_veto_total{{reason=\"numeric\"}} {}\n\
             edkvm_hard_veto_total{{reason=\"polarity\"}} {}\n\
             # HELP edkvm_crc_rejections_total Candidates rejected by grey-zone CE or CRC risk fusion\n\
             # TYPE edkvm_crc_rejections_total counter\n\
             edkvm_crc_rejections_total{{stage=\"grey_zone_ce\"}} {}\n\
             edkvm_crc_rejections_total{{stage=\"crc_fusion\"}} {}\n\
             # HELP edkvm_reranker_calls_total Grey-zone Cross-Encoder scoring invocations\n\
             # TYPE edkvm_reranker_calls_total counter\n\
             edkvm_reranker_calls_total {}\n\
             # HELP edkvm_reranker_timeouts_total Grey-zone Cross-Encoder Fail-Open timeouts\n\
             # TYPE edkvm_reranker_timeouts_total counter\n\
             edkvm_reranker_timeouts_total {}\n\
             # HELP edkvm_rerank_bypassed_roi_total Grey-zone Cross-Encoder calls bypassed by Cost-Aware VoI ROI Gate\n\
             # TYPE edkvm_rerank_bypassed_roi_total counter\n\
             edkvm_rerank_bypassed_roi_total {}\n\
             # HELP edkvm_near_miss_audits_total Zero-extra-cost counterfactual near-miss audits performed on cache misses\n\
             # TYPE edkvm_near_miss_audits_total counter\n\
             edkvm_near_miss_audits_total {}\n\
             # HELP edkvm_ocrc_lambda_expansions_total Safe upward OCRC lambda expansions triggered by counterfactual near-miss auditing\n\
             # TYPE edkvm_ocrc_lambda_expansions_total counter\n\
             edkvm_ocrc_lambda_expansions_total {}\n\
             # HELP edkvm_dag_atomized_entries_total Atomic entries created via async write-amplified atomization\n\
             # TYPE edkvm_dag_atomized_entries_total counter\n\
             edkvm_dag_atomized_entries_total {}\n\
             # HELP edkvm_path_b_anchor_tokens_total Extra input tokens spent injecting read-only DAG evidence anchors\n\
             # TYPE edkvm_path_b_anchor_tokens_total counter\n\
             edkvm_path_b_anchor_tokens_total {}\n\
             # HELP edkvm_token_savings_ratio Real token savings ratio\n\
             # TYPE edkvm_token_savings_ratio gauge\n\
             edkvm_token_savings_ratio{{kind=\"input\"}} {:.4}\n\
             edkvm_token_savings_ratio{{kind=\"output\"}} {:.4}\n\
             edkvm_token_savings_ratio{{kind=\"total\"}} {:.4}\n\
             # HELP edkvm_crc_lambda_t Current online Conformal Risk Control threshold\n\
             # TYPE edkvm_crc_lambda_t gauge\n\
             edkvm_crc_lambda_t {:.4}\n\
             # HELP edkvm_conditional_crc_lambda Conditional-on-Hit CRC thresholds partitioned by hit path\n\
             # TYPE edkvm_conditional_crc_lambda gauge\n\
             edkvm_conditional_crc_lambda{{path=\"ce\"}} {:.4}\n\
             edkvm_conditional_crc_lambda{{path=\"fast\"}} {:.4}\n\
             # HELP edkvm_hit_only_precision Rolling Conditional-on-Hit precision strictly on cache hits (zero denominator dilution)\n\
             # TYPE edkvm_hit_only_precision gauge\n\
             edkvm_hit_only_precision {:.4}\n\
             # HELP edkvm_conditional_crc_drift_alerts_total Hit-Only Ville E-Process drift alerts triggered\n\
             # TYPE edkvm_conditional_crc_drift_alerts_total counter\n\
             edkvm_conditional_crc_drift_alerts_total {}\n\
             # HELP edkvm_e_process_value Anytime-valid E-Process martingale statistic\n\
             # TYPE edkvm_e_process_value gauge\n\
             edkvm_e_process_value {:.4}\n\
             # HELP edkvm_shadow_quality_score Rolling shadow-audited equivalent quality score\n\
             # TYPE edkvm_shadow_quality_score gauge\n\
             edkvm_shadow_quality_score {:.4}\n\
             # HELP edkvm_wtinylfu_entries Live W-TinyLFU managed cache entries\n\
             # TYPE edkvm_wtinylfu_entries gauge\n\
             edkvm_wtinylfu_entries {}\n\
             # HELP edkvm_knowledge_epoch Current O(1) cache invalidation epoch\n\
             # TYPE edkvm_knowledge_epoch gauge\n\
             edkvm_knowledge_epoch {}\n\
             # HELP edkvm_epoch_resync_total Cluster L1 cache resyncs triggered by Redis Streams or Epoch Lease heartbeat\n\
             # TYPE edkvm_epoch_resync_total counter\n\
             edkvm_epoch_resync_total {}\n\
             # HELP edkvm_fail_open_fallbacks_total Fail-Open transparent degradations\n\
             # TYPE edkvm_fail_open_fallbacks_total counter\n\
             edkvm_fail_open_fallbacks_total {}\n\
             # HELP edkvm_rate_limiter_rejected_total HTTP 429 rate-limited requests\n\
             # TYPE edkvm_rate_limiter_rejected_total counter\n\
             edkvm_rate_limiter_rejected_total {}\n",
            s.total_requests,
            s.l1_private_hits,
            s.l2_global_hits,
            s.dag_partial_hits,
            s.dag_full_assembly_hits,
            s.dag_partial_delta_hits,
            s.singleflight.follower_coalesced_hits,
            s.dag_full_assembly_hits,
            s.dag_partial_delta_hits,
            s.upstream_calls,
            s.symbolic_guard_rejections,
            s.rejection_breakdown.hard_veto_numeric,
            s.rejection_breakdown.hard_veto_polarity,
            s.rejection_breakdown.grey_zone_ce_reject,
            s.rejection_breakdown.crc_risk_reject,
            s.reranker.calls_total,
            s.reranker.timeouts_total,
            s.rerank_bypassed_roi_total,
            s.conditional_crc.near_miss_audits_total,
            s.conditional_crc.lambda_expansions_total,
            s.dag_atomized_entries,
            s.path_b_anchor_prompt_tokens,
            s.input_token_savings_ratio,
            s.output_token_savings_ratio,
            s.total_token_savings_ratio,
            s.crc.lambda_t,
            s.conditional_crc.lambda_ce,
            s.conditional_crc.lambda_fast,
            s.conditional_crc.rolling_hit_only_precision,
            s.conditional_crc.drift_alerts,
            s.crc.e_value,
            s.rolling_shadow_quality,
            s.lifecycle.live_entries,
            s.lifecycle.knowledge_epoch,
            s.redis_sync.epoch_resync_total,
            s.fail_open_fallbacks,
            s.rate_limiter_rejected,
        );
        // Phase 5 Prometheus Histogram: `edkvm_rerank_duration_seconds`
        out.push_str(&self.reranker.render_prometheus_histogram());

        // Phase 5 Bypass reasons breakdown: `edkvm_bypass_reason_total{reason="..."}`
        out.push_str("# HELP edkvm_bypass_reason_total Requests bypassed from caching grouped by protocol/safety reason\n");
        out.push_str("# TYPE edkvm_bypass_reason_total counter\n");
        for reason in [
            BypassReason::PiiCredential,
            BypassReason::VolatileIntent,
            BypassReason::AgentToolLoop,
            BypassReason::MultiNumericGuard,
            BypassReason::HighTemperature,
            BypassReason::MultipleChoicesN,
            BypassReason::MultimodalInput,
        ] {
            let cnt = s
                .bypass_reason_breakdown
                .get(reason.prom_label())
                .copied()
                .unwrap_or(0);
            out.push_str(&format!(
                "edkvm_bypass_reason_total{{reason=\"{}\"}} {}\n",
                reason.prom_label(),
                cnt
            ));
        }

        // Phase 5 L2 WriteAdmissionGuard rejections: `edkvm_l2_write_rejected_total{reason="..."}`
        out.push_str("# HELP edkvm_l2_write_rejected_total Upstream responses rejected from entering L2 shared cache\n");
        out.push_str("# TYPE edkvm_l2_write_rejected_total counter\n");
        for reason in [
            L2WriteRejectionReason::EmptyOrWhitespace,
            L2WriteRejectionReason::TooShort,
            L2WriteRejectionReason::NonStopFinishReason,
            L2WriteRejectionReason::ToolCallResponse,
            L2WriteRejectionReason::ToolPolicyBlocked,
            L2WriteRejectionReason::RefusalOrErrorTemplate,
            L2WriteRejectionReason::InvalidJsonFormat,
            L2WriteRejectionReason::ContainsPii,
        ] {
            let cnt = s
                .l2_write_rejected_breakdown
                .get(reason.as_str())
                .copied()
                .unwrap_or(0);
            out.push_str(&format!(
                "edkvm_l2_write_rejected_total{{reason=\"{}\"}} {}\n",
                reason.as_str(),
                cnt
            ));
        }
        out.push_str(&format!(
            "# HELP edkvm_wal_compactions_total Automatic WAL-to-FP16-snapshot compactions completed\n\
             # TYPE edkvm_wal_compactions_total counter\n\
             edkvm_wal_compactions_total {}\n\
             # HELP edkvm_indexed_lsh_namespaces Namespaces accelerated by dense SimHash LSH index\n\
             # TYPE edkvm_indexed_lsh_namespaces gauge\n\
             edkvm_indexed_lsh_namespaces {}\n\
             # HELP edkvm_indexed_sparse_namespaces Namespaces indexed in the sparse inverted index\n\
             # TYPE edkvm_indexed_sparse_namespaces gauge\n\
             edkvm_indexed_sparse_namespaces {}\n\
             # HELP edkvm_hybrid_sparse_rescues_total Candidates rescued from LSH misses by the sparse inverted index\n\
             # TYPE edkvm_hybrid_sparse_rescues_total counter\n\
             edkvm_hybrid_sparse_rescues_total {}\n\
             # HELP edkvm_hybrid_rrf_promotions_total Times hybrid RRF promoted a sparse-matched candidate to rank 0\n\
             # TYPE edkvm_hybrid_rrf_promotions_total counter\n\
             edkvm_hybrid_rrf_promotions_total {}\n\
             # HELP edkvm_online_shadow_audits_total Online sampled shadow audits completed on cache hits\n\
             # TYPE edkvm_online_shadow_audits_total counter\n\
             edkvm_online_shadow_audits_total {}\n\
             # HELP edkvm_shadow_auto_heals_total Automatic self-healing actions triggered by online shadow drift\n\
             # TYPE edkvm_shadow_auto_heals_total counter\n\
             edkvm_shadow_auto_heals_total{{action=\"refreshed\"}} {}\n\
             edkvm_shadow_auto_heals_total{{action=\"evicted\"}} {}\n\
             # HELP edkvm_tool_policy_blocked_total Tool-call cache writes blocked by allowlist/denylist policy\n\
             # TYPE edkvm_tool_policy_blocked_total counter\n\
             edkvm_tool_policy_blocked_total {}\n\
             # HELP edkvm_zero_embed_exact_hits_total Stage-0 O(1) exact cache hits served without invoking embedding inference\n\
             # TYPE edkvm_zero_embed_exact_hits_total counter\n\
             edkvm_zero_embed_exact_hits_total {}\n\
             # HELP edkvm_embedder_cache_hits_total Lock-free in-process embedding cache hits\n\
             # TYPE edkvm_embedder_cache_hits_total counter\n\
             edkvm_embedder_cache_hits_total {}\n\
             # HELP edkvm_embedder_singleflight_coalesced_total Concurrent identical remote embedding calls coalesced via singleflight\n\
             # TYPE edkvm_embedder_singleflight_coalesced_total counter\n\
             edkvm_embedder_singleflight_coalesced_total {}\n\
             # HELP edkvm_embedder_remote_calls_total Actual remote HTTP embedding batches dispatched\n\
             # TYPE edkvm_embedder_remote_calls_total counter\n\
             edkvm_embedder_remote_calls_total {}\n\
             # HELP edkvm_tool_result_cache_hits_total Cross-context canonical tool-result cache hits\n\
             # TYPE edkvm_tool_result_cache_hits_total counter\n\
             edkvm_tool_result_cache_hits_total {}\n\
             # HELP edkvm_tool_result_cache_stores_total Tool results stored (explicit or passively harvested)\n\
             # TYPE edkvm_tool_result_cache_stores_total counter\n\
             edkvm_tool_result_cache_stores_total {}\n\
             # HELP edkvm_tool_suffix_synthesis_hits_total Cross-context suffix tool-loop synthesis cache hits\n\
             # TYPE edkvm_tool_suffix_synthesis_hits_total counter\n\
             edkvm_tool_suffix_synthesis_hits_total {}\n\
             # HELP edkvm_agent_context_compactions_total Prefix-safe multi-turn Agent context compactions applied on cache miss\n\
             # TYPE edkvm_agent_context_compactions_total counter\n\
             edkvm_agent_context_compactions_total {}\n\
             # HELP edkvm_agent_context_tokens_saved_total Estimated input tokens saved via multi-turn Agent context compaction\n\
             # TYPE edkvm_agent_context_tokens_saved_total counter\n\
             edkvm_agent_context_tokens_saved_total {}\n",
            s.wal_compactions,
            s.indexed_lsh_namespaces,
            s.indexed_sparse_namespaces,
            s.hybrid_sparse_rescues,
            s.hybrid_rrf_promotions,
            s.online_shadow_audits_sampled,
            s.shadow_auto_heals_refreshed,
            s.shadow_auto_heals_evicted,
            s.tool_policy_blocked,
            s.zero_embed_exact_hits,
            s.embedder.cache_hits_total,
            s.embedder.singleflight_coalesced_total,
            s.embedder.remote_calls_total,
            s.tool_result_cache_hits,
            s.tool_result_cache_stores,
            s.tool_suffix_synthesis_hits,
            s.agent_context_compactions,
            s.agent_context_tokens_saved,
        ));
        out.push_str("# HELP edkvm_dag_fallback_total Compound DAG queries falling back to full upstream oracle grouped by reason\n");
        out.push_str("# TYPE edkvm_dag_fallback_total counter\n");
        for reason in [
            "zero_atomic_hits",
            "synthesis_blocked",
            "voi_negative",
            "subquery_miss",
        ] {
            let cnt = s.dag_fallback_breakdown.get(reason).copied().unwrap_or(0);
            out.push_str(&format!(
                "edkvm_dag_fallback_total{{reason=\"{reason}\"}} {cnt}\n"
            ));
        }
        out
    }

    /// Render Prometheus text exposition format (`GET /metrics`) including per-namespace OCRC gauges.
    pub fn render_prometheus_metrics_with_namespaces(&self) -> String {
        let mut out = self.render_prometheus_metrics();
        let s = self.admin_stats();
        if !s.conditional_crc.namespaces.is_empty() {
            out.push_str("# HELP edkvm_namespace_hit_only_precision Per-namespace rolling Hit-Only Precision\n");
            out.push_str("# TYPE edkvm_namespace_hit_only_precision gauge\n");
            for (ns, st) in &s.conditional_crc.namespaces {
                let esc = ns.replace('"', "");
                out.push_str(&format!(
                    "edkvm_namespace_hit_only_precision{{namespace=\"{esc}\"}} {:.4}\n",
                    st.hit_only_precision
                ));
                out.push_str(&format!(
                    "edkvm_namespace_conditional_crc_lambda{{namespace=\"{esc}\",path=\"ce\"}} {:.4}\n",
                    st.lambda_ce
                ));
                out.push_str(&format!(
                    "edkvm_namespace_conditional_crc_lambda{{namespace=\"{esc}\",path=\"fast\"}} {:.4}\n",
                    st.lambda_fast
                ));
                out.push_str(&format!(
                    "edkvm_namespace_e_value{{namespace=\"{esc}\",path=\"ce\"}} {:.4}\n",
                    st.ce_e_value
                ));
                out.push_str(&format!(
                    "edkvm_namespace_e_value{{namespace=\"{esc}\",path=\"fast\"}} {:.4}\n",
                    st.fast_e_value
                ));
                out.push_str(&format!(
                    "edkvm_namespace_near_miss_audits_total{{namespace=\"{esc}\"}} {}\n",
                    st.near_miss_audits
                ));
                out.push_str(&format!(
                    "edkvm_namespace_ocrc_lambda_expansions_total{{namespace=\"{esc}\"}} {}\n",
                    st.lambda_expansions
                ));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapters::{CompositeOracleAdapter, ReqwestSlmRenderer};
    use crate::pipeline::guard::verify_symbolic_equivalence;

    #[test]
    fn phase6_zero_lexicon_guard_blocks_paws_swaps_and_gsm8k_numbers() {
        // 1. PAWS directional role swap ("from New York to Florida" vs "from Florida to New York") -> Weighted Kendall-Tau!
        let fp_a = extract_symbolic_fingerprint("Flights from New York to Florida are expensive.");
        let fp_b = extract_symbolic_fingerprint("Flights from Florida to New York are expensive.");
        let v_paws = verify_symbolic_equivalence(&fp_a, &fp_b);
        assert!(
            v_paws.soft_risk.needs_structural_rerank() && v_paws.soft_risk.kendall_order_inversion > 0.15,
            "PAWS role swap must strip fast-path and trigger Kendall-Tau order risk, got {v_paws:?}"
        );

        // 2. GSM8K numeric change (16 eggs vs 18 eggs) -> Hard Veto!
        let fp_n1 = extract_symbolic_fingerprint("Janet's ducks lay 16 eggs per day. She eats 3.");
        let fp_n2 = extract_symbolic_fingerprint("Janet's ducks lay 18 eggs per day. She eats 3.");
        let v_num = verify_symbolic_equivalence(&fp_n1, &fp_n2);
        assert!(!v_num.equivalent);
        assert_eq!(v_num.hard_veto, HardVetoReason::NumericMismatch);

        // 3. Cross-entity collision ("capital of France" vs "capital of Germany") -> Salient Diff strips Fast-Path!
        let fp_e1 = extract_symbolic_fingerprint("What is the capital of France?");
        let fp_e2 = extract_symbolic_fingerprint("What is the capital of Germany?");
        let v_ent = verify_symbolic_equivalence(&fp_e1, &fp_e2);
        assert!(v_ent.soft_risk.has_salient_perturbation);
    }

    #[tokio::test]
    async fn shared_gateway_performs_cross_user_l2_hit_and_dag_partial_hit() {
        let cfg = EdkvmConfig {
            enable_l2_global_sharing: true,
            enable_dag_partial_hit: true,
            l2_similarity_threshold: 0.85,
            ..Default::default()
        };

        let oracle: Arc<dyn OraclePort> = Arc::new(CompositeOracleAdapter::new(cfg.stalk_dim));
        let slm: Arc<dyn SlmRendererPort> = Arc::new(ReqwestSlmRenderer::new());
        let gw = Arc::new(SharedKvGateway::new(&cfg, oracle, slm));
        gw.register_eval_oracle(
            vec![
                (
                    "What is the capital of France?".to_string(),
                    "Paris".to_string(),
                ),
                (
                    "What is the capital of Japan?".to_string(),
                    "Tokyo".to_string(),
                ),
            ],
            None,
        );
        let ref_qa = Arc::new(BTreeMap::new());

        let scope_a = RequestScope::from_metadata(Some("tenant-a"), Some("user-a"), None);
        let r1 = gw
            .handle_chat_query(
                "What is the capital of France?",
                &scope_a,
                None,
                &cfg,
                &ref_qa,
            )
            .await
            .expect("q1 ok");
        assert_eq!(r1.response_text, "Paris");
        assert_eq!(r1.route, RouteTier::FullOracle);

        let scope_b = RequestScope::from_metadata(Some("tenant-b"), Some("user-b"), None);
        let r2 = gw
            .handle_chat_query(
                "1. What is the capital of France? 2. What is the capital of Japan?",
                &scope_b,
                None,
                &cfg,
                &ref_qa,
            )
            .await
            .expect("q2 ok");
        assert!(r2.was_partial_hit, "expected DAG partial hit");
        assert_eq!(r2.dag_cached_nodes, 1);
        assert_eq!(r2.dag_miss_nodes, 1);
        assert!(r2.response_text.contains("Paris"));
        assert!(r2.response_text.contains("Tokyo"));
    }

    struct RecordingOracle {
        prompts: std::sync::Mutex<Vec<String>>,
        answers: BTreeMap<String, String>,
    }

    #[async_trait::async_trait]
    impl OraclePort for RecordingOracle {
        async fn call(
            &self,
            query_text: &str,
            _config: &OracleRuntimeConfig,
            _reference_qa: &BTreeMap<String, String>,
        ) -> EdkvmResult<crate::ports::OracleResult> {
            Ok(self.evaluate_mock(query_text, _reference_qa))
        }

        fn evaluate_mock(
            &self,
            query_text: &str,
            _reference_qa: &BTreeMap<String, String>,
        ) -> crate::ports::OracleResult {
            self.prompts.lock().unwrap().push(query_text.to_string());
            let answer = self
                .answers
                .iter()
                .find_map(|(k, v)| query_text.contains(k.as_str()).then(|| v.clone()))
                .unwrap_or_else(|| format!("Answer for: {query_text}"));
            crate::ports::OracleResult {
                text: answer,
                conclusion_code: "OK".to_string(),
                slots: BTreeMap::new(),
                reasoning_steps: Vec::new(),
                tokens_used: 40,
                provider_used: crate::domain::OracleProvider::Mock,
                tool_calls: None,
                finish_reason: Some("stop".to_string()),
                prompt_tokens: Some(16),
                completion_tokens: Some(24),
                upstream_cached_tokens: 0,
                upstream_ttft_ms: 0.0,
                upstream_total_ms: 0.0,
            }
        }
    }

    #[tokio::test]
    async fn dag_full_assembly_zero_upstream_partial_delta_bidirectional_and_safety() {
        let cfg = EdkvmConfig {
            enable_l2_global_sharing: true,
            enable_dag_partial_hit: true,
            l2_similarity_threshold: 0.85,
            ..Default::default()
        };

        let mut answers = BTreeMap::new();
        answers.insert(
            "CAP".to_string(),
            "好的，下面为您解释：CAP 定理中的 P 表示分区容错性，即发生网络分区时系统仍能继续对外运行。"
                .to_string(),
        );
        answers.insert(
            "Raft".to_string(),
            "当然，Raft 的 Leader Election 由 Follower 选举超时触发，转为 Candidate 发起 RequestVote。"
                .to_string(),
        );
        answers.insert(
            "LSM-Tree".to_string(),
            "LSM-Tree Compaction 在后台合并 SSTable 层级时反复读写同一份键值数据，从而引发写放大。"
                .to_string(),
        );
        answers.insert(
            "500 元以上".to_string(),
            "超过 500 元需要部门总监与财务复核审批。".to_string(),
        );
        answers.insert(
            "500 元以内".to_string(),
            "500 元以内支持极速免审直接报销。".to_string(),
        );

        let rec_oracle = Arc::new(RecordingOracle {
            prompts: std::sync::Mutex::new(Vec::new()),
            answers,
        });
        let oracle: Arc<dyn OraclePort> = rec_oracle.clone();
        let slm: Arc<dyn SlmRendererPort> = Arc::new(ReqwestSlmRenderer::new());
        let gw = Arc::new(SharedKvGateway::new(&cfg, oracle, slm));
        let ref_qa = Arc::new(BTreeMap::new());

        // 1. Seed two single-turn queries under a shared public/protocol scope (no hardcoded polite-wrapper stripping).
        let scope_shared = RequestScope::from_metadata(Some("t1"), Some("u1"), None);

        let _ = gw
            .handle_chat_query(
                "分布式系统 CAP 定理中的 P（分区容错性）是什么意思？",
                &scope_shared,
                None,
                &cfg,
                &ref_qa,
            )
            .await
            .expect("seed 1");
        let _ = gw
            .handle_chat_query(
                "Raft 共识算法中的 Leader Election（领导者选举）是如何触发的？",
                &scope_shared,
                None,
                &cfg,
                &ref_qa,
            )
            .await
            .expect("seed 2");
        assert_eq!(rec_oracle.prompts.lock().unwrap().len(), 2);

        // 2. Compound numbered query from another user in the same L2 contract -> DAG_FULL_ASSEMBLY (0 upstream calls!).
        let scope_user2 = RequestScope::from_metadata(Some("t2"), Some("u2"), None);
        let calls_before_full = rec_oracle.prompts.lock().unwrap().len();
        let full_res = gw
            .handle_chat_query(
                "问题列表：1. 分布式系统 CAP 定理中的 P（分区容错性）是什么意思？ 2. Raft 共识算法中的 Leader Election（领导者选举）是如何触发的？",
                &scope_user2,
                None,
                &cfg,
                &ref_qa,
            )
            .await
            .expect("full assembly");
        assert_eq!(
            rec_oracle.prompts.lock().unwrap().len(),
            calls_before_full,
            "DAG_FULL_ASSEMBLY must trigger strictly 0 upstream Oracle calls"
        );
        assert_eq!(full_res.decision_stage, "DAG_FULL_ASSEMBLY");
        assert_eq!(full_res.dag_decision, Some("DAG_FULL_ASSEMBLY"));
        assert!(full_res.was_partial_hit);
        assert_eq!(full_res.dag_cached_nodes, 2);
        assert_eq!(full_res.dag_miss_nodes, 0);
        assert!(full_res.response_text.contains("分区容错性"));
        assert!(full_res.response_text.contains("RequestVote"));

        // 3. Partial delta (1 cached + 1 new) -> upstream receives ONLY the missed subquery.
        let calls_before_delta = rec_oracle.prompts.lock().unwrap().len();
        let delta_res = gw
            .handle_chat_query(
                "1. 分布式系统 CAP 定理中的 P（分区容错性）是什么意思？ 2. LSM-Tree 的 Compaction 为什么会产生写放大？",
                &scope_user2,
                None,
                &cfg,
                &ref_qa,
            )
            .await
            .expect("partial delta");
        let (delta_call_cnt, delta_sent) = {
            let prompts_guard = rec_oracle.prompts.lock().unwrap();
            (
                prompts_guard.len(),
                prompts_guard.last().cloned().unwrap_or_default(),
            )
        };
        assert_eq!(delta_call_cnt, calls_before_delta + 1);
        assert!(
            delta_sent.contains("LSM-Tree") && !delta_sent.contains("CAP"),
            "delta upstream prompt must only contain missed subquery, got: {delta_sent}"
        );
        assert_eq!(delta_res.decision_stage, "DAG_PARTIAL_DELTA");
        assert_eq!(delta_res.dag_cached_nodes, 1);
        assert_eq!(delta_res.dag_miss_nodes, 1);
        assert!(delta_res.response_text.contains("分区容错性"));
        assert!(delta_res.response_text.contains("写放大"));

        // 4. Bidirectional: follow-up single query on the delta-resolved atom hits L2 with 0 upstream calls!
        let scope_plain = RequestScope::from_metadata(Some("t4"), Some("u4"), None);
        let calls_before_single = rec_oracle.prompts.lock().unwrap().len();
        let single_hit = gw
            .handle_chat_query(
                "LSM-Tree 的 Compaction 为什么会产生写放大？",
                &scope_plain,
                None,
                &cfg,
                &ref_qa,
            )
            .await
            .expect("single bidirectional hit");
        assert_eq!(
            rec_oracle.prompts.lock().unwrap().len(),
            calls_before_single
        );
        assert_eq!(single_hit.route, RouteTier::LocalDirect);
        assert!(single_hit.response_text.contains("写放大"));

        // 5. Safety: math operator / numeric bound change (`<= 500` vs `> 500`) must NOT falsely hit cached atom.
        let _ = gw
            .handle_chat_query(
                "Budget <= 500 approval policy?",
                &scope_plain,
                None,
                &cfg,
                &ref_qa,
            )
            .await
            .expect("seed <= 500");
        let calls_before_trap = rec_oracle.prompts.lock().unwrap().len();
        let trap_res = gw
            .handle_chat_query(
                "1. 分布式系统 CAP 定理中的 P（分区容错性）是什么意思？ 2. Budget > 500 approval policy?",
                &scope_plain,
                None,
                &cfg,
                &ref_qa,
            )
            .await
            .expect("compound trap");
        assert_eq!(
            rec_oracle.prompts.lock().unwrap().len(),
            calls_before_trap + 1
        );
        assert_eq!(trap_res.decision_stage, "DAG_PARTIAL_DELTA");
        assert!(trap_res.response_text.contains("Budget > 500"));

        let stats = gw.admin_stats();
        assert_eq!(stats.dag_full_assembly_hits, 1);
        assert_eq!(stats.dag_partial_delta_hits, 2);
        assert_eq!(stats.dag_composed_hits, 3);
    }

    #[tokio::test]
    async fn streaming_bypass_and_disabled_singleflight_never_fake_stream() {
        let cfg = EdkvmConfig {
            enable_semantic_singleflight: false,
            ..Default::default()
        };
        let oracle: Arc<dyn OraclePort> = Arc::new(CompositeOracleAdapter::new(cfg.stalk_dim));
        let slm: Arc<dyn SlmRendererPort> = Arc::new(ReqwestSlmRenderer::new());
        let gw = Arc::new(SharedKvGateway::new(&cfg, oracle, slm));
        let ref_qa = Arc::new(BTreeMap::new());

        // 1. Hard Bypass (high temperature) MUST return LiveSingleflight, never Immediate.
        let mut bypass_scope = RequestScope::from_metadata(Some("t1"), Some("u1"), None);
        bypass_scope.temperature = Some(0.9);
        let plan_bypass = gw
            .handle_chat_query_stream(
                "Write a poem about Rust.",
                &bypass_scope,
                None,
                true,
                &cfg,
                &ref_qa,
            )
            .await
            .expect("bypass stream plan");
        match plan_bypass {
            SharedStreamPlan::LiveSingleflight(sub) => {
                assert_eq!(sub.decision_stage, "BYPASS");
                assert_eq!(sub.cache_tier, CacheTier::Bypass);
                assert!(sub.middleware_overhead_ms < 50.0);
                let payload = await_singleflight_completion(sub.rx)
                    .await
                    .expect("live bypass completes");
                assert!(!payload.answer.is_empty());
            }
            SharedStreamPlan::Immediate(_) => {
                panic!("Bypass stream must NEVER degrade into Immediate fake-streaming!");
            }
        }

        // 2. Atomic miss with enable_semantic_singleflight=false MUST also return LiveSingleflight!
        let normal_scope = RequestScope::from_metadata(Some("t1"), Some("u1"), None);
        let plan_miss = gw
            .handle_chat_query_stream(
                "Explain zero-copy networking in Rust.",
                &normal_scope,
                None,
                true,
                &cfg,
                &ref_qa,
            )
            .await
            .expect("non-sf miss stream plan");
        match plan_miss {
            SharedStreamPlan::LiveSingleflight(sub) => {
                assert_eq!(sub.route, RouteTier::FullOracle);
                let payload = await_singleflight_completion(sub.rx)
                    .await
                    .expect("live non-sf completes");
                assert!(!payload.answer.is_empty());
            }
            SharedStreamPlan::Immediate(_) => {
                panic!("Non-singleflight miss must NEVER degrade into Immediate fake-streaming!");
            }
        }
    }

    #[test]
    fn prefix_safe_tool_delta_context_preserves_prefix_messages_and_tools_identically() {
        let outer = UpstreamChatContext {
            model: Some("gemini-4-hydrogen-low".to_string()),
            messages: vec![
                serde_json::json!({"role": "system", "content": "System prompt prefix."}),
                serde_json::json!({"role": "user", "content": "Turn 1"}),
                serde_json::json!({"role": "assistant", "content": "Turn 1 answer"}),
                serde_json::json!({"role": "user", "content": "1. Who wrote Dream of the Red Chamber? 2. What is today's date?"}),
            ],
            tools: Some(vec![serde_json::json!({
                "type": "function",
                "function": {"name": "get_date", "parameters": {"type": "object"}}
            })]),
            prompt_cache_key: Some("edkvm:sess-42".to_string()),
            ..Default::default()
        };
        let dag = CausalDagDecomposer::decompose(
            "1. Who wrote Dream of the Red Chamber? 2. What is today's date?",
        );
        let mut cached = BTreeMap::new();
        cached.insert(0_usize, "Cao Xueqin".to_string());
        let patched = build_prefix_safe_tool_delta_context(Some(&outer), &dag, &cached, &[0])
            .expect("prefix-safe tool context");
        assert_eq!(patched.tools, outer.tools);
        assert_eq!(patched.prompt_cache_key, outer.prompt_cache_key);
        assert_eq!(patched.messages[0], outer.messages[0]);
        assert_eq!(patched.messages[1], outer.messages[1]);
        assert_eq!(patched.messages[2], outer.messages[2]);
        let last_content = patched.messages[3]["content"].as_str().unwrap();
        assert!(last_content.contains("Cao Xueqin"));
    }
}
