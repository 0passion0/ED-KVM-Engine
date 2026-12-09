//! End-to-End External Dynamical KV Manifold Engine (ED-KVM).
//!
//! Orchestrates all 5 stages:
//!   1. FHRR Holographic Encoding & Subproblem Topology Decomposition
//!   2. Domain-Sharded Fast-Weight TTT Resonance & Epistemic Surprise `S_pre`
//!   3. Cellular Sheaf Gluing, Cohomology Obstruction `E_F(s)`, and Gap Subgraph `E_gap`
//!   4. Conformal Risk Control Three-Tier Routing (`LOCAL_DIRECT` / `SURGICAL_PATCH` / `FULL_ORACLE`)
//!   5. Non-Blocking Async TTT Compression, Sheaf Fine-Tuning, and Shadow Blind Auditing

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use tokio::sync::RwLock;

use crate::adapters::embedder::CompositeDenseEmbedder;
use crate::adapters::oracle::{estimate_tokens, reference_qa_key};
use crate::core::crc::{ConformalRiskController, SerializedCrc};
use crate::core::fhrr::{FhrrEncoder, FhrrSerializedState};
use crate::core::sheaf::{CellularSheafEngine, ObstructionResult, SerializedSheaf};
use crate::core::ttt_memory::{
    DomainShardedTttMemory, SerializedDomainShardedTtt, TttUpdateOptions, PUBLIC_NAMESPACE,
};
use crate::domain::{
    current_epoch_ms, round_n, BypassReason, Clause, DecoderMode, DiffusionStepLog, DomainShardId,
    EdkvmConfig, EdkvmMetrics, EdkvmResult, EncodingMode, NodeTraceSummary, PartialEdkvmConfig,
    QueryGraph, QueryTrace, ReasoningSkeleton, RouteTier, SlotValue,
};
use crate::pipeline::decoder::{
    DecoderConfig, DualTrackEntry, LocalDualTrackDecoder, RenderedOutput, SerializedDualTrackStore,
};
use crate::pipeline::guard::{RequestScope, SecurityGuard};
use crate::pipeline::judge::IntelligenceJudge;
use crate::pipeline::neuro_symbolic::{
    extract_neuro_symbolic_frame_hybrid, OnlinePrototypeDistiller, SerializedDistiller,
};
use crate::pipeline::parser::{ParsedSemantics, QueryParser};
use crate::ports::{
    CheckpointStore, DenseEmbedderPort, EmbedderRuntimeConfig, OraclePort, OracleResult,
    OracleRuntimeConfig, SlmRendererPort, UpstreamChatContext,
};

/// Execution controls for `EdkvmEngine::process_query`.
#[derive(Debug, Clone, Default)]
pub struct ProcessQueryOptions {
    /// Wait for writeback/audit completion synchronously (true in benchmarks/tests).
    pub sync_background: bool,
    /// Force shadow audit regardless of `audit_prob`.
    pub force_audit: bool,
    /// Deterministic uniform `[0.0, 1.0)` override for reproducible shadow auditing.
    pub audit_rng_sample: Option<f64>,
    /// Tenant, user, system-prompt, and Agent tool isolation scope.
    pub scope: RequestScope,
    /// Optional full multi-turn / tool-calling OpenAI context forwarded on Oracle bypass.
    pub upstream_context: Option<UpstreamChatContext>,
}

/// Interactive FHRR algebra & analogical transfer diagnostics payload.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AnalogyDiagnostics {
    pub clauses_a: Vec<Clause>,
    pub clauses_b: Vec<Clause>,
    pub fhrr_torus_similarity: f64,
    pub naive_char_cosine_similarity: f64,
    pub negation_operator_self_orthogonality: f64,
    pub analogical_transfer_accuracy: f64,
}

/// Summary returned after directly ingesting a verified QA knowledge pair.
#[derive(Debug, Clone)]
pub struct QaIngestSummary {
    pub domain: DomainShardId,
    pub entity: String,
    pub surprise_after: f64,
}

/// Checkpoint persistence summary.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CheckpointSaveSummary {
    pub saved_path: String,
    pub saved_at: u64,
}

/// Deferred async manifold writeback or blind audit job dispatched off the critical request path.
#[derive(Debug, Clone)]
pub enum DeferredEvolutionJob {
    ShadowAuditPathA {
        namespace: String,
        query_text: String,
        response_text: String,
        graph: QueryGraph,
        semantics: ParsedSemantics,
        global_key: Vec<f32>,
        global_phase: Vec<f32>,
        global_bivector: Vec<f32>,
        risk_score: f64,
    },
    SurgicalWriteback {
        namespace: String,
        query_text: String,
        response_text: String,
        graph: QueryGraph,
        semantics: ParsedSemantics,
        global_key: Vec<f32>,
        global_phase: Vec<f32>,
        global_bivector: Vec<f32>,
        node_keys: BTreeMap<usize, Vec<f32>>,
        pinned_patches: BTreeMap<usize, Vec<f32>>,
        repaired_sections: BTreeMap<usize, Vec<f32>>,
        patch_res: OracleResult,
        risk_score: f64,
        run_audit: bool,
    },
    OracleWriteback {
        namespace: String,
        graph: QueryGraph,
        semantics: ParsedSemantics,
        global_key: Vec<f32>,
        global_phase: Vec<f32>,
        global_bivector: Vec<f32>,
        node_keys: BTreeMap<usize, Vec<f32>>,
        node_phases: BTreeMap<usize, Vec<f32>>,
        node_bivectors: BTreeMap<usize, Vec<f32>>,
        oracle_res: OracleResult,
        risk_score: f64,
        counterfactual_loss: f64,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct TelemetrySnapshot {
    total_queries: usize,
    #[serde(rename = "pathACount")]
    path_a_count: usize,
    #[serde(rename = "pathBCount")]
    path_b_count: usize,
    #[serde(rename = "pathCCount")]
    path_c_count: usize,
    total_prompt_tokens_est: usize,
    total_oracle_tokens_used: usize,
    rolling_intels: Vec<f64>,
    shadow_audit_count: usize,
    total_latency_ms: f64,
    #[serde(default)]
    guard_bypass_count: usize,
    #[serde(default)]
    pii_blocked_count: usize,
}

/// Filename for the append-only incremental JSONL Write-Ahead Log.
pub const WAL_FILENAME: &str = "checkpoint.wal.jsonl";

/// Incremental delta operation persisted in the Write-Ahead Log (`checkpoint.wal.jsonl`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum WalOp {
    UpsertSkeleton { entry: Box<DualTrackEntry> },
    DistillSnapshot { distiller: SerializedDistiller },
    CrcSample { risk_score: f64, loss: f64 },
    Reset,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct WalRecord {
    lsn: u64,
    timestamp: u64,
    checksum: u32,
    #[serde(default)]
    embed_model_id: String,
    #[serde(default)]
    vector_dim: usize,
    payload: WalOp,
}

impl WalRecord {
    fn compute_checksum(lsn: u64, payload: &WalOp) -> u32 {
        let encoded = serde_json::to_string(payload).unwrap_or_default();
        crate::core::fhrr::fnv1a32(&format!("{lsn}:{encoded}"))
    }

    fn new(lsn: u64, embed_model_id: String, vector_dim: usize, payload: WalOp) -> Self {
        let checksum = Self::compute_checksum(lsn, &payload);
        Self {
            lsn,
            timestamp: current_epoch_ms(),
            checksum,
            embed_model_id,
            vector_dim,
            payload,
        }
    }

    fn is_checksum_valid(&self) -> bool {
        Self::compute_checksum(self.lsn, &self.payload) == self.checksum
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct FullCheckpointPayload {
    version: u32,
    saved_at: u64,
    #[serde(default)]
    base_lsn: u64,
    #[serde(default)]
    embed_model_id: String,
    #[serde(default)]
    vector_dim: usize,
    config: EdkvmConfig,
    fhrr: FhrrSerializedState,
    ttt: SerializedDomainShardedTtt,
    sheaf: SerializedSheaf,
    crc: SerializedCrc,
    dual_track: SerializedDualTrackStore,
    #[serde(default)]
    distiller: SerializedDistiller,
    telemetry: TelemetrySnapshot,
}

/// Lock-free atomic telemetry for the 3-phase `RwLock` concurrency architecture.
#[derive(Debug, Default)]
pub struct ConcurrencyTelemetry {
    in_flight: AtomicUsize,
    peak_in_flight: AtomicUsize,
    rw_read_acquisitions: AtomicU64,
    rw_write_acquisitions: AtomicU64,
    total_lock_wait_ns: AtomicU64,
    total_lock_hold_ns: AtomicU64,
    max_lock_hold_ns: AtomicU64,
    lock_samples: AtomicU64,
    total_unlocked_io_ns: AtomicU64,
}

impl ConcurrencyTelemetry {
    pub fn enter_in_flight(self: &Arc<Self>) -> InFlightGuard {
        let now = self.in_flight.fetch_add(1, Ordering::AcqRel) + 1;
        self.peak_in_flight.fetch_max(now, Ordering::AcqRel);
        InFlightGuard {
            telemetry: Arc::clone(self),
        }
    }

    pub fn record_read_lock(&self, wait_ns: u64, hold_ns: u64) {
        self.rw_read_acquisitions.fetch_add(1, Ordering::Relaxed);
        self.record_lock_timing(wait_ns, hold_ns);
    }

    pub fn record_write_lock(&self, wait_ns: u64, hold_ns: u64) {
        self.rw_write_acquisitions.fetch_add(1, Ordering::Relaxed);
        self.record_lock_timing(wait_ns, hold_ns);
    }

    pub fn record_unlocked_io(&self, io_ns: u64) {
        self.total_unlocked_io_ns
            .fetch_add(io_ns, Ordering::Relaxed);
    }

    fn record_lock_timing(&self, wait_ns: u64, hold_ns: u64) {
        self.total_lock_wait_ns
            .fetch_add(wait_ns, Ordering::Relaxed);
        self.total_lock_hold_ns
            .fetch_add(hold_ns, Ordering::Relaxed);
        self.max_lock_hold_ns.fetch_max(hold_ns, Ordering::Relaxed);
        self.lock_samples.fetch_add(1, Ordering::Relaxed);
    }

    pub fn reset(&self) {
        self.peak_in_flight
            .store(self.in_flight.load(Ordering::Acquire), Ordering::Release);
        self.rw_read_acquisitions.store(0, Ordering::Relaxed);
        self.rw_write_acquisitions.store(0, Ordering::Relaxed);
        self.total_lock_wait_ns.store(0, Ordering::Relaxed);
        self.total_lock_hold_ns.store(0, Ordering::Relaxed);
        self.max_lock_hold_ns.store(0, Ordering::Relaxed);
        self.lock_samples.store(0, Ordering::Relaxed);
        self.total_unlocked_io_ns.store(0, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> ConcurrencySnapshot {
        let samples = self.lock_samples.load(Ordering::Relaxed);
        let avg_wait_us = if samples > 0 {
            (self.total_lock_wait_ns.load(Ordering::Relaxed) as f64 / samples as f64) / 1000.0
        } else {
            0.0
        };
        let avg_hold_us = if samples > 0 {
            (self.total_lock_hold_ns.load(Ordering::Relaxed) as f64 / samples as f64) / 1000.0
        } else {
            0.0
        };
        let max_hold_us = self.max_lock_hold_ns.load(Ordering::Relaxed) as f64 / 1000.0;
        let io_unlocked_ms = self.total_unlocked_io_ns.load(Ordering::Relaxed) as f64 / 1_000_000.0;
        ConcurrencySnapshot {
            concurrent_in_flight: self.in_flight.load(Ordering::Acquire),
            peak_concurrent_in_flight: self.peak_in_flight.load(Ordering::Acquire),
            avg_lock_wait_us: round_n(avg_wait_us, 2),
            avg_lock_hold_us: round_n(avg_hold_us, 2),
            max_lock_hold_us: round_n(max_hold_us, 2),
            rw_read_acquisitions: self.rw_read_acquisitions.load(Ordering::Relaxed),
            rw_write_acquisitions: self.rw_write_acquisitions.load(Ordering::Relaxed),
            io_time_unlocked_ms: round_n(io_unlocked_ms, 2),
        }
    }
}

/// Snapshot of atomic concurrency telemetry counters.
#[derive(Debug, Clone, Copy, Default)]
pub struct ConcurrencySnapshot {
    pub concurrent_in_flight: usize,
    pub peak_concurrent_in_flight: usize,
    pub avg_lock_wait_us: f64,
    pub avg_lock_hold_us: f64,
    pub max_lock_hold_us: f64,
    pub rw_read_acquisitions: u64,
    pub rw_write_acquisitions: u64,
    pub io_time_unlocked_ms: f64,
}

/// RAII drop guard keeping `in_flight` accurate even on early error return.
pub struct InFlightGuard {
    telemetry: Arc<ConcurrencyTelemetry>,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.telemetry.in_flight.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Core External Dynamical KV Manifold Engine wired via Hexagonal ports.
pub struct EdkvmEngine {
    pub config: EdkvmConfig,
    pub encoder: FhrrEncoder,
    pub ttt_mem: DomainShardedTttMemory,
    pub sheaf: CellularSheafEngine,
    pub crc: ConformalRiskController,
    pub parser: QueryParser,
    pub decoder: LocalDualTrackDecoder,
    pub distiller: OnlinePrototypeDistiller,
    pub judge: IntelligenceJudge,

    oracle: Arc<dyn OraclePort>,
    slm: Arc<dyn SlmRendererPort>,
    store: Arc<dyn CheckpointStore>,
    embedder: Arc<dyn DenseEmbedderPort>,
    reference_qa: Arc<BTreeMap<String, String>>,
    concurrency: Arc<ConcurrencyTelemetry>,

    total_queries: usize,
    path_a_count: usize,
    path_b_count: usize,
    path_c_count: usize,
    total_prompt_tokens_est: usize,
    total_oracle_tokens_used: usize,
    rolling_intels: VecDeque<f64>,
    shadow_audit_count: usize,
    guard_bypass_count: usize,
    pii_blocked_count: usize,
    total_latency_ms: f64,
    last_checkpoint_at: Option<u64>,
    recent_traces: VecDeque<QueryTrace>,
    rng_counter: AtomicU64,

    wal_lsn: u64,
    wal_appends: usize,
    wal_bytes_written: u64,
    wal_compactions: usize,
    wal_replayed_records: usize,
    wal_skipped_corrupted: usize,
}

impl EdkvmEngine {
    /// Construct a fresh `EdkvmEngine` with injected Hexagonal ports.
    pub fn new(
        mut config: EdkvmConfig,
        oracle: Arc<dyn OraclePort>,
        slm: Arc<dyn SlmRendererPort>,
        store: Arc<dyn CheckpointStore>,
        auto_load_checkpoint: bool,
    ) -> Self {
        config.clamp_invariants();
        let encoder = FhrrEncoder::new(config.fhrr_dim, 42);
        let ttt_mem = DomainShardedTttMemory::new(
            config.fhrr_dim * 2,
            config.stalk_dim,
            config.hidden_dim,
            101,
        );
        let sheaf = CellularSheafEngine::new(config.stalk_dim, config.edge_dim, 777);
        let crc = ConformalRiskController::new(
            config.alpha,
            config.lambda_max,
            config.crc_step_size,
            config.surg_ratio,
            500,
        );
        let parser = QueryParser::new(config.stalk_dim);
        let decoder = LocalDualTrackDecoder::new(DecoderConfig {
            mode: config.decoder_mode,
            local_slm_base_url: config.local_decoder_base_url.clone(),
            local_slm_model: config.local_decoder_model.clone(),
        });
        let distiller = OnlinePrototypeDistiller::new(config.fhrr_dim);

        let mut engine = Self {
            config,
            encoder,
            ttt_mem,
            sheaf,
            crc,
            parser,
            decoder,
            distiller,
            judge: IntelligenceJudge,
            oracle,
            slm,
            store,
            embedder: Arc::new(CompositeDenseEmbedder::new()),
            reference_qa: Arc::new(BTreeMap::new()),
            concurrency: Arc::new(ConcurrencyTelemetry::default()),
            total_queries: 0,
            path_a_count: 0,
            path_b_count: 0,
            path_c_count: 0,
            total_prompt_tokens_est: 0,
            total_oracle_tokens_used: 0,
            rolling_intels: VecDeque::with_capacity(200),
            shadow_audit_count: 0,
            guard_bypass_count: 0,
            pii_blocked_count: 0,
            total_latency_ms: 0.0,
            last_checkpoint_at: None,
            recent_traces: VecDeque::with_capacity(60),
            rng_counter: AtomicU64::new(0),
            wal_lsn: 0,
            wal_appends: 0,
            wal_bytes_written: 0,
            wal_compactions: 0,
            wal_replayed_records: 0,
            wal_skipped_corrupted: 0,
        };

        if auto_load_checkpoint {
            let _ = engine.load_checkpoint();
        }
        engine
    }

    /// Expose lock-free atomic concurrency telemetry handle.
    pub fn concurrency_telemetry(&self) -> Arc<ConcurrencyTelemetry> {
        Arc::clone(&self.concurrency)
    }

    /// Expose current reference QA knowledge dictionary.
    pub fn reference_qa(&self) -> &BTreeMap<String, String> {
        &self.reference_qa
    }

    /// Cheap O(1) atomic handle clone of the reference QA dictionary for lock-free I/O.
    pub fn reference_qa_arc(&self) -> Arc<BTreeMap<String, String>> {
        Arc::clone(&self.reference_qa)
    }

    /// Register a ground-truth QA reference used by deterministic offline Mock evaluation.
    pub fn register_reference_qa(&mut self, question: &str, answer: &str) {
        let key = reference_qa_key(&self.parser, question);
        Arc::make_mut(&mut self.reference_qa).insert(key, answer.to_string());
    }

    /// Reset all manifold weights, skeletons, CRC calibration samples, and live telemetry.
    pub fn reset(&mut self) {
        self.encoder = FhrrEncoder::new(self.config.fhrr_dim, 42);
        self.ttt_mem = DomainShardedTttMemory::new(
            self.config.fhrr_dim * 2,
            self.config.stalk_dim,
            self.config.hidden_dim,
            101,
        );
        self.sheaf = CellularSheafEngine::new(self.config.stalk_dim, self.config.edge_dim, 777);
        self.crc = ConformalRiskController::new(
            self.config.alpha,
            self.config.lambda_max,
            self.config.crc_step_size,
            self.config.surg_ratio,
            500,
        );
        self.decoder.clear();
        self.distiller.clear();
        self.embedder.clear_online_terms();
        Arc::make_mut(&mut self.reference_qa).clear();
        self.total_queries = 0;
        self.path_a_count = 0;
        self.path_b_count = 0;
        self.path_c_count = 0;
        self.total_prompt_tokens_est = 0;
        self.total_oracle_tokens_used = 0;
        self.rolling_intels.clear();
        self.shadow_audit_count = 0;
        self.guard_bypass_count = 0;
        self.pii_blocked_count = 0;
        self.total_latency_ms = 0.0;
        self.recent_traces.clear();
        self.concurrency.reset();
        self.append_wal(WalOp::Reset);
    }

    fn ttt_namespace<'a>(&self, namespace: &'a str) -> &'a str {
        if self.config.strict_tenant_isolation {
            namespace
        } else {
            PUBLIC_NAMESPACE
        }
    }

    fn append_wal(&mut self, op: WalOp) {
        if !self.config.enable_wal {
            return;
        }
        self.wal_lsn = self.wal_lsn.saturating_add(1);
        let record = WalRecord::new(
            self.wal_lsn,
            self.config.effective_embed_model_id(),
            self.config.embed_vector_dim,
            op,
        );
        if let Ok(val) = serde_json::to_value(&record) {
            if let Ok(bytes) = self
                .store
                .append_wal_line(&self.config.data_dir, WAL_FILENAME, &val)
            {
                self.wal_appends += 1;
                self.wal_bytes_written = self.wal_bytes_written.saturating_add(bytes as u64);
            }
        }
    }

    /// Count of corrupted or truncated WAL tail records safely skipped during the last replay.
    pub fn wal_skipped_corrupted(&self) -> usize {
        self.wal_skipped_corrupted
    }

    /// Validate and apply a partial runtime configuration update.
    pub fn update_config(&mut self, partial: PartialEdkvmConfig) -> EdkvmConfig {
        if let Some(alpha) = partial.alpha {
            self.config.alpha = alpha;
        }
        if let Some(lambda_max) = partial.lambda_max {
            self.config.lambda_max = lambda_max;
        }
        if let Some(surg_ratio) = partial.surg_ratio {
            self.config.surg_ratio = surg_ratio;
        }
        if let Some(step) = partial.crc_step_size {
            self.config.crc_step_size = step;
        }
        if let Some(w1) = partial.w1 {
            self.config.w1 = w1;
        }
        if let Some(w2) = partial.w2 {
            self.config.w2 = w2;
        }
        if let Some(et) = partial.edge_thresh {
            self.config.edge_thresh = et;
        }
        if let Some(ap) = partial.audit_prob {
            self.config.audit_prob = ap;
        }
        if let Some(provider) = partial.oracle_provider {
            self.config.oracle_provider = provider;
        }
        if let Some(url) = partial.openai_base_url {
            self.config.openai_base_url = url;
        }
        if let Some(model) = partial.openai_model {
            self.config.openai_model = model;
        }
        if let Some(mode) = partial.decoder_mode {
            self.config.decoder_mode = mode;
        }
        if let Some(url) = partial.local_decoder_base_url {
            self.config.local_decoder_base_url = url;
        }
        if let Some(model) = partial.local_decoder_model {
            self.config.local_decoder_model = model;
        }
        if let Some(v) = partial.strict_tenant_isolation {
            self.config.strict_tenant_isolation = v;
        }
        if let Some(v) = partial.enable_pii_guard {
            self.config.enable_pii_guard = v;
        }
        if let Some(v) = partial.bypass_volatile_intents {
            self.config.bypass_volatile_intents = v;
        }
        if let Some(v) = partial.enable_zero_shot_distillation {
            self.config.enable_zero_shot_distillation = v;
        }
        if let Some(v) = partial.enable_wal {
            self.config.enable_wal = v;
        }
        if let Some(mode) = partial.encoding_mode {
            self.config.encoding_mode = mode;
        }
        if let Some(url) = partial.embedding_base_url {
            self.config.embedding_base_url = url;
        }
        if let Some(model) = partial.embedding_model {
            let sync_id = self.config.embed_model_id.is_empty()
                || self.config.embed_model_id == self.config.embedding_model;
            self.config.embedding_model = model.clone();
            if sync_id && partial.embed_model_id.is_none() {
                self.config.embed_model_id = model;
            }
        }
        if let Some(id) = partial.embed_model_id {
            self.config.embed_model_id = id;
        }
        if let Some(dim) = partial.embed_vector_dim {
            self.config.embed_vector_dim = dim;
        }
        if let Some(fp16) = partial.hnsw_storage_fp16 {
            self.config.hnsw_storage_fp16 = fp16;
        }
        if let Some(v) = partial.enable_l2_global_sharing {
            self.config.enable_l2_global_sharing = v;
        }
        if let Some(v) = partial.enable_dag_partial_hit {
            self.config.enable_dag_partial_hit = v;
        }
        if let Some(v) = partial.enable_semantic_singleflight {
            self.config.enable_semantic_singleflight = v;
        }
        if let Some(v) = partial.l2_capacity {
            self.config.l2_capacity = v;
        }
        if let Some(v) = partial.l2_similarity_threshold {
            self.config.l2_similarity_threshold = v;
        }
        if let Some(url) = partial.postgres_url {
            self.config.postgres_url = url;
        }
        if let Some(url) = partial.redis_url {
            self.config.redis_url = url;
        }
        if let Some(rps) = partial.rate_limit_rps {
            self.config.rate_limit_rps = rps;
        }
        if let Some(v) = partial.reranker_base_url {
            self.config.reranker_base_url = v;
        }
        if let Some(v) = partial.onnx_model_path {
            self.config.onnx_model_path = v;
        }
        if let Some(v) = partial.onnx_tokenizer_path {
            self.config.onnx_tokenizer_path = v;
        }
        if let Some(v) = partial.reranker_model {
            self.config.reranker_model = v;
        }
        if let Some(v) = partial.reranker_grey_low {
            self.config.reranker_grey_low = v;
        }
        if let Some(v) = partial.reranker_grey_high {
            self.config.reranker_grey_high = v;
        }
        if let Some(v) = partial.reranker_top_k {
            self.config.reranker_top_k = v;
        }
        if let Some(v) = partial.reranker_timeout_ms {
            self.config.reranker_timeout_ms = v;
        }
        if let Some(v) = partial.reranker_max_length {
            self.config.reranker_max_length = v;
        }
        if let Some(v) = partial.reranker_platt_bias {
            self.config.reranker_platt_bias = Some(v);
        }
        if let Some(v) = partial.reranker_platt_temp {
            self.config.reranker_platt_temp = Some(v);
        }
        if let Some(v) = partial.reranker_bidirectional {
            self.config.reranker_bidirectional = Some(v);
        }
        if let Some(v) = partial.crc_risk_threshold {
            self.config.crc_risk_threshold = v;
        }
        if let Some(v) = partial.crc_alpha_hit {
            self.config.crc_alpha_hit = v;
        }
        if let Some(v) = partial.crc_fast_risk_threshold {
            self.config.crc_fast_risk_threshold = v;
        }
        if let Some(v) = partial.enable_cost_aware_roi_gate {
            self.config.enable_cost_aware_roi_gate = v;
        }
        if let Some(v) = partial.input_price_per_1m {
            self.config.input_price_per_1m = v;
        }
        if let Some(v) = partial.output_price_per_1m {
            self.config.output_price_per_1m = v;
        }
        if let Some(v) = partial.rerank_cost_per_1m {
            self.config.rerank_cost_per_1m = v;
        }
        if let Some(v) = partial.roi_safety_multiplier {
            self.config.roi_safety_multiplier = v;
        }
        if let Some(v) = partial.roi_default_output_tokens {
            self.config.roi_default_output_tokens = v;
        }
        if let Some(v) = partial.fusion_w_ce {
            self.config.fusion_w_ce = v;
        }
        if let Some(v) = partial.fusion_w_cosine {
            self.config.fusion_w_cosine = v;
        }
        if let Some(v) = partial.fusion_w_entity {
            self.config.fusion_w_entity = v;
        }
        if let Some(v) = partial.fusion_w_clifford {
            self.config.fusion_w_clifford = v;
        }
        if let Some(v) = partial.fusion_w_interrogative {
            self.config.fusion_w_interrogative = v;
        }
        if let Some(v) = partial.fusion_w_decay {
            self.config.fusion_w_decay = v;
        }
        if let Some(v) = partial.fusion_w_sparse {
            self.config.fusion_w_sparse = v;
        }
        if let Some(v) = partial.max_cache_temperature {
            self.config.max_cache_temperature = v;
        }
        if let Some(v) = partial.cache_tool_calls {
            self.config.cache_tool_calls = v;
        }
        if let Some(v) = partial.near_miss_audit_delta {
            self.config.near_miss_audit_delta = v;
        }
        if let Some(v) = partial.enable_counterfactual_near_miss_audit {
            self.config.enable_counterfactual_near_miss_audit = v;
        }
        if let Some(v) = partial.singleflight_keepalive_on_zero_receivers {
            self.config.singleflight_keepalive_on_zero_receivers = v;
        }
        if let Some(v) = partial.latent_probes_path {
            self.config.latent_probes_path = v;
        }
        if let Some(v) = partial.nli_contra_threshold {
            self.config.nli_contra_threshold = v;
        }
        if let Some(v) = partial.stage2_early_exit_contra {
            self.config.stage2_early_exit_contra = v;
        }
        if let Some(v) = partial.stage2_early_exit_entail {
            self.config.stage2_early_exit_entail = v;
        }
        if let Some(v) = partial.stage2_top2_margin {
            self.config.stage2_top2_margin = v;
        }
        if let Some(v) = partial.cache_lookup_budget_ms {
            self.config.cache_lookup_budget_ms = v;
        }
        if let Some(v) = partial.auto_prompt_cache_key {
            self.config.auto_prompt_cache_key = v;
        }
        if let Some(v) = partial.enable_tool_partial_delta_hint {
            self.config.enable_tool_partial_delta_hint = v;
        }
        if let Some(v) = partial.cache_tool_allowlist {
            self.config.cache_tool_allowlist = v;
        }
        if let Some(v) = partial.cache_tool_denylist {
            self.config.cache_tool_denylist = v;
        }
        if let Some(v) = partial.wal_compact_ops {
            self.config.wal_compact_ops = v;
        }
        if let Some(v) = partial.shadow_audit_sample_rate {
            self.config.shadow_audit_sample_rate = v;
        }
        if let Some(v) = partial.shadow_auto_heal_enabled {
            self.config.shadow_auto_heal_enabled = v;
        }
        if let Some(v) = partial.shadow_heal_divergence_threshold {
            self.config.shadow_heal_divergence_threshold = v;
        }
        if let Some(v) = partial.shadow_heal_in_place_refresh {
            self.config.shadow_heal_in_place_refresh = v;
        }
        if let Some(v) = partial.enable_tool_result_cache {
            self.config.enable_tool_result_cache = v;
        }
        if let Some(v) = partial.enable_tool_suffix_synthesis_cache {
            self.config.enable_tool_suffix_synthesis_cache = v;
        }
        if let Some(v) = partial.enable_agent_context_compaction {
            self.config.enable_agent_context_compaction = v;
        }
        if let Some(v) = partial.agent_compaction_keep_recent_messages {
            self.config.agent_compaction_keep_recent_messages = v;
        }
        if let Some(v) = partial.agent_compaction_tool_max_chars {
            self.config.agent_compaction_tool_max_chars = v;
        }
        if let Some(v) = partial.agent_compaction_assistant_max_chars {
            self.config.agent_compaction_assistant_max_chars = v;
        }

        self.config.clamp_invariants();
        self.crc.alpha = self.config.alpha;
        self.crc.lambda_max = self.config.lambda_max;
        self.crc.surg_ratio = self.config.surg_ratio;
        self.crc.step_size = self.config.crc_step_size;
        self.decoder.update_config(DecoderConfig {
            mode: self.config.decoder_mode,
            local_slm_base_url: self.config.local_decoder_base_url.clone(),
            local_slm_model: self.config.local_decoder_model.clone(),
        });

        self.config.clone()
    }

    fn oracle_runtime_config(&self) -> OracleRuntimeConfig {
        OracleRuntimeConfig {
            provider: self.config.oracle_provider,
            openai_base_url: self.config.openai_base_url.clone(),
            openai_model: self.config.openai_model.clone(),
        }
    }

    fn next_audit_sample(&self, override_sample: Option<f64>) -> f64 {
        if let Some(v) = override_sample {
            return v;
        }
        let next = self
            .rng_counter
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_add(1);
        let mut rng = crate::core::fhrr::Mulberry32::new(
            (current_epoch_ms() as u32).wrapping_add(next as u32),
        );
        rng.next_f64()
    }

    /// Return a cloned handle to the dense semantic embedder port.
    pub fn embedder(&self) -> Arc<dyn DenseEmbedderPort> {
        Arc::clone(&self.embedder)
    }

    fn embedder_runtime_config(&self) -> EmbedderRuntimeConfig {
        EmbedderRuntimeConfig {
            embedding_base_url: self.config.embedding_base_url.clone(),
            embedding_model: self.config.embedding_model.clone(),
        }
    }

    /// Phase 1 (Read-Only): Run Security Guard, Hybrid Dense + FHRR holographic encoding,
    /// TTT resonance, Ring-LSH/HNSW lookup, Cellular Sheaf obstruction, and CRC routing under
    /// a shared read lock. Zero mutable engine state is touched and zero network I/O is awaited.
    pub(crate) fn prepare_query_read_only(
        &self,
        query_text: &str,
        opts: ProcessQueryOptions,
    ) -> PreparedQueryPlan {
        self.prepare_query_read_only_with_dense(query_text, opts, None)
    }

    pub(crate) fn prepare_query_read_only_with_dense(
        &self,
        query_text: &str,
        opts: ProcessQueryOptions,
        precomputed_dense: Option<&[f32]>,
    ) -> PreparedQueryPlan {
        let t0 = Instant::now();
        let namespace = opts
            .scope
            .namespace_key(self.config.strict_tenant_isolation);
        let oracle_cfg = self.oracle_runtime_config();
        let full_prompt_tokens_est = estimate_tokens(query_text) + 90;

        // Stage 0: Security, PII/Credential & Agent Tool-Loop Pre-Lookup Bypass
        let mut guard_reason =
            SecurityGuard::inspect_request(query_text, &opts.scope, &self.config);
        if guard_reason.is_bypassed() {
            return PreparedQueryPlan::GuardBypass(Box::new(PreparedBypassPlan {
                t0,
                query_text: query_text.to_string(),
                namespace,
                guard_reason,
                full_prompt_tokens_est,
                lambda_max: self.config.lambda_max,
                lambda_t: self.crc.lambda_t,
                lambda_surg: self.crc.lambda_surg(),
                cold_start_locked: self.crc.is_cold_start_locked(),
                oracle_cfg,
                oracle: Arc::clone(&self.oracle),
                reference_qa: Arc::clone(&self.reference_qa),
                upstream_context: opts.upstream_context,
            }));
        }

        // Stage 1: Hybrid Lightweight Dense Semantic + FHRR Holographic Encoding
        let distiller_opt = self
            .config
            .enable_zero_shot_distillation
            .then_some(&self.distiller);
        let (mut graph, semantics) = self.parser.decompose_with_hybrid(
            query_text,
            distiller_opt,
            Some(self.embedder.as_ref()),
            precomputed_dense,
            self.config.encoding_mode,
        );
        if let Some(ctx_summary) = opts
            .scope
            .multi_turn_context
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let ctx_hash = crate::core::fhrr::fnv1a32(ctx_summary);
            graph.global_clauses.push(Clause {
                role: "conversation_context".to_string(),
                value: format!("ctx_{ctx_hash:08x}"),
                polarity: 0,
                weight: 2.2,
                numeric_value: None,
                comparator: None,
            });
        }
        let global_encoded = self.encoder.encode_clauses(&graph.global_clauses);

        // Stage 2: Domain-Sharded TTT Resonance & Epistemic Surprise
        let mut sections = BTreeMap::new();
        let mut node_keys = BTreeMap::new();
        let mut node_phases = BTreeMap::new();
        let mut node_bivectors = BTreeMap::new();
        let mut node_surprises = BTreeMap::new();
        let mut node_holo_sims = BTreeMap::new();
        let mut node_matched_skeletons = BTreeMap::new();

        let ttt_ns = self.ttt_namespace(&namespace).to_string();
        let mut s_pre_total = 0.0_f64;
        for node in &graph.nodes {
            let enc = self.encoder.encode_clauses(&node.clauses);
            let ttt_res =
                self.ttt_mem
                    .forward_with_surprise_readonly(graph.domain, &ttt_ns, &enc.key, 0.25);
            let skel_match = self.decoder.match_skeleton(
                &namespace,
                self.config.strict_tenant_isolation,
                graph.domain,
                &enc.phase,
                &enc.bivector,
                &ttt_res.v_hat,
                &semantics,
            );
            node_keys.insert(node.id, enc.key);
            node_phases.insert(node.id, enc.phase);
            node_bivectors.insert(node.id, enc.bivector);
            sections.insert(node.id, ttt_res.v_hat);
            node_surprises.insert(node.id, ttt_res.surprise);
            s_pre_total += ttt_res.surprise;
            node_holo_sims.insert(node.id, skel_match.holo_sim);
            node_matched_skeletons.insert(node.id, skel_match.entry.map(|e| e.skeleton));
        }

        let global_ttt = self.ttt_mem.forward_with_surprise_readonly(
            graph.domain,
            &ttt_ns,
            &global_encoded.key,
            0.25,
        );
        let global_match = self.decoder.match_skeleton(
            &namespace,
            self.config.strict_tenant_isolation,
            graph.domain,
            &global_encoded.phase,
            &global_encoded.bivector,
            &global_ttt.v_hat,
            &semantics,
        );

        let node_count = graph.nodes.len().max(1) as f64;
        let s_pre_raw = 0.55 * (s_pre_total / node_count) + 0.45 * global_ttt.surprise;
        let holo_novelty_penalty = match &global_match.entry {
            Some(_) => (1.0 - global_match.holo_sim).max(0.0) * 1.4,
            None => 1.65,
        };
        let s_pre_effective = s_pre_raw + holo_novelty_penalty;

        // Stage 3: Cellular Sheaf Gluing & Cohomology Obstruction Scan
        let obstruction =
            self.sheaf
                .compute_obstruction(&sections, &graph.edges, self.config.edge_thresh);
        let e_sheaf_before = obstruction.total_energy;

        // Stage 4: Conformal Risk Control Three-Tier Routing
        let risk_score = self.config.w1 * s_pre_effective + self.config.w2 * e_sheaf_before;
        let lam_at_decision = self.crc.lambda_t;
        let lam_surg_at_decision = self.crc.lambda_surg();
        let cold_start_locked = self.crc.is_cold_start_locked();

        let has_any_local_coverage = node_matched_skeletons.values().any(|s| s.is_some());
        let mut route = self.crc.decide_route(
            risk_score,
            !obstruction.gap_edges.is_empty() && has_any_local_coverage,
        );
        if route == RouteTier::LocalDirect && global_match.entry.is_none() {
            route = if !obstruction.gap_edges.is_empty()
                && has_any_local_coverage
                && risk_score <= lam_surg_at_decision
            {
                RouteTier::SurgicalPatch
            } else {
                RouteTier::FullOracle
            };
        }
        let mut multi_numeric_bypassed = false;
        if matches!(route, RouteTier::LocalDirect | RouteTier::SurgicalPatch)
            && self.config.decoder_mode == DecoderMode::Skeleton
        {
            let candidate_skel = global_match
                .entry
                .as_ref()
                .map(|e| &e.skeleton)
                .or_else(|| node_matched_skeletons.get(&0).and_then(|s| s.as_ref()));
            if let Some(skel) = candidate_skel {
                if self
                    .decoder
                    .has_multi_numeric_rewrite_risk(skel, &semantics)
                {
                    route = RouteTier::FullOracle;
                    guard_reason = BypassReason::MultiNumericGuard;
                    multi_numeric_bypassed = true;
                }
            }
        }

        let rng_val = self.next_audit_sample(opts.audit_rng_sample);
        let should_audit = opts.force_audit || rng_val < self.config.audit_prob;
        let conclusion_code = global_match
            .entry
            .as_ref()
            .map(|e| e.skeleton.conclusion_code.clone())
            .unwrap_or_else(|| "PENDING".into());

        let decoder_cfg = self.decoder.config().clone();
        let route_plan = match route {
            RouteTier::LocalDirect => {
                let primary_skel = global_match.entry.as_ref().map(|e| &e.skeleton);
                let draft =
                    self.decoder
                        .render_deterministic(&graph, &semantics, primary_skel, None, None);
                PreparedRouteKind::LocalDirect {
                    initial_decoded: draft,
                    has_primary_skeleton: primary_skel.is_some(),
                }
            }
            RouteTier::SurgicalPatch => {
                let (patch_query, gap_node_ids) = self
                    .parser
                    .compile_gap_subquery(&graph, &obstruction.gap_edges);
                let fallback_skel = global_match
                    .entry
                    .as_ref()
                    .map(|e| e.skeleton.clone())
                    .or_else(|| node_matched_skeletons.get(&0).and_then(|s| s.clone()))
                    .map(Box::new);
                PreparedRouteKind::SurgicalPatch {
                    patch_query,
                    gap_node_ids,
                    sections,
                    fallback_skel,
                }
            }
            RouteTier::FullOracle => {
                let primary_skel = global_match.entry.as_ref().map(|e| &e.skeleton);
                let local_draft =
                    self.decoder
                        .render_deterministic(&graph, &semantics, primary_skel, None, None);
                PreparedRouteKind::FullOracle {
                    local_draft,
                    has_primary_skeleton: primary_skel.is_some(),
                }
            }
        };

        PreparedQueryPlan::Routed(Box::new(PreparedRoutedPlan {
            t0,
            query_text: query_text.to_string(),
            namespace,
            guard_reason,
            multi_numeric_bypassed,
            full_prompt_tokens_est,
            sync_background: opts.sync_background,
            should_audit,
            config_snapshot: self.config.clone(),
            oracle_cfg,
            decoder_cfg,
            oracle: Arc::clone(&self.oracle),
            slm: Arc::clone(&self.slm),
            reference_qa: Arc::clone(&self.reference_qa),
            upstream_context: opts.upstream_context,
            graph,
            semantics,
            global_key: global_encoded.key,
            global_phase: global_encoded.phase,
            global_bivector: global_encoded.bivector,
            node_keys,
            node_phases,
            node_bivectors,
            node_surprises,
            node_holo_sims,
            node_matched_skeletons,
            obstruction,
            s_pre_effective,
            e_sheaf_before,
            risk_score,
            lam_at_decision,
            lam_surg_at_decision,
            cold_start_locked,
            conclusion_code,
            route_plan,
        }))
    }

    /// Read-only helper for Path B: pin oracle patch stalks, diffuse cellular sheaf, and render
    /// deterministic response without requiring an exclusive write lock.
    pub(crate) fn apply_surgical_diffusion_read_only(
        &self,
        graph: &QueryGraph,
        semantics: &ParsedSemantics,
        sections: &BTreeMap<usize, Vec<f32>>,
        gap_node_ids: &[usize],
        fallback_skel: Option<&ReasoningSkeleton>,
        patch_res: &OracleResult,
    ) -> SurgicalDiffusionBundle {
        let mut pinned_patches = BTreeMap::new();
        for &node_id in gap_node_ids {
            if let Some(node) = graph.nodes.iter().find(|n| n.id == node_id) {
                pinned_patches.insert(
                    node_id,
                    self.parser.encode_target_stalk(
                        &patch_res.conclusion_code,
                        &node.canonical_key,
                        semantics,
                    ),
                );
            }
        }
        let diffusion =
            self.sheaf
                .boundary_pinned_diffusion(sections, &graph.edges, &pinned_patches, 10, 0.2);
        let decoded = self.decoder.render_deterministic(
            graph,
            semantics,
            fallback_skel,
            Some(&patch_res.text),
            Some(&patch_res.slots),
        );
        SurgicalDiffusionBundle {
            pinned_patches,
            repaired_sections: diffusion.repaired_sections,
            final_energy: diffusion.final_energy,
            energy_curve: diffusion.energy_curve,
            decoded,
        }
    }

    /// Phase 3 (Brief Write Lock): Commit query metrics, recent traces, and writebacks after
    /// all external Oracle / SLM I/O has completed completely lock-free.
    pub(crate) fn commit_executed_query(
        &mut self,
        outcome: ExecutedQueryOutcome,
    ) -> (QueryTrace, Option<DeferredEvolutionJob>) {
        match outcome {
            ExecutedQueryOutcome::GuardBypass(done) => {
                self.guard_bypass_count += 1;
                if done.guard_reason == BypassReason::PiiCredential {
                    self.pii_blocked_count += 1;
                }
                self.path_c_count += 1;
                let latency_ms = round_n(done.t0.elapsed().as_secs_f64() * 1000.0, 2);
                self.total_queries += 1;
                self.total_latency_ms += latency_ms;
                self.total_prompt_tokens_est += done.full_prompt_tokens_est;
                self.total_oracle_tokens_used += done.oracle_res.tokens_used;
                self.record_intel(1.0);

                let now_ms = current_epoch_ms();
                let steps = vec![
                    format!(
                        "Security/Agent guard bypass (reason={}, namespace={})",
                        done.guard_reason.as_str(),
                        done.namespace
                    ),
                    "Skipped manifold retrieval and TTT/skeleton write-back (no-store)".into(),
                ];
                let trace = QueryTrace {
                    trace_id: format!("tr_{now_ms}_{}", self.total_queries),
                    timestamp: now_ms,
                    query_text: done.query_text,
                    domain: DomainShardId::General,
                    route: RouteTier::FullOracle,
                    latency_ms,
                    risk_score: round_n(done.lambda_max, 5),
                    surprise_pre: round_n(done.lambda_max, 5),
                    sheaf_energy_before: 0.0,
                    sheaf_energy_after: 0.0,
                    lambda_at_decision: round_n(done.lambda_t, 5),
                    lambda_surg_at_decision: round_n(done.lambda_surg, 5),
                    cold_start_locked: done.cold_start_locked,
                    tokens_prompt_est: done.full_prompt_tokens_est,
                    tokens_oracle_used: done.oracle_res.tokens_used,
                    tokens_saved_est: 0,
                    clauses: Vec::new(),
                    phase_preview: Vec::new(),
                    nodes: Vec::new(),
                    edge_obstructions: Vec::new(),
                    diffusion_curve: vec![DiffusionStepLog {
                        step: 0,
                        total_energy: 0.0,
                    }],
                    patch_query: None,
                    patch_response: None,
                    dual_track_slots: done.oracle_res.slots,
                    reasoning_steps: steps,
                    response_text: done.oracle_res.text,
                    shadow_audited: false,
                    audit_divergence: None,
                    equivalent_intel: Some(1.0),
                    namespace: done.namespace,
                    guard_reason: done.guard_reason,
                    writeback_skipped: true,
                    tool_calls: done.oracle_res.tool_calls,
                };
                if self.recent_traces.len() >= 60 {
                    self.recent_traces.pop_back();
                }
                self.recent_traces.push_front(trace.clone());
                (trace, None)
            }
            ExecutedQueryOutcome::Routed(done) => {
                let ttt_ns = self.ttt_namespace(&done.namespace).to_string();
                self.ttt_mem
                    .record_surprise_ema(done.graph.domain, &ttt_ns, done.s_pre_effective);
                if done.multi_numeric_bypassed {
                    self.guard_bypass_count += 1;
                }
                match done.route {
                    RouteTier::LocalDirect => self.path_a_count += 1,
                    RouteTier::SurgicalPatch => self.path_b_count += 1,
                    RouteTier::FullOracle => self.path_c_count += 1,
                }
                if done.record_full_oracle_intel {
                    self.record_intel(1.0);
                }
                if done.response_pii_blocked {
                    self.pii_blocked_count += 1;
                    self.guard_bypass_count += 1;
                }

                let mut deferred_job = None;
                match done.writeback_action {
                    CommittedWritebackAction::None => {}
                    CommittedWritebackAction::SyncAudit {
                        loss_val,
                        oracle_res,
                    } => {
                        self.apply_audit_outcome(
                            &done.namespace,
                            &done.graph,
                            &done.semantics,
                            &done.global_key,
                            &done.global_phase,
                            &done.global_bivector,
                            done.risk_score,
                            loss_val,
                            &oracle_res,
                        );
                    }
                    CommittedWritebackAction::SyncSurgical {
                        pinned_patches,
                        repaired_sections,
                        patch_res,
                        audit_loss,
                    } => {
                        self.apply_surgical_writeback(
                            &done.namespace,
                            &done.graph,
                            &done.semantics,
                            &done.global_key,
                            &done.global_phase,
                            &done.global_bivector,
                            &done.node_keys,
                            &pinned_patches,
                            &repaired_sections,
                            &patch_res,
                            done.risk_score,
                            audit_loss,
                        );
                    }
                    CommittedWritebackAction::SyncOracle {
                        oracle_res,
                        counterfactual_loss,
                    } => {
                        self.apply_oracle_writeback(
                            &done.namespace,
                            &done.graph,
                            &done.semantics,
                            &done.global_key,
                            &done.global_phase,
                            &done.global_bivector,
                            &done.node_keys,
                            &done.node_phases,
                            &done.node_bivectors,
                            &oracle_res,
                            done.risk_score,
                            counterfactual_loss,
                        );
                    }
                    CommittedWritebackAction::Defer(job) => {
                        deferred_job = Some(*job);
                    }
                }

                let latency_ms = round_n(done.t0.elapsed().as_secs_f64() * 1000.0, 2);
                self.total_queries += 1;
                self.total_latency_ms += latency_ms;
                self.total_prompt_tokens_est += done.full_prompt_tokens_est;
                self.total_oracle_tokens_used += done.tokens_oracle_used;

                let tokens_saved_est = done
                    .full_prompt_tokens_est
                    .saturating_sub(done.tokens_oracle_used);
                let gap_node_set: BTreeSet<usize> =
                    done.obstruction.gap_node_ids.iter().copied().collect();
                let now_ms = current_epoch_ms();

                let trace = QueryTrace {
                    trace_id: format!("tr_{now_ms}_{}", self.total_queries),
                    timestamp: now_ms,
                    query_text: done.query_text,
                    domain: done.graph.domain,
                    route: done.route,
                    latency_ms,
                    risk_score: round_n(done.risk_score, 5),
                    surprise_pre: round_n(done.s_pre_effective, 5),
                    sheaf_energy_before: round_n(done.e_sheaf_before, 5),
                    sheaf_energy_after: round_n(done.e_sheaf_after, 5),
                    lambda_at_decision: round_n(done.lam_at_decision, 5),
                    lambda_surg_at_decision: round_n(done.lam_surg_at_decision, 5),
                    cold_start_locked: done.cold_start_locked,
                    tokens_prompt_est: done.full_prompt_tokens_est,
                    tokens_oracle_used: done.tokens_oracle_used,
                    tokens_saved_est,
                    clauses: done.graph.global_clauses,
                    phase_preview: done
                        .global_phase
                        .iter()
                        .take(48)
                        .map(|&v| round_n(f64::from(v), 4))
                        .collect(),
                    nodes: done
                        .graph
                        .nodes
                        .iter()
                        .map(|n| NodeTraceSummary {
                            id: n.id,
                            label: n.label.clone(),
                            surprise: round_n(*done.node_surprises.get(&n.id).unwrap_or(&0.0), 4),
                            holo_sim: round_n(*done.node_holo_sims.get(&n.id).unwrap_or(&0.0), 4),
                            conclusion_code: done
                                .node_matched_skeletons
                                .get(&n.id)
                                .and_then(|s| s.as_ref())
                                .map(|s| s.conclusion_code.clone())
                                .unwrap_or_else(|| done.conclusion_code.clone()),
                            is_gap_node: gap_node_set.contains(&n.id),
                        })
                        .collect(),
                    edge_obstructions: done
                        .obstruction
                        .edge_details
                        .into_iter()
                        .map(|mut e| {
                            e.energy = round_n(e.energy, 5);
                            e
                        })
                        .collect(),
                    diffusion_curve: done
                        .diffusion_curve
                        .into_iter()
                        .map(|d| DiffusionStepLog {
                            step: d.step,
                            total_energy: round_n(d.total_energy, 5),
                        })
                        .collect(),
                    patch_query: done.patch_query,
                    patch_response: done.patch_response,
                    dual_track_slots: done.dual_track_slots,
                    reasoning_steps: done.reasoning_steps,
                    response_text: done.response_text,
                    shadow_audited: done.shadow_audited,
                    audit_divergence: done.audit_divergence,
                    equivalent_intel: done.equivalent_intel,
                    namespace: done.namespace,
                    guard_reason: done.guard_reason,
                    writeback_skipped: done.writeback_skipped,
                    tool_calls: done.tool_calls,
                };

                if self.recent_traces.len() >= 60 {
                    self.recent_traces.pop_back();
                }
                self.recent_traces.push_front(trace.clone());
                (trace, deferred_job)
            }
        }
    }

    /// Execute a query end-to-end on a standalone `&mut EdkvmEngine` (benchmarks/unit tests),
    /// reusing the exact same 3-phase read -> async I/O -> commit pipeline.
    pub async fn process_query(
        &mut self,
        query_text: &str,
        opts: ProcessQueryOptions,
    ) -> EdkvmResult<(QueryTrace, Option<DeferredEvolutionJob>)> {
        let plan = self.prepare_query_read_only(query_text, opts);
        let outcome = match plan {
            PreparedQueryPlan::GuardBypass(bp) => execute_guard_bypass_io(*bp, None).await?,
            PreparedQueryPlan::Routed(routed) => match routed.route_plan {
                PreparedRouteKind::SurgicalPatch { .. } => {
                    let (routed_mid, patch_res) = execute_surgical_oracle_io(*routed, None).await?;
                    let bundle = match &routed_mid.route_plan {
                        PreparedRouteKind::SurgicalPatch {
                            gap_node_ids,
                            sections,
                            fallback_skel,
                            ..
                        } => self.apply_surgical_diffusion_read_only(
                            &routed_mid.graph,
                            &routed_mid.semantics,
                            sections,
                            gap_node_ids,
                            fallback_skel.as_deref(),
                            &patch_res,
                        ),
                        _ => unreachable!(),
                    };
                    finalize_surgical_io(routed_mid, patch_res, bundle, None).await?
                }
                _ => execute_non_surgical_routed_io(*routed, None).await?,
            },
        };
        Ok(self.commit_executed_query(outcome))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_audit_outcome(
        &mut self,
        namespace: &str,
        graph: &QueryGraph,
        semantics: &ParsedSemantics,
        global_key: &[f32],
        global_phase: &[f32],
        global_bivector: &[f32],
        risk_score: f64,
        loss_val: f64,
        oracle_res: &OracleResult,
    ) {
        self.shadow_audit_count += 1;
        self.record_intel(1.0 - loss_val);
        self.crc.online_update(risk_score, loss_val, None);
        self.append_wal(WalOp::CrcSample {
            risk_score,
            loss: loss_val,
        });

        if loss_val > self.config.alpha {
            if SecurityGuard::inspect_response(&oracle_res.text, &self.config).is_bypassed() {
                self.pii_blocked_count += 1;
                self.guard_bypass_count += 1;
                return;
            }
            let v_target = self.parser.encode_target_stalk(
                &oracle_res.conclusion_code,
                &graph.intent_signature,
                semantics,
            );
            let ttt_ns = self.ttt_namespace(namespace).to_string();
            self.ttt_mem.ttt_online_update_for_namespace(
                graph.domain,
                &ttt_ns,
                global_key,
                &v_target,
                TttUpdateOptions::default(),
            );
            self.store_oracle_skeleton(
                namespace,
                graph,
                semantics,
                global_phase,
                global_bivector,
                &v_target,
                oracle_res,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_surgical_writeback(
        &mut self,
        namespace: &str,
        graph: &QueryGraph,
        semantics: &ParsedSemantics,
        global_key: &[f32],
        global_phase: &[f32],
        global_bivector: &[f32],
        node_keys: &BTreeMap<usize, Vec<f32>>,
        pinned_patches: &BTreeMap<usize, Vec<f32>>,
        repaired_sections: &BTreeMap<usize, Vec<f32>>,
        patch_res: &OracleResult,
        risk_score: f64,
        audit_loss: Option<f64>,
    ) {
        let ttt_ns = self.ttt_namespace(namespace).to_string();
        for (node_id, patch_vec) in pinned_patches {
            if let Some(nk) = node_keys.get(node_id) {
                self.ttt_mem.ttt_online_update_for_namespace(
                    graph.domain,
                    &ttt_ns,
                    nk,
                    patch_vec,
                    TttUpdateOptions::default(),
                );
            }
        }
        let v_global = self.parser.encode_target_stalk(
            &patch_res.conclusion_code,
            &graph.intent_signature,
            semantics,
        );
        self.ttt_mem.ttt_online_update_for_namespace(
            graph.domain,
            &ttt_ns,
            global_key,
            &v_global,
            TttUpdateOptions::default(),
        );
        self.sheaf
            .fine_tune_restriction_maps(repaired_sections, &graph.edges, 0.04);
        self.store_oracle_skeleton(
            namespace,
            graph,
            semantics,
            global_phase,
            global_bivector,
            &v_global,
            patch_res,
        );

        if let Some(loss_val) = audit_loss {
            self.shadow_audit_count += 1;
            self.record_intel(1.0 - loss_val);
            self.crc.online_update(risk_score, loss_val, None);
            self.append_wal(WalOp::CrcSample {
                risk_score,
                loss: loss_val,
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_oracle_writeback(
        &mut self,
        namespace: &str,
        graph: &QueryGraph,
        semantics: &ParsedSemantics,
        global_key: &[f32],
        global_phase: &[f32],
        global_bivector: &[f32],
        node_keys: &BTreeMap<usize, Vec<f32>>,
        node_phases: &BTreeMap<usize, Vec<f32>>,
        node_bivectors: &BTreeMap<usize, Vec<f32>>,
        oracle_res: &OracleResult,
        risk_score: f64,
        counterfactual_loss: f64,
    ) {
        let ttt_ns = self.ttt_namespace(namespace).to_string();
        let mut oracle_sections = BTreeMap::new();
        for node in &graph.nodes {
            let target_vec = self.parser.encode_target_stalk(
                &oracle_res.conclusion_code,
                &node.canonical_key,
                semantics,
            );
            oracle_sections.insert(node.id, target_vec.clone());
            if let Some(nk) = node_keys.get(&node.id) {
                self.ttt_mem.ttt_online_update_for_namespace(
                    graph.domain,
                    &ttt_ns,
                    nk,
                    &target_vec,
                    TttUpdateOptions::default(),
                );
            }
            if let Some(np) = node_phases.get(&node.id) {
                let nb = node_bivectors
                    .get(&node.id)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                let skel =
                    Self::build_skeleton(graph.domain, &node.canonical_key, semantics, oracle_res);
                let entry = self.decoder.upsert_skeleton(
                    namespace,
                    &node.canonical_key,
                    graph.domain,
                    np,
                    nb,
                    &target_vec,
                    skel,
                    semantics,
                );
                self.append_wal(WalOp::UpsertSkeleton {
                    entry: Box::new(entry),
                });
            }
        }

        let v_global = self.parser.encode_target_stalk(
            &oracle_res.conclusion_code,
            &graph.intent_signature,
            semantics,
        );
        self.ttt_mem.ttt_online_update_for_namespace(
            graph.domain,
            &ttt_ns,
            global_key,
            &v_global,
            TttUpdateOptions::default(),
        );
        self.sheaf
            .fine_tune_restriction_maps(&oracle_sections, &graph.edges, 0.05);
        self.store_oracle_skeleton(
            namespace,
            graph,
            semantics,
            global_phase,
            global_bivector,
            &v_global,
            oracle_res,
        );

        // Online Oracle Prototype Distillation for unseen `General` domains:
        if self.config.enable_zero_shot_distillation
            && graph.domain == DomainShardId::General
            && !semantics.is_tech_qa
        {
            let frame = extract_neuro_symbolic_frame_hybrid(
                &graph.query_text,
                self.config.fhrr_dim,
                None,
                Some(self.embedder.as_ref()),
            );
            self.distiller.distill_from_oracle_with_embedder(
                &graph.query_text,
                &oracle_res.text,
                &oracle_res.conclusion_code,
                &frame,
                self.config.encoding_mode,
                Some(self.embedder.as_ref()),
            );
            self.append_wal(WalOp::DistillSnapshot {
                distiller: self.distiller.serialize(),
            });
            let (d_graph, d_sem) = self.parser.decompose_with_hybrid(
                &graph.query_text,
                Some(&self.distiller),
                Some(self.embedder.as_ref()),
                Some(&frame.semantic_embedding),
                self.config.encoding_mode,
            );
            if d_sem.distilled_proto_id.is_some() {
                let d_global_enc = self.encoder.encode_clauses(&d_graph.global_clauses);
                let distill_opts = TttUpdateOptions {
                    inner_steps: 5,
                    ..Default::default()
                };
                let mut d_sections = BTreeMap::new();
                for node in &d_graph.nodes {
                    let n_enc = self.encoder.encode_clauses(&node.clauses);
                    let n_target = self.parser.encode_target_stalk(
                        &oracle_res.conclusion_code,
                        &node.canonical_key,
                        &d_sem,
                    );
                    d_sections.insert(node.id, n_target.clone());
                    self.ttt_mem.ttt_online_update_for_namespace(
                        d_graph.domain,
                        &ttt_ns,
                        &n_enc.key,
                        &n_target,
                        distill_opts,
                    );
                    let skel = Self::build_skeleton(
                        d_graph.domain,
                        &node.canonical_key,
                        &d_sem,
                        oracle_res,
                    );
                    let entry = self.decoder.upsert_skeleton(
                        namespace,
                        &node.canonical_key,
                        d_graph.domain,
                        &n_enc.phase,
                        &n_enc.bivector,
                        &n_target,
                        skel,
                        &d_sem,
                    );
                    self.append_wal(WalOp::UpsertSkeleton {
                        entry: Box::new(entry),
                    });
                }
                let d_v_global = self.parser.encode_target_stalk(
                    &oracle_res.conclusion_code,
                    &d_graph.intent_signature,
                    &d_sem,
                );
                self.ttt_mem.ttt_online_update_for_namespace(
                    d_graph.domain,
                    &ttt_ns,
                    &d_global_enc.key,
                    &d_v_global,
                    distill_opts,
                );
                if !d_graph.edges.is_empty() {
                    self.sheaf
                        .fine_tune_restriction_maps(&d_sections, &d_graph.edges, 0.05);
                }
                self.store_oracle_skeleton(
                    namespace,
                    &d_graph,
                    &d_sem,
                    &d_global_enc.phase,
                    &d_global_enc.bivector,
                    &d_v_global,
                    oracle_res,
                );
                let post_distill = self.ttt_mem.forward_with_surprise_for_namespace(
                    d_graph.domain,
                    &ttt_ns,
                    &d_global_enc.key,
                    0.25,
                );
                if self.crc.is_cold_start_locked()
                    || self.crc.calib_buffer.len() < self.crc.min_calib_n() * 2
                {
                    self.crc.online_update(post_distill.surprise, 0.0, None);
                    self.append_wal(WalOp::CrcSample {
                        risk_score: post_distill.surprise,
                        loss: 0.0,
                    });
                }
            }
        }

        if self.crc.is_cold_start_locked()
            || self.crc.calib_buffer.len() < self.crc.min_calib_n() * 2
        {
            self.crc
                .online_update(risk_score, counterfactual_loss, None);
            self.append_wal(WalOp::CrcSample {
                risk_score,
                loss: counterfactual_loss,
            });
        }
    }

    /// Directly ingest a verified `(question, answer)` pair into public FHRR + TTT + Dual-Track memory.
    pub fn ingest_verified_qa_pair(
        &mut self,
        question: &str,
        answer: &str,
        ttt_steps: usize,
        calibrate_with_loss: Option<f64>,
    ) -> QaIngestSummary {
        self.ingest_verified_qa_pair_in_scope(
            question,
            answer,
            ttt_steps,
            calibrate_with_loss,
            &RequestScope::default(),
        )
    }

    /// Directly ingest a verified `(question, answer)` pair scoped to a tenant/user namespace.
    pub fn ingest_verified_qa_pair_in_scope(
        &mut self,
        question: &str,
        answer: &str,
        ttt_steps: usize,
        calibrate_with_loss: Option<f64>,
        scope: &RequestScope,
    ) -> QaIngestSummary {
        let namespace = scope.namespace_key(self.config.strict_tenant_isolation);
        let ttt_ns = self.ttt_namespace(&namespace).to_string();
        let (graph, semantics) = self.parser.decompose(question);
        let global_encoded = self.encoder.encode_clauses(&graph.global_clauses);
        let conclusion_code = format!("QA_{}", semantics.entity.to_uppercase());
        let mut slots = BTreeMap::new();
        slots.insert("topic".into(), SlotValue::String(semantics.entity.clone()));
        slots.insert("source".into(), SlotValue::String("qa_seed".into()));

        let oracle_payload = OracleResult {
            text: answer.to_string(),
            conclusion_code: conclusion_code.clone(),
            slots,
            reasoning_steps: vec![
                format!(
                    "Verified knowledge section stored (domain={})",
                    graph.domain.as_str()
                ),
                format!("FHRR atomic signature: {}", semantics.entity),
            ],
            tokens_used: 0,
            provider_used: crate::domain::OracleProvider::Mock,
            tool_calls: None,
            finish_reason: Some("stop".to_string()),
            prompt_tokens: None,
            completion_tokens: None,
            upstream_cached_tokens: 0,
            upstream_ttft_ms: 0.0,
            upstream_total_ms: 0.0,
        };

        let opts = TttUpdateOptions {
            inner_steps: ttt_steps,
            ..Default::default()
        };
        let mut oracle_sections = BTreeMap::new();
        for node in &graph.nodes {
            let enc = self.encoder.encode_clauses(&node.clauses);
            let target_vec =
                self.parser
                    .encode_target_stalk(&conclusion_code, &node.canonical_key, &semantics);
            oracle_sections.insert(node.id, target_vec.clone());
            self.ttt_mem.ttt_online_update_for_namespace(
                graph.domain,
                &ttt_ns,
                &enc.key,
                &target_vec,
                opts,
            );
            let skel = Self::build_skeleton(
                graph.domain,
                &node.canonical_key,
                &semantics,
                &oracle_payload,
            );
            let entry = self.decoder.upsert_skeleton(
                &namespace,
                &node.canonical_key,
                graph.domain,
                &enc.phase,
                &enc.bivector,
                &target_vec,
                skel,
                &semantics,
            );
            self.append_wal(WalOp::UpsertSkeleton {
                entry: Box::new(entry),
            });
        }

        let v_global =
            self.parser
                .encode_target_stalk(&conclusion_code, &graph.intent_signature, &semantics);
        self.ttt_mem.ttt_online_update_for_namespace(
            graph.domain,
            &ttt_ns,
            &global_encoded.key,
            &v_global,
            opts,
        );
        if !graph.edges.is_empty() {
            self.sheaf
                .fine_tune_restriction_maps(&oracle_sections, &graph.edges, 0.05);
        }
        self.store_oracle_skeleton(
            &namespace,
            &graph,
            &semantics,
            &global_encoded.phase,
            &global_encoded.bivector,
            &v_global,
            &oracle_payload,
        );

        let post_check = self.ttt_mem.forward_with_surprise_for_namespace(
            graph.domain,
            &ttt_ns,
            &global_encoded.key,
            0.25,
        );
        if let Some(loss) = calibrate_with_loss {
            self.crc.online_update(post_check.surprise, loss, None);
            self.append_wal(WalOp::CrcSample {
                risk_score: post_check.surprise,
                loss,
            });
        }

        QaIngestSummary {
            domain: graph.domain,
            entity: semantics.entity,
            surprise_after: round_n(post_check.surprise, 5),
        }
    }

    fn build_skeleton(
        domain: DomainShardId,
        intent_key: &str,
        sem: &ParsedSemantics,
        oracle_res: &OracleResult,
    ) -> ReasoningSkeleton {
        let ts = current_epoch_ms();
        let mut slots = oracle_res.slots.clone();
        if let Some(val) = sem.numeric_value {
            slots
                .entry("liveNumericValue".into())
                .or_insert_with(|| serde_json::json!(val));
        }
        ReasoningSkeleton {
            skeleton_id: format!(
                "sk_{ts}_{}",
                crate::core::fhrr::fnv1a32(intent_key) % 100_000
            ),
            domain,
            intent_key: intent_key.to_string(),
            action: sem.action.clone(),
            entity: sem.entity.clone(),
            polarity: sem.action_polarity,
            conclusion_code: oracle_res.conclusion_code.clone(),
            slots,
            reasoning_steps: oracle_res.reasoning_steps.clone(),
            template_text: oracle_res.text.clone(),
            verified_by_oracle: true,
            confidence: 0.99,
            updated_at: ts,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn store_oracle_skeleton(
        &mut self,
        namespace: &str,
        graph: &QueryGraph,
        sem: &ParsedSemantics,
        phase: &[f32],
        bivector: &[f32],
        latent: &[f32],
        oracle_res: &OracleResult,
    ) {
        let skel = Self::build_skeleton(graph.domain, &graph.intent_signature, sem, oracle_res);
        let entry = self.decoder.upsert_skeleton(
            namespace,
            &graph.intent_signature,
            graph.domain,
            phase,
            bivector,
            latent,
            skel,
            sem,
        );
        self.append_wal(WalOp::UpsertSkeleton {
            entry: Box::new(entry),
        });
    }

    fn record_intel(&mut self, score: f64) {
        if self.rolling_intels.len() >= 200 {
            self.rolling_intels.pop_front();
        }
        self.rolling_intels.push_back(score.clamp(0.0, 1.0));
    }

    /// Snapshot live telemetry metrics for the gateway API and dashboard.
    pub fn metrics(&self) -> EdkvmMetrics {
        let n = self.total_queries.max(1) as f64;
        let rolling_avg = if self.rolling_intels.is_empty() {
            1.0
        } else {
            self.rolling_intels.iter().sum::<f64>() / self.rolling_intels.len() as f64
        };
        let token_savings_ratio = if self.total_prompt_tokens_est > 0 {
            (self
                .total_prompt_tokens_est
                .saturating_sub(self.total_oracle_tokens_used) as f64
                / self.total_prompt_tokens_est as f64)
                .max(0.0)
        } else {
            0.0
        };
        let counts = self.decoder.counts_by_domain();
        let persistence_path = PathBuf::from(&self.config.data_dir)
            .join("checkpoint.json")
            .to_string_lossy()
            .into_owned();

        let conc = self.concurrency.snapshot();

        EdkvmMetrics {
            total_queries: self.total_queries,
            path_a_count: self.path_a_count,
            path_b_count: self.path_b_count,
            path_c_count: self.path_c_count,
            local_direct_hit_rate: round_n(self.path_a_count as f64 / n, 4),
            surgical_patch_rate: round_n(self.path_b_count as f64 / n, 4),
            full_oracle_rate: round_n(self.path_c_count as f64 / n, 4),
            total_prompt_tokens_est: self.total_prompt_tokens_est,
            total_oracle_tokens_used: self.total_oracle_tokens_used,
            token_savings_ratio: round_n(token_savings_ratio, 4),
            rolling_measured_intelligence: round_n(rolling_avg, 4),
            shadow_audit_count: self.shadow_audit_count,
            avg_latency_ms: round_n(self.total_latency_ms / n, 2),
            crc: self.crc.status(),
            shards: self.ttt_mem.stats(&counts),
            persistence_path,
            last_checkpoint_at: self.last_checkpoint_at,
            oracle_provider: self.config.oracle_provider,
            decoder_mode: self.config.decoder_mode,
            guard_bypass_count: self.guard_bypass_count,
            pii_blocked_count: self.pii_blocked_count,
            active_namespaces: self.decoder.active_namespaces(),
            distilled_prototype_count: self.distiller.len(),
            tenant_lora_adapters: self.ttt_mem.total_tenant_lora_adapters(),
            ogp_protected_directions: self.ttt_mem.total_ogp_basis_vectors(),
            torus_index_entries: self.decoder.total_entries(),
            wal_appends: self.wal_appends,
            wal_bytes_written: self.wal_bytes_written,
            wal_compactions: self.wal_compactions,
            wal_replayed_records: self.wal_replayed_records,
            concurrent_in_flight: conc.concurrent_in_flight,
            peak_concurrent_in_flight: conc.peak_concurrent_in_flight,
            avg_lock_wait_us: conc.avg_lock_wait_us,
            avg_lock_hold_us: conc.avg_lock_hold_us,
            max_lock_hold_us: conc.max_lock_hold_us,
            rw_read_acquisitions: conc.rw_read_acquisitions,
            rw_write_acquisitions: conc.rw_write_acquisitions,
            io_time_unlocked_ms: conc.io_time_unlocked_ms,
            encoding_mode: self.config.encoding_mode,
            dense_embed_dim: self.embedder.dim(),
            online_aligned_terms: self.embedder.learned_term_count(),
        }
    }

    /// Return most recent query execution traces capped at `limit`.
    pub fn recent_traces(&self, limit: usize) -> Vec<QueryTrace> {
        self.recent_traces.iter().take(limit).cloned().collect()
    }

    /// Run live FHRR polarity orthogonality and analogical transfer diagnostics.
    pub fn run_algebra_diagnostics(&self, query_a: &str, query_b: &str) -> AnalogyDiagnostics {
        let (dec_a, _) = self.parser.decompose(query_a);
        let (dec_b, _) = self.parser.decompose(query_b);
        let enc_a = self.encoder.encode_clauses(&dec_a.global_clauses);
        let enc_b = self.encoder.encode_clauses(&dec_b.global_clauses);

        let fhrr_sim = FhrrEncoder::torus_similarity(&enc_a.phase, &enc_b.phase);

        let bag = |s: &str| -> BTreeMap<char, f64> {
            let mut m = BTreeMap::new();
            for ch in s
                .chars()
                .filter(|c| !c.is_whitespace())
                .flat_map(|c| c.to_lowercase())
            {
                *m.entry(ch).or_insert(0.0) += 1.0;
            }
            m
        };
        let ba = bag(query_a);
        let bb = bag(query_b);
        let mut dot = 0.0_f64;
        let mut na = 0.0_f64;
        let mut nb = 0.0_f64;
        for (k, &v) in &ba {
            na += v * v;
            dot += v * bb.get(k).copied().unwrap_or(0.0);
        }
        for &v in bb.values() {
            nb += v * v;
        }
        let naive_cos = if na > 0.0 && nb > 0.0 {
            dot / (na.sqrt() * nb.sqrt())
        } else {
            0.0
        };

        let zeros = vec![0.0_f32; self.encoder.dim];
        let neg_orth = FhrrEncoder::torus_similarity(&self.encoder.neg_phase, &zeros).abs();
        let role = self.encoder.get_role_phase("action");
        let op = self.encoder.get_token_phase("upgrade_transform");
        let basic = self.encoder.get_token_phase("basic_plan");
        let ent = self.encoder.get_token_phase("enterprise_plan");
        let h_a = FhrrEncoder::bind(&role, &basic);
        let h_b = FhrrEncoder::bind(&h_a, &op);
        let h_ap = FhrrEncoder::bind(&role, &ent);
        let h_bp_expected = FhrrEncoder::bind(&h_ap, &op);
        let h_bp_transferred = FhrrEncoder::analogical_transfer(&h_a, &h_b, &h_ap);
        let transfer_sim = FhrrEncoder::torus_similarity(&h_bp_transferred, &h_bp_expected);

        AnalogyDiagnostics {
            clauses_a: dec_a.global_clauses,
            clauses_b: dec_b.global_clauses,
            fhrr_torus_similarity: round_n(fhrr_sim, 4),
            naive_char_cosine_similarity: round_n(naive_cos, 4),
            negation_operator_self_orthogonality: round_n(neg_orth, 4),
            analogical_transfer_accuracy: round_n(transfer_sim, 4),
        }
    }

    /// Atomically persist engine state to disk via `CheckpointStore` and compact the incremental WAL.
    pub fn save_checkpoint(&mut self) -> EdkvmResult<CheckpointSaveSummary> {
        let saved_at = current_epoch_ms();
        let payload = FullCheckpointPayload {
            version: 1,
            saved_at,
            base_lsn: self.wal_lsn,
            embed_model_id: self.config.effective_embed_model_id(),
            vector_dim: self.config.embed_vector_dim,
            config: self.config.clone(),
            fhrr: self.encoder.serialize(),
            ttt: self.ttt_mem.serialize(),
            sheaf: self.sheaf.serialize(),
            crc: self.crc.serialize(),
            dual_track: self.decoder.serialize(),
            distiller: self.distiller.serialize(),
            telemetry: TelemetrySnapshot {
                total_queries: self.total_queries,
                path_a_count: self.path_a_count,
                path_b_count: self.path_b_count,
                path_c_count: self.path_c_count,
                total_prompt_tokens_est: self.total_prompt_tokens_est,
                total_oracle_tokens_used: self.total_oracle_tokens_used,
                rolling_intels: self.rolling_intels.iter().copied().collect(),
                shadow_audit_count: self.shadow_audit_count,
                total_latency_ms: self.total_latency_ms,
                guard_bypass_count: self.guard_bypass_count,
                pii_blocked_count: self.pii_blocked_count,
            },
        };
        let value = serde_json::to_value(payload).map_err(|err| {
            crate::domain::EdkvmError::PersistenceFailure(format!(
                "failed to encode checkpoint: {err}"
            ))
        })?;
        let saved_path = self
            .store
            .save_json(&self.config.data_dir, "checkpoint.json", &value)?;
        if self.config.enable_wal {
            let _ = self.store.truncate_wal(&self.config.data_dir, WAL_FILENAME);
            self.wal_compactions += 1;
        }
        self.last_checkpoint_at = Some(saved_at);
        Ok(CheckpointSaveSummary {
            saved_path,
            saved_at,
        })
    }

    /// Reload persisted manifold checkpoint if present, then deterministically replay any newer
    /// WAL incremental records (`lsn > base_lsn`) with checksum verification.
    pub fn load_checkpoint(&mut self) -> EdkvmResult<bool> {
        let mut loaded_base = false;
        let mut base_lsn = 0_u64;
        let active_embed_id = self.config.effective_embed_model_id();
        let active_dim = self.config.embed_vector_dim;

        if let Some(raw) = self
            .store
            .load_json(&self.config.data_dir, "checkpoint.json")?
        {
            let payload: FullCheckpointPayload = serde_json::from_value(raw).map_err(|err| {
                crate::domain::EdkvmError::PersistenceFailure(format!(
                    "corrupted checkpoint structure: {err}"
                ))
            })?;
            let embed_compatible = (payload.embed_model_id.is_empty()
                || payload.embed_model_id == active_embed_id)
                && (payload.vector_dim == 0 || active_dim == 0 || payload.vector_dim == active_dim);
            if payload.version == 1 && embed_compatible {
                base_lsn = payload.base_lsn;
                self.wal_lsn = base_lsn;
                self.encoder = FhrrEncoder::deserialize(payload.fhrr);
                self.ttt_mem = DomainShardedTttMemory::deserialize(payload.ttt);
                self.sheaf = CellularSheafEngine::deserialize(payload.sheaf);
                self.crc = ConformalRiskController::deserialize(payload.crc);
                self.decoder = LocalDualTrackDecoder::deserialize(
                    payload.dual_track,
                    DecoderConfig {
                        mode: self.config.decoder_mode,
                        local_slm_base_url: self.config.local_decoder_base_url.clone(),
                        local_slm_model: self.config.local_decoder_model.clone(),
                    },
                );
                self.distiller =
                    OnlinePrototypeDistiller::deserialize(payload.distiller, self.config.fhrr_dim);
                self.total_queries = payload.telemetry.total_queries;
                self.path_a_count = payload.telemetry.path_a_count;
                self.path_b_count = payload.telemetry.path_b_count;
                self.path_c_count = payload.telemetry.path_c_count;
                self.total_prompt_tokens_est = payload.telemetry.total_prompt_tokens_est;
                self.total_oracle_tokens_used = payload.telemetry.total_oracle_tokens_used;
                self.rolling_intels = payload.telemetry.rolling_intels.into_iter().collect();
                self.shadow_audit_count = payload.telemetry.shadow_audit_count;
                self.guard_bypass_count = payload.telemetry.guard_bypass_count;
                self.pii_blocked_count = payload.telemetry.pii_blocked_count;
                self.total_latency_ms = payload.telemetry.total_latency_ms;
                self.last_checkpoint_at = Some(payload.saved_at);
                loaded_base = true;
            }
        }

        let (wal_lines, mut skipped) = self
            .store
            .read_wal_lines(&self.config.data_dir, WAL_FILENAME)?;
        let mut replayed = 0usize;
        for raw_rec in wal_lines {
            let Ok(rec) = serde_json::from_value::<WalRecord>(raw_rec) else {
                skipped += 1;
                continue;
            };
            if !rec.is_checksum_valid() {
                skipped += 1;
                continue;
            }
            if !rec.embed_model_id.is_empty() && rec.embed_model_id != active_embed_id {
                skipped += 1;
                continue;
            }
            if rec.vector_dim > 0 && active_dim > 0 && rec.vector_dim != active_dim {
                skipped += 1;
                continue;
            }
            if rec.lsn <= base_lsn {
                continue;
            }
            match rec.payload {
                WalOp::UpsertSkeleton { entry } => {
                    self.decoder.upsert_entry(*entry);
                }
                WalOp::DistillSnapshot { distiller } => {
                    self.distiller =
                        OnlinePrototypeDistiller::deserialize(distiller, self.config.fhrr_dim);
                }
                WalOp::CrcSample { risk_score, loss } => {
                    self.crc.online_update(risk_score, loss, None);
                }
                WalOp::Reset => {
                    self.decoder.clear();
                    self.distiller.clear();
                }
            }
            self.wal_lsn = self.wal_lsn.max(rec.lsn);
            replayed += 1;
        }
        self.wal_replayed_records = replayed;
        self.wal_skipped_corrupted = skipped;

        Ok(loaded_base || replayed > 0)
    }
}

pub(crate) enum PreparedQueryPlan {
    GuardBypass(Box<PreparedBypassPlan>),
    Routed(Box<PreparedRoutedPlan>),
}

pub(crate) struct PreparedBypassPlan {
    t0: Instant,
    query_text: String,
    namespace: String,
    guard_reason: BypassReason,
    full_prompt_tokens_est: usize,
    lambda_max: f64,
    lambda_t: f64,
    lambda_surg: f64,
    cold_start_locked: bool,
    oracle_cfg: OracleRuntimeConfig,
    oracle: Arc<dyn OraclePort>,
    reference_qa: Arc<BTreeMap<String, String>>,
    upstream_context: Option<UpstreamChatContext>,
}

pub(crate) struct PreparedRoutedPlan {
    t0: Instant,
    query_text: String,
    namespace: String,
    guard_reason: BypassReason,
    multi_numeric_bypassed: bool,
    full_prompt_tokens_est: usize,
    sync_background: bool,
    should_audit: bool,
    config_snapshot: EdkvmConfig,
    oracle_cfg: OracleRuntimeConfig,
    decoder_cfg: DecoderConfig,
    oracle: Arc<dyn OraclePort>,
    slm: Arc<dyn SlmRendererPort>,
    reference_qa: Arc<BTreeMap<String, String>>,
    upstream_context: Option<UpstreamChatContext>,
    graph: QueryGraph,
    semantics: ParsedSemantics,
    global_key: Vec<f32>,
    global_phase: Vec<f32>,
    global_bivector: Vec<f32>,
    node_keys: BTreeMap<usize, Vec<f32>>,
    node_phases: BTreeMap<usize, Vec<f32>>,
    node_bivectors: BTreeMap<usize, Vec<f32>>,
    node_surprises: BTreeMap<usize, f64>,
    node_holo_sims: BTreeMap<usize, f64>,
    node_matched_skeletons: BTreeMap<usize, Option<ReasoningSkeleton>>,
    obstruction: ObstructionResult,
    s_pre_effective: f64,
    e_sheaf_before: f64,
    risk_score: f64,
    lam_at_decision: f64,
    lam_surg_at_decision: f64,
    cold_start_locked: bool,
    conclusion_code: String,
    route_plan: PreparedRouteKind,
}

pub(crate) enum PreparedRouteKind {
    LocalDirect {
        initial_decoded: RenderedOutput,
        has_primary_skeleton: bool,
    },
    SurgicalPatch {
        patch_query: String,
        gap_node_ids: Vec<usize>,
        sections: BTreeMap<usize, Vec<f32>>,
        fallback_skel: Option<Box<ReasoningSkeleton>>,
    },
    FullOracle {
        local_draft: RenderedOutput,
        has_primary_skeleton: bool,
    },
}

pub(crate) struct SurgicalDiffusionBundle {
    pinned_patches: BTreeMap<usize, Vec<f32>>,
    repaired_sections: BTreeMap<usize, Vec<f32>>,
    final_energy: f64,
    energy_curve: Vec<DiffusionStepLog>,
    decoded: RenderedOutput,
}

pub(crate) enum ExecutedQueryOutcome {
    GuardBypass(Box<ExecutedBypassOutcome>),
    Routed(Box<ExecutedRoutedOutcome>),
}

pub(crate) struct ExecutedBypassOutcome {
    t0: Instant,
    query_text: String,
    namespace: String,
    guard_reason: BypassReason,
    full_prompt_tokens_est: usize,
    lambda_max: f64,
    lambda_t: f64,
    lambda_surg: f64,
    cold_start_locked: bool,
    oracle_res: OracleResult,
}

pub(crate) enum CommittedWritebackAction {
    None,
    SyncAudit {
        loss_val: f64,
        oracle_res: OracleResult,
    },
    SyncSurgical {
        pinned_patches: BTreeMap<usize, Vec<f32>>,
        repaired_sections: BTreeMap<usize, Vec<f32>>,
        patch_res: OracleResult,
        audit_loss: Option<f64>,
    },
    SyncOracle {
        oracle_res: OracleResult,
        counterfactual_loss: f64,
    },
    Defer(Box<DeferredEvolutionJob>),
}

pub(crate) struct ExecutedRoutedOutcome {
    t0: Instant,
    query_text: String,
    namespace: String,
    route: RouteTier,
    guard_reason: BypassReason,
    multi_numeric_bypassed: bool,
    response_pii_blocked: bool,
    record_full_oracle_intel: bool,
    full_prompt_tokens_est: usize,
    tokens_oracle_used: usize,
    graph: QueryGraph,
    semantics: ParsedSemantics,
    global_key: Vec<f32>,
    global_phase: Vec<f32>,
    global_bivector: Vec<f32>,
    node_keys: BTreeMap<usize, Vec<f32>>,
    node_phases: BTreeMap<usize, Vec<f32>>,
    node_bivectors: BTreeMap<usize, Vec<f32>>,
    node_surprises: BTreeMap<usize, f64>,
    node_holo_sims: BTreeMap<usize, f64>,
    node_matched_skeletons: BTreeMap<usize, Option<ReasoningSkeleton>>,
    obstruction: ObstructionResult,
    s_pre_effective: f64,
    e_sheaf_before: f64,
    e_sheaf_after: f64,
    diffusion_curve: Vec<DiffusionStepLog>,
    risk_score: f64,
    lam_at_decision: f64,
    lam_surg_at_decision: f64,
    cold_start_locked: bool,
    conclusion_code: String,
    patch_query: Option<String>,
    patch_response: Option<String>,
    dual_track_slots: BTreeMap<String, SlotValue>,
    reasoning_steps: Vec<String>,
    response_text: String,
    shadow_audited: bool,
    audit_divergence: Option<f64>,
    equivalent_intel: Option<f64>,
    writeback_skipped: bool,
    tool_calls: Option<Vec<serde_json::Value>>,
    writeback_action: CommittedWritebackAction,
}

async fn execute_guard_bypass_io(
    bp: PreparedBypassPlan,
    telemetry: Option<&ConcurrencyTelemetry>,
) -> EdkvmResult<ExecutedQueryOutcome> {
    let io_start = Instant::now();
    let oracle_res = bp
        .oracle
        .call_with_context(
            &bp.query_text,
            bp.upstream_context.as_ref(),
            &bp.oracle_cfg,
            &bp.reference_qa,
        )
        .await?;
    if let Some(tel) = telemetry {
        tel.record_unlocked_io(io_start.elapsed().as_nanos() as u64);
    }
    Ok(ExecutedQueryOutcome::GuardBypass(Box::new(
        ExecutedBypassOutcome {
            t0: bp.t0,
            query_text: bp.query_text,
            namespace: bp.namespace,
            guard_reason: bp.guard_reason,
            full_prompt_tokens_est: bp.full_prompt_tokens_est,
            lambda_max: bp.lambda_max,
            lambda_t: bp.lambda_t,
            lambda_surg: bp.lambda_surg,
            cold_start_locked: bp.cold_start_locked,
            oracle_res,
        },
    )))
}

async fn execute_surgical_oracle_io(
    plan: PreparedRoutedPlan,
    telemetry: Option<&ConcurrencyTelemetry>,
) -> EdkvmResult<(PreparedRoutedPlan, OracleResult)> {
    let pq = match &plan.route_plan {
        PreparedRouteKind::SurgicalPatch { patch_query, .. } => patch_query.clone(),
        _ => unreachable!("execute_surgical_oracle_io called on non-surgical plan"),
    };
    let io_start = Instant::now();
    let patch_res = plan
        .oracle
        .call(&pq, &plan.oracle_cfg, &plan.reference_qa)
        .await?;
    if let Some(tel) = telemetry {
        tel.record_unlocked_io(io_start.elapsed().as_nanos() as u64);
    }
    Ok((plan, patch_res))
}

async fn finalize_surgical_io(
    plan: PreparedRoutedPlan,
    patch_res: OracleResult,
    bundle: SurgicalDiffusionBundle,
    telemetry: Option<&ConcurrencyTelemetry>,
) -> EdkvmResult<ExecutedQueryOutcome> {
    let (patch_query, has_fallback_skel) = match &plan.route_plan {
        PreparedRouteKind::SurgicalPatch {
            patch_query,
            fallback_skel,
            ..
        } => (patch_query.clone(), fallback_skel.is_some()),
        _ => unreachable!("finalize_surgical_io called on non-surgical plan"),
    };

    let io_start = Instant::now();
    let decoded = LocalDualTrackDecoder::polish_rendered_output(
        &plan.decoder_cfg,
        &plan.slm,
        &plan.graph.query_text,
        has_fallback_skel,
        bundle.decoded,
    )
    .await;

    let response_text = decoded.text;
    let dual_track_slots = decoded.slots;
    let reasoning_steps = patch_res.reasoning_steps.clone();
    let patch_response = Some(patch_res.text.clone());
    let conclusion_code = patch_res.conclusion_code.clone();
    let tokens_oracle_used =
        ((plan.full_prompt_tokens_est as f64 * 0.35).round() as usize).min(patch_res.tokens_used);

    let mut guard_reason = plan.guard_reason;
    let mut writeback_skipped = false;
    let mut response_pii_blocked = false;
    let mut shadow_audited = false;
    let mut audit_divergence = None;
    let mut equivalent_intel = None;

    let response_guard = SecurityGuard::inspect_response(&patch_res.text, &plan.config_snapshot);
    let writeback_action = if response_guard.is_bypassed() {
        writeback_skipped = true;
        guard_reason = response_guard;
        response_pii_blocked = true;
        CommittedWritebackAction::None
    } else if plan.sync_background {
        let mut audit_loss = None;
        if plan.should_audit {
            shadow_audited = true;
            let full_oracle = plan
                .oracle
                .call_with_context(
                    &plan.query_text,
                    plan.upstream_context.as_ref(),
                    &plan.oracle_cfg,
                    &plan.reference_qa,
                )
                .await?;
            let loss_val = IntelligenceJudge.evaluate_divergence(&response_text, &full_oracle.text);
            audit_divergence = Some(loss_val);
            equivalent_intel = Some(round_n(1.0 - loss_val, 4));
            audit_loss = Some(loss_val);
        }
        CommittedWritebackAction::SyncSurgical {
            pinned_patches: bundle.pinned_patches,
            repaired_sections: bundle.repaired_sections,
            patch_res,
            audit_loss,
        }
    } else {
        if plan.should_audit {
            shadow_audited = true;
        }
        CommittedWritebackAction::Defer(Box::new(DeferredEvolutionJob::SurgicalWriteback {
            namespace: plan.namespace.clone(),
            query_text: plan.query_text.clone(),
            response_text: response_text.clone(),
            graph: plan.graph.clone(),
            semantics: plan.semantics.clone(),
            global_key: plan.global_key.clone(),
            global_phase: plan.global_phase.clone(),
            global_bivector: plan.global_bivector.clone(),
            node_keys: plan.node_keys.clone(),
            pinned_patches: bundle.pinned_patches,
            repaired_sections: bundle.repaired_sections,
            patch_res,
            risk_score: plan.risk_score,
            run_audit: plan.should_audit,
        }))
    };

    if let Some(tel) = telemetry {
        tel.record_unlocked_io(io_start.elapsed().as_nanos() as u64);
    }

    Ok(ExecutedQueryOutcome::Routed(Box::new(
        ExecutedRoutedOutcome {
            t0: plan.t0,
            query_text: plan.query_text,
            namespace: plan.namespace,
            route: RouteTier::SurgicalPatch,
            guard_reason,
            multi_numeric_bypassed: plan.multi_numeric_bypassed,
            response_pii_blocked,
            record_full_oracle_intel: false,
            full_prompt_tokens_est: plan.full_prompt_tokens_est,
            tokens_oracle_used,
            graph: plan.graph,
            semantics: plan.semantics,
            global_key: plan.global_key,
            global_phase: plan.global_phase,
            global_bivector: plan.global_bivector,
            node_keys: plan.node_keys,
            node_phases: plan.node_phases,
            node_bivectors: plan.node_bivectors,
            node_surprises: plan.node_surprises,
            node_holo_sims: plan.node_holo_sims,
            node_matched_skeletons: plan.node_matched_skeletons,
            obstruction: plan.obstruction,
            s_pre_effective: plan.s_pre_effective,
            e_sheaf_before: plan.e_sheaf_before,
            e_sheaf_after: bundle.final_energy,
            diffusion_curve: bundle.energy_curve,
            risk_score: plan.risk_score,
            lam_at_decision: plan.lam_at_decision,
            lam_surg_at_decision: plan.lam_surg_at_decision,
            cold_start_locked: plan.cold_start_locked,
            conclusion_code,
            patch_query: Some(patch_query),
            patch_response,
            dual_track_slots,
            reasoning_steps,
            response_text,
            shadow_audited,
            audit_divergence,
            equivalent_intel,
            writeback_skipped,
            tool_calls: None,
            writeback_action,
        },
    )))
}

async fn execute_non_surgical_routed_io(
    plan: PreparedRoutedPlan,
    telemetry: Option<&ConcurrencyTelemetry>,
) -> EdkvmResult<ExecutedQueryOutcome> {
    let io_start = Instant::now();
    let e_sheaf_after = plan.e_sheaf_before;
    let diffusion_curve = vec![DiffusionStepLog {
        step: 0,
        total_energy: plan.e_sheaf_before,
    }];

    match plan.route_plan {
        PreparedRouteKind::LocalDirect {
            initial_decoded,
            has_primary_skeleton,
        } => {
            let decoded = LocalDualTrackDecoder::polish_rendered_output(
                &plan.decoder_cfg,
                &plan.slm,
                &plan.graph.query_text,
                has_primary_skeleton,
                initial_decoded,
            )
            .await;
            let response_text = decoded.text;
            let dual_track_slots = decoded.slots;
            let reasoning_steps = decoded.steps;

            let mut guard_reason = plan.guard_reason;
            let mut shadow_audited = false;
            let mut audit_divergence = None;
            let mut equivalent_intel = None;
            let mut writeback_skipped = false;
            let mut response_pii_blocked = false;
            let mut writeback_action = CommittedWritebackAction::None;

            if plan.should_audit {
                shadow_audited = true;
                if plan.sync_background {
                    let oracle_res = plan
                        .oracle
                        .call_with_context(
                            &plan.query_text,
                            plan.upstream_context.as_ref(),
                            &plan.oracle_cfg,
                            &plan.reference_qa,
                        )
                        .await?;
                    let loss_val =
                        IntelligenceJudge.evaluate_divergence(&response_text, &oracle_res.text);
                    audit_divergence = Some(loss_val);
                    equivalent_intel = Some(round_n(1.0 - loss_val, 4));
                    if SecurityGuard::inspect_response(&oracle_res.text, &plan.config_snapshot)
                        .is_bypassed()
                    {
                        writeback_skipped = true;
                        guard_reason = BypassReason::PiiCredential;
                        response_pii_blocked = true;
                    } else {
                        writeback_action = CommittedWritebackAction::SyncAudit {
                            loss_val,
                            oracle_res,
                        };
                    }
                } else {
                    writeback_action = CommittedWritebackAction::Defer(Box::new(
                        DeferredEvolutionJob::ShadowAuditPathA {
                            namespace: plan.namespace.clone(),
                            query_text: plan.query_text.clone(),
                            response_text: response_text.clone(),
                            graph: plan.graph.clone(),
                            semantics: plan.semantics.clone(),
                            global_key: plan.global_key.clone(),
                            global_phase: plan.global_phase.clone(),
                            global_bivector: plan.global_bivector.clone(),
                            risk_score: plan.risk_score,
                        },
                    ));
                }
            }

            if let Some(tel) = telemetry {
                tel.record_unlocked_io(io_start.elapsed().as_nanos() as u64);
            }

            Ok(ExecutedQueryOutcome::Routed(Box::new(
                ExecutedRoutedOutcome {
                    t0: plan.t0,
                    query_text: plan.query_text,
                    namespace: plan.namespace,
                    route: RouteTier::LocalDirect,
                    guard_reason,
                    multi_numeric_bypassed: plan.multi_numeric_bypassed,
                    response_pii_blocked,
                    record_full_oracle_intel: false,
                    full_prompt_tokens_est: plan.full_prompt_tokens_est,
                    tokens_oracle_used: 0,
                    graph: plan.graph,
                    semantics: plan.semantics,
                    global_key: plan.global_key,
                    global_phase: plan.global_phase,
                    global_bivector: plan.global_bivector,
                    node_keys: plan.node_keys,
                    node_phases: plan.node_phases,
                    node_bivectors: plan.node_bivectors,
                    node_surprises: plan.node_surprises,
                    node_holo_sims: plan.node_holo_sims,
                    node_matched_skeletons: plan.node_matched_skeletons,
                    obstruction: plan.obstruction,
                    s_pre_effective: plan.s_pre_effective,
                    e_sheaf_before: plan.e_sheaf_before,
                    e_sheaf_after,
                    diffusion_curve,
                    risk_score: plan.risk_score,
                    lam_at_decision: plan.lam_at_decision,
                    lam_surg_at_decision: plan.lam_surg_at_decision,
                    cold_start_locked: plan.cold_start_locked,
                    conclusion_code: plan.conclusion_code,
                    patch_query: None,
                    patch_response: None,
                    dual_track_slots,
                    reasoning_steps,
                    response_text,
                    shadow_audited,
                    audit_divergence,
                    equivalent_intel,
                    writeback_skipped,
                    tool_calls: None,
                    writeback_action,
                },
            )))
        }
        PreparedRouteKind::FullOracle {
            local_draft,
            has_primary_skeleton,
        } => {
            let oracle_res = plan
                .oracle
                .call_with_context(
                    &plan.query_text,
                    plan.upstream_context.as_ref(),
                    &plan.oracle_cfg,
                    &plan.reference_qa,
                )
                .await?;

            let response_text = oracle_res.text.clone();
            let dual_track_slots = oracle_res.slots.clone();
            let reasoning_steps = oracle_res.reasoning_steps.clone();
            let conclusion_code = oracle_res.conclusion_code.clone();
            let tokens_oracle_used = oracle_res.tokens_used;
            let tool_calls = oracle_res.tool_calls.clone();

            let mut guard_reason = plan.guard_reason;
            let mut writeback_skipped = false;
            let mut response_pii_blocked = false;
            let response_guard =
                SecurityGuard::inspect_response(&oracle_res.text, &plan.config_snapshot);

            let writeback_action =
                if response_guard.is_bypassed() || oracle_res.tool_calls.is_some() {
                    writeback_skipped = true;
                    if response_guard.is_bypassed() {
                        guard_reason = response_guard;
                        response_pii_blocked = true;
                    }
                    CommittedWritebackAction::None
                } else {
                    let polished_draft = LocalDualTrackDecoder::polish_rendered_output(
                        &plan.decoder_cfg,
                        &plan.slm,
                        &plan.graph.query_text,
                        has_primary_skeleton,
                        local_draft,
                    )
                    .await;
                    let counterfactual_loss = IntelligenceJudge
                        .evaluate_divergence(&polished_draft.text, &oracle_res.text);

                    if plan.sync_background {
                        CommittedWritebackAction::SyncOracle {
                            oracle_res,
                            counterfactual_loss,
                        }
                    } else {
                        CommittedWritebackAction::Defer(Box::new(
                            DeferredEvolutionJob::OracleWriteback {
                                namespace: plan.namespace.clone(),
                                graph: plan.graph.clone(),
                                semantics: plan.semantics.clone(),
                                global_key: plan.global_key.clone(),
                                global_phase: plan.global_phase.clone(),
                                global_bivector: plan.global_bivector.clone(),
                                node_keys: plan.node_keys.clone(),
                                node_phases: plan.node_phases.clone(),
                                node_bivectors: plan.node_bivectors.clone(),
                                oracle_res,
                                risk_score: plan.risk_score,
                                counterfactual_loss,
                            },
                        ))
                    }
                };

            if let Some(tel) = telemetry {
                tel.record_unlocked_io(io_start.elapsed().as_nanos() as u64);
            }

            Ok(ExecutedQueryOutcome::Routed(Box::new(
                ExecutedRoutedOutcome {
                    t0: plan.t0,
                    query_text: plan.query_text,
                    namespace: plan.namespace,
                    route: RouteTier::FullOracle,
                    guard_reason,
                    multi_numeric_bypassed: plan.multi_numeric_bypassed,
                    response_pii_blocked,
                    record_full_oracle_intel: true,
                    full_prompt_tokens_est: plan.full_prompt_tokens_est,
                    tokens_oracle_used,
                    graph: plan.graph,
                    semantics: plan.semantics,
                    global_key: plan.global_key,
                    global_phase: plan.global_phase,
                    global_bivector: plan.global_bivector,
                    node_keys: plan.node_keys,
                    node_phases: plan.node_phases,
                    node_bivectors: plan.node_bivectors,
                    node_surprises: plan.node_surprises,
                    node_holo_sims: plan.node_holo_sims,
                    node_matched_skeletons: plan.node_matched_skeletons,
                    obstruction: plan.obstruction,
                    s_pre_effective: plan.s_pre_effective,
                    e_sheaf_before: plan.e_sheaf_before,
                    e_sheaf_after,
                    diffusion_curve,
                    risk_score: plan.risk_score,
                    lam_at_decision: plan.lam_at_decision,
                    lam_surg_at_decision: plan.lam_surg_at_decision,
                    cold_start_locked: plan.cold_start_locked,
                    conclusion_code,
                    patch_query: None,
                    patch_response: None,
                    dual_track_slots,
                    reasoning_steps,
                    response_text,
                    shadow_audited: false,
                    audit_divergence: None,
                    equivalent_intel: Some(1.0),
                    writeback_skipped,
                    tool_calls,
                    writeback_action,
                },
            )))
        }
        PreparedRouteKind::SurgicalPatch { .. } => {
            unreachable!("surgical patch handled by split surgical flow")
        }
    }
}

/// Production 3-Phase Lock-Decoupled Query Coordinator over `Arc<RwLock<EdkvmEngine>>`.
///
/// - **Phase 1 (Shared Read Lock)**: Stages 0–4 execute completely concurrently across readers
///   without blocking `/metrics`, `/traces`, or sibling queries.
/// - **Phase 2 (Zero Lock Held)**: All external Oracle LLM, Guard Bypass, Shadow Audit, and
///   local SLM HTTP calls execute completely lock-free in full Tokio parallelism.
/// - **Phase 3 (Brief Write Lock)**: Microsecond commit of telemetry, trace ring buffer, and
///   optional synchronous writeback (or enqueueing a `DeferredEvolutionJob`).
pub async fn process_query_decoupled(
    engine: &Arc<RwLock<EdkvmEngine>>,
    query_text: &str,
    opts: ProcessQueryOptions,
) -> EdkvmResult<(QueryTrace, Option<DeferredEvolutionJob>)> {
    // Optional Pre-Phase (100% Lock-Free): when an external `/v1/embeddings` server is configured,
    // fetch and JL-project the dense semantic vector off the RwLock before Phase 1.
    let remote_embed_target = {
        let guard = engine.read().await;
        if guard.config.encoding_mode == EncodingMode::HybridDenseSymbolic
            && !guard.config.embedding_base_url.trim().is_empty()
        {
            Some((guard.embedder(), guard.embedder_runtime_config()))
        } else {
            None
        }
    };
    let precomputed_dense = if let Some((embedder, embed_cfg)) = remote_embed_target {
        Some(embedder.embed(query_text, &embed_cfg).await)
    } else {
        None
    };

    // Phase 1: Shared read lock (multiple readers run simultaneously)
    let wait_r1 = Instant::now();
    let (plan, telemetry) = {
        let guard = engine.read().await;
        let wait_ns = wait_r1.elapsed().as_nanos() as u64;
        let hold_start = Instant::now();
        let telemetry = guard.concurrency_telemetry();
        let plan = guard.prepare_query_read_only_with_dense(
            query_text,
            opts,
            precomputed_dense.as_deref(),
        );
        let hold_ns = hold_start.elapsed().as_nanos() as u64;
        telemetry.record_read_lock(wait_ns, hold_ns);
        (plan, telemetry)
    };
    let _in_flight = telemetry.enter_in_flight();

    // Phase 2: Completely lock-free async I/O (zero lock held across every `.await`)
    let outcome = match plan {
        PreparedQueryPlan::GuardBypass(bp) => {
            execute_guard_bypass_io(*bp, Some(&telemetry)).await?
        }
        PreparedQueryPlan::Routed(routed) => match routed.route_plan {
            PreparedRouteKind::SurgicalPatch { .. } => {
                let (routed_mid, patch_res) =
                    execute_surgical_oracle_io(*routed, Some(&telemetry)).await?;
                let wait_r2 = Instant::now();
                let bundle = {
                    let guard = engine.read().await;
                    let wait_ns = wait_r2.elapsed().as_nanos() as u64;
                    let hold_start = Instant::now();
                    let b = match &routed_mid.route_plan {
                        PreparedRouteKind::SurgicalPatch {
                            gap_node_ids,
                            sections,
                            fallback_skel,
                            ..
                        } => guard.apply_surgical_diffusion_read_only(
                            &routed_mid.graph,
                            &routed_mid.semantics,
                            sections,
                            gap_node_ids,
                            fallback_skel.as_deref(),
                            &patch_res,
                        ),
                        _ => unreachable!(),
                    };
                    let hold_ns = hold_start.elapsed().as_nanos() as u64;
                    telemetry.record_read_lock(wait_ns, hold_ns);
                    b
                };
                finalize_surgical_io(routed_mid, patch_res, bundle, Some(&telemetry)).await?
            }
            _ => execute_non_surgical_routed_io(*routed, Some(&telemetry)).await?,
        },
    };

    // Phase 3: Brief exclusive write lock for microsecond state commit
    let wait_w = Instant::now();
    let result = {
        let mut guard = engine.write().await;
        let wait_ns = wait_w.elapsed().as_nanos() as u64;
        let hold_start = Instant::now();
        let committed = guard.commit_executed_query(outcome);
        let hold_ns = hold_start.elapsed().as_nanos() as u64;
        telemetry.record_write_lock(wait_ns, hold_ns);
        committed
    };

    Ok(result)
}
