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
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::adapters::oracle::{estimate_tokens, reference_qa_key};
use crate::core::crc::{ConformalRiskController, SerializedCrc};
use crate::core::fhrr::{FhrrEncoder, FhrrSerializedState};
use crate::core::sheaf::{CellularSheafEngine, SerializedSheaf};
use crate::core::ttt_memory::{
    DomainShardedTttMemory, SerializedDomainShardedTtt, TttUpdateOptions,
};
use crate::domain::{
    current_epoch_ms, round_n, Clause, DiffusionStepLog, DomainShardId, EdkvmConfig, EdkvmMetrics,
    EdkvmResult, NodeTraceSummary, PartialEdkvmConfig, QueryGraph, QueryTrace, ReasoningSkeleton,
    RouteTier, SlotValue,
};
use crate::pipeline::decoder::{DecoderConfig, LocalDualTrackDecoder, SerializedDualTrackStore};
use crate::pipeline::judge::IntelligenceJudge;
use crate::pipeline::parser::{ParsedSemantics, QueryParser};
use crate::ports::{
    CheckpointStore, OraclePort, OracleResult, OracleRuntimeConfig, SlmRendererPort,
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
        query_text: String,
        response_text: String,
        graph: QueryGraph,
        semantics: ParsedSemantics,
        global_key: Vec<f32>,
        global_phase: Vec<f32>,
        risk_score: f64,
    },
    SurgicalWriteback {
        query_text: String,
        response_text: String,
        graph: QueryGraph,
        semantics: ParsedSemantics,
        global_key: Vec<f32>,
        global_phase: Vec<f32>,
        node_keys: BTreeMap<usize, Vec<f32>>,
        pinned_patches: BTreeMap<usize, Vec<f32>>,
        repaired_sections: BTreeMap<usize, Vec<f32>>,
        patch_res: OracleResult,
        risk_score: f64,
        run_audit: bool,
    },
    OracleWriteback {
        graph: QueryGraph,
        semantics: ParsedSemantics,
        global_key: Vec<f32>,
        global_phase: Vec<f32>,
        node_keys: BTreeMap<usize, Vec<f32>>,
        node_phases: BTreeMap<usize, Vec<f32>>,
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
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct FullCheckpointPayload {
    version: u32,
    saved_at: u64,
    config: EdkvmConfig,
    fhrr: FhrrSerializedState,
    ttt: SerializedDomainShardedTtt,
    sheaf: SerializedSheaf,
    crc: SerializedCrc,
    dual_track: SerializedDualTrackStore,
    telemetry: TelemetrySnapshot,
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
    pub judge: IntelligenceJudge,

    oracle: Arc<dyn OraclePort>,
    slm: Arc<dyn SlmRendererPort>,
    store: Arc<dyn CheckpointStore>,
    reference_qa: BTreeMap<String, String>,

    total_queries: usize,
    path_a_count: usize,
    path_b_count: usize,
    path_c_count: usize,
    total_prompt_tokens_est: usize,
    total_oracle_tokens_used: usize,
    rolling_intels: VecDeque<f64>,
    shadow_audit_count: usize,
    total_latency_ms: f64,
    last_checkpoint_at: Option<u64>,
    recent_traces: VecDeque<QueryTrace>,
    rng_counter: u64,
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

        let mut engine = Self {
            config,
            encoder,
            ttt_mem,
            sheaf,
            crc,
            parser,
            decoder,
            judge: IntelligenceJudge,
            oracle,
            slm,
            store,
            reference_qa: BTreeMap::new(),
            total_queries: 0,
            path_a_count: 0,
            path_b_count: 0,
            path_c_count: 0,
            total_prompt_tokens_est: 0,
            total_oracle_tokens_used: 0,
            rolling_intels: VecDeque::with_capacity(200),
            shadow_audit_count: 0,
            total_latency_ms: 0.0,
            last_checkpoint_at: None,
            recent_traces: VecDeque::with_capacity(60),
            rng_counter: 0,
        };

        if auto_load_checkpoint {
            let _ = engine.load_checkpoint();
        }
        engine
    }

    /// Expose Oracle port for explicit benchmark isolation or external calls.
    pub fn oracle_port(&self) -> &Arc<dyn OraclePort> {
        &self.oracle
    }

    /// Expose local SLM port.
    pub fn slm_port(&self) -> &Arc<dyn SlmRendererPort> {
        &self.slm
    }

    /// Expose current reference QA knowledge dictionary.
    pub fn reference_qa(&self) -> &BTreeMap<String, String> {
        &self.reference_qa
    }

    /// Register a ground-truth QA reference used by deterministic offline Mock evaluation.
    pub fn register_reference_qa(&mut self, question: &str, answer: &str) {
        let key = reference_qa_key(&self.parser, question);
        self.reference_qa.insert(key, answer.to_string());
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
        self.reference_qa.clear();
        self.total_queries = 0;
        self.path_a_count = 0;
        self.path_b_count = 0;
        self.path_c_count = 0;
        self.total_prompt_tokens_est = 0;
        self.total_oracle_tokens_used = 0;
        self.rolling_intels.clear();
        self.shadow_audit_count = 0;
        self.total_latency_ms = 0.0;
        self.recent_traces.clear();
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

    fn next_audit_sample(&mut self, override_sample: Option<f64>) -> f64 {
        if let Some(v) = override_sample {
            return v;
        }
        self.rng_counter = self.rng_counter.wrapping_add(1);
        let mut rng = crate::core::fhrr::Mulberry32::new(
            (current_epoch_ms() as u32).wrapping_add(self.rng_counter as u32),
        );
        rng.next_f64()
    }

    /// Execute a query end-to-end, optionally returning deferred background evolution work.
    pub async fn process_query(
        &mut self,
        query_text: &str,
        opts: ProcessQueryOptions,
    ) -> EdkvmResult<(QueryTrace, Option<DeferredEvolutionJob>)> {
        let t0 = Instant::now();

        // Stage 1: FHRR Holographic Encoding & Topology Decomposition
        let (graph, semantics) = self.parser.decompose(query_text);
        let global_encoded = self.encoder.encode_clauses(&graph.global_clauses);

        // Stage 2: Domain-Sharded TTT Resonance & Epistemic Surprise
        let mut sections = BTreeMap::new();
        let mut node_keys = BTreeMap::new();
        let mut node_phases = BTreeMap::new();
        let mut node_surprises = BTreeMap::new();
        let mut node_holo_sims = BTreeMap::new();
        let mut node_matched_skeletons = BTreeMap::new();

        let mut s_pre_total = 0.0_f64;
        for node in &graph.nodes {
            let enc = self.encoder.encode_clauses(&node.clauses);
            let ttt_res = self
                .ttt_mem
                .forward_with_surprise(graph.domain, &enc.key, 0.25);
            let skel_match =
                self.decoder
                    .match_skeleton(graph.domain, &enc.phase, &ttt_res.v_hat, &semantics);
            node_keys.insert(node.id, enc.key);
            node_phases.insert(node.id, enc.phase);
            sections.insert(node.id, ttt_res.v_hat);
            node_surprises.insert(node.id, ttt_res.surprise);
            s_pre_total += ttt_res.surprise;
            node_holo_sims.insert(node.id, skel_match.holo_sim);
            node_matched_skeletons.insert(node.id, skel_match.entry.map(|e| e.skeleton));
        }

        let global_ttt =
            self.ttt_mem
                .forward_with_surprise(graph.domain, &global_encoded.key, 0.25);
        let global_match = self.decoder.match_skeleton(
            graph.domain,
            &global_encoded.phase,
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

        let full_prompt_tokens_est = estimate_tokens(query_text) + 90;
        let mut tokens_oracle_used = 0_usize;
        let response_text: String;
        let dual_track_slots: BTreeMap<String, SlotValue>;
        let reasoning_steps: Vec<String>;
        let mut patch_query: Option<String> = None;
        let mut patch_response: Option<String> = None;
        let mut e_sheaf_after = e_sheaf_before;
        let mut diffusion_curve = vec![DiffusionStepLog {
            step: 0,
            total_energy: e_sheaf_before,
        }];
        let mut shadow_audited = false;
        let mut audit_divergence: Option<f64> = None;
        let mut equivalent_intel: Option<f64> = None;
        let mut conclusion_code = global_match
            .entry
            .as_ref()
            .map(|e| e.skeleton.conclusion_code.clone())
            .unwrap_or_else(|| "PENDING".into());
        let mut deferred_job: Option<DeferredEvolutionJob> = None;

        let oracle_cfg = self.oracle_runtime_config();
        let rng_val = self.next_audit_sample(opts.audit_rng_sample);
        let should_audit = opts.force_audit || rng_val < self.config.audit_prob;

        match route {
            RouteTier::LocalDirect => {
                self.path_a_count += 1;
                let primary_skel = global_match.entry.as_ref().map(|e| &e.skeleton);
                let decoded = self
                    .decoder
                    .render(&graph, &semantics, primary_skel, None, None, &self.slm)
                    .await;
                response_text = decoded.text;
                dual_track_slots = decoded.slots;
                reasoning_steps = decoded.steps;

                if should_audit {
                    shadow_audited = true;
                    if opts.sync_background {
                        let oracle_res = self
                            .oracle
                            .call(query_text, &oracle_cfg, &self.reference_qa)
                            .await?;
                        let loss_val = self
                            .judge
                            .evaluate_divergence(&response_text, &oracle_res.text);
                        audit_divergence = Some(loss_val);
                        equivalent_intel = Some(round_n(1.0 - loss_val, 4));
                        self.apply_audit_outcome(
                            &graph,
                            &semantics,
                            &global_encoded.key,
                            &global_encoded.phase,
                            risk_score,
                            loss_val,
                            &oracle_res,
                        );
                    } else {
                        deferred_job = Some(DeferredEvolutionJob::ShadowAuditPathA {
                            query_text: query_text.to_string(),
                            response_text: response_text.clone(),
                            graph: graph.clone(),
                            semantics: semantics.clone(),
                            global_key: global_encoded.key.clone(),
                            global_phase: global_encoded.phase.clone(),
                            risk_score,
                        });
                    }
                }
            }
            RouteTier::SurgicalPatch => {
                self.path_b_count += 1;
                let (pq, gap_node_ids) = self
                    .parser
                    .compile_gap_subquery(&graph, &obstruction.gap_edges);
                patch_query = Some(pq.clone());
                let patch_res = self
                    .oracle
                    .call(&pq, &oracle_cfg, &self.reference_qa)
                    .await?;
                patch_response = Some(patch_res.text.clone());
                conclusion_code = patch_res.conclusion_code.clone();
                tokens_oracle_used = ((full_prompt_tokens_est as f64 * 0.35).round() as usize)
                    .min(patch_res.tokens_used);

                let mut pinned_patches = BTreeMap::new();
                for node_id in gap_node_ids {
                    if let Some(node) = graph.nodes.iter().find(|n| n.id == node_id) {
                        pinned_patches.insert(
                            node_id,
                            self.parser.encode_target_stalk(
                                &patch_res.conclusion_code,
                                &node.canonical_key,
                                &semantics,
                            ),
                        );
                    }
                }

                let diffusion = self.sheaf.boundary_pinned_diffusion(
                    &sections,
                    &graph.edges,
                    &pinned_patches,
                    10,
                    0.2,
                );
                e_sheaf_after = diffusion.final_energy;
                diffusion_curve = diffusion.energy_curve.clone();

                let fallback_skel = global_match
                    .entry
                    .as_ref()
                    .map(|e| &e.skeleton)
                    .or_else(|| node_matched_skeletons.get(&0).and_then(|s| s.as_ref()));
                let decoded = self
                    .decoder
                    .render(
                        &graph,
                        &semantics,
                        fallback_skel,
                        Some(&patch_res.text),
                        Some(&patch_res.slots),
                        &self.slm,
                    )
                    .await;
                response_text = decoded.text;
                dual_track_slots = decoded.slots;
                reasoning_steps = patch_res.reasoning_steps.clone();

                if opts.sync_background {
                    let mut audit_intel = None;
                    if should_audit {
                        shadow_audited = true;
                        let full_oracle = self
                            .oracle
                            .call(query_text, &oracle_cfg, &self.reference_qa)
                            .await?;
                        let loss_val = self
                            .judge
                            .evaluate_divergence(&response_text, &full_oracle.text);
                        audit_divergence = Some(loss_val);
                        let eq = round_n(1.0 - loss_val, 4);
                        equivalent_intel = Some(eq);
                        audit_intel = Some(loss_val);
                    }
                    self.apply_surgical_writeback(
                        &graph,
                        &semantics,
                        &global_encoded.key,
                        &global_encoded.phase,
                        &node_keys,
                        &pinned_patches,
                        &diffusion.repaired_sections,
                        &patch_res,
                        risk_score,
                        audit_intel,
                    );
                } else {
                    if should_audit {
                        shadow_audited = true;
                    }
                    deferred_job = Some(DeferredEvolutionJob::SurgicalWriteback {
                        query_text: query_text.to_string(),
                        response_text: response_text.clone(),
                        graph: graph.clone(),
                        semantics: semantics.clone(),
                        global_key: global_encoded.key.clone(),
                        global_phase: global_encoded.phase.clone(),
                        node_keys,
                        pinned_patches,
                        repaired_sections: diffusion.repaired_sections,
                        patch_res,
                        risk_score,
                        run_audit: should_audit,
                    });
                }
            }
            RouteTier::FullOracle => {
                self.path_c_count += 1;
                let oracle_res = self
                    .oracle
                    .call(query_text, &oracle_cfg, &self.reference_qa)
                    .await?;
                response_text = oracle_res.text.clone();
                dual_track_slots = oracle_res.slots.clone();
                reasoning_steps = oracle_res.reasoning_steps.clone();
                conclusion_code = oracle_res.conclusion_code.clone();
                tokens_oracle_used = oracle_res.tokens_used;
                equivalent_intel = Some(1.0);
                self.record_intel(1.0);

                let local_draft = self
                    .decoder
                    .render(
                        &graph,
                        &semantics,
                        global_match.entry.as_ref().map(|e| &e.skeleton),
                        None,
                        None,
                        &self.slm,
                    )
                    .await;
                let counterfactual_loss = self
                    .judge
                    .evaluate_divergence(&local_draft.text, &oracle_res.text);

                if opts.sync_background {
                    self.apply_oracle_writeback(
                        &graph,
                        &semantics,
                        &global_encoded.key,
                        &global_encoded.phase,
                        &node_keys,
                        &node_phases,
                        &oracle_res,
                        risk_score,
                        counterfactual_loss,
                    );
                } else {
                    deferred_job = Some(DeferredEvolutionJob::OracleWriteback {
                        graph: graph.clone(),
                        semantics: semantics.clone(),
                        global_key: global_encoded.key.clone(),
                        global_phase: global_encoded.phase.clone(),
                        node_keys,
                        node_phases,
                        oracle_res,
                        risk_score,
                        counterfactual_loss,
                    });
                }
            }
        }

        let latency_ms = round_n(t0.elapsed().as_secs_f64() * 1000.0, 2);
        self.total_queries += 1;
        self.total_latency_ms += latency_ms;
        self.total_prompt_tokens_est += full_prompt_tokens_est;
        self.total_oracle_tokens_used += tokens_oracle_used;

        let tokens_saved_est = full_prompt_tokens_est.saturating_sub(tokens_oracle_used);
        let gap_node_set: BTreeSet<usize> = obstruction.gap_node_ids.iter().copied().collect();
        let now_ms = current_epoch_ms();

        let trace = QueryTrace {
            trace_id: format!("tr_{now_ms}_{}", self.total_queries),
            timestamp: now_ms,
            query_text: query_text.to_string(),
            domain: graph.domain,
            route,
            latency_ms,
            risk_score: round_n(risk_score, 5),
            surprise_pre: round_n(s_pre_effective, 5),
            sheaf_energy_before: round_n(e_sheaf_before, 5),
            sheaf_energy_after: round_n(e_sheaf_after, 5),
            lambda_at_decision: round_n(lam_at_decision, 5),
            lambda_surg_at_decision: round_n(lam_surg_at_decision, 5),
            cold_start_locked,
            tokens_prompt_est: full_prompt_tokens_est,
            tokens_oracle_used,
            tokens_saved_est,
            clauses: graph.global_clauses,
            phase_preview: global_encoded
                .phase
                .iter()
                .take(48)
                .map(|&v| round_n(f64::from(v), 4))
                .collect(),
            nodes: graph
                .nodes
                .iter()
                .map(|n| NodeTraceSummary {
                    id: n.id,
                    label: n.label.clone(),
                    surprise: round_n(*node_surprises.get(&n.id).unwrap_or(&0.0), 4),
                    holo_sim: round_n(*node_holo_sims.get(&n.id).unwrap_or(&0.0), 4),
                    conclusion_code: node_matched_skeletons
                        .get(&n.id)
                        .and_then(|s| s.as_ref())
                        .map(|s| s.conclusion_code.clone())
                        .unwrap_or_else(|| conclusion_code.clone()),
                    is_gap_node: gap_node_set.contains(&n.id),
                })
                .collect(),
            edge_obstructions: obstruction
                .edge_details
                .into_iter()
                .map(|mut e| {
                    e.energy = round_n(e.energy, 5);
                    e
                })
                .collect(),
            diffusion_curve: diffusion_curve
                .into_iter()
                .map(|d| DiffusionStepLog {
                    step: d.step,
                    total_energy: round_n(d.total_energy, 5),
                })
                .collect(),
            patch_query,
            patch_response,
            dual_track_slots,
            reasoning_steps,
            response_text,
            shadow_audited,
            audit_divergence,
            equivalent_intel,
        };

        if self.recent_traces.len() >= 60 {
            self.recent_traces.pop_back();
        }
        self.recent_traces.push_front(trace.clone());

        Ok((trace, deferred_job))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_audit_outcome(
        &mut self,
        graph: &QueryGraph,
        semantics: &ParsedSemantics,
        global_key: &[f32],
        global_phase: &[f32],
        risk_score: f64,
        loss_val: f64,
        oracle_res: &OracleResult,
    ) {
        self.shadow_audit_count += 1;
        self.record_intel(1.0 - loss_val);
        self.crc.online_update(risk_score, loss_val, None);

        if loss_val > self.config.alpha {
            let v_target = self.parser.encode_target_stalk(
                &oracle_res.conclusion_code,
                &graph.intent_signature,
                semantics,
            );
            self.ttt_mem.ttt_online_update(
                graph.domain,
                global_key,
                &v_target,
                TttUpdateOptions::default(),
            );
            self.store_oracle_skeleton(graph, semantics, global_phase, &v_target, oracle_res);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_surgical_writeback(
        &mut self,
        graph: &QueryGraph,
        semantics: &ParsedSemantics,
        global_key: &[f32],
        global_phase: &[f32],
        node_keys: &BTreeMap<usize, Vec<f32>>,
        pinned_patches: &BTreeMap<usize, Vec<f32>>,
        repaired_sections: &BTreeMap<usize, Vec<f32>>,
        patch_res: &OracleResult,
        risk_score: f64,
        audit_loss: Option<f64>,
    ) {
        for (node_id, patch_vec) in pinned_patches {
            if let Some(nk) = node_keys.get(node_id) {
                self.ttt_mem.ttt_online_update(
                    graph.domain,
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
        self.ttt_mem.ttt_online_update(
            graph.domain,
            global_key,
            &v_global,
            TttUpdateOptions::default(),
        );
        self.sheaf
            .fine_tune_restriction_maps(repaired_sections, &graph.edges, 0.04);
        self.store_oracle_skeleton(graph, semantics, global_phase, &v_global, patch_res);

        if let Some(loss_val) = audit_loss {
            self.shadow_audit_count += 1;
            self.record_intel(1.0 - loss_val);
            self.crc.online_update(risk_score, loss_val, None);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_oracle_writeback(
        &mut self,
        graph: &QueryGraph,
        semantics: &ParsedSemantics,
        global_key: &[f32],
        global_phase: &[f32],
        node_keys: &BTreeMap<usize, Vec<f32>>,
        node_phases: &BTreeMap<usize, Vec<f32>>,
        oracle_res: &OracleResult,
        risk_score: f64,
        counterfactual_loss: f64,
    ) {
        let mut oracle_sections = BTreeMap::new();
        for node in &graph.nodes {
            let target_vec = self.parser.encode_target_stalk(
                &oracle_res.conclusion_code,
                &node.canonical_key,
                semantics,
            );
            oracle_sections.insert(node.id, target_vec.clone());
            if let Some(nk) = node_keys.get(&node.id) {
                self.ttt_mem.ttt_online_update(
                    graph.domain,
                    nk,
                    &target_vec,
                    TttUpdateOptions::default(),
                );
            }
            if let Some(np) = node_phases.get(&node.id) {
                let skel =
                    Self::build_skeleton(graph.domain, &node.canonical_key, semantics, oracle_res);
                self.decoder.upsert_skeleton(
                    &node.canonical_key,
                    graph.domain,
                    np,
                    &target_vec,
                    skel,
                    semantics,
                );
            }
        }

        let v_global = self.parser.encode_target_stalk(
            &oracle_res.conclusion_code,
            &graph.intent_signature,
            semantics,
        );
        self.ttt_mem.ttt_online_update(
            graph.domain,
            global_key,
            &v_global,
            TttUpdateOptions::default(),
        );
        self.sheaf
            .fine_tune_restriction_maps(&oracle_sections, &graph.edges, 0.05);
        self.store_oracle_skeleton(graph, semantics, global_phase, &v_global, oracle_res);

        if self.crc.is_cold_start_locked()
            || self.crc.calib_buffer.len() < self.crc.min_calib_n() * 2
        {
            self.crc
                .online_update(risk_score, counterfactual_loss, None);
        }
    }

    /// Directly ingest a verified `(question, answer)` pair into FHRR + TTT + Dual-Track memory.
    pub fn ingest_verified_qa_pair(
        &mut self,
        question: &str,
        answer: &str,
        ttt_steps: usize,
        calibrate_with_loss: Option<f64>,
    ) -> QaIngestSummary {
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
                format!("已核验知识截面写入流形（域：{}）", graph.domain.as_str()),
                format!("FHRR 概念原子签名：{}", semantics.entity),
            ],
            tokens_used: 0,
            provider_used: OracleProviderProxy::mock(),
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
            self.ttt_mem
                .ttt_online_update(graph.domain, &enc.key, &target_vec, opts);
            let skel = Self::build_skeleton(
                graph.domain,
                &node.canonical_key,
                &semantics,
                &oracle_payload,
            );
            self.decoder.upsert_skeleton(
                &node.canonical_key,
                graph.domain,
                &enc.phase,
                &target_vec,
                skel,
                &semantics,
            );
        }

        let v_global =
            self.parser
                .encode_target_stalk(&conclusion_code, &graph.intent_signature, &semantics);
        self.ttt_mem
            .ttt_online_update(graph.domain, &global_encoded.key, &v_global, opts);
        if !graph.edges.is_empty() {
            self.sheaf
                .fine_tune_restriction_maps(&oracle_sections, &graph.edges, 0.05);
        }
        self.store_oracle_skeleton(
            &graph,
            &semantics,
            &global_encoded.phase,
            &v_global,
            &oracle_payload,
        );

        let post_check =
            self.ttt_mem
                .forward_with_surprise(graph.domain, &global_encoded.key, 0.25);
        if let Some(loss) = calibrate_with_loss {
            self.crc.online_update(post_check.surprise, loss, None);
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
            slots: oracle_res.slots.clone(),
            reasoning_steps: oracle_res.reasoning_steps.clone(),
            template_text: oracle_res.text.clone(),
            verified_by_oracle: true,
            confidence: 0.99,
            updated_at: ts,
        }
    }

    fn store_oracle_skeleton(
        &mut self,
        graph: &QueryGraph,
        sem: &ParsedSemantics,
        phase: &[f32],
        latent: &[f32],
        oracle_res: &OracleResult,
    ) {
        let skel = Self::build_skeleton(graph.domain, &graph.intent_signature, sem, oracle_res);
        self.decoder.upsert_skeleton(
            &graph.intent_signature,
            graph.domain,
            phase,
            latent,
            skel,
            sem,
        );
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
        }
    }

    /// Return most recent query execution traces capped at `limit`.
    pub fn recent_traces(&self, limit: usize) -> Vec<QueryTrace> {
        self.recent_traces.iter().take(limit).cloned().collect()
    }

    /// Run live FHRR polarity orthogonality and analogical transfer diagnostics.
    pub fn run_algebra_diagnostics(&mut self, query_a: &str, query_b: &str) -> AnalogyDiagnostics {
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

    /// Atomically persist engine state to disk via `CheckpointStore`.
    pub fn save_checkpoint(&mut self) -> EdkvmResult<CheckpointSaveSummary> {
        let saved_at = current_epoch_ms();
        let payload = FullCheckpointPayload {
            version: 1,
            saved_at,
            config: self.config.clone(),
            fhrr: self.encoder.serialize(),
            ttt: self.ttt_mem.serialize(),
            sheaf: self.sheaf.serialize(),
            crc: self.crc.serialize(),
            dual_track: self.decoder.serialize(),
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
        self.last_checkpoint_at = Some(saved_at);
        Ok(CheckpointSaveSummary {
            saved_path,
            saved_at,
        })
    }

    /// Reload persisted manifold checkpoint if present.
    pub fn load_checkpoint(&mut self) -> EdkvmResult<bool> {
        let Some(raw) = self
            .store
            .load_json(&self.config.data_dir, "checkpoint.json")?
        else {
            return Ok(false);
        };
        let payload: FullCheckpointPayload = serde_json::from_value(raw).map_err(|err| {
            crate::domain::EdkvmError::PersistenceFailure(format!(
                "corrupted checkpoint structure: {err}"
            ))
        })?;
        if payload.version != 1 {
            return Ok(false);
        }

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
        self.total_queries = payload.telemetry.total_queries;
        self.path_a_count = payload.telemetry.path_a_count;
        self.path_b_count = payload.telemetry.path_b_count;
        self.path_c_count = payload.telemetry.path_c_count;
        self.total_prompt_tokens_est = payload.telemetry.total_prompt_tokens_est;
        self.total_oracle_tokens_used = payload.telemetry.total_oracle_tokens_used;
        self.rolling_intels = payload.telemetry.rolling_intels.into_iter().collect();
        self.shadow_audit_count = payload.telemetry.shadow_audit_count;
        self.total_latency_ms = payload.telemetry.total_latency_ms;
        self.last_checkpoint_at = Some(payload.saved_at);
        Ok(true)
    }
}

struct OracleProviderProxy;
impl OracleProviderProxy {
    const fn mock() -> crate::domain::OracleProvider {
        crate::domain::OracleProvider::Mock
    }
}
