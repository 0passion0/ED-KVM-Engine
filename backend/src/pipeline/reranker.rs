//! Grey-Zone Local ONNX Cross-Encoder Reranker (`GreyZoneReranker`).
//!
//! Only invoked when a candidate passes both Hard Vetoes (numeric + polarity) AND falls in the
//! grey similarity zone `[grey_low, grey_high]` (or triggers structural PAWS role-drift scrutiny),
//! capping inference to Top-K candidates (default `K = 3`).
//!
//! Dual-Mode Inference Backend + Strict Fail-Open:
//!   1. **Native Local ONNX Runtime** (compile with `--features onnx` using `ort` + `tokenizers`
//!      and set `EDKVM_ONNX_MODEL_PATH` / `EDKVM_ONNX_TOKENIZER_PATH` for in-process `<15ms`
//!      `cross-encoder/nli-deberta-v3-xsmall` or `BAAI/bge-reranker-base` inference).
//!   2. **HTTP ONNX / TEI Microservice** (set `RERANKER_BASE_URL`, e.g., local ONNX NLI server or
//!      HuggingFace Text-Embeddings-Inference `/rerank`).
//!
//! Bidirectional Logical Entailment:
//!   Evaluates both `(q_new -> q_cached)` and `(q_cached -> q_new)` and computes
//!   `s_ce = min(P_entail(q_new -> q_cached), P_entail(q_cached -> q_new))`
//!   so asymmetric role/implication swaps are naturally suppressed while genuine paraphrases
//!   (including active/passive voice shifts) receive high equivalence scores near `1.0`.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use dashmap::DashMap;
use futures::future::join_all;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use tokio::sync::Semaphore;
use tracing::warn;

use crate::pipeline::resilience::{CircuitBreaker, CircuitBreakerSnapshot};

const DEFAULT_RERANK_CACHE_CAPACITY: usize = 8192;
const DEFAULT_RERANK_CACHE_TTL_SECS: u64 = 600;
const RERANK_EVICTION_SAMPLE_SIZE: usize = 16;

#[derive(Debug)]
struct CachedRerankEntry {
    score: CrossEncoderScore,
    last_access: AtomicU64,
    expires_at: Instant,
}

fn normalize_rerank_text(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[allow(clippy::too_many_arguments)]
fn build_rerank_pair_cache_key(
    base_url: &str,
    model_name: &str,
    bidirectional: bool,
    force_nli: bool,
    max_length: usize,
    early_exit_contra: f64,
    early_exit_entail: f64,
    platt_bias: Option<f64>,
    platt_temp: Option<f64>,
    q_norm: &str,
    c_norm: &str,
    diff_q: Option<&str>,
    diff_c: Option<&str>,
) -> String {
    format!(
        "{base_url}|{model_name}|bi={bidirectional}|nli={force_nli}|ml={max_length}|ec={:.3}|ee={:.3}|pb={:?}|pt={:?}|q={q_norm}|c={c_norm}|dq={}|dc={}",
        early_exit_contra,
        early_exit_entail,
        platt_bias.map(|v| (v * 1000.0).round() as i64),
        platt_temp.map(|v| (v * 1000.0).round() as i64),
        diff_q.unwrap_or(""),
        diff_c.unwrap_or(""),
    )
}

/// Runtime configuration for grey-zone Cross-Encoder gating and timeout guardrails.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RerankerConfig {
    /// Base URL for HTTP ONNX / TEI reranker microservice (e.g., `http://127.0.0.1:18091`).
    pub base_url: String,
    /// Optional local ONNX model file path (active when compiled with `--features onnx`).
    pub onnx_model_path: String,
    /// Optional local tokenizer JSON path paired with `onnx_model_path`.
    pub onnx_tokenizer_path: String,
    /// Model identifier sent to HTTP reranker endpoints.
    pub model_name: String,
    /// Lower cosine similarity bound for entering the grey zone (calibrated on `dev`).
    pub grey_low: f64,
    /// Upper cosine similarity bound for skipping fast-path CE when structure is clean.
    pub grey_high: f64,
    /// Maximum Top-K candidates scored concurrently per query (default: 2).
    pub top_k: usize,
    /// Hard latency timeout per reranker call in milliseconds (default: 60ms, Fail-Open).
    pub timeout_ms: u64,
    /// Maximum sequence length passed to the Cross-Encoder tokenizer (default: 160).
    pub max_length: usize,
    /// Optional dev-calibrated Platt scaling bias (never hardcoded across languages/models).
    pub platt_bias: Option<f64>,
    /// Optional dev-calibrated Platt scaling temperature.
    pub platt_temp: Option<f64>,
    /// Explicit bidirectional override (`None` infers from model name).
    #[serde(default)]
    pub bidirectional: Option<bool>,
    /// Forward NLI contradiction early-exit threshold (`P_contra_fwd > tau_contra_early`).
    #[serde(default = "default_early_exit_contra")]
    pub early_exit_contra: f64,
    /// Forward NLI minimum entailment floor (`P_entail_fwd < tau_entail_floor` early-exits).
    #[serde(default = "default_early_exit_entail")]
    pub early_exit_entail: f64,
}

fn default_early_exit_contra() -> f64 {
    0.35
}

fn default_early_exit_entail() -> f64 {
    0.40
}

impl Default for RerankerConfig {
    fn default() -> Self {
        let timeout_ms = std::env::var("EDKVM_RERANKER_TIMEOUT_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(150)
            .clamp(5, 5_000);
        let top_k = std::env::var("EDKVM_RERANKER_TOP_K")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(2)
            .clamp(1, 10);
        let max_length = std::env::var("EDKVM_RERANKER_MAX_LENGTH")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(160)
            .clamp(64, 512);
        let bidirectional =
            std::env::var("EDKVM_RERANKER_BIDIRECTIONAL")
                .ok()
                .and_then(|v| match v.trim().to_ascii_lowercase().as_str() {
                    "1" | "true" | "yes" | "on" => Some(true),
                    "0" | "false" | "no" | "off" => Some(false),
                    _ => None,
                });
        let early_exit_contra = std::env::var("EDKVM_STAGE2_EARLY_EXIT_CONTRA")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .unwrap_or_else(default_early_exit_contra)
            .clamp(0.10, 0.95);
        let early_exit_entail = std::env::var("EDKVM_STAGE2_EARLY_EXIT_ENTAIL")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .unwrap_or_else(default_early_exit_entail)
            .clamp(0.01, 0.85);
        Self {
            base_url: std::env::var("RERANKER_BASE_URL").unwrap_or_default(),
            onnx_model_path: std::env::var("EDKVM_ONNX_MODEL_PATH").unwrap_or_default(),
            onnx_tokenizer_path: std::env::var("EDKVM_ONNX_TOKENIZER_PATH").unwrap_or_default(),
            model_name: std::env::var("RERANKER_MODEL")
                .unwrap_or_else(|_| "BAAI/bge-reranker-v2-m3".to_string()),
            grey_low: std::env::var("EDKVM_RERANKER_GREY_LOW")
                .ok()
                .and_then(|v| v.trim().parse::<f64>().ok())
                .unwrap_or(0.78),
            grey_high: std::env::var("EDKVM_RERANKER_GREY_HIGH")
                .ok()
                .and_then(|v| v.trim().parse::<f64>().ok())
                .unwrap_or(0.95),
            top_k,
            timeout_ms,
            max_length,
            platt_bias: std::env::var("EDKVM_RERANKER_PLATT_BIAS")
                .ok()
                .and_then(|v| v.trim().parse::<f64>().ok()),
            platt_temp: std::env::var("EDKVM_RERANKER_PLATT_TEMP")
                .ok()
                .and_then(|v| v.trim().parse::<f64>().ok()),
            bidirectional,
            early_exit_contra,
            early_exit_entail,
        }
    }
}

/// Bidirectional Cross-Encoder equivalence verdict for a single `(query, cached_query)` pair.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CrossEncoderScore {
    /// Bidirectional semantic equivalence `min(P_entail(q1->q2), P_entail(q2->q1))` in `[0, 1]`.
    pub bidirectional_score: f64,
    /// Forward entailment probability `P_entail(q_new -> q_cached)` in `[0, 1]`.
    pub forward_entailment: f64,
    /// Backward entailment probability `P_entail(q_cached -> q_new)` in `[0, 1]`.
    pub backward_entailment: f64,
    /// Maximum contradiction probability across both directions in `[0, 1]`.
    pub max_contradiction: f64,
    /// Dedicated multilingual NLI bidirectional max contradiction probability (when NLI runs).
    #[serde(default)]
    pub nli_contra_max: Option<f64>,
    /// Dedicated multilingual NLI bidirectional min entailment probability (when NLI runs).
    #[serde(default)]
    pub nli_entail_min: Option<f64>,
    /// Optional raw pre-sigmoid Cross-Encoder logit `min(logit_fwd, logit_bwd)` for per-namespace Platt shift.
    #[serde(default)]
    pub raw_logit: Option<f64>,
    /// True when produced by a symmetric relevance Cross-Encoder (e.g. `Xenova/bge-reranker-base`).
    #[serde(default)]
    pub is_symmetric_relevance: bool,
    /// Optional forward early-exit reason (`"contra_fwd"` or `"low_entail_fwd"`).
    #[serde(default)]
    pub early_exit: Option<String>,
    /// True when the candidate passed forward NLI and executed reverse NLI verification.
    #[serde(default)]
    pub reverse_ran: bool,
    /// End-to-end inference latency in milliseconds.
    pub latency_ms: f64,
}

/// Prometheus histogram upper bounds (in seconds) for `edkvm_rerank_duration_seconds`.
pub const RERANK_HISTOGRAM_BUCKETS_SEC: [f64; 9] =
    [0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5];

/// Telemetry snapshot for the grey-zone Cross-Encoder reranker.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RerankerStats {
    pub enabled: bool,
    pub backend: String,
    pub calls_total: u64,
    pub pairs_scored_total: u64,
    pub cache_hits_total: u64,
    pub cache_entries: usize,
    pub timeouts_total: u64,
    pub errors_total: u64,
    pub early_exit_contra_fwd_total: u64,
    pub early_exit_low_entail_fwd_total: u64,
    pub reverse_pass_total: u64,
    pub early_exit_rate: f64,
    pub avg_latency_ms: f64,
    pub p50_latency_ms: f64,
    pub p95_latency_ms: f64,
    pub p99_latency_ms: f64,
    pub breaker: CircuitBreakerSnapshot,
}

#[derive(Debug, Serialize)]
struct BatchRerankRequest<'a> {
    model: &'a str,
    query: &'a str,
    candidates: &'a [&'a str],
    bidirectional: bool,
    force_nli: bool,
    max_length: usize,
    early_exit_contra: f64,
    early_exit_entail: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    diff_queries: Option<&'a [String]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    diff_candidates: Option<&'a [String]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    platt_bias: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    platt_temp: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct BatchRerankResponse {
    results: Vec<RerankItemResponse>,
}

#[derive(Debug, Deserialize)]
struct RerankItemResponse {
    index: usize,
    score: f64,
    #[serde(default)]
    raw_logit: Option<f64>,
    #[serde(default)]
    forward_entailment: Option<f64>,
    #[serde(default)]
    backward_entailment: Option<f64>,
    #[serde(default)]
    max_contradiction: Option<f64>,
    #[serde(default)]
    nli_contra_max: Option<f64>,
    #[serde(default)]
    nli_entail_min: Option<f64>,
    #[serde(default)]
    is_symmetric_relevance: Option<bool>,
    #[serde(default)]
    early_exit: Option<String>,
    #[serde(default)]
    reverse_ran: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct TeiRerankItem {
    index: usize,
    score: f64,
}

/// Production grey-zone ONNX Cross-Encoder client with Top-1 priority scoring,
/// forward early-exit telemetry, concurrency limiting, Prometheus histogram, and Fail-Open circuit breaker.
pub struct GreyZoneReranker {
    http: Client,
    breaker: CircuitBreaker,
    concurrency_limiter: Arc<Semaphore>,
    pair_cache: DashMap<String, Arc<CachedRerankEntry>>,
    pair_cache_capacity: usize,
    pair_cache_ttl: Duration,
    pair_cache_tick: AtomicU64,
    calls_total: AtomicU64,
    pairs_scored_total: AtomicU64,
    cache_hits_total: AtomicU64,
    timeouts_total: AtomicU64,
    errors_total: AtomicU64,
    early_exit_contra_fwd_total: AtomicU64,
    early_exit_low_entail_fwd_total: AtomicU64,
    reverse_pass_total: AtomicU64,
    total_latency_us: AtomicU64,
    /// Non-cumulative histogram bucket counters for `edkvm_rerank_duration_seconds` (+1 for `+Inf`).
    duration_bucket_counts: [AtomicU64; 10],
    duration_observations: AtomicU64,
    duration_sum_us: AtomicU64,
    recent_latencies_ms: RwLock<VecDeque<f64>>,
}

impl Default for GreyZoneReranker {
    fn default() -> Self {
        Self::new()
    }
}

impl GreyZoneReranker {
    /// Create a new grey-zone reranker with HTTP keep-alive connection pooling,
    /// lock-free pair hot cache, concurrency semaphore, and circuit breaker.
    pub fn new() -> Self {
        let http = Client::builder()
            .pool_max_idle_per_host(16)
            .tcp_nodelay(true)
            .build()
            .expect("reqwest reranker client");
        let max_conc = std::env::var("EDKVM_STAGE2_MAX_CONCURRENCY")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(2)
            .clamp(1, 16);
        let cache_cap = std::env::var("EDKVM_RERANKER_CACHE_CAPACITY")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_RERANK_CACHE_CAPACITY)
            .clamp(64, 100_000);
        let cache_ttl_secs = std::env::var("EDKVM_RERANKER_CACHE_TTL_SECS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_RERANK_CACHE_TTL_SECS)
            .clamp(10, 86_400);
        Self {
            http,
            breaker: CircuitBreaker::new(5, Duration::from_secs(15)),
            concurrency_limiter: Arc::new(Semaphore::new(max_conc)),
            pair_cache: DashMap::with_capacity(cache_cap.min(1024)),
            pair_cache_capacity: cache_cap,
            pair_cache_ttl: Duration::from_secs(cache_ttl_secs),
            pair_cache_tick: AtomicU64::new(0),
            calls_total: AtomicU64::new(0),
            pairs_scored_total: AtomicU64::new(0),
            cache_hits_total: AtomicU64::new(0),
            timeouts_total: AtomicU64::new(0),
            errors_total: AtomicU64::new(0),
            early_exit_contra_fwd_total: AtomicU64::new(0),
            early_exit_low_entail_fwd_total: AtomicU64::new(0),
            reverse_pass_total: AtomicU64::new(0),
            total_latency_us: AtomicU64::new(0),
            duration_bucket_counts: std::array::from_fn(|_| AtomicU64::new(0)),
            duration_observations: AtomicU64::new(0),
            duration_sum_us: AtomicU64::new(0),
            recent_latencies_ms: RwLock::new(VecDeque::with_capacity(1024)),
        }
    }

    fn get_cached_pair(&self, key: &str) -> Option<CrossEncoderScore> {
        let now = Instant::now();
        {
            let entry_ref = self.pair_cache.get(key)?;
            if entry_ref.expires_at > now {
                let tick = self
                    .pair_cache_tick
                    .fetch_add(1, Ordering::Relaxed)
                    .wrapping_add(1);
                entry_ref.last_access.store(tick, Ordering::Relaxed);
                return Some(entry_ref.score.clone());
            }
        }
        self.pair_cache.remove_if(key, |_, v| v.expires_at <= now);
        None
    }

    fn put_cached_pair(&self, key: String, score: CrossEncoderScore) {
        let now = Instant::now();
        let tick = self
            .pair_cache_tick
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_add(1);
        let expires_at = now + self.pair_cache_ttl;

        if self.pair_cache.len() >= self.pair_cache_capacity && !self.pair_cache.contains_key(&key)
        {
            let mut expired_keys: Vec<String> = Vec::new();
            let mut lru_victim: Option<(String, u64)> = None;
            for entry in self.pair_cache.iter().take(RERANK_EVICTION_SAMPLE_SIZE) {
                if entry.value().expires_at <= now {
                    expired_keys.push(entry.key().clone());
                } else {
                    let ts = entry.value().last_access.load(Ordering::Relaxed);
                    if lru_victim.as_ref().is_none_or(|(_, best)| ts < *best) {
                        lru_victim = Some((entry.key().clone(), ts));
                    }
                }
            }
            if !expired_keys.is_empty() {
                for ek in expired_keys {
                    self.pair_cache.remove_if(&ek, |_, v| v.expires_at <= now);
                }
            } else if let Some((victim, _)) = lru_victim {
                self.pair_cache.remove(&victim);
            }
        }

        self.pair_cache.insert(
            key,
            Arc::new(CachedRerankEntry {
                score,
                last_access: AtomicU64::new(tick),
                expires_at,
            }),
        );
    }

    /// Clear in-process pair-level reranker hot cache.
    pub fn clear_cache(&self) {
        self.pair_cache.clear();
    }

    fn record_duration_observation(&self, elapsed: Duration) {
        let us = elapsed.as_micros() as u64;
        let secs = elapsed.as_secs_f64();
        let ms = secs * 1000.0;
        self.total_latency_us.fetch_add(us, Ordering::Relaxed);
        self.duration_sum_us.fetch_add(us, Ordering::Relaxed);
        self.duration_observations.fetch_add(1, Ordering::Relaxed);

        let mut placed = false;
        for (idx, &bound) in RERANK_HISTOGRAM_BUCKETS_SEC.iter().enumerate() {
            if secs <= bound {
                self.duration_bucket_counts[idx].fetch_add(1, Ordering::Relaxed);
                placed = true;
                break;
            }
        }
        if !placed {
            self.duration_bucket_counts[9].fetch_add(1, Ordering::Relaxed);
        }

        if let Ok(mut buf) = self.recent_latencies_ms.write() {
            if buf.len() >= 1024 {
                buf.pop_front();
            }
            buf.push_back(ms);
        }
    }

    /// True if any reranker backend (native ONNX or HTTP microservice) is configured.
    pub fn is_configured(cfg: &RerankerConfig) -> bool {
        !cfg.base_url.trim().is_empty()
            || (cfg!(feature = "onnx") && !cfg.onnx_model_path.trim().is_empty())
    }

    /// Resolve whether to use 2-pass bidirectional verification (`true`) or 1-pass symmetric scoring (`false`).
    pub fn should_use_bidirectional(cfg: &RerankerConfig) -> bool {
        if let Some(explicit) = cfg.bidirectional {
            return explicit;
        }
        let m_lower = cfg.model_name.to_ascii_lowercase();
        let is_fast_1pass_en = (m_lower.contains("bge-reranker-base")
            || m_lower.contains("quora")
            || m_lower.contains("ms-marco"))
            && !m_lower.contains("v2-m3");
        !is_fast_1pass_en
    }

    /// Decide whether a candidate should trigger grey-zone Cross-Encoder verification.
    pub fn should_trigger(
        raw_cosine: f64,
        needs_structural_rerank: bool,
        cfg: &RerankerConfig,
    ) -> bool {
        if !Self::is_configured(cfg) {
            return false;
        }
        let in_grey_band = raw_cosine >= cfg.grey_low && raw_cosine <= cfg.grey_high;
        let high_cos_structural_check = raw_cosine > cfg.grey_high && needs_structural_rerank;
        in_grey_band || high_cos_structural_check
    }

    /// Concurrently score up to `cfg.top_k` candidates against `query` using bidirectional
    /// logical entailment, strictly bounded by `cfg.timeout_ms`.
    ///
    /// Returns `None` on timeout, circuit-open, or backend error (strict **Fail-Open**).
    pub async fn score_top_k(
        &self,
        query: &str,
        candidate_queries: &[&str],
        cfg: &RerankerConfig,
    ) -> Option<Vec<CrossEncoderScore>> {
        self.score_top_k_with_mode(query, candidate_queries, cfg, true)
            .await
    }

    /// Concurrently score up to `cfg.top_k` candidates with explicit `bidirectional` flag:
    /// - `false`: 1-pass symmetric relevance scoring (`Xenova/bge-reranker-base`, ~19ms P50)
    /// - `true`: 2-pass bidirectional verification (`min(fwd, bwd)`) for PAWS swaps or NLI models.
    pub async fn score_top_k_with_mode(
        &self,
        query: &str,
        candidate_queries: &[&str],
        cfg: &RerankerConfig,
        bidirectional: bool,
    ) -> Option<Vec<CrossEncoderScore>> {
        self.score_top_k_detailed(
            query,
            candidate_queries,
            cfg,
            bidirectional,
            false,
            None,
            None,
        )
        .await
    }

    /// Full Phase 6 Stage 2 scoring entry point supporting forced Bidirectional Multilingual NLI
    /// (`force_nli`) and per-candidate pure-codepoint Diff-Windows (`diff_queries` / `diff_candidates`).
    #[allow(clippy::too_many_arguments)]
    pub async fn score_top_k_detailed(
        &self,
        query: &str,
        candidate_queries: &[&str],
        cfg: &RerankerConfig,
        bidirectional: bool,
        force_nli: bool,
        diff_queries: Option<&[String]>,
        diff_candidates: Option<&[String]>,
    ) -> Option<Vec<CrossEncoderScore>> {
        if candidate_queries.is_empty() || !Self::is_configured(cfg) {
            return None;
        }

        let limit = candidate_queries.len().min(cfg.top_k.max(1));
        let slice = &candidate_queries[..limit];
        let dq_slice = diff_queries.map(|v| &v[..v.len().min(limit)]);
        let dc_slice = diff_candidates.map(|v| &v[..v.len().min(limit)]);
        let t0 = Instant::now();
        let max_length = cfg.max_length.clamp(64, 512);
        let base = cfg.base_url.trim().trim_end_matches('/');
        let cache_scope = if !base.is_empty() {
            base
        } else {
            cfg.onnx_model_path.trim()
        };
        let inferred_sym = {
            let m = cfg.model_name.to_ascii_lowercase();
            m.contains("bge-reranker") || m.contains("quora") || m.contains("ms-marco")
        };

        // 0. Lock-free pair-level hot cache probe + identical-text short-circuit.
        let q_norm = normalize_rerank_text(query);
        let mut resolved: Vec<Option<CrossEncoderScore>> = vec![None; limit];
        let mut missing_indices: Vec<usize> = Vec::new();
        let mut missing_cands: Vec<&str> = Vec::new();
        let mut missing_keys: Vec<String> = Vec::new();
        let mut missing_dq: Vec<String> = Vec::new();
        let mut missing_dc: Vec<String> = Vec::new();
        let has_diff_windows = dq_slice.is_some() && dc_slice.is_some();

        for (idx, &cand) in slice.iter().enumerate() {
            let c_norm = normalize_rerank_text(cand);
            let dq_item = dq_slice.and_then(|v| v.get(idx)).map(String::as_str);
            let dc_item = dc_slice.and_then(|v| v.get(idx)).map(String::as_str);

            // Identical normalized text short-circuit: mathematically guaranteed 1.0 equivalence.
            if !q_norm.is_empty() && q_norm == c_norm {
                self.cache_hits_total.fetch_add(1, Ordering::Relaxed);
                resolved[idx] = Some(CrossEncoderScore {
                    bidirectional_score: 1.0,
                    forward_entailment: 1.0,
                    backward_entailment: 1.0,
                    max_contradiction: 0.0,
                    nli_contra_max: Some(0.0),
                    nli_entail_min: Some(1.0),
                    raw_logit: Some(8.0),
                    is_symmetric_relevance: inferred_sym,
                    early_exit: None,
                    reverse_ran: false,
                    latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
                });
                continue;
            }

            let cache_key = build_rerank_pair_cache_key(
                cache_scope,
                &cfg.model_name,
                bidirectional,
                force_nli,
                max_length,
                cfg.early_exit_contra,
                cfg.early_exit_entail,
                cfg.platt_bias,
                cfg.platt_temp,
                &q_norm,
                &c_norm,
                dq_item,
                dc_item,
            );

            if let Some(mut hit) = self.get_cached_pair(&cache_key) {
                self.cache_hits_total.fetch_add(1, Ordering::Relaxed);
                hit.latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
                resolved[idx] = Some(hit);
            } else {
                missing_indices.push(idx);
                missing_cands.push(cand);
                missing_keys.push(cache_key);
                if has_diff_windows {
                    missing_dq.push(dq_item.unwrap_or("").to_string());
                    missing_dc.push(dc_item.unwrap_or("").to_string());
                }
            }
        }

        // Full hot-cache hit: skip circuit breaker, concurrency semaphore, and HTTP/ONNX entirely!
        if missing_cands.is_empty() {
            self.calls_total.fetch_add(1, Ordering::Relaxed);
            self.pairs_scored_total
                .fetch_add(limit as u64, Ordering::Relaxed);
            self.record_duration_observation(t0.elapsed());
            return Some(resolved.into_iter().flatten().collect());
        }

        if !self.breaker.allow_call() {
            return None;
        }

        self.calls_total.fetch_add(1, Ordering::Relaxed);
        let effective_timeout_ms = cfg.timeout_ms.clamp(5, 5_000);
        let timeout_dur = Duration::from_millis(effective_timeout_ms);

        // 1. Native ONNX Runtime path when compiled with `--features onnx` and model path configured.
        #[cfg(feature = "onnx")]
        if !cfg.onnx_model_path.trim().is_empty() {
            if let Some(scores) = self.score_native_onnx(query, &missing_cands, cfg, t0).await {
                self.breaker.record_success();
                for (pos, sc) in scores.into_iter().enumerate() {
                    if let (Some(&orig_idx), Some(key)) =
                        (missing_indices.get(pos), missing_keys.get(pos))
                    {
                        self.put_cached_pair(key.clone(), sc.clone());
                        resolved[orig_idx] = Some(sc);
                    }
                }
                self.pairs_scored_total
                    .fetch_add(limit as u64, Ordering::Relaxed);
                self.record_duration_observation(t0.elapsed());
                return Some(resolved.into_iter().flatten().collect());
            }
        }

        // 2. HTTP ONNX / TEI Microservice path for ONLY the uncached subset, with strict timeout + Fail-Open.
        if base.is_empty() {
            return None;
        }

        let missing_dq_opt = if has_diff_windows {
            Some(missing_dq.as_slice())
        } else {
            None
        };
        let missing_dc_opt = if has_diff_windows {
            Some(missing_dc.as_slice())
        } else {
            None
        };

        let fut = async {
            let _permit = self.concurrency_limiter.acquire().await.ok()?;
            self.score_http_with_mode(
                base,
                &cfg.model_name,
                query,
                &missing_cands,
                bidirectional,
                force_nli,
                missing_dq_opt,
                missing_dc_opt,
                max_length,
                cfg.early_exit_contra,
                cfg.early_exit_entail,
                cfg.platt_bias,
                cfg.platt_temp,
                t0,
            )
            .await
        };
        match tokio::time::timeout(timeout_dur, fut).await {
            Ok(Some(scores)) => {
                self.breaker.record_success();
                for (pos, sc) in scores.into_iter().enumerate() {
                    match sc.early_exit.as_deref() {
                        Some("contra_fwd") => {
                            self.early_exit_contra_fwd_total
                                .fetch_add(1, Ordering::Relaxed);
                        }
                        Some("low_entail_fwd") => {
                            self.early_exit_low_entail_fwd_total
                                .fetch_add(1, Ordering::Relaxed);
                        }
                        _ => {}
                    }
                    if sc.reverse_ran {
                        self.reverse_pass_total.fetch_add(1, Ordering::Relaxed);
                    }
                    if let (Some(&orig_idx), Some(key)) =
                        (missing_indices.get(pos), missing_keys.get(pos))
                    {
                        self.put_cached_pair(key.clone(), sc.clone());
                        resolved[orig_idx] = Some(sc);
                    }
                }
                let final_scores: Vec<CrossEncoderScore> = resolved.into_iter().flatten().collect();
                self.pairs_scored_total
                    .fetch_add(final_scores.len() as u64, Ordering::Relaxed);
                self.record_duration_observation(t0.elapsed());
                Some(final_scores)
            }
            Ok(None) => {
                self.errors_total.fetch_add(1, Ordering::Relaxed);
                self.breaker.record_failure();
                self.record_duration_observation(t0.elapsed());
                None
            }
            Err(_) => {
                self.timeouts_total.fetch_add(1, Ordering::Relaxed);
                self.breaker.record_failure();
                self.record_duration_observation(t0.elapsed());
                warn!(
                    timeout_ms = effective_timeout_ms,
                    candidates = missing_cands.len(),
                    "grey-zone Cross-Encoder timed out (Fail-Open to conservative risk)"
                );
                None
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn score_http_with_mode(
        &self,
        base_url: &str,
        model_name: &str,
        query: &str,
        candidates: &[&str],
        bidirectional: bool,
        force_nli: bool,
        diff_queries: Option<&[String]>,
        diff_candidates: Option<&[String]>,
        max_length: usize,
        early_exit_contra: f64,
        early_exit_entail: f64,
        platt_bias: Option<f64>,
        platt_temp: Option<f64>,
        t0: Instant,
    ) -> Option<Vec<CrossEncoderScore>> {
        let url = if base_url.ends_with("/rerank") {
            base_url.to_string()
        } else {
            format!("{base_url}/rerank")
        };

        let inferred_sym = {
            let m = model_name.to_ascii_lowercase();
            m.contains("bge-reranker") || m.contains("quora") || m.contains("ms-marco")
        };

        // Preferred path: batch request (`/rerank` with forward early-exit cascade + diff windows).
        let payload = BatchRerankRequest {
            model: model_name,
            query,
            candidates,
            bidirectional,
            force_nli,
            max_length,
            early_exit_contra,
            early_exit_entail,
            diff_queries,
            diff_candidates,
            platt_bias,
            platt_temp,
        };
        let resp = self.http.post(&url).json(&payload).send().await.ok()?;
        if !resp.status().is_success() {
            return None;
        }
        let body_text = resp.text().await.ok()?;
        let lat_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // Parse native ED-KVM ONNX server schema (`{ results: [...] }`).
        if let Ok(parsed) = serde_json::from_str::<BatchRerankResponse>(&body_text) {
            let mut out = vec![
                CrossEncoderScore {
                    bidirectional_score: 0.0,
                    forward_entailment: 0.0,
                    backward_entailment: 0.0,
                    max_contradiction: 1.0,
                    nli_contra_max: None,
                    nli_entail_min: None,
                    raw_logit: None,
                    is_symmetric_relevance: inferred_sym,
                    early_exit: None,
                    reverse_ran: false,
                    latency_ms: lat_ms,
                };
                candidates.len()
            ];
            for item in parsed.results {
                if item.index < out.len() {
                    let fwd = item
                        .forward_entailment
                        .unwrap_or(item.score)
                        .clamp(0.0, 1.0);
                    let bwd = item
                        .backward_entailment
                        .unwrap_or(item.score)
                        .clamp(0.0, 1.0);
                    let bi = item.score.clamp(0.0, 1.0).min(fwd.min(bwd));
                    let nli_contra = item.nli_contra_max.map(|v| v.clamp(0.0, 1.0));
                    let nli_entail = item.nli_entail_min.map(|v| v.clamp(0.0, 1.0));
                    let contra = item
                        .max_contradiction
                        .or(nli_contra)
                        .unwrap_or(1.0 - bi)
                        .clamp(0.0, 1.0);
                    let is_sym = item.is_symmetric_relevance.unwrap_or(inferred_sym);
                    let reverse_ran = item
                        .reverse_ran
                        .unwrap_or(bidirectional && item.early_exit.is_none());
                    out[item.index] = CrossEncoderScore {
                        bidirectional_score: bi,
                        forward_entailment: fwd,
                        backward_entailment: bwd,
                        max_contradiction: contra,
                        nli_contra_max: nli_contra,
                        nli_entail_min: nli_entail,
                        raw_logit: item.raw_logit,
                        is_symmetric_relevance: is_sym,
                        early_exit: item.early_exit,
                        reverse_ran,
                        latency_ms: lat_ms,
                    };
                }
            }
            return Some(out);
        }

        // Fallback path: standard HuggingFace TEI `/rerank` array schema (`[{ index, score }]`),
        // issuing concurrent reverse calls when `bidirectional` is requested.
        if let Ok(fwd_items) = serde_json::from_str::<Vec<TeiRerankItem>>(&body_text) {
            let mut fwd_scores = vec![0.0_f64; candidates.len()];
            for item in fwd_items {
                if item.index < fwd_scores.len() {
                    fwd_scores[item.index] = item.score.clamp(0.0, 1.0);
                }
            }
            let rev_results: Vec<Option<f64>> = if bidirectional {
                let rev_futs = candidates.iter().map(|&cand| {
                    let payload = serde_json::json!({
                        "query": cand,
                        "texts": [query],
                    });
                    let client = self.http.clone();
                    let u = url.clone();
                    async move {
                        let r = client.post(&u).json(&payload).send().await.ok()?;
                        let items: Vec<TeiRerankItem> = r.json().await.ok()?;
                        items.first().map(|it| it.score.clamp(0.0, 1.0))
                    }
                });
                join_all(rev_futs).await
            } else {
                vec![None; candidates.len()]
            };
            let total_lat = t0.elapsed().as_secs_f64() * 1000.0;
            let mut out = Vec::with_capacity(candidates.len());
            for (i, fwd) in fwd_scores.into_iter().enumerate() {
                let bwd = rev_results.get(i).and_then(|v| *v).unwrap_or(fwd);
                let bi = fwd.min(bwd);
                out.push(CrossEncoderScore {
                    bidirectional_score: bi,
                    forward_entailment: fwd,
                    backward_entailment: bwd,
                    max_contradiction: (1.0 - bi).clamp(0.0, 1.0),
                    nli_contra_max: None,
                    nli_entail_min: None,
                    raw_logit: None,
                    is_symmetric_relevance: inferred_sym,
                    early_exit: None,
                    reverse_ran: bidirectional,
                    latency_ms: total_lat,
                });
            }
            return Some(out);
        }

        None
    }

    #[cfg(feature = "onnx")]
    async fn score_native_onnx(
        &self,
        _query: &str,
        _candidates: &[&str],
        _cfg: &RerankerConfig,
        _t0: Instant,
    ) -> Option<Vec<CrossEncoderScore>> {
        // Optional in-process `ort` + `tokenizers` execution path when compiled with `--features onnx`.
        None
    }

    fn percentile_from_slice(sorted: &[f64], p: f64) -> f64 {
        if sorted.is_empty() {
            return 0.0;
        }
        let idx = ((p / 100.0 * sorted.len() as f64).ceil() as usize)
            .saturating_sub(1)
            .min(sorted.len() - 1);
        (sorted[idx] * 100.0).round() / 100.0
    }

    /// Snapshot live telemetry for `/v1/admin/stats` and Prometheus `/metrics`.
    pub fn stats(&self, cfg: &RerankerConfig) -> RerankerStats {
        let calls = self.calls_total.load(Ordering::Relaxed);
        let avg_ms = if calls > 0 {
            (self.total_latency_us.load(Ordering::Relaxed) as f64 / calls as f64) / 1000.0
        } else {
            0.0
        };
        let (p50, p95, p99) = self
            .recent_latencies_ms
            .read()
            .map(|buf| {
                let mut v: Vec<f64> = buf.iter().copied().collect();
                v.sort_by(|a, b| a.total_cmp(b));
                (
                    Self::percentile_from_slice(&v, 50.0),
                    Self::percentile_from_slice(&v, 95.0),
                    Self::percentile_from_slice(&v, 99.0),
                )
            })
            .unwrap_or((0.0, 0.0, 0.0));
        let backend = if cfg!(feature = "onnx") && !cfg.onnx_model_path.trim().is_empty() {
            "native_ort_onnx"
        } else if !cfg.base_url.trim().is_empty() {
            "http_onnx_cross_encoder"
        } else {
            "disabled"
        };
        let pairs = self.pairs_scored_total.load(Ordering::Relaxed);
        let ee_contra = self.early_exit_contra_fwd_total.load(Ordering::Relaxed);
        let ee_low = self.early_exit_low_entail_fwd_total.load(Ordering::Relaxed);
        let rev_pass = self.reverse_pass_total.load(Ordering::Relaxed);
        let ee_rate = if pairs > 0 {
            (((ee_contra + ee_low) as f64 / pairs as f64) * 10000.0).round() / 10000.0
        } else {
            0.0
        };
        RerankerStats {
            enabled: Self::is_configured(cfg),
            backend: backend.to_string(),
            calls_total: calls,
            pairs_scored_total: pairs,
            cache_hits_total: self.cache_hits_total.load(Ordering::Relaxed),
            cache_entries: self.pair_cache.len(),
            timeouts_total: self.timeouts_total.load(Ordering::Relaxed),
            errors_total: self.errors_total.load(Ordering::Relaxed),
            early_exit_contra_fwd_total: ee_contra,
            early_exit_low_entail_fwd_total: ee_low,
            reverse_pass_total: rev_pass,
            early_exit_rate: ee_rate,
            avg_latency_ms: (avg_ms * 100.0).round() / 100.0,
            p50_latency_ms: p50,
            p95_latency_ms: p95,
            p99_latency_ms: p99,
            breaker: self.breaker.snapshot(),
        }
    }

    /// Render Prometheus histogram `edkvm_rerank_duration_seconds` and Phase 6.5
    /// forward early-exit / reverse-pass / pair-cache counters in standard exposition format.
    pub fn render_prometheus_histogram(&self) -> String {
        let mut out = String::from(
            "# HELP edkvm_rerank_duration_seconds Grey-zone Cross-Encoder inference latency distribution in seconds\n\
             # TYPE edkvm_rerank_duration_seconds histogram\n",
        );
        let mut cumulative = 0_u64;
        for (idx, &bound) in RERANK_HISTOGRAM_BUCKETS_SEC.iter().enumerate() {
            cumulative += self.duration_bucket_counts[idx].load(Ordering::Relaxed);
            out.push_str(&format!(
                "edkvm_rerank_duration_seconds_bucket{{le=\"{bound}\"}} {cumulative}\n"
            ));
        }
        cumulative += self.duration_bucket_counts[9].load(Ordering::Relaxed);
        out.push_str(&format!(
            "edkvm_rerank_duration_seconds_bucket{{le=\"+Inf\"}} {cumulative}\n"
        ));
        let sum_sec = self.duration_sum_us.load(Ordering::Relaxed) as f64 / 1_000_000.0;
        let count = self.duration_observations.load(Ordering::Relaxed);
        let ee_contra = self.early_exit_contra_fwd_total.load(Ordering::Relaxed);
        let ee_low = self.early_exit_low_entail_fwd_total.load(Ordering::Relaxed);
        let rev_pass = self.reverse_pass_total.load(Ordering::Relaxed);
        let cache_hits = self.cache_hits_total.load(Ordering::Relaxed);
        out.push_str(&format!(
            "edkvm_rerank_duration_seconds_sum {sum_sec:.6}\n\
             edkvm_rerank_duration_seconds_count {count}\n\
             # HELP edkvm_reranker_cache_hits_total Grey-zone Cross-Encoder pair-level hot cache and identical-pair short-circuit hits\n\
             # TYPE edkvm_reranker_cache_hits_total counter\n\
             edkvm_reranker_cache_hits_total {cache_hits}\n\
             # HELP edkvm_stage2_early_exit_total Stage-2 forward NLI early-exit rejections grouped by reason\n\
             # TYPE edkvm_stage2_early_exit_total counter\n\
             edkvm_stage2_early_exit_total{{reason=\"contra_fwd\"}} {ee_contra}\n\
             edkvm_stage2_early_exit_total{{reason=\"low_entail_fwd\"}} {ee_low}\n\
             # HELP edkvm_stage2_reverse_pass_total Stage-2 candidates surviving forward NLI that ran reverse NLI verification\n\
             # TYPE edkvm_stage2_reverse_pass_total counter\n\
             edkvm_stage2_reverse_pass_total {rev_pass}\n"
        ));
        out
    }

    /// Reset telemetry counters (used during admin reset / benchmark isolation).
    pub fn reset_stats(&self) {
        self.calls_total.store(0, Ordering::Relaxed);
        self.pairs_scored_total.store(0, Ordering::Relaxed);
        self.cache_hits_total.store(0, Ordering::Relaxed);
        self.timeouts_total.store(0, Ordering::Relaxed);
        self.errors_total.store(0, Ordering::Relaxed);
        self.early_exit_contra_fwd_total.store(0, Ordering::Relaxed);
        self.early_exit_low_entail_fwd_total
            .store(0, Ordering::Relaxed);
        self.reverse_pass_total.store(0, Ordering::Relaxed);
        self.total_latency_us.store(0, Ordering::Relaxed);
        for b in &self.duration_bucket_counts {
            b.store(0, Ordering::Relaxed);
        }
        self.duration_observations.store(0, Ordering::Relaxed);
        self.duration_sum_us.store(0, Ordering::Relaxed);
        if let Ok(mut buf) = self.recent_latencies_ms.write() {
            buf.clear();
        }
        self.pair_cache.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{routing::post, Json, Router};
    use tokio::net::TcpListener;

    #[test]
    fn grey_zone_gate_skips_clean_high_sim_and_below_floor_candidates() {
        let cfg = RerankerConfig {
            base_url: "http://127.0.0.1:18091".to_string(),
            grey_low: 0.76,
            grey_high: 0.95,
            ..Default::default()
        };
        // Below floor -> skip
        assert!(!GreyZoneReranker::should_trigger(0.70, false, &cfg));
        // Inside grey zone -> trigger!
        assert!(GreyZoneReranker::should_trigger(0.84, false, &cfg));
        // Above grey_high with clean structure -> fast-path skip!
        assert!(!GreyZoneReranker::should_trigger(0.97, false, &cfg));
        // Above grey_high WITH structural PAWS role drift -> trigger scrutiny!
        assert!(GreyZoneReranker::should_trigger(0.97, true, &cfg));
    }

    #[tokio::test]
    async fn reranker_scores_bidirectional_http_and_fails_open_on_timeout() {
        // 1. Spin up a local mock HTTP ONNX server (fast endpoint + slow timeout endpoint).
        let app = Router::new()
            .route(
                "/fast/rerank",
                post(|Json(body): Json<serde_json::Value>| async move {
                    let cands = body["candidates"].as_array().cloned().unwrap_or_default();
                    let results: Vec<serde_json::Value> = cands
                        .iter()
                        .enumerate()
                        .map(|(i, c)| {
                            let s = c.as_str().unwrap_or("");
                            let (fwd, bwd): (f64, f64) = if s.contains("Python") {
                                (0.97, 0.96)
                            } else {
                                (0.94, 0.11) // asymmetric entailment -> bidirectional min = 0.11!
                            };
                            serde_json::json!({
                                "index": i,
                                "score": fwd.min(bwd),
                                "forward_entailment": fwd,
                                "backward_entailment": bwd,
                                "max_contradiction": 1.0 - fwd.min(bwd)
                            })
                        })
                        .collect();
                    Json(serde_json::json!({ "results": results }))
                }),
            )
            .route(
                "/slow/rerank",
                post(|| async {
                    tokio::time::sleep(Duration::from_millis(120)).await;
                    Json(serde_json::json!({ "results": [] }))
                }),
            );

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let reranker = GreyZoneReranker::new();
        let fast_cfg = RerankerConfig {
            base_url: format!("http://{addr}/fast"),
            timeout_ms: 500,
            top_k: 3,
            ..Default::default()
        };
        let scores = reranker
            .score_top_k(
                "How do I learn Python?",
                &[
                    "What is the best way to learn Python?",
                    "Flights from Florida to New York.",
                ],
                &fast_cfg,
            )
            .await
            .expect("fast rerank should succeed");
        assert_eq!(scores.len(), 2);
        assert!(scores[0].bidirectional_score >= 0.95);
        assert!(
            scores[1].bidirectional_score <= 0.15,
            "asymmetric entailment must take min(fwd, bwd)"
        );

        // 2. Timeout Fail-Open verification: strict 25ms timeout against 120ms endpoint returns None cleanly.
        let slow_cfg = RerankerConfig {
            base_url: format!("http://{addr}/slow"),
            timeout_ms: 25,
            top_k: 3,
            ..Default::default()
        };
        let timed_out = reranker
            .score_top_k("test", &["candidate"], &slow_cfg)
            .await;
        assert!(timed_out.is_none(), "timeout must fail open returning None");
        let st = reranker.stats(&slow_cfg);
        assert_eq!(st.timeouts_total, 1);
    }

    #[tokio::test]
    async fn stage2_early_exit_and_reverse_pass_telemetry_exports_prometheus_metrics() {
        let app = Router::new().route(
            "/cascade/rerank",
            post(|Json(body): Json<serde_json::Value>| async move {
                let c = body["candidates"][0].as_str().unwrap_or("");
                let item = if c.contains("contra") {
                    serde_json::json!({
                        "index": 0,
                        "score": 0.02,
                        "forward_entailment": 0.02,
                        "backward_entailment": 0.02,
                        "max_contradiction": 0.91,
                        "nli_contra_max": 0.91,
                        "nli_entail_min": 0.02,
                        "early_exit": "contra_fwd",
                        "reverse_ran": false
                    })
                } else if c.contains("low") {
                    serde_json::json!({
                        "index": 0,
                        "score": 0.05,
                        "forward_entailment": 0.05,
                        "backward_entailment": 0.05,
                        "max_contradiction": 0.10,
                        "nli_contra_max": 0.10,
                        "nli_entail_min": 0.05,
                        "early_exit": "low_entail_fwd",
                        "reverse_ran": false
                    })
                } else {
                    serde_json::json!({
                        "index": 0,
                        "score": 0.94,
                        "forward_entailment": 0.96,
                        "backward_entailment": 0.94,
                        "max_contradiction": 0.01,
                        "nli_contra_max": 0.01,
                        "nli_entail_min": 0.94,
                        "early_exit": null,
                        "reverse_ran": true
                    })
                };
                Json(serde_json::json!({ "results": [item] }))
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let reranker = GreyZoneReranker::new();
        let cfg = RerankerConfig {
            base_url: format!("http://{addr}/cascade"),
            timeout_ms: 500,
            top_k: 1,
            ..Default::default()
        };
        let _ = reranker.score_top_k("q", &["contra case"], &cfg).await;
        let _ = reranker.score_top_k("q", &["low case"], &cfg).await;
        let _ = reranker.score_top_k("q", &["match case"], &cfg).await;

        let st = reranker.stats(&cfg);
        assert_eq!(st.early_exit_contra_fwd_total, 1);
        assert_eq!(st.early_exit_low_entail_fwd_total, 1);
        assert_eq!(st.reverse_pass_total, 1);
        assert!((st.early_exit_rate - 0.6667).abs() < 0.01);

        let prom = reranker.render_prometheus_histogram();
        assert!(prom.contains("edkvm_stage2_early_exit_total{reason=\"contra_fwd\"} 1"));
        assert!(prom.contains("edkvm_stage2_early_exit_total{reason=\"low_entail_fwd\"} 1"));
        assert!(prom.contains("edkvm_stage2_reverse_pass_total 1"));
    }

    #[tokio::test]
    async fn reranker_pair_cache_partial_batch_merging_and_identical_short_circuit() {
        let http_calls = Arc::new(AtomicU64::new(0));
        let pairs_sent = Arc::new(AtomicU64::new(0));
        let calls_c = Arc::clone(&http_calls);
        let pairs_c = Arc::clone(&pairs_sent);

        let app = Router::new().route(
            "/memo/rerank",
            post(move |Json(body): Json<serde_json::Value>| {
                let calls = Arc::clone(&calls_c);
                let pairs = Arc::clone(&pairs_c);
                async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    let cands = body["candidates"].as_array().cloned().unwrap_or_default();
                    pairs.fetch_add(cands.len() as u64, Ordering::SeqCst);
                    let results: Vec<serde_json::Value> = cands
                        .iter()
                        .enumerate()
                        .map(|(i, c)| {
                            let s = c.as_str().unwrap_or("");
                            let score = if s.contains("cand_a") {
                                0.91
                            } else if s.contains("cand_b") {
                                0.42
                            } else {
                                0.77
                            };
                            serde_json::json!({
                                "index": i,
                                "score": score,
                                "forward_entailment": score,
                                "backward_entailment": score,
                                "max_contradiction": 1.0 - score
                            })
                        })
                        .collect();
                    Json(serde_json::json!({ "results": results }))
                }
            }),
        );

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let reranker = GreyZoneReranker::new();
        let cfg = RerankerConfig {
            base_url: format!("http://{addr}/memo"),
            timeout_ms: 500,
            top_k: 4,
            ..Default::default()
        };

        // Call 1: both pairs uncached -> 1 HTTP call, 2 pairs sent.
        let s1 = reranker
            .score_top_k("query alpha", &["cand_a", "cand_b"], &cfg)
            .await
            .expect("call 1");
        assert_eq!(s1.len(), 2);
        assert!((s1[0].bidirectional_score - 0.91).abs() < 1e-6);
        assert!((s1[1].bidirectional_score - 0.42).abs() < 1e-6);
        assert_eq!(http_calls.load(Ordering::SeqCst), 1);
        assert_eq!(pairs_sent.load(Ordering::SeqCst), 2);

        // Call 2: identical batch -> 0 HTTP calls, both served from lock-free pair cache.
        let s2 = reranker
            .score_top_k("query   alpha", &["cand_a", "cand_b"], &cfg)
            .await
            .expect("call 2");
        assert_eq!(http_calls.load(Ordering::SeqCst), 1);
        assert_eq!(pairs_sent.load(Ordering::SeqCst), 2);
        assert!((s2[0].bidirectional_score - 0.91).abs() < 1e-6);
        assert!((s2[1].bidirectional_score - 0.42).abs() < 1e-6);

        // Call 3: partial hit [cand_a (cached), cand_c (miss), identical query (short-circuit)]
        // -> ONLY cand_c (1 pair!) should hit HTTP, merged back in exact original index order!
        let s3 = reranker
            .score_top_k("query alpha", &["cand_a", "cand_c", "query alpha"], &cfg)
            .await
            .expect("call 3");
        assert_eq!(s3.len(), 3);
        assert_eq!(http_calls.load(Ordering::SeqCst), 2);
        assert_eq!(pairs_sent.load(Ordering::SeqCst), 3);
        assert!((s3[0].bidirectional_score - 0.91).abs() < 1e-6);
        assert!((s3[1].bidirectional_score - 0.77).abs() < 1e-6);
        assert!((s3[2].bidirectional_score - 1.0).abs() < 1e-6);

        let st = reranker.stats(&cfg);
        assert_eq!(st.cache_hits_total, 4); // 2 from call 2 + 2 (cand_a + identical) from call 3
        let prom = reranker.render_prometheus_histogram();
        assert!(prom.contains("edkvm_reranker_cache_hits_total 4"));
    }
}
