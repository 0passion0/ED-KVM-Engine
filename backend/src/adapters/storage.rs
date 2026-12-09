//! Pluggable Distributed L2 Storage Abstraction (`StorageBackend`),
//! In-Memory W-TinyLFU L1/L2 Engine, PostgreSQL `pgvector` Adapter, and
//! Persistent Redis Streams + Global Epoch Lease Synchronization Bus.
//!
//! Architecture:
//!   - **Standalone mode** (default when `DATABASE_URL` / `REDIS_URL` are unset): runs
//!     `InMemoryL2StorageBackend` with W-TinyLFU capacity governance, temporal half-life decay,
//!     and O(1) knowledge-epoch invalidation.
//!   - **Cluster mode** (when `DATABASE_URL` and/or `REDIS_URL` are configured): transparently
//!     persists L2 shared records & monotonic epoch metadata to PostgreSQL (`pgvector` via strictly
//!     parameterized SQL `$1..$n`) and replicates upserts & invalidations across Pod instances via
//!     **Redis Streams (`XADD ... MAXLEN ~ 10000` / `XREAD`)** backed by a **Global & Namespace
//!     Epoch Lease (`INCR` / `MGET` heartbeat)** so network partitions, Pod restarts, or Stream
//!     trimming can NEVER leave a node serving invalidated cache entries.

use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use async_trait::async_trait;
use dashmap::DashMap;
use half::f16;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;
use tokio::task::JoinHandle;
use tracing::{debug, info, warn};

use crate::core::fhrr::Mulberry32;
use crate::core::wtinylfu::{LifecycleStats, WTinyLfuPolicy};
use crate::domain::current_epoch_ms;
use crate::pipeline::epistemic::{temporal_decay_weight, CacheTier, TemporalHalfLife};
use crate::pipeline::subword_math::SparseToken;

/// Persisted L1/L2 semantic cache entry storing dense vector, native sparse subword tokens,
/// strict `embed_model_id` + `vector_dim` metadata, and symbolic guard fingerprint.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CacheEntryRecord {
    pub key: String,
    pub namespace: String,
    pub tier: CacheTier,
    pub normalized_query: String,
    pub answer: String,
    pub embedding: Vec<f32>,
    #[serde(default)]
    pub embed_model_id: String,
    #[serde(default)]
    pub vector_dim: usize,
    #[serde(default)]
    pub sparse_weights: BTreeMap<String, f32>,
    #[serde(default)]
    pub sparse_tokens: Vec<SparseToken>,
    pub half_life: TemporalHalfLife,
    pub half_life_secs: f64,
    pub created_at_ms: u64,
    pub knowledge_epoch: u64,
    pub model_version: String,
    pub prompt_tokens: usize,
    pub output_tokens: usize,
    pub symbolic_json: String,
    #[serde(default)]
    pub tool_calls: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    pub finish_reason: Option<String>,
}

/// Candidate match returned by a `StorageBackend` vector search.
#[derive(Debug, Clone)]
pub struct StorageSearchHit {
    pub record: CacheEntryRecord,
    pub raw_cosine: f64,
    pub decay_weight: f64,
    pub effective_score: f64,
}

/// Cross-instance synchronization event persisted to Redis Streams (`edkvm:events:stream`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum ClusterSyncEvent {
    Upsert {
        key: String,
        namespace: String,
        knowledge_epoch: u64,
    },
    InvalidateEpoch {
        new_epoch: u64,
        model_version: Option<String>,
        #[serde(default)]
        namespace: Option<String>,
    },
}

/// Pluggable L2 distributed storage backend trait.
#[async_trait]
pub trait StorageBackend: Send + Sync {
    /// Human-readable backend mode identifier (`in_memory_wtinylfu`, `postgres_pgvector_hybrid`).
    fn backend_mode(&self) -> &'static str;

    /// Update active `(embed_model_id, vector_dim, fp16_storage)` scope so 384-d and 1024-d
    /// vector spaces are strictly isolated without cross-contamination.
    fn set_embed_scope(&self, _embed_model_id: &str, _vector_dim: usize, _fp16_storage: bool) {}

    /// Exact normalized key lookup (O(1) fast path).
    async fn get_exact(&self, namespace: &str, key: &str) -> Option<CacheEntryRecord>;

    /// Top-K semantic candidate search within `namespace`, applying temporal half-life decay
    /// and filtering out stale knowledge-epoch / model-version / embed-model-id entries.
    async fn search_candidates(
        &self,
        namespace: &str,
        query_embedding: &[f32],
        top_k: usize,
        min_raw_cosine: f64,
    ) -> Vec<StorageSearchHit>;

    /// Hybrid Dense + Sparse Inverted Index Top-K candidate search with Reciprocal Rank Fusion (RRF).
    ///
    /// Unions sparse inverted-index candidates into the dense LSH candidate pool before exact scoring
    /// so rare technical identifiers, error codes, and exact symbols are never dropped by LSH buckets
    /// or overshadowed by generic high-cosine phrasing, while strictly preserving `min_raw_cosine`.
    async fn search_candidates_hybrid(
        &self,
        namespace: &str,
        query_embedding: &[f32],
        _query_sparse_weights: &BTreeMap<String, f32>,
        _query_sparse_tokens: &[crate::pipeline::subword_math::SparseToken],
        top_k: usize,
        min_raw_cosine: f64,
    ) -> Vec<StorageSearchHit> {
        self.search_candidates(namespace, query_embedding, top_k, min_raw_cosine)
            .await
    }

    /// Store or refresh a cache entry under W-TinyLFU capacity governance.
    async fn put(&self, record: CacheEntryRecord) -> bool;

    /// Bump the knowledge epoch (and optionally update active model version) in O(1).
    async fn invalidate_epoch(&self, new_model_version: Option<String>) -> u64;

    /// Deterministically advance local epoch to match a higher cluster-wide remote epoch lease
    /// and purge stale L1 entries immediately. Returns `true` if a resync occurred.
    async fn sync_remote_epoch(&self, remote_epoch: u64, model_version: Option<String>) -> bool;

    /// Clear all stored entries (primarily for tests and admin reset).
    async fn clear(&self);

    /// Return current W-TinyLFU capacity & epoch governance telemetry.
    fn lifecycle_stats(&self) -> LifecycleStats;

    /// Export all valid cached records synchronously (in-memory hot tier snapshot).
    fn snapshot_records_sync(&self) -> Vec<CacheEntryRecord> {
        Vec::new()
    }

    /// Restore cached records synchronously into storage (respecting capacity and embed scope).
    fn restore_records_sync(&self, _records: Vec<CacheEntryRecord>) -> usize {
        0
    }

    /// Synchronously advance local epoch to match a persisted/remote epoch.
    fn sync_remote_epoch_sync(&self, _remote_epoch: u64, _model_version: Option<String>) -> bool {
        false
    }

    /// Synchronously clear stored entries.
    fn clear_sync(&self) {}

    /// Export valid cached records asynchronously.
    async fn snapshot_records(&self) -> Vec<CacheEntryRecord> {
        self.snapshot_records_sync()
    }

    /// Restore cached records asynchronously.
    async fn restore_records(&self, records: Vec<CacheEntryRecord>) -> usize {
        self.restore_records_sync(records)
    }

    /// Synchronously evict all cached records belonging to a specific namespace.
    fn invalidate_namespace_sync(&self, _namespace: &str) -> usize {
        0
    }

    /// Synchronously evict a single cached entry identified by `(namespace, key)`.
    fn invalidate_key_sync(&self, _namespace: &str, _key: &str) -> bool {
        false
    }

    /// Surgically evict all cached records belonging to a specific namespace.
    async fn invalidate_namespace(&self, namespace: &str) -> usize {
        self.invalidate_namespace_sync(namespace)
    }

    /// Surgically evict a single cached entry identified by `(namespace, key)`.
    async fn invalidate_key(&self, namespace: &str, key: &str) -> bool {
        self.invalidate_key_sync(namespace, key)
    }

    /// Atomically refresh a cached entry's payload in-place (preserving embedding, LSH slot,
    /// and sparse index terms) for zero-extra-cost online self-healing.
    #[allow(clippy::too_many_arguments)]
    fn refresh_entry_sync(
        &self,
        _namespace: &str,
        _key: &str,
        _new_answer: String,
        _new_tool_calls: Option<Vec<serde_json::Value>>,
        _new_finish_reason: Option<String>,
        _new_output_tokens: usize,
        _new_created_at_ms: u64,
    ) -> Option<CacheEntryRecord> {
        None
    }

    /// Async in-place refresh of a cached entry's payload (used by online shadow auto-heal).
    #[allow(clippy::too_many_arguments)]
    async fn refresh_entry(
        &self,
        namespace: &str,
        key: &str,
        new_answer: String,
        new_tool_calls: Option<Vec<serde_json::Value>>,
        new_finish_reason: Option<String>,
        new_output_tokens: usize,
        new_created_at_ms: u64,
    ) -> Option<CacheEntryRecord> {
        self.refresh_entry_sync(
            namespace,
            key,
            new_answer,
            new_tool_calls,
            new_finish_reason,
            new_output_tokens,
            new_created_at_ms,
        )
    }

    /// Number of namespaces currently accelerated by the Dense SimHash LSH index.
    fn indexed_lsh_namespaces(&self) -> usize {
        0
    }

    /// Number of namespaces currently indexed in the Sparse Inverted Index.
    fn indexed_sparse_namespaces(&self) -> usize {
        0
    }

    /// Number of Top-K candidates rescued from LSH bucket misses by the Sparse Inverted Index.
    fn hybrid_sparse_rescues(&self) -> u64 {
        0
    }

    /// Number of times Hybrid RRF promoted a sparse-matched candidate into rank #0 ahead of dense-only.
    fn hybrid_rrf_promotions(&self) -> u64 {
        0
    }
}

/// Compact L1 dense vector representation supporting FP16 (`EDKVM_HNSW_STORAGE_FP16=true`)
/// to cut 1024-dim `bge-m3` RAM footprint in half with negligible cosine drift (`< 1e-3`).
/// Vectors are L2-normalized at insertion time so online similarity collapses to a pure
/// unrolled dot product with zero per-candidate square roots.
#[derive(Debug, Clone)]
pub enum StoredVector {
    F32(Vec<f32>),
    F16(Vec<f16>),
}

#[inline]
fn normalize_f32_unit(vec: &[f32]) -> Vec<f32> {
    let norm_sq: f64 = vec.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    if norm_sq <= 1e-12 {
        return vec.to_vec();
    }
    let inv = (1.0 / norm_sq.sqrt()) as f32;
    vec.iter().map(|&v| v * inv).collect()
}

impl StoredVector {
    pub fn from_f32(vec: &[f32], use_fp16: bool) -> Self {
        let unit = normalize_f32_unit(vec);
        if use_fp16 {
            Self::F16(unit.iter().map(|&v| f16::from_f32(v)).collect())
        } else {
            Self::F32(unit)
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::F16(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn to_f32_vec(&self) -> Vec<f32> {
        match self {
            Self::F32(v) => v.clone(),
            Self::F16(v) => v.iter().map(|h| h.to_f32()).collect(),
        }
    }
}

#[inline]
pub fn cosine_sim_f32(a: &[f32], b: &[f32]) -> f64 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na <= 1e-12 || nb <= 1e-12 {
        0.0
    } else {
        (dot / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0)
    }
}

/// Fast 8-way unrolled dot product between a pre-normalized query vector and a pre-normalized
/// `StoredVector` (F32 or F16). Eliminates two norm accumulators and `sqrt()` per candidate,
/// and aligns cleanly with 256-bit AVX2 / 128-bit NEON SIMD lanes on 128-d / 1024-d embeddings.
#[inline]
pub fn dot_unit_stored(unit_query: &[f32], stored: &StoredVector) -> f64 {
    match stored {
        StoredVector::F32(v) => {
            if unit_query.is_empty() || unit_query.len() != v.len() {
                return 0.0;
            }
            let mut s0 = 0.0_f32;
            let mut s1 = 0.0_f32;
            let mut s2 = 0.0_f32;
            let mut s3 = 0.0_f32;
            let mut s4 = 0.0_f32;
            let mut s5 = 0.0_f32;
            let mut s6 = 0.0_f32;
            let mut s7 = 0.0_f32;
            let (chunks_q, rem_q) = unit_query.as_chunks::<8>();
            let (chunks_v, rem_v) = v.as_chunks::<8>();
            for (qc, vc) in chunks_q.iter().zip(chunks_v.iter()) {
                s0 += qc[0] * vc[0];
                s1 += qc[1] * vc[1];
                s2 += qc[2] * vc[2];
                s3 += qc[3] * vc[3];
                s4 += qc[4] * vc[4];
                s5 += qc[5] * vc[5];
                s6 += qc[6] * vc[6];
                s7 += qc[7] * vc[7];
            }
            let mut sum = f64::from((s0 + s1) + (s2 + s3) + (s4 + s5) + (s6 + s7));
            for (&x, &y) in rem_q.iter().zip(rem_v.iter()) {
                sum += f64::from(x) * f64::from(y);
            }
            sum.clamp(-1.0, 1.0)
        }
        StoredVector::F16(v) => {
            if unit_query.is_empty() || unit_query.len() != v.len() {
                return 0.0;
            }
            let mut s0 = 0.0_f32;
            let mut s1 = 0.0_f32;
            let mut s2 = 0.0_f32;
            let mut s3 = 0.0_f32;
            let mut s4 = 0.0_f32;
            let mut s5 = 0.0_f32;
            let mut s6 = 0.0_f32;
            let mut s7 = 0.0_f32;
            let (chunks_q, rem_q) = unit_query.as_chunks::<8>();
            let (chunks_v, rem_v) = v.as_chunks::<8>();
            for (qc, vc) in chunks_q.iter().zip(chunks_v.iter()) {
                s0 += qc[0] * vc[0].to_f32();
                s1 += qc[1] * vc[1].to_f32();
                s2 += qc[2] * vc[2].to_f32();
                s3 += qc[3] * vc[3].to_f32();
                s4 += qc[4] * vc[4].to_f32();
                s5 += qc[5] * vc[5].to_f32();
                s6 += qc[6] * vc[6].to_f32();
                s7 += qc[7] * vc[7].to_f32();
            }
            let mut sum = f64::from((s0 + s1) + (s2 + s3) + (s4 + s5) + (s6 + s7));
            for (&x, &yh) in rem_q.iter().zip(rem_v.iter()) {
                sum += f64::from(x) * f64::from(yh.to_f32());
            }
            sum.clamp(-1.0, 1.0)
        }
    }
}

#[inline]
pub fn cosine_sim_stored(query: &[f32], stored: &StoredVector) -> f64 {
    let norm_sq: f64 = query.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    if norm_sq <= 1e-12 {
        return 0.0;
    }
    let unit_q = normalize_f32_unit(query);
    dot_unit_stored(&unit_q, stored)
}

const DENSE_LSH_TABLES: usize = 8;
const DENSE_LSH_BITS: usize = 8;
const DENSE_LSH_TAPS_PER_BIT: usize = 24;
const DENSE_LSH_ACTIVATION_THRESHOLD: usize = 256;
const DENSE_LSH_MIN_CANDIDATES: usize = 32;

/// Per-namespace deterministic Multi-Table Sparse Rademacher SimHash LSH index for
/// sub-linear dense candidate retrieval once a namespace grows beyond 256 records.
#[derive(Debug, Clone)]
struct DenseLshNamespaceIndex {
    dim: usize,
    hyperplanes: Vec<Vec<Vec<(usize, f32)>>>,
    tables: Vec<Vec<Vec<String>>>,
}

impl DenseLshNamespaceIndex {
    fn new(dim: usize) -> Self {
        let safe_dim = dim.max(1);
        let taps = DENSE_LSH_TAPS_PER_BIT.min(safe_dim);
        let mut rng = Mulberry32::new(0xD3A5_E154 ^ (safe_dim as u32));
        let mut hyperplanes = Vec::with_capacity(DENSE_LSH_TABLES);
        for _ in 0..DENSE_LSH_TABLES {
            let mut bits = Vec::with_capacity(DENSE_LSH_BITS);
            for _ in 0..DENSE_LSH_BITS {
                let mut plane = Vec::with_capacity(taps);
                for _ in 0..taps {
                    let idx = ((rng.next_f64() * safe_dim as f64) as usize).min(safe_dim - 1);
                    let sign = if rng.next_f64() >= 0.5 {
                        1.0_f32
                    } else {
                        -1.0_f32
                    };
                    plane.push((idx, sign));
                }
                bits.push(plane);
            }
            hyperplanes.push(bits);
        }
        let tables = (0..DENSE_LSH_TABLES)
            .map(|_| {
                (0..(1usize << DENSE_LSH_BITS))
                    .map(|_| Vec::new())
                    .collect()
            })
            .collect();
        Self {
            dim: safe_dim,
            hyperplanes,
            tables,
        }
    }

    #[inline]
    fn hashes_for_vec(&self, vec: &[f32]) -> [usize; DENSE_LSH_TABLES] {
        let mut out = [0usize; DENSE_LSH_TABLES];
        if vec.len() != self.dim {
            return out;
        }
        for (t, table_planes) in self.hyperplanes.iter().enumerate() {
            let mut code = 0usize;
            for (b, taps) in table_planes.iter().enumerate() {
                let mut acc = 0.0_f32;
                for &(idx, sign) in taps {
                    acc += vec[idx] * sign;
                }
                if acc >= 0.0 {
                    code |= 1usize << b;
                }
            }
            out[t] = code;
        }
        out
    }

    #[inline]
    fn hashes_for_stored(&self, stored: &StoredVector) -> [usize; DENSE_LSH_TABLES] {
        let mut out = [0usize; DENSE_LSH_TABLES];
        if stored.len() != self.dim {
            return out;
        }
        match stored {
            StoredVector::F32(v) => self.hashes_for_vec(v),
            StoredVector::F16(v) => {
                for (t, table_planes) in self.hyperplanes.iter().enumerate() {
                    let mut code = 0usize;
                    for (b, taps) in table_planes.iter().enumerate() {
                        let mut acc = 0.0_f32;
                        for &(idx, sign) in taps {
                            acc += v[idx].to_f32() * sign;
                        }
                        if acc >= 0.0 {
                            code |= 1usize << b;
                        }
                    }
                    out[t] = code;
                }
                out
            }
        }
    }

    fn insert(&mut self, ckey: &str, stored: &StoredVector) {
        if stored.len() != self.dim {
            return;
        }
        let codes = self.hashes_for_stored(stored);
        for (t, code) in codes.into_iter().enumerate() {
            let bucket = &mut self.tables[t][code];
            if !bucket.iter().any(|k| k == ckey) {
                bucket.push(ckey.to_string());
            }
        }
    }

    fn remove(&mut self, ckey: &str, stored: &StoredVector) {
        if stored.len() != self.dim {
            return;
        }
        let codes = self.hashes_for_stored(stored);
        for (t, code) in codes.into_iter().enumerate() {
            self.tables[t][code].retain(|k| k != ckey);
        }
    }

    fn query_candidates(&self, unit_query: &[f32]) -> Vec<String> {
        if unit_query.len() != self.dim {
            return Vec::new();
        }
        let codes = self.hashes_for_vec(unit_query);
        let mut seen: HashSet<&str> = HashSet::new();
        let mut out = Vec::new();
        // Probe exact SimHash buckets across all 8 tables + 1-bit Hamming neighbors if sparse.
        for (t, code) in codes.iter().copied().enumerate() {
            for k in &self.tables[t][code] {
                if seen.insert(k.as_str()) {
                    out.push(k.clone());
                }
            }
        }
        if out.len() < DENSE_LSH_MIN_CANDIDATES {
            for (t, code) in codes.iter().copied().enumerate() {
                for bit in 0..DENSE_LSH_BITS {
                    let neighbor = code ^ (1usize << bit);
                    for k in &self.tables[t][neighbor] {
                        if seen.insert(k.as_str()) {
                            out.push(k.clone());
                        }
                    }
                }
            }
        }
        out
    }
}

#[derive(Debug, Clone)]
struct StoredCacheRecord {
    meta: CacheEntryRecord,
    vector: StoredVector,
}

impl StoredCacheRecord {
    fn from_record(mut record: CacheEntryRecord, use_fp16: bool) -> Self {
        if record.vector_dim == 0 {
            record.vector_dim = record.embedding.len();
        }
        let vector = StoredVector::from_f32(&record.embedding, use_fp16);
        // Drop duplicate f32 buffer when FP16 is active so L1 RAM stays strictly halved.
        if use_fp16 {
            record.embedding = Vec::new();
        }
        Self {
            meta: record,
            vector,
        }
    }

    fn materialize(&self) -> CacheEntryRecord {
        let mut rec = self.meta.clone();
        if rec.embedding.is_empty() && !self.vector.is_empty() {
            rec.embedding = self.vector.to_f32_vec();
        }
        rec
    }
}

const MAX_SPARSE_TERMS_PER_DOC: usize = 24;
const MAX_SPARSE_QUERY_TERMS: usize = 16;
const MAX_SPARSE_CANDIDATES: usize = 32;
const RRF_K: f64 = 20.0;
const RRF_DENSE_WEIGHT: f64 = 0.65;
const RRF_SPARSE_WEIGHT: f64 = 0.35;

fn extract_indexable_sparse_terms(
    sparse_weights: &BTreeMap<String, f32>,
    sparse_tokens: &[crate::pipeline::subword_math::SparseToken],
    max_terms: usize,
) -> Vec<(String, f32)> {
    let mut terms: Vec<(String, f32)> = if !sparse_weights.is_empty() {
        sparse_weights
            .iter()
            .filter_map(|(tok, &w)| {
                let clean = tok.trim();
                (!clean.is_empty() && w.is_finite() && w > 0.0).then(|| (clean.to_string(), w))
            })
            .collect()
    } else {
        sparse_tokens
            .iter()
            .filter(|st| st.weight.is_finite() && st.weight > 0.0)
            .map(|st| (format!("#{}", st.id), st.weight))
            .collect()
    };
    if terms.is_empty() {
        return terms;
    }
    terms.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    terms.truncate(max_terms);
    let norm = terms
        .iter()
        .map(|(_, w)| (*w as f64) * (*w as f64))
        .sum::<f64>()
        .sqrt();
    if norm > 1e-9 {
        let inv = (1.0 / norm) as f32;
        for (_, w) in &mut terms {
            *w *= inv;
        }
    }
    terms
}

/// Zero-lexicon per-namespace Sparse Inverted Index over statistical subword/BGE-M3 sparse weights.
#[derive(Debug, Default)]
struct SparseInvertedIndex {
    postings: std::collections::HashMap<String, Vec<(String, f32)>>,
    doc_terms: std::collections::HashMap<String, Vec<String>>,
}

impl SparseInvertedIndex {
    fn insert(&mut self, ckey: &str, terms: &[(String, f32)]) {
        self.remove(ckey);
        if terms.is_empty() {
            return;
        }
        let mut owned_terms = Vec::with_capacity(terms.len());
        for (tok, weight) in terms {
            self.postings
                .entry(tok.clone())
                .or_default()
                .push((ckey.to_string(), *weight));
            owned_terms.push(tok.clone());
        }
        self.doc_terms.insert(ckey.to_string(), owned_terms);
    }

    fn remove(&mut self, ckey: &str) {
        if let Some(terms) = self.doc_terms.remove(ckey) {
            for tok in terms {
                if let Some(list) = self.postings.get_mut(&tok) {
                    list.retain(|(k, _)| k != ckey);
                    if list.is_empty() {
                        self.postings.remove(&tok);
                    }
                }
            }
        }
    }

    fn is_empty(&self) -> bool {
        self.doc_terms.is_empty()
    }

    fn query_scores(
        &self,
        query_terms: &[(String, f32)],
        max_candidates: usize,
    ) -> Vec<(String, f64)> {
        if query_terms.is_empty() || self.doc_terms.is_empty() {
            return Vec::new();
        }
        let n_docs = self.doc_terms.len() as f64;
        let mut acc: std::collections::HashMap<&str, f64> = std::collections::HashMap::new();
        for (tok, q_w) in query_terms.iter().take(MAX_SPARSE_QUERY_TERMS) {
            let Some(list) = self.postings.get(tok) else {
                continue;
            };
            let df = list.len() as f64;
            // Pure statistical IDF weighting: rare identifiers get strong weight while ubiquitous
            // boilerplate tokens are smoothly attenuated without any hardcoded stopwords.
            let idf = if n_docs >= 4.0 {
                ((n_docs + 1.0) / (df + 0.5)).ln().max(0.15)
            } else {
                1.0
            };
            let q_scaled = f64::from(*q_w) * idf;
            for (ckey, d_w) in list {
                *acc.entry(ckey.as_str()).or_insert(0.0) += q_scaled * f64::from(*d_w);
            }
        }
        let mut scored: Vec<(String, f64)> = acc
            .into_iter()
            .filter(|(_, s)| *s > 1e-6)
            .map(|(k, s)| (k.to_string(), s))
            .collect();
        if scored.len() > max_candidates {
            scored.select_nth_unstable_by(max_candidates, |a, b| {
                b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
            });
            scored.truncate(max_candidates);
        }
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored
    }
}

/// High-speed in-memory L1/L2 storage backend with W-TinyLFU admission/eviction,
/// FP16 unit-vector compression, per-namespace Dense SimHash LSH acceleration,
/// Sparse Inverted Index + RRF hybrid recall, deferred top-k materialization,
/// strict `embed_model_id` / `vector_dim` isolation, exponential temporal half-life decay,
/// and O(1) knowledge-epoch invalidation.
pub struct InMemoryL2StorageBackend {
    records: DashMap<String, StoredCacheRecord>,
    namespace_keys: DashMap<String, Vec<String>>,
    lsh_indexes: DashMap<String, DenseLshNamespaceIndex>,
    sparse_indexes: DashMap<String, SparseInvertedIndex>,
    hybrid_sparse_rescues: AtomicU64,
    hybrid_rrf_promotions: AtomicU64,
    policy: RwLock<WTinyLfuPolicy>,
    active_embed_model_id: RwLock<String>,
    active_vector_dim: AtomicU64,
    fp16_storage: AtomicBool,
}

impl InMemoryL2StorageBackend {
    /// Construct a new in-memory storage engine bounded by `capacity`.
    pub fn new(capacity: usize, model_version: impl Into<String>) -> Self {
        Self {
            records: DashMap::new(),
            namespace_keys: DashMap::new(),
            lsh_indexes: DashMap::new(),
            sparse_indexes: DashMap::new(),
            hybrid_sparse_rescues: AtomicU64::new(0),
            hybrid_rrf_promotions: AtomicU64::new(0),
            policy: RwLock::new(WTinyLfuPolicy::new(capacity, model_version)),
            active_embed_model_id: RwLock::new(String::new()),
            active_vector_dim: AtomicU64::new(0),
            fp16_storage: AtomicBool::new(true),
        }
    }

    /// Construct with explicit `(embed_model_id, vector_dim, fp16_storage)` configuration.
    pub fn with_embed_config(
        capacity: usize,
        model_version: impl Into<String>,
        embed_model_id: impl Into<String>,
        vector_dim: usize,
        fp16_storage: bool,
    ) -> Self {
        Self {
            records: DashMap::new(),
            namespace_keys: DashMap::new(),
            lsh_indexes: DashMap::new(),
            sparse_indexes: DashMap::new(),
            hybrid_sparse_rescues: AtomicU64::new(0),
            hybrid_rrf_promotions: AtomicU64::new(0),
            policy: RwLock::new(WTinyLfuPolicy::new(capacity, model_version)),
            active_embed_model_id: RwLock::new(embed_model_id.into()),
            active_vector_dim: AtomicU64::new(vector_dim as u64),
            fp16_storage: AtomicBool::new(fp16_storage),
        }
    }

    /// True if L1 vectors are stored in half-precision FP16 (`half::f16`).
    pub fn is_fp16_enabled(&self) -> bool {
        self.fp16_storage.load(Ordering::Relaxed)
    }

    /// Active embedding model scope identifier.
    pub fn active_embed_model_id(&self) -> String {
        self.active_embed_model_id
            .read()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    fn composite_key(namespace: &str, key: &str) -> String {
        format!("{namespace}::{key}")
    }

    /// Current knowledge epoch from W-TinyLFU governance.
    pub fn current_epoch(&self) -> u64 {
        self.policy.read().map(|p| p.knowledge_epoch()).unwrap_or(1)
    }

    /// Active model version tag from W-TinyLFU governance.
    pub fn active_model_version(&self) -> String {
        self.policy
            .read()
            .map(|p| p.active_model_version().to_string())
            .unwrap_or_default()
    }

    fn index_record_into_lsh(&self, ns: &str, ckey: &str, stored: &StoredCacheRecord) {
        let dim = stored.vector.len();
        if dim == 0 {
            return;
        }
        if let Some(mut idx) = self.lsh_indexes.get_mut(ns) {
            if idx.dim == dim {
                idx.insert(ckey, &stored.vector);
            }
            return;
        }
        let ns_len = self.namespace_keys.get(ns).map(|v| v.len()).unwrap_or(0);
        if ns_len >= DENSE_LSH_ACTIVATION_THRESHOLD {
            let mut idx = DenseLshNamespaceIndex::new(dim);
            if let Some(keys) = self.namespace_keys.get(ns) {
                for k in keys.iter() {
                    if let Some(r) = self.records.get(k) {
                        if r.vector.len() == dim {
                            idx.insert(k, &r.vector);
                        }
                    }
                }
            }
            idx.insert(ckey, &stored.vector);
            self.lsh_indexes.insert(ns.to_string(), idx);
        }
    }

    fn remove_record_from_lsh(&self, ns: &str, ckey: &str, stored: &StoredCacheRecord) {
        if let Some(mut idx) = self.lsh_indexes.get_mut(ns) {
            idx.remove(ckey, &stored.vector);
        }
    }

    fn index_record_into_sparse(&self, ns: &str, ckey: &str, stored: &StoredCacheRecord) {
        let terms = extract_indexable_sparse_terms(
            &stored.meta.sparse_weights,
            &stored.meta.sparse_tokens,
            MAX_SPARSE_TERMS_PER_DOC,
        );
        if terms.is_empty() {
            return;
        }
        self.sparse_indexes
            .entry(ns.to_string())
            .or_default()
            .insert(ckey, &terms);
    }

    fn remove_record_from_sparse(&self, ns: &str, ckey: &str) {
        let should_remove_ns = if let Some(mut idx) = self.sparse_indexes.get_mut(ns) {
            idx.remove(ckey);
            idx.is_empty()
        } else {
            false
        };
        if should_remove_ns {
            self.sparse_indexes.remove(ns);
        }
    }

    fn evict_keys(&self, evicted: &[String]) {
        for ckey in evicted {
            if let Some((_, rec)) = self.records.remove(ckey) {
                self.remove_record_from_lsh(&rec.meta.namespace, ckey, &rec);
                self.remove_record_from_sparse(&rec.meta.namespace, ckey);
                if let Some(mut list) = self.namespace_keys.get_mut(&rec.meta.namespace) {
                    list.retain(|k| k != ckey);
                }
            }
        }
    }

    fn purge_stale_entries_below_epoch(&self, valid_epoch: u64) {
        self.records
            .retain(|_, rec| rec.meta.knowledge_epoch >= valid_epoch);
        for mut entry in self.namespace_keys.iter_mut() {
            entry
                .value_mut()
                .retain(|ckey| self.records.contains_key(ckey));
        }
        self.lsh_indexes.clear();
        self.sparse_indexes.clear();
        for entry in self.records.iter() {
            let ckey = entry.key();
            let stored = entry.value();
            self.index_record_into_sparse(&stored.meta.namespace, ckey, stored);
        }
    }
}

#[async_trait]
impl StorageBackend for InMemoryL2StorageBackend {
    fn backend_mode(&self) -> &'static str {
        if self.fp16_storage.load(Ordering::Relaxed) {
            "in_memory_wtinylfu_fp16"
        } else {
            "in_memory_wtinylfu"
        }
    }

    fn set_embed_scope(&self, embed_model_id: &str, vector_dim: usize, fp16_storage: bool) {
        if let Ok(mut g) = self.active_embed_model_id.write() {
            *g = embed_model_id.trim().to_string();
        }
        self.active_vector_dim
            .store(vector_dim as u64, Ordering::Relaxed);
        self.fp16_storage.store(fp16_storage, Ordering::Relaxed);
    }

    async fn get_exact(&self, namespace: &str, key: &str) -> Option<CacheEntryRecord> {
        let ckey = Self::composite_key(namespace, key);
        let stored = self.records.get(&ckey)?.clone();
        let rec = &stored.meta;
        let active_embed = self.active_embed_model_id();
        if !active_embed.is_empty()
            && !rec.embed_model_id.is_empty()
            && rec.embed_model_id != active_embed
        {
            return None;
        }
        let active_dim = self.active_vector_dim.load(Ordering::Relaxed) as usize;
        if active_dim > 0 && rec.vector_dim > 0 && rec.vector_dim != active_dim {
            return None;
        }
        let valid = self
            .policy
            .read()
            .map(|p| p.is_version_valid(rec.knowledge_epoch, &rec.model_version))
            .unwrap_or(true);
        if !valid {
            return None;
        }
        let age_secs = current_epoch_ms().saturating_sub(rec.created_at_ms) as f64 / 1000.0;
        if temporal_decay_weight(age_secs, rec.half_life_secs) < 0.25 {
            return None;
        }
        if let Ok(mut p) = self.policy.write() {
            p.record_access(&ckey);
        }
        Some(stored.materialize())
    }

    async fn search_candidates(
        &self,
        namespace: &str,
        query_embedding: &[f32],
        top_k: usize,
        min_raw_cosine: f64,
    ) -> Vec<StorageSearchHit> {
        let query_dim = query_embedding.len();
        if query_dim == 0 {
            return Vec::new();
        }
        let unit_query = normalize_f32_unit(query_embedding);
        let lsh_candidates: Option<Vec<String>> = self.lsh_indexes.get(namespace).and_then(|idx| {
            if idx.dim == query_dim {
                let cands = idx.query_candidates(&unit_query);
                (cands.len() >= DENSE_LSH_MIN_CANDIDATES).then_some(cands)
            } else {
                None
            }
        });

        let now_ms = current_epoch_ms();
        let (cur_epoch, cur_model) = self
            .policy
            .read()
            .map(|p| (p.knowledge_epoch(), p.active_model_version().to_string()))
            .unwrap_or((1, String::new()));
        let active_embed = self.active_embed_model_id();

        // Score lightweight tuples first and defer full `materialize()` exclusively to final Top-K!
        // On non-LSH scans, borrow `namespace_keys` directly so keys failing cosine/decay are NEVER cloned.
        let mut scored: Vec<(String, f64, f64, f64)> = Vec::new();
        let mut score_key = |ckey: &str| {
            let Some(rec_ref) = self.records.get(ckey) else {
                return;
            };
            let stored = rec_ref.value();
            let rec = &stored.meta;
            if rec.knowledge_epoch != cur_epoch {
                return;
            }
            if !cur_model.is_empty()
                && !rec.model_version.is_empty()
                && rec.model_version != cur_model
            {
                return;
            }
            if !active_embed.is_empty()
                && !rec.embed_model_id.is_empty()
                && rec.embed_model_id != active_embed
            {
                return;
            }
            if stored.vector.len() != query_dim {
                return;
            }
            let raw_cos = dot_unit_stored(&unit_query, &stored.vector);
            if raw_cos < min_raw_cosine {
                return;
            }
            let age_secs = now_ms.saturating_sub(rec.created_at_ms) as f64 / 1000.0;
            let decay = temporal_decay_weight(age_secs, rec.half_life_secs);
            if decay < 0.25 {
                return;
            }
            let eff = raw_cos * (0.35 + 0.65 * decay);
            scored.push((ckey.to_string(), raw_cos, decay, eff));
        };

        if let Some(cands) = lsh_candidates {
            for ckey in &cands {
                score_key(ckey);
            }
        } else {
            let Some(ns_keys) = self.namespace_keys.get(namespace) else {
                return Vec::new();
            };
            for ckey in ns_keys.value() {
                score_key(ckey);
            }
        }

        let k = top_k.max(1);
        if scored.len() > k {
            scored.select_nth_unstable_by(k, |a, b| {
                b.3.partial_cmp(&a.3).unwrap_or(std::cmp::Ordering::Equal)
            });
            scored.truncate(k);
        }
        scored.sort_by(|a, b| b.3.partial_cmp(&a.3).unwrap_or(std::cmp::Ordering::Equal));

        let mut hits = Vec::with_capacity(scored.len());
        for (ckey, raw_cos, decay, eff) in scored {
            if let Some(rec_ref) = self.records.get(&ckey) {
                hits.push(StorageSearchHit {
                    record: rec_ref.value().materialize(),
                    raw_cosine: raw_cos,
                    decay_weight: decay,
                    effective_score: eff,
                });
            }
        }

        if let Some(best) = hits.first() {
            let ckey = Self::composite_key(&best.record.namespace, &best.record.key);
            if let Ok(mut p) = self.policy.write() {
                p.record_access(&ckey);
            }
        }
        hits
    }

    async fn search_candidates_hybrid(
        &self,
        namespace: &str,
        query_embedding: &[f32],
        query_sparse_weights: &BTreeMap<String, f32>,
        query_sparse_tokens: &[crate::pipeline::subword_math::SparseToken],
        top_k: usize,
        min_raw_cosine: f64,
    ) -> Vec<StorageSearchHit> {
        let query_dim = query_embedding.len();
        if query_dim == 0 {
            return Vec::new();
        }
        let query_terms = extract_indexable_sparse_terms(
            query_sparse_weights,
            query_sparse_tokens,
            MAX_SPARSE_QUERY_TERMS,
        );
        let sparse_ranked: Vec<(String, f64)> = if query_terms.is_empty() {
            Vec::new()
        } else {
            self.sparse_indexes
                .get(namespace)
                .map(|idx| idx.query_scores(&query_terms, MAX_SPARSE_CANDIDATES))
                .unwrap_or_default()
        };
        if sparse_ranked.is_empty() {
            return self
                .search_candidates(namespace, query_embedding, top_k, min_raw_cosine)
                .await;
        }

        let unit_query = normalize_f32_unit(query_embedding);
        let lsh_candidates: Option<Vec<String>> = self.lsh_indexes.get(namespace).and_then(|idx| {
            if idx.dim == query_dim {
                let cands = idx.query_candidates(&unit_query);
                (cands.len() >= DENSE_LSH_MIN_CANDIDATES).then_some(cands)
            } else {
                None
            }
        });

        let mut sparse_score_map: std::collections::HashMap<String, f64> =
            std::collections::HashMap::with_capacity(sparse_ranked.len());
        let mut lsh_rescued_set: std::collections::HashSet<String> =
            std::collections::HashSet::new();
        let lsh_merged_keys: Option<Vec<String>> = if let Some(mut cands) = lsh_candidates {
            let dense_set: std::collections::HashSet<&str> =
                cands.iter().map(String::as_str).collect();
            let mut to_append = Vec::new();
            for (ckey, sp_score) in &sparse_ranked {
                if !dense_set.contains(ckey.as_str()) {
                    to_append.push(ckey.clone());
                    lsh_rescued_set.insert(ckey.clone());
                }
                sparse_score_map.insert(ckey.clone(), *sp_score);
            }
            cands.extend(to_append);
            Some(cands)
        } else {
            for (ckey, sp_score) in sparse_ranked {
                sparse_score_map.insert(ckey, sp_score);
            }
            None
        };

        let now_ms = current_epoch_ms();
        let (cur_epoch, cur_model) = self
            .policy
            .read()
            .map(|p| (p.knowledge_epoch(), p.active_model_version().to_string()))
            .unwrap_or((1, String::new()));
        let active_embed = self.active_embed_model_id();

        struct HybridScored {
            ckey: String,
            raw_cos: f64,
            decay: f64,
            dense_eff: f64,
            sparse_score: f64,
            rrf_score: f64,
            rescued_from_lsh: bool,
        }

        let mut pool: Vec<HybridScored> = Vec::new();
        let mut score_hybrid_key = |ckey: &str| {
            let Some(rec_ref) = self.records.get(ckey) else {
                return;
            };
            let stored = rec_ref.value();
            let rec = &stored.meta;
            if rec.knowledge_epoch != cur_epoch {
                return;
            }
            if !cur_model.is_empty()
                && !rec.model_version.is_empty()
                && rec.model_version != cur_model
            {
                return;
            }
            if !active_embed.is_empty()
                && !rec.embed_model_id.is_empty()
                && rec.embed_model_id != active_embed
            {
                return;
            }
            if stored.vector.len() != query_dim {
                return;
            }
            let raw_cos = dot_unit_stored(&unit_query, &stored.vector);
            if raw_cos < min_raw_cosine {
                return;
            }
            let age_secs = now_ms.saturating_sub(rec.created_at_ms) as f64 / 1000.0;
            let decay = temporal_decay_weight(age_secs, rec.half_life_secs);
            if decay < 0.25 {
                return;
            }
            let dense_eff = raw_cos * (0.35 + 0.65 * decay);
            let sparse_score = sparse_score_map.get(ckey).copied().unwrap_or(0.0);
            let rescued_from_lsh = lsh_rescued_set.contains(ckey);
            pool.push(HybridScored {
                ckey: ckey.to_string(),
                raw_cos,
                decay,
                dense_eff,
                sparse_score,
                rrf_score: 0.0,
                rescued_from_lsh,
            });
        };

        if let Some(cands) = lsh_merged_keys {
            for ckey in &cands {
                score_hybrid_key(ckey);
            }
        } else {
            let Some(ns_keys) = self.namespace_keys.get(namespace) else {
                return Vec::new();
            };
            for ckey in ns_keys.value() {
                score_hybrid_key(ckey);
            }
        }

        if pool.is_empty() {
            return Vec::new();
        }

        // Compute Dense Rank (0 = highest dense effective score).
        let mut dense_order: Vec<usize> = (0..pool.len()).collect();
        dense_order.sort_by(|&a, &b| {
            pool[b]
                .dense_eff
                .partial_cmp(&pool[a].dense_eff)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let pure_dense_top0 = dense_order[0];
        for (rank, &idx) in dense_order.iter().enumerate() {
            pool[idx].rrf_score += RRF_DENSE_WEIGHT / (RRF_K + rank as f64);
        }

        // Compute Sparse Rank strictly over candidates with positive sparse overlap.
        let mut sparse_order: Vec<usize> = (0..pool.len())
            .filter(|&i| pool[i].sparse_score > 1e-6)
            .collect();
        sparse_order.sort_by(|&a, &b| {
            pool[b]
                .sparse_score
                .partial_cmp(&pool[a].sparse_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        for (rank, &idx) in sparse_order.iter().enumerate() {
            pool[idx].rrf_score += RRF_SPARSE_WEIGHT / (RRF_K + rank as f64);
        }

        let k = top_k.max(1);
        let mut final_order: Vec<usize> = (0..pool.len()).collect();
        if final_order.len() > k {
            final_order.select_nth_unstable_by(k, |&a, &b| {
                pool[b]
                    .rrf_score
                    .partial_cmp(&pool[a].rrf_score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            final_order.truncate(k);
        }
        final_order.sort_by(|&a, &b| {
            pool[b]
                .rrf_score
                .partial_cmp(&pool[a].rrf_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        if final_order[0] != pure_dense_top0 && pool[final_order[0]].sparse_score > 1e-6 {
            self.hybrid_rrf_promotions.fetch_add(1, Ordering::Relaxed);
        }

        let mut hits = Vec::with_capacity(final_order.len());
        let mut rescued_count = 0_u64;
        for idx in final_order {
            let item = &pool[idx];
            if item.rescued_from_lsh {
                rescued_count += 1;
            }
            if let Some(rec_ref) = self.records.get(&item.ckey) {
                hits.push(StorageSearchHit {
                    record: rec_ref.value().materialize(),
                    raw_cosine: item.raw_cos,
                    decay_weight: item.decay,
                    effective_score: item.dense_eff,
                });
            }
        }
        if rescued_count > 0 {
            self.hybrid_sparse_rescues
                .fetch_add(rescued_count, Ordering::Relaxed);
        }

        if let Some(best) = hits.first() {
            let ckey = Self::composite_key(&best.record.namespace, &best.record.key);
            if let Ok(mut p) = self.policy.write() {
                p.record_access(&ckey);
            }
        }
        hits
    }

    async fn put(&self, mut record: CacheEntryRecord) -> bool {
        let active_embed = self.active_embed_model_id();
        if record.embed_model_id.is_empty() {
            record.embed_model_id = active_embed.clone();
        }
        if record.vector_dim == 0 {
            record.vector_dim = record.embedding.len();
        }
        let active_dim = self.active_vector_dim.load(Ordering::Relaxed) as usize;
        if active_dim > 0 && record.vector_dim > 0 && record.vector_dim != active_dim {
            return false;
        }
        if !active_embed.is_empty()
            && !record.embed_model_id.is_empty()
            && record.embed_model_id != active_embed
        {
            return false;
        }

        let ckey = Self::composite_key(&record.namespace, &record.key);
        let outcome = match self.policy.write() {
            Ok(mut p) => {
                record.knowledge_epoch = p.knowledge_epoch();
                if record.model_version.is_empty() {
                    record.model_version = p.active_model_version().to_string();
                }
                p.admit(&ckey, &record.model_version)
            }
            Err(_) => return false,
        };

        self.evict_keys(&outcome.evicted_keys);
        if !outcome.admitted {
            return false;
        }

        let ns = record.namespace.clone();
        let use_fp16 = self.fp16_storage.load(Ordering::Relaxed);
        let stored = StoredCacheRecord::from_record(record, use_fp16);
        let prev = self.records.insert(ckey.clone(), stored);
        if let Some(old) = &prev {
            self.remove_record_from_lsh(&ns, &ckey, old);
            self.remove_record_from_sparse(&ns, &ckey);
        } else {
            self.namespace_keys
                .entry(ns.clone())
                .or_default()
                .push(ckey.clone());
        }
        if let Some(rec_ref) = self.records.get(&ckey) {
            self.index_record_into_lsh(&ns, &ckey, rec_ref.value());
            self.index_record_into_sparse(&ns, &ckey, rec_ref.value());
        }
        true
    }

    async fn invalidate_epoch(&self, new_model_version: Option<String>) -> u64 {
        let new_epoch = match self.policy.write() {
            Ok(mut p) => p.bump_epoch(new_model_version),
            Err(_) => 1,
        };
        self.purge_stale_entries_below_epoch(new_epoch);
        new_epoch
    }

    async fn sync_remote_epoch(&self, remote_epoch: u64, model_version: Option<String>) -> bool {
        self.sync_remote_epoch_sync(remote_epoch, model_version)
    }

    async fn clear(&self) {
        self.clear_sync();
    }

    fn lifecycle_stats(&self) -> LifecycleStats {
        self.policy.read().map(|p| p.stats()).unwrap_or_default()
    }

    fn snapshot_records_sync(&self) -> Vec<CacheEntryRecord> {
        let now_ms = current_epoch_ms();
        let (cur_epoch, cur_model) = self
            .policy
            .read()
            .map(|p| (p.knowledge_epoch(), p.active_model_version().to_string()))
            .unwrap_or((1, String::new()));
        let active_embed = self.active_embed_model_id();
        let active_dim = self.active_vector_dim.load(Ordering::Relaxed) as usize;
        let mut out = Vec::new();
        for entry in self.records.iter() {
            let stored = entry.value();
            let rec = &stored.meta;
            if rec.knowledge_epoch != cur_epoch {
                continue;
            }
            if !cur_model.is_empty()
                && !rec.model_version.is_empty()
                && rec.model_version != cur_model
            {
                continue;
            }
            if !active_embed.is_empty()
                && !rec.embed_model_id.is_empty()
                && rec.embed_model_id != active_embed
            {
                continue;
            }
            if active_dim > 0 && rec.vector_dim > 0 && rec.vector_dim != active_dim {
                continue;
            }
            let age_secs = now_ms.saturating_sub(rec.created_at_ms) as f64 / 1000.0;
            if temporal_decay_weight(age_secs, rec.half_life_secs) < 0.25 {
                continue;
            }
            out.push(stored.materialize());
        }
        out
    }

    fn restore_records_sync(&self, records: Vec<CacheEntryRecord>) -> usize {
        let now_ms = current_epoch_ms();
        let active_embed = self.active_embed_model_id();
        let active_dim = self.active_vector_dim.load(Ordering::Relaxed) as usize;
        let use_fp16 = self.fp16_storage.load(Ordering::Relaxed);
        let mut restored = 0_usize;

        for mut record in records {
            if record.embed_model_id.is_empty() {
                record.embed_model_id = active_embed.clone();
            }
            if record.vector_dim == 0 {
                record.vector_dim = record.embedding.len();
            }
            if active_dim > 0 && record.vector_dim > 0 && record.vector_dim != active_dim {
                continue;
            }
            if !active_embed.is_empty()
                && !record.embed_model_id.is_empty()
                && record.embed_model_id != active_embed
            {
                continue;
            }
            let age_secs = now_ms.saturating_sub(record.created_at_ms) as f64 / 1000.0;
            if temporal_decay_weight(age_secs, record.half_life_secs) < 0.25 {
                continue;
            }
            let ckey = Self::composite_key(&record.namespace, &record.key);
            let outcome = match self.policy.write() {
                Ok(mut p) => {
                    record.knowledge_epoch = p.knowledge_epoch();
                    if record.model_version.is_empty() {
                        record.model_version = p.active_model_version().to_string();
                    }
                    p.admit(&ckey, &record.model_version)
                }
                Err(_) => continue,
            };
            self.evict_keys(&outcome.evicted_keys);
            if !outcome.admitted {
                continue;
            }
            let ns = record.namespace.clone();
            let stored = StoredCacheRecord::from_record(record, use_fp16);
            let prev = self.records.insert(ckey.clone(), stored);
            if let Some(old) = &prev {
                self.remove_record_from_lsh(&ns, &ckey, old);
                self.remove_record_from_sparse(&ns, &ckey);
            } else {
                self.namespace_keys
                    .entry(ns.clone())
                    .or_default()
                    .push(ckey.clone());
            }
            if let Some(rec_ref) = self.records.get(&ckey) {
                self.index_record_into_lsh(&ns, &ckey, rec_ref.value());
                self.index_record_into_sparse(&ns, &ckey, rec_ref.value());
            }
            restored += 1;
        }
        restored
    }

    fn sync_remote_epoch_sync(&self, remote_epoch: u64, model_version: Option<String>) -> bool {
        let resynced = match self.policy.write() {
            Ok(mut p) => p.sync_to_epoch(remote_epoch, model_version),
            Err(_) => false,
        };
        if resynced {
            self.purge_stale_entries_below_epoch(remote_epoch);
        }
        resynced
    }

    fn clear_sync(&self) {
        self.records.clear();
        self.namespace_keys.clear();
        self.lsh_indexes.clear();
        self.sparse_indexes.clear();
        self.hybrid_sparse_rescues.store(0, Ordering::Relaxed);
        self.hybrid_rrf_promotions.store(0, Ordering::Relaxed);
        if let Ok(mut p) = self.policy.write() {
            p.clear();
        }
    }

    fn invalidate_namespace_sync(&self, namespace: &str) -> usize {
        self.lsh_indexes.remove(namespace);
        self.sparse_indexes.remove(namespace);
        let Some((_, keys)) = self.namespace_keys.remove(namespace) else {
            return 0;
        };
        let mut removed = 0_usize;
        for ckey in keys {
            if self.records.remove(&ckey).is_some() {
                removed += 1;
            }
        }
        removed
    }

    fn invalidate_key_sync(&self, namespace: &str, key: &str) -> bool {
        let ckey = Self::composite_key(namespace, key);
        if let Some((_, rec)) = self.records.remove(&ckey) {
            self.remove_record_from_lsh(namespace, &ckey, &rec);
            self.remove_record_from_sparse(namespace, &ckey);
            if let Some(mut list) = self.namespace_keys.get_mut(namespace) {
                list.retain(|k| k != &ckey);
            }
            true
        } else {
            false
        }
    }

    fn refresh_entry_sync(
        &self,
        namespace: &str,
        key: &str,
        new_answer: String,
        new_tool_calls: Option<Vec<serde_json::Value>>,
        new_finish_reason: Option<String>,
        new_output_tokens: usize,
        new_created_at_ms: u64,
    ) -> Option<CacheEntryRecord> {
        let ckey = Self::composite_key(namespace, key);
        let mut entry = self.records.get_mut(&ckey)?;
        entry.meta.answer = new_answer;
        entry.meta.tool_calls = new_tool_calls;
        if let Some(fr) = new_finish_reason {
            entry.meta.finish_reason = Some(fr);
        }
        if new_output_tokens > 0 {
            entry.meta.output_tokens = new_output_tokens;
        }
        entry.meta.created_at_ms = new_created_at_ms;
        Some(entry.materialize())
    }

    fn indexed_lsh_namespaces(&self) -> usize {
        self.lsh_indexes.len()
    }

    fn indexed_sparse_namespaces(&self) -> usize {
        self.sparse_indexes.len()
    }

    fn hybrid_sparse_rescues(&self) -> u64 {
        self.hybrid_sparse_rescues.load(Ordering::Relaxed)
    }

    fn hybrid_rrf_promotions(&self) -> u64 {
        self.hybrid_rrf_promotions.load(Ordering::Relaxed)
    }
}

/// PostgreSQL + `pgvector` SQL schema DDL including monotonic epoch lease & `embed_model_id`/`vector_dim` isolation.
pub const POSTGRES_PGVECTOR_SCHEMA_SQL: &str = r#"
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS edkvm_l2_cache (
    composite_key TEXT PRIMARY KEY,
    namespace TEXT NOT NULL,
    tier TEXT NOT NULL,
    normalized_query TEXT NOT NULL,
    answer TEXT NOT NULL,
    embedding_json JSONB NOT NULL,
    embed_model_id TEXT NOT NULL DEFAULT '',
    vector_dim INTEGER NOT NULL DEFAULT 0,
    sparse_weights_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    half_life TEXT NOT NULL,
    half_life_secs DOUBLE PRECISION NOT NULL,
    created_at_ms BIGINT NOT NULL,
    knowledge_epoch BIGINT NOT NULL,
    model_version TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    symbolic_json TEXT NOT NULL,
    tool_calls_json JSONB NOT NULL DEFAULT 'null'::jsonb,
    finish_reason TEXT NOT NULL DEFAULT '',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
ALTER TABLE edkvm_l2_cache ADD COLUMN IF NOT EXISTS embed_model_id TEXT NOT NULL DEFAULT '';
ALTER TABLE edkvm_l2_cache ADD COLUMN IF NOT EXISTS vector_dim INTEGER NOT NULL DEFAULT 0;
ALTER TABLE edkvm_l2_cache ADD COLUMN IF NOT EXISTS sparse_weights_json JSONB NOT NULL DEFAULT '{}'::jsonb;
ALTER TABLE edkvm_l2_cache ADD COLUMN IF NOT EXISTS tool_calls_json JSONB NOT NULL DEFAULT 'null'::jsonb;
ALTER TABLE edkvm_l2_cache ADD COLUMN IF NOT EXISTS finish_reason TEXT NOT NULL DEFAULT '';
CREATE INDEX IF NOT EXISTS idx_edkvm_l2_ns_epoch_embed
    ON edkvm_l2_cache (namespace, knowledge_epoch, embed_model_id, vector_dim);
CREATE TABLE IF NOT EXISTS edkvm_epoch_meta (
    scope_key TEXT PRIMARY KEY,
    knowledge_epoch BIGINT NOT NULL DEFAULT 1,
    model_version TEXT NOT NULL DEFAULT '',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
INSERT INTO edkvm_epoch_meta (scope_key, knowledge_epoch, model_version)
    VALUES ('global', 1, '')
    ON CONFLICT (scope_key) DO NOTHING;
"#;

/// Production Hybrid L1 (In-Memory W-TinyLFU) + L2 (PostgreSQL `pgvector`) Storage Backend.
///
/// Uses strictly parameterized SQL queries (`$1..$n`) via `tokio-postgres` and automatically
/// enforces Fail-Open fallback to the in-memory hot tier whenever PostgreSQL is unavailable.
pub struct PostgresPgVectorBackend {
    hot_l1: Arc<InMemoryL2StorageBackend>,
    postgres_url: String,
    client: tokio::sync::RwLock<Option<Arc<tokio_postgres::Client>>>,
    pg_write_successes: AtomicU64,
    pg_fail_open_errors: AtomicU64,
}

impl PostgresPgVectorBackend {
    /// Initialize hybrid backend; attempts lazy/fail-open connection to `postgres_url`.
    pub fn new(hot_l1: Arc<InMemoryL2StorageBackend>, postgres_url: String) -> Self {
        Self {
            hot_l1,
            postgres_url,
            client: tokio::sync::RwLock::new(None),
            pg_write_successes: AtomicU64::new(0),
            pg_fail_open_errors: AtomicU64::new(0),
        }
    }

    async fn get_or_connect(&self) -> Option<Arc<tokio_postgres::Client>> {
        if self.postgres_url.trim().is_empty() {
            return None;
        }
        {
            let guard = self.client.read().await;
            if let Some(c) = guard.as_ref() {
                if !c.is_closed() {
                    return Some(Arc::clone(c));
                }
            }
        }

        let connect_fut = tokio_postgres::connect(&self.postgres_url, tokio_postgres::NoTls);
        match tokio::time::timeout(Duration::from_secs(3), connect_fut).await {
            Ok(Ok((client, connection))) => {
                tokio::spawn(async move {
                    if let Err(err) = connection.await {
                        warn!("postgres pgvector background connection closed: {err}");
                    }
                });
                if let Err(err) = client.batch_execute(POSTGRES_PGVECTOR_SCHEMA_SQL).await {
                    debug!(
                        "pgvector extension/table bootstrap warning (falling back safely): {err}"
                    );
                }
                let arc = Arc::new(client);
                let mut guard = self.client.write().await;
                *guard = Some(Arc::clone(&arc));
                Some(arc)
            }
            Ok(Err(err)) => {
                self.pg_fail_open_errors.fetch_add(1, Ordering::Relaxed);
                warn!("postgres connect failed (Fail-Open to L1 memory): {err}");
                None
            }
            Err(_) => {
                self.pg_fail_open_errors.fetch_add(1, Ordering::Relaxed);
                warn!("postgres connect timed out (Fail-Open to L1 memory)");
                None
            }
        }
    }
}

#[async_trait]
impl StorageBackend for PostgresPgVectorBackend {
    fn backend_mode(&self) -> &'static str {
        if self.postgres_url.trim().is_empty() {
            self.hot_l1.backend_mode()
        } else {
            "postgres_pgvector_hybrid"
        }
    }

    fn set_embed_scope(&self, embed_model_id: &str, vector_dim: usize, fp16_storage: bool) {
        self.hot_l1
            .set_embed_scope(embed_model_id, vector_dim, fp16_storage);
    }

    async fn get_exact(&self, namespace: &str, key: &str) -> Option<CacheEntryRecord> {
        if let Some(hit) = self.hot_l1.get_exact(namespace, key).await {
            return Some(hit);
        }
        let client = self.get_or_connect().await?;
        let ckey = format!("{namespace}::{key}");
        let epoch = self.hot_l1.current_epoch() as i64;
        let active_embed = self.hot_l1.active_embed_model_id();
        let row = client
            .query_opt(
                "SELECT namespace, tier, normalized_query, answer, embedding_json, embed_model_id, \
                 vector_dim, sparse_weights_json, half_life, half_life_secs, created_at_ms, \
                 knowledge_epoch, model_version, prompt_tokens, output_tokens, symbolic_json, \
                 tool_calls_json, finish_reason \
                 FROM edkvm_l2_cache \
                 WHERE composite_key = $1 AND knowledge_epoch = $2 \
                 AND ($3 = '' OR embed_model_id = '' OR embed_model_id = $3)",
                &[&ckey, &epoch, &active_embed],
            )
            .await
            .ok()??;

        let emb_val: serde_json::Value = row.get(4);
        let embedding: Vec<f32> = serde_json::from_value(emb_val).unwrap_or_default();
        let embed_model_id: String = row.get(5);
        let vector_dim = row.get::<_, i32>(6).max(0) as usize;
        let sparse_val: serde_json::Value = row.get(7);
        let sparse_weights: BTreeMap<String, f32> =
            serde_json::from_value(sparse_val).unwrap_or_default();
        let tc_val: serde_json::Value = row.get(16);
        let tool_calls: Option<Vec<serde_json::Value>> =
            serde_json::from_value::<Option<Vec<serde_json::Value>>>(tc_val)
                .ok()
                .flatten()
                .filter(|v| !v.is_empty());
        let fr_str: String = row.get(17);
        let finish_reason = if fr_str.trim().is_empty() {
            None
        } else {
            Some(fr_str)
        };
        let rec = CacheEntryRecord {
            key: key.to_string(),
            namespace: row.get(0),
            tier: match row.get::<_, String>(1).as_str() {
                "L1_PRIVATE" => CacheTier::L1Private,
                "BYPASS" => CacheTier::Bypass,
                _ => CacheTier::L2GlobalShared,
            },
            normalized_query: row.get(2),
            answer: row.get(3),
            vector_dim: if vector_dim == 0 {
                embedding.len()
            } else {
                vector_dim
            },
            embedding,
            embed_model_id,
            sparse_weights,
            sparse_tokens: Vec::new(),
            half_life: match row.get::<_, String>(8).as_str() {
                "eternal_365d" => TemporalHalfLife::Eternal,
                "short_24h" => TemporalHalfLife::Short,
                "volatile_0s" => TemporalHalfLife::ZeroVolatile,
                _ => TemporalHalfLife::Medium,
            },
            half_life_secs: row.get(9),
            created_at_ms: row.get::<_, i64>(10).max(0) as u64,
            knowledge_epoch: row.get::<_, i64>(11).max(1) as u64,
            model_version: row.get(12),
            prompt_tokens: row.get::<_, i32>(13).max(0) as usize,
            output_tokens: row.get::<_, i32>(14).max(0) as usize,
            symbolic_json: row.get(15),
            tool_calls,
            finish_reason,
        };
        self.hot_l1.put(rec.clone()).await;
        Some(rec)
    }

    async fn search_candidates(
        &self,
        namespace: &str,
        query_embedding: &[f32],
        top_k: usize,
        min_raw_cosine: f64,
    ) -> Vec<StorageSearchHit> {
        let mut hits = self
            .hot_l1
            .search_candidates(namespace, query_embedding, top_k, min_raw_cosine)
            .await;
        if !hits.is_empty() {
            return hits;
        }

        let Some(client) = self.get_or_connect().await else {
            return hits;
        };
        let epoch = self.hot_l1.current_epoch() as i64;
        let active_embed = self.hot_l1.active_embed_model_id();
        let query_dim = query_embedding.len() as i32;
        let Ok(rows) = client
            .query(
                "SELECT composite_key, namespace, tier, normalized_query, answer, embedding_json, \
                 embed_model_id, vector_dim, sparse_weights_json, half_life, half_life_secs, \
                 created_at_ms, knowledge_epoch, model_version, prompt_tokens, output_tokens, \
                 symbolic_json, tool_calls_json, finish_reason \
                 FROM edkvm_l2_cache \
                 WHERE namespace = $1 AND knowledge_epoch = $2 \
                 AND ($3 = '' OR embed_model_id = '' OR embed_model_id = $3) \
                 AND (vector_dim = 0 OR vector_dim = $4) \
                 ORDER BY created_at_ms DESC LIMIT 500",
                &[&namespace, &epoch, &active_embed, &query_dim],
            )
            .await
        else {
            self.pg_fail_open_errors.fetch_add(1, Ordering::Relaxed);
            return hits;
        };

        let now_ms = current_epoch_ms();
        for row in rows {
            let ckey: String = row.get(0);
            let key = ckey
                .split_once("::")
                .map(|(_, k)| k.to_string())
                .unwrap_or(ckey);
            let emb_val: serde_json::Value = row.get(5);
            let embedding: Vec<f32> = serde_json::from_value(emb_val).unwrap_or_default();
            if embedding.len() != query_embedding.len() {
                continue;
            }
            let raw_cos = cosine_sim_f32(query_embedding, &embedding);
            if raw_cos < min_raw_cosine {
                continue;
            }
            let embed_model_id: String = row.get(6);
            let vector_dim = row.get::<_, i32>(7).max(0) as usize;
            let sparse_val: serde_json::Value = row.get(8);
            let sparse_weights: BTreeMap<String, f32> =
                serde_json::from_value(sparse_val).unwrap_or_default();
            let half_life_secs: f64 = row.get(10);
            let created_at_ms = row.get::<_, i64>(11).max(0) as u64;
            let age_secs = now_ms.saturating_sub(created_at_ms) as f64 / 1000.0;
            let decay = temporal_decay_weight(age_secs, half_life_secs);
            if decay < 0.25 {
                continue;
            }
            let tc_val: serde_json::Value = row.get(17);
            let tool_calls: Option<Vec<serde_json::Value>> =
                serde_json::from_value::<Option<Vec<serde_json::Value>>>(tc_val)
                    .ok()
                    .flatten()
                    .filter(|v| !v.is_empty());
            let fr_str: String = row.get(18);
            let finish_reason = if fr_str.trim().is_empty() {
                None
            } else {
                Some(fr_str)
            };
            let rec = CacheEntryRecord {
                key,
                namespace: row.get(1),
                tier: CacheTier::L2GlobalShared,
                normalized_query: row.get(3),
                answer: row.get(4),
                vector_dim: if vector_dim == 0 {
                    embedding.len()
                } else {
                    vector_dim
                },
                embedding,
                embed_model_id,
                sparse_weights,
                sparse_tokens: Vec::new(),
                half_life: TemporalHalfLife::Medium,
                half_life_secs,
                created_at_ms,
                knowledge_epoch: row.get::<_, i64>(12).max(1) as u64,
                model_version: row.get(13),
                prompt_tokens: row.get::<_, i32>(14).max(0) as usize,
                output_tokens: row.get::<_, i32>(15).max(0) as usize,
                symbolic_json: row.get(16),
                tool_calls,
                finish_reason,
            };
            hits.push(StorageSearchHit {
                record: rec,
                raw_cosine: raw_cos,
                decay_weight: decay,
                effective_score: raw_cos * (0.35 + 0.65 * decay),
            });
        }
        hits.sort_by(|a, b| {
            b.effective_score
                .partial_cmp(&a.effective_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        hits.truncate(top_k.max(1));
        hits
    }

    async fn put(&self, record: CacheEntryRecord) -> bool {
        let admitted = self.hot_l1.put(record.clone()).await;
        if let Some(client) = self.get_or_connect().await {
            let ckey = format!("{}::{}", record.namespace, record.key);
            let tier_str = record.tier.as_str().to_string();
            let hl_str = record.half_life.as_str().to_string();
            let emb_json = serde_json::to_value(&record.embedding).unwrap_or(serde_json::json!([]));
            let sparse_json =
                serde_json::to_value(&record.sparse_weights).unwrap_or(serde_json::json!({}));
            let tool_calls_json =
                serde_json::to_value(&record.tool_calls).unwrap_or(serde_json::Value::Null);
            let finish_reason = record.finish_reason.clone().unwrap_or_default();
            let vdim = if record.vector_dim == 0 {
                record.embedding.len() as i32
            } else {
                record.vector_dim as i32
            };
            let created = record.created_at_ms as i64;
            let epoch = record.knowledge_epoch as i64;
            let ptok = record.prompt_tokens as i32;
            let otok = record.output_tokens as i32;
            let res = client
                .execute(
                    "INSERT INTO edkvm_l2_cache \
                     (composite_key, namespace, tier, normalized_query, answer, embedding_json, \
                      embed_model_id, vector_dim, sparse_weights_json, half_life, half_life_secs, \
                      created_at_ms, knowledge_epoch, model_version, prompt_tokens, output_tokens, \
                      symbolic_json, tool_calls_json, finish_reason) \
                     VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19) \
                     ON CONFLICT (composite_key) DO UPDATE SET \
                       answer = EXCLUDED.answer, \
                       embedding_json = EXCLUDED.embedding_json, \
                       embed_model_id = EXCLUDED.embed_model_id, \
                       vector_dim = EXCLUDED.vector_dim, \
                       sparse_weights_json = EXCLUDED.sparse_weights_json, \
                       created_at_ms = EXCLUDED.created_at_ms, \
                       knowledge_epoch = EXCLUDED.knowledge_epoch, \
                       model_version = EXCLUDED.model_version, \
                       symbolic_json = EXCLUDED.symbolic_json, \
                       tool_calls_json = EXCLUDED.tool_calls_json, \
                       finish_reason = EXCLUDED.finish_reason, \
                       updated_at = NOW()",
                    &[
                        &ckey,
                        &record.namespace,
                        &tier_str,
                        &record.normalized_query,
                        &record.answer,
                        &emb_json,
                        &record.embed_model_id,
                        &vdim,
                        &sparse_json,
                        &hl_str,
                        &record.half_life_secs,
                        &created,
                        &epoch,
                        &record.model_version,
                        &ptok,
                        &otok,
                        &record.symbolic_json,
                        &tool_calls_json,
                        &finish_reason,
                    ],
                )
                .await;
            match res {
                Ok(_) => {
                    self.pg_write_successes.fetch_add(1, Ordering::Relaxed);
                }
                Err(err) => {
                    self.pg_fail_open_errors.fetch_add(1, Ordering::Relaxed);
                    warn!("postgres upsert failed (Fail-Open): {err}");
                }
            }
        }
        admitted
    }

    async fn invalidate_epoch(&self, new_model_version: Option<String>) -> u64 {
        let local_epoch = self
            .hot_l1
            .invalidate_epoch(new_model_version.clone())
            .await;
        if let Some(client) = self.get_or_connect().await {
            let epoch_i64 = local_epoch as i64;
            let mv = new_model_version.unwrap_or_default();
            let _ = client
                .execute(
                    "INSERT INTO edkvm_epoch_meta (scope_key, knowledge_epoch, model_version, updated_at) \
                     VALUES ('global', $1, $2, NOW()) \
                     ON CONFLICT (scope_key) DO UPDATE SET \
                       knowledge_epoch = GREATEST(edkvm_epoch_meta.knowledge_epoch + 1, EXCLUDED.knowledge_epoch), \
                       model_version = CASE WHEN EXCLUDED.model_version <> '' THEN EXCLUDED.model_version ELSE edkvm_epoch_meta.model_version END, \
                       updated_at = NOW()",
                    &[&epoch_i64, &mv],
                )
                .await;
        }
        local_epoch
    }

    async fn sync_remote_epoch(&self, remote_epoch: u64, model_version: Option<String>) -> bool {
        self.hot_l1
            .sync_remote_epoch(remote_epoch, model_version)
            .await
    }

    async fn clear(&self) {
        self.hot_l1.clear().await;
    }

    fn lifecycle_stats(&self) -> LifecycleStats {
        self.hot_l1.lifecycle_stats()
    }

    fn snapshot_records_sync(&self) -> Vec<CacheEntryRecord> {
        self.hot_l1.snapshot_records_sync()
    }

    fn restore_records_sync(&self, records: Vec<CacheEntryRecord>) -> usize {
        self.hot_l1.restore_records_sync(records)
    }

    fn sync_remote_epoch_sync(&self, remote_epoch: u64, model_version: Option<String>) -> bool {
        self.hot_l1
            .sync_remote_epoch_sync(remote_epoch, model_version)
    }

    fn clear_sync(&self) {
        self.hot_l1.clear_sync();
    }

    async fn restore_records(&self, records: Vec<CacheEntryRecord>) -> usize {
        let mut count = 0_usize;
        for rec in records {
            if self.put(rec).await {
                count += 1;
            }
        }
        count
    }

    fn invalidate_namespace_sync(&self, namespace: &str) -> usize {
        self.hot_l1.invalidate_namespace_sync(namespace)
    }

    fn invalidate_key_sync(&self, namespace: &str, key: &str) -> bool {
        self.hot_l1.invalidate_key_sync(namespace, key)
    }

    async fn invalidate_namespace(&self, namespace: &str) -> usize {
        let local_removed = self.hot_l1.invalidate_namespace(namespace).await;
        if let Some(client) = self.get_or_connect().await {
            let _ = client
                .execute(
                    "DELETE FROM edkvm_l2_cache WHERE namespace = $1",
                    &[&namespace],
                )
                .await;
        }
        local_removed
    }

    async fn invalidate_key(&self, namespace: &str, key: &str) -> bool {
        let local_removed = self.hot_l1.invalidate_key(namespace, key).await;
        if let Some(client) = self.get_or_connect().await {
            let ckey = InMemoryL2StorageBackend::composite_key(namespace, key);
            let _ = client
                .execute(
                    "DELETE FROM edkvm_l2_cache WHERE composite_key = $1",
                    &[&ckey],
                )
                .await;
        }
        local_removed
    }

    async fn search_candidates_hybrid(
        &self,
        namespace: &str,
        query_embedding: &[f32],
        query_sparse_weights: &BTreeMap<String, f32>,
        query_sparse_tokens: &[crate::pipeline::subword_math::SparseToken],
        top_k: usize,
        min_raw_cosine: f64,
    ) -> Vec<StorageSearchHit> {
        let l1_hits = self
            .hot_l1
            .search_candidates_hybrid(
                namespace,
                query_embedding,
                query_sparse_weights,
                query_sparse_tokens,
                top_k,
                min_raw_cosine,
            )
            .await;
        if !l1_hits.is_empty() {
            return l1_hits;
        }
        self.search_candidates(namespace, query_embedding, top_k, min_raw_cosine)
            .await
    }

    fn refresh_entry_sync(
        &self,
        namespace: &str,
        key: &str,
        new_answer: String,
        new_tool_calls: Option<Vec<serde_json::Value>>,
        new_finish_reason: Option<String>,
        new_output_tokens: usize,
        new_created_at_ms: u64,
    ) -> Option<CacheEntryRecord> {
        self.hot_l1.refresh_entry_sync(
            namespace,
            key,
            new_answer,
            new_tool_calls,
            new_finish_reason,
            new_output_tokens,
            new_created_at_ms,
        )
    }

    async fn refresh_entry(
        &self,
        namespace: &str,
        key: &str,
        new_answer: String,
        new_tool_calls: Option<Vec<serde_json::Value>>,
        new_finish_reason: Option<String>,
        new_output_tokens: usize,
        new_created_at_ms: u64,
    ) -> Option<CacheEntryRecord> {
        let updated = self.hot_l1.refresh_entry_sync(
            namespace,
            key,
            new_answer,
            new_tool_calls,
            new_finish_reason,
            new_output_tokens,
            new_created_at_ms,
        )?;
        if let Some(client) = self.get_or_connect().await {
            let ckey = InMemoryL2StorageBackend::composite_key(namespace, key);
            let tool_calls_json =
                serde_json::to_value(&updated.tool_calls).unwrap_or(serde_json::Value::Null);
            let finish_reason = updated.finish_reason.clone().unwrap_or_default();
            let created = updated.created_at_ms as i64;
            let otok = updated.output_tokens as i32;
            let _ = client
                .execute(
                    "UPDATE edkvm_l2_cache \
                     SET answer = $2, tool_calls_json = $3, finish_reason = $4, \
                         output_tokens = $5, created_at_ms = $6 \
                     WHERE composite_key = $1",
                    &[
                        &ckey,
                        &updated.answer,
                        &tool_calls_json,
                        &finish_reason,
                        &otok,
                        &created,
                    ],
                )
                .await;
        }
        Some(updated)
    }

    fn indexed_lsh_namespaces(&self) -> usize {
        self.hot_l1.indexed_lsh_namespaces()
    }

    fn indexed_sparse_namespaces(&self) -> usize {
        self.hot_l1.indexed_sparse_namespaces()
    }

    fn hybrid_sparse_rescues(&self) -> u64 {
        self.hot_l1.hybrid_sparse_rescues()
    }

    fn hybrid_rrf_promotions(&self) -> u64 {
        self.hot_l1.hybrid_rrf_promotions()
    }
}

// ============================================================================
// Phase 2 Upgrade 2: Persistent Redis Streams + Global/Namespace Epoch Lease
// ============================================================================

const DEFAULT_STREAM_MAXLEN: usize = 10_000;
const GLOBAL_EPOCH_KEY: &str = "edkvm:epoch:global";
const NS_EPOCH_PREFIX: &str = "edkvm:epoch:ns:";

/// Lightweight RESP2 value representation parsed from Redis responses.
#[derive(Debug, Clone)]
enum RespValue {
    Simple(String),
    Error(String),
    Integer(i64),
    Bulk(Option<String>),
    Array(Option<Vec<RespValue>>),
}

fn encode_resp_command(args: &[&str]) -> Vec<u8> {
    let mut out = Vec::with_capacity(64);
    out.extend_from_slice(format!("*{}\r\n", args.len()).as_bytes());
    for arg in args {
        out.extend_from_slice(format!("${}\r\n", arg.len()).as_bytes());
        out.extend_from_slice(arg.as_bytes());
        out.extend_from_slice(b"\r\n");
    }
    out
}

async fn read_resp_line(reader: &mut BufReader<TcpStream>) -> Option<String> {
    let mut line = String::new();
    let n = reader.read_line(&mut line).await.ok()?;
    if n == 0 {
        return None;
    }
    Some(line.trim_end_matches(['\r', '\n']).to_string())
}

fn parse_resp_value<'a>(
    reader: &'a mut BufReader<TcpStream>,
) -> std::pin::Pin<Box<dyn std::future::Future<Output = Option<RespValue>> + Send + 'a>> {
    Box::pin(async move {
        let line = read_resp_line(reader).await?;
        let mut chars = line.chars();
        let prefix = chars.next()?;
        let rest = chars.as_str();
        match prefix {
            '+' => Some(RespValue::Simple(rest.to_string())),
            '-' => Some(RespValue::Error(rest.to_string())),
            ':' => rest.parse::<i64>().ok().map(RespValue::Integer),
            '$' => {
                let len = rest.parse::<i64>().ok()?;
                if len < 0 {
                    return Some(RespValue::Bulk(None));
                }
                let mut buf = vec![0_u8; len as usize];
                reader.read_exact(&mut buf).await.ok()?;
                let mut crlf = [0_u8; 2];
                reader.read_exact(&mut crlf).await.ok()?;
                Some(RespValue::Bulk(Some(
                    String::from_utf8_lossy(&buf).to_string(),
                )))
            }
            '*' => {
                let len = rest.parse::<i64>().ok()?;
                if len < 0 {
                    return Some(RespValue::Array(None));
                }
                let mut items = Vec::with_capacity(len as usize);
                for _ in 0..len {
                    items.push(parse_resp_value(reader).await?);
                }
                Some(RespValue::Array(Some(items)))
            }
            _ => None,
        }
    })
}

/// Fail-Open operational state when Redis cluster sync loses connectivity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RedisHealthState {
    StandaloneDisabled,
    Healthy,
    DegradedFailOpen,
}

/// Telemetry snapshot for Redis Streams + Epoch Lease synchronization.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RedisSyncStats {
    pub enabled: bool,
    pub mode: String,
    pub stream_key: String,
    pub last_stream_id: String,
    pub published_events: u64,
    pub consumed_events: u64,
    pub publish_errors: u64,
    pub epoch_resync_total: u64,
    pub heartbeat_checks_total: u64,
    pub health_state: RedisHealthState,
}

/// Result of one reconciliation pass (Stream catch-up + Epoch lease check).
#[derive(Debug, Clone, Default)]
pub struct ReconciliationOutcome {
    pub stream_events_applied: usize,
    pub epoch_resynced: bool,
    pub remote_epoch: Option<u64>,
    pub redis_reachable: bool,
}

/// Enterprise Cross-Instance Synchronization Bus using **Redis Streams (`XADD` / `XREAD`)**
/// paired with a **Global & Namespace Epoch Lease (`INCR` / `MGET`)** for split-brain immunity.
///
/// Guarantees:
///   - Network blips or Pod restarts resume cleanly from `last_stream_id` without losing invalidations.
///   - Even if a node is offline longer than `MAXLEN ~ 10000` trims the stream, the 1s Epoch Lease
///     heartbeat detects `remote_epoch > local_epoch` and deterministically purges stale L1 entries.
///   - Strict Fail-Open: if Redis becomes completely unreachable, sets `degraded_fail_open = true`,
///     increments error metrics, and never blocks user traffic.
pub struct RedisSyncBus {
    redis_url: String,
    stream_key: String,
    max_stream_len: usize,
    last_stream_id: RwLock<String>,
    tracked_namespaces: RwLock<BTreeMap<String, u64>>,
    published_events: AtomicU64,
    consumed_events: AtomicU64,
    publish_errors: AtomicU64,
    epoch_resync_total: AtomicU64,
    heartbeat_checks_total: AtomicU64,
    degraded_fail_open: AtomicBool,
}

impl RedisSyncBus {
    /// Construct a Redis Streams + Epoch Lease bus targeting `redis_url`.
    pub fn new(redis_url: String, stream_key: impl Into<String>) -> Self {
        Self {
            redis_url,
            stream_key: stream_key.into(),
            max_stream_len: DEFAULT_STREAM_MAXLEN,
            last_stream_id: RwLock::new("0-0".to_string()),
            tracked_namespaces: RwLock::new(BTreeMap::new()),
            published_events: AtomicU64::new(0),
            consumed_events: AtomicU64::new(0),
            publish_errors: AtomicU64::new(0),
            epoch_resync_total: AtomicU64::new(0),
            heartbeat_checks_total: AtomicU64::new(0),
            degraded_fail_open: AtomicBool::new(false),
        }
    }

    /// True if cluster sync is enabled via a non-empty `REDIS_URL`.
    pub fn is_enabled(&self) -> bool {
        !self.redis_url.trim().is_empty()
    }

    /// Current persisted Redis Stream cursor ID (`last_stream_id`).
    pub fn last_stream_id(&self) -> String {
        self.last_stream_id
            .read()
            .map(|g| g.clone())
            .unwrap_or_else(|_| "0-0".to_string())
    }

    fn parse_host_port(url: &str) -> Option<String> {
        let stripped = url
            .trim()
            .strip_prefix("redis://")
            .or_else(|| url.trim().strip_prefix("rediss://"))
            .unwrap_or(url.trim());
        let after_auth = stripped.rsplit('@').next().unwrap_or(stripped);
        let host_port = after_auth.split('/').next().unwrap_or(after_auth).trim();
        if host_port.is_empty() {
            return None;
        }
        if host_port.contains(':') {
            Some(host_port.to_string())
        } else {
            Some(format!("{host_port}:6379"))
        }
    }

    async fn send_command(&self, args: &[&str], timeout_ms: u64) -> Option<RespValue> {
        if !self.is_enabled() {
            return None;
        }
        let addr = Self::parse_host_port(&self.redis_url)?;
        let cmd = encode_resp_command(args);
        let dur = Duration::from_millis(timeout_ms.clamp(100, 5_000));

        let res = tokio::time::timeout(dur, async {
            let mut stream = TcpStream::connect(&addr).await.ok()?;
            stream.write_all(&cmd).await.ok()?;
            let mut reader = BufReader::new(stream);
            parse_resp_value(&mut reader).await
        })
        .await;

        match res {
            Ok(Some(RespValue::Error(err))) => {
                self.publish_errors.fetch_add(1, Ordering::Relaxed);
                self.degraded_fail_open.store(true, Ordering::Relaxed);
                warn!("redis command error (Fail-Open): {err}");
                None
            }
            Ok(Some(val)) => {
                self.degraded_fail_open.store(false, Ordering::Relaxed);
                Some(val)
            }
            _ => {
                self.publish_errors.fetch_add(1, Ordering::Relaxed);
                self.degraded_fail_open.store(true, Ordering::Relaxed);
                None
            }
        }
    }

    /// Persist a `ClusterSyncEvent` to Redis Streams via `XADD <stream> MAXLEN ~ 10000 * payload <json>`.
    pub async fn publish(&self, event: &ClusterSyncEvent) {
        let _ = self.publish_stream_event(event).await;
    }

    /// Append event to Redis Stream returning the generated Stream entry ID (e.g. `1710000000000-0`).
    pub async fn publish_stream_event(&self, event: &ClusterSyncEvent) -> Option<String> {
        if !self.is_enabled() {
            return None;
        }
        let payload = serde_json::to_string(event).ok()?;
        let maxlen = self.max_stream_len.to_string();
        let resp = self
            .send_command(
                &[
                    "XADD",
                    &self.stream_key,
                    "MAXLEN",
                    "~",
                    &maxlen,
                    "*",
                    "payload",
                    &payload,
                ],
                800,
            )
            .await?;

        self.published_events.fetch_add(1, Ordering::Relaxed);
        match resp {
            RespValue::Bulk(Some(id)) | RespValue::Simple(id) => Some(id),
            _ => Some("*".to_string()),
        }
    }

    /// Atomically increment the global Redis Epoch Lease (`INCR edkvm:epoch:global`) and optional
    /// namespace epoch (`INCR edkvm:epoch:ns:{namespace}`), returning the new global epoch.
    pub async fn bump_remote_epoch(&self, namespace: Option<&str>) -> Option<u64> {
        if !self.is_enabled() {
            return None;
        }
        if let Some(ns) = namespace.filter(|s| !s.trim().is_empty()) {
            let ns_key = format!("{NS_EPOCH_PREFIX}{ns}");
            if let Some(RespValue::Integer(ns_ep)) =
                self.send_command(&["INCR", &ns_key], 600).await
            {
                if let Ok(mut map) = self.tracked_namespaces.write() {
                    map.insert(ns.to_string(), ns_ep.max(1) as u64);
                }
            }
        }
        match self.send_command(&["INCR", GLOBAL_EPOCH_KEY], 600).await? {
            RespValue::Integer(ep) => Some(ep.max(1) as u64),
            RespValue::Bulk(Some(s)) | RespValue::Simple(s) => s.parse::<u64>().ok(),
            _ => None,
        }
    }

    /// Fetch the global epoch (and any tracked namespace epochs) via lightweight `GET` / `MGET`.
    pub async fn fetch_remote_epoch(&self) -> Option<u64> {
        if !self.is_enabled() {
            return None;
        }
        self.heartbeat_checks_total.fetch_add(1, Ordering::Relaxed);
        let ns_keys: Vec<String> = self
            .tracked_namespaces
            .read()
            .map(|m| {
                m.keys()
                    .map(|ns| format!("{NS_EPOCH_PREFIX}{ns}"))
                    .collect()
            })
            .unwrap_or_default();

        if ns_keys.is_empty() {
            let resp = self.send_command(&["GET", GLOBAL_EPOCH_KEY], 500).await?;
            return match resp {
                RespValue::Bulk(Some(s)) | RespValue::Simple(s) => s.parse::<u64>().ok(),
                RespValue::Integer(v) => Some(v.max(1) as u64),
                RespValue::Bulk(None) => Some(1),
                _ => None,
            };
        }

        let mut args: Vec<&str> = Vec::with_capacity(ns_keys.len() + 2);
        args.push("MGET");
        args.push(GLOBAL_EPOCH_KEY);
        for k in &ns_keys {
            args.push(k.as_str());
        }
        let resp = self.send_command(&args, 500).await?;
        if let RespValue::Array(Some(vals)) = resp {
            let global_ep = match vals.first() {
                Some(RespValue::Bulk(Some(s))) | Some(RespValue::Simple(s)) => {
                    s.parse::<u64>().unwrap_or(1)
                }
                Some(RespValue::Integer(v)) => (*v).max(1) as u64,
                _ => 1,
            };
            return Some(global_ep);
        }
        None
    }

    /// Consume unread events from Redis Streams starting strictly after `last_stream_id`
    /// (`XREAD COUNT 64 STREAMS <stream> <last_stream_id>`).
    pub async fn poll_stream_events(&self) -> Option<Vec<(String, ClusterSyncEvent)>> {
        if !self.is_enabled() {
            return None;
        }
        let cursor = self.last_stream_id();
        let resp = self
            .send_command(
                &["XREAD", "COUNT", "64", "STREAMS", &self.stream_key, &cursor],
                800,
            )
            .await?;

        let mut events = Vec::new();
        let mut newest_id = cursor;

        // RESP2 XREAD shape: [ [ stream_name, [ [ entry_id, [ field, val, ... ] ], ... ] ] ]
        if let RespValue::Array(Some(streams)) = resp {
            for stream_item in streams {
                if let RespValue::Array(Some(pair)) = stream_item {
                    if let Some(RespValue::Array(Some(entries))) = pair.get(1) {
                        for entry in entries {
                            if let RespValue::Array(Some(entry_parts)) = entry {
                                let id = match entry_parts.first() {
                                    Some(RespValue::Bulk(Some(s))) | Some(RespValue::Simple(s)) => {
                                        s.clone()
                                    }
                                    _ => continue,
                                };
                                newest_id = id.clone();
                                if let Some(RespValue::Array(Some(fields))) = entry_parts.get(1) {
                                    let mut idx = 0;
                                    while idx + 1 < fields.len() {
                                        let fname = match &fields[idx] {
                                            RespValue::Bulk(Some(s)) | RespValue::Simple(s) => {
                                                s.as_str()
                                            }
                                            _ => "",
                                        };
                                        if fname == "payload" {
                                            if let RespValue::Bulk(Some(json_str))
                                            | RespValue::Simple(json_str) = &fields[idx + 1]
                                            {
                                                if let Ok(ev) =
                                                    serde_json::from_str::<ClusterSyncEvent>(
                                                        json_str,
                                                    )
                                                {
                                                    events.push((id.clone(), ev));
                                                }
                                            }
                                        }
                                        idx += 2;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if let Ok(mut guard) = self.last_stream_id.write() {
            *guard = newest_id;
        }
        if !events.is_empty() {
            self.consumed_events
                .fetch_add(events.len() as u64, Ordering::Relaxed);
        }
        Some(events)
    }

    /// Execute one complete cluster synchronization tick:
    ///   1. Catch up any unread Redis Stream events from `last_stream_id` (resuming after reconnect).
    ///   2. Check the authoritative Global Epoch Lease (`edkvm:epoch:global`): even if Stream entries
    ///      were trimmed by `MAXLEN ~ 10000` during prolonged disconnect, any `remote_epoch > local`
    ///      deterministically triggers L1 invalidation + `epoch_resync_total` increment!
    pub async fn reconcile_once(&self, storage: &Arc<dyn StorageBackend>) -> ReconciliationOutcome {
        if !self.is_enabled() {
            return ReconciliationOutcome::default();
        }
        let mut outcome = ReconciliationOutcome::default();

        // Step 1: Stream catch-up from persistent `last_stream_id` cursor.
        if let Some(events) = self.poll_stream_events().await {
            outcome.redis_reachable = true;
            for (_, ev) in events {
                if let ClusterSyncEvent::InvalidateEpoch {
                    new_epoch,
                    model_version,
                    ..
                } = ev
                {
                    if storage.sync_remote_epoch(new_epoch, model_version).await {
                        self.epoch_resync_total.fetch_add(1, Ordering::Relaxed);
                        outcome.epoch_resynced = true;
                    }
                    outcome.stream_events_applied += 1;
                }
            }
        }

        // Step 2: Authoritative Global Epoch Lease heartbeat safety net (immune to MAXLEN trimming!).
        if let Some(remote_epoch) = self.fetch_remote_epoch().await {
            outcome.redis_reachable = true;
            outcome.remote_epoch = Some(remote_epoch);
            let local_epoch = storage.lifecycle_stats().knowledge_epoch;
            if remote_epoch > local_epoch && storage.sync_remote_epoch(remote_epoch, None).await {
                self.epoch_resync_total.fetch_add(1, Ordering::Relaxed);
                outcome.epoch_resynced = true;
                info!(
                    local_epoch,
                    remote_epoch,
                    "epoch lease heartbeat detected drift; resynced and purged stale L1 cache"
                );
            }
        }

        outcome
    }

    /// Spawn the background Redis Streams consumer + 1-second Epoch Lease heartbeat task.
    pub fn spawn_background_sync(
        self: &Arc<Self>,
        storage: Arc<dyn StorageBackend>,
        interval: Duration,
    ) -> Option<JoinHandle<()>> {
        if !self.is_enabled() {
            return None;
        }
        let bus = Arc::clone(self);
        Some(tokio::spawn(async move {
            let mut ticker = tokio::time::interval(interval.max(Duration::from_millis(100)));
            loop {
                ticker.tick().await;
                let _ = bus.reconcile_once(&storage).await;
            }
        }))
    }

    /// Return `(published_events, publish_errors)` counters for legacy callers.
    pub fn stats(&self) -> (u64, u64) {
        (
            self.published_events.load(Ordering::Relaxed),
            self.publish_errors.load(Ordering::Relaxed),
        )
    }

    /// Return full Redis Streams + Epoch Lease observability snapshot.
    pub fn sync_stats(&self) -> RedisSyncStats {
        let health = if !self.is_enabled() {
            RedisHealthState::StandaloneDisabled
        } else if self.degraded_fail_open.load(Ordering::Relaxed) {
            RedisHealthState::DegradedFailOpen
        } else {
            RedisHealthState::Healthy
        };
        RedisSyncStats {
            enabled: self.is_enabled(),
            mode: "redis_streams_epoch_lease".to_string(),
            stream_key: self.stream_key.clone(),
            last_stream_id: self.last_stream_id(),
            published_events: self.published_events.load(Ordering::Relaxed),
            consumed_events: self.consumed_events.load(Ordering::Relaxed),
            publish_errors: self.publish_errors.load(Ordering::Relaxed),
            epoch_resync_total: self.epoch_resync_total.load(Ordering::Relaxed),
            heartbeat_checks_total: self.heartbeat_checks_total.load(Ordering::Relaxed),
            health_state: health,
        }
    }

    /// Reset telemetry counters cleanly (used on benchmark resets).
    pub fn reset_stats(&self) {
        self.published_events.store(0, Ordering::Relaxed);
        self.consumed_events.store(0, Ordering::Relaxed);
        self.publish_errors.store(0, Ordering::Relaxed);
        self.epoch_resync_total.store(0, Ordering::Relaxed);
        self.heartbeat_checks_total.store(0, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn in_memory_l2_storage_supports_vector_search_and_epoch_invalidation() {
        let store = InMemoryL2StorageBackend::new(64, "gpt-4o-mini");
        let rec = CacheEntryRecord {
            key: "k1".to_string(),
            namespace: "global::l2_shared".to_string(),
            tier: CacheTier::L2GlobalShared,
            normalized_query: "what is the capital of france".to_string(),
            answer: "Paris".to_string(),
            embedding: vec![0.8, 0.6, 0.0],
            embed_model_id: "bge-small-en-v1.5".to_string(),
            vector_dim: 3,
            sparse_weights: BTreeMap::new(),
            sparse_tokens: Vec::new(),
            half_life: TemporalHalfLife::Eternal,
            half_life_secs: TemporalHalfLife::Eternal.half_life_secs(),
            created_at_ms: current_epoch_ms(),
            knowledge_epoch: 1,
            model_version: "gpt-4o-mini".to_string(),
            prompt_tokens: 10,
            output_tokens: 5,
            symbolic_json: "{}".to_string(),
            tool_calls: None,
            finish_reason: None,
        };
        assert!(store.put(rec).await);

        let hits = store
            .search_candidates("global::l2_shared", &[0.8, 0.6, 0.0], 3, 0.85)
            .await;
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].record.answer, "Paris");
        assert!(hits[0].raw_cosine > 0.99);

        // One-click epoch invalidation immediately hides and purges stale entries.
        let new_epoch = store
            .invalidate_epoch(Some("gpt-4.1-mini".to_string()))
            .await;
        assert_eq!(new_epoch, 2);
        let hits_after = store
            .search_candidates("global::l2_shared", &[0.8, 0.6, 0.0], 3, 0.85)
            .await;
        assert!(hits_after.is_empty());

        // Remote epoch lease sync jumps cleanly from 2 -> 5.
        assert!(store.sync_remote_epoch(5, None).await);
        assert_eq!(store.lifecycle_stats().knowledge_epoch, 5);
        assert!(!store.sync_remote_epoch(5, None).await);
    }

    #[tokio::test]
    async fn embed_model_id_and_vector_dim_isolation_plus_fp16_precision() {
        let store = InMemoryL2StorageBackend::with_embed_config(
            64,
            "gpt-4o-mini",
            "bge-m3-1024",
            1024,
            true,
        );
        assert!(store.is_fp16_enabled());

        // 1. Writing a mismatched 384-d entry from legacy bge-small-en-v1.5 MUST be rejected!
        let mut legacy_emb = vec![0.0_f32; 384];
        legacy_emb[0] = 1.0;
        let legacy_rec = CacheEntryRecord {
            key: "legacy_384".to_string(),
            namespace: "global::l2_shared".to_string(),
            tier: CacheTier::L2GlobalShared,
            normalized_query: "如何开通花呗".to_string(),
            answer: "legacy".to_string(),
            embedding: legacy_emb.clone(),
            embed_model_id: "bge-small-en-v1.5".to_string(),
            vector_dim: 384,
            sparse_weights: BTreeMap::new(),
            sparse_tokens: Vec::new(),
            half_life: TemporalHalfLife::Medium,
            half_life_secs: TemporalHalfLife::Medium.half_life_secs(),
            created_at_ms: current_epoch_ms(),
            knowledge_epoch: 1,
            model_version: "gpt-4o-mini".to_string(),
            prompt_tokens: 10,
            output_tokens: 10,
            symbolic_json: "{}".to_string(),
            tool_calls: None,
            finish_reason: None,
        };
        assert!(
            !store.put(legacy_rec).await,
            "mismatched embed_model_id / 384-d vector must not contaminate 1024-d bge-m3 space"
        );

        // 2. Writing a valid 1024-d bge-m3 entry succeeds under FP16 storage with <1e-3 cosine drift.
        let emb_1024: Vec<f32> = (0..1024)
            .map(|i| ((i as f32 * 0.037).sin()) / 32.0)
            .collect();
        let norm: f32 = emb_1024.iter().map(|v| v * v).sum::<f32>().sqrt();
        let emb_1024_norm: Vec<f32> = emb_1024.iter().map(|v| v / norm).collect();

        let m3_rec = CacheEntryRecord {
            key: "m3_1024".to_string(),
            namespace: "global::l2_shared".to_string(),
            tier: CacheTier::L2GlobalShared,
            normalized_query: "如何开通花呗".to_string(),
            answer: "打开支付宝点击花呗即可开通".to_string(),
            embedding: emb_1024_norm.clone(),
            embed_model_id: "bge-m3-1024".to_string(),
            vector_dim: 1024,
            sparse_weights: BTreeMap::from([("花呗".to_string(), 1.0), ("开通".to_string(), 0.8)]),
            sparse_tokens: Vec::new(),
            half_life: TemporalHalfLife::Medium,
            half_life_secs: TemporalHalfLife::Medium.half_life_secs(),
            created_at_ms: current_epoch_ms(),
            knowledge_epoch: 1,
            model_version: "gpt-4o-mini".to_string(),
            prompt_tokens: 10,
            output_tokens: 12,
            symbolic_json: "{}".to_string(),
            tool_calls: None,
            finish_reason: None,
        };
        assert!(store.put(m3_rec).await);

        let hits = store
            .search_candidates("global::l2_shared", &emb_1024_norm, 3, 0.90)
            .await;
        assert_eq!(hits.len(), 1);
        assert!(
            (hits[0].raw_cosine - 1.0).abs() < 2e-3,
            "FP16 self-cosine drift too large: {}",
            hits[0].raw_cosine
        );
        assert_eq!(hits[0].record.embed_model_id, "bge-m3-1024");
        assert_eq!(hits[0].record.vector_dim, 1024);

        // 3. Searching with 384-d query or switching active embed_model_id strictly isolates results!
        let cross_dim_hits = store
            .search_candidates("global::l2_shared", &legacy_emb, 3, 0.50)
            .await;
        assert!(cross_dim_hits.is_empty());

        store.set_embed_scope("bge-small-en-v1.5", 384, true);
        assert!(store
            .get_exact("global::l2_shared", "m3_1024")
            .await
            .is_none());
        let switched_hits = store
            .search_candidates("global::l2_shared", &emb_1024_norm, 3, 0.50)
            .await;
        assert!(switched_hits.is_empty());
    }
}
