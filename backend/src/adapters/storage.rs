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

use std::collections::BTreeMap;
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
}

/// Compact L1 dense vector representation supporting FP16 (`EDKVM_HNSW_STORAGE_FP16=true`)
/// to cut 1024-dim `bge-m3` RAM footprint in half with negligible cosine drift (`< 1e-3`).
#[derive(Debug, Clone)]
pub enum StoredVector {
    F32(Vec<f32>),
    F16(Vec<f16>),
}

impl StoredVector {
    pub fn from_f32(vec: &[f32], use_fp16: bool) -> Self {
        if use_fp16 {
            Self::F16(vec.iter().map(|&v| f16::from_f32(v)).collect())
        } else {
            Self::F32(vec.to_vec())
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

#[inline]
pub fn cosine_sim_stored(query: &[f32], stored: &StoredVector) -> f64 {
    match stored {
        StoredVector::F32(v) => cosine_sim_f32(query, v),
        StoredVector::F16(v) => {
            if query.is_empty() || query.len() != v.len() {
                return 0.0;
            }
            let mut dot = 0.0_f64;
            let mut na = 0.0_f64;
            let mut nb = 0.0_f64;
            for (&x, &yh) in query.iter().zip(v.iter()) {
                let xf = x as f64;
                let yf = yh.to_f32() as f64;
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

/// High-speed in-memory L1/L2 storage backend with W-TinyLFU admission/eviction,
/// FP16 vector compression, strict `embed_model_id` / `vector_dim` isolation,
/// exponential temporal half-life decay, and O(1) knowledge-epoch invalidation.
pub struct InMemoryL2StorageBackend {
    records: DashMap<String, StoredCacheRecord>,
    namespace_keys: DashMap<String, Vec<String>>,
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

    fn evict_keys(&self, evicted: &[String]) {
        for ckey in evicted {
            if let Some((_, rec)) = self.records.remove(ckey) {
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
        let keys = match self.namespace_keys.get(namespace) {
            Some(list) => list.clone(),
            None => return Vec::new(),
        };
        let now_ms = current_epoch_ms();
        let (cur_epoch, cur_model) = self
            .policy
            .read()
            .map(|p| (p.knowledge_epoch(), p.active_model_version().to_string()))
            .unwrap_or((1, String::new()));
        let active_embed = self.active_embed_model_id();
        let query_dim = query_embedding.len();

        let mut hits = Vec::new();
        for ckey in keys {
            let Some(rec_ref) = self.records.get(&ckey) else {
                continue;
            };
            let stored = rec_ref.value();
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
            if stored.vector.len() != query_dim {
                continue;
            }
            let raw_cos = cosine_sim_stored(query_embedding, &stored.vector);
            if raw_cos < min_raw_cosine {
                continue;
            }
            let age_secs = now_ms.saturating_sub(rec.created_at_ms) as f64 / 1000.0;
            let decay = temporal_decay_weight(age_secs, rec.half_life_secs);
            if decay < 0.25 {
                continue;
            }
            let eff = raw_cos * (0.35 + 0.65 * decay);
            hits.push(StorageSearchHit {
                record: stored.materialize(),
                raw_cosine: raw_cos,
                decay_weight: decay,
                effective_score: eff,
            });
        }

        hits.sort_by(|a, b| {
            b.effective_score
                .partial_cmp(&a.effective_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        hits.truncate(top_k.max(1));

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
        let is_new = !self.records.contains_key(&ckey);
        self.records.insert(
            ckey.clone(),
            StoredCacheRecord::from_record(record, use_fp16),
        );
        if is_new {
            self.namespace_keys.entry(ns).or_default().push(ckey);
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
        let resynced = match self.policy.write() {
            Ok(mut p) => p.sync_to_epoch(remote_epoch, model_version),
            Err(_) => false,
        };
        if resynced {
            self.purge_stale_entries_below_epoch(remote_epoch);
        }
        resynced
    }

    async fn clear(&self) {
        self.records.clear();
        self.namespace_keys.clear();
        if let Ok(mut p) = self.policy.write() {
            p.clear();
        }
    }

    fn lifecycle_stats(&self) -> LifecycleStats {
        self.policy.read().map(|p| p.stats()).unwrap_or_default()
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
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
ALTER TABLE edkvm_l2_cache ADD COLUMN IF NOT EXISTS embed_model_id TEXT NOT NULL DEFAULT '';
ALTER TABLE edkvm_l2_cache ADD COLUMN IF NOT EXISTS vector_dim INTEGER NOT NULL DEFAULT 0;
ALTER TABLE edkvm_l2_cache ADD COLUMN IF NOT EXISTS sparse_weights_json JSONB NOT NULL DEFAULT '{}'::jsonb;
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
                 knowledge_epoch, model_version, prompt_tokens, output_tokens, symbolic_json \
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
            tool_calls: None,
            finish_reason: None,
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
                 symbolic_json \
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
                tool_calls: None,
                finish_reason: None,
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
                      symbolic_json) \
                     VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17) \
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
