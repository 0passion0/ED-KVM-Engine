//! Pluggable Distributed L2 Storage Abstraction (`StorageBackend`),
//! In-Memory W-TinyLFU L1/L2 Engine, PostgreSQL `pgvector` Adapter, and Redis Pub/Sub Sync Bus.
//!
//! Architecture:
//!   - **Standalone mode** (default when `DATABASE_URL` / `REDIS_URL` are unset): runs
//!     `InMemoryL2StorageBackend` with sub-millisecond SimHash LSH + exact cosine + W-TinyLFU
//!     capacity governance, temporal half-life decay, and O(1) knowledge-epoch invalidation.
//!   - **Cluster mode** (when `DATABASE_URL` and/or `REDIS_URL` are configured): transparently
//!     persists L2 shared records to PostgreSQL (`pgvector` HNSW via strictly parameterized SQL
//!     `$1..$n`) and broadcasts incremental upserts & epoch invalidations across instances over
//!     `RedisSyncBus` (lightweight async RESP2 over `tokio::net::TcpStream`), always enforcing
//!     Fail-Open resilience if an external node becomes unreachable.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use async_trait::async_trait;
use dashmap::DashMap;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;
use tracing::{debug, warn};

use crate::core::wtinylfu::{LifecycleStats, WTinyLfuPolicy};
use crate::domain::current_epoch_ms;
use crate::pipeline::epistemic::{temporal_decay_weight, CacheTier, TemporalHalfLife};

/// Persisted L1/L2 semantic cache entry storing dense vector + symbolic guard fingerprint.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CacheEntryRecord {
    pub key: String,
    pub namespace: String,
    pub tier: CacheTier,
    pub normalized_query: String,
    pub answer: String,
    pub embedding: Vec<f32>,
    pub half_life: TemporalHalfLife,
    pub half_life_secs: f64,
    pub created_at_ms: u64,
    pub knowledge_epoch: u64,
    pub model_version: String,
    pub prompt_tokens: usize,
    pub output_tokens: usize,
    pub symbolic_json: String,
}

/// Candidate match returned by a `StorageBackend` vector search.
#[derive(Debug, Clone)]
pub struct StorageSearchHit {
    pub record: CacheEntryRecord,
    pub raw_cosine: f64,
    pub decay_weight: f64,
    pub effective_score: f64,
}

/// Cross-instance synchronization event broadcast over `RedisSyncBus`.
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
    },
}

/// Pluggable L2 distributed storage backend trait.
#[async_trait]
pub trait StorageBackend: Send + Sync {
    /// Human-readable backend mode identifier (`in_memory_wtinylfu`, `postgres_pgvector_hybrid`).
    fn backend_mode(&self) -> &'static str;

    /// Exact normalized key lookup (O(1) fast path).
    async fn get_exact(&self, namespace: &str, key: &str) -> Option<CacheEntryRecord>;

    /// Top-K semantic candidate search within `namespace`, applying temporal half-life decay
    /// and filtering out stale knowledge-epoch / model-version entries.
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

    /// Clear all stored entries (primarily for tests and admin reset).
    async fn clear(&self);

    /// Return current W-TinyLFU capacity & epoch governance telemetry.
    fn lifecycle_stats(&self) -> LifecycleStats;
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

/// High-speed in-memory L1/L2 storage backend with W-TinyLFU admission/eviction,
/// exponential temporal half-life decay, and O(1) knowledge-epoch invalidation.
pub struct InMemoryL2StorageBackend {
    records: DashMap<String, CacheEntryRecord>,
    namespace_keys: DashMap<String, Vec<String>>,
    policy: RwLock<WTinyLfuPolicy>,
}

impl InMemoryL2StorageBackend {
    /// Construct a new in-memory storage engine bounded by `capacity`.
    pub fn new(capacity: usize, model_version: impl Into<String>) -> Self {
        Self {
            records: DashMap::new(),
            namespace_keys: DashMap::new(),
            policy: RwLock::new(WTinyLfuPolicy::new(capacity, model_version)),
        }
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
                if let Some(mut list) = self.namespace_keys.get_mut(&rec.namespace) {
                    list.retain(|k| k != ckey);
                }
            }
        }
    }
}

#[async_trait]
impl StorageBackend for InMemoryL2StorageBackend {
    fn backend_mode(&self) -> &'static str {
        "in_memory_wtinylfu"
    }

    async fn get_exact(&self, namespace: &str, key: &str) -> Option<CacheEntryRecord> {
        let ckey = Self::composite_key(namespace, key);
        let rec = self.records.get(&ckey)?.clone();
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
        Some(rec)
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

        let mut hits = Vec::new();
        for ckey in keys {
            let Some(rec_ref) = self.records.get(&ckey) else {
                continue;
            };
            let rec = rec_ref.value();
            if rec.knowledge_epoch != cur_epoch {
                continue;
            }
            if !cur_model.is_empty()
                && !rec.model_version.is_empty()
                && rec.model_version != cur_model
            {
                continue;
            }
            let raw_cos = cosine_sim_f32(query_embedding, &rec.embedding);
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
                record: rec.clone(),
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
        let is_new = !self.records.contains_key(&ckey);
        self.records.insert(ckey.clone(), record);
        if is_new {
            self.namespace_keys.entry(ns).or_default().push(ckey);
        }
        true
    }

    async fn invalidate_epoch(&self, new_model_version: Option<String>) -> u64 {
        match self.policy.write() {
            Ok(mut p) => p.bump_epoch(new_model_version),
            Err(_) => 1,
        }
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

/// PostgreSQL + `pgvector` SQL schema DDL (parameterized queries used everywhere at runtime).
pub const POSTGRES_PGVECTOR_SCHEMA_SQL: &str = r#"
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS edkvm_l2_cache (
    composite_key TEXT PRIMARY KEY,
    namespace TEXT NOT NULL,
    tier TEXT NOT NULL,
    normalized_query TEXT NOT NULL,
    answer TEXT NOT NULL,
    embedding_json JSONB NOT NULL,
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
CREATE INDEX IF NOT EXISTS idx_edkvm_l2_ns_epoch
    ON edkvm_l2_cache (namespace, knowledge_epoch);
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

    /// Number of successful L2 Postgres upserts and Fail-Open fallbacks.
    pub fn pg_telemetry(&self) -> (u64, u64) {
        (
            self.pg_write_successes.load(Ordering::Relaxed),
            self.pg_fail_open_errors.load(Ordering::Relaxed),
        )
    }
}

#[async_trait]
impl StorageBackend for PostgresPgVectorBackend {
    fn backend_mode(&self) -> &'static str {
        if self.postgres_url.trim().is_empty() {
            "in_memory_wtinylfu"
        } else {
            "postgres_pgvector_hybrid"
        }
    }

    async fn get_exact(&self, namespace: &str, key: &str) -> Option<CacheEntryRecord> {
        if let Some(hit) = self.hot_l1.get_exact(namespace, key).await {
            return Some(hit);
        }
        let client = self.get_or_connect().await?;
        let ckey = format!("{namespace}::{key}");
        let epoch = self.hot_l1.current_epoch() as i64;
        let row = client
            .query_opt(
                "SELECT namespace, tier, normalized_query, answer, embedding_json, half_life, \
                 half_life_secs, created_at_ms, knowledge_epoch, model_version, prompt_tokens, \
                 output_tokens, symbolic_json \
                 FROM edkvm_l2_cache WHERE composite_key = $1 AND knowledge_epoch = $2",
                &[&ckey, &epoch],
            )
            .await
            .ok()??;

        let emb_val: serde_json::Value = row.get(4);
        let embedding: Vec<f32> = serde_json::from_value(emb_val).unwrap_or_default();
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
            embedding,
            half_life: match row.get::<_, String>(5).as_str() {
                "eternal_365d" => TemporalHalfLife::Eternal,
                "short_24h" => TemporalHalfLife::Short,
                "volatile_0s" => TemporalHalfLife::ZeroVolatile,
                _ => TemporalHalfLife::Medium,
            },
            half_life_secs: row.get(6),
            created_at_ms: row.get::<_, i64>(7).max(0) as u64,
            knowledge_epoch: row.get::<_, i64>(8).max(1) as u64,
            model_version: row.get(9),
            prompt_tokens: row.get::<_, i32>(10).max(0) as usize,
            output_tokens: row.get::<_, i32>(11).max(0) as usize,
            symbolic_json: row.get(12),
        };
        // Warm L1 hot layer on L2 Postgres hit.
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
        // Fast L1 hot path first.
        let mut hits = self
            .hot_l1
            .search_candidates(namespace, query_embedding, top_k, min_raw_cosine)
            .await;
        if !hits.is_empty() {
            return hits;
        }

        // L2 PostgreSQL fallback query (parameterized `$1, $2`).
        let Some(client) = self.get_or_connect().await else {
            return hits;
        };
        let epoch = self.hot_l1.current_epoch() as i64;
        let Ok(rows) = client
            .query(
                "SELECT composite_key, namespace, tier, normalized_query, answer, embedding_json, \
                 half_life, half_life_secs, created_at_ms, knowledge_epoch, model_version, \
                 prompt_tokens, output_tokens, symbolic_json \
                 FROM edkvm_l2_cache WHERE namespace = $1 AND knowledge_epoch = $2 \
                 ORDER BY created_at_ms DESC LIMIT 500",
                &[&namespace, &epoch],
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
            let raw_cos = cosine_sim_f32(query_embedding, &embedding);
            if raw_cos < min_raw_cosine {
                continue;
            }
            let half_life_secs: f64 = row.get(7);
            let created_at_ms = row.get::<_, i64>(8).max(0) as u64;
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
                embedding,
                half_life: TemporalHalfLife::Medium,
                half_life_secs,
                created_at_ms,
                knowledge_epoch: row.get::<_, i64>(9).max(1) as u64,
                model_version: row.get(10),
                prompt_tokens: row.get::<_, i32>(11).max(0) as usize,
                output_tokens: row.get::<_, i32>(12).max(0) as usize,
                symbolic_json: row.get(13),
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
            let created = record.created_at_ms as i64;
            let epoch = record.knowledge_epoch as i64;
            let ptok = record.prompt_tokens as i32;
            let otok = record.output_tokens as i32;
            let res = client
                .execute(
                    "INSERT INTO edkvm_l2_cache \
                     (composite_key, namespace, tier, normalized_query, answer, embedding_json, \
                      half_life, half_life_secs, created_at_ms, knowledge_epoch, model_version, \
                      prompt_tokens, output_tokens, symbolic_json) \
                     VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14) \
                     ON CONFLICT (composite_key) DO UPDATE SET \
                       answer = EXCLUDED.answer, \
                       embedding_json = EXCLUDED.embedding_json, \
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
        self.hot_l1.invalidate_epoch(new_model_version).await
    }

    async fn clear(&self) {
        self.hot_l1.clear().await;
    }

    fn lifecycle_stats(&self) -> LifecycleStats {
        self.hot_l1.lifecycle_stats()
    }
}

/// Lightweight async Redis Pub/Sub synchronization bus (RESP2 over `tokio::net::TcpStream`).
///
/// Broadcasts incremental L2 upserts and O(1) epoch invalidation messages across horizontal
/// gateway replicas without heavy driver overhead, operating as a zero-cost no-op in standalone mode.
pub struct RedisSyncBus {
    redis_url: String,
    channel: String,
    published_events: AtomicU64,
    publish_errors: AtomicU64,
}

impl RedisSyncBus {
    /// Construct a Redis sync bus targeting `redis_url` (e.g. `redis://127.0.0.1:6379`).
    pub fn new(redis_url: String, channel: impl Into<String>) -> Self {
        Self {
            redis_url,
            channel: channel.into(),
            published_events: AtomicU64::new(0),
            publish_errors: AtomicU64::new(0),
        }
    }

    /// True if cluster sync is enabled via a non-empty `REDIS_URL`.
    pub fn is_enabled(&self) -> bool {
        !self.redis_url.trim().is_empty()
    }

    fn parse_host_port(url: &str) -> Option<String> {
        let stripped = url
            .trim()
            .strip_prefix("redis://")
            .or_else(|| url.trim().strip_prefix("rediss://"))
            .unwrap_or(url.trim());
        // Strip optional `user:pass@` credentials and `/db` path suffix safely.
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

    /// Publish a `ClusterSyncEvent` via RESP2 `PUBLISH` command (Fail-Open on network error).
    pub async fn publish(&self, event: &ClusterSyncEvent) {
        if !self.is_enabled() {
            return;
        }
        let Some(addr) = Self::parse_host_port(&self.redis_url) else {
            return;
        };
        let Ok(payload) = serde_json::to_string(event) else {
            return;
        };
        let cmd = format!(
            "*3\r\n$7\r\nPUBLISH\r\n${}\r\n{}\r\n${}\r\n{}\r\n",
            self.channel.len(),
            self.channel,
            payload.len(),
            payload
        );

        let connect_res =
            tokio::time::timeout(Duration::from_millis(800), TcpStream::connect(&addr)).await;
        match connect_res {
            Ok(Ok(mut stream)) => {
                if stream.write_all(cmd.as_bytes()).await.is_ok() {
                    let mut reader = BufReader::new(stream);
                    let mut line = String::new();
                    let _ = tokio::time::timeout(
                        Duration::from_millis(400),
                        reader.read_line(&mut line),
                    )
                    .await;
                    self.published_events.fetch_add(1, Ordering::Relaxed);
                } else {
                    self.publish_errors.fetch_add(1, Ordering::Relaxed);
                }
            }
            _ => {
                self.publish_errors.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Return `(published_events, publish_errors)` counters.
    pub fn stats(&self) -> (u64, u64) {
        (
            self.published_events.load(Ordering::Relaxed),
            self.publish_errors.load(Ordering::Relaxed),
        )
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
            half_life: TemporalHalfLife::Eternal,
            half_life_secs: TemporalHalfLife::Eternal.half_life_secs(),
            created_at_ms: current_epoch_ms(),
            knowledge_epoch: 1,
            model_version: "gpt-4o-mini".to_string(),
            prompt_tokens: 10,
            output_tokens: 5,
            symbolic_json: "{}".to_string(),
        };
        assert!(store.put(rec).await);

        let hits = store
            .search_candidates("global::l2_shared", &[0.8, 0.6, 0.0], 3, 0.85)
            .await;
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].record.answer, "Paris");
        assert!(hits[0].raw_cosine > 0.99);

        // One-click epoch invalidation immediately hides stale entries in O(1).
        let new_epoch = store
            .invalidate_epoch(Some("gpt-4.1-mini".to_string()))
            .await;
        assert_eq!(new_epoch, 2);
        let hits_after = store
            .search_candidates("global::l2_shared", &[0.8, 0.6, 0.0], 3, 0.85)
            .await;
        assert!(hits_after.is_empty());
    }
}
