//! Composite Dense + Sparse Semantic Embedder Adapter (Local Zero-Lexicon + Optional `bge-m3` `/v1/embeddings/hybrid`).
//!
//! Executes external HTTP embedding calls completely off the engine `RwLock`, caches vectors in a
//! lock-free sharded `DashMap` LRU+TTL table with O(1) sampled eviction, coalesces concurrent
//! identical in-flight remote calls via singleflight, retrieves native `bge-m3` dense (1024-d) +
//! ordered `sparse_tokens` (`[{ id, pos, weight }]`) for Phase 6 Salient Diff & Weighted
//! Kendall-Tau geometry, and falls back cleanly to pure-math `fallback_sparse_tokens` when offline.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use dashmap::mapref::entry::Entry;
use dashmap::DashMap;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::sync::Notify;

use crate::core::dense_embedder::{
    project_external_embedding, LightweightDenseEmbedder, DENSE_EMBED_DIM,
};
use crate::pipeline::subword_math::{fallback_sparse_tokens, sparse_tokens_from_map, SparseToken};
use crate::ports::{DenseEmbedderPort, EmbedderRuntimeConfig};

const DEFAULT_EMBED_CACHE_CAPACITY: usize = 8192;
const DEFAULT_EMBED_CACHE_TTL_SECS: u64 = 600;
const EVICTION_SAMPLE_SIZE: usize = 16;

#[derive(Debug)]
struct CacheEntry<V> {
    value: V,
    last_access: AtomicU64,
    expires_at: Instant,
}

/// Lock-free sharded LRU + TTL cache keyed by normalized `(endpoint, model, text)`.
///
/// Read hits never acquire a global write lock; eviction uses bounded O(1) 16-sample
/// approximate LRU with opportunistic expiration cleanup.
#[derive(Debug)]
struct ConcurrentLruTtlCache<V> {
    map: DashMap<String, Arc<CacheEntry<V>>>,
    capacity: usize,
    ttl: Duration,
    tick: AtomicU64,
}

impl<V: Clone> ConcurrentLruTtlCache<V> {
    fn new(capacity: usize, ttl: Duration) -> Self {
        Self {
            map: DashMap::with_capacity(capacity.min(1024)),
            capacity: capacity.max(16),
            ttl,
            tick: AtomicU64::new(0),
        }
    }

    fn get(&self, key: &str) -> Option<V> {
        let now = Instant::now();
        {
            let entry_ref = self.map.get(key)?;
            if entry_ref.expires_at > now {
                let tick = self.tick.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
                entry_ref.last_access.store(tick, Ordering::Relaxed);
                return Some(entry_ref.value.clone());
            }
        }
        // Entry existed but expired — remove after releasing the shard read guard.
        self.map.remove_if(key, |_, v| v.expires_at <= now);
        None
    }

    fn put(&self, key: String, value: V) {
        let now = Instant::now();
        let tick = self.tick.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        let expires_at = now + self.ttl;

        if self.map.len() >= self.capacity && !self.map.contains_key(&key) {
            let mut expired_keys: Vec<String> = Vec::new();
            let mut lru_candidate: Option<(String, u64)> = None;
            for entry in self.map.iter().take(EVICTION_SAMPLE_SIZE) {
                if entry.value().expires_at <= now {
                    expired_keys.push(entry.key().clone());
                } else {
                    let ts = entry.value().last_access.load(Ordering::Relaxed);
                    if lru_candidate.as_ref().is_none_or(|(_, best)| ts < *best) {
                        lru_candidate = Some((entry.key().clone(), ts));
                    }
                }
            }
            if !expired_keys.is_empty() {
                for ek in expired_keys {
                    self.map.remove_if(&ek, |_, v| v.expires_at <= now);
                }
            } else if let Some((victim, _)) = lru_candidate {
                self.map.remove(&victim);
            }
        }

        self.map.insert(
            key,
            Arc::new(CacheEntry {
                value,
                last_access: AtomicU64::new(tick),
                expires_at,
            }),
        );
    }

    fn len(&self) -> usize {
        self.map.len()
    }

    fn clear(&self) {
        self.map.clear();
    }
}

/// RAII cancellation-safe singleflight guard that always clears in-flight entries
/// and wakes waiting followers even if the leader future is dropped/cancelled.
struct InFlightGuard<'a> {
    map: &'a DashMap<String, Arc<Notify>>,
    owned: Vec<(String, Arc<Notify>)>,
}

impl<'a> InFlightGuard<'a> {
    fn new(map: &'a DashMap<String, Arc<Notify>>) -> Self {
        Self {
            map,
            owned: Vec::new(),
        }
    }

    fn push(&mut self, key: String, notify: Arc<Notify>) {
        self.owned.push((key, notify));
    }
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        for (key, notify) in self.owned.drain(..) {
            self.map.remove_if(&key, |_, v| Arc::ptr_eq(v, &notify));
            notify.notify_waiters();
        }
    }
}

/// Live telemetry counters for the composite dense+sparse embedder hot path.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EmbedderStats {
    pub cache_hits_total: u64,
    pub singleflight_coalesced_total: u64,
    pub remote_calls_total: u64,
    pub cache_entries: usize,
}

#[derive(Debug, Deserialize)]
struct OpenAiEmbeddingResponse {
    data: Vec<OpenAiEmbeddingItem>,
}

#[derive(Debug, Deserialize)]
struct OpenAiEmbeddingItem {
    #[serde(default)]
    index: Option<usize>,
    embedding: Vec<f32>,
    #[serde(default)]
    sparse: Option<BTreeMap<String, f32>>,
    #[serde(default)]
    sparse_tokens: Option<Vec<SparseToken>>,
}

/// Hybrid Dense + Native Subword Sparse embedding output.
#[derive(Debug, Clone)]
pub struct HybridEmbeddingResult {
    pub dense: Vec<f32>,
    pub sparse: BTreeMap<String, f32>,
    pub sparse_tokens: Vec<SparseToken>,
    pub embed_model_id: String,
    pub used_remote: bool,
    pub used_remote_sparse: bool,
}

fn l2_normalize_vec(mut v: Vec<f32>) -> Vec<f32> {
    let norm = v
        .iter()
        .map(|x| (*x as f64) * (*x as f64))
        .sum::<f64>()
        .sqrt();
    if norm > 1e-12 {
        let inv = 1.0 / norm;
        for x in &mut v {
            *x = (*x as f64 * inv) as f32;
        }
    }
    v
}

fn normalize_embed_cache_key(base: &str, model: &str, text: &str) -> String {
    let norm_text: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    format!("{base}::{model}::{norm_text}")
}

type HybridCacheEntry = (
    Vec<f32>,
    Option<BTreeMap<String, f32>>,
    Option<Vec<SparseToken>>,
);

/// Production dense + sparse semantic embedder combining sub-100us local zero-lexicon encoding
/// with optional lock-free external `bge-m3` `/v1/embeddings/hybrid` or `/v1/embeddings` API,
/// true single-roundtrip batching, per-key singleflight coalescing, and lock-free LRU+TTL caching.
#[derive(Debug)]
pub struct CompositeDenseEmbedder {
    local: LightweightDenseEmbedder,
    client: reqwest::Client,
    remote_cache: ConcurrentLruTtlCache<Vec<f32>>,
    raw_remote_cache: ConcurrentLruTtlCache<HybridCacheEntry>,
    in_flight: DashMap<String, Arc<Notify>>,
    hybrid_endpoint_supported: AtomicBool,
    cache_hits_total: AtomicU64,
    singleflight_coalesced_total: AtomicU64,
    remote_calls_total: AtomicU64,
}

impl Default for CompositeDenseEmbedder {
    fn default() -> Self {
        Self::new()
    }
}

impl CompositeDenseEmbedder {
    /// Initialize the composite dense+sparse embedder with a pooled keep-alive HTTP client
    /// and bounded lock-free LRU+TTL hot caches.
    pub fn new() -> Self {
        let cap = std::env::var("EDKVM_EMBED_CACHE_CAPACITY")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_EMBED_CACHE_CAPACITY)
            .clamp(64, 100_000);
        let ttl_secs = std::env::var("EDKVM_EMBED_CACHE_TTL_SECS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_EMBED_CACHE_TTL_SECS)
            .clamp(10, 86_400);
        let ttl = Duration::from_secs(ttl_secs);
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(2))
            .timeout(Duration::from_secs(6))
            .pool_idle_timeout(Duration::from_secs(90))
            .pool_max_idle_per_host(16)
            .tcp_nodelay(true)
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            local: LightweightDenseEmbedder::new(),
            client,
            remote_cache: ConcurrentLruTtlCache::new(cap, ttl),
            raw_remote_cache: ConcurrentLruTtlCache::new(cap, ttl),
            in_flight: DashMap::new(),
            hybrid_endpoint_supported: AtomicBool::new(true),
            cache_hits_total: AtomicU64::new(0),
            singleflight_coalesced_total: AtomicU64::new(0),
            remote_calls_total: AtomicU64::new(0),
        }
    }

    /// Return live telemetry snapshot for embedder cache & singleflight coalescing.
    pub fn stats(&self) -> EmbedderStats {
        EmbedderStats {
            cache_hits_total: self.cache_hits_total.load(Ordering::Relaxed),
            singleflight_coalesced_total: self.singleflight_coalesced_total.load(Ordering::Relaxed),
            remote_calls_total: self.remote_calls_total.load(Ordering::Relaxed),
            cache_entries: self.raw_remote_cache.len() + self.remote_cache.len(),
        }
    }

    /// Reset telemetry counters (used during admin reset / benchmark isolation).
    pub fn reset_stats(&self) {
        self.cache_hits_total.store(0, Ordering::Relaxed);
        self.singleflight_coalesced_total
            .store(0, Ordering::Relaxed);
        self.remote_calls_total.store(0, Ordering::Relaxed);
    }

    /// Clear in-process embedding hot caches.
    pub fn clear_cache(&self) {
        self.remote_cache.clear();
        self.raw_remote_cache.clear();
    }

    async fn post_remote_hybrid_items(
        &self,
        base: &str,
        missing_texts: &[String],
        config: &EmbedderRuntimeConfig,
    ) -> Option<Vec<OpenAiEmbeddingItem>> {
        if missing_texts.is_empty() {
            return None;
        }
        self.remote_calls_total.fetch_add(1, Ordering::Relaxed);

        let auth_key = std::env::var("EMBEDDING_API_KEY")
            .or_else(|_| std::env::var("OPENAI_API_KEY"))
            .ok()
            .filter(|k| !k.trim().is_empty());

        let input_payload = if missing_texts.len() == 1 {
            json!(missing_texts[0])
        } else {
            json!(missing_texts)
        };

        let mut parsed_items: Option<Vec<OpenAiEmbeddingItem>> = None;
        if self.hybrid_endpoint_supported.load(Ordering::Relaxed) {
            let hybrid_endpoint = if base.ends_with("/embeddings/hybrid") {
                base.to_string()
            } else if base.ends_with("/embeddings") {
                format!("{base}/hybrid")
            } else {
                format!("{base}/embeddings/hybrid")
            };
            let mut req = self.client.post(&hybrid_endpoint).json(&json!({
                "model": config.embedding_model,
                "input": &input_payload,
                "return_sparse": true,
            }));
            if let Some(ref key) = auth_key {
                req = req.bearer_auth(key.trim());
            }
            if let Ok(resp) = req.send().await {
                if resp.status().is_success() {
                    if let Ok(parsed) = resp.json::<OpenAiEmbeddingResponse>().await {
                        if !parsed.data.is_empty() {
                            parsed_items = Some(parsed.data);
                        }
                    }
                } else if resp.status().as_u16() == 404 || resp.status().as_u16() == 405 {
                    self.hybrid_endpoint_supported
                        .store(false, Ordering::Relaxed);
                }
            }
        }

        if parsed_items.is_none() {
            let endpoint = if base.ends_with("/embeddings") {
                base.to_string()
            } else {
                format!("{base}/embeddings")
            };
            let mut req = self.client.post(&endpoint).json(&json!({
                "model": config.embedding_model,
                "input": &input_payload,
            }));
            if let Some(ref key) = auth_key {
                req = req.bearer_auth(key.trim());
            }
            if let Ok(resp) = req.send().await {
                if resp.status().is_success() {
                    if let Ok(parsed) = resp.json::<OpenAiEmbeddingResponse>().await {
                        if !parsed.data.is_empty() {
                            parsed_items = Some(parsed.data);
                        }
                    }
                }
            }
        }

        parsed_items
    }

    async fn fetch_remote_raw_hybrid_batch(
        &self,
        texts: &[String],
        config: &EmbedderRuntimeConfig,
    ) -> Vec<Option<HybridCacheEntry>> {
        if texts.is_empty() {
            return Vec::new();
        }
        let base = config.embedding_base_url.trim().trim_end_matches('/');
        if base.is_empty() {
            return vec![None; texts.len()];
        }

        let mut results: Vec<Option<HybridCacheEntry>> = vec![None; texts.len()];
        let mut uncached_keys: Vec<String> = Vec::new();
        let mut uncached_texts: HashMap<String, String> = HashMap::new();
        let mut missing_index_map: HashMap<String, Vec<usize>> = HashMap::new();

        // 1. Lock-free hot cache probe (zero global write-lock contention).
        for (idx, txt) in texts.iter().enumerate() {
            let key = normalize_embed_cache_key(base, &config.embedding_model, txt);
            if let Some(hit) = self.raw_remote_cache.get(&key) {
                self.cache_hits_total.fetch_add(1, Ordering::Relaxed);
                results[idx] = Some(hit);
            } else {
                let slots = missing_index_map.entry(key.clone()).or_default();
                if slots.is_empty() {
                    uncached_keys.push(key.clone());
                    uncached_texts.insert(key, txt.clone());
                }
                slots.push(idx);
            }
        }

        if uncached_keys.is_empty() {
            return results;
        }

        // 2. Per-key Singleflight election: only 1 leader issues HTTP POST per unique key;
        //    concurrent identical requests attach to the leader's Notify and reuse its cached result.
        let mut leader_keys: Vec<String> = Vec::new();
        let mut leader_texts: Vec<String> = Vec::new();
        let mut waiters: Vec<(String, Arc<Notify>)> = Vec::new();
        let mut leader_guard = InFlightGuard::new(&self.in_flight);

        for key in uncached_keys {
            // Re-check cache right before electing to avoid racing a just-completed leader.
            if let Some(hit) = self.raw_remote_cache.get(&key) {
                self.cache_hits_total.fetch_add(1, Ordering::Relaxed);
                if let Some(orig_indices) = missing_index_map.get(&key) {
                    for &orig_idx in orig_indices {
                        results[orig_idx] = Some(hit.clone());
                    }
                }
                continue;
            }
            match self.in_flight.entry(key.clone()) {
                Entry::Occupied(occ) => {
                    self.singleflight_coalesced_total
                        .fetch_add(1, Ordering::Relaxed);
                    waiters.push((key, Arc::clone(occ.get())));
                }
                Entry::Vacant(vac) => {
                    let notify = Arc::new(Notify::new());
                    vac.insert(Arc::clone(&notify));
                    leader_guard.push(key.clone(), notify);
                    if let Some(txt) = uncached_texts.get(&key) {
                        leader_keys.push(key);
                        leader_texts.push(txt.clone());
                    }
                }
            }
        }

        // 3. Leader batch HTTP POST (if this caller owns any keys).
        if !leader_texts.is_empty() {
            if let Some(items) = self
                .post_remote_hybrid_items(base, &leader_texts, config)
                .await
            {
                for (pos, item) in items.into_iter().enumerate() {
                    let target_pos = item.index.unwrap_or(pos);
                    if target_pos >= leader_keys.len() || item.embedding.is_empty() {
                        continue;
                    }
                    let normalized = l2_normalize_vec(item.embedding);
                    let sparse = item.sparse.filter(|m| !m.is_empty());
                    let sparse_tokens = item.sparse_tokens.filter(|v| !v.is_empty());
                    let entry = (normalized, sparse, sparse_tokens);
                    let key = &leader_keys[target_pos];
                    self.raw_remote_cache.put(key.clone(), entry.clone());
                    if let Some(orig_indices) = missing_index_map.get(key) {
                        for &orig_idx in orig_indices {
                            results[orig_idx] = Some(entry.clone());
                        }
                    }
                }
            }
        }
        // Release leader keys and notify all waiting followers immediately.
        drop(leader_guard);

        // 4. Follower wait + cache pickup (race-free Notify registration before re-check).
        let mut retry_keys: Vec<String> = Vec::new();
        let mut retry_texts: Vec<String> = Vec::new();
        for (key, notify) in waiters {
            let hit = if let Some(h) = self.raw_remote_cache.get(&key) {
                Some(h)
            } else {
                let notified = notify.notified();
                if let Some(h) = self.raw_remote_cache.get(&key) {
                    Some(h)
                } else {
                    if self.in_flight.contains_key(&key) {
                        let _ = tokio::time::timeout(Duration::from_secs(7), notified).await;
                    }
                    self.raw_remote_cache.get(&key)
                }
            };
            if let Some(entry) = hit {
                if let Some(orig_indices) = missing_index_map.get(&key) {
                    for &orig_idx in orig_indices {
                        results[orig_idx] = Some(entry.clone());
                    }
                }
            } else if let Some(txt) = uncached_texts.get(&key) {
                retry_keys.push(key);
                retry_texts.push(txt.clone());
            }
        }

        // 5. Fallback retry only if a leader was cancelled/failed before populating cache.
        if !retry_texts.is_empty() {
            if let Some(items) = self
                .post_remote_hybrid_items(base, &retry_texts, config)
                .await
            {
                for (pos, item) in items.into_iter().enumerate() {
                    let target_pos = item.index.unwrap_or(pos);
                    if target_pos >= retry_keys.len() || item.embedding.is_empty() {
                        continue;
                    }
                    let normalized = l2_normalize_vec(item.embedding);
                    let sparse = item.sparse.filter(|m| !m.is_empty());
                    let sparse_tokens = item.sparse_tokens.filter(|v| !v.is_empty());
                    let entry = (normalized, sparse, sparse_tokens);
                    let key = &retry_keys[target_pos];
                    self.raw_remote_cache.put(key.clone(), entry.clone());
                    if let Some(orig_indices) = missing_index_map.get(key) {
                        for &orig_idx in orig_indices {
                            results[orig_idx] = Some(entry.clone());
                        }
                    }
                }
            }
        }

        results
    }

    async fn fetch_remote_raw_hybrid(
        &self,
        text: &str,
        config: &EmbedderRuntimeConfig,
    ) -> Option<HybridCacheEntry> {
        let batch = self
            .fetch_remote_raw_hybrid_batch(&[text.to_string()], config)
            .await;
        batch.into_iter().next().flatten()
    }

    async fn fetch_remote_raw_embedding(
        &self,
        text: &str,
        config: &EmbedderRuntimeConfig,
    ) -> Option<Vec<f32>> {
        self.fetch_remote_raw_hybrid(text, config)
            .await
            .map(|(dense, _, _)| dense)
    }

    fn build_hybrid_result_from_remote(
        text: &str,
        config: &EmbedderRuntimeConfig,
        entry: HybridCacheEntry,
    ) -> HybridEmbeddingResult {
        let (dense, remote_sparse, remote_sparse_tokens) = entry;
        let dim = dense.len();
        let (sparse_tokens, used_remote_sparse) = match remote_sparse_tokens {
            Some(toks) if !toks.is_empty() => (toks, true),
            _ => match remote_sparse.as_ref() {
                Some(sp) if !sp.is_empty() => (sparse_tokens_from_map(sp), true),
                _ => (fallback_sparse_tokens(text), false),
            },
        };
        let sparse = remote_sparse.unwrap_or_else(|| {
            sparse_tokens
                .iter()
                .map(|t| (t.id.to_string(), t.weight))
                .collect()
        });
        HybridEmbeddingResult {
            dense,
            sparse,
            sparse_tokens,
            embed_model_id: format!("{}-{}", config.embedding_model.trim(), dim),
            used_remote: true,
            used_remote_sparse,
        }
    }

    fn build_local_hybrid_result(&self, text: &str) -> HybridEmbeddingResult {
        let dense = self.local.embed(text);
        let sparse_tokens = fallback_sparse_tokens(text);
        let sparse = sparse_tokens
            .iter()
            .map(|t| (t.id.to_string(), t.weight))
            .collect();
        HybridEmbeddingResult {
            embed_model_id: format!("local-dense-{}", dense.len()),
            dense,
            sparse,
            sparse_tokens,
            used_remote: false,
            used_remote_sparse: false,
        }
    }

    /// True single-roundtrip batched Dense + Native Subword Sparse hybrid embedding retrieval.
    /// Serves hot items from the lock-free LRU+TTL cache, coalesces concurrent in-flight misses,
    /// and dispatches all remaining unique texts in ONE HTTP POST to `/v1/embeddings/hybrid`
    /// (falling back locally on any error).
    pub async fn embed_hybrid_batch_normalized(
        &self,
        texts: &[String],
        config: &EmbedderRuntimeConfig,
    ) -> Vec<HybridEmbeddingResult> {
        if texts.is_empty() {
            return Vec::new();
        }
        if config.embedding_base_url.trim().is_empty() {
            return texts
                .iter()
                .map(|t| self.build_local_hybrid_result(t))
                .collect();
        }
        let remote_batch = self.fetch_remote_raw_hybrid_batch(texts, config).await;
        texts
            .iter()
            .zip(remote_batch)
            .map(|(txt, entry_opt)| match entry_opt {
                Some(entry) => Self::build_hybrid_result_from_remote(txt, config, entry),
                None => self.build_local_hybrid_result(txt),
            })
            .collect()
    }

    /// Dense + Native Subword Sparse hybrid embedding retrieval.
    /// Automatically falls back to pure-math `fallback_sparse_tokens` whenever remote sparse
    /// tokens are unavailable (zero natural-language lexicons).
    pub async fn embed_hybrid_normalized(
        &self,
        text: &str,
        config: &EmbedderRuntimeConfig,
    ) -> HybridEmbeddingResult {
        if !config.embedding_base_url.trim().is_empty() {
            if let Some(entry) = self.fetch_remote_raw_hybrid(text, config).await {
                return Self::build_hybrid_result_from_remote(text, config, entry);
            }
        }
        self.build_local_hybrid_result(text)
    }

    async fn fetch_remote_embedding(
        &self,
        text: &str,
        config: &EmbedderRuntimeConfig,
    ) -> Option<Vec<f32>> {
        let base = config.embedding_base_url.trim().trim_end_matches('/');
        if base.is_empty() {
            return None;
        }
        let cache_key = normalize_embed_cache_key(base, &config.embedding_model, text);
        if let Some(hit) = self.remote_cache.get(&cache_key) {
            self.cache_hits_total.fetch_add(1, Ordering::Relaxed);
            return Some(hit);
        }
        let raw = self.fetch_remote_raw_embedding(text, config).await?;
        let projected = project_external_embedding(&raw);
        self.remote_cache.put(cache_key, projected.clone());
        Some(projected)
    }
}

#[async_trait]
impl DenseEmbedderPort for CompositeDenseEmbedder {
    fn dim(&self) -> usize {
        DENSE_EMBED_DIM
    }

    fn backend_name(&self) -> &'static str {
        "lightweight_zero_lexicon_dense_128d"
    }

    fn embed_local(&self, text: &str) -> Vec<f32> {
        self.local.embed(text)
    }

    async fn embed(&self, text: &str, config: &EmbedderRuntimeConfig) -> Vec<f32> {
        if !config.embedding_base_url.trim().is_empty() {
            if let Some(remote) = self.fetch_remote_embedding(text, config).await {
                return remote;
            }
        }
        self.local.embed(text)
    }

    fn observe_cooccurrence(&self, terms: &[String], target_centroid: &[f32], lr: f32) {
        self.local.observe_cooccurrence(terms, target_centroid, lr);
    }

    fn learned_term_count(&self) -> usize {
        self.local.learned_term_count()
    }

    fn clear_online_terms(&self) {
        self.local.clear_online_terms();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{routing::post, Json, Router};
    use tokio::net::TcpListener;

    #[test]
    fn concurrent_lru_ttl_cache_evicts_least_recently_used_and_honors_ttl() {
        let cache = ConcurrentLruTtlCache::new(16, Duration::from_secs(60));
        for i in 0..16 {
            cache.put(format!("k{i}"), i);
        }
        // Touch k0 so k1 becomes the LRU victim.
        assert_eq!(cache.get("k0"), Some(0));
        cache.put("k16".to_string(), 16);
        assert_eq!(cache.get("k0"), Some(0));
        assert_eq!(cache.get("k1"), None);
        assert_eq!(cache.get("k16"), Some(16));

        let short_ttl = ConcurrentLruTtlCache::new(16, Duration::from_millis(1));
        short_ttl.put("ephemeral".to_string(), 42);
        std::thread::sleep(Duration::from_millis(5));
        assert_eq!(short_ttl.get("ephemeral"), None);
    }

    #[tokio::test]
    async fn embed_hybrid_batch_normalized_preserves_order_and_unit_norm() {
        let embedder = CompositeDenseEmbedder::new();
        let cfg = EmbedderRuntimeConfig::default();
        let texts = vec![
            "What is Raft consensus?".to_string(),
            "What is MVCC?".to_string(),
            "What is Raft consensus?".to_string(),
        ];
        let results = embedder.embed_hybrid_batch_normalized(&texts, &cfg).await;
        assert_eq!(results.len(), 3);
        assert_eq!(results[0].dense, results[2].dense);
        assert_ne!(results[0].dense, results[1].dense);
        for res in &results {
            let norm: f32 = res.dense.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-3, "expected unit norm, got {norm}");
        }
    }

    #[tokio::test]
    async fn concurrent_remote_embeds_coalesce_via_singleflight_and_hit_lockfree_cache() {
        let remote_hits = Arc::new(AtomicU64::new(0));
        let hits_clone = Arc::clone(&remote_hits);
        let app = Router::new().route(
            "/v1/embeddings/hybrid",
            post(move |Json(body): Json<serde_json::Value>| {
                let hits = Arc::clone(&hits_clone);
                async move {
                    hits.fetch_add(1, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(35)).await;
                    let count = if let Some(arr) = body["input"].as_array() {
                        arr.len()
                    } else {
                        1
                    };
                    let data: Vec<serde_json::Value> = (0..count)
                        .map(|idx| {
                            serde_json::json!({
                                "index": idx,
                                "embedding": [0.6, 0.8, 0.0, 0.0],
                                "sparse": { "101": 0.9 },
                                "sparse_tokens": [{ "id": 101, "pos": 0, "weight": 0.9 }]
                            })
                        })
                        .collect();
                    Json(serde_json::json!({ "data": data }))
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let embedder = Arc::new(CompositeDenseEmbedder::new());
        let cfg = EmbedderRuntimeConfig {
            embedding_base_url: format!("http://{addr}/v1"),
            embedding_model: "bge-m3".to_string(),
        };

        // Fire 8 concurrent identical embedding requests — singleflight must coalesce them to 1 HTTP POST.
        let mut tasks = Vec::new();
        for _ in 0..8 {
            let emb = Arc::clone(&embedder);
            let c = cfg.clone();
            tasks.push(tokio::spawn(async move {
                emb.embed_hybrid_normalized("Explain MVCC snapshot isolation", &c)
                    .await
            }));
        }
        let outcomes = futures::future::join_all(tasks).await;
        for res in outcomes {
            let out = res.expect("join");
            assert!(out.used_remote);
            assert!(out.used_remote_sparse);
            assert_eq!(out.dense.len(), 4);
        }
        assert_eq!(
            remote_hits.load(Ordering::SeqCst),
            1,
            "8 concurrent identical remote embed calls must coalesce into 1 HTTP POST"
        );
        let st = embedder.stats();
        assert_eq!(st.remote_calls_total, 1);
        assert!(
            st.singleflight_coalesced_total >= 1,
            "expected singleflight coalesced counter >= 1, got {}",
            st.singleflight_coalesced_total
        );

        // Repeat call must serve from lock-free cache with 0 additional HTTP POSTs.
        let cached = embedder
            .embed_hybrid_normalized("Explain   MVCC   snapshot   isolation", &cfg)
            .await;
        assert!(cached.used_remote);
        assert_eq!(remote_hits.load(Ordering::SeqCst), 1);
        assert!(embedder.stats().cache_hits_total >= 1);
    }
}
