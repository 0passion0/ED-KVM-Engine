//! Composite Dense + Sparse Semantic Embedder Adapter (Local Zero-Lexicon + Optional `bge-m3` `/v1/embeddings/hybrid`).
//!
//! Executes external HTTP embedding calls completely off the engine `RwLock`, caches vectors in a
//! bounded read-concurrent table, retrieves native `bge-m3` dense (1024-d) + ordered `sparse_tokens`
//! (`[{ id, pos, weight }]`) for Phase 6 Salient Diff & Weighted Kendall-Tau geometry, and falls back
//! cleanly to pure-math `fallback_sparse_tokens` when offline.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::RwLock;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::json;

use crate::core::dense_embedder::{
    project_external_embedding, LightweightDenseEmbedder, DENSE_EMBED_DIM,
};
use crate::pipeline::subword_math::{fallback_sparse_tokens, sparse_tokens_from_map, SparseToken};
use crate::ports::{DenseEmbedderPort, EmbedderRuntimeConfig};

const DEFAULT_EMBED_CACHE_CAPACITY: usize = 8192;
const DEFAULT_EMBED_CACHE_TTL_SECS: u64 = 600;

#[derive(Debug, Clone)]
struct LruEntry<V> {
    value: V,
    last_access: u64,
    expires_at: Instant,
}

/// Bounded in-process LRU + TTL cache keyed by normalized `(endpoint, model, text)`.
#[derive(Debug)]
struct LruTtlCache<V> {
    map: HashMap<String, LruEntry<V>>,
    capacity: usize,
    ttl: Duration,
    tick: u64,
}

impl<V: Clone> LruTtlCache<V> {
    fn new(capacity: usize, ttl: Duration) -> Self {
        Self {
            map: HashMap::with_capacity(capacity.min(1024)),
            capacity: capacity.max(16),
            ttl,
            tick: 0,
        }
    }

    fn get(&mut self, key: &str) -> Option<V> {
        let now = Instant::now();
        if let Some(entry) = self.map.get_mut(key) {
            if entry.expires_at > now {
                self.tick = self.tick.wrapping_add(1);
                entry.last_access = self.tick;
                return Some(entry.value.clone());
            }
        }
        self.map.remove(key);
        None
    }

    fn put(&mut self, key: String, value: V) {
        let now = Instant::now();
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;
        let expires_at = now + self.ttl;

        if self.map.len() >= self.capacity && !self.map.contains_key(&key) {
            // Opportunistically purge expired entries first.
            self.map.retain(|_, v| v.expires_at > now);
            if self.map.len() >= self.capacity {
                if let Some(lru_key) = self
                    .map
                    .iter()
                    .min_by_key(|(_, v)| v.last_access)
                    .map(|(k, _)| k.clone())
                {
                    self.map.remove(&lru_key);
                }
            }
        }

        self.map.insert(
            key,
            LruEntry {
                value,
                last_access: tick,
                expires_at,
            },
        );
    }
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
        for x in &mut v {
            *x = (*x as f64 / norm) as f32;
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
/// true single-roundtrip batching, and in-process LRU+TTL hot caching.
#[derive(Debug)]
pub struct CompositeDenseEmbedder {
    local: LightweightDenseEmbedder,
    client: reqwest::Client,
    remote_cache: RwLock<LruTtlCache<Vec<f32>>>,
    raw_remote_cache: RwLock<LruTtlCache<HybridCacheEntry>>,
    hybrid_endpoint_supported: AtomicBool,
}

impl Default for CompositeDenseEmbedder {
    fn default() -> Self {
        Self::new()
    }
}

impl CompositeDenseEmbedder {
    /// Initialize the composite dense+sparse embedder with a pooled keep-alive HTTP client
    /// and bounded LRU+TTL hot caches.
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
            remote_cache: RwLock::new(LruTtlCache::new(cap, ttl)),
            raw_remote_cache: RwLock::new(LruTtlCache::new(cap, ttl)),
            hybrid_endpoint_supported: AtomicBool::new(true),
        }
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
        let mut missing_keys: Vec<String> = Vec::new();
        let mut missing_texts: Vec<String> = Vec::new();
        let mut missing_index_map: HashMap<String, Vec<usize>> = HashMap::new();

        {
            if let Ok(mut cache) = self.raw_remote_cache.write() {
                for (idx, txt) in texts.iter().enumerate() {
                    let key = normalize_embed_cache_key(base, &config.embedding_model, txt);
                    if let Some(hit) = cache.get(&key) {
                        results[idx] = Some(hit);
                    } else {
                        let slots = missing_index_map.entry(key.clone()).or_default();
                        if slots.is_empty() {
                            missing_keys.push(key);
                            missing_texts.push(txt.clone());
                        }
                        slots.push(idx);
                    }
                }
            } else {
                for (idx, txt) in texts.iter().enumerate() {
                    let key = normalize_embed_cache_key(base, &config.embedding_model, txt);
                    let slots = missing_index_map.entry(key.clone()).or_default();
                    if slots.is_empty() {
                        missing_keys.push(key);
                        missing_texts.push(txt.clone());
                    }
                    slots.push(idx);
                }
            }
        }

        if missing_texts.is_empty() {
            return results;
        }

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

        let Some(items) = parsed_items else {
            return results;
        };

        let mut new_entries: Vec<(String, HybridCacheEntry)> = Vec::with_capacity(items.len());
        for (pos, item) in items.into_iter().enumerate() {
            let target_pos = item.index.unwrap_or(pos);
            if target_pos >= missing_keys.len() || item.embedding.is_empty() {
                continue;
            }
            let normalized = l2_normalize_vec(item.embedding);
            let sparse = item.sparse.filter(|m| !m.is_empty());
            let sparse_tokens = item.sparse_tokens.filter(|v| !v.is_empty());
            let entry = (normalized, sparse, sparse_tokens);
            let key = &missing_keys[target_pos];
            if let Some(orig_indices) = missing_index_map.get(key) {
                for &orig_idx in orig_indices {
                    results[orig_idx] = Some(entry.clone());
                }
            }
            new_entries.push((key.clone(), entry));
        }

        if !new_entries.is_empty() {
            if let Ok(mut cache) = self.raw_remote_cache.write() {
                for (key, entry) in new_entries {
                    cache.put(key, entry);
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
    /// Serves hot items from the in-process LRU+TTL cache and dispatches all remaining unique
    /// texts in ONE HTTP POST to `/v1/embeddings/hybrid` (falling back locally on any error).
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
        if let Ok(mut cache) = self.remote_cache.write() {
            if let Some(hit) = cache.get(&cache_key) {
                return Some(hit);
            }
        }
        let raw = self.fetch_remote_raw_embedding(text, config).await?;
        let projected = project_external_embedding(&raw);
        if let Ok(mut cache) = self.remote_cache.write() {
            cache.put(cache_key, projected.clone());
        }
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

    #[test]
    fn lru_ttl_cache_evicts_least_recently_used_and_honors_ttl() {
        let mut cache = LruTtlCache::new(16, Duration::from_secs(60));
        for i in 0..16 {
            cache.put(format!("k{i}"), i);
        }
        // Touch k0 so k1 becomes the LRU victim.
        assert_eq!(cache.get("k0"), Some(0));
        cache.put("k16".to_string(), 16);
        assert_eq!(cache.get("k0"), Some(0));
        assert_eq!(cache.get("k1"), None);
        assert_eq!(cache.get("k16"), Some(16));

        let mut short_ttl = LruTtlCache::new(16, Duration::from_millis(1));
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
}
