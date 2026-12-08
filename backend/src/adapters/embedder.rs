//! Composite Dense + Sparse Semantic Embedder Adapter (Local Zero-Lexicon + Optional `bge-m3` `/v1/embeddings/hybrid`).
//!
//! Executes external HTTP embedding calls completely off the engine `RwLock`, caches vectors in a
//! bounded read-concurrent table, retrieves native `bge-m3` dense (1024-d) + ordered `sparse_tokens`
//! (`[{ id, pos, weight }]`) for Phase 6 Salient Diff & Weighted Kendall-Tau geometry, and falls back
//! cleanly to pure-math `fallback_sparse_tokens` when offline.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::RwLock;
use std::time::Duration;

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::json;

use crate::core::dense_embedder::{
    project_external_embedding, LightweightDenseEmbedder, DENSE_EMBED_DIM,
};
use crate::pipeline::subword_math::{fallback_sparse_tokens, sparse_tokens_from_map, SparseToken};
use crate::ports::{DenseEmbedderPort, EmbedderRuntimeConfig};

const MAX_REMOTE_EMBED_CACHE: usize = 8192;

#[derive(Debug, Deserialize)]
struct OpenAiEmbeddingResponse {
    data: Vec<OpenAiEmbeddingItem>,
}

#[derive(Debug, Deserialize)]
struct OpenAiEmbeddingItem {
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

type HybridCacheEntry = (
    Vec<f32>,
    Option<BTreeMap<String, f32>>,
    Option<Vec<SparseToken>>,
);

/// Production dense + sparse semantic embedder combining sub-100us local zero-lexicon encoding
/// with optional lock-free external `bge-m3` `/v1/embeddings/hybrid` or `/v1/embeddings` API.
#[derive(Debug)]
pub struct CompositeDenseEmbedder {
    local: LightweightDenseEmbedder,
    client: reqwest::Client,
    remote_cache: RwLock<BTreeMap<String, Vec<f32>>>,
    raw_remote_cache: RwLock<BTreeMap<String, HybridCacheEntry>>,
    hybrid_endpoint_supported: AtomicBool,
}

impl Default for CompositeDenseEmbedder {
    fn default() -> Self {
        Self::new()
    }
}

impl CompositeDenseEmbedder {
    /// Initialize the composite dense+sparse embedder with a pooled async HTTP client.
    pub fn new() -> Self {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(6))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            local: LightweightDenseEmbedder::new(),
            client,
            remote_cache: RwLock::new(BTreeMap::new()),
            raw_remote_cache: RwLock::new(BTreeMap::new()),
            hybrid_endpoint_supported: AtomicBool::new(true),
        }
    }

    async fn fetch_remote_raw_hybrid(
        &self,
        text: &str,
        config: &EmbedderRuntimeConfig,
    ) -> Option<HybridCacheEntry> {
        let base = config.embedding_base_url.trim().trim_end_matches('/');
        if base.is_empty() {
            return None;
        }
        let cache_key = format!("{}::{}::{}", base, config.embedding_model, text.trim());
        if let Ok(cache) = self.raw_remote_cache.read() {
            if let Some(hit) = cache.get(&cache_key) {
                return Some(hit.clone());
            }
        }

        let auth_key = std::env::var("EMBEDDING_API_KEY")
            .or_else(|_| std::env::var("OPENAI_API_KEY"))
            .ok()
            .filter(|k| !k.trim().is_empty());

        // 1. Try `/v1/embeddings/hybrid` first when supported (e.g. `BAAI/bge-m3` Dense+Sparse).
        let mut parsed_item: Option<OpenAiEmbeddingItem> = None;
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
                "input": text,
                "return_sparse": true,
            }));
            if let Some(ref key) = auth_key {
                req = req.bearer_auth(key.trim());
            }
            if let Ok(resp) = req.send().await {
                if resp.status().is_success() {
                    if let Ok(parsed) = resp.json::<OpenAiEmbeddingResponse>().await {
                        parsed_item = parsed.data.into_iter().next();
                    }
                } else if resp.status().as_u16() == 404 || resp.status().as_u16() == 405 {
                    self.hybrid_endpoint_supported
                        .store(false, Ordering::Relaxed);
                }
            }
        }

        // 2. Fallback to standard OpenAI-compatible `/v1/embeddings` (Dense only).
        if parsed_item.is_none() {
            let endpoint = if base.ends_with("/embeddings") {
                base.to_string()
            } else {
                format!("{base}/embeddings")
            };
            let mut req = self.client.post(&endpoint).json(&json!({
                "model": config.embedding_model,
                "input": text,
            }));
            if let Some(ref key) = auth_key {
                req = req.bearer_auth(key.trim());
            }
            let resp = req.send().await.ok()?;
            if !resp.status().is_success() {
                return None;
            }
            let parsed: OpenAiEmbeddingResponse = resp.json().await.ok()?;
            parsed_item = parsed.data.into_iter().next();
        }

        let item = parsed_item?;
        if item.embedding.is_empty() {
            return None;
        }
        let normalized = l2_normalize_vec(item.embedding);
        let sparse = item.sparse.filter(|m| !m.is_empty());
        let sparse_tokens = item.sparse_tokens.filter(|v| !v.is_empty());
        let entry = (normalized, sparse, sparse_tokens);
        if let Ok(mut cache) = self.raw_remote_cache.write() {
            if cache.len() >= MAX_REMOTE_EMBED_CACHE {
                if let Some(oldest) = cache.keys().next().cloned() {
                    cache.remove(&oldest);
                }
            }
            cache.insert(cache_key, entry.clone());
        }
        Some(entry)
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

    /// Dense + Native Subword Sparse hybrid embedding retrieval.
    /// Automatically falls back to pure-math `fallback_sparse_tokens` whenever remote sparse
    /// tokens are unavailable (zero natural-language lexicons).
    pub async fn embed_hybrid_normalized(
        &self,
        text: &str,
        config: &EmbedderRuntimeConfig,
    ) -> HybridEmbeddingResult {
        if !config.embedding_base_url.trim().is_empty() {
            if let Some((dense, remote_sparse, remote_sparse_tokens)) =
                self.fetch_remote_raw_hybrid(text, config).await
            {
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
                return HybridEmbeddingResult {
                    dense,
                    sparse,
                    sparse_tokens,
                    embed_model_id: format!("{}-{}", config.embedding_model.trim(), dim),
                    used_remote: true,
                    used_remote_sparse,
                };
            }
        }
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

    async fn fetch_remote_embedding(
        &self,
        text: &str,
        config: &EmbedderRuntimeConfig,
    ) -> Option<Vec<f32>> {
        let base = config.embedding_base_url.trim().trim_end_matches('/');
        if base.is_empty() {
            return None;
        }
        let cache_key = format!("{}::{}::{}", base, config.embedding_model, text.trim());
        if let Ok(cache) = self.remote_cache.read() {
            if let Some(hit) = cache.get(&cache_key) {
                return Some(hit.clone());
            }
        }
        let raw = self.fetch_remote_raw_embedding(text, config).await?;
        let projected = project_external_embedding(&raw);
        if let Ok(mut cache) = self.remote_cache.write() {
            if cache.len() >= MAX_REMOTE_EMBED_CACHE {
                if let Some(oldest) = cache.keys().next().cloned() {
                    cache.remove(&oldest);
                }
            }
            cache.insert(cache_key, projected.clone());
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
