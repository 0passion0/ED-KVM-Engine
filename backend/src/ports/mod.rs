//! Hexagonal Architecture Ports (Traits) enforcing Dependency Inversion.
//! Core pipeline logic depends solely on these abstractions rather than concrete HTTP or filesystem drivers.

use std::collections::BTreeMap;

use async_trait::async_trait;

use crate::domain::{EdkvmResult, OracleProvider, SlotValue};

/// Structured output returned by any upstream Oracle adapter.
#[derive(Debug, Clone)]
pub struct OracleResult {
    pub text: String,
    pub conclusion_code: String,
    pub slots: BTreeMap<String, SlotValue>,
    pub reasoning_steps: Vec<String>,
    pub tokens_used: usize,
    pub provider_used: OracleProvider,
    pub tool_calls: Option<Vec<serde_json::Value>>,
    pub finish_reason: Option<String>,
    pub prompt_tokens: Option<usize>,
    pub completion_tokens: Option<usize>,
    pub upstream_cached_tokens: usize,
    pub upstream_ttft_ms: f64,
    pub upstream_total_ms: f64,
}

/// Optional full multi-turn / tool-calling OpenAI context forwarded on Oracle passthrough.
#[derive(Debug, Clone, Default)]
pub struct UpstreamChatContext {
    pub model: Option<String>,
    pub messages: Vec<serde_json::Value>,
    pub tools: Option<Vec<serde_json::Value>>,
    pub tool_choice: Option<serde_json::Value>,
    pub response_format: Option<serde_json::Value>,
    pub temperature: Option<f64>,
    pub max_tokens: Option<u32>,
    pub max_completion_tokens: Option<u32>,
    pub top_p: Option<f64>,
    pub stop: Option<serde_json::Value>,
    pub seed: Option<i64>,
    pub presence_penalty: Option<f64>,
    pub frequency_penalty: Option<f64>,
    pub reasoning_effort: Option<String>,
    pub n: Option<usize>,
    pub stream_options: Option<serde_json::Value>,
    pub user: Option<String>,
    pub prompt_cache_key: Option<String>,
    pub parallel_tool_calls: Option<bool>,
    pub extra_body: BTreeMap<String, serde_json::Value>,
}

/// Runtime parameters passed to the upstream Oracle port.
#[derive(Debug, Clone)]
pub struct OracleRuntimeConfig {
    pub provider: OracleProvider,
    pub openai_base_url: String,
    pub openai_model: String,
}

/// Abstraction over deterministic local mock or remote LLM upstream Oracle providers.
#[async_trait]
pub trait OraclePort: Send + Sync {
    /// Invoke the active upstream Oracle provider, with graceful deterministic fallback when unconfigured.
    async fn call(
        &self,
        query_text: &str,
        config: &OracleRuntimeConfig,
        reference_qa: &BTreeMap<String, String>,
    ) -> EdkvmResult<OracleResult>;

    /// Invoke the upstream Oracle with full OpenAI-compatible conversation history & tool schemas.
    async fn call_with_context(
        &self,
        query_text: &str,
        _chat_ctx: Option<&UpstreamChatContext>,
        config: &OracleRuntimeConfig,
        reference_qa: &BTreeMap<String, String>,
    ) -> EdkvmResult<OracleResult> {
        self.call(query_text, config, reference_qa).await
    }

    /// Stream incremental text chunks while returning the complete terminal `OracleResult`.
    async fn call_with_context_stream(
        &self,
        query_text: &str,
        chat_ctx: Option<&UpstreamChatContext>,
        config: &OracleRuntimeConfig,
        reference_qa: &BTreeMap<String, String>,
        chunk_tx: tokio::sync::mpsc::UnboundedSender<String>,
    ) -> EdkvmResult<OracleResult> {
        let res = self
            .call_with_context(query_text, chat_ctx, config, reference_qa)
            .await?;
        if !res.text.is_empty() {
            let _ = chunk_tx.send(res.text.clone());
        }
        Ok(res)
    }

    /// Deterministically resolve query logic offline without external network calls.
    fn evaluate_mock(
        &self,
        query_text: &str,
        reference_qa: &BTreeMap<String, String>,
    ) -> OracleResult;
}

/// Abstraction over optional local 1B-3B SLM prose rendering (e.g. Ollama / vLLM).
#[async_trait]
pub trait SlmRendererPort: Send + Sync {
    /// Polish a verified skeleton answer into fluent prose while preserving slots.
    async fn polish(
        &self,
        base_url: &str,
        model: &str,
        query: &str,
        skeleton_text: &str,
        slots_json: &str,
    ) -> Option<String>;
}

/// Runtime parameters for the lightweight dense semantic embedder port.
#[derive(Debug, Clone, Default)]
pub struct EmbedderRuntimeConfig {
    pub embedding_base_url: String,
    pub embedding_model: String,
}

/// Abstraction over lightweight dense semantic encoders (local bilingual 128-d or external `/v1/embeddings`).
#[async_trait]
pub trait DenseEmbedderPort: Send + Sync {
    /// Canonical projected dense vector dimension (`DENSE_EMBED_DIM = 128`).
    fn dim(&self) -> usize;

    /// Human-readable backend identifier for telemetry.
    fn backend_name(&self) -> &'static str;

    /// Synchronous read-concurrent local dense embedding (<100us, safe under shared RwLock).
    fn embed_local(&self, text: &str) -> Vec<f32>;

    /// Async dense embedding supporting optional external OpenAI/Ollama `/v1/embeddings` off-lock.
    async fn embed(&self, text: &str, config: &EmbedderRuntimeConfig) -> Vec<f32> {
        let _ = config;
        self.embed_local(text)
    }

    /// Online Hebbian co-occurrence refinement for newly distilled unseen-domain vocabulary.
    fn observe_cooccurrence(&self, _terms: &[String], _target_centroid: &[f32], _lr: f32) {}

    /// Number of online-aligned unseen terms currently tracked by the dense encoder.
    fn learned_term_count(&self) -> usize {
        0
    }

    /// Clear online-aligned unseen terms (called on engine reset).
    fn clear_online_terms(&self) {}
}

/// Abstraction over atomic manifold checkpoint storage and incremental Write-Ahead Logging (WAL).
pub trait CheckpointStore: Send + Sync {
    /// Atomically persist serialized JSON state to `data_dir/filename` and return path.
    fn save_json(
        &self,
        data_dir: &str,
        filename: &str,
        payload: &serde_json::Value,
    ) -> EdkvmResult<String>;

    /// Load previously persisted JSON checkpoint if present.
    fn load_json(&self, data_dir: &str, filename: &str) -> EdkvmResult<Option<serde_json::Value>>;

    /// Append a single JSONL incremental record to `data_dir/wal_filename`, returning bytes written.
    fn append_wal_line(
        &self,
        _data_dir: &str,
        _wal_filename: &str,
        _record: &serde_json::Value,
    ) -> EdkvmResult<usize> {
        Ok(0)
    }

    /// Read all valid JSONL WAL records from `data_dir/wal_filename`, returning `(records, skipped_corrupted)`.
    fn read_wal_lines(
        &self,
        _data_dir: &str,
        _wal_filename: &str,
    ) -> EdkvmResult<(Vec<serde_json::Value>, usize)> {
        Ok((Vec::new(), 0))
    }

    /// Truncate/reset `data_dir/wal_filename` after atomic base snapshot compaction.
    fn truncate_wal(&self, _data_dir: &str, _wal_filename: &str) -> EdkvmResult<()> {
        Ok(())
    }

    /// Return on-disk byte size of `data_dir/filename` (0 if absent).
    fn file_size_bytes(&self, _data_dir: &str, _filename: &str) -> u64 {
        0
    }
}
