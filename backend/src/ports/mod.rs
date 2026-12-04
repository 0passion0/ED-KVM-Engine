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

/// Abstraction over atomic manifold checkpoint storage.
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
}
