//! Comprehensive End-to-End Verification Suite for the 5 Core Optimization Pillars:
//! 1. Unit-Normalized FP16/F32 Vector Retrieval + Deferred Top-K + Dense SimHash LSH Index (>256 entries)
//! 2. Async Batched WAL + Automatic WAL Compaction + Compact FP16 v2 Snapshot Format across Restart
//! 3. Operator-Configured Tool-Name Allowlist/Denylist Write Policy + Per-Tool Hit Telemetry
//! 4. Surgical Namespace & Single-Key Invalidation (`POST /v1/admin/invalidate`) + WAL Durability
//! 5. Bounded Production Online Shadow Audit Sampling Loop + Live Drift Detection & Prometheus Metrics

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use serde_json::{json, Value};
use tower::ServiceExt;

use edkvm_engine::adapters::storage::{CacheEntryRecord, InMemoryL2StorageBackend, StorageBackend};
use edkvm_engine::api::{build_router, AppState};
use edkvm_engine::domain::{current_epoch_ms, EdkvmConfig, EdkvmResult, OracleProvider};
use edkvm_engine::pipeline::epistemic::{CacheTier, TemporalHalfLife};
use edkvm_engine::ports::{OraclePort, OracleResult, OracleRuntimeConfig, UpstreamChatContext};

struct ProgrammableMockOracle {
    calls: AtomicUsize,
    override_answer: Mutex<Option<String>>,
    override_finish_reason: Mutex<Option<String>>,
}

impl ProgrammableMockOracle {
    fn new() -> Self {
        Self {
            calls: AtomicUsize::new(0),
            override_answer: Mutex::new(None),
            override_finish_reason: Mutex::new(None),
        }
    }

    fn call_count(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn set_override_answer(&self, answer: Option<String>) {
        *self.override_answer.lock().expect("lock") = answer;
    }

    fn set_override_finish_reason(&self, finish_reason: Option<String>) {
        *self.override_finish_reason.lock().expect("lock") = finish_reason;
    }
}

fn make_oracle_result(
    text: String,
    tool_calls: Option<Vec<Value>>,
    finish_reason: &str,
) -> OracleResult {
    OracleResult {
        text,
        conclusion_code: "OPT_MOCK".to_string(),
        slots: BTreeMap::new(),
        reasoning_steps: Vec::new(),
        tokens_used: 64,
        provider_used: OracleProvider::Mock,
        tool_calls,
        finish_reason: Some(finish_reason.to_string()),
        prompt_tokens: Some(48),
        completion_tokens: Some(24),
        upstream_cached_tokens: 0,
        upstream_ttft_ms: 4.0,
        upstream_total_ms: 10.0,
    }
}

#[async_trait]
impl OraclePort for ProgrammableMockOracle {
    async fn call(
        &self,
        prompt: &str,
        _config: &OracleRuntimeConfig,
        _reference_qa: &BTreeMap<String, String>,
    ) -> EdkvmResult<OracleResult> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if let Some(ov) = self.override_answer.lock().expect("lock").clone() {
            let fr = self
                .override_finish_reason
                .lock()
                .expect("lock")
                .clone()
                .unwrap_or_else(|| "stop".to_string());
            return Ok(make_oracle_result(ov, None, &fr));
        }
        Ok(make_oracle_result(
            format!(
                "Detailed authoritative reference summary addressing topic [{prompt}] with verifiable engineering specifications."
            ),
            None,
            "stop",
        ))
    }

    async fn call_with_context(
        &self,
        prompt: &str,
        context: Option<&UpstreamChatContext>,
        config: &OracleRuntimeConfig,
        reference_qa: &BTreeMap<String, String>,
    ) -> EdkvmResult<OracleResult> {
        if let Some(ctx) = context {
            if let Some(tools) = &ctx.tools {
                let tool_names: Vec<&str> = tools
                    .iter()
                    .filter_map(|t| {
                        t.get("function")
                            .and_then(|f| f.get("name"))
                            .and_then(|n| n.as_str())
                    })
                    .collect();
                let lower = prompt.to_ascii_lowercase();
                if lower.contains("delete") && tool_names.contains(&"delete_order") {
                    self.calls.fetch_add(1, Ordering::SeqCst);
                    return Ok(make_oracle_result(
                        String::new(),
                        Some(vec![json!({
                            "id": format!("call_del_{}", self.calls.load(Ordering::SeqCst)),
                            "type": "function",
                            "function": {
                                "name": "delete_order",
                                "arguments": "{\"order_id\":\"ORD-991\"}"
                            }
                        })]),
                        "tool_calls",
                    ));
                }
                if lower.contains("weather") && tool_names.contains(&"get_weather") {
                    self.calls.fetch_add(1, Ordering::SeqCst);
                    return Ok(make_oracle_result(
                        String::new(),
                        Some(vec![json!({
                            "id": format!("call_wx_{}", self.calls.load(Ordering::SeqCst)),
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": "{\"city\":\"Tokyo\"}"
                            }
                        })]),
                        "tool_calls",
                    ));
                }
            }
        }
        self.call(prompt, config, reference_qa).await
    }

    fn evaluate_mock(
        &self,
        prompt: &str,
        _reference_qa: &BTreeMap<String, String>,
    ) -> OracleResult {
        make_oracle_result(format!("Mock answer for {prompt}"), None, "stop")
    }
}

fn make_temp_dir(tag: &str) -> String {
    let dir = std::env::temp_dir().join(format!(
        "edkvm_opt_{tag}_{}_{}",
        std::process::id(),
        current_epoch_ms()
    ));
    let _ = std::fs::create_dir_all(&dir);
    dir.to_string_lossy().to_string()
}

fn base_test_config(data_dir: String) -> EdkvmConfig {
    let sqlite_path = std::path::Path::new(&data_dir)
        .join("audit.db")
        .to_string_lossy()
        .to_string();
    EdkvmConfig {
        oracle_provider: OracleProvider::Openai,
        openai_model: "opt-test-model-v1".to_string(),
        embedding_base_url: String::new(),
        reranker_base_url: String::new(),
        enable_wal: true,
        data_dir,
        sqlite_path,
        cache_tool_calls: true,
        enable_l2_global_sharing: true,
        shadow_audit_sample_rate: 0.0,
        ..EdkvmConfig::default()
    }
}

async fn post_json(
    app: &axum::Router,
    uri: &str,
    payload: Value,
    extra_headers: &[(&str, &str)],
) -> (StatusCode, Value, axum::http::HeaderMap) {
    let mut builder = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json");
    for (k, v) in extra_headers {
        builder = builder.header(*k, *v);
    }
    let req = builder
        .body(Body::from(payload.to_string()))
        .expect("build req");
    let resp = app.clone().oneshot(req).await.expect("oneshot");
    let status = resp.status();
    let headers = resp.headers().clone();
    let body = to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .expect("bytes");
    let json_val: Value = serde_json::from_slice(&body).unwrap_or_else(|_| json!({}));
    (status, json_val, headers)
}

async fn get_text(app: &axum::Router, uri: &str) -> (StatusCode, String) {
    let req = Request::builder()
        .method("GET")
        .uri(uri)
        .body(Body::empty())
        .expect("req");
    let resp = app.clone().oneshot(req).await.expect("oneshot");
    let status = resp.status();
    let body = to_bytes(resp.into_body(), 2 * 1024 * 1024)
        .await
        .expect("bytes");
    (status, String::from_utf8_lossy(&body).to_string())
}

fn deterministic_vec(seed: usize, dim: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(dim);
    let mut x = (seed as u64)
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    for i in 0..dim {
        x = x
            .wrapping_mul(2862933555777941757)
            .wrapping_add((i as u64).wrapping_mul(3037000493) ^ 0x9E37_79B9_7F4A_7C15);
        let bits = ((x >> 33) as i32) as f32 / (i32::MAX as f32);
        v.push(bits);
    }
    v
}

#[tokio::test]
async fn dense_lsh_and_unit_dot_search_scales_past_256_entries_with_high_recall() {
    let dim = 256;
    let store = InMemoryL2StorageBackend::with_embed_config(
        1024,
        "test-model".to_string(),
        "local-hash".to_string(),
        dim,
        true,
    );
    let ns = "global::l2_shared::scale_test";
    let total = 320_usize;
    let mut vectors: Vec<Vec<f32>> = Vec::with_capacity(total);

    for i in 0..total {
        let emb = deterministic_vec(i + 1, dim);
        vectors.push(emb.clone());
        let rec = CacheEntryRecord {
            key: format!("doc_key_{i}"),
            namespace: ns.to_string(),
            tier: CacheTier::L2GlobalShared,
            normalized_query: format!("query topic {i}"),
            answer: format!("answer payload {i}"),
            embedding: emb,
            embed_model_id: "local-hash".to_string(),
            vector_dim: dim,
            sparse_weights: BTreeMap::new(),
            sparse_tokens: Vec::new(),
            half_life: TemporalHalfLife::Eternal,
            half_life_secs: 86_400.0 * 30.0,
            created_at_ms: current_epoch_ms(),
            knowledge_epoch: 1,
            model_version: "test-model".to_string(),
            prompt_tokens: 20,
            output_tokens: 20,
            symbolic_json: "{}".to_string(),
            tool_calls: None,
            finish_reason: Some("stop".to_string()),
        };
        assert!(store.put(rec).await);
    }

    // LSH index activates once namespace exceeds 256 entries.
    assert_eq!(store.indexed_lsh_namespaces(), 1);

    // Query near-duplicate perturbations of 40 distinct vectors and verify >= 95% Top-1 recall.
    let mut hits = 0_usize;
    for probe_idx in (0..total).step_by(8) {
        let mut q = vectors[probe_idx].clone();
        for (j, val) in q.iter_mut().enumerate() {
            *val += if j % 2 == 0 { 0.008 } else { -0.008 };
        }
        let cands = store.search_candidates(ns, &q, 3, 0.5).await;
        assert!(!cands.is_empty());
        if cands[0].record.key == format!("doc_key_{probe_idx}") && cands[0].raw_cosine > 0.99 {
            hits += 1;
        }
    }
    assert!(
        hits >= 39,
        "expected >= 39/40 Top-1 LSH recall on unit-dot FP16 vectors, got {hits}/40"
    );

    // Surgical single-key eviction removes only doc_key_0.
    assert!(store.invalidate_key(ns, "doc_key_0").await);
    assert!(!store.invalidate_key(ns, "doc_key_0").await);
    let after_key = store.search_candidates(ns, &vectors[0], 1, -1.0).await;
    assert_ne!(after_key[0].record.key, "doc_key_0");

    // Surgical namespace eviction drops the entire namespace & removes its LSH index.
    let removed = store.invalidate_namespace(ns).await;
    assert_eq!(removed, total - 1);
    assert_eq!(store.indexed_lsh_namespaces(), 0);
}

#[tokio::test]
async fn compact_fp16_snapshot_async_wal_and_auto_compaction_survive_restart() {
    let dir = make_temp_dir("compact_wal");
    let mut cfg = base_test_config(dir.clone());
    cfg.wal_compact_ops = 16; // trigger auto-compaction cleanly after 16 writes

    let oracle1 = Arc::new(ProgrammableMockOracle::new());
    let (state1, _worker1) = AppState::new_with_oracle(cfg.clone(), oracle1.clone(), false);
    let app1 = build_router(state1.clone());

    let queries: Vec<String> = (0..18)
        .map(|i| {
            format!(
                "Explain distributed consensus mechanism number {i} and Raft log replication guarantees"
            )
        })
        .collect();

    for q in &queries {
        let (status, _, headers) = post_json(
            &app1,
            "/v1/chat/completions",
            json!({
                "model": "opt-test-model-v1",
                "messages": [{"role": "user", "content": q}]
            }),
            &[],
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            headers
                .get("x-edkvm-route")
                .and_then(|v| v.to_str().ok())
                .unwrap_or(""),
            "FULL_ORACLE"
        );
    }

    // Flush the async batched WAL worker deterministically.
    state1.shared_gateway.flush_wal().await;

    let stats1 = state1.shared_gateway.admin_stats();
    assert!(
        stats1.wal_compactions >= 1,
        "expected automatic WAL compaction to fire after 18 puts (threshold=16), got {}",
        stats1.wal_compactions
    );
    assert_eq!(stats1.wal_ops_pending, 0);

    // Verify snapshot on disk uses compact v2 FP16 Base64 encoding (no raw float array).
    let snap_path = std::path::Path::new(&dir).join("shared_cache_snapshot.json");
    let snap_raw = std::fs::read_to_string(&snap_path).expect("snapshot file must exist");
    let snap_json: Value = serde_json::from_str(&snap_raw).expect("valid snapshot json");
    assert_eq!(snap_json["version"], 2);
    let compact_recs = snap_json["compactRecords"]
        .as_array()
        .expect("compactRecords array");
    assert!(!compact_recs.is_empty());
    assert!(
        compact_recs[0]["embeddingF16B64"]
            .as_str()
            .is_some_and(|s| s.len() > 16),
        "compact v2 record must store FP16 base64 vector"
    );
    assert!(snap_json.get("records").is_none());

    // Reboot fresh Gateway #2 from the same data_dir and verify zero upstream calls on replay!
    let oracle2 = Arc::new(ProgrammableMockOracle::new());
    let (state2, _worker2) = AppState::new_with_oracle(cfg.clone(), oracle2.clone(), true);
    let app2 = build_router(state2);

    for q in &queries {
        let (status, body, headers) = post_json(
            &app2,
            "/v1/chat/completions",
            json!({
                "model": "opt-test-model-v1",
                "messages": [{"role": "user", "content": q}]
            }),
            &[],
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            headers
                .get("x-edkvm-route")
                .and_then(|v| v.to_str().ok())
                .unwrap_or(""),
            "LOCAL_DIRECT",
            "query should hit restored compact v2 FP16 + WAL cache after restart: {q}"
        );
        assert!(body["choices"][0]["message"]["content"]
            .as_str()
            .is_some_and(|s| s.contains("authoritative reference summary")));
    }
    assert_eq!(
        oracle2.call_count(),
        0,
        "rebooted gateway must serve all restored queries with zero upstream calls"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn tool_allowlist_and_denylist_block_mutating_tools_and_track_tool_hits() {
    let dir = make_temp_dir("tool_policy");
    let mut cfg = base_test_config(dir.clone());
    cfg.cache_tool_denylist = vec!["delete_order".to_string(), "transfer_funds".to_string()];

    let oracle = Arc::new(ProgrammableMockOracle::new());
    let (state, _worker) = AppState::new_with_oracle(cfg, oracle.clone(), false);
    let app = build_router(state.clone());

    let tools = json!([
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Read weather data",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }
        },
        {
            "type": "function",
            "function": {
                "name": "delete_order",
                "description": "Mutating delete operation",
                "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}}
            }
        }
    ]);

    // 1. Read-only `get_weather`: Turn 1 misses & caches, Turn 2 hits LOCAL_DIRECT and tracks tool_hit_counts.
    let weather_req = json!({
        "model": "opt-test-model-v1",
        "messages": [{"role": "user", "content": "Check the weather in Tokyo"}],
        "tools": tools
    });
    let (s1, _, h1) = post_json(&app, "/v1/chat/completions", weather_req.clone(), &[]).await;
    assert_eq!(s1, StatusCode::OK);
    assert_eq!(h1.get("x-edkvm-route").unwrap(), "FULL_ORACLE");
    assert_eq!(oracle.call_count(), 1);

    let (s2, b2, h2) = post_json(&app, "/v1/chat/completions", weather_req, &[]).await;
    assert_eq!(s2, StatusCode::OK);
    assert_eq!(h2.get("x-edkvm-route").unwrap(), "LOCAL_DIRECT");
    assert_eq!(oracle.call_count(), 1);
    assert_eq!(
        b2["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "get_weather"
    );

    // 2. Denylisted `delete_order`: Turn 1 must NOT be cached; Turn 2 must still hit FULL_ORACLE!
    let delete_req = json!({
        "model": "opt-test-model-v1",
        "messages": [{"role": "user", "content": "Please delete order ORD-991"}],
        "tools": tools
    });
    let (s3, _, h3) = post_json(&app, "/v1/chat/completions", delete_req.clone(), &[]).await;
    assert_eq!(s3, StatusCode::OK);
    assert_eq!(h3.get("x-edkvm-route").unwrap(), "FULL_ORACLE");
    assert_eq!(oracle.call_count(), 2);

    let (s4, _, h4) = post_json(&app, "/v1/chat/completions", delete_req, &[]).await;
    assert_eq!(s4, StatusCode::OK);
    assert_eq!(
        h4.get("x-edkvm-route").unwrap(),
        "FULL_ORACLE",
        "denylisted mutating tool call must never be served from cache"
    );
    assert_eq!(oracle.call_count(), 3);

    // Verify telemetry counters & Prometheus metrics.
    let stats = state.shared_gateway.admin_stats();
    assert!(stats.tool_policy_blocked >= 2);
    assert_eq!(stats.tool_hit_counts.get("get_weather").copied(), Some(1));
    assert_eq!(stats.tool_hit_counts.get("delete_order").copied(), None);
    assert!(
        stats
            .l2_write_rejected_breakdown
            .get("tool_policy_blocked")
            .copied()
            .unwrap_or(0)
            >= 2
    );

    let (pm_status, prom) = get_text(&app, "/metrics").await;
    assert_eq!(pm_status, StatusCode::OK);
    assert!(prom.contains("edkvm_tool_policy_blocked_total"));
    assert!(prom.contains("edkvm_l2_write_rejected_total{reason=\"tool_policy_blocked\"}"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn surgical_admin_invalidate_evicts_target_namespace_or_key_and_persists() {
    let dir = make_temp_dir("surgical_invalidate");
    let cfg = base_test_config(dir.clone());

    let oracle1 = Arc::new(ProgrammableMockOracle::new());
    let (state1, _worker1) = AppState::new_with_oracle(cfg.clone(), oracle1.clone(), false);
    let app1 = build_router(state1.clone());

    let q_a = "Explain how B-trees maintain balanced search depth across disk pages";
    let q_b = "Explain how LSM-trees batch sequential writes into immutable SSTables";

    // Warm two distinct system-prompt namespaces (ns_alpha and ns_beta).
    let (_, _, h_a) = post_json(
        &app1,
        "/v1/chat/completions",
        json!({
            "model": "opt-test-model-v1",
            "messages": [
                {"role": "system", "content": "You are database architect Alpha."},
                {"role": "user", "content": q_a}
            ]
        }),
        &[],
    )
    .await;
    let ns_alpha = h_a
        .get("x-edkvm-namespace")
        .and_then(|v| v.to_str().ok())
        .expect("ns_alpha header")
        .to_string();

    let (_, _, _) = post_json(
        &app1,
        "/v1/chat/completions",
        json!({
            "model": "opt-test-model-v1",
            "messages": [
                {"role": "system", "content": "You are database architect Alpha."},
                {"role": "user", "content": q_b}
            ]
        }),
        &[],
    )
    .await;

    let (_, _, h_beta) = post_json(
        &app1,
        "/v1/chat/completions",
        json!({
            "model": "opt-test-model-v1",
            "messages": [
                {"role": "system", "content": "You are storage engineer Beta."},
                {"role": "user", "content": q_a}
            ]
        }),
        &[],
    )
    .await;
    let ns_beta = h_beta
        .get("x-edkvm-namespace")
        .and_then(|v| v.to_str().ok())
        .expect("ns_beta header")
        .to_string();
    assert_ne!(ns_alpha, ns_beta);

    let epoch_before = state1
        .shared_gateway
        .admin_stats()
        .lifecycle
        .knowledge_epoch;

    // 1. Surgically evict ONLY q_a inside ns_alpha.
    let (inv_s1, inv_b1, _) = post_json(
        &app1,
        "/v1/admin/invalidate",
        json!({
            "namespace": ns_alpha,
            "key": q_a
        }),
        &[],
    )
    .await;
    assert_eq!(inv_s1, StatusCode::OK);
    assert_eq!(inv_b1["removedEntries"], 1);
    assert_eq!(inv_b1["knowledgeEpoch"], epoch_before);

    // q_b in ns_alpha and q_a in ns_beta must BOTH still hit LOCAL_DIRECT!
    let (_, _, hit_b) = post_json(
        &app1,
        "/v1/chat/completions",
        json!({
            "model": "opt-test-model-v1",
            "messages": [
                {"role": "system", "content": "You are database architect Alpha."},
                {"role": "user", "content": q_b}
            ]
        }),
        &[],
    )
    .await;
    assert_eq!(hit_b.get("x-edkvm-route").unwrap(), "LOCAL_DIRECT");

    let (_, _, hit_beta) = post_json(
        &app1,
        "/v1/chat/completions",
        json!({
            "model": "opt-test-model-v1",
            "messages": [
                {"role": "system", "content": "You are storage engineer Beta."},
                {"role": "user", "content": q_a}
            ]
        }),
        &[],
    )
    .await;
    assert_eq!(hit_beta.get("x-edkvm-route").unwrap(), "LOCAL_DIRECT");

    // 2. Now surgically evict ALL of ns_alpha without touching ns_beta.
    let (inv_s2, inv_b2, _) = post_json(
        &app1,
        "/v1/admin/invalidate",
        json!({ "namespace": ns_alpha }),
        &[],
    )
    .await;
    assert_eq!(inv_s2, StatusCode::OK);
    assert!(inv_b2["removedEntries"].as_u64().unwrap_or(0) >= 1);
    assert_eq!(inv_b2["knowledgeEpoch"], epoch_before);

    // Reboot fresh Gateway #2 from WAL and verify ns_alpha stays evicted while ns_beta still hits!
    let oracle2 = Arc::new(ProgrammableMockOracle::new());
    let (state2, _worker2) = AppState::new_with_oracle(cfg, oracle2.clone(), true);
    let app2 = build_router(state2);

    let (_, _, r_beta) = post_json(
        &app2,
        "/v1/chat/completions",
        json!({
            "model": "opt-test-model-v1",
            "messages": [
                {"role": "system", "content": "You are storage engineer Beta."},
                {"role": "user", "content": q_a}
            ]
        }),
        &[],
    )
    .await;
    assert_eq!(r_beta.get("x-edkvm-route").unwrap(), "LOCAL_DIRECT");
    assert_eq!(oracle2.call_count(), 0);

    let (_, _, r_alpha) = post_json(
        &app2,
        "/v1/chat/completions",
        json!({
            "model": "opt-test-model-v1",
            "messages": [
                {"role": "system", "content": "You are database architect Alpha."},
                {"role": "user", "content": q_b}
            ]
        }),
        &[],
    )
    .await;
    assert_eq!(r_alpha.get("x-edkvm-route").unwrap(), "FULL_ORACLE");
    assert_eq!(oracle2.call_count(), 1);

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn online_shadow_audit_samples_hits_and_detects_upstream_drift() {
    let dir = make_temp_dir("shadow_audit");
    let mut cfg = base_test_config(dir.clone());
    cfg.shadow_audit_sample_rate = 1.0; // sample every LOCAL_DIRECT hit

    let oracle = Arc::new(ProgrammableMockOracle::new());
    oracle.set_override_answer(Some(
        "The standard TLS 1.3 handshake completes in exactly 1-RTT using ephemeral ECDHE key exchange."
            .to_string(),
    ));
    let (state, _worker) = AppState::new_with_oracle(cfg, oracle.clone(), false);
    let app = build_router(state.clone());

    let query = "How many round trips does a standard TLS 1.3 handshake require?";

    // Warm the cache with initial answer.
    let (s1, _, h1) = post_json(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "opt-test-model-v1",
            "messages": [{"role": "user", "content": query}]
        }),
        &[],
    )
    .await;
    assert_eq!(s1, StatusCode::OK);
    assert_eq!(h1.get("x-edkvm-route").unwrap(), "FULL_ORACLE");

    // Mutate upstream oracle to simulate sudden upstream semantic drift!
    oracle.set_override_answer(Some(
        "Completely unrelated culinary recipe: bake sourdough bread at 450 degrees Fahrenheit for 35 minutes."
            .to_string(),
    ));

    // Trigger LOCAL_DIRECT cache hit -> spawns async online shadow audit in the background.
    let (s2, _, h2) = post_json(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "opt-test-model-v1",
            "messages": [{"role": "user", "content": query}]
        }),
        &[],
    )
    .await;
    assert_eq!(s2, StatusCode::OK);
    assert_eq!(h2.get("x-edkvm-route").unwrap(), "LOCAL_DIRECT");

    // Wait briefly for the bounded background shadow audit task to finish.
    let mut observed = false;
    for _ in 0..40 {
        let stats = state.shared_gateway.admin_stats();
        if stats.online_shadow_audits_sampled >= 1 {
            observed = true;
            assert!(stats.shadow_audit_count >= 1);
            assert!(
                stats.rolling_shadow_quality < 0.85,
                "drifted upstream response must lower rolling_shadow_quality, got {}",
                stats.rolling_shadow_quality
            );
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(
        observed,
        "expected online shadow audit background worker to complete within 1s"
    );

    let (pm_status, prom) = get_text(&app, "/metrics").await;
    assert_eq!(pm_status, StatusCode::OK);
    assert!(prom.contains("edkvm_online_shadow_audits_total 1"));

    let _ = std::fs::remove_dir_all(&dir);
}

fn signed_deterministic_vec(seed: usize, dim: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(dim);
    let mut x = (seed as u64)
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    for i in 0..dim {
        x = x
            .wrapping_mul(2862933555777941757)
            .wrapping_add((i as u64).wrapping_mul(3037000493) ^ 0x9E37_79B9_7F4A_7C15);
        let bits = ((x >> 32) as i32) as f32 / (i32::MAX as f32);
        v.push(bits);
    }
    v
}

fn normalize_unit_vec(mut v: Vec<f32>) -> Vec<f32> {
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

fn orthogonal_blend_vec(base: &[f32], noise_seed: usize, target_cos: f64) -> Vec<f32> {
    let dim = base.len();
    let raw = signed_deterministic_vec(noise_seed, dim);
    let dot: f64 = base
        .iter()
        .zip(raw.iter())
        .map(|(&a, &b)| (a as f64) * (b as f64))
        .sum();
    let mut orth: Vec<f32> = raw
        .iter()
        .zip(base.iter())
        .map(|(&r, &b)| (r as f64 - dot * (b as f64)) as f32)
        .collect();
    orth = normalize_unit_vec(orth);
    let sin_part = (1.0 - target_cos * target_cos).max(0.0).sqrt();
    let blended: Vec<f32> = base
        .iter()
        .zip(orth.iter())
        .map(|(&b, &o)| ((b as f64) * target_cos + (o as f64) * sin_part) as f32)
        .collect();
    normalize_unit_vec(blended)
}

#[tokio::test]
async fn hybrid_sparse_inverted_index_rescues_rare_identifiers_and_rrf_promotes_exact_match() {
    let dim = 256;
    let store = InMemoryL2StorageBackend::with_embed_config(
        1024,
        "test-model".to_string(),
        "local-hash".to_string(),
        dim,
        true,
    );
    let ns = "global::l2_shared::hybrid_rrf_test";

    // Populate >256 unit-sphere background entries so BOTH Dense SimHash LSH and Sparse Inverted Index are active.
    for i in 0..300_usize {
        let mut sw = BTreeMap::new();
        sw.insert("cluster".to_string(), 0.7_f32);
        sw.insert(format!("topic_{i}"), 1.1_f32);
        let rec = CacheEntryRecord {
            key: format!("bg_doc_{i}"),
            namespace: ns.to_string(),
            tier: CacheTier::L2GlobalShared,
            normalized_query: format!("cluster topic_{i} runtime overview"),
            answer: format!("background answer {i}"),
            embedding: normalize_unit_vec(signed_deterministic_vec(i + 100, dim)),
            embed_model_id: "local-hash".to_string(),
            vector_dim: dim,
            sparse_weights: sw,
            sparse_tokens: Vec::new(),
            half_life: TemporalHalfLife::Eternal,
            half_life_secs: 86_400.0 * 30.0,
            created_at_ms: current_epoch_ms(),
            knowledge_epoch: 1,
            model_version: "test-model".to_string(),
            prompt_tokens: 20,
            output_tokens: 20,
            symbolic_json: "{}".to_string(),
            tool_calls: None,
            finish_reason: Some("stop".to_string()),
        };
        assert!(store.put(rec).await);
    }

    let query_vec = normalize_unit_vec(signed_deterministic_vec(99_991, dim));

    // Distractor has higher dense cosine (~0.97) but lacks the exact error code tokens.
    let mut distractor_sw = BTreeMap::new();
    distractor_sw.insert("cluster".to_string(), 0.9_f32);
    distractor_sw.insert("config".to_string(), 0.8_f32);
    assert!(
        store
            .put(CacheEntryRecord {
                key: "doc_dense_distractor".to_string(),
                namespace: ns.to_string(),
                tier: CacheTier::L2GlobalShared,
                normalized_query: "cluster config troubleshooting".to_string(),
                answer: "generic cluster config advice".to_string(),
                embedding: orthogonal_blend_vec(&query_vec, 7001, 0.97),
                embed_model_id: "local-hash".to_string(),
                vector_dim: dim,
                sparse_weights: distractor_sw,
                sparse_tokens: Vec::new(),
                half_life: TemporalHalfLife::Eternal,
                half_life_secs: 86_400.0 * 30.0,
                created_at_ms: current_epoch_ms(),
                knowledge_epoch: 1,
                model_version: "test-model".to_string(),
                prompt_tokens: 20,
                output_tokens: 20,
                symbolic_json: "{}".to_string(),
                tool_calls: None,
                finish_reason: Some("stop".to_string()),
            })
            .await
    );

    // Exact identifier target has slightly lower dense cosine (~0.90) but exact rare sparse tokens.
    let mut target_sw = BTreeMap::new();
    target_sw.insert("err_econnreset_9042".to_string(), 2.4_f32);
    target_sw.insert("pgbouncer_pool_exhausted".to_string(), 2.2_f32);
    assert!(
        store
            .put(CacheEntryRecord {
                key: "doc_target_rrf".to_string(),
                namespace: ns.to_string(),
                tier: CacheTier::L2GlobalShared,
                normalized_query: "err_econnreset_9042 pgbouncer_pool_exhausted".to_string(),
                answer: "exact mitigation for err_econnreset_9042".to_string(),
                embedding: orthogonal_blend_vec(&query_vec, 7002, 0.90),
                embed_model_id: "local-hash".to_string(),
                vector_dim: dim,
                sparse_weights: target_sw,
                sparse_tokens: Vec::new(),
                half_life: TemporalHalfLife::Eternal,
                half_life_secs: 86_400.0 * 30.0,
                created_at_ms: current_epoch_ms(),
                knowledge_epoch: 1,
                model_version: "test-model".to_string(),
                prompt_tokens: 20,
                output_tokens: 20,
                symbolic_json: "{}".to_string(),
                tool_calls: None,
                finish_reason: Some("stop".to_string()),
            })
            .await
    );

    assert_eq!(store.indexed_lsh_namespaces(), 1);
    assert_eq!(store.indexed_sparse_namespaces(), 1);

    let mut q_sparse = BTreeMap::new();
    q_sparse.insert("err_econnreset_9042".to_string(), 2.4_f32);
    q_sparse.insert("pgbouncer_pool_exhausted".to_string(), 2.2_f32);
    let hits = store
        .search_candidates_hybrid(ns, &query_vec, &q_sparse, &[], 5, 0.70)
        .await;
    assert!(hits.len() >= 2);
    assert_eq!(
        hits[0].record.key, "doc_target_rrf",
        "Hybrid RRF must promote exact rare-identifier match ahead of higher-cosine distractor"
    );
    assert!(
        hits[0].raw_cosine > 0.85 && hits[0].raw_cosine < 0.94,
        "StorageSearchHit.raw_cosine must remain pure cosine (not distorted by RRF), got {}",
        hits[0].raw_cosine
    );
    assert!(
        store.hybrid_rrf_promotions() >= 1,
        "expected hybrid_rrf_promotions >= 1"
    );

    // Populate a hot dense cluster around query_vec (40 generic docs at cos ~0.96) so exact LSH
    // buckets saturate >= DENSE_LSH_MIN_CANDIDATES without 1-bit expansion, then verify Sparse
    // Inverted Index rescues rare-identifier docs at cos ~0.72 into production Top-8!
    for j in 0..40_usize {
        let mut c_sw = BTreeMap::new();
        c_sw.insert("cluster".to_string(), 0.7_f32);
        assert!(
            store
                .put(CacheEntryRecord {
                    key: format!("hot_cluster_doc_{j}"),
                    namespace: ns.to_string(),
                    tier: CacheTier::L2GlobalShared,
                    normalized_query: format!("generic hot cluster query {j}"),
                    answer: format!("generic hot answer {j}"),
                    embedding: orthogonal_blend_vec(&query_vec, 12_000 + j, 0.96),
                    embed_model_id: "local-hash".to_string(),
                    vector_dim: dim,
                    sparse_weights: c_sw,
                    sparse_tokens: Vec::new(),
                    half_life: TemporalHalfLife::Eternal,
                    half_life_secs: 86_400.0 * 30.0,
                    created_at_ms: current_epoch_ms(),
                    knowledge_epoch: 1,
                    model_version: "test-model".to_string(),
                    prompt_tokens: 20,
                    output_tokens: 20,
                    symbolic_json: "{}".to_string(),
                    tool_calls: None,
                    finish_reason: Some("stop".to_string()),
                })
                .await
        );
    }

    for k in 0..8_usize {
        let rescue_token = format!("zxq_rescue_err_{k}_7741");
        let mut r_sw = BTreeMap::new();
        r_sw.insert(rescue_token.clone(), 3.0_f32);
        let rescue_vec = orthogonal_blend_vec(&query_vec, 8100 + k * 17, 0.72);
        assert!(
            store
                .put(CacheEntryRecord {
                    key: format!("doc_lsh_rescue_{k}"),
                    namespace: ns.to_string(),
                    tier: CacheTier::L2GlobalShared,
                    normalized_query: rescue_token.clone(),
                    answer: format!("rescued answer {k}"),
                    embedding: rescue_vec,
                    embed_model_id: "local-hash".to_string(),
                    vector_dim: dim,
                    sparse_weights: r_sw,
                    sparse_tokens: Vec::new(),
                    half_life: TemporalHalfLife::Eternal,
                    half_life_secs: 86_400.0 * 30.0,
                    created_at_ms: current_epoch_ms(),
                    knowledge_epoch: 1,
                    model_version: "test-model".to_string(),
                    prompt_tokens: 20,
                    output_tokens: 20,
                    symbolic_json: "{}".to_string(),
                    tool_calls: None,
                    finish_reason: Some("stop".to_string()),
                })
                .await
        );

        let mut rq_sparse = BTreeMap::new();
        rq_sparse.insert(rescue_token, 3.0_f32);
        let rescue_hits = store
            .search_candidates_hybrid(ns, &query_vec, &rq_sparse, &[], 8, 0.65)
            .await;
        assert!(
            rescue_hits
                .iter()
                .any(|h| h.record.key == format!("doc_lsh_rescue_{k}")),
            "expected sparse inverted index to rescue doc_lsh_rescue_{k} into Top-8"
        );
    }
    assert!(
        store.hybrid_sparse_rescues() >= 1,
        "expected hybrid_sparse_rescues >= 1 when LSH misses cos~0.72 entries, got {}",
        store.hybrid_sparse_rescues()
    );
}

#[tokio::test]
async fn shadow_audit_auto_heal_refreshes_drifted_cache_entry_in_place_and_persists() {
    let dir = make_temp_dir("shadow_auto_heal_refresh");
    let mut cfg = base_test_config(dir.clone());
    cfg.shadow_audit_sample_rate = 1.0;
    cfg.shadow_auto_heal_enabled = true;
    cfg.shadow_heal_in_place_refresh = true;
    cfg.shadow_heal_divergence_threshold = 0.35;

    let oracle1 = Arc::new(ProgrammableMockOracle::new());
    oracle1.set_override_answer(Some(
        "Kubernetes 1.28 introduced native sidecar containers behind an alpha feature gate."
            .to_string(),
    ));
    let (state1, _worker1) = AppState::new_with_oracle(cfg.clone(), oracle1.clone(), false);
    let app1 = build_router(state1.clone());

    let query = "What is the release status of Kubernetes native sidecar containers?";

    // Turn 1: Warm cache with v1 answer.
    let (s1, b1, h1) = post_json(
        &app1,
        "/v1/chat/completions",
        json!({
            "model": "opt-test-model-v1",
            "messages": [{"role": "user", "content": query}]
        }),
        &[],
    )
    .await;
    assert_eq!(s1, StatusCode::OK);
    assert_eq!(h1.get("x-edkvm-route").unwrap(), "FULL_ORACLE");
    assert!(b1["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("")
        .contains("Kubernetes 1.28"));

    // Mutate upstream oracle to fresh v2 knowledge.
    oracle1.set_override_answer(Some(
        "PostgreSQL 17 and modern Kubernetes 1.33 promote native sidecar containers and streaming I/O to full general availability with zero feature gates."
            .to_string(),
    ));

    // Turn 2: Hits LOCAL_DIRECT immediately, triggers async shadow audit -> auto-heals in place!
    let (s2, _, h2) = post_json(
        &app1,
        "/v1/chat/completions",
        json!({
            "model": "opt-test-model-v1",
            "messages": [{"role": "user", "content": query}]
        }),
        &[],
    )
    .await;
    assert_eq!(s2, StatusCode::OK);
    assert_eq!(h2.get("x-edkvm-route").unwrap(), "LOCAL_DIRECT");

    // Wait for background shadow auto-heal refresh to complete.
    let mut healed = false;
    for _ in 0..60 {
        let stats = state1.shared_gateway.admin_stats();
        if stats.shadow_auto_heals_refreshed >= 1 {
            healed = true;
            assert_eq!(stats.shadow_auto_heals_evicted, 0);
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(
        healed,
        "expected shadow audit auto-heal to refresh drifted cache entry in place"
    );

    // Disable sampling for Turn 3 so we can verify zero new upstream calls cleanly.
    let calls_before_t3 = oracle1.call_count();
    let mut cfg_no_sample = cfg.clone();
    cfg_no_sample.shadow_audit_sample_rate = 0.0;
    {
        let mut eng = state1.engine.write().await;
        eng.update_config(edkvm_engine::domain::PartialEdkvmConfig {
            shadow_audit_sample_rate: Some(0.0),
            ..Default::default()
        });
    }

    // Turn 3: Must hit LOCAL_DIRECT with 0 upstream calls AND serve the freshly healed v2 answer!
    let (s3, b3, h3) = post_json(
        &app1,
        "/v1/chat/completions",
        json!({
            "model": "opt-test-model-v1",
            "messages": [{"role": "user", "content": query}]
        }),
        &[],
    )
    .await;
    assert_eq!(s3, StatusCode::OK);
    assert_eq!(h3.get("x-edkvm-route").unwrap(), "LOCAL_DIRECT");
    assert_eq!(oracle1.call_count(), calls_before_t3);
    assert!(
        b3["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("")
            .contains("Kubernetes 1.33"),
        "healed cache entry must serve fresh v2 answer on next hit, got: {}",
        b3["choices"][0]["message"]["content"]
    );

    // Verify Prometheus exposes both hybrid recall & self-healing metrics.
    let (pm_status, prom) = get_text(&app1, "/metrics").await;
    assert_eq!(pm_status, StatusCode::OK);
    assert!(prom.contains("edkvm_shadow_auto_heals_total{action=\"refreshed\"} 1"));
    assert!(prom.contains("edkvm_indexed_sparse_namespaces"));

    // Reboot fresh Gateway #2 from WAL and verify the refreshed v2 answer survived restart!
    state1.shared_gateway.flush_wal().await;
    let oracle2 = Arc::new(ProgrammableMockOracle::new());
    let (state2, _worker2) = AppState::new_with_oracle(cfg_no_sample, oracle2.clone(), true);
    let app2 = build_router(state2);

    let (s4, b4, h4) = post_json(
        &app2,
        "/v1/chat/completions",
        json!({
            "model": "opt-test-model-v1",
            "messages": [{"role": "user", "content": query}]
        }),
        &[],
    )
    .await;
    assert_eq!(s4, StatusCode::OK);
    assert_eq!(h4.get("x-edkvm-route").unwrap(), "LOCAL_DIRECT");
    assert_eq!(oracle2.call_count(), 0);
    assert!(
        b4["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("")
            .contains("Kubernetes 1.33"),
        "refreshed answer must persist durably across WAL restart"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn shadow_audit_auto_heal_evicts_entry_when_refresh_disabled_or_live_response_unsafe() {
    // Sub-case A: shadow_heal_in_place_refresh = false -> surgical eviction on drift.
    let dir_a = make_temp_dir("shadow_evict_disabled");
    let mut cfg_a = base_test_config(dir_a.clone());
    cfg_a.shadow_audit_sample_rate = 1.0;
    cfg_a.shadow_auto_heal_enabled = true;
    cfg_a.shadow_heal_in_place_refresh = false;
    cfg_a.shadow_heal_divergence_threshold = 0.35;

    let oracle_a = Arc::new(ProgrammableMockOracle::new());
    oracle_a.set_override_answer(Some(
        "Legacy HTTP/1.1 keep-alive connections process one request per TCP socket sequentially."
            .to_string(),
    ));
    let (state_a, _worker_a) = AppState::new_with_oracle(cfg_a, oracle_a.clone(), false);
    let app_a = build_router(state_a.clone());

    let query_a = "How does HTTP/3 QUIC multiplexing avoid TCP head-of-line blocking?";
    let (_, _, h1) = post_json(
        &app_a,
        "/v1/chat/completions",
        json!({
            "model": "opt-test-model-v1",
            "messages": [{"role": "user", "content": query_a}]
        }),
        &[],
    )
    .await;
    assert_eq!(h1.get("x-edkvm-route").unwrap(), "FULL_ORACLE");

    oracle_a.set_override_answer(Some(
        "QUIC runs over UDP with independent encrypted streams so packet loss on one stream never stalls sibling streams."
            .to_string(),
    ));
    let (_, _, h2) = post_json(
        &app_a,
        "/v1/chat/completions",
        json!({
            "model": "opt-test-model-v1",
            "messages": [{"role": "user", "content": query_a}]
        }),
        &[],
    )
    .await;
    assert_eq!(h2.get("x-edkvm-route").unwrap(), "LOCAL_DIRECT");

    let mut evicted_a = false;
    for _ in 0..60 {
        let stats = state_a.shared_gateway.admin_stats();
        if stats.shadow_auto_heals_evicted >= 1 {
            evicted_a = true;
            assert_eq!(stats.shadow_auto_heals_refreshed, 0);
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(
        evicted_a,
        "expected surgical eviction when in-place refresh is disabled"
    );

    // Next request must miss to FULL_ORACLE and fetch the updated answer.
    let (_, b3, h3) = post_json(
        &app_a,
        "/v1/chat/completions",
        json!({
            "model": "opt-test-model-v1",
            "messages": [{"role": "user", "content": query_a}]
        }),
        &[],
    )
    .await;
    assert_eq!(h3.get("x-edkvm-route").unwrap(), "FULL_ORACLE");
    assert!(b3["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("")
        .contains("QUIC runs over UDP"));

    let (pm_s, prom_a) = get_text(&app_a, "/metrics").await;
    assert_eq!(pm_s, StatusCode::OK);
    assert!(prom_a.contains("edkvm_shadow_auto_heals_total{action=\"evicted\"} 1"));
    let _ = std::fs::remove_dir_all(&dir_a);

    // Sub-case B: shadow_heal_in_place_refresh = true, but live upstream is truncated (finish_reason = "length").
    // Must refuse to overwrite cache with truncated response and surgically evict the stale entry instead!
    let dir_b = make_temp_dir("shadow_evict_unsafe");
    let mut cfg_b = base_test_config(dir_b.clone());
    cfg_b.shadow_audit_sample_rate = 1.0;
    cfg_b.shadow_auto_heal_enabled = true;
    cfg_b.shadow_heal_in_place_refresh = true;
    cfg_b.shadow_heal_divergence_threshold = 0.35;

    let oracle_b = Arc::new(ProgrammableMockOracle::new());
    oracle_b.set_override_answer(Some(
        "Original complete architectural guide explaining NVMe queue depth tuning for Linux io_uring."
            .to_string(),
    ));
    let (state_b, _worker_b) = AppState::new_with_oracle(cfg_b, oracle_b.clone(), false);
    let app_b = build_router(state_b.clone());

    let query_b = "How should Linux io_uring submission queue polling be tuned for NVMe drives?";
    let (_, _, hb1) = post_json(
        &app_b,
        "/v1/chat/completions",
        json!({
            "model": "opt-test-model-v1",
            "messages": [{"role": "user", "content": query_b}]
        }),
        &[],
    )
    .await;
    assert_eq!(hb1.get("x-edkvm-route").unwrap(), "FULL_ORACLE");

    // Upstream now drifts AND returns a truncated finish_reason="length" response!
    oracle_b.set_override_answer(Some(
        "Unrelated culinary pastry dough temperature chart cut off mid-sentence because token budget"
            .to_string(),
    ));
    oracle_b.set_override_finish_reason(Some("length".to_string()));

    let (_, _, hb2) = post_json(
        &app_b,
        "/v1/chat/completions",
        json!({
            "model": "opt-test-model-v1",
            "messages": [{"role": "user", "content": query_b}]
        }),
        &[],
    )
    .await;
    assert_eq!(hb2.get("x-edkvm-route").unwrap(), "LOCAL_DIRECT");

    let mut evicted_b = false;
    for _ in 0..60 {
        let stats = state_b.shared_gateway.admin_stats();
        if stats.shadow_auto_heals_evicted >= 1 {
            evicted_b = true;
            assert_eq!(
                stats.shadow_auto_heals_refreshed, 0,
                "truncated live response must never be written into cache during auto-heal"
            );
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(
        evicted_b,
        "expected surgical eviction when drifted live response fails write admission"
    );

    // Restore clean upstream answer -> next call misses cleanly and receives clean answer.
    oracle_b.set_override_finish_reason(Some("stop".to_string()));
    oracle_b.set_override_answer(Some(
        "Enable SQPOLL with dedicated CPU affinity and match ring depth to NVMe submission queue depth."
            .to_string(),
    ));
    let (_, bb3, hb3) = post_json(
        &app_b,
        "/v1/chat/completions",
        json!({
            "model": "opt-test-model-v1",
            "messages": [{"role": "user", "content": query_b}]
        }),
        &[],
    )
    .await;
    assert_eq!(hb3.get("x-edkvm-route").unwrap(), "FULL_ORACLE");
    assert!(bb3["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("")
        .contains("Enable SQPOLL"));

    let _ = std::fs::remove_dir_all(&dir_b);
}

#[tokio::test]
async fn zero_embed_exact_precheck_skips_remote_embedding_for_sync_and_stream() {
    use axum::{routing::post, Json, Router};
    use tokio::net::TcpListener;

    let embed_posts = Arc::new(AtomicUsize::new(0));
    let posts_clone = Arc::clone(&embed_posts);
    let mock_embed_app = Router::new().route(
        "/v1/embeddings/hybrid",
        post(move |Json(body): Json<serde_json::Value>| {
            let posts = Arc::clone(&posts_clone);
            async move {
                posts.fetch_add(1, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(20)).await;
                let count = if let Some(arr) = body["input"].as_array() {
                    arr.len()
                } else {
                    1
                };
                let data: Vec<serde_json::Value> = (0..count)
                    .map(|idx| {
                        serde_json::json!({
                            "index": idx,
                            "embedding": [0.8, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                            "sparse": { "id:42": 0.95 },
                            "sparse_tokens": [{ "id": 42, "pos": 0, "weight": 0.95 }]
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
        let _ = axum::serve(listener, mock_embed_app).await;
    });

    let dir = make_temp_dir("zero_embed_exact");
    let mut cfg = base_test_config(dir.clone());
    cfg.embedding_base_url = format!("http://{addr}/v1");
    cfg.embedding_model = "bge-m3".to_string();

    let oracle = Arc::new(ProgrammableMockOracle::new());
    oracle.set_override_answer(Some(
        "Write-Ahead Logging appends sequential redo records to disk before dirty pages are flushed, ensuring ACID durability with minimal random I/O."
            .to_string(),
    ));
    let (state, _worker) = AppState::new_with_oracle(cfg, oracle.clone(), false);
    let app = build_router(state.clone());

    let query = "How does Write-Ahead Logging guarantee database durability?";

    // Turn 1: Cold miss -> calls remote embedder once + upstream oracle once.
    let (s1, b1, h1) = post_json(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "opt-test-model-v1",
            "messages": [{"role": "user", "content": query}]
        }),
        &[],
    )
    .await;
    assert_eq!(s1, StatusCode::OK);
    assert_eq!(h1.get("x-edkvm-route").unwrap(), "FULL_ORACLE");
    assert!(b1["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("")
        .contains("Write-Ahead Logging"));
    assert_eq!(embed_posts.load(Ordering::SeqCst), 1);
    assert_eq!(oracle.call_count(), 1);

    // Turn 2: Sync exact repeat -> Stage-0 Zero-Embed O(1) hit, 0 extra embedder HTTP calls, embed_ms == 0.00!
    let (s2, b2, h2) = post_json(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "opt-test-model-v1",
            "messages": [{"role": "user", "content": query}]
        }),
        &[],
    )
    .await;
    assert_eq!(s2, StatusCode::OK);
    assert_eq!(h2.get("x-edkvm-route").unwrap(), "LOCAL_DIRECT");
    assert_eq!(
        h2.get("x-edkvm-embed-ms")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("999"),
        "0.00"
    );
    assert!(b2["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("")
        .contains("Write-Ahead Logging"));
    assert_eq!(
        embed_posts.load(Ordering::SeqCst),
        1,
        "exact repeat must bypass remote embedding completely"
    );
    assert_eq!(oracle.call_count(), 1);

    // Turn 3: Streaming exact repeat -> ALSO hits Stage-0 Zero-Embed O(1) with 0 extra embedder HTTP calls!
    let stream_req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "model": "opt-test-model-v1",
                "stream": true,
                "messages": [{"role": "user", "content": query}]
            })
            .to_string(),
        ))
        .unwrap();
    let stream_resp = app.clone().oneshot(stream_req).await.unwrap();
    assert_eq!(stream_resp.status(), StatusCode::OK);
    assert_eq!(
        stream_resp.headers().get("x-edkvm-route").unwrap(),
        "LOCAL_DIRECT"
    );
    assert_eq!(
        stream_resp
            .headers()
            .get("x-edkvm-embed-ms")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("999"),
        "0.00"
    );
    let stream_bytes = axum::body::to_bytes(stream_resp.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let sse_body = String::from_utf8(stream_bytes.to_vec()).unwrap();
    assert!(sse_body.contains("data: [DONE]"));
    let mut reconstructed = String::new();
    for line in sse_body.lines() {
        if let Some(payload) = line.strip_prefix("data: ") {
            if payload.trim() == "[DONE]" {
                continue;
            }
            if let Ok(chunk) = serde_json::from_str::<serde_json::Value>(payload) {
                if let Some(delta) = chunk["choices"][0]["delta"]["content"].as_str() {
                    reconstructed.push_str(delta);
                }
            }
        }
    }
    assert!(
        reconstructed.contains("Write-Ahead Logging"),
        "expected reconstructed SSE stream to contain cached answer, got: {reconstructed}"
    );
    assert_eq!(
        embed_posts.load(Ordering::SeqCst),
        1,
        "streaming exact repeat must also bypass remote embedding completely"
    );
    assert_eq!(oracle.call_count(), 1);

    let stats = state.shared_gateway.admin_stats();
    assert_eq!(stats.zero_embed_exact_hits, 2);
    assert_eq!(stats.embedder.remote_calls_total, 1);

    let (pm_status, prom) = get_text(&app, "/metrics").await;
    assert_eq!(pm_status, StatusCode::OK);
    assert!(prom.contains("edkvm_zero_embed_exact_hits_total 2"));
    assert!(prom.contains("edkvm_embedder_remote_calls_total 1"));
    assert!(prom.contains("edkvm_embedder_cache_hits_total"));
    assert!(prom.contains("edkvm_embedder_singleflight_coalesced_total"));
    assert!(prom.contains("edkvm_reranker_cache_hits_total"));

    let _ = std::fs::remove_dir_all(&dir);
}
