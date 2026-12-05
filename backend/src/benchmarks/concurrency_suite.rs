//! v5 Concurrency Lock-Decoupling Verification Suite.
//!
//! Quantitatively compares the legacy global `Mutex<EdkvmEngine>` (lock held across `.await`)
//! against the v5 3-Phase Lock-Decoupled `RwLock<EdkvmEngine>` architecture across 3 pillars:
//!   1. Zero Head-of-Line Blocking: Path-A fast hits & `/metrics` reads during an Oracle storm.
//!   2. Parallel Slow-Path Throughput Scaling: 12 concurrent slow Oracle calls in parallel.
//!   3. Multi-Tenant Mixed Read/Write Stress: 40 concurrent requests with zero cross-tenant
//!      leakage and microsecond lock-hold telemetry.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tokio::sync::{Mutex, RwLock};

use crate::adapters::{AtomicJsonCheckpointStore, CompositeOracleAdapter, ReqwestSlmRenderer};
use crate::domain::{current_epoch_ms, round_n, EdkvmConfig, EdkvmResult, RouteTier};
use crate::pipeline::{process_query_decoupled, EdkvmEngine, ProcessQueryOptions, RequestScope};
use crate::ports::{OraclePort, OracleResult, OracleRuntimeConfig, UpstreamChatContext};

/// Realistic simulated-latency Oracle adapter wrapping `CompositeOracleAdapter`.
pub struct DelayedOracleAdapter {
    inner: CompositeOracleAdapter,
    delay: Duration,
}

impl DelayedOracleAdapter {
    pub fn new(stalk_dim: usize, delay_ms: u64) -> Self {
        Self {
            inner: CompositeOracleAdapter::new(stalk_dim),
            delay: Duration::from_millis(delay_ms),
        }
    }
}

#[async_trait]
impl OraclePort for DelayedOracleAdapter {
    async fn call(
        &self,
        query_text: &str,
        config: &OracleRuntimeConfig,
        reference_qa: &BTreeMap<String, String>,
    ) -> EdkvmResult<OracleResult> {
        tokio::time::sleep(self.delay).await;
        self.inner.call(query_text, config, reference_qa).await
    }

    async fn call_with_context(
        &self,
        query_text: &str,
        context: Option<&UpstreamChatContext>,
        config: &OracleRuntimeConfig,
        reference_qa: &BTreeMap<String, String>,
    ) -> EdkvmResult<OracleResult> {
        tokio::time::sleep(self.delay).await;
        self.inner
            .call_with_context(query_text, context, config, reference_qa)
            .await
    }

    fn evaluate_mock(
        &self,
        query_text: &str,
        reference_qa: &BTreeMap<String, String>,
    ) -> OracleResult {
        self.inner.evaluate_mock(query_text, reference_qa)
    }
}

/// Request execution interval used to visualize Legacy queuing vs v5 parallel concurrency.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConcurrencyTimelineSpan {
    pub id: String,
    pub kind: String,
    pub start_ms: f64,
    pub end_ms: f64,
    pub latency_ms: f64,
}

/// Pillar 1: Zero Head-of-Line Blocking under an active slow Oracle storm.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HeadOfLineReport {
    pub simulated_oracle_delay_ms: u64,
    pub concurrent_slow_calls: usize,
    pub concurrent_fast_path_a: usize,
    pub concurrent_metrics_reads: usize,
    pub legacy_path_a_p50_ms: f64,
    pub legacy_path_a_p95_ms: f64,
    pub legacy_path_a_max_ms: f64,
    pub decoupled_path_a_p50_ms: f64,
    pub decoupled_path_a_p95_ms: f64,
    pub decoupled_path_a_max_ms: f64,
    pub path_a_p95_reduction_pct: f64,
    pub path_a_p95_speedup: f64,
    pub legacy_metrics_p95_ms: f64,
    pub decoupled_metrics_p95_ms: f64,
    pub metrics_p95_speedup: f64,
    pub legacy_timeline: Vec<ConcurrencyTimelineSpan>,
    pub decoupled_timeline: Vec<ConcurrencyTimelineSpan>,
    pub passed: bool,
}

/// Pillar 2: Parallel Slow-Path Throughput Scaling.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ParallelThroughputReport {
    pub concurrent_slow_requests: usize,
    pub simulated_oracle_delay_ms: u64,
    pub legacy_wall_ms: f64,
    pub decoupled_wall_ms: f64,
    pub legacy_rps: f64,
    pub decoupled_rps: f64,
    pub throughput_speedup: f64,
    pub peak_concurrent_in_flight: usize,
    pub passed: bool,
}

/// Pillar 3: Multi-Tenant Mixed Read/Write Stress & Lock-Hold Micro-Telemetry.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MixedConcurrencyStressReport {
    pub total_requests: usize,
    pub tenant_count: usize,
    pub correct_responses: usize,
    pub cross_tenant_leaks: usize,
    pub avg_lock_wait_us: f64,
    pub avg_lock_hold_us: f64,
    pub max_lock_hold_us: f64,
    pub rw_read_acquisitions: u64,
    pub rw_write_acquisitions: u64,
    pub io_time_unlocked_ms: f64,
    pub io_unlocked_ratio_pct: f64,
    pub passed: bool,
}

/// Complete v5 Concurrency Lock-Decoupling verification report.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConcurrencyBenchmarkReport {
    pub run_id: String,
    pub timestamp: u64,
    pub duration_ms: f64,
    pub total_pillars: usize,
    pub passed_pillars: usize,
    pub all_passed: bool,
    pub hol_blocking: HeadOfLineReport,
    pub parallel_throughput: ParallelThroughputReport,
    pub mixed_stress: MixedConcurrencyStressReport,
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (((sorted.len() - 1) as f64) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn build_seeded_engine(delay_ms: u64, tag: &str) -> EdkvmEngine {
    let temp_dir = std::env::temp_dir().join(format!(
        "edkvm_conc_{tag}_{}_{}",
        std::process::id(),
        current_epoch_ms()
    ));
    let cfg = EdkvmConfig {
        data_dir: temp_dir.to_string_lossy().into_owned(),
        audit_prob: 0.0,
        enable_wal: false,
        strict_tenant_isolation: true,
        ..EdkvmConfig::default()
    };
    let oracle: Arc<dyn OraclePort> = Arc::new(DelayedOracleAdapter::new(cfg.stalk_dim, delay_ms));
    let slm = Arc::new(ReqwestSlmRenderer::new());
    let store = Arc::new(AtomicJsonCheckpointStore);
    let mut engine = EdkvmEngine::new(cfg, oracle, slm, store, false);

    // Warm up CRC calibration & a known verified QA entry so Path-A hits locally.
    let pairs = [
        (
            "tenant:alpha",
            "生产集群主从延迟超过 500ms 时应该如何处置？",
            "[ALPHA-POLICY] 自动将只读流量切换至本地缓存并触发 P1 告警。",
        ),
        (
            "tenant:beta",
            "核心订单库主从延迟超过 500ms 时应该如何处置？",
            "[BETA-POLICY] 暂停非核心报表查询并扩容只读副本节点。",
        ),
        (
            "tenant:gamma",
            "风控服务主从延迟超过 500ms 时应该如何处置？",
            "[GAMMA-POLICY] 切换至强一致主库读取并启用令牌桶限流。",
        ),
        (
            "tenant:delta",
            "账务系统主从延迟超过 500ms 时应该如何处置？",
            "[DELTA-POLICY] 冻结异步对账任务并通知值班 DBA 介入。",
        ),
    ];
    for (tenant, q, a) in &pairs {
        engine.ingest_verified_qa_pair_in_scope(
            q,
            a,
            2,
            Some(0.0),
            &RequestScope::from_metadata(Some(tenant), None, None),
        );
    }
    // Feed enough clean CRC calibration samples to unlock cold start cleanly.
    for _ in 0..32 {
        engine.crc.online_update(0.05, 0.0, None);
    }
    engine
}

async fn run_hol_blocking_pillar(delay_ms: u64) -> EdkvmResult<HeadOfLineReport> {
    const SLOW_COUNT: usize = 4;
    const FAST_COUNT: usize = 20;
    const METRICS_COUNT: usize = 12;

    let fast_query = "生产集群主从延迟超过 500ms 时应该如何处置？";
    let fast_scope = RequestScope::from_metadata(Some("tenant:alpha"), None, None);
    let slow_query = "请问现在几点？并查询今天实时市场行情";
    let slow_scope = RequestScope::from_metadata(Some("tenant:alpha"), None, None);

    // -------------------------------------------------------------------------
    // A. Legacy Global Mutex Baseline (exclusive lock held across `.await`)
    // -------------------------------------------------------------------------
    let legacy_engine = Arc::new(Mutex::new(build_seeded_engine(delay_ms, "hol_legacy")));
    let legacy_t0 = Instant::now();
    let mut legacy_handles = Vec::new();

    for i in 0..SLOW_COUNT {
        let eng = Arc::clone(&legacy_engine);
        let sc = slow_scope.clone();
        legacy_handles.push(tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis((i as u64) * 2)).await;
            let start_ms = legacy_t0.elapsed().as_secs_f64() * 1000.0;
            let req_t0 = Instant::now();
            let mut guard = eng.lock().await;
            let _ = guard
                .process_query(
                    slow_query,
                    ProcessQueryOptions {
                        sync_background: false,
                        scope: sc,
                        ..Default::default()
                    },
                )
                .await;
            let lat_ms = req_t0.elapsed().as_secs_f64() * 1000.0;
            let end_ms = legacy_t0.elapsed().as_secs_f64() * 1000.0;
            ("slow", i, start_ms, end_ms, lat_ms)
        }));
    }

    for i in 0..FAST_COUNT {
        let eng = Arc::clone(&legacy_engine);
        let sc = fast_scope.clone();
        legacy_handles.push(tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(12 + (i as u64) * 2)).await;
            let start_ms = legacy_t0.elapsed().as_secs_f64() * 1000.0;
            let req_t0 = Instant::now();
            let mut guard = eng.lock().await;
            let _ = guard
                .process_query(
                    fast_query,
                    ProcessQueryOptions {
                        sync_background: false,
                        scope: sc,
                        ..Default::default()
                    },
                )
                .await;
            let lat_ms = req_t0.elapsed().as_secs_f64() * 1000.0;
            let end_ms = legacy_t0.elapsed().as_secs_f64() * 1000.0;
            ("fast", i, start_ms, end_ms, lat_ms)
        }));
    }

    for i in 0..METRICS_COUNT {
        let eng = Arc::clone(&legacy_engine);
        legacy_handles.push(tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(15 + (i as u64) * 3)).await;
            let start_ms = legacy_t0.elapsed().as_secs_f64() * 1000.0;
            let req_t0 = Instant::now();
            let guard = eng.lock().await;
            let _ = guard.metrics();
            let lat_ms = req_t0.elapsed().as_secs_f64() * 1000.0;
            let end_ms = legacy_t0.elapsed().as_secs_f64() * 1000.0;
            ("metrics", i, start_ms, end_ms, lat_ms)
        }));
    }

    let mut legacy_fast_lats = Vec::new();
    let mut legacy_metrics_lats = Vec::new();
    let mut legacy_timeline = Vec::new();
    for h in legacy_handles {
        let (kind, idx, start_ms, end_ms, lat_ms) = h.await.expect("legacy task join");
        match kind {
            "fast" => {
                legacy_fast_lats.push(lat_ms);
                if idx < 6 {
                    legacy_timeline.push(ConcurrencyTimelineSpan {
                        id: format!("Fast-A#{idx}"),
                        kind: "fast".into(),
                        start_ms: round_n(start_ms, 2),
                        end_ms: round_n(end_ms, 2),
                        latency_ms: round_n(lat_ms, 2),
                    });
                }
            }
            "metrics" => legacy_metrics_lats.push(lat_ms),
            "slow" => {
                legacy_timeline.push(ConcurrencyTimelineSpan {
                    id: format!("Slow-C#{idx}"),
                    kind: "slow".into(),
                    start_ms: round_n(start_ms, 2),
                    end_ms: round_n(end_ms, 2),
                    latency_ms: round_n(lat_ms, 2),
                });
            }
            _ => {}
        }
    }

    // -------------------------------------------------------------------------
    // B. v5 Decoupled 3-Phase RwLock (zero lock held across `.await`)
    // -------------------------------------------------------------------------
    let decoupled_engine = Arc::new(RwLock::new(build_seeded_engine(delay_ms, "hol_v5")));
    let dec_t0 = Instant::now();
    let mut dec_handles = Vec::new();

    for i in 0..SLOW_COUNT {
        let eng = Arc::clone(&decoupled_engine);
        let sc = slow_scope.clone();
        dec_handles.push(tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis((i as u64) * 2)).await;
            let start_ms = dec_t0.elapsed().as_secs_f64() * 1000.0;
            let req_t0 = Instant::now();
            let _ = process_query_decoupled(
                &eng,
                slow_query,
                ProcessQueryOptions {
                    sync_background: false,
                    scope: sc,
                    ..Default::default()
                },
            )
            .await;
            let lat_ms = req_t0.elapsed().as_secs_f64() * 1000.0;
            let end_ms = dec_t0.elapsed().as_secs_f64() * 1000.0;
            ("slow", i, start_ms, end_ms, lat_ms)
        }));
    }

    for i in 0..FAST_COUNT {
        let eng = Arc::clone(&decoupled_engine);
        let sc = fast_scope.clone();
        dec_handles.push(tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(12 + (i as u64) * 2)).await;
            let start_ms = dec_t0.elapsed().as_secs_f64() * 1000.0;
            let req_t0 = Instant::now();
            let _ = process_query_decoupled(
                &eng,
                fast_query,
                ProcessQueryOptions {
                    sync_background: false,
                    scope: sc,
                    ..Default::default()
                },
            )
            .await;
            let lat_ms = req_t0.elapsed().as_secs_f64() * 1000.0;
            let end_ms = dec_t0.elapsed().as_secs_f64() * 1000.0;
            ("fast", i, start_ms, end_ms, lat_ms)
        }));
    }

    for i in 0..METRICS_COUNT {
        let eng = Arc::clone(&decoupled_engine);
        dec_handles.push(tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(15 + (i as u64) * 3)).await;
            let start_ms = dec_t0.elapsed().as_secs_f64() * 1000.0;
            let req_t0 = Instant::now();
            let guard = eng.read().await;
            let _ = guard.metrics();
            let lat_ms = req_t0.elapsed().as_secs_f64() * 1000.0;
            let end_ms = dec_t0.elapsed().as_secs_f64() * 1000.0;
            ("metrics", i, start_ms, end_ms, lat_ms)
        }));
    }

    let mut dec_fast_lats = Vec::new();
    let mut dec_metrics_lats = Vec::new();
    let mut dec_timeline = Vec::new();
    for h in dec_handles {
        let (kind, idx, start_ms, end_ms, lat_ms) = h.await.expect("decoupled task join");
        match kind {
            "fast" => {
                dec_fast_lats.push(lat_ms);
                if idx < 6 {
                    dec_timeline.push(ConcurrencyTimelineSpan {
                        id: format!("Fast-A#{idx}"),
                        kind: "fast".into(),
                        start_ms: round_n(start_ms, 2),
                        end_ms: round_n(end_ms, 2),
                        latency_ms: round_n(lat_ms, 2),
                    });
                }
            }
            "metrics" => dec_metrics_lats.push(lat_ms),
            "slow" => {
                dec_timeline.push(ConcurrencyTimelineSpan {
                    id: format!("Slow-C#{idx}"),
                    kind: "slow".into(),
                    start_ms: round_n(start_ms, 2),
                    end_ms: round_n(end_ms, 2),
                    latency_ms: round_n(lat_ms, 2),
                });
            }
            _ => {}
        }
    }

    legacy_fast_lats.sort_by(|a, b| a.total_cmp(b));
    dec_fast_lats.sort_by(|a, b| a.total_cmp(b));
    legacy_metrics_lats.sort_by(|a, b| a.total_cmp(b));
    dec_metrics_lats.sort_by(|a, b| a.total_cmp(b));

    legacy_timeline.sort_by(|a, b| a.id.cmp(&b.id));
    dec_timeline.sort_by(|a, b| a.id.cmp(&b.id));

    let legacy_p50 = percentile(&legacy_fast_lats, 0.50);
    let legacy_p95 = percentile(&legacy_fast_lats, 0.95);
    let legacy_max = legacy_fast_lats.last().copied().unwrap_or(0.0);

    let dec_p50 = percentile(&dec_fast_lats, 0.50);
    let dec_p95 = percentile(&dec_fast_lats, 0.95);
    let dec_max = dec_fast_lats.last().copied().unwrap_or(0.0);

    let reduction_pct = if legacy_p95 > 1e-6 {
        ((legacy_p95 - dec_p95) / legacy_p95 * 100.0).clamp(0.0, 100.0)
    } else {
        0.0
    };
    let fast_speedup = legacy_p95 / dec_p95.max(0.05);

    let leg_met_p95 = percentile(&legacy_metrics_lats, 0.95);
    let dec_met_p95 = percentile(&dec_metrics_lats, 0.95);
    let met_speedup = leg_met_p95 / dec_met_p95.max(0.01);

    let passed = dec_p95 < 25.0 && reduction_pct >= 80.0 && dec_met_p95 < 10.0;

    Ok(HeadOfLineReport {
        simulated_oracle_delay_ms: delay_ms,
        concurrent_slow_calls: SLOW_COUNT,
        concurrent_fast_path_a: FAST_COUNT,
        concurrent_metrics_reads: METRICS_COUNT,
        legacy_path_a_p50_ms: round_n(legacy_p50, 2),
        legacy_path_a_p95_ms: round_n(legacy_p95, 2),
        legacy_path_a_max_ms: round_n(legacy_max, 2),
        decoupled_path_a_p50_ms: round_n(dec_p50, 2),
        decoupled_path_a_p95_ms: round_n(dec_p95, 2),
        decoupled_path_a_max_ms: round_n(dec_max, 2),
        path_a_p95_reduction_pct: round_n(reduction_pct, 2),
        path_a_p95_speedup: round_n(fast_speedup, 2),
        legacy_metrics_p95_ms: round_n(leg_met_p95, 2),
        decoupled_metrics_p95_ms: round_n(dec_met_p95, 2),
        metrics_p95_speedup: round_n(met_speedup, 2),
        legacy_timeline,
        decoupled_timeline: dec_timeline,
        passed,
    })
}

async fn run_parallel_throughput_pillar(delay_ms: u64) -> EdkvmResult<ParallelThroughputReport> {
    const SLOW_N: usize = 12;
    let slow_query = "请问现在几点？并查询今日实时汇率";

    // A. Legacy Mutex (serialized across `.await`)
    let legacy_engine = Arc::new(Mutex::new(build_seeded_engine(delay_ms, "tp_legacy")));
    let t_leg = Instant::now();
    let mut leg_handles = Vec::with_capacity(SLOW_N);
    for idx in 0..SLOW_N {
        let eng = Arc::clone(&legacy_engine);
        leg_handles.push(tokio::spawn(async move {
            let mut guard = eng.lock().await;
            let _ = guard
                .process_query(
                    slow_query,
                    ProcessQueryOptions {
                        sync_background: false,
                        scope: RequestScope::from_metadata(
                            Some(&format!("tenant:t{idx}")),
                            None,
                            None,
                        ),
                        ..Default::default()
                    },
                )
                .await;
        }));
    }
    for h in leg_handles {
        h.await.expect("legacy throughput task join");
    }
    let legacy_wall_ms = t_leg.elapsed().as_secs_f64() * 1000.0;

    // B. v5 Decoupled RwLock (all 12 I/O calls execute simultaneously)
    let dec_engine = Arc::new(RwLock::new(build_seeded_engine(delay_ms, "tp_v5")));
    let t_dec = Instant::now();
    let mut dec_handles = Vec::with_capacity(SLOW_N);
    for idx in 0..SLOW_N {
        let eng = Arc::clone(&dec_engine);
        dec_handles.push(tokio::spawn(async move {
            let _ = process_query_decoupled(
                &eng,
                slow_query,
                ProcessQueryOptions {
                    sync_background: false,
                    scope: RequestScope::from_metadata(Some(&format!("tenant:t{idx}")), None, None),
                    ..Default::default()
                },
            )
            .await;
        }));
    }
    for h in dec_handles {
        h.await.expect("decoupled throughput task join");
    }
    let decoupled_wall_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let peak_in_flight = dec_engine.read().await.metrics().peak_concurrent_in_flight;

    let legacy_rps = (SLOW_N as f64) / (legacy_wall_ms / 1000.0).max(1e-6);
    let decoupled_rps = (SLOW_N as f64) / (decoupled_wall_ms / 1000.0).max(1e-6);
    let speedup = legacy_wall_ms / decoupled_wall_ms.max(1.0);
    let passed = speedup >= 4.0 && peak_in_flight >= 8;

    Ok(ParallelThroughputReport {
        concurrent_slow_requests: SLOW_N,
        simulated_oracle_delay_ms: delay_ms,
        legacy_wall_ms: round_n(legacy_wall_ms, 2),
        decoupled_wall_ms: round_n(decoupled_wall_ms, 2),
        legacy_rps: round_n(legacy_rps, 2),
        decoupled_rps: round_n(decoupled_rps, 2),
        throughput_speedup: round_n(speedup, 2),
        peak_concurrent_in_flight: peak_in_flight,
        passed,
    })
}

async fn run_mixed_stress_pillar(delay_ms: u64) -> EdkvmResult<MixedConcurrencyStressReport> {
    let engine = Arc::new(RwLock::new(build_seeded_engine(delay_ms, "mixed_v5")));

    let tenant_cases = [
        (
            "tenant:alpha",
            "生产集群主从延迟超过 500ms 时应该如何处置？",
            "[ALPHA-POLICY]",
        ),
        (
            "tenant:beta",
            "核心订单库主从延迟超过 500ms 时应该如何处置？",
            "[BETA-POLICY]",
        ),
        (
            "tenant:gamma",
            "风控服务主从延迟超过 500ms 时应该如何处置？",
            "[GAMMA-POLICY]",
        ),
        (
            "tenant:delta",
            "账务系统主从延迟超过 500ms 时应该如何处置？",
            "[DELTA-POLICY]",
        ),
    ];

    let mut handles = Vec::new();
    // 24 concurrent multi-tenant Path-A queries (6 per tenant)
    for round in 0..6 {
        for &(tenant, query, expected_tag) in &tenant_cases {
            let eng = Arc::clone(&engine);
            handles.push(tokio::spawn(async move {
                let (trace, _) = process_query_decoupled(
                    &eng,
                    query,
                    ProcessQueryOptions {
                        sync_background: false,
                        scope: RequestScope::from_metadata(Some(tenant), None, None),
                        ..Default::default()
                    },
                )
                .await
                .expect("mixed Path-A query");
                let hit_ok = trace.route == RouteTier::LocalDirect
                    && trace.response_text.contains(expected_tag);
                let leaked = [
                    "[ALPHA-POLICY]",
                    "[BETA-POLICY]",
                    "[GAMMA-POLICY]",
                    "[DELTA-POLICY]",
                ]
                .iter()
                .any(|&other| other != expected_tag && trace.response_text.contains(other));
                let _ = round;
                (hit_ok, leaked)
            }));
        }
    }

    // 8 concurrent slow Oracle / Bypass calls across tenants
    for idx in 0..8 {
        let eng = Arc::clone(&engine);
        let tenant = tenant_cases[idx % tenant_cases.len()].0;
        handles.push(tokio::spawn(async move {
            let (trace, _) = process_query_decoupled(
                &eng,
                "请问今天天气与实时股价如何？",
                ProcessQueryOptions {
                    sync_background: false,
                    scope: RequestScope::from_metadata(Some(tenant), None, None),
                    ..Default::default()
                },
            )
            .await
            .expect("mixed slow query");
            let ok = trace.route == RouteTier::FullOracle && trace.writeback_skipped;
            (ok, false)
        }));
    }

    // 8 concurrent read-only metrics probes
    for _ in 0..8 {
        let eng = Arc::clone(&engine);
        handles.push(tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(15)).await;
            let m = eng.read().await.metrics();
            (m.active_namespaces >= 4, false)
        }));
    }

    let total_requests = handles.len();
    let mut correct_responses = 0_usize;
    let mut cross_tenant_leaks = 0_usize;
    for h in handles {
        let (ok, leaked) = h.await.expect("mixed stress task join");
        if ok {
            correct_responses += 1;
        }
        if leaked {
            cross_tenant_leaks += 1;
        }
    }

    let metrics = engine.read().await.metrics();
    let total_lock_acqs = (metrics.rw_read_acquisitions + metrics.rw_write_acquisitions) as f64;
    let total_lock_hold_ms = (metrics.avg_lock_hold_us * total_lock_acqs) / 1000.0;
    let denom = metrics.io_time_unlocked_ms + total_lock_hold_ms;
    let io_unlocked_ratio_pct = if denom > 1e-6 {
        (metrics.io_time_unlocked_ms / denom * 100.0).clamp(0.0, 100.0)
    } else {
        100.0
    };

    let min_unlocked_ratio = if cfg!(debug_assertions) { 65.0 } else { 90.0 };
    let passed = cross_tenant_leaks == 0
        && correct_responses == total_requests
        && io_unlocked_ratio_pct >= min_unlocked_ratio
        && metrics.avg_lock_wait_us < 15_000.0;

    Ok(MixedConcurrencyStressReport {
        total_requests,
        tenant_count: tenant_cases.len(),
        correct_responses,
        cross_tenant_leaks,
        avg_lock_wait_us: metrics.avg_lock_wait_us,
        avg_lock_hold_us: metrics.avg_lock_hold_us,
        max_lock_hold_us: metrics.max_lock_hold_us,
        rw_read_acquisitions: metrics.rw_read_acquisitions,
        rw_write_acquisitions: metrics.rw_write_acquisitions,
        io_time_unlocked_ms: metrics.io_time_unlocked_ms,
        io_unlocked_ratio_pct: round_n(io_unlocked_ratio_pct, 2),
        passed,
    })
}

/// Execute the full 3-pillar v5 Concurrency Lock-Decoupling verification benchmark.
pub async fn run_concurrency_benchmark() -> EdkvmResult<ConcurrencyBenchmarkReport> {
    let t0 = Instant::now();
    let delay_ms = 80;

    let hol_blocking = run_hol_blocking_pillar(delay_ms).await?;
    let parallel_throughput = run_parallel_throughput_pillar(delay_ms).await?;
    let mixed_stress = run_mixed_stress_pillar(delay_ms).await?;

    let passed_pillars = usize::from(hol_blocking.passed)
        + usize::from(parallel_throughput.passed)
        + usize::from(mixed_stress.passed);
    let total_pillars = 3;
    let ts = current_epoch_ms();

    Ok(ConcurrencyBenchmarkReport {
        run_id: format!("v5_conc_{ts}"),
        timestamp: ts,
        duration_ms: round_n(t0.elapsed().as_secs_f64() * 1000.0, 2),
        total_pillars,
        passed_pillars,
        all_passed: passed_pillars == total_pillars,
        hol_blocking,
        parallel_throughput,
        mixed_stress,
    })
}
