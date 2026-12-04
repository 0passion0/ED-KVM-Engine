//! v4 Scale & Long-Horizon Memory Benchmark Suite.
//!
//! Quantitatively verifies Optimization #4 and Optimization #5 head-to-head:
//!   1. Per-Tenant Low-Rank LoRA Adapters vs. Shared Fast-Weight Baseline (0.000000 drift)
//!   2. HOPE Multi-Timescale Consolidation + Orthogonal Gradient Projection (OGP) vs. Plain TTT
//!   3. Circular Torus LSH + Multi-Layer HNSW vs. O(N) Linear Scan at N = 2,000
//!   4. Append-Only WAL Incremental Log vs. Full JSON Rewrite + Crash Recovery & Compaction

use std::fs::OpenOptions;
use std::io::Write;
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::adapters::{AtomicJsonCheckpointStore, CompositeOracleAdapter, ReqwestSlmRenderer};
use crate::core::fhrr::{FhrrEncoder, Mulberry32};
use crate::core::torus_index::TorusLshHnswIndex;
use crate::core::ttt_memory::{SurpriseTttMemory, TttUpdateOptions, TENANT_LORA_RANK};
use crate::domain::{current_epoch_ms, round_n, Clause, EdkvmConfig, EdkvmResult};
use crate::pipeline::{EdkvmEngine, WAL_FILENAME};
use crate::ports::CheckpointStore;

/// Per-tenant isolation test record.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TenantIsolationRow {
    pub tenant_id: String,
    pub shared_mse_before: f64,
    pub shared_mse_after_adversary: f64,
    pub lora_mse_before: f64,
    pub lora_mse_after_adversary: f64,
    pub lora_max_drift: f64,
}

/// Pillar 1: Multi-tenant fast-weight isolation comparison.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TenantLoraIsolationReport {
    pub lora_rank: usize,
    pub adversary_updates: usize,
    pub shared_max_drift: f64,
    pub shared_mse_before: f64,
    pub shared_mse_after: f64,
    pub lora_max_drift: f64,
    pub lora_mse_before: f64,
    pub lora_mse_after: f64,
    pub adapter_param_ratio_pct: f64,
    pub tenants: Vec<TenantIsolationRow>,
    pub passed: bool,
}

/// Single step on the long-horizon continual learning forgetting curve.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OgpTrajectoryPoint {
    pub task_step: usize,
    pub plain_task0_mse: f64,
    pub ogp_task0_mse: f64,
    pub plain_task0_cos: f64,
    pub ogp_task0_cos: f64,
    pub new_task_mse: f64,
}

/// Pillar 2: HOPE slow consolidation + OGP anti-forgetting report.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OgpAntiForgettingReport {
    pub interfering_tasks: usize,
    pub task0_initial_mse: f64,
    pub plain_final_mse: f64,
    pub ogp_final_mse: f64,
    pub plain_final_cos: f64,
    pub ogp_final_cos: f64,
    pub forgetting_reduction_pct: f64,
    pub ogp_protected_basis_count: usize,
    pub avg_ogp_projected_ratio: f64,
    pub curve: Vec<OgpTrajectoryPoint>,
    pub passed: bool,
}

/// Sub-linear scaling point comparing O(N) scan vs Circular Torus LSH + HNSW at dataset size `n`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct IndexScalePoint {
    pub n: usize,
    pub linear_latency_us: f64,
    pub hnsw_latency_us: f64,
    pub linear_visited: f64,
    pub hnsw_visited: f64,
    pub recall_pct: f64,
}

/// Pillar 3: Circular Torus LSH + HNSW retrieval benchmark at scale.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TorusIndexScaleReport {
    pub indexed_entries: usize,
    pub torus_dim: usize,
    pub query_count: usize,
    pub linear_avg_latency_us: f64,
    pub hnsw_avg_latency_us: f64,
    pub speedup_ratio: f64,
    pub linear_avg_visited: f64,
    pub hnsw_avg_visited: f64,
    pub visit_reduction_pct: f64,
    pub top1_recall_pct: f64,
    pub partitioned_avg_visited: f64,
    pub partitioned_speedup_ratio: f64,
    pub scale_curve: Vec<IndexScalePoint>,
    pub passed: bool,
}

/// Pillar 4: WAL incremental append vs. full JSON rewrite + crash recovery report.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WalDurabilityReport {
    pub mutation_count: usize,
    pub full_json_total_kb: f64,
    pub wal_total_kb: f64,
    pub write_amplification_reduction_pct: f64,
    pub full_json_avg_write_ms: f64,
    pub wal_avg_append_ms: f64,
    pub write_latency_speedup: f64,
    pub expected_recovered_entries: usize,
    pub actual_recovered_entries: usize,
    pub replayed_wal_records: usize,
    pub corrupted_tail_lines_skipped: usize,
    pub wal_bytes_after_compaction: u64,
    pub lossless_recovery: bool,
    pub passed: bool,
}

/// Complete v4 Scale, Isolation & Anti-Forgetting Verification Report.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScaleMemoryV4Report {
    pub run_id: String,
    pub timestamp: u64,
    pub duration_ms: f64,
    pub total_pillars: usize,
    pub passed_pillars: usize,
    pub all_passed: bool,
    pub tenant_lora: TenantLoraIsolationReport,
    pub hope_ogp: OgpAntiForgettingReport,
    pub torus_index: TorusIndexScaleReport,
    pub wal_durability: WalDurabilityReport,
}

fn vec_mse(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len()).max(1);
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
        .sum::<f64>()
        / n as f64
}

fn vec_cos(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for i in 0..n {
        let av = f64::from(a[i]);
        let bv = f64::from(b[i]);
        dot += av * bv;
        na += av * av;
        nb += bv * bv;
    }
    let d = na.sqrt() * nb.sqrt();
    if d < 1e-9 {
        0.0
    } else {
        dot / d
    }
}

fn run_pillar1_tenant_lora() -> TenantLoraIsolationReport {
    let mut enc = FhrrEncoder::new(128, 41);
    let key_dim = 256;
    let val_dim = 24;
    let hidden_dim = 64;
    let mut mem_shared = SurpriseTttMemory::new(key_dim, val_dim, hidden_dim, 505);
    let mut mem_lora = SurpriseTttMemory::new(key_dim, val_dim, hidden_dim, 505);

    let tenant_ids = ["tenant:acme", "tenant:beta", "tenant:gamma"];
    let mut tenant_keys = Vec::new();
    let mut tenant_targets = Vec::new();

    for (idx, tid) in tenant_ids.iter().enumerate() {
        let k = enc
            .encode_clauses(&[
                Clause {
                    role: "action".into(),
                    value: "approve_policy".into(),
                    polarity: 0,
                    weight: 1.0,
                    numeric_value: None,
                    comparator: None,
                },
                Clause {
                    role: "entity".into(),
                    value: format!("quota_tier_{idx}"),
                    polarity: 0,
                    weight: 1.0,
                    numeric_value: None,
                    comparator: None,
                },
            ])
            .key;
        let v: Vec<f32> = (0..val_dim)
            .map(|j| (((idx as f64 + 1.0) * (j as f64 * 0.35 + 0.2)).sin()) as f32)
            .collect();
        for _ in 0..8 {
            mem_shared.ttt_online_update(
                &k,
                &v,
                TttUpdateOptions {
                    enable_ogp: false,
                    inner_steps: 4,
                    ..Default::default()
                },
            );
            mem_lora.ttt_online_update_for_namespace(
                tid,
                &k,
                &v,
                TttUpdateOptions {
                    inner_steps: 4,
                    ..Default::default()
                },
            );
        }
        tenant_keys.push(k);
        tenant_targets.push(v);
    }

    let shared_before: Vec<Vec<f32>> = tenant_keys
        .iter()
        .map(|k| mem_shared.forward_with_surprise(k, 0.25).v_hat)
        .collect();
    let lora_before: Vec<Vec<f32>> = tenant_ids
        .iter()
        .zip(tenant_keys.iter())
        .map(|(tid, k)| {
            mem_lora
                .forward_with_surprise_for_namespace(tid, k, 0.25)
                .v_hat
        })
        .collect();

    // Adversarial heavy burst from a noisy tenant (`tenant:adversary`) on overlapping keys.
    let adversary_updates = 24;
    let v_adv: Vec<f32> = (0..val_dim)
        .map(|j| if j % 2 == 0 { 1.4_f32 } else { -1.4_f32 })
        .collect();
    for step in 0..adversary_updates {
        let k_adv = &tenant_keys[step % tenant_keys.len()];
        mem_shared.ttt_online_update(
            k_adv,
            &v_adv,
            TttUpdateOptions {
                enable_ogp: false,
                inner_steps: 4,
                base_lr: 0.06,
                ..Default::default()
            },
        );
        mem_lora.ttt_online_update_for_namespace(
            "tenant:adversary",
            k_adv,
            &v_adv,
            TttUpdateOptions {
                inner_steps: 4,
                base_lr: 0.06,
                ..Default::default()
            },
        );
    }

    let mut rows = Vec::new();
    let mut shared_max_drift = 0.0_f64;
    let mut lora_max_drift = 0.0_f64;
    let mut shared_mse_before_sum = 0.0_f64;
    let mut shared_mse_after_sum = 0.0_f64;
    let mut lora_mse_before_sum = 0.0_f64;
    let mut lora_mse_after_sum = 0.0_f64;

    for i in 0..tenant_ids.len() {
        let s_after = mem_shared
            .forward_with_surprise(&tenant_keys[i], 0.25)
            .v_hat;
        let l_after = mem_lora
            .forward_with_surprise_for_namespace(tenant_ids[i], &tenant_keys[i], 0.25)
            .v_hat;

        let s_drift = shared_before[i]
            .iter()
            .zip(s_after.iter())
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
            .fold(0.0_f64, f64::max);
        let l_drift = lora_before[i]
            .iter()
            .zip(l_after.iter())
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
            .fold(0.0_f64, f64::max);
        shared_max_drift = shared_max_drift.max(s_drift);
        lora_max_drift = lora_max_drift.max(l_drift);

        let sm_b = vec_mse(&shared_before[i], &tenant_targets[i]);
        let sm_a = vec_mse(&s_after, &tenant_targets[i]);
        let lm_b = vec_mse(&lora_before[i], &tenant_targets[i]);
        let lm_a = vec_mse(&l_after, &tenant_targets[i]);

        shared_mse_before_sum += sm_b;
        shared_mse_after_sum += sm_a;
        lora_mse_before_sum += lm_b;
        lora_mse_after_sum += lm_a;

        rows.push(TenantIsolationRow {
            tenant_id: tenant_ids[i].to_string(),
            shared_mse_before: round_n(sm_b, 5),
            shared_mse_after_adversary: round_n(sm_a, 5),
            lora_mse_before: round_n(lm_b, 5),
            lora_mse_after_adversary: round_n(lm_a, 5),
            lora_max_drift: round_n(l_drift, 6),
        });
    }

    let n = tenant_ids.len() as f64;
    let full_shard_params =
        (hidden_dim * key_dim) + (val_dim * hidden_dim) + (key_dim * hidden_dim);
    let lora_params = (TENANT_LORA_RANK * hidden_dim) * 2
        + (val_dim * TENANT_LORA_RANK)
        + (key_dim * TENANT_LORA_RANK);
    let adapter_param_ratio_pct =
        round_n((lora_params as f64 / full_shard_params as f64) * 100.0, 2);

    let passed = lora_max_drift == 0.0
        && shared_max_drift > 0.25
        && lora_mse_after_sum < shared_mse_after_sum * 0.5;

    TenantLoraIsolationReport {
        lora_rank: TENANT_LORA_RANK,
        adversary_updates,
        shared_max_drift: round_n(shared_max_drift, 5),
        shared_mse_before: round_n(shared_mse_before_sum / n, 5),
        shared_mse_after: round_n(shared_mse_after_sum / n, 5),
        lora_max_drift: round_n(lora_max_drift, 6),
        lora_mse_before: round_n(lora_mse_before_sum / n, 5),
        lora_mse_after: round_n(lora_mse_after_sum / n, 5),
        adapter_param_ratio_pct,
        tenants: rows,
        passed,
    }
}

fn run_pillar2_hope_ogp() -> OgpAntiForgettingReport {
    let mut enc = FhrrEncoder::new(128, 97);
    let mut mem_plain = SurpriseTttMemory::new(256, 24, 64, 707);
    let mut mem_ogp = SurpriseTttMemory::new(256, 24, 64, 707);

    let make_task = |enc: &mut FhrrEncoder, idx: usize| {
        let k = enc
            .encode_clauses(&[
                Clause {
                    role: "domain".into(),
                    value: format!("enterprise_stream_{idx}"),
                    polarity: 0,
                    weight: 1.0,
                    numeric_value: None,
                    comparator: None,
                },
                Clause {
                    role: "constraint".into(),
                    value: format!("policy_rule_{idx}"),
                    polarity: (idx % 2) as u8,
                    weight: 1.0,
                    numeric_value: None,
                    comparator: None,
                },
            ])
            .key;
        let v: Vec<f32> = (0..24)
            .map(|j| (((idx as f64 + 1.0) * (j as f64 * 0.42 + 0.3)).sin()) as f32)
            .collect();
        (k, v)
    };

    let (k0, v0) = make_task(&mut enc, 0);
    for _ in 0..10 {
        mem_plain.ttt_online_update(
            &k0,
            &v0,
            TttUpdateOptions {
                enable_ogp: false,
                inner_steps: 4,
                ..Default::default()
            },
        );
        mem_ogp.ttt_online_update(
            &k0,
            &v0,
            TttUpdateOptions {
                enable_ogp: true,
                inner_steps: 4,
                ..Default::default()
            },
        );
    }
    mem_ogp.consolidate_ogp_anchor(&k0);

    let init_plain = mem_plain.forward_with_surprise(&k0, 0.25).v_hat;
    let init_ogp = mem_ogp.forward_with_surprise(&k0, 0.25).v_hat;
    let task0_initial_mse = vec_mse(&init_ogp, &v0);

    let mut curve = vec![OgpTrajectoryPoint {
        task_step: 0,
        plain_task0_mse: round_n(vec_mse(&init_plain, &v0), 5),
        ogp_task0_mse: round_n(task0_initial_mse, 5),
        plain_task0_cos: round_n(vec_cos(&init_plain, &v0), 4),
        ogp_task0_cos: round_n(vec_cos(&init_ogp, &v0), 4),
        new_task_mse: round_n(task0_initial_mse, 5),
    }];

    let interfering_tasks = 12;
    let mut proj_ratio_sum = 0.0_f64;
    let mut proj_ratio_count = 0usize;

    for t in 1..=interfering_tasks {
        let (kt, vt) = make_task(&mut enc, t);
        for _ in 0..4 {
            mem_plain.ttt_online_update(
                &kt,
                &vt,
                TttUpdateOptions {
                    enable_ogp: false,
                    inner_steps: 3,
                    ..Default::default()
                },
            );
            let rep = mem_ogp.ttt_online_update(
                &kt,
                &vt,
                TttUpdateOptions {
                    enable_ogp: true,
                    inner_steps: 3,
                    ..Default::default()
                },
            );
            proj_ratio_sum += rep.ogp_projected_ratio;
            proj_ratio_count += 1;
        }
        let new_task_pred = mem_ogp.forward_with_surprise(&kt, 0.25).v_hat;
        let p_pred = mem_plain.forward_with_surprise(&k0, 0.25).v_hat;
        let o_pred = mem_ogp.forward_with_surprise(&k0, 0.25).v_hat;
        curve.push(OgpTrajectoryPoint {
            task_step: t,
            plain_task0_mse: round_n(vec_mse(&p_pred, &v0), 5),
            ogp_task0_mse: round_n(vec_mse(&o_pred, &v0), 5),
            plain_task0_cos: round_n(vec_cos(&p_pred, &v0), 4),
            ogp_task0_cos: round_n(vec_cos(&o_pred, &v0), 4),
            new_task_mse: round_n(vec_mse(&new_task_pred, &vt), 5),
        });
    }

    let last = curve.last().expect("curve has points");
    let plain_final_mse = last.plain_task0_mse;
    let ogp_final_mse = last.ogp_task0_mse;
    let forgetting_reduction_pct = if plain_final_mse > 1e-9 {
        ((plain_final_mse - ogp_final_mse) / plain_final_mse * 100.0).max(0.0)
    } else {
        0.0
    };
    let avg_proj = if proj_ratio_count > 0 {
        proj_ratio_sum / proj_ratio_count as f64
    } else {
        0.0
    };

    let passed = forgetting_reduction_pct >= 55.0
        && last.ogp_task0_cos > last.plain_task0_cos + 0.1
        && mem_ogp.ogp_basis_len() >= 1;

    OgpAntiForgettingReport {
        interfering_tasks,
        task0_initial_mse: round_n(task0_initial_mse, 5),
        plain_final_mse,
        ogp_final_mse,
        plain_final_cos: last.plain_task0_cos,
        ogp_final_cos: last.ogp_task0_cos,
        forgetting_reduction_pct: round_n(forgetting_reduction_pct, 2),
        ogp_protected_basis_count: mem_ogp.ogp_basis_len(),
        avg_ogp_projected_ratio: round_n(avg_proj, 4),
        curve,
        passed,
    }
}

fn run_pillar3_torus_index() -> TorusIndexScaleReport {
    let dim = 128;
    let query_count = 50;
    let milestones = [250usize, 500, 1000, 2000];
    let mut scale_curve = Vec::with_capacity(milestones.len());
    let mut final_lin_us = 0.0;
    let mut final_hnsw_us = 0.0;

    let mut rng = Mulberry32::new(2026);
    let mut index = TorusLshHnswIndex::new();
    let mut phases: Vec<Vec<f32>> = Vec::with_capacity(2000);

    for &target_n in &milestones {
        while phases.len() < target_n {
            let i = phases.len();
            let phase: Vec<f32> = (0..dim)
                .map(|_| ((rng.next_f64() * 2.0 - 1.0) * std::f64::consts::PI) as f32)
                .collect();
            index.upsert(&format!("entry_{i}"), "hot_partition", &phase);
            phases.push(phase);
        }

        let mut q_rng = Mulberry32::new(7000 + target_n as u32);
        let queries: Vec<Vec<f32>> = (0..query_count)
            .map(|q| {
                let target_idx = (q * 37) % target_n;
                phases[target_idx]
                    .iter()
                    .map(|&t| t + ((q_rng.next_f64() - 0.5) * 0.22) as f32)
                    .collect()
            })
            .collect();

        let t_lin = Instant::now();
        let mut lin_top1 = Vec::with_capacity(query_count);
        let mut lin_visited = 0usize;
        for q in &queries {
            let res = index.search_linear_scan(q, None, 1);
            lin_visited += res.candidates_visited;
            lin_top1.push(
                res.hits
                    .first()
                    .map(|h| h.scoped_key.clone())
                    .unwrap_or_default(),
            );
        }
        let lin_us = (t_lin.elapsed().as_secs_f64() * 1_000_000.0) / query_count as f64;

        let t_hnsw = Instant::now();
        let mut hits = 0usize;
        let mut hnsw_visited = 0usize;
        for (idx, q) in queries.iter().enumerate() {
            let res = index.search_lsh_hnsw(q, None, 1, 24);
            hnsw_visited += res.candidates_visited;
            if res
                .hits
                .first()
                .map(|h| h.scoped_key.as_str())
                .unwrap_or("")
                == lin_top1[idx]
            {
                hits += 1;
            }
        }
        let hnsw_us = (t_hnsw.elapsed().as_secs_f64() * 1_000_000.0) / query_count as f64;

        if target_n == 2000 {
            final_lin_us = lin_us;
            final_hnsw_us = hnsw_us;
        }
        let recall_pct = (hits as f64 / query_count as f64) * 100.0;
        scale_curve.push(IndexScalePoint {
            n: target_n,
            linear_latency_us: round_n(lin_us, 2),
            hnsw_latency_us: round_n(hnsw_us, 2),
            linear_visited: round_n(lin_visited as f64 / query_count as f64, 1),
            hnsw_visited: round_n(hnsw_visited as f64 / query_count as f64, 1),
            recall_pct: round_n(recall_pct, 2),
        });
    }

    // Measure multi-partition O(1) lookup at N = 2,000 across 100 partitions (20 items each).
    let mut part_idx = TorusLshHnswIndex::new();
    let mut sample_queries: Vec<(String, Vec<f32>)> = Vec::with_capacity(query_count);
    for (i, phase) in phases.iter().enumerate() {
        let part = format!("tenant_{}|finance|act:approve|fin_small", i % 100);
        part_idx.upsert(&format!("p_{i}"), &part, phase);
        if i < query_count {
            sample_queries.push((part, phase.clone()));
        }
    }
    let t_part = Instant::now();
    let mut part_visited = 0usize;
    for (part, q) in &sample_queries {
        let res = part_idx.search_lsh_hnsw(q, Some(part), 1, 16);
        part_visited += res.candidates_visited;
    }
    let part_us = (t_part.elapsed().as_secs_f64() * 1_000_000.0) / query_count as f64;

    let last = scale_curve.last().expect("scale curve populated");
    let speedup_ratio = if final_hnsw_us > 1e-6 {
        final_lin_us / final_hnsw_us
    } else {
        1.0
    };
    let partitioned_speedup_ratio = if part_us > 1e-6 {
        final_lin_us / part_us
    } else {
        1.0
    };
    let visit_reduction_pct = if last.linear_visited > 0.0 {
        ((last.linear_visited - last.hnsw_visited) / last.linear_visited * 100.0).max(0.0)
    } else {
        0.0
    };

    let passed = last.recall_pct >= 96.0 && visit_reduction_pct >= 75.0 && speedup_ratio >= 2.0;

    TorusIndexScaleReport {
        indexed_entries: last.n,
        torus_dim: dim,
        query_count,
        linear_avg_latency_us: last.linear_latency_us,
        hnsw_avg_latency_us: last.hnsw_latency_us,
        speedup_ratio: round_n(speedup_ratio, 2),
        linear_avg_visited: last.linear_visited,
        hnsw_avg_visited: last.hnsw_visited,
        visit_reduction_pct: round_n(visit_reduction_pct, 2),
        top1_recall_pct: last.recall_pct,
        partitioned_avg_visited: round_n(part_visited as f64 / query_count as f64, 1),
        partitioned_speedup_ratio: round_n(partitioned_speedup_ratio, 2),
        scale_curve,
        passed,
    }
}

fn run_pillar4_wal_durability() -> EdkvmResult<WalDurabilityReport> {
    let run_tag = current_epoch_ms();
    let dir_full =
        std::env::temp_dir().join(format!("edkvm_v4_full_{}_{}", std::process::id(), run_tag));
    let dir_wal =
        std::env::temp_dir().join(format!("edkvm_v4_wal_{}_{}", std::process::id(), run_tag));
    let _ = std::fs::remove_dir_all(&dir_full);
    let _ = std::fs::remove_dir_all(&dir_wal);

    let store: Arc<dyn CheckpointStore> = Arc::new(AtomicJsonCheckpointStore);
    let make_engine = |dir: &std::path::Path, enable_wal: bool| {
        let cfg = EdkvmConfig {
            data_dir: dir.to_string_lossy().into_owned(),
            audit_prob: 0.0,
            enable_wal,
            ..EdkvmConfig::default()
        };
        let oracle = Arc::new(CompositeOracleAdapter::new(cfg.stalk_dim));
        let slm = Arc::new(ReqwestSlmRenderer::new());
        EdkvmEngine::new(cfg, oracle, slm, Arc::clone(&store), false)
    };

    let mut eng_full = make_engine(&dir_full, false);
    let mut eng_wal = make_engine(&dir_wal, true);

    // Seed 6 baseline entries and persist base snapshot for both engines.
    for i in 0..6 {
        let q = format!(
            "基础运维规则基线项_{i}：当节点负载 >= {}% 时执行扩容",
            70 + i
        );
        let a = format!("基线策略_{i}：自动触发弹性扩容并通知值班群。");
        eng_full.ingest_verified_qa_pair(&q, &a, 1, Some(0.0));
        eng_wal.ingest_verified_qa_pair(&q, &a, 1, Some(0.0));
    }
    eng_full.save_checkpoint()?;
    eng_wal.save_checkpoint()?;
    let wal_bytes_before = eng_wal.metrics().wal_bytes_written;
    let wal_appends_before = eng_wal.metrics().wal_appends;

    let mutation_count = 30usize;
    let mut full_bytes_total = 0_u64;
    let t_full = Instant::now();
    for i in 0..mutation_count {
        let q = format!("增量工单策略_{i}：冷链温度 <= {} 度触发三级预警", i + 2);
        let a = format!("增量结论_{i}：启动冷链备用压缩机并记录合规审计日志。");
        eng_full.ingest_verified_qa_pair(&q, &a, 1, None);
        eng_full.save_checkpoint()?;
        full_bytes_total += store.file_size_bytes(&dir_full.to_string_lossy(), "checkpoint.json");
    }
    let full_total_ms = t_full.elapsed().as_secs_f64() * 1000.0;

    let t_wal = Instant::now();
    for i in 0..mutation_count {
        let q = format!("增量工单策略_{i}：冷链温度 <= {} 度触发三级预警", i + 2);
        let a = format!("增量结论_{i}：启动冷链备用压缩机并记录合规审计日志。");
        eng_wal.ingest_verified_qa_pair(&q, &a, 1, None);
    }
    let wal_total_ms = t_wal.elapsed().as_secs_f64() * 1000.0;

    let wal_metrics_live = eng_wal.metrics();
    let expected_entries = eng_wal.decoder.total_entries();
    let wal_bytes_delta = wal_metrics_live
        .wal_bytes_written
        .saturating_sub(wal_bytes_before);
    let _wal_appends_delta = wal_metrics_live
        .wal_appends
        .saturating_sub(wal_appends_before);

    // Simulate sudden process crash mid-write: append a truncated JSON tail to checkpoint.wal.jsonl.
    let wal_path = dir_wal.join(WAL_FILENAME);
    if let Ok(mut f) = OpenOptions::new().append(true).open(&wal_path) {
        let _ = writeln!(f, "{{\"lsn\":999999,\"truncated_crash_tail\":true");
    }
    // Drop live engine without calling save_checkpoint()!
    drop(eng_wal);

    // Recover fresh engine solely from base snapshot + WAL incremental replay.
    let mut recovered = make_engine(&dir_wal, true);
    let loaded = recovered.load_checkpoint()?;
    let actual_recovered_entries = recovered.decoder.total_entries();
    let rec_metrics = recovered.metrics();
    let skipped_corrupted = recovered.wal_skipped_corrupted();

    // Verify compaction truncates WAL cleanly back to 0 bytes.
    recovered.save_checkpoint()?;
    let wal_bytes_after_compaction =
        store.file_size_bytes(&dir_wal.to_string_lossy(), WAL_FILENAME);

    let _ = std::fs::remove_dir_all(&dir_full);
    let _ = std::fs::remove_dir_all(&dir_wal);

    let full_kb = full_bytes_total as f64 / 1024.0;
    let wal_kb = wal_bytes_delta as f64 / 1024.0;
    let write_amp_reduction_pct = if full_bytes_total > 0 {
        ((full_bytes_total.saturating_sub(wal_bytes_delta)) as f64 / full_bytes_total as f64)
            * 100.0
    } else {
        0.0
    };
    let full_avg_ms = full_total_ms / mutation_count as f64;
    let wal_avg_ms = wal_total_ms / mutation_count as f64;
    let write_latency_speedup = if wal_avg_ms > 1e-6 {
        full_avg_ms / wal_avg_ms
    } else {
        1.0
    };
    let lossless_recovery = loaded
        && actual_recovered_entries == expected_entries
        && rec_metrics.wal_replayed_records >= mutation_count
        && skipped_corrupted == 1
        && wal_bytes_after_compaction == 0;

    let passed = lossless_recovery && write_amp_reduction_pct >= 95.0;

    Ok(WalDurabilityReport {
        mutation_count,
        full_json_total_kb: round_n(full_kb, 1),
        wal_total_kb: round_n(wal_kb, 1),
        write_amplification_reduction_pct: round_n(write_amp_reduction_pct, 2),
        full_json_avg_write_ms: round_n(full_avg_ms, 2),
        wal_avg_append_ms: round_n(wal_avg_ms, 2),
        write_latency_speedup: round_n(write_latency_speedup, 2),
        expected_recovered_entries: expected_entries,
        actual_recovered_entries,
        replayed_wal_records: rec_metrics.wal_replayed_records,
        corrupted_tail_lines_skipped: skipped_corrupted,
        wal_bytes_after_compaction,
        lossless_recovery,
        passed,
    })
}

/// Execute all 4 v4 Scale, Tenant LoRA Isolation, HOPE+OGP, Ring-LSH/HNSW, and WAL benchmarks.
pub fn run_v4_scale_benchmark() -> EdkvmResult<ScaleMemoryV4Report> {
    let t0 = Instant::now();
    let tenant_lora = run_pillar1_tenant_lora();
    let hope_ogp = run_pillar2_hope_ogp();
    let torus_index = run_pillar3_torus_index();
    let wal_durability = run_pillar4_wal_durability()?;

    let pillars = [
        tenant_lora.passed,
        hope_ogp.passed,
        torus_index.passed,
        wal_durability.passed,
    ];
    let passed_pillars = pillars.iter().filter(|&&p| p).count();
    let total_pillars = pillars.len();

    Ok(ScaleMemoryV4Report {
        run_id: format!("v4_scale_{}", current_epoch_ms()),
        timestamp: current_epoch_ms(),
        duration_ms: round_n(t0.elapsed().as_secs_f64() * 1000.0, 2),
        total_pillars,
        passed_pillars,
        all_passed: passed_pillars == total_pillars,
        tenant_lora,
        hope_ogp,
        torus_index,
        wal_durability,
    })
}
