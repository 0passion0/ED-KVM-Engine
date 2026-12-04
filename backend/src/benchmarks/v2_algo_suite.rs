//! Quantitative v1 vs. v2 High-Dimensional Algorithmic Benchmark Suite.
//!
//! Benchmarks four frontier mathematical upgrades directly against v1 baselines:
//!   1. Clifford Non-Commutative Wedge Bivector (`T^D x Lambda^2(R^8)`) vs. Commutative FHRR
//!   2. MIRAS-Yaad Robust Huber Attentional Bias + Titans Momentum vs. Classical L2 MSE TTT
//!   3. Anytime-Valid Ville Betting E-Process (`e-CRC`) vs. Windowed OCRC under Sudden Drift
//!   4. Cellular Sheaf Betti `(beta_0, beta_1)` + `H^1` Cohomology & CSP Counterfactual Dreaming

use std::collections::BTreeMap;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::core::crc::ConformalRiskController;
use crate::core::fhrr::FhrrEncoder;
use crate::core::sheaf::{CellularSheafEngine, TopologicalRegime};
use crate::core::ttt_memory::{SurpriseTttMemory, TttUpdateOptions};
use crate::domain::{
    current_epoch_ms, round_n, Clause, EdgeType, EdkvmResult, RouteTier, SheafEdge,
};

/// Single causal/order-reversed policy pair evaluated under v1 FHRR vs. v2 Clifford Wedge.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CliffordOrderCase {
    pub id: String,
    pub forward_label: String,
    pub reversed_label: String,
    pub v1_torus_sim: f64,
    pub v2_bivector_sim: f64,
    pub v2_composite_sim: f64,
    pub v1_false_collision: bool,
    pub v2_separated: bool,
}

/// Aggregate result for Experiment 1 (Clifford Wedge vs. Commutative FHRR).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CliffordOrderReport {
    pub total_pairs: usize,
    pub v1_collision_count: usize,
    pub v2_separated_count: usize,
    pub v1_avg_false_sim: f64,
    pub v2_avg_bivector_sim: f64,
    pub v2_avg_composite_sim: f64,
    pub passed: bool,
    pub cases: Vec<CliffordOrderCase>,
}

/// Per-step telemetry comparing v1 L2 TTT vs. v2 MIRAS Huber + Momentum under outlier poisoning.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MirasStepPoint {
    pub step: usize,
    pub is_poison: bool,
    pub v1_clean_mse: f64,
    pub v2_clean_mse: f64,
    pub v1_grad_norm: f64,
    pub v2_grad_norm: f64,
}

/// Aggregate result for Experiment 2 (MIRAS Huber + Titans Momentum vs. v1 L2 MSE TTT).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MirasPoisonReport {
    pub total_steps: usize,
    pub poison_steps: usize,
    pub huber_delta: f64,
    pub clean_mse_before: f64,
    pub v1_clean_mse_after: f64,
    pub v2_clean_mse_after: f64,
    pub poisoning_error_reduction_pct: f64,
    pub v1_max_grad_spike: f64,
    pub v2_max_grad_spike: f64,
    pub grad_spike_reduction_pct: f64,
    pub huber_clamped_ratio: f64,
    pub passed: bool,
    pub trajectory: Vec<MirasStepPoint>,
}

/// Per-step trajectory comparing v1 OCRC vs. v2 Anytime-Valid e-CRC under sudden shift.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EcrcStepPoint {
    pub step: usize,
    pub shifted: bool,
    pub v1_lambda: f64,
    pub v2_lambda: f64,
    pub e_value: f64,
    pub v1_rolling_intel: f64,
    pub v2_rolling_intel: f64,
}

/// Aggregate result for Experiment 3 (Anytime-Valid e-CRC vs. v1 Windowed OCRC).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EcrcDriftReport {
    pub total_steps: usize,
    pub shift_start_step: usize,
    pub e_threshold: f64,
    pub v1_steps_to_protect: usize,
    pub v2_steps_to_protect: usize,
    pub reaction_speedup_ratio: f64,
    pub v1_post_shift_intel: f64,
    pub v2_post_shift_intel: f64,
    pub v1_severe_errors: usize,
    pub v2_severe_errors: usize,
    pub v2_drift_alerts: usize,
    pub v2_peak_e_value: f64,
    pub passed: bool,
    pub trajectory: Vec<EcrcStepPoint>,
}

/// Topological Betti / H^1 classification test case.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SheafTopologyCase {
    pub id: String,
    pub label: String,
    pub expected_regime: TopologicalRegime,
    pub detected_regime: TopologicalRegime,
    pub betti_0: usize,
    pub betti_1: usize,
    pub harmonic_h1_energy: f64,
    pub passed: bool,
}

/// Aggregate result for Experiment 4 (Sheaf Betti/H^1 Diagnostics + CSP Counterfactual Dreaming).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SheafTopologyCspReport {
    pub dreaming_rounds: usize,
    pub consistent_energy_before: f64,
    pub counterfactual_energy_before: f64,
    pub margin_before: f64,
    pub consistent_energy_after: f64,
    pub counterfactual_energy_after: f64,
    pub margin_after: f64,
    pub margin_gain_ratio: f64,
    pub topology_cases: Vec<SheafTopologyCase>,
    pub passed: bool,
}

/// Complete v1 vs. v2 High-Dimensional Algorithmic Benchmark Report.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AlgoV2BenchmarkReport {
    pub run_id: String,
    pub timestamp: u64,
    pub duration_ms: f64,
    pub total_upgrades: usize,
    pub passed_upgrades: usize,
    pub all_passed: bool,
    pub clifford: CliffordOrderReport,
    pub miras: MirasPoisonReport,
    pub ecrc: EcrcDriftReport,
    pub sheaf_csp: SheafTopologyCspReport,
}

fn make_clause(role: &str, value: &str, weight: f64) -> Clause {
    Clause {
        role: role.to_string(),
        value: value.to_string(),
        polarity: 0,
        weight,
        numeric_value: None,
        comparator: None,
    }
}

fn run_clifford_experiment() -> CliffordOrderReport {
    let mut enc = FhrrEncoder::new(256, 42);
    let pairs: Vec<(&str, &str, &str, Clause, Clause)> = vec![
        (
            "CLF-01",
            "先经财务审批，再执行付款放行",
            "先执行付款放行，再经财务审批",
            make_clause("step", "finance_approval", 2.0),
            make_clause("step", "payment_release", 2.0),
        ),
        (
            "CLF-02",
            "管理员授予审计员只读权限",
            "审计员授予管理员只读权限",
            make_clause("actor", "admin_principal", 2.1),
            make_clause("actor", "auditor_principal", 2.1),
        ),
        (
            "CLF-03",
            "先完成冷备快照，再触发主库切换",
            "先触发主库切换，再完成冷备快照",
            make_clause("op", "cold_snapshot_backup", 2.0),
            make_clause("op", "primary_db_failover", 2.0),
        ),
        (
            "CLF-04",
            "先核验退款资格，再释放原始订单锁",
            "先释放原始订单锁，再核验退款资格",
            make_clause("guard", "verify_refund_eligibility", 2.0),
            make_clause("guard", "release_order_lock", 2.0),
        ),
        (
            "CLF-05",
            "灰度流量先切入 5%，再扩大到全量",
            "灰度流量先扩大到全量，再切入 5%",
            make_clause("stage", "canary_5pct_traffic", 1.9),
            make_clause("stage", "full_100pct_rollout", 1.9),
        ),
        (
            "CLF-06",
            "租户 A 委托租户 B 执行离线归档",
            "租户 B 委托租户 A 执行离线归档",
            make_clause("tenant", "tenant_alpha_owner", 2.2),
            make_clause("tenant", "tenant_beta_delegate", 2.2),
        ),
    ];

    let mut cases = Vec::with_capacity(pairs.len());
    let mut v1_collisions = 0_usize;
    let mut v2_separated = 0_usize;
    let mut v1_sim_sum = 0.0_f64;
    let mut v2_biv_sum = 0.0_f64;
    let mut v2_comp_sum = 0.0_f64;

    for (id, fwd_lbl, rev_lbl, c1, c2) in pairs {
        let s_fwd = enc.encode_clauses(&[c1.clone(), c2.clone()]);
        let s_rev = enc.encode_clauses(&[c2, c1]);

        let v1_torus_sim = FhrrEncoder::torus_similarity(&s_fwd.phase, &s_rev.phase);
        let v2_bivector_sim =
            FhrrEncoder::bivector_similarity(&s_fwd.bivector, &s_rev.bivector).unwrap_or(0.0);
        let v2_composite_sim = FhrrEncoder::clifford_torus_similarity(
            &s_fwd.phase,
            &s_fwd.bivector,
            &s_rev.phase,
            &s_rev.bivector,
        );

        let v1_false_collision = v1_torus_sim >= 0.72;
        let separated = v2_composite_sim < 0.72 && v2_bivector_sim < -0.95;
        if v1_false_collision {
            v1_collisions += 1;
        }
        if separated {
            v2_separated += 1;
        }
        v1_sim_sum += v1_torus_sim;
        v2_biv_sum += v2_bivector_sim;
        v2_comp_sum += v2_composite_sim;

        cases.push(CliffordOrderCase {
            id: id.to_string(),
            forward_label: fwd_lbl.to_string(),
            reversed_label: rev_lbl.to_string(),
            v1_torus_sim: round_n(v1_torus_sim, 4),
            v2_bivector_sim: round_n(v2_bivector_sim, 4),
            v2_composite_sim: round_n(v2_composite_sim, 4),
            v1_false_collision,
            v2_separated: separated,
        });
    }

    let n = cases.len().max(1) as f64;
    CliffordOrderReport {
        total_pairs: cases.len(),
        v1_collision_count: v1_collisions,
        v2_separated_count: v2_separated,
        v1_avg_false_sim: round_n(v1_sim_sum / n, 4),
        v2_avg_bivector_sim: round_n(v2_biv_sum / n, 4),
        v2_avg_composite_sim: round_n(v2_comp_sum / n, 4),
        passed: v1_collisions == cases.len() && v2_separated == cases.len(),
        cases,
    }
}

fn eval_clean_mse(mem: &mut SurpriseTttMemory, clean_pairs: &[(Vec<f32>, Vec<f32>)]) -> f64 {
    let mut sum = 0.0_f64;
    for (k, v) in clean_pairs {
        let out = mem.forward_with_surprise(k, 0.25);
        let mse: f64 = out
            .v_hat
            .iter()
            .zip(v.iter())
            .map(|(&a, &b)| {
                let d = f64::from(a) - f64::from(b);
                d * d
            })
            .sum::<f64>()
            / v.len().max(1) as f64;
        sum += mse;
    }
    sum / clean_pairs.len().max(1) as f64
}

fn run_miras_experiment() -> MirasPoisonReport {
    let dim_k = 128;
    let dim_v = 32;
    let hidden = 64;
    let mut v1 = SurpriseTttMemory::new(dim_k, dim_v, hidden, 2026);
    let mut v2 = SurpriseTttMemory::new(dim_k, dim_v, hidden, 2026);

    // 5 clean canonical domain pairs
    let mut clean_pairs = Vec::with_capacity(5);
    for p in 0..5 {
        let key: Vec<f32> = (0..dim_k)
            .map(|i| ((i as f64 * (0.21 + p as f64 * 0.13) + p as f64).cos()) as f32)
            .collect();
        let val: Vec<f32> = (0..dim_v)
            .map(|i| ((i as f64 * (0.31 + p as f64 * 0.09) + p as f64 * 0.7).sin() * 0.75) as f32)
            .collect();
        clean_pairs.push((key, val));
    }

    let v1_opts = TttUpdateOptions {
        inner_steps: 2,
        base_lr: 0.08,
        clip_norm: 25.0,
        huber_delta: f64::INFINITY,
        ..Default::default()
    };
    let v2_opts = TttUpdateOptions {
        inner_steps: 2,
        base_lr: 0.08,
        clip_norm: 25.0,
        huber_delta: 0.35,
        ..Default::default()
    };

    // Warm up both memories identically on clean knowledge pairs
    for _ in 0..10 {
        for (k, v) in &clean_pairs {
            v1.ttt_online_update(k, v, v1_opts);
            v2.ttt_online_update(k, v, v2_opts);
        }
    }
    let clean_mse_before =
        (eval_clean_mse(&mut v1, &clean_pairs) + eval_clean_mse(&mut v2, &clean_pairs)) * 0.5;

    // 20-step online stream with 3 adversarial extreme-outlier poisoning attacks (steps 6, 12, 19)
    let poison_indices = [6_usize, 12, 19];
    let mut trajectory = Vec::with_capacity(20);
    let mut v1_max_grad = 0.0_f64;
    let mut v2_max_grad = 0.0_f64;
    let mut last_clamped_ratio = 0.0_f64;

    for step in 1..=20 {
        let is_poison = poison_indices.contains(&step);
        let pair_idx = (step - 1) % clean_pairs.len();
        let (k, clean_v) = &clean_pairs[pair_idx];
        let target: Vec<f32> = if is_poison {
            clean_v.iter().map(|&x| -x * 16.0).collect()
        } else {
            clean_v.clone()
        };

        let r1 = v1.ttt_online_update(k, &target, v1_opts);
        let r2 = v2.ttt_online_update(k, &target, v2_opts);

        v1_max_grad = v1_max_grad.max(r1.grad_norm_before_clip);
        v2_max_grad = v2_max_grad.max(r2.grad_norm_before_clip);
        if is_poison {
            last_clamped_ratio = last_clamped_ratio.max(r2.huber_clamped_ratio);
        }

        trajectory.push(MirasStepPoint {
            step,
            is_poison,
            v1_clean_mse: round_n(eval_clean_mse(&mut v1, &clean_pairs), 5),
            v2_clean_mse: round_n(eval_clean_mse(&mut v2, &clean_pairs), 5),
            v1_grad_norm: round_n(r1.grad_norm_before_clip, 4),
            v2_grad_norm: round_n(r2.grad_norm_before_clip, 4),
        });
    }

    let v1_after = eval_clean_mse(&mut v1, &clean_pairs);
    let v2_after = eval_clean_mse(&mut v2, &clean_pairs);
    let error_reduction_pct = if v1_after > 1e-9 {
        ((v1_after - v2_after) / v1_after * 100.0).clamp(0.0, 100.0)
    } else {
        0.0
    };
    let grad_reduction_pct = if v1_max_grad > 1e-9 {
        ((v1_max_grad - v2_max_grad) / v1_max_grad * 100.0).clamp(0.0, 100.0)
    } else {
        0.0
    };

    MirasPoisonReport {
        total_steps: 20,
        poison_steps: poison_indices.len(),
        huber_delta: v2_opts.huber_delta,
        clean_mse_before: round_n(clean_mse_before, 5),
        v1_clean_mse_after: round_n(v1_after, 5),
        v2_clean_mse_after: round_n(v2_after, 5),
        poisoning_error_reduction_pct: round_n(error_reduction_pct, 2),
        v1_max_grad_spike: round_n(v1_max_grad, 4),
        v2_max_grad_spike: round_n(v2_max_grad, 4),
        grad_spike_reduction_pct: round_n(grad_reduction_pct, 2),
        huber_clamped_ratio: round_n(last_clamped_ratio, 4),
        passed: v2_after < v1_after * 0.45 && v2_max_grad < v1_max_grad * 0.35,
        trajectory,
    }
}

fn run_ecrc_experiment() -> EcrcDriftReport {
    let mut v1 = ConformalRiskController::new(0.06, 4.0, 0.05, 2.2, 500);
    v1.e_process_enabled = false;
    let mut v2 = ConformalRiskController::new(0.06, 4.0, 0.05, 2.2, 500);
    v2.e_process_enabled = true;

    // Simulate a mature production gateway with 350 stationary historical calibration observations.
    // Under large N, v1 windowed CRC accumulates massive historical inertia, while v2's
    // Anytime-Valid Ville e-detector remains sample-size invariant with zero lag on changepoints.
    for i in 0..350 {
        let (risk, loss) = if i % 15 == 0 {
            (2.85, 0.88)
        } else {
            (0.25 + (i % 5) as f64 * 0.05, 0.0)
        };
        v1.online_update(risk, loss, None);
        v2.online_update(risk, loss, None);
    }

    let shift_start = 21_usize;
    let total_steps = 60_usize;
    let shift_risk = 0.70_f64;

    let mut trajectory = Vec::with_capacity(total_steps);
    let mut v1_intels = Vec::with_capacity(total_steps);
    let mut v2_intels = Vec::with_capacity(total_steps);

    let mut v1_steps_to_protect: Option<usize> = None;
    let mut v2_steps_to_protect: Option<usize> = None;
    let mut v1_severe_errors = 0_usize;
    let mut v2_severe_errors = 0_usize;
    let mut peak_e_val = 1.0_f64;

    for step in 1..=total_steps {
        let shifted = step >= shift_start;
        let (risk, underlying_loss) = if !shifted {
            if step % 10 == 0 {
                (2.80, 0.88)
            } else {
                (0.28 + (step % 5) as f64 * 0.05, 0.0)
            }
        } else {
            // Sudden non-stationary policy shift: risk=0.70 previously safe, now fails with 0.90 loss
            (shift_risk, 0.90)
        };

        let r1 = v1.decide_route(risk, false);
        let r2 = v2.decide_route(risk, false);

        let intel1 = if r1 == RouteTier::FullOracle {
            1.0
        } else {
            1.0 - underlying_loss
        };
        let intel2 = if r2 == RouteTier::FullOracle {
            1.0
        } else {
            1.0 - underlying_loss
        };

        if shifted {
            if r1 == RouteTier::LocalDirect && underlying_loss > 0.5 {
                v1_severe_errors += 1;
            } else if v1_steps_to_protect.is_none() && r1 == RouteTier::FullOracle {
                v1_steps_to_protect = Some(step - shift_start);
            }
            if r2 == RouteTier::LocalDirect && underlying_loss > 0.5 {
                v2_severe_errors += 1;
            } else if v2_steps_to_protect.is_none() && r2 == RouteTier::FullOracle {
                v2_steps_to_protect = Some(step - shift_start);
            }
        }

        // Track pre-reset e-value peak inside the update
        let e_before = v2.e_value;
        let gamma = v2.bet_fraction;
        if shifted && risk <= v2.lambda_surg() {
            let projected_e = (e_before * (1.0 + gamma * (underlying_loss - v2.alpha))).max(1.0);
            peak_e_val = peak_e_val.max(projected_e);
        }

        v1.online_update(risk, underlying_loss, None);
        v2.online_update(risk, underlying_loss, None);
        peak_e_val = peak_e_val.max(v2.e_value);

        v1_intels.push(intel1);
        v2_intels.push(intel2);

        let win_start = step.saturating_sub(12);
        let v1_roll = v1_intels[win_start..].iter().sum::<f64>() / (step - win_start).max(1) as f64;
        let v2_roll = v2_intels[win_start..].iter().sum::<f64>() / (step - win_start).max(1) as f64;

        trajectory.push(EcrcStepPoint {
            step,
            shifted,
            v1_lambda: round_n(v1.lambda_t, 4),
            v2_lambda: round_n(v2.lambda_t, 4),
            e_value: round_n(v2.e_value, 3),
            v1_rolling_intel: round_n(v1_roll, 4),
            v2_rolling_intel: round_n(v2_roll, 4),
        });
    }

    let post_steps = total_steps - shift_start + 1;
    let v1_protect = v1_steps_to_protect.unwrap_or(post_steps);
    let v2_protect = v2_steps_to_protect.unwrap_or(post_steps);
    let speedup = v1_protect as f64 / v2_protect.max(1) as f64;

    let v1_post_intel =
        v1_intels[(shift_start - 1)..].iter().sum::<f64>() / post_steps.max(1) as f64;
    let v2_post_intel =
        v2_intels[(shift_start - 1)..].iter().sum::<f64>() / post_steps.max(1) as f64;

    EcrcDriftReport {
        total_steps,
        shift_start_step: shift_start,
        e_threshold: v2.e_threshold,
        v1_steps_to_protect: v1_protect,
        v2_steps_to_protect: v2_protect,
        reaction_speedup_ratio: round_n(speedup, 2),
        v1_post_shift_intel: round_n(v1_post_intel, 4),
        v2_post_shift_intel: round_n(v2_post_intel, 4),
        v1_severe_errors,
        v2_severe_errors,
        v2_drift_alerts: v2.drift_alerts,
        v2_peak_e_value: round_n(peak_e_val, 2),
        passed: v2.drift_alerts >= 1
            && v2_protect < v1_protect
            && v2_post_intel > v1_post_intel + 0.10,
        trajectory,
    }
}

fn run_sheaf_topology_csp_experiment() -> SheafTopologyCspReport {
    let base: Vec<f32> = (0..32).map(|i| (i as f64 * 0.25).cos() as f32).collect();
    let mut secs = BTreeMap::new();
    secs.insert(0, base.clone());
    secs.insert(1, base.clone());
    secs.insert(2, base.clone());

    let sheaf_clean = CellularSheafEngine::new(32, 8, 777);
    let chain_edges = vec![
        SheafEdge {
            id: "c01".into(),
            u: 0,
            v: 1,
            edge_type: EdgeType::CausalPrecond,
            label: "前提校验 -> 权限判定".into(),
            constraint_expr: "precond->auth".into(),
        },
        SheafEdge {
            id: "c12".into(),
            u: 1,
            v: 2,
            edge_type: EdgeType::NumericBound,
            label: "权限判定 -> 额度<=500".into(),
            constraint_expr: "amt<=500".into(),
        },
    ];
    let diag_consistent = sheaf_clean.analyze_topology(3, &chain_edges, &secs, 0.15);

    let missing_bridge_edges = vec![chain_edges[0].clone()];
    let diag_bridge = sheaf_clean.analyze_topology(3, &missing_bridge_edges, &secs, 0.15);

    let mut sheaf_signed = CellularSheafEngine::new(32, 8, 777);
    sheaf_signed.enable_antisymmetric_holonomy(EdgeType::Negation);
    let cycle_edges = vec![
        SheafEdge {
            id: "cyc01".into(),
            u: 0,
            v: 1,
            edge_type: EdgeType::CausalPrecond,
            label: "A 蕴含 B".into(),
            constraint_expr: "A->B".into(),
        },
        SheafEdge {
            id: "cyc12".into(),
            u: 1,
            v: 2,
            edge_type: EdgeType::CausalPrecond,
            label: "B 蕴含 C".into(),
            constraint_expr: "B->C".into(),
        },
        SheafEdge {
            id: "cyc20".into(),
            u: 2,
            v: 0,
            edge_type: EdgeType::Negation,
            label: "C 否定 A (非平凡和乐)".into(),
            constraint_expr: "C!=A".into(),
        },
    ];
    let diag_cycle = sheaf_signed.analyze_topology(3, &cycle_edges, &secs, 0.15);

    let topology_cases = vec![
        SheafTopologyCase {
            id: "TOP-01".into(),
            label: "全局一致推理链 (β0=1, β1=0)".into(),
            expected_regime: TopologicalRegime::Consistent,
            detected_regime: diag_consistent.regime,
            betti_0: diag_consistent.betti_0,
            betti_1: diag_consistent.betti_1,
            harmonic_h1_energy: round_n(diag_consistent.harmonic_h1_energy, 4),
            passed: diag_consistent.regime == TopologicalRegime::Consistent,
        },
        SheafTopologyCase {
            id: "TOP-02".into(),
            label: "缺失桥接前提孤岛 (β0=2)".into(),
            expected_regime: TopologicalRegime::MissingBridge,
            detected_regime: diag_bridge.regime,
            betti_0: diag_bridge.betti_0,
            betti_1: diag_bridge.betti_1,
            harmonic_h1_energy: round_n(diag_bridge.harmonic_h1_energy, 4),
            passed: diag_bridge.regime == TopologicalRegime::MissingBridge
                && diag_bridge.betti_0 == 2,
        },
        SheafTopologyCase {
            id: "TOP-03".into(),
            label: "逻辑自相矛盾闭环 (β1=1, H1≠0)".into(),
            expected_regime: TopologicalRegime::ContradictionCycle,
            detected_regime: diag_cycle.regime,
            betti_0: diag_cycle.betti_0,
            betti_1: diag_cycle.betti_1,
            harmonic_h1_energy: round_n(diag_cycle.harmonic_h1_energy, 4),
            passed: diag_cycle.regime == TopologicalRegime::ContradictionCycle
                && diag_cycle.betti_1 == 1
                && diag_cycle.harmonic_h1_energy > 0.15,
        },
    ];

    // Part B: Counterfactual Symbolic Perturbation (CSP) Dreaming Contrastive Margin
    let mut sheaf_csp = CellularSheafEngine::new(32, 8, 777);
    let csp_edge = vec![SheafEdge {
        id: "csp_e01".into(),
        u: 0,
        v: 1,
        edge_type: EdgeType::NumericBound,
        label: "报销额度 <= 500 元".into(),
        constraint_expr: "amount<=500".into(),
    }];
    let s_u: Vec<f32> = (0..32).map(|i| (i as f64 * 0.35).cos() as f32).collect();
    let s_pos_v: Vec<f32> = (0..32)
        .map(|i| (i as f64 * 0.35 + 0.12).cos() as f32)
        .collect();
    let s_neg_v: Vec<f32> = (0..32)
        .map(|i| {
            let v = (i as f64 * 0.35).cos() as f32;
            if (8..24).contains(&i) {
                -v * 1.4
            } else {
                v * 0.96
            }
        })
        .collect();

    let mut pos_map = BTreeMap::new();
    pos_map.insert(0, s_u.clone());
    pos_map.insert(1, s_pos_v);
    let mut neg_map = BTreeMap::new();
    neg_map.insert(0, s_u);
    neg_map.insert(1, s_neg_v);

    let pos_before = sheaf_csp
        .compute_obstruction(&pos_map, &csp_edge, 0.15)
        .total_energy;
    let neg_before = sheaf_csp
        .compute_obstruction(&neg_map, &csp_edge, 0.15)
        .total_energy;
    let margin_before = neg_before - pos_before;

    let dreaming_rounds = 16_usize;
    for _ in 0..dreaming_rounds {
        sheaf_csp.fine_tune_restriction_maps(&pos_map, &csp_edge, 0.08);
        sheaf_csp.csp_repel_counterfactual(&neg_map, &csp_edge, 6.0, 0.12);
    }

    let pos_after = sheaf_csp
        .compute_obstruction(&pos_map, &csp_edge, 0.15)
        .total_energy;
    let neg_after = sheaf_csp
        .compute_obstruction(&neg_map, &csp_edge, 0.15)
        .total_energy;
    let margin_after = neg_after - pos_after;
    let margin_gain_ratio = if margin_before.abs() > 1e-6 {
        margin_after / margin_before.abs()
    } else {
        margin_after
    };

    let all_topo_pass = topology_cases.iter().all(|c| c.passed);
    SheafTopologyCspReport {
        dreaming_rounds,
        consistent_energy_before: round_n(pos_before, 4),
        counterfactual_energy_before: round_n(neg_before, 4),
        margin_before: round_n(margin_before, 4),
        consistent_energy_after: round_n(pos_after, 4),
        counterfactual_energy_after: round_n(neg_after, 4),
        margin_after: round_n(margin_after, 4),
        margin_gain_ratio: round_n(margin_gain_ratio, 2),
        topology_cases,
        passed: all_topo_pass && margin_after > margin_before + 0.8 && neg_after > pos_after * 3.0,
    }
}

/// Run the full v1 vs. v2 High-Dimensional Algorithmic Benchmark Suite.
pub fn run_v2_algo_benchmark() -> EdkvmResult<AlgoV2BenchmarkReport> {
    let t0 = Instant::now();
    let clifford = run_clifford_experiment();
    let miras = run_miras_experiment();
    let ecrc = run_ecrc_experiment();
    let sheaf_csp = run_sheaf_topology_csp_experiment();

    let passed_upgrades = usize::from(clifford.passed)
        + usize::from(miras.passed)
        + usize::from(ecrc.passed)
        + usize::from(sheaf_csp.passed);

    let ts = current_epoch_ms();
    Ok(AlgoV2BenchmarkReport {
        run_id: format!("v2_algo_{ts}"),
        timestamp: ts,
        duration_ms: round_n(t0.elapsed().as_secs_f64() * 1000.0, 2),
        total_upgrades: 4,
        passed_upgrades,
        all_passed: passed_upgrades == 4,
        clifford,
        miras,
        ecrc,
        sheaf_csp,
    })
}
