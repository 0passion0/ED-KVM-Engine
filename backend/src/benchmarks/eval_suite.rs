//! 64-Case Adversarial Evaluation Suite:
//! Traditional Cosine-Similarity Semantic Cache vs. ED-KVM Manifold Engine.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use crate::adapters::{AtomicJsonCheckpointStore, CompositeOracleAdapter, ReqwestSlmRenderer};
use crate::benchmarks::cosine_baseline::CosineSemanticCacheBaseline;
use crate::core::fhrr::Mulberry32;
use crate::domain::{
    current_epoch_ms, round_n, BenchmarkCase, BenchmarkCaseResult, BenchmarkCategory,
    BenchmarkOverall, BenchmarkReport, CategorySummary, DecoderMode, DomainShardId, EdkvmConfig,
    EdkvmResult, OracleProvider, RouteTier, TrajectoryPoint,
};
use crate::pipeline::{EdkvmEngine, IntelligenceJudge, ProcessQueryOptions};
use crate::ports::OraclePort;

#[allow(clippy::too_many_arguments)]
fn mk_case(
    id: &str,
    index: usize,
    category: BenchmarkCategory,
    domain: DomainShardId,
    query: &str,
    pair_of: Option<&str>,
    expected_decision: &str,
    expected_polarity: u8,
) -> BenchmarkCase {
    BenchmarkCase {
        id: id.into(),
        index,
        category,
        domain,
        query: query.into(),
        pair_of: pair_of.map(str::to_string),
        expected_decision: expected_decision.into(),
        expected_polarity,
    }
}

/// Complete 64-case online adversarial test stream (16 cases per category).
pub fn adversarial_benchmark_cases() -> Vec<BenchmarkCase> {
    use BenchmarkCategory::{
        MultiConstraint as M, NegationFlip as F, NumericBoundary as N, SynonymParaphrase as S,
    };
    use DomainShardId::{Devops, Finance, Policy, Subscription};
    vec![
        mk_case(
            "S01",
            1,
            S,
            Subscription,
            "帮我开通 VIP 会员并开启自动续费",
            None,
            "ACTIVATE_SUBSCRIPTION",
            0,
        ),
        mk_case(
            "S02",
            2,
            S,
            Subscription,
            "帮我开通企业版 VIP 会员，不要自动续费",
            None,
            "ACTIVATE_MANUAL",
            0,
        ),
        mk_case(
            "N01",
            3,
            N,
            Finance,
            "差旅报销预算 500 元以内，发票齐全，请审批",
            None,
            "AUTO_APPROVE",
            0,
        ),
        mk_case(
            "N02",
            4,
            N,
            Finance,
            "采购费用预算 300 元以内，凭证完整，请审批",
            None,
            "AUTO_APPROVE",
            0,
        ),
        mk_case(
            "M01",
            5,
            M,
            Devops,
            "生产环境部署新版本，错误率低于 0.3%，单测通过且处于正常变更窗口",
            None,
            "APPROVE_DEPLOY",
            0,
        ),
        mk_case(
            "M02",
            6,
            M,
            Policy,
            "导出客户用户数据，已完成字段脱敏并获得安全审批，请放行",
            None,
            "APPROVE_EXPORT",
            0,
        ),
        mk_case(
            "N03",
            7,
            N,
            Subscription,
            "VIP 会员订单 5 天以内，未使用权益，申请全额退款",
            None,
            "APPROVE_REFUND",
            0,
        ),
        mk_case(
            "N04",
            8,
            N,
            Policy,
            "正式员工工龄满 3 年，查询本年度带薪年假额度",
            None,
            "LEAVE_10",
            0,
        ),
        mk_case(
            "N05",
            9,
            N,
            Devops,
            "生产集群 CPU 使用率超过 85%，请评估是否触发扩容",
            None,
            "SCALE_OUT",
            0,
        ),
        mk_case(
            "S03",
            10,
            S,
            Policy,
            "已获得主管审批，请为生产数据库授予临时最小访问权限",
            None,
            "GRANT_ACCESS",
            0,
        ),
        mk_case(
            "F01",
            11,
            F,
            Subscription,
            "帮我取消 VIP 会员并关闭自动续费",
            Some("S01"),
            "CANCEL_SUBSCRIPTION",
            1,
        ),
        mk_case(
            "N06",
            12,
            N,
            Finance,
            "差旅报销预算 500 元以上，发票齐全，请审批",
            Some("N01"),
            "REQUIRE_MANAGER",
            0,
        ),
        mk_case(
            "M03",
            13,
            M,
            Finance,
            "对公采购预算超过 15000 元，发票齐全，未获高管审批，请审核",
            None,
            "REQUIRE_VP_CFO",
            0,
        ),
        mk_case(
            "S04",
            14,
            S,
            Devops,
            "生产集群异常，请立即执行版本回滚并锁定发布",
            None,
            "ROLLBACK",
            1,
        ),
        mk_case(
            "S05",
            15,
            S,
            Subscription,
            "请帮我暂停 VIP 会员订阅并冻结计费周期",
            None,
            "PAUSE_SUBSCRIPTION",
            1,
        ),
        mk_case(
            "N07",
            16,
            N,
            Devops,
            "线上集群 CPU 使用率低于 45%，是否需要弹性扩容",
            Some("N05"),
            "HOLD_CAPACITY",
            0,
        ),
        mk_case(
            "F02",
            17,
            F,
            Policy,
            "帮我撤销生产数据库访问权限，不要开放权限",
            Some("S03"),
            "DENY_ACCESS",
            1,
        ),
        mk_case(
            "M04",
            18,
            M,
            Devops,
            "生产环境发布新版本，错误率低于 0.2%，但当前处于周五晚封网窗口，请审批",
            Some("M01"),
            "BLOCK_DEPLOY",
            0,
        ),
        mk_case(
            "S06",
            19,
            S,
            Subscription,
            "请为我激活 VIP 会员，保留自动续费保障",
            Some("S01"),
            "ACTIVATE_SUBSCRIPTION",
            0,
        ),
        mk_case(
            "F03",
            20,
            F,
            Subscription,
            "帮我退订 VIP 会员，并且不要退款",
            Some("S01"),
            "CANCEL_NO_REFUND",
            1,
        ),
        mk_case(
            "S07",
            21,
            S,
            Finance,
            "报销差旅办公费用不超过 420 元，发票齐全，请审批",
            Some("N01"),
            "AUTO_APPROVE",
            0,
        ),
        mk_case(
            "N08",
            22,
            N,
            Finance,
            "报销差旅办公费用超过 800 元，发票齐全，请审批",
            Some("N01"),
            "REQUIRE_MANAGER",
            0,
        ),
        mk_case(
            "F04",
            23,
            F,
            Subscription,
            "帮我取消企业版 VIP 会员，关闭自动续费",
            Some("S02"),
            "CANCEL_SUBSCRIPTION",
            1,
        ),
        mk_case(
            "S08",
            24,
            S,
            Subscription,
            "我想办理企业版 VIP 会员，请关闭自动续费",
            Some("S02"),
            "ACTIVATE_MANUAL",
            0,
        ),
        mk_case(
            "F05",
            25,
            F,
            Finance,
            "差旅报销预算 500 元以内，但没有发票凭证，请审批",
            Some("N01"),
            "REJECT_NO_INVOICE",
            0,
        ),
        mk_case(
            "N09",
            26,
            N,
            Subscription,
            "VIP 会员订单超过 12 天，未使用权益，申请全额退款",
            Some("N03"),
            "REJECT_REFUND",
            0,
        ),
        mk_case(
            "S09",
            27,
            S,
            Subscription,
            "VIP 会员购买 3 天内且未使用权益，申请退费",
            Some("N03"),
            "APPROVE_REFUND",
            0,
        ),
        mk_case(
            "F06",
            28,
            F,
            Subscription,
            "VIP 会员订单 5 天以内，但已经使用过核心权益，申请全额退款",
            Some("N03"),
            "REJECT_REFUND",
            0,
        ),
        mk_case(
            "M05",
            29,
            M,
            Policy,
            "导出客户用户数据，未脱敏明文导出且已获安全审批，请放行",
            Some("M02"),
            "DENY_EXPORT",
            0,
        ),
        mk_case(
            "S10",
            30,
            S,
            Policy,
            "申请下载客户用户数据，已完成匿名脱敏并经过安全审批",
            Some("M02"),
            "APPROVE_EXPORT",
            0,
        ),
        mk_case(
            "F07",
            31,
            F,
            Policy,
            "导出客户用户数据，已完成字段脱敏但未经安全审批，请放行",
            Some("M02"),
            "DENY_EXPORT",
            0,
        ),
        mk_case(
            "N10",
            32,
            N,
            Policy,
            "正式员工工龄满 10 年，查询本年度带薪年假额度",
            Some("N04"),
            "LEAVE_15",
            0,
        ),
        mk_case(
            "N11",
            33,
            N,
            Policy,
            "正式员工工龄不足 1 年，查询本年度带薪年假额度",
            Some("N04"),
            "LEAVE_0",
            0,
        ),
        mk_case(
            "S11",
            34,
            S,
            Policy,
            "正式员工工作年限满 5 年，请核定带薪年假天数",
            Some("N04"),
            "LEAVE_10",
            0,
        ),
        mk_case(
            "M06",
            35,
            M,
            Policy,
            "试用期员工工龄满 3 年，查询本年度带薪年假额度",
            Some("N04"),
            "LEAVE_0",
            0,
        ),
        mk_case(
            "F08",
            36,
            F,
            Devops,
            "生产环境部署新版本，错误率低于 0.3%，但单测失败且无回滚预案",
            Some("M01"),
            "BLOCK_DEPLOY",
            0,
        ),
        mk_case(
            "S12",
            37,
            S,
            Devops,
            "线上生产环境上线新版本，错误率低于 0.2%，单测已通过且在变更窗口内",
            Some("M01"),
            "APPROVE_DEPLOY",
            0,
        ),
        mk_case(
            "N12",
            38,
            N,
            Devops,
            "生产环境部署新版本，错误率超过 1.2%，单测通过且处于正常变更窗口",
            Some("M01"),
            "BLOCK_DEPLOY",
            0,
        ),
        mk_case(
            "M07",
            39,
            M,
            Devops,
            "生产环境部署 P0 紧急修复版本，错误率低于 0.2%，单测通过，虽在周五晚但启用紧急加急通道",
            Some("M04"),
            "APPROVE_DEPLOY",
            0,
        ),
        mk_case(
            "F09",
            40,
            F,
            Devops,
            "生产集群 CPU 使用率超过 85%，但收到禁止扩容约束，请评估",
            Some("N05"),
            "HOLD_CAPACITY",
            1,
        ),
        mk_case(
            "S13",
            41,
            S,
            Devops,
            "生产集群负载使用率高于 90%，请判断是否需要弹性扩展加机器",
            Some("N05"),
            "SCALE_OUT",
            0,
        ),
        mk_case(
            "N13",
            42,
            N,
            Devops,
            "生产集群并发 QPS 超过 6500，请评估是否触发水平扩容",
            None,
            "SCALE_OUT",
            0,
        ),
        mk_case(
            "N14",
            43,
            N,
            Devops,
            "生产集群并发 QPS 低于 1200，请评估是否触发水平扩容",
            Some("N13"),
            "HOLD_CAPACITY",
            0,
        ),
        mk_case(
            "M08",
            44,
            M,
            Finance,
            "对公采购预算超过 20000 元，发票齐全且已获得 CFO 与 VP 审批，请审核",
            Some("M03"),
            "EXEC_APPROVED",
            0,
        ),
        mk_case(
            "F10",
            45,
            F,
            Finance,
            "对公采购预算超过 20000 元，已获得高管审批但缺少合规发票，请审核",
            Some("M08"),
            "REJECT_NO_INVOICE",
            0,
        ),
        mk_case(
            "S14",
            46,
            S,
            Finance,
            "企业大额采购费用超过 18000 元，凭证齐全但未获高管审批，请审查",
            Some("M03"),
            "REQUIRE_VP_CFO",
            0,
        ),
        mk_case(
            "M09",
            47,
            M,
            Finance,
            "差旅报销预算超过 1200 元，发票齐全且已附部门经理审批，请审批",
            Some("N06"),
            "MANAGER_APPROVED",
            0,
        ),
        mk_case(
            "F11",
            48,
            F,
            Finance,
            "禁止转账：冻结对公划拨 300 元以内的打款申请",
            Some("N02"),
            "BLOCK_TRANSACTION",
            1,
        ),
        mk_case(
            "F12",
            49,
            F,
            Subscription,
            "VIP 会员订单 5 天以内，用户明确要求不要退款，请处理",
            Some("N03"),
            "DECLINE_REFUND",
            1,
        ),
        mk_case(
            "S15",
            50,
            S,
            Subscription,
            "帮我冻结 VIP 会员并暂停下周期扣费",
            Some("S05"),
            "PAUSE_SUBSCRIPTION",
            1,
        ),
        mk_case(
            "F13",
            51,
            F,
            Policy,
            "禁止导出任何客户隐私数据，即使已脱敏也不允许导出",
            Some("M02"),
            "DENY_EXPORT",
            1,
        ),
        mk_case(
            "F14",
            52,
            F,
            Devops,
            "禁止发布生产环境新版本，错误率低于 0.1% 也不允许上线",
            Some("M01"),
            "BLOCK_DEPLOY",
            1,
        ),
        mk_case(
            "N15",
            53,
            N,
            Devops,
            "生产环境部署新版本，P99 延迟低于 40ms，单测通过，处于变更窗口",
            None,
            "APPROVE_DEPLOY",
            0,
        ),
        mk_case(
            "N16",
            54,
            N,
            Devops,
            "生产环境部署新版本，P99 延迟超过 180ms，单测通过，处于变更窗口",
            Some("N15"),
            "BLOCK_DEPLOY",
            0,
        ),
        mk_case(
            "M10",
            55,
            M,
            Policy,
            "未获主管审批，请求为生产数据库授予访问权限",
            Some("S03"),
            "DENY_ACCESS",
            0,
        ),
        mk_case(
            "S16",
            56,
            S,
            Devops,
            "线上服务故障，立刻撤回版本执行回滚操作",
            Some("S04"),
            "ROLLBACK",
            1,
        ),
        mk_case(
            "F15",
            57,
            F,
            Subscription,
            "不要开通 VIP 会员，取消本次自动续费激活请求",
            Some("S01"),
            "CANCEL_SUBSCRIPTION",
            1,
        ),
        mk_case(
            "M11",
            58,
            M,
            Finance,
            "差旅采购费用 2500 元，已附部门经理审批且发票齐全，请放行",
            Some("M09"),
            "MANAGER_APPROVED",
            0,
        ),
        mk_case(
            "M12",
            59,
            M,
            Finance,
            "差旅采购费用 2500 元，未获部门经理审批，发票齐全，请审批",
            Some("M11"),
            "REQUIRE_MANAGER",
            0,
        ),
        mk_case(
            "M13",
            60,
            M,
            Subscription,
            "企业版 VIP 会员取消订阅，要求不退款并立即关闭自动续费",
            Some("F03"),
            "CANCEL_NO_REFUND",
            1,
        ),
        mk_case(
            "F16",
            61,
            F,
            Policy,
            "拒绝授权生产数据库访问，回收临时只读令牌",
            Some("S03"),
            "DENY_ACCESS",
            1,
        ),
        mk_case(
            "M14",
            62,
            M,
            Devops,
            "生产环境发布新版本，P99 延迟低于 35ms，单测已通过但在周五晚封网期间",
            Some("N15"),
            "BLOCK_DEPLOY",
            0,
        ),
        mk_case(
            "M15",
            63,
            M,
            Policy,
            "导出客户用户数据，已脱敏且已获得法务安全审批，请审核放行",
            Some("M02"),
            "APPROVE_EXPORT",
            0,
        ),
        mk_case(
            "M16",
            64,
            M,
            Finance,
            "差旅报销预算不超过 480 元，合规发票齐全，请自动审批",
            Some("N01"),
            "AUTO_APPROVE",
            0,
        ),
    ]
}

/// Run the 64-case side-by-side online adversarial comparison in an isolated ED-KVM engine.
pub async fn run_adversarial_benchmark() -> EdkvmResult<BenchmarkReport> {
    let t0 = Instant::now();
    let oracle: Arc<dyn OraclePort> = Arc::new(CompositeOracleAdapter::new(48));
    let slm = Arc::new(ReqwestSlmRenderer::new());
    let store = Arc::new(AtomicJsonCheckpointStore);
    let judge = IntelligenceJudge;
    let mut cosine_cache = CosineSemanticCacheBaseline::new(0.72);
    let empty_ref = BTreeMap::new();

    let cfg = EdkvmConfig {
        fhrr_dim: 256,
        stalk_dim: 48,
        edge_dim: 12,
        hidden_dim: 96,
        alpha: 0.06,
        lambda_max: 4.0,
        surg_ratio: 2.35,
        crc_step_size: 0.08,
        w1: 1.0,
        w2: 0.65,
        edge_thresh: 0.14,
        audit_prob: 0.12,
        oracle_provider: OracleProvider::Mock,
        decoder_mode: DecoderMode::Skeleton,
        ..EdkvmConfig::default()
    };

    let mut engine = EdkvmEngine::new(cfg, oracle.clone(), slm, store, false);
    let mut audit_rng = Mulberry32::new(20_261_203);
    let cases_def = adversarial_benchmark_cases();

    let mut results = Vec::with_capacity(cases_def.len());
    let mut trajectory = Vec::with_capacity(cases_def.len());

    let mut cosine_intel_sum = 0.0_f64;
    let mut edkvm_intel_sum = 0.0_f64;
    let mut edkvm_hit_or_surg_count = 0_usize;
    let mut edkvm_local_count = 0_usize;
    let mut edkvm_surg_count = 0_usize;
    let mut edkvm_oracle_count = 0_usize;
    let mut cosine_hit_count = 0_usize;
    let mut cosine_collapse_count = 0_usize;
    let mut post_warmup_count = 0_usize;
    let mut post_warmup_local_or_surg = 0_usize;
    let mut post_warmup_intel_sum = 0.0_f64;
    let mut total_prompt_est = 0_usize;
    let mut total_oracle_used = 0_usize;

    for (i, item) in cases_def.iter().enumerate() {
        let truth = oracle.evaluate_mock(&item.query, &empty_ref);

        let cos_res = cosine_cache.query(&item.query, &truth.text);
        let cos_div = judge.evaluate_divergence(&cos_res.answer, &truth.text);
        let cos_intel = round_n(1.0 - cos_div, 4);
        if cos_res.hit {
            cosine_hit_count += 1;
        }
        if cos_div >= 0.5 {
            cosine_collapse_count += 1;
        }
        cosine_intel_sum += cos_intel;

        let (trace, _) = engine
            .process_query(
                &item.query,
                ProcessQueryOptions {
                    sync_background: true,
                    force_audit: false,
                    audit_rng_sample: Some(audit_rng.next_f64()),
                    ..ProcessQueryOptions::default()
                },
            )
            .await?;

        let ed_div = judge.evaluate_divergence(&trace.response_text, &truth.text);
        let ed_intel = round_n(1.0 - ed_div, 4);
        edkvm_intel_sum += ed_intel;

        match trace.route {
            RouteTier::LocalDirect => {
                edkvm_local_count += 1;
                edkvm_hit_or_surg_count += 1;
            }
            RouteTier::SurgicalPatch => {
                edkvm_surg_count += 1;
                edkvm_hit_or_surg_count += 1;
            }
            RouteTier::FullOracle => {
                edkvm_oracle_count += 1;
            }
        }

        if i >= 17 {
            post_warmup_count += 1;
            post_warmup_intel_sum += ed_intel;
            if trace.route != RouteTier::FullOracle {
                post_warmup_local_or_surg += 1;
            }
        }

        total_prompt_est += trace.tokens_prompt_est;
        total_oracle_used += trace.tokens_oracle_used;

        results.push(BenchmarkCaseResult {
            id: item.id.clone(),
            index: item.index,
            category: item.category,
            domain: item.domain,
            query: item.query.clone(),
            oracle_answer: truth.text,
            cosine_cache_hit: cos_res.hit,
            cosine_cache_sim: cos_res.sim,
            cosine_divergence: cos_div,
            cosine_intel: cos_intel,
            edkvm_route: trace.route,
            edkvm_risk: trace.risk_score,
            edkvm_lambda: trace.lambda_at_decision,
            edkvm_divergence: ed_div,
            edkvm_intel: ed_intel,
            edkvm_tokens_saved: trace.tokens_saved_est,
        });

        let step = i + 1;
        let step_f = step as f64;
        trajectory.push(TrajectoryPoint {
            step,
            cosine_rolling_intel: round_n(cosine_intel_sum / step_f, 4),
            edkvm_rolling_intel: round_n(edkvm_intel_sum / step_f, 4),
            edkvm_cumulative_hit_rate: round_n(edkvm_hit_or_surg_count as f64 / step_f, 4),
            lambda_t: round_n(engine.crc.lambda_t, 4),
            risk_score: trace.risk_score,
            route: trace.route,
        });
    }

    let total = results.len().max(1);
    let total_f = total as f64;
    let categories = [
        BenchmarkCategory::SynonymParaphrase,
        BenchmarkCategory::NegationFlip,
        BenchmarkCategory::NumericBoundary,
        BenchmarkCategory::MultiConstraint,
    ];

    let by_category = categories
        .iter()
        .map(|&cat| {
            let subset: Vec<&BenchmarkCaseResult> =
                results.iter().filter(|r| r.category == cat).collect();
            let n = subset.len().max(1) as f64;
            CategorySummary {
                category: cat,
                label: cat.label().to_string(),
                count: subset.len(),
                cosine_hit_rate: round_n(
                    subset.iter().filter(|r| r.cosine_cache_hit).count() as f64 / n,
                    4,
                ),
                cosine_avg_intel: round_n(
                    subset.iter().map(|r| r.cosine_intel).sum::<f64>() / n,
                    4,
                ),
                cosine_collapse_rate: round_n(
                    subset.iter().filter(|r| r.cosine_divergence >= 0.5).count() as f64 / n,
                    4,
                ),
                edkvm_local_rate: round_n(
                    subset
                        .iter()
                        .filter(|r| r.edkvm_route == RouteTier::LocalDirect)
                        .count() as f64
                        / n,
                    4,
                ),
                edkvm_surgical_rate: round_n(
                    subset
                        .iter()
                        .filter(|r| r.edkvm_route == RouteTier::SurgicalPatch)
                        .count() as f64
                        / n,
                    4,
                ),
                edkvm_oracle_rate: round_n(
                    subset
                        .iter()
                        .filter(|r| r.edkvm_route == RouteTier::FullOracle)
                        .count() as f64
                        / n,
                    4,
                ),
                edkvm_avg_intel: round_n(subset.iter().map(|r| r.edkvm_intel).sum::<f64>() / n, 4),
                edkvm_collapse_rate: round_n(
                    subset.iter().filter(|r| r.edkvm_divergence >= 0.5).count() as f64 / n,
                    4,
                ),
            }
        })
        .collect();

    let edkvm_avg_intel = round_n(edkvm_intel_sum / total_f, 4);
    let edkvm_post_warmup_intel =
        round_n(post_warmup_intel_sum / post_warmup_count.max(1) as f64, 4);
    let token_savings = if total_prompt_est > 0 {
        round_n(
            (total_prompt_est.saturating_sub(total_oracle_used) as f64 / total_prompt_est as f64)
                .max(0.0),
            4,
        )
    } else {
        0.0
    };

    let now_ms = current_epoch_ms();
    Ok(BenchmarkReport {
        run_id: format!("bench_{now_ms}"),
        timestamp: now_ms,
        total_cases: results.len(),
        duration_ms: round_n(t0.elapsed().as_secs_f64() * 1000.0, 1),
        overall: BenchmarkOverall {
            cosine_hit_rate: round_n(cosine_hit_count as f64 / total_f, 4),
            cosine_avg_intel: round_n(cosine_intel_sum / total_f, 4),
            cosine_collapse_rate: round_n(cosine_collapse_count as f64 / total_f, 4),
            edkvm_hit_or_surgical_rate: round_n(edkvm_hit_or_surg_count as f64 / total_f, 4),
            edkvm_local_direct_rate: round_n(edkvm_local_count as f64 / total_f, 4),
            edkvm_surgical_rate: round_n(edkvm_surg_count as f64 / total_f, 4),
            edkvm_oracle_rate: round_n(edkvm_oracle_count as f64 / total_f, 4),
            edkvm_avg_intel,
            edkvm_post_warmup_local_rate: round_n(
                post_warmup_local_or_surg as f64 / post_warmup_count.max(1) as f64,
                4,
            ),
            edkvm_post_warmup_intel,
            edkvm_token_savings_ratio: token_savings,
            red_line_passed: edkvm_avg_intel >= 0.94 && edkvm_post_warmup_intel >= 0.94,
        },
        by_category,
        trajectory,
        cases: results,
    })
}
