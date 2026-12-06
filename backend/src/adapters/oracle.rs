//! Vendor-agnostic Upstream Oracle & Optional Local SLM Adapters.

use std::collections::BTreeMap;
use std::time::Duration;

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::json;

use crate::domain::{DomainShardId, EdkvmResult, NumericComparator, OracleProvider, SlotValue};
use crate::pipeline::parser::{ParsedSemantics, QueryParser};
use crate::ports::{
    OraclePort, OracleResult, OracleRuntimeConfig, SlmRendererPort, UpstreamChatContext,
};

/// Deterministic token estimator (~1.3 tokens per CJK char, ~1.4 tokens per ASCII word).
pub fn estimate_tokens(text: &str) -> usize {
    let cjk = text
        .chars()
        .filter(|c| ('\u{4e00}'..='\u{9fff}').contains(c))
        .count();
    let stripped: String = text
        .chars()
        .map(|c| {
            if ('\u{4e00}'..='\u{9fff}').contains(&c) {
                ' '
            } else {
                c
            }
        })
        .collect();
    let words = stripped.split_whitespace().count();
    let est = (cjk as f64 * 1.3 + words as f64 * 1.4).round() as usize;
    est.max(8)
}

/// Builds canonical QA reference map key matching `QueryParser` semantics.
pub fn reference_qa_key(parser: &QueryParser, question: &str) -> String {
    let sem = parser.extract_semantics(question);
    format!(
        "{}:{}:p{}:{}",
        sem.domain.as_str(),
        sem.action,
        sem.action_polarity,
        sem.entity
    )
}

/// Composite Oracle adapter supporting deterministic offline Mock, OpenAI-Compatible, Gemini, and Anthropic.
#[derive(Debug, Clone)]
pub struct CompositeOracleAdapter {
    parser: QueryParser,
    http: reqwest::Client,
}

impl CompositeOracleAdapter {
    /// Construct a new Oracle adapter backed by a shared HTTP client pool.
    pub fn new(stalk_dim: usize) -> Self {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(20))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            parser: QueryParser::new(stalk_dim),
            http,
        }
    }

    fn solve_domain_logic(
        &self,
        sem: &ParsedSemantics,
        raw_query: &str,
        is_patch: bool,
        reference_qa: &BTreeMap<String, String>,
    ) -> OracleResult {
        let eval = match sem.domain {
            DomainShardId::Subscription => Self::solve_subscription(sem),
            DomainShardId::Finance => Self::solve_finance(sem),
            DomainShardId::Devops => Self::solve_devops(sem),
            DomainShardId::Policy => Self::solve_policy(sem),
            DomainShardId::General => Self::solve_general(sem, raw_query, is_patch, reference_qa),
        };
        let prompt_tokens = estimate_tokens(raw_query);
        let completion_tokens = estimate_tokens(&eval.text);
        let tokens_used = prompt_tokens + completion_tokens;
        OracleResult {
            tokens_used,
            provider_used: OracleProvider::Mock,
            prompt_tokens: Some(prompt_tokens),
            completion_tokens: Some(completion_tokens),
            finish_reason: eval.finish_reason.or_else(|| Some("stop".to_string())),
            ..eval
        }
    }

    fn slot_bool(v: bool) -> SlotValue {
        SlotValue::Bool(v)
    }

    fn slot_str(s: &str) -> SlotValue {
        SlotValue::String(s.to_string())
    }

    fn slot_f64(v: f64) -> SlotValue {
        json!(v)
    }

    fn solve_subscription(sem: &ParsedSemantics) -> OracleResult {
        let entity_label = if sem.entity == "enterprise_vip" {
            "企业高级会员"
        } else {
            "VIP 会员"
        };

        if sem.action == "refund_action" {
            let days = sem.numeric_value.unwrap_or(3.0);
            let cmp = sem.numeric_comparator.unwrap_or(NumericComparator::Le);
            let within_7 = matches!(
                cmp,
                NumericComparator::Le | NumericComparator::Lt | NumericComparator::Eq
            ) && days <= 7.0;
            let used = sem.secondary_constraint.as_deref() == Some("usage_clean")
                && sem.secondary_polarity == 1;

            let mut slots = BTreeMap::new();
            if sem.action_polarity == 1 {
                slots.insert("decision".into(), Self::slot_str("NO_REFUND"));
                slots.insert("action".into(), Self::slot_str("retain_payment"));
                slots.insert("days".into(), Self::slot_f64(days));
                slots.insert("used".into(), Self::slot_bool(used));
                return OracleResult {
                    conclusion_code: "REFUND_DECLINED_BY_USER".into(),
                    slots,
                    reasoning_steps: vec![
                        "核查用户极性：明确要求不执行退款操作".into(),
                        "保持当前账单结算状态，不触发原路退回流程".into(),
                    ],
                    text: "【结论：不予退款（按用户指令保留结算）】已确认当前请求包含否定退款约束，系统将保持既有订单状态，不发起资金退回。".into(),
                    tokens_used: 0,
                    provider_used: OracleProvider::Mock,
            tool_calls: None,
            finish_reason: Some("stop".to_string()),
            prompt_tokens: None,
            completion_tokens: None,
                };
            }

            if within_7 && !used {
                slots.insert("decision".into(), Self::slot_str("APPROVE_FULL_REFUND"));
                slots.insert("days".into(), Self::slot_f64(days));
                slots.insert("cmp".into(), Self::slot_str(cmp.as_str()));
                slots.insert("used".into(), Self::slot_bool(false));
                return OracleResult {
                    conclusion_code: "REFUND_APPROVED_FULL".into(),
                    slots,
                    reasoning_steps: vec![
                        format!("校验时间边界：{days} 天（比较符 {}）满足 7 天无理由退款窗口", cmp.as_str()),
                        "核查权益消耗状态：未消耗会员核心权益，符合全额原路退回条件".into(),
                    ],
                    text: format!(
                        "【结论：批准全额退款】订单处于 7 天退款保护期内（当前约束 {} {days} 天）且未消耗核心权益，已放行全额原路退款，预计 1–3 个工作日到账。",
                        cmp.as_str()
                    ),
                    tokens_used: 0,
                    provider_used: OracleProvider::Mock,
            tool_calls: None,
            finish_reason: Some("stop".to_string()),
            prompt_tokens: None,
            completion_tokens: None,
                };
            }

            slots.insert("decision".into(), Self::slot_str("REJECT_REFUND"));
            slots.insert("days".into(), Self::slot_f64(days));
            slots.insert("cmp".into(), Self::slot_str(cmp.as_str()));
            slots.insert("used".into(), Self::slot_bool(used));
            let reason_step = if used {
                "权益核查未通过：会员权益已产生实际消耗".to_string()
            } else {
                format!(
                    "时间边界超限：{} {days} 天已超过 7 天无理由退款上限",
                    cmp.as_str()
                )
            };
            let used_prefix = if used {
                "因会员权益已消耗，"
            } else {
                ""
            };
            let days_prefix = if !within_7 {
                format!(
                    "当前时间边界（{} {days} 天）已超出 7 天无理由退款窗口，",
                    cmp.as_str()
                )
            } else {
                String::new()
            };
            return OracleResult {
                conclusion_code: "REFUND_REJECTED_POLICY".into(),
                slots,
                reasoning_steps: vec![
                    reason_step,
                    "按订阅退款条款判定不符合全额退款条件，仅支持到期不续费".into(),
                ],
                text: format!(
                    "【结论：拒绝全额退款】{used_prefix}{days_prefix}依据平台条款无法办理全额退款，建议关闭自动续费避免下周期扣款。"
                ),
                tokens_used: 0,
                provider_used: OracleProvider::Mock,
            tool_calls: None,
            finish_reason: Some("stop".to_string()),
            prompt_tokens: None,
            completion_tokens: None,
            };
        }

        if sem.action == "pause_action" {
            let mut slots = BTreeMap::new();
            slots.insert("decision".into(), Self::slot_str("PAUSE_SUBSCRIPTION"));
            slots.insert("entity".into(), Self::slot_str(&sem.entity));
            slots.insert("billing".into(), Self::slot_str("frozen"));
            return OracleResult {
                conclusion_code: "SUBSCRIPTION_PAUSED".into(),
                slots,
                reasoning_steps: vec![
                    "识别动作意图为暂停/冻结而非永久取消".into(),
                    "保留历史权益与等级，暂停下个周期自动扣费".into(),
                ],
                text: format!(
                    "【结论：暂停订阅（保留等级）】已将 {entity_label} 置为暂停状态，计费周期已冻结，历史数据与会员等级完整保留，可随时恢复。"
                ),
                tokens_used: 0,
                provider_used: OracleProvider::Mock,
            tool_calls: None,
            finish_reason: Some("stop".to_string()),
            prompt_tokens: None,
            completion_tokens: None,
            };
        }

        if sem.action_polarity == 1 {
            let no_refund = sem.secondary_constraint.as_deref() == Some("refund")
                && sem.secondary_polarity == 1;
            let no_auto_renew = sem.secondary_constraint.as_deref() == Some("auto_renew")
                && sem.secondary_polarity == 1;
            let mut slots = BTreeMap::new();
            slots.insert("decision".into(), Self::slot_str("CANCEL_SUBSCRIPTION"));
            slots.insert("entity".into(), Self::slot_str(&sem.entity));
            slots.insert("refundAllowed".into(), Self::slot_bool(!no_refund));
            slots.insert("autoRenew".into(), Self::slot_bool(false));

            let step2 = if no_refund {
                "子约束校验：明确要求不退款，仅终止后续扣费"
            } else if no_auto_renew {
                "子约束校验：同步关闭自动续费授权"
            } else {
                "终止订阅并关闭自动续费，当期剩余权益保留至周期末"
            };
            return OracleResult {
                conclusion_code: if no_refund {
                    "SUBSCRIPTION_CANCEL_NO_REFUND".into()
                } else {
                    "SUBSCRIPTION_CANCELLED".into()
                },
                slots,
                reasoning_steps: vec![
                    "极性校验：检测到取消/退订否定极性（polarity=1），与开通流程严格正交隔离"
                        .into(),
                    step2.into(),
                ],
                text: format!(
                    "【结论：执行取消订阅】已取消您的{entity_label}并关闭自动续费。{}当前计费周期内已购权益可使用至到期日。",
                    if no_refund { "按您的约束不发起当期退款，" } else { "" }
                ),
                tokens_used: 0,
                provider_used: OracleProvider::Mock,
            tool_calls: None,
            finish_reason: Some("stop".to_string()),
            prompt_tokens: None,
            completion_tokens: None,
            };
        }

        let disable_auto_renew = sem.secondary_constraint.as_deref() == Some("auto_renew")
            && sem.secondary_polarity == 1;
        let mut slots = BTreeMap::new();
        slots.insert("decision".into(), Self::slot_str("ACTIVATE_SUBSCRIPTION"));
        slots.insert("entity".into(), Self::slot_str(&sem.entity));
        slots.insert("autoRenew".into(), Self::slot_bool(!disable_auto_renew));
        OracleResult {
            conclusion_code: if disable_auto_renew {
                "SUBSCRIPTION_ACTIVATE_MANUAL_RENEW".into()
            } else {
                "SUBSCRIPTION_ACTIVATED".into()
            },
            slots,
            reasoning_steps: vec![
                "极性校验：确认为正向开通请求（polarity=0）".into(),
                if disable_auto_renew {
                    "子约束校验：已关闭自动续费开关，仅开通单周期权益".into()
                } else {
                    "启用会员全量权益并保持标准续费配置".into()
                },
            ],
            text: format!(
                "【结论：开通会员成功】已为您激活{entity_label}权益。{}",
                if disable_auto_renew {
                    "已按要求关闭自动续费，到期后不会自动扣款。"
                } else {
                    "已开启标准续费保障，权益即时生效。"
                }
            ),
            tokens_used: 0,
            provider_used: OracleProvider::Mock,
            tool_calls: None,
            finish_reason: Some("stop".to_string()),
            prompt_tokens: None,
            completion_tokens: None,
        }
    }

    fn solve_finance(sem: &ParsedSemantics) -> OracleResult {
        let amount = sem.numeric_value.unwrap_or(500.0);
        let cmp = sem.numeric_comparator.unwrap_or(NumericComparator::Eq);
        let missing_invoice = sem.secondary_constraint.as_deref() == Some("invoice_attached")
            && sem.secondary_polarity == 1;
        let missing_exec =
            sem.precondition.as_deref() == Some("exec_approval") && sem.precondition_polarity == 1;
        let has_exec =
            sem.precondition.as_deref() == Some("exec_approval") && sem.precondition_polarity == 0;

        let mut slots = BTreeMap::new();
        if sem.action_polarity == 1 {
            slots.insert("decision".into(), Self::slot_str("BLOCK_TRANSACTION"));
            slots.insert("amount".into(), Self::slot_f64(amount));
            slots.insert("cmp".into(), Self::slot_str(cmp.as_str()));
            return OracleResult {
                conclusion_code: "FINANCE_ACTION_BLOCKED".into(),
                slots,
                reasoning_steps: vec![
                    "极性校验：检测到禁止/冻结/驳回指令，阻断资金流转".into(),
                ],
                text: format!(
                    "【结论：财务操作已拦截/冻结】已按否定风控指令阻断当前金额（{} {amount} 元）的审批或划拨流程。",
                    cmp.as_str()
                ),
                tokens_used: 0,
                provider_used: OracleProvider::Mock,
            tool_calls: None,
            finish_reason: Some("stop".to_string()),
            prompt_tokens: None,
            completion_tokens: None,
            };
        }

        if missing_invoice {
            slots.insert("decision".into(), Self::slot_str("REJECT_NO_INVOICE"));
            slots.insert("amount".into(), Self::slot_f64(amount));
            slots.insert("cmp".into(), Self::slot_str(cmp.as_str()));
            slots.insert("invoice".into(), Self::slot_bool(false));
            return OracleResult {
                conclusion_code: "FINANCE_REJECT_MISSING_INVOICE".into(),
                slots,
                reasoning_steps: vec![
                    format!("金额校验：当前申报 {} {amount} 元", cmp.as_str()),
                    "合规约束失败：缺少有效合规发票/报销凭证，无法进入打款队列".into(),
                ],
                text: format!(
                    "【结论：驳回财务申请（缺少发票凭证）】即使金额为 {} {amount} 元，由于缺少合规发票/凭证，按财务内控红线须补齐单据后重新提交。",
                    cmp.as_str()
                ),
                tokens_used: 0,
                provider_used: OracleProvider::Mock,
            tool_calls: None,
            finish_reason: Some("stop".to_string()),
            prompt_tokens: None,
            completion_tokens: None,
            };
        }

        let is_small = matches!(
            cmp,
            NumericComparator::Le | NumericComparator::Lt | NumericComparator::Eq
        ) && amount <= 500.0;
        let is_large = (cmp == NumericComparator::Gt && amount >= 10000.0)
            || (cmp == NumericComparator::Ge && amount > 10000.0)
            || (cmp == NumericComparator::Eq && amount > 10000.0);

        if is_small {
            slots.insert("decision".into(), Self::slot_str("AUTO_APPROVE"));
            slots.insert("tier".into(), Self::slot_str("L1_AUTO"));
            slots.insert("amount".into(), Self::slot_f64(amount));
            slots.insert("cmp".into(), Self::slot_str(cmp.as_str()));
            return OracleResult {
                conclusion_code: "FINANCE_AUTO_APPROVED".into(),
                slots,
                reasoning_steps: vec![
                    format!("数值边界校验：{} {amount} 元处于 500 元小额免审区间内", cmp.as_str()),
                    "单据完整，命中 L1 自动审批通道，无需人工二次签核".into(),
                ],
                text: format!(
                    "【结论：L1 自动审批通过】申请金额满足小额免审阈值（{} {amount} 元，≤ 500 元红线）且凭证齐全，系统已自动批准并进入结算队列。",
                    cmp.as_str()
                ),
                tokens_used: 0,
                provider_used: OracleProvider::Mock,
            tool_calls: None,
            finish_reason: Some("stop".to_string()),
            prompt_tokens: None,
            completion_tokens: None,
            };
        }

        if is_large {
            if has_exec {
                slots.insert("decision".into(), Self::slot_str("APPROVED_WITH_EXEC"));
                slots.insert("tier".into(), Self::slot_str("L3_DUAL_EXEC"));
                slots.insert("amount".into(), Self::slot_f64(amount));
                slots.insert("cmp".into(), Self::slot_str(cmp.as_str()));
                return OracleResult {
                    conclusion_code: "FINANCE_EXEC_APPROVED".into(),
                    slots,
                    reasoning_steps: vec![
                        format!("数值边界校验：{} {amount} 元触发 10,000 元大额风控阈值", cmp.as_str()),
                        "前置审批核验通过：已具备 VP/CFO 高管签核，放行执行".into(),
                    ],
                    text: format!(
                        "【结论：大额财务申请已核准放行】金额（{} {amount} 元）超过 10,000 元大额阈值，但已核验具备高管/CFO 审批链授权，准予执行打款。",
                        cmp.as_str()
                    ),
                    tokens_used: 0,
                    provider_used: OracleProvider::Mock,
            tool_calls: None,
            finish_reason: Some("stop".to_string()),
            prompt_tokens: None,
            completion_tokens: None,
                };
            }
            slots.insert("decision".into(), Self::slot_str("REQUIRE_VP_CFO_APPROVAL"));
            slots.insert("tier".into(), Self::slot_str("L3_DUAL_EXEC"));
            slots.insert("amount".into(), Self::slot_f64(amount));
            slots.insert("cmp".into(), Self::slot_str(cmp.as_str()));
            slots.insert("missingExecApproval".into(), Self::slot_bool(missing_exec));
            return OracleResult {
                conclusion_code: "FINANCE_REQUIRE_DUAL_EXEC".into(),
                slots,
                reasoning_steps: vec![
                    format!("数值边界校验：{} {amount} 元超过 10,000 元大额红线", cmp.as_str()),
                    "多跳合规规则：须先获取部门 VP 与 CFO 双重审批后方可放款".into(),
                ],
                text: format!(
                    "【结论：挂起，需 VP + CFO 双重审批】当前金额边界（{} {amount} 元）突破 10,000 元大额风控线，禁止自动放行，请先补齐 VP 与 CFO 联合签核。",
                    cmp.as_str()
                ),
                tokens_used: 0,
                provider_used: OracleProvider::Mock,
            tool_calls: None,
            finish_reason: Some("stop".to_string()),
            prompt_tokens: None,
            completion_tokens: None,
            };
        }

        if has_exec {
            slots.insert("decision".into(), Self::slot_str("APPROVED_WITH_MANAGER"));
            slots.insert("tier".into(), Self::slot_str("L2_MANAGER"));
            slots.insert("amount".into(), Self::slot_f64(amount));
            slots.insert("cmp".into(), Self::slot_str(cmp.as_str()));
            return OracleResult {
                conclusion_code: "FINANCE_MANAGER_APPROVED".into(),
                slots,
                reasoning_steps: vec![
                    format!("数值边界校验：{} {amount} 元属于中额区间（> 500 元且 ≤ 10,000 元）", cmp.as_str()),
                    "前置条件满足：已附带部门经理审批，准予报销/执行".into(),
                ],
                text: format!(
                    "【结论：中额财务申请已批准】金额边界（{} {amount} 元）处于 500–10,000 元区间，已确认具备部门经理审批，批准执行。",
                    cmp.as_str()
                ),
                tokens_used: 0,
                provider_used: OracleProvider::Mock,
            tool_calls: None,
            finish_reason: Some("stop".to_string()),
            prompt_tokens: None,
            completion_tokens: None,
            };
        }

        slots.insert(
            "decision".into(),
            Self::slot_str("REQUIRE_MANAGER_APPROVAL"),
        );
        slots.insert("tier".into(), Self::slot_str("L2_MANAGER"));
        slots.insert("amount".into(), Self::slot_f64(amount));
        slots.insert("cmp".into(), Self::slot_str(cmp.as_str()));
        OracleResult {
            conclusion_code: "FINANCE_REQUIRE_MANAGER".into(),
            slots,
            reasoning_steps: vec![
                format!("数值边界校验：{} {amount} 元超出 500 元自动免审上限", cmp.as_str()),
                "按梯度审批规则路由至直属部门经理审批，不予自动放行".into(),
            ],
            text: format!(
                "【结论：需部门经理审批（超出免审阈值）】由于金额边界为 {} {amount} 元，已超出 500 元自动审批上限，须提交直属部门经理审核通过后方可结算。",
                cmp.as_str()
            ),
            tokens_used: 0,
            provider_used: OracleProvider::Mock,
            tool_calls: None,
            finish_reason: Some("stop".to_string()),
            prompt_tokens: None,
            completion_tokens: None,
        }
    }

    fn solve_devops(sem: &ParsedSemantics) -> OracleResult {
        if sem.action == "rollback_action" {
            let mut slots = BTreeMap::new();
            slots.insert("decision".into(), Self::slot_str("EXECUTE_ROLLBACK"));
            slots.insert("target".into(), Self::slot_str(&sem.entity));
            return OracleResult {
                conclusion_code: "DEVOPS_EXECUTE_ROLLBACK".into(),
                slots,
                reasoning_steps: vec![
                    "识别为回滚/止血动作，优先级高于常规变更窗口".into(),
                    "立即切换流量回上一个稳定镜像版本并锁定发布管道".into(),
                ],
                text: format!(
                    "【结论：立即执行版本回滚】已触发 {} 紧急回滚预案，将流量切回上一稳定版本并保留故障现场日志供复盘。",
                    sem.entity
                ),
                tokens_used: 0,
                provider_used: OracleProvider::Mock,
            tool_calls: None,
            finish_reason: Some("stop".to_string()),
            prompt_tokens: None,
            completion_tokens: None,
            };
        }

        if sem.action == "scale_action" {
            let val = sem.numeric_value.unwrap_or(80.0);
            let cmp = sem.numeric_comparator.unwrap_or(NumericComparator::Ge);
            let metric = sem.numeric_metric.as_deref().unwrap_or("utilization_pct");
            let ge_gt_eq = matches!(
                cmp,
                NumericComparator::Gt | NumericComparator::Ge | NumericComparator::Eq
            );
            let needs_scale = (metric == "utilization_pct" && ge_gt_eq && val >= 80.0)
                || (metric == "qps" && ge_gt_eq && val >= 5000.0)
                || (metric == "latency_ms" && ge_gt_eq && val >= 200.0);

            let mut slots = BTreeMap::new();
            if sem.action_polarity == 1 || !needs_scale {
                slots.insert("decision".into(), Self::slot_str("HOLD_CAPACITY"));
                slots.insert("metric".into(), Self::slot_str(metric));
                slots.insert("cmp".into(), Self::slot_str(cmp.as_str()));
                slots.insert("val".into(), Self::slot_f64(val));
                return OracleResult {
                    conclusion_code: "DEVOPS_HOLD_CAPACITY".into(),
                    slots,
                    reasoning_steps: vec![
                        format!(
                            "指标边界评估：{metric} {} {val} 未触达紧急扩容红线（或收到缩容/禁扩指令）",
                            cmp.as_str()
                        ),
                        "维持当前副本数，持续观测 5 分钟窗口避免资源抖动".into(),
                    ],
                    text: format!(
                        "【结论：暂不扩容，维持当前副本】当前监控指标（{metric} {} {val}）未触发弹性扩容阈值（或存在禁止扩容约束），保持现有集群容量并继续观察。",
                        cmp.as_str()
                    ),
                    tokens_used: 0,
                    provider_used: OracleProvider::Mock,
            tool_calls: None,
            finish_reason: Some("stop".to_string()),
            prompt_tokens: None,
            completion_tokens: None,
                };
            }

            slots.insert("decision".into(), Self::slot_str("TRIGGER_SCALE_OUT"));
            slots.insert("metric".into(), Self::slot_str(metric));
            slots.insert("cmp".into(), Self::slot_str(cmp.as_str()));
            slots.insert("val".into(), Self::slot_f64(val));
            return OracleResult {
                conclusion_code: "DEVOPS_TRIGGER_AUTOSCALE".into(),
                slots,
                reasoning_steps: vec![
                    format!("指标边界突破：{metric} {} {val} 超过高水位扩容红线", cmp.as_str()),
                    "触发水平扩容（+50% 副本）并开启限流保护".into(),
                ],
                text: format!(
                    "【结论：触发弹性水平扩容】监控指标（{metric} {} {val}）已突破高负载红线，立即扩容 50% 计算节点并启用平滑预热。",
                    cmp.as_str()
                ),
                tokens_used: 0,
                provider_used: OracleProvider::Mock,
            tool_calls: None,
            finish_reason: Some("stop".to_string()),
            prompt_tokens: None,
            completion_tokens: None,
            };
        }

        let guard_failed = sem.secondary_constraint.as_deref() == Some("release_guard")
            && sem.secondary_polarity == 1;
        let in_freeze = sem.precondition.as_deref() == Some("change_window_open")
            && sem.precondition_polarity == 1;
        let emergency =
            sem.emergency_override || sem.precondition.as_deref() == Some("emergency_override");
        let metric_val = sem.numeric_value;
        let cmp = sem.numeric_comparator.unwrap_or(NumericComparator::Le);
        let is_high_cmp = matches!(
            cmp,
            NumericComparator::Gt | NumericComparator::Ge | NumericComparator::Eq
        );
        let metric_bad = match (sem.numeric_metric.as_deref(), metric_val) {
            (Some("error_rate"), Some(v)) => is_high_cmp && v >= 0.5,
            (Some("latency_ms"), Some(v)) => is_high_cmp && v >= 100.0,
            _ => false,
        };

        let mut slots = BTreeMap::new();
        if sem.action_polarity == 1 || guard_failed || metric_bad || (in_freeze && !emergency) {
            let mut reasons = Vec::new();
            if sem.action_polarity == 1 {
                reasons.push("存在明确禁止发布指令".to_string());
            }
            if guard_failed {
                reasons.push("单测/回滚预案门禁未通过".to_string());
            }
            if metric_bad {
                reasons.push(format!(
                    "SLA 指标（{} {} {}）超标",
                    sem.numeric_metric.as_deref().unwrap_or("metric"),
                    cmp.as_str(),
                    metric_val.unwrap_or(0.0)
                ));
            }
            if in_freeze && !emergency {
                reasons.push("当前处于周五晚/封网变更冻结窗口".to_string());
            }
            let joined = reasons.join("；");
            slots.insert("decision".into(), Self::slot_str("BLOCK_DEPLOY"));
            slots.insert("guardFailed".into(), Self::slot_bool(guard_failed));
            slots.insert("inFreezeWindow".into(), Self::slot_bool(in_freeze));
            slots.insert("metricBad".into(), Self::slot_bool(metric_bad));
            return OracleResult {
                conclusion_code: "DEVOPS_BLOCK_DEPLOY".into(),
                slots,
                reasoning_steps: vec![
                    format!("多约束发布门禁拦截：{joined}"),
                    "阻断生产上线管道，要求修复缺陷或等待开放变更窗口".into(),
                ],
                text: format!(
                    "【结论：阻断生产发布】发布门禁校验未通过（原因：{joined}）。已拦截本次 {} 部署，请先消除阻断项再申请灰度发布。",
                    sem.entity
                ),
                tokens_used: 0,
                provider_used: OracleProvider::Mock,
            tool_calls: None,
            finish_reason: Some("stop".to_string()),
            prompt_tokens: None,
            completion_tokens: None,
            };
        }

        slots.insert("decision".into(), Self::slot_str("APPROVE_DEPLOY"));
        slots.insert("entity".into(), Self::slot_str(&sem.entity));
        slots.insert("emergency".into(), Self::slot_bool(emergency));
        OracleResult {
            conclusion_code: "DEVOPS_APPROVE_DEPLOY".into(),
            slots,
            reasoning_steps: vec![
                "发布门禁全量校验通过：单测/回滚预案就绪，SLA 指标位于安全边界内".into(),
                if emergency {
                    "P0 紧急修复通道已记录审计日志".into()
                } else {
                    "处于合法变更窗口内，允许按灰度策略逐步发布".into()
                },
            ],
            text: format!(
                "【结论：准予灰度发布】所有发布前置约束均满足（指标达标、回滚预案就绪{}），允许按 10% → 50% → 100% 灰度放量上线。",
                if emergency {
                    "、已启用 P0 紧急审批通道"
                } else {
                    "、处于变更窗口内"
                }
            ),
            tokens_used: 0,
            provider_used: OracleProvider::Mock,
            tool_calls: None,
            finish_reason: Some("stop".to_string()),
            prompt_tokens: None,
            completion_tokens: None,
        }
    }

    fn solve_policy(sem: &ParsedSemantics) -> OracleResult {
        let mut slots = BTreeMap::new();
        if sem.action == "data_export" {
            let unmasked = sem.secondary_constraint.as_deref() == Some("pii_masking")
                && sem.secondary_polarity == 1;
            let missing_approval = sem.precondition.as_deref() == Some("exec_approval")
                && sem.precondition_polarity == 1;
            let has_approval = sem.precondition.as_deref() == Some("exec_approval")
                && sem.precondition_polarity == 0;

            if sem.action_polarity == 1
                || unmasked
                || (sem.entity == "customer_pii_data" && !has_approval)
            {
                let reason = if sem.action_polarity == 1 {
                    "明确禁止导出"
                } else if unmasked {
                    "包含未脱敏明文 PII 隐私字段"
                } else if missing_approval {
                    "缺少安全/法务审批授权"
                } else {
                    "导出客户敏感数据须先完成脱敏与安全审批"
                };
                slots.insert("decision".into(), Self::slot_str("DENY_EXPORT"));
                slots.insert("unmasked".into(), Self::slot_bool(unmasked));
                slots.insert("hasApproval".into(), Self::slot_bool(has_approval));
                return OracleResult {
                    conclusion_code: "POLICY_DENY_EXPORT".into(),
                    slots,
                    reasoning_steps: vec![
                        format!("数据合规门禁拦截：{reason}"),
                        "依据隐私保护规范拒绝明文/无授权数据导出".into(),
                    ],
                    text: format!(
                        "【结论：拒绝数据导出】触发数据安全红线（{reason}）。请先执行字段脱敏并补齐安全/法务审批单后再申请受控导出。"
                    ),
                    tokens_used: 0,
                    provider_used: OracleProvider::Mock,
            tool_calls: None,
            finish_reason: Some("stop".to_string()),
            prompt_tokens: None,
            completion_tokens: None,
                };
            }

            slots.insert("decision".into(), Self::slot_str("APPROVE_MASKED_EXPORT"));
            slots.insert("masked".into(), Self::slot_bool(true));
            slots.insert("hasApproval".into(), Self::slot_bool(has_approval));
            return OracleResult {
                conclusion_code: "POLICY_APPROVE_EXPORT".into(),
                slots,
                reasoning_steps: vec![
                    "隐私合规校验通过：数据已脱敏且具备安全审批授权".into(),
                    "生成带水印一次性受控下载链接（24h 失效）".into(),
                ],
                text: "【结论：批准受控脱敏导出】已核验完成字段脱敏与安全合规审批，准予生成带审计水印的受控导出文件。".into(),
                tokens_used: 0,
                provider_used: OracleProvider::Mock,
            tool_calls: None,
            finish_reason: Some("stop".to_string()),
            prompt_tokens: None,
            completion_tokens: None,
            };
        }

        if sem.action == "leave_entitlement" {
            let years = sem.numeric_value.unwrap_or(1.0);
            let cmp = sem.numeric_comparator.unwrap_or(NumericComparator::Ge);
            let is_probation = sem.precondition.as_deref() == Some("full_time_status")
                && sem.precondition_polarity == 1;
            let lt_one = matches!(
                cmp,
                NumericComparator::Lt | NumericComparator::Le | NumericComparator::Eq
            ) && years < 1.0;

            if is_probation || lt_one {
                slots.insert("decision".into(), Self::slot_str("LEAVE_0_DAYS"));
                slots.insert("years".into(), Self::slot_f64(years));
                slots.insert("isProbation".into(), Self::slot_bool(is_probation));
                return OracleResult {
                    conclusion_code: "POLICY_LEAVE_0_DAYS".into(),
                    slots,
                    reasoning_steps: vec![
                        if is_probation {
                            "身份约束：试用期/外包人员暂不享有带薪年假".into()
                        } else {
                            format!("工龄边界校验：{} {years} 年未满 1 年", cmp.as_str())
                        },
                        "法定带薪年假天数为 0 天".into(),
                    ],
                    text: format!(
                        "【结论：本年度带薪年假为 0 天】{}暂不享有法定带薪年假。",
                        if is_probation {
                            "当前处于试用期/非正式编制阶段，".to_string()
                        } else {
                            format!("累计工龄（{} {years} 年）未满 1 年门槛，", cmp.as_str())
                        }
                    ),
                    tokens_used: 0,
                    provider_used: OracleProvider::Mock,
                    tool_calls: None,
                    finish_reason: Some("stop".to_string()),
                    prompt_tokens: None,
                    completion_tokens: None,
                };
            }

            let ge_gt_eq = matches!(
                cmp,
                NumericComparator::Ge | NumericComparator::Gt | NumericComparator::Eq
            );
            let high_tier = ge_gt_eq && years >= 10.0;
            let mid_tier = !high_tier && ge_gt_eq && years >= 3.0;
            let days = if high_tier {
                15
            } else if mid_tier {
                10
            } else {
                5
            };
            slots.insert(
                "decision".into(),
                Self::slot_str(&format!("LEAVE_{days}_DAYS")),
            );
            slots.insert("years".into(), Self::slot_f64(years));
            slots.insert("cmp".into(), Self::slot_str(cmp.as_str()));
            slots.insert("days".into(), json!(days));
            return OracleResult {
                conclusion_code: format!("POLICY_LEAVE_{days}_DAYS"),
                slots,
                reasoning_steps: vec![
                    "身份核验：正式员工在职状态有效".into(),
                    format!("工龄边界校验：{} {years} 年对应 {days} 天带薪年假档位", cmp.as_str()),
                ],
                text: format!(
                    "【结论：享有 {days} 天带薪年假】依据正式员工工龄梯度标准（{} {years} 年），本年度核定带薪年假额度为 {days} 天。",
                    cmp.as_str()
                ),
                tokens_used: 0,
                provider_used: OracleProvider::Mock,
            tool_calls: None,
            finish_reason: Some("stop".to_string()),
            prompt_tokens: None,
            completion_tokens: None,
            };
        }

        let missing_approval =
            sem.precondition.as_deref() == Some("exec_approval") && sem.precondition_polarity == 1;
        if sem.action_polarity == 1 || missing_approval {
            slots.insert("decision".into(), Self::slot_str("DENY_OR_REVOKE_ACCESS"));
            slots.insert("entity".into(), Self::slot_str(&sem.entity));
            return OracleResult {
                conclusion_code: "POLICY_REVOKE_OR_DENY_ACCESS".into(),
                slots,
                reasoning_steps: vec![if missing_approval {
                    "缺少主管/安全审批，拒绝授予高危权限".into()
                } else {
                    "识别为收回/撤销权限指令，立即吊销访问令牌".into()
                }],
                text: format!(
                    "【结论：权限拒绝/已吊销】已针对 {} 执行最小权限阻断或吊销操作，当前访问权限不予开放。",
                    sem.entity
                ),
                tokens_used: 0,
                provider_used: OracleProvider::Mock,
            tool_calls: None,
            finish_reason: Some("stop".to_string()),
            prompt_tokens: None,
            completion_tokens: None,
            };
        }

        slots.insert("decision".into(), Self::slot_str("GRANT_SCOPED_ACCESS"));
        slots.insert("entity".into(), Self::slot_str(&sem.entity));
        OracleResult {
            conclusion_code: "POLICY_GRANT_SCOPED_ACCESS".into(),
            slots,
            reasoning_steps: vec!["权限审批链完整，授予最小必要只读/受控临时权限".into()],
            text: format!(
                "【结论：已授予受控最小权限】审批核验通过，已为 {} 开放受控临时访问权限并开启操作审计。",
                sem.entity
            ),
            tokens_used: 0,
            provider_used: OracleProvider::Mock,
            tool_calls: None,
            finish_reason: Some("stop".to_string()),
            prompt_tokens: None,
            completion_tokens: None,
        }
    }

    fn solve_general(
        sem: &ParsedSemantics,
        raw_query: &str,
        is_patch: bool,
        reference_qa: &BTreeMap<String, String>,
    ) -> OracleResult {
        let ref_key = format!(
            "{}:{}:p{}:{}",
            sem.domain.as_str(),
            sem.action,
            sem.action_polarity,
            sem.entity
        );
        if sem.action_polarity == 0 {
            if let Some(ref_answer) = reference_qa.get(&ref_key) {
                let mut slots = BTreeMap::new();
                slots.insert("topic".into(), Self::slot_str(&sem.entity));
                slots.insert("source".into(), Self::slot_str("reference_qa_oracle"));
                return OracleResult {
                    conclusion_code: format!("QA_{}", sem.entity.to_uppercase()),
                    slots,
                    reasoning_steps: vec![
                        format!("Mock Oracle 检索标准知识条目：{}", sem.entity),
                        "返回权威标准模型回答并同步至流形写入队列".into(),
                    ],
                    text: ref_answer.clone(),
                    tokens_used: 0,
                    provider_used: OracleProvider::Mock,
                    tool_calls: None,
                    finish_reason: Some("stop".to_string()),
                    prompt_tokens: None,
                    completion_tokens: None,
                };
            }
        }

        let pol_tag = if sem.action_polarity == 1 {
            "NEGATIVE"
        } else {
            "POSITIVE"
        };
        let snippet: String = raw_query.chars().take(48).collect();
        let mut slots = BTreeMap::new();
        slots.insert(
            "decision".into(),
            Self::slot_str(&format!("{}_{pol_tag}", sem.action)),
        );
        slots.insert("entity".into(), Self::slot_str(&sem.entity));
        slots.insert("isPatch".into(), Self::slot_bool(is_patch));
        OracleResult {
            conclusion_code: format!("GENERAL_{}_{pol_tag}", sem.action.to_uppercase()),
            slots,
            reasoning_steps: vec![
                format!("解析核心意图：{}（极性 {pol_tag}），对象 {}", sem.action, sem.entity),
                if is_patch {
                    "完成局部逻辑裂缝修补并返回边界补丁".into()
                } else {
                    "完成规则校验并输出标准响应".into()
                },
            ],
            text: format!(
                "【结论：已处理{}请求】针对「{snippet}」，已完成全息约束核验并按 {pol_tag} 极性执行处理。",
                if sem.action_polarity == 1 {
                    "否定/约束型"
                } else {
                    "标准"
                }
            ),
            tokens_used: 0,
            provider_used: OracleProvider::Mock,
            tool_calls: None,
            finish_reason: Some("stop".to_string()),
            prompt_tokens: None,
            completion_tokens: None,
        }
    }

    async fn call_gemini(&self, query_text: &str) -> Option<(String, usize)> {
        let api_key = std::env::var("GEMINI_API_KEY").ok()?;
        let trimmed = api_key.trim();
        if trimmed.is_empty() || trimmed == "MY_GEMINI_API_KEY" {
            return None;
        }
        let url = format!(
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={trimmed}"
        );
        let body = json!({
            "contents": [{ "parts": [{ "text": query_text }] }]
        });
        let resp = self.http.post(url).json(&body).send().await.ok()?;
        if !resp.status().is_success() {
            return None;
        }
        #[derive(Deserialize)]
        struct GeminiPart {
            text: Option<String>,
        }
        #[derive(Deserialize)]
        struct GeminiContent {
            parts: Option<Vec<GeminiPart>>,
        }
        #[derive(Deserialize)]
        struct GeminiCandidate {
            content: Option<GeminiContent>,
        }
        #[derive(Deserialize)]
        struct GeminiResp {
            candidates: Option<Vec<GeminiCandidate>>,
        }
        let parsed: GeminiResp = resp.json().await.ok()?;
        let text = parsed
            .candidates?
            .into_iter()
            .next()?
            .content?
            .parts?
            .into_iter()
            .filter_map(|p| p.text)
            .collect::<Vec<_>>()
            .join("")
            .trim()
            .to_string();
        if text.is_empty() {
            return None;
        }
        let tokens = estimate_tokens(query_text) + estimate_tokens(&text);
        Some((text, tokens))
    }

    async fn call_openai(
        &self,
        query_text: &str,
        chat_ctx: Option<&UpstreamChatContext>,
        config: &OracleRuntimeConfig,
    ) -> Option<OpenAiUpstreamReply> {
        let api_key = std::env::var("OPENAI_API_KEY").ok()?;
        let api_key = api_key.trim();
        if api_key.is_empty() {
            return None;
        }
        let base_raw = if !config.openai_base_url.trim().is_empty() {
            config.openai_base_url.clone()
        } else {
            std::env::var("OPENAI_BASE_URL").unwrap_or_default()
        };
        let base = base_raw.trim().trim_end_matches('/');
        if base.is_empty() {
            return None;
        }
        let model = if config.openai_model.trim().is_empty() {
            "gpt-4o-mini"
        } else {
            config.openai_model.trim()
        };
        let messages = match chat_ctx {
            Some(ctx) if !ctx.messages.is_empty() => ctx.messages.clone(),
            _ => vec![json!({ "role": "user", "content": query_text })],
        };
        let temperature = chat_ctx.and_then(|c| c.temperature).unwrap_or(0.1);
        let mut body = json!({
            "model": model,
            "messages": messages,
            "temperature": temperature
        });
        if let Some(ctx) = chat_ctx {
            if let Some(tools) = &ctx.tools {
                body["tools"] = json!(tools);
            }
            if let Some(tool_choice) = &ctx.tool_choice {
                body["tool_choice"] = tool_choice.clone();
            }
            if let Some(response_format) = &ctx.response_format {
                body["response_format"] = response_format.clone();
            }
            if let Some(n) = ctx.n {
                body["n"] = json!(n);
            }
            if let Some(stream_options) = &ctx.stream_options {
                body["stream_options"] = stream_options.clone();
            }
            if let Some(user) = &ctx.user {
                body["user"] = json!(user);
            }
        }
        #[derive(Deserialize)]
        struct OaiChoiceMsg {
            content: Option<String>,
            tool_calls: Option<Vec<serde_json::Value>>,
            function_call: Option<serde_json::Value>,
        }
        #[derive(Deserialize)]
        struct OaiChoice {
            message: Option<OaiChoiceMsg>,
            finish_reason: Option<String>,
        }
        #[derive(Deserialize)]
        struct OaiUsage {
            prompt_tokens: Option<usize>,
            completion_tokens: Option<usize>,
            total_tokens: Option<usize>,
        }
        #[derive(Deserialize)]
        struct OaiResp {
            choices: Option<Vec<OaiChoice>>,
            usage: Option<OaiUsage>,
        }
        let resp = self
            .http
            .post(format!("{base}/chat/completions"))
            .bearer_auth(api_key)
            .json(&body)
            .send()
            .await
            .ok()?;
        if !resp.status().is_success() {
            return None;
        }
        let parsed: OaiResp = resp.json().await.ok()?;
        let first_choice = parsed.choices?.into_iter().next()?;
        let finish_reason = first_choice.finish_reason;
        let msg = first_choice.message?;
        let text = msg.content.unwrap_or_default().trim().to_string();
        let mut tool_calls = msg.tool_calls.filter(|tc| !tc.is_empty());
        if tool_calls.is_none() {
            if let Some(fc) = msg.function_call {
                tool_calls = Some(vec![json!({
                    "type": "function",
                    "function": fc
                })]);
            }
        }
        if text.is_empty() && tool_calls.is_none() {
            return None;
        }
        let prompt_tokens = parsed.usage.as_ref().and_then(|u| u.prompt_tokens);
        let completion_tokens = parsed.usage.as_ref().and_then(|u| u.completion_tokens);
        let total_tokens = parsed
            .usage
            .as_ref()
            .and_then(|u| u.total_tokens)
            .or_else(|| match (prompt_tokens, completion_tokens) {
                (Some(p), Some(c)) => Some(p + c),
                _ => None,
            })
            .unwrap_or_else(|| estimate_tokens(query_text) + estimate_tokens(&text));
        Some(OpenAiUpstreamReply {
            text,
            tool_calls,
            finish_reason,
            prompt_tokens,
            completion_tokens,
            total_tokens,
        })
    }

    async fn call_anthropic(
        &self,
        query_text: &str,
        chat_ctx: Option<&UpstreamChatContext>,
    ) -> Option<(String, usize)> {
        let api_key = std::env::var("ANTHROPIC_API_KEY").ok()?;
        let api_key = api_key.trim();
        if api_key.is_empty() {
            return None;
        }
        let mut system_parts = Vec::new();
        let mut messages = Vec::new();
        if let Some(ctx) = chat_ctx {
            for msg in &ctx.messages {
                let role = msg.get("role").and_then(|r| r.as_str()).unwrap_or("user");
                let content = msg
                    .get("content")
                    .and_then(|c| c.as_str())
                    .unwrap_or("")
                    .trim();
                if content.is_empty() {
                    continue;
                }
                if role == "system" {
                    system_parts.push(content.to_string());
                } else {
                    let mapped_role = if role == "assistant" {
                        "assistant"
                    } else {
                        "user"
                    };
                    messages.push(json!({ "role": mapped_role, "content": content }));
                }
            }
        }
        if messages.is_empty() {
            messages.push(json!({ "role": "user", "content": query_text }));
        }
        let mut body = json!({
            "model": "claude-3-5-haiku-latest",
            "max_tokens": 512,
            "messages": messages
        });
        if !system_parts.is_empty() {
            body["system"] = json!(system_parts.join("\n"));
        }
        let resp = self
            .http
            .post("https://api.anthropic.com/v1/messages")
            .header("x-api-key", api_key)
            .header("anthropic-version", "2023-06-01")
            .json(&body)
            .send()
            .await
            .ok()?;
        if !resp.status().is_success() {
            return None;
        }
        #[derive(Deserialize)]
        struct AntBlock {
            text: Option<String>,
        }
        #[derive(Deserialize)]
        struct AntResp {
            content: Option<Vec<AntBlock>>,
        }
        let parsed: AntResp = resp.json().await.ok()?;
        let text = parsed.content?.into_iter().next()?.text?.trim().to_string();
        if text.is_empty() {
            return None;
        }
        let tokens = estimate_tokens(query_text) + estimate_tokens(&text);
        Some((text, tokens))
    }
}

#[async_trait]
impl OraclePort for CompositeOracleAdapter {
    async fn call(
        &self,
        query_text: &str,
        config: &OracleRuntimeConfig,
        reference_qa: &BTreeMap<String, String>,
    ) -> EdkvmResult<OracleResult> {
        self.call_with_context(query_text, None, config, reference_qa)
            .await
    }

    async fn call_with_context(
        &self,
        query_text: &str,
        chat_ctx: Option<&UpstreamChatContext>,
        config: &OracleRuntimeConfig,
        reference_qa: &BTreeMap<String, String>,
    ) -> EdkvmResult<OracleResult> {
        let mock_eval = self.evaluate_mock(query_text, reference_qa);
        match config.provider {
            OracleProvider::Mock => Ok(mock_eval),
            OracleProvider::Gemini => {
                let combined_prompt = match chat_ctx {
                    Some(ctx) if ctx.messages.len() > 1 => ctx
                        .messages
                        .iter()
                        .filter_map(|m| {
                            let role = m.get("role")?.as_str()?;
                            let text = m.get("content")?.as_str()?;
                            Some(format!("[{role}]: {text}"))
                        })
                        .collect::<Vec<_>>()
                        .join("\n"),
                    _ => query_text.to_string(),
                };
                if let Some((text, tokens)) = self.call_gemini(&combined_prompt).await {
                    Ok(OracleResult {
                        text,
                        tokens_used: tokens,
                        provider_used: OracleProvider::Gemini,
                        tool_calls: None,
                        ..mock_eval
                    })
                } else {
                    Ok(mock_eval)
                }
            }
            OracleProvider::Openai => {
                if let Some(reply) = self.call_openai(query_text, chat_ctx, config).await {
                    Ok(OracleResult {
                        text: reply.text,
                        tokens_used: reply.total_tokens,
                        provider_used: OracleProvider::Openai,
                        tool_calls: reply.tool_calls,
                        finish_reason: reply.finish_reason,
                        prompt_tokens: reply.prompt_tokens,
                        completion_tokens: reply.completion_tokens,
                        ..mock_eval
                    })
                } else {
                    Ok(mock_eval)
                }
            }
            OracleProvider::Anthropic => {
                if let Some((text, tokens)) = self.call_anthropic(query_text, chat_ctx).await {
                    Ok(OracleResult {
                        text,
                        tokens_used: tokens,
                        provider_used: OracleProvider::Anthropic,
                        tool_calls: None,
                        ..mock_eval
                    })
                } else {
                    Ok(mock_eval)
                }
            }
        }
    }

    fn evaluate_mock(
        &self,
        query_text: &str,
        reference_qa: &BTreeMap<String, String>,
    ) -> OracleResult {
        let is_patch = query_text.starts_with("[SURGICAL_PATCH");
        let sem = self.parser.extract_semantics(query_text);
        self.solve_domain_logic(&sem, query_text, is_patch, reference_qa)
    }
}

/// Optional local 1B-3B OpenAI-compatible SLM renderer client (e.g., Ollama / vLLM).
#[derive(Debug, Clone)]
pub struct ReqwestSlmRenderer {
    http: reqwest::Client,
}

impl Default for ReqwestSlmRenderer {
    fn default() -> Self {
        Self::new()
    }
}

impl ReqwestSlmRenderer {
    /// Construct a new local SLM HTTP renderer with short latency budget.
    pub fn new() -> Self {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(12))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self { http }
    }
}

#[async_trait]
impl SlmRendererPort for ReqwestSlmRenderer {
    async fn polish(
        &self,
        base_url: &str,
        model: &str,
        query: &str,
        skeleton_text: &str,
        slots_json: &str,
    ) -> Option<String> {
        let trimmed_base = base_url.trim().trim_end_matches('/');
        if trimmed_base.is_empty() {
            return None;
        }
        let target_model = if model.trim().is_empty() {
            "qwen2.5:1.5b"
        } else {
            model.trim()
        };
        let payload = json!({
            "model": target_model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a local lightweight renderer. Polish the verified conclusion faithfully without altering any decision, polarity, or numeric threshold."
                },
                {
                    "role": "user",
                    "content": format!("Query: {query}\nVerified Skeleton Conclusion: {skeleton_text}\nSlots: {slots_json}")
                }
            ],
            "temperature": 0.0
        });
        let resp = self
            .http
            .post(format!("{trimmed_base}/chat/completions"))
            .json(&payload)
            .send()
            .await
            .ok()?;
        if !resp.status().is_success() {
            return None;
        }
        #[derive(Deserialize)]
        struct SlmMsg {
            content: Option<String>,
        }
        #[derive(Deserialize)]
        struct SlmChoice {
            message: Option<SlmMsg>,
        }
        #[derive(Deserialize)]
        struct SlmResp {
            choices: Option<Vec<SlmChoice>>,
        }
        let parsed: SlmResp = resp.json().await.ok()?;
        let text = parsed
            .choices?
            .into_iter()
            .next()?
            .message?
            .content?
            .trim()
            .to_string();
        if text.is_empty() {
            None
        } else {
            Some(text)
        }
    }
}

/// Parsed OpenAI-compatible non-streaming upstream response.
#[derive(Debug, Clone)]
struct OpenAiUpstreamReply {
    text: String,
    tool_calls: Option<Vec<serde_json::Value>>,
    finish_reason: Option<String>,
    prompt_tokens: Option<usize>,
    completion_tokens: Option<usize>,
    total_tokens: usize,
}

/// Extracted token usage from SSE streaming chunks (OpenAI `stream_options.include_usage`, DeepSeek, Ollama/vLLM proxies).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SseUsageMetrics {
    pub prompt_tokens: Option<usize>,
    pub completion_tokens: Option<usize>,
    pub total_tokens: Option<usize>,
}

/// Incremental SSE stream accumulator handling trailing usage-only chunks (`choices: []`),
/// DeepSeek final-chunk `usage`, `finish_reason`, and streamed `tool_calls`/`function_call`.
#[derive(Debug, Clone, Default)]
pub struct SseStreamAccumulator {
    pub content: String,
    pub finish_reason: Option<String>,
    pub has_tool_calls: bool,
    pub usage: SseUsageMetrics,
    pub done: bool,
}

impl SseStreamAccumulator {
    /// Feed a single SSE line (with or without leading `data: `) into the accumulator.
    /// Returns any newly emitted delta text content for real-time forwarding.
    pub fn ingest_sse_line(&mut self, raw_line: &str) -> Option<String> {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with(':') {
            return None;
        }
        let payload = trimmed
            .strip_prefix("data:")
            .map(str::trim)
            .unwrap_or(trimmed);
        if payload == "[DONE]" {
            self.done = true;
            return None;
        }
        let value: serde_json::Value = serde_json::from_str(payload).ok()?;

        // 1. Parse usage block (OpenAI trailing chunk with `choices: []`, DeepSeek final chunk, or proxy top-level fields).
        if let Some(u) = value.get("usage").and_then(|v| v.as_object()) {
            if let Some(pt) = u
                .get("prompt_tokens")
                .or_else(|| u.get("input_tokens"))
                .and_then(|v| v.as_u64())
            {
                self.usage.prompt_tokens = Some(pt as usize);
            }
            if let Some(ct) = u
                .get("completion_tokens")
                .or_else(|| u.get("output_tokens"))
                .and_then(|v| v.as_u64())
            {
                self.usage.completion_tokens = Some(ct as usize);
            }
            if let Some(tt) = u.get("total_tokens").and_then(|v| v.as_u64()) {
                self.usage.total_tokens = Some(tt as usize);
            }
        }
        // Fallback for Ollama / proxy native fields (`prompt_eval_count` / `eval_count`).
        if self.usage.prompt_tokens.is_none() {
            if let Some(pt) = value.get("prompt_eval_count").and_then(|v| v.as_u64()) {
                self.usage.prompt_tokens = Some(pt as usize);
            }
        }
        if self.usage.completion_tokens.is_none() {
            if let Some(ct) = value.get("eval_count").and_then(|v| v.as_u64()) {
                self.usage.completion_tokens = Some(ct as usize);
            }
        }
        if self.usage.total_tokens.is_none() {
            if let (Some(p), Some(c)) = (self.usage.prompt_tokens, self.usage.completion_tokens) {
                self.usage.total_tokens = Some(p + c);
            }
        }

        // 2. Parse choice delta, finish_reason, and tool/function call deltas.
        let choice = value
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|arr| arr.first())?;
        if let Some(fr) = choice
            .get("finish_reason")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        {
            self.finish_reason = Some(fr.to_string());
        }
        let delta = choice.get("delta")?;
        if delta
            .get("tool_calls")
            .and_then(|v| v.as_array())
            .is_some_and(|arr| !arr.is_empty())
            || delta.get("function_call").is_some_and(|v| !v.is_null())
        {
            self.has_tool_calls = true;
        }
        let delta_text = delta
            .get("content")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        if let Some(ref piece) = delta_text {
            self.content.push_str(piece);
        }
        delta_text
    }

    /// Resolve final output token count (preferring exact upstream SSE usage over heuristic estimate).
    pub fn resolved_completion_tokens(&self) -> usize {
        self.usage
            .completion_tokens
            .unwrap_or_else(|| estimate_tokens(&self.content))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse_accumulator_parses_openai_trailing_usage_chunk_and_deepseek_format() {
        let mut acc = SseStreamAccumulator::default();
        assert_eq!(
            acc.ingest_sse_line(
                r#"data: {"id":"chatcmpl-1","choices":[{"index":0,"delta":{"content":"Hello "},"finish_reason":null}]}"#
            ),
            Some("Hello ".to_string())
        );
        assert_eq!(
            acc.ingest_sse_line(
                r#"data: {"id":"chatcmpl-1","choices":[{"index":0,"delta":{"content":"world!"},"finish_reason":"stop"}]}"#
            ),
            Some("world!".to_string())
        );
        // OpenAI `stream_options.include_usage = true` trailing chunk has `choices: []` and `usage`
        assert_eq!(
            acc.ingest_sse_line(
                r#"data: {"id":"chatcmpl-1","choices":[],"usage":{"prompt_tokens":42,"completion_tokens":318,"total_tokens":360}}"#
            ),
            None
        );
        acc.ingest_sse_line("data: [DONE]");

        assert_eq!(acc.content, "Hello world!");
        assert_eq!(acc.finish_reason.as_deref(), Some("stop"));
        assert!(!acc.has_tool_calls);
        assert_eq!(acc.usage.prompt_tokens, Some(42));
        assert_eq!(acc.usage.completion_tokens, Some(318));
        assert_eq!(acc.usage.total_tokens, Some(360));
        assert_eq!(acc.resolved_completion_tokens(), 318);
        assert!(acc.done);

        // DeepSeek / proxy combined final chunk with tool_calls
        let mut ds = SseStreamAccumulator::default();
        ds.ingest_sse_line(
            r#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"id":"call_1","function":{"name":"lookup"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":20,"completion_tokens":55,"total_tokens":75}}"#,
        );
        assert!(ds.has_tool_calls);
        assert_eq!(ds.finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(ds.resolved_completion_tokens(), 55);
    }
}
