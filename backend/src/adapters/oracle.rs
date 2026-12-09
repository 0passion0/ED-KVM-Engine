//! Vendor-agnostic Upstream Oracle & Optional Local SLM Adapters.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::json;

use crate::domain::{
    DomainShardId, EdkvmError, EdkvmResult, NumericComparator, OracleProvider, SlotValue,
};
use crate::pipeline::guard::canonicalize_json_value;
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

fn estimate_serialized_json_tokens(val: &serde_json::Value) -> usize {
    let serialized = serde_json::to_string(val).unwrap_or_default();
    let mut cjk = 0_usize;
    let mut non_cjk = 0_usize;
    for ch in serialized.chars() {
        if ('\u{4e00}'..='\u{9fff}').contains(&ch) {
            cjk += 1;
        } else {
            non_cjk += 1;
        }
    }
    ((cjk as f64) * 1.3 + (non_cjk as f64) * 0.27).ceil() as usize
}

/// Estimate full prompt tokens including conversation history (`messages`) and tool schemas (`tools`).
pub fn estimate_chat_context_tokens(
    raw_query: &str,
    chat_ctx: Option<&UpstreamChatContext>,
) -> usize {
    let Some(ctx) = chat_ctx else {
        return estimate_tokens(raw_query);
    };
    let mut total = 0_usize;
    if ctx.messages.is_empty() {
        total += estimate_tokens(raw_query);
    } else {
        for msg in &ctx.messages {
            total += estimate_serialized_json_tokens(msg) + 4;
        }
    }
    if let Some(tools) = &ctx.tools {
        for tool in tools {
            total += estimate_serialized_json_tokens(tool) + 8;
        }
    }
    if let Some(tc) = &ctx.tool_choice {
        total += estimate_serialized_json_tokens(tc);
    }
    if let Some(rf) = &ctx.response_format {
        total += estimate_serialized_json_tokens(rf);
    }
    total.max(estimate_tokens(raw_query))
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
    /// Construct a new Oracle adapter backed by a shared keep-alive HTTP client pool.
    pub fn new(stalk_dim: usize) -> Self {
        let timeout_secs = std::env::var("EDKVM_UPSTREAM_TIMEOUT_SECS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(180)
            .clamp(5, 600);
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(timeout_secs))
            .pool_idle_timeout(Duration::from_secs(90))
            .pool_max_idle_per_host(32)
            .tcp_nodelay(true)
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
            upstream_cached_tokens: 0,
            upstream_ttft_ms: 0.0,
            upstream_total_ms: 0.0,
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
            upstream_cached_tokens: 0,
            upstream_ttft_ms: 0.0,
            upstream_total_ms: 0.0,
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
            upstream_cached_tokens: 0,
            upstream_ttft_ms: 0.0,
            upstream_total_ms: 0.0,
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
            upstream_cached_tokens: 0,
            upstream_ttft_ms: 0.0,
            upstream_total_ms: 0.0,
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
            upstream_cached_tokens: 0,
            upstream_ttft_ms: 0.0,
            upstream_total_ms: 0.0,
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
            upstream_cached_tokens: 0,
            upstream_ttft_ms: 0.0,
            upstream_total_ms: 0.0,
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
            upstream_cached_tokens: 0,
            upstream_ttft_ms: 0.0,
            upstream_total_ms: 0.0,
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
            upstream_cached_tokens: 0,
            upstream_ttft_ms: 0.0,
            upstream_total_ms: 0.0,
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
            upstream_cached_tokens: 0,
            upstream_ttft_ms: 0.0,
            upstream_total_ms: 0.0,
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
            upstream_cached_tokens: 0,
            upstream_ttft_ms: 0.0,
            upstream_total_ms: 0.0,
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
            upstream_cached_tokens: 0,
            upstream_ttft_ms: 0.0,
            upstream_total_ms: 0.0,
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
            upstream_cached_tokens: 0,
            upstream_ttft_ms: 0.0,
            upstream_total_ms: 0.0,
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
            upstream_cached_tokens: 0,
            upstream_ttft_ms: 0.0,
            upstream_total_ms: 0.0,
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
            upstream_cached_tokens: 0,
            upstream_ttft_ms: 0.0,
            upstream_total_ms: 0.0,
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
            upstream_cached_tokens: 0,
            upstream_ttft_ms: 0.0,
            upstream_total_ms: 0.0,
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
            upstream_cached_tokens: 0,
            upstream_ttft_ms: 0.0,
            upstream_total_ms: 0.0,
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
            upstream_cached_tokens: 0,
            upstream_ttft_ms: 0.0,
            upstream_total_ms: 0.0,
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
            upstream_cached_tokens: 0,
            upstream_ttft_ms: 0.0,
            upstream_total_ms: 0.0,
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
            upstream_cached_tokens: 0,
            upstream_ttft_ms: 0.0,
            upstream_total_ms: 0.0,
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
            upstream_cached_tokens: 0,
            upstream_ttft_ms: 0.0,
            upstream_total_ms: 0.0,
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
                    upstream_cached_tokens: 0,
                    upstream_ttft_ms: 0.0,
                    upstream_total_ms: 0.0,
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
            upstream_cached_tokens: 0,
            upstream_ttft_ms: 0.0,
            upstream_total_ms: 0.0,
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
            upstream_cached_tokens: 0,
            upstream_ttft_ms: 0.0,
            upstream_total_ms: 0.0,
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
            upstream_cached_tokens: 0,
            upstream_ttft_ms: 0.0,
            upstream_total_ms: 0.0,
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
                    upstream_cached_tokens: 0,
                    upstream_ttft_ms: 0.0,
                    upstream_total_ms: 0.0,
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
            upstream_cached_tokens: 0,
            upstream_ttft_ms: 0.0,
            upstream_total_ms: 0.0,
        }
    }

    fn extract_message_text(msg: &serde_json::Value) -> String {
        if let Some(s) = msg.get("content").and_then(|c| c.as_str()) {
            return s.trim().to_string();
        }
        if let Some(parts) = msg.get("content").and_then(|c| c.as_array()) {
            return parts
                .iter()
                .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join(" ")
                .trim()
                .to_string();
        }
        String::new()
    }

    async fn call_gemini(
        &self,
        query_text: &str,
        chat_ctx: Option<&UpstreamChatContext>,
    ) -> EdkvmResult<(String, Option<usize>, Option<usize>, usize)> {
        let api_key = std::env::var("GEMINI_API_KEY")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty() && v != "MY_GEMINI_API_KEY")
            .ok_or_else(|| EdkvmError::OracleFailure("GEMINI_API_KEY is not configured".into()))?;
        let base_url = std::env::var("GEMINI_BASE_URL")
            .ok()
            .map(|v| v.trim().trim_end_matches('/').to_string())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| "https://generativelanguage.googleapis.com/v1beta".to_string());
        let env_model = std::env::var("GEMINI_MODEL")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| "gemini-2.5-flash".to_string());
        let model = chat_ctx
            .and_then(|c| c.model.as_deref())
            .map(str::trim)
            .filter(|m| !m.is_empty())
            .unwrap_or(&env_model);

        let url = format!("{base_url}/models/{model}:generateContent?key={api_key}");

        let mut system_parts = Vec::new();
        let mut contents = Vec::new();
        if let Some(ctx) = chat_ctx {
            for msg in &ctx.messages {
                let role = msg.get("role").and_then(|r| r.as_str()).unwrap_or("user");
                let text = Self::extract_message_text(msg);
                if text.is_empty() {
                    continue;
                }
                if role == "system" || role == "developer" {
                    system_parts.push(text);
                } else {
                    let mapped_role = if role == "assistant" { "model" } else { "user" };
                    contents.push(json!({ "role": mapped_role, "parts": [{ "text": text }] }));
                }
            }
        }
        if contents.is_empty() {
            contents.push(json!({ "role": "user", "parts": [{ "text": query_text }] }));
        }
        let mut body = json!({ "contents": contents });
        if !system_parts.is_empty() {
            body["systemInstruction"] = json!({
                "parts": [{ "text": system_parts.join("\n") }]
            });
        }
        if let Some(ctx) = chat_ctx {
            let mut gen_cfg = serde_json::Map::new();
            if let Some(t) = ctx.temperature {
                gen_cfg.insert("temperature".into(), json!(t));
            }
            if let Some(tp) = ctx.top_p {
                gen_cfg.insert("topP".into(), json!(tp));
            }
            if let Some(mt) = ctx.max_completion_tokens.or(ctx.max_tokens) {
                gen_cfg.insert("maxOutputTokens".into(), json!(mt));
            }
            if let Some(stop) = &ctx.stop {
                let seqs = match stop {
                    serde_json::Value::String(s) => vec![json!(s)],
                    serde_json::Value::Array(arr) => arr.clone(),
                    _ => Vec::new(),
                };
                if !seqs.is_empty() {
                    gen_cfg.insert("stopSequences".into(), json!(seqs));
                }
            }
            if !gen_cfg.is_empty() {
                body["generationConfig"] = serde_json::Value::Object(gen_cfg);
            }
        }

        let resp = self
            .http
            .post(url)
            .json(&body)
            .send()
            .await
            .map_err(|e| EdkvmError::OracleFailure(format!("Gemini request failed: {e}")))?;
        let status = resp.status();
        if !status.is_success() {
            let err_body = resp.text().await.unwrap_or_default();
            let snippet: String = err_body.chars().take(240).collect();
            return Err(EdkvmError::OracleFailure(format!(
                "Gemini HTTP {status}: {snippet}"
            )));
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
        #[serde(rename_all = "camelCase")]
        struct GeminiUsage {
            prompt_token_count: Option<usize>,
            candidates_token_count: Option<usize>,
            total_token_count: Option<usize>,
        }
        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct GeminiResp {
            candidates: Option<Vec<GeminiCandidate>>,
            usage_metadata: Option<GeminiUsage>,
        }
        let parsed: GeminiResp = resp
            .json()
            .await
            .map_err(|e| EdkvmError::OracleFailure(format!("Gemini invalid JSON: {e}")))?;
        let text = parsed
            .candidates
            .and_then(|c| c.into_iter().next())
            .and_then(|c| c.content)
            .and_then(|c| c.parts)
            .map(|parts| {
                parts
                    .into_iter()
                    .filter_map(|p| p.text)
                    .collect::<Vec<_>>()
                    .join("")
            })
            .unwrap_or_default()
            .trim()
            .to_string();
        if text.is_empty() {
            return Err(EdkvmError::OracleFailure(
                "Gemini returned empty response".into(),
            ));
        }
        let pt = parsed
            .usage_metadata
            .as_ref()
            .and_then(|u| u.prompt_token_count);
        let ct = parsed
            .usage_metadata
            .as_ref()
            .and_then(|u| u.candidates_token_count);
        let total = parsed
            .usage_metadata
            .as_ref()
            .and_then(|u| u.total_token_count)
            .unwrap_or_else(|| estimate_tokens(query_text) + estimate_tokens(&text));
        Ok((text, pt, ct, total))
    }

    fn prepare_openai_request(
        query_text: &str,
        chat_ctx: Option<&UpstreamChatContext>,
        config: &OracleRuntimeConfig,
        force_stream: bool,
    ) -> EdkvmResult<(String, String, serde_json::Value)> {
        let api_key = std::env::var("OPENAI_API_KEY")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .ok_or_else(|| EdkvmError::OracleFailure("OPENAI_API_KEY is not configured".into()))?;
        let base_raw = if !config.openai_base_url.trim().is_empty() {
            config.openai_base_url.clone()
        } else {
            std::env::var("OPENAI_BASE_URL").unwrap_or_default()
        };
        let base = base_raw.trim().trim_end_matches('/').to_string();
        if base.is_empty() {
            return Err(EdkvmError::OracleFailure("OPENAI_BASE_URL is empty".into()));
        }
        let requested_model = chat_ctx
            .and_then(|c| c.model.as_deref())
            .map(str::trim)
            .filter(|m| !m.is_empty() && *m != "edkvm-manifold-proxy");
        let model = requested_model.unwrap_or_else(|| {
            if config.openai_model.trim().is_empty() {
                "gpt-4o-mini"
            } else {
                config.openai_model.trim()
            }
        });
        // Canonicalize every message object deterministically while preserving exact array order
        // and all vendor-specific fields (`extra_content`, `thought_signature`, `reasoning_content`,
        // `cache_control`, `tool_calls`, `tool_call_id`) so upstream Prefix KV caches hit reliably.
        let messages: Vec<serde_json::Value> = match chat_ctx {
            Some(ctx) if !ctx.messages.is_empty() => {
                ctx.messages.iter().map(canonicalize_json_value).collect()
            }
            _ => vec![canonicalize_json_value(
                &json!({ "role": "user", "content": query_text }),
            )],
        };
        let mut body = serde_json::Map::new();
        body.insert("model".into(), json!(model));
        body.insert("messages".into(), serde_json::Value::Array(messages));
        if let Some(ctx) = chat_ctx {
            if let Some(tools) = &ctx.tools {
                let canon_tools: Vec<serde_json::Value> =
                    tools.iter().map(canonicalize_json_value).collect();
                body.insert("tools".into(), serde_json::Value::Array(canon_tools));
            }
            if let Some(tool_choice) = &ctx.tool_choice {
                body.insert("tool_choice".into(), canonicalize_json_value(tool_choice));
            }
            if let Some(parallel_tool_calls) = ctx.parallel_tool_calls {
                body.insert("parallel_tool_calls".into(), json!(parallel_tool_calls));
            }
            if let Some(response_format) = &ctx.response_format {
                body.insert(
                    "response_format".into(),
                    canonicalize_json_value(response_format),
                );
            }
            if let Some(t) = ctx.temperature {
                body.insert("temperature".into(), json!(t));
            }
            if let Some(mt) = ctx.max_tokens {
                body.insert("max_tokens".into(), json!(mt));
            }
            if let Some(mct) = ctx.max_completion_tokens {
                body.insert("max_completion_tokens".into(), json!(mct));
            }
            if let Some(tp) = ctx.top_p {
                body.insert("top_p".into(), json!(tp));
            }
            if let Some(stop) = &ctx.stop {
                body.insert("stop".into(), canonicalize_json_value(stop));
            }
            if let Some(seed) = ctx.seed {
                body.insert("seed".into(), json!(seed));
            }
            if let Some(pp) = ctx.presence_penalty {
                body.insert("presence_penalty".into(), json!(pp));
            }
            if let Some(fp) = ctx.frequency_penalty {
                body.insert("frequency_penalty".into(), json!(fp));
            }
            if let Some(re) = &ctx.reasoning_effort {
                body.insert("reasoning_effort".into(), json!(re));
            }
            if let Some(n) = ctx.n {
                body.insert("n".into(), json!(n));
            }
            if let Some(stream_options) = &ctx.stream_options {
                body.insert(
                    "stream_options".into(),
                    canonicalize_json_value(stream_options),
                );
            }
            if let Some(user) = &ctx.user {
                body.insert("user".into(), json!(user));
            }
            if let Some(prompt_cache_key) = &ctx.prompt_cache_key {
                if !prompt_cache_key.trim().is_empty() {
                    body.insert("prompt_cache_key".into(), json!(prompt_cache_key.trim()));
                }
            }
            for (k, v) in &ctx.extra_body {
                if !body.contains_key(k)
                    && !matches!(
                        k.as_str(),
                        "stream" | "tenant_id" | "tenantId" | "model" | "messages"
                    )
                {
                    body.insert(k.clone(), canonicalize_json_value(v));
                }
            }
        }
        if force_stream {
            body.insert("stream".into(), json!(true));
            if !body.contains_key("stream_options") {
                body.insert("stream_options".into(), json!({ "include_usage": true }));
            }
        }
        Ok((api_key, base, serde_json::Value::Object(body)))
    }

    fn parse_openai_usage_metrics(
        usage: Option<&serde_json::Value>,
        query_text: &str,
        chat_ctx: Option<&UpstreamChatContext>,
        reply_text: &str,
    ) -> (Option<usize>, Option<usize>, usize, usize) {
        let upstream_cached_tokens = usage
            .and_then(|u| {
                u.get("prompt_tokens_details")
                    .and_then(|d| d.get("cached_tokens"))
                    .and_then(|v| v.as_u64())
                    .or_else(|| u.get("prompt_cache_hit_tokens").and_then(|v| v.as_u64()))
            })
            .unwrap_or(0) as usize;
        let est_prompt = estimate_chat_context_tokens(query_text, chat_ctx);
        let raw_prompt_tokens = usage
            .and_then(|u| u.get("prompt_tokens"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);
        let prompt_tokens_val = raw_prompt_tokens
            .unwrap_or(est_prompt)
            .max(upstream_cached_tokens);
        let prompt_tokens = Some(prompt_tokens_val);
        let completion_tokens = usage
            .and_then(|u| u.get("completion_tokens"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);
        let total_tokens = usage
            .and_then(|u| u.get("total_tokens"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .or_else(|| completion_tokens.map(|c| prompt_tokens_val + c))
            .unwrap_or_else(|| prompt_tokens_val + estimate_tokens(reply_text));
        (
            prompt_tokens,
            completion_tokens,
            total_tokens,
            upstream_cached_tokens,
        )
    }

    fn parse_openai_json_reply(
        parsed: serde_json::Value,
        query_text: &str,
        chat_ctx: Option<&UpstreamChatContext>,
        upstream_ttft_ms: f64,
        upstream_total_ms: f64,
    ) -> EdkvmResult<OpenAiUpstreamReply> {
        let first_choice = parsed
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|arr| arr.first())
            .ok_or_else(|| EdkvmError::OracleFailure("OpenAI response had no choices".into()))?;
        let finish_reason = first_choice
            .get("finish_reason")
            .and_then(|v| v.as_str())
            .map(str::to_string);
        let msg = first_choice
            .get("message")
            .ok_or_else(|| EdkvmError::OracleFailure("OpenAI choice missing message".into()))?;
        let text = msg
            .get("content")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let mut tool_calls = msg
            .get("tool_calls")
            .and_then(|v| v.as_array())
            .filter(|tc| !tc.is_empty())
            .cloned();
        if tool_calls.is_none() {
            if let Some(fc) = msg.get("function_call").filter(|v| !v.is_null()) {
                tool_calls = Some(vec![json!({
                    "type": "function",
                    "function": fc
                })]);
            }
        }
        if text.is_empty() && tool_calls.is_none() {
            return Err(EdkvmError::OracleFailure(
                "OpenAI returned empty content without tool_calls".into(),
            ));
        }
        let (prompt_tokens, completion_tokens, total_tokens, upstream_cached_tokens) =
            Self::parse_openai_usage_metrics(parsed.get("usage"), query_text, chat_ctx, &text);
        Ok(OpenAiUpstreamReply {
            text,
            tool_calls,
            finish_reason,
            prompt_tokens,
            completion_tokens,
            total_tokens,
            upstream_cached_tokens,
            upstream_ttft_ms,
            upstream_total_ms,
        })
    }

    async fn call_openai(
        &self,
        query_text: &str,
        chat_ctx: Option<&UpstreamChatContext>,
        config: &OracleRuntimeConfig,
    ) -> EdkvmResult<OpenAiUpstreamReply> {
        let t0 = Instant::now();
        let (api_key, base, body) =
            Self::prepare_openai_request(query_text, chat_ctx, config, false)?;
        let resp = self
            .http
            .post(format!("{base}/chat/completions"))
            .bearer_auth(api_key)
            .json(&body)
            .send()
            .await
            .map_err(|e| EdkvmError::OracleFailure(format!("OpenAI request failed: {e}")))?;
        let status = resp.status();
        if !status.is_success() {
            let err_body = resp.text().await.unwrap_or_default();
            let snippet: String = err_body.chars().take(240).collect();
            return Err(EdkvmError::OracleFailure(format!(
                "OpenAI HTTP {status}: {snippet}"
            )));
        }
        let parsed: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| EdkvmError::OracleFailure(format!("OpenAI invalid JSON: {e}")))?;
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Self::parse_openai_json_reply(parsed, query_text, chat_ctx, total_ms, total_ms)
    }

    async fn call_openai_stream(
        &self,
        query_text: &str,
        chat_ctx: Option<&UpstreamChatContext>,
        config: &OracleRuntimeConfig,
        chunk_tx: tokio::sync::mpsc::UnboundedSender<String>,
    ) -> EdkvmResult<OpenAiUpstreamReply> {
        let t0 = Instant::now();
        let (api_key, base, body) =
            Self::prepare_openai_request(query_text, chat_ctx, config, true)?;
        let mut resp = self
            .http
            .post(format!("{base}/chat/completions"))
            .bearer_auth(api_key)
            .json(&body)
            .send()
            .await
            .map_err(|e| EdkvmError::OracleFailure(format!("OpenAI request failed: {e}")))?;
        let status = resp.status();
        if !status.is_success() {
            let err_body = resp.text().await.unwrap_or_default();
            let snippet: String = err_body.chars().take(240).collect();
            return Err(EdkvmError::OracleFailure(format!(
                "OpenAI HTTP {status}: {snippet}"
            )));
        }
        let is_json_fallback = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|ct| ct.to_ascii_lowercase().contains("application/json"));
        if is_json_fallback {
            let parsed: serde_json::Value = resp
                .json()
                .await
                .map_err(|e| EdkvmError::OracleFailure(format!("OpenAI invalid JSON: {e}")))?;
            let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let reply =
                Self::parse_openai_json_reply(parsed, query_text, chat_ctx, total_ms, total_ms)?;
            if !reply.text.is_empty() {
                let _ = chunk_tx.send(reply.text.clone());
            }
            return Ok(reply);
        }

        #[derive(Default)]
        struct ToolCallAcc {
            id: Option<String>,
            kind: Option<String>,
            name: String,
            arguments: String,
            extra: BTreeMap<String, serde_json::Value>,
        }

        let mut line_buf = String::new();
        let mut full_text = String::new();
        let mut finish_reason: Option<String> = None;
        let mut usage_val: Option<serde_json::Value> = None;
        let mut tc_map: BTreeMap<usize, ToolCallAcc> = BTreeMap::new();
        let mut first_delta_ms: Option<f64> = None;

        while let Some(bytes) = resp
            .chunk()
            .await
            .map_err(|e| EdkvmError::OracleFailure(format!("OpenAI stream chunk error: {e}")))?
        {
            let piece_str = String::from_utf8_lossy(&bytes);
            line_buf.push_str(&piece_str);
            while let Some(nl_pos) = line_buf.find('\n') {
                let raw_line = line_buf[..nl_pos].trim_end_matches('\r').to_string();
                line_buf.drain(..=nl_pos);
                let trimmed = raw_line.trim();
                if trimmed.is_empty() || !trimmed.starts_with("data:") {
                    continue;
                }
                let data_payload = trimmed.trim_start_matches("data:").trim();
                if data_payload == "[DONE]" {
                    continue;
                }
                let Ok(val) = serde_json::from_str::<serde_json::Value>(data_payload) else {
                    continue;
                };
                if let Some(u) = val.get("usage").filter(|v| !v.is_null()) {
                    usage_val = Some(u.clone());
                }
                if let Some(choice) = val
                    .get("choices")
                    .and_then(|c| c.as_array())
                    .and_then(|a| a.first())
                {
                    if let Some(fr) = choice.get("finish_reason").and_then(|v| v.as_str()) {
                        if !fr.is_empty() {
                            finish_reason = Some(fr.to_string());
                        }
                    }
                    if let Some(delta) = choice.get("delta") {
                        if let Some(content) = delta.get("content").and_then(|v| v.as_str()) {
                            if !content.is_empty() {
                                if first_delta_ms.is_none() {
                                    first_delta_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                                }
                                full_text.push_str(content);
                                let _ = chunk_tx.send(content.to_string());
                            }
                        }
                        if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                            if !tcs.is_empty() && first_delta_ms.is_none() {
                                first_delta_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                            }
                            for tc in tcs {
                                let idx =
                                    tc.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                                let entry = tc_map.entry(idx).or_default();
                                if let Some(id) = tc.get("id").and_then(|v| v.as_str()) {
                                    if !id.is_empty() {
                                        entry.id = Some(id.to_string());
                                    }
                                }
                                if let Some(tp) = tc.get("type").and_then(|v| v.as_str()) {
                                    if !tp.is_empty() {
                                        entry.kind = Some(tp.to_string());
                                    }
                                }
                                if let Some(func) = tc.get("function") {
                                    if let Some(name) = func.get("name").and_then(|v| v.as_str()) {
                                        entry.name.push_str(name);
                                    }
                                    if let Some(args) =
                                        func.get("arguments").and_then(|v| v.as_str())
                                    {
                                        entry.arguments.push_str(args);
                                    }
                                }
                                // Preserve vendor-specific fields on streamed tool_calls
                                // (e.g. Gemini `extra_content.google.thought_signature`).
                                if let Some(obj) = tc.as_object() {
                                    for (k, v) in obj {
                                        if !matches!(
                                            k.as_str(),
                                            "index" | "id" | "type" | "function"
                                        ) && !v.is_null()
                                        {
                                            entry.extra.insert(k.clone(), v.clone());
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let tool_calls = if tc_map.is_empty() {
            None
        } else {
            Some(
                tc_map
                    .into_iter()
                    .map(|(idx, acc)| {
                        let mut obj = serde_json::Map::new();
                        obj.insert(
                            "id".into(),
                            json!(acc.id.unwrap_or_else(|| format!("call_upstream_{idx}"))),
                        );
                        obj.insert(
                            "type".into(),
                            json!(acc.kind.unwrap_or_else(|| "function".to_string())),
                        );
                        obj.insert(
                            "function".into(),
                            json!({
                                "name": acc.name,
                                "arguments": acc.arguments
                            }),
                        );
                        for (k, v) in acc.extra {
                            obj.entry(k).or_insert(v);
                        }
                        serde_json::Value::Object(obj)
                    })
                    .collect::<Vec<_>>(),
            )
        };
        let text = full_text.trim().to_string();
        if text.is_empty() && tool_calls.is_none() {
            return Err(EdkvmError::OracleFailure(
                "OpenAI stream returned empty content without tool_calls".into(),
            ));
        }
        let upstream_total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let upstream_ttft_ms = first_delta_ms.unwrap_or(upstream_total_ms);
        let (prompt_tokens, completion_tokens, total_tokens, upstream_cached_tokens) =
            Self::parse_openai_usage_metrics(usage_val.as_ref(), query_text, chat_ctx, &text);
        Ok(OpenAiUpstreamReply {
            text,
            tool_calls,
            finish_reason,
            prompt_tokens,
            completion_tokens,
            total_tokens,
            upstream_cached_tokens,
            upstream_ttft_ms,
            upstream_total_ms,
        })
    }

    async fn call_anthropic(
        &self,
        query_text: &str,
        chat_ctx: Option<&UpstreamChatContext>,
    ) -> EdkvmResult<(String, Option<usize>, Option<usize>, Option<String>, usize)> {
        let api_key = std::env::var("ANTHROPIC_API_KEY")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .ok_or_else(|| {
                EdkvmError::OracleFailure("ANTHROPIC_API_KEY is not configured".into())
            })?;
        let base_url = std::env::var("ANTHROPIC_BASE_URL")
            .ok()
            .map(|v| v.trim().trim_end_matches('/').to_string())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| "https://api.anthropic.com/v1".to_string());
        let env_model = std::env::var("ANTHROPIC_MODEL")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| "claude-3-5-sonnet-latest".to_string());
        let model = chat_ctx
            .and_then(|c| c.model.as_deref())
            .map(str::trim)
            .filter(|m| !m.is_empty())
            .unwrap_or(&env_model);

        let mut system_parts = Vec::new();
        let mut messages = Vec::new();
        if let Some(ctx) = chat_ctx {
            for msg in &ctx.messages {
                let role = msg.get("role").and_then(|r| r.as_str()).unwrap_or("user");
                let content = Self::extract_message_text(msg);
                if content.is_empty() {
                    continue;
                }
                if role == "system" || role == "developer" {
                    system_parts.push(content);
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
        let max_tokens = chat_ctx
            .and_then(|c| c.max_completion_tokens.or(c.max_tokens))
            .unwrap_or(4096);
        let mut body = json!({
            "model": model,
            "max_tokens": max_tokens,
            "messages": messages
        });
        if !system_parts.is_empty() {
            body["system"] = json!(system_parts.join("\n"));
        }
        if let Some(ctx) = chat_ctx {
            if let Some(t) = ctx.temperature {
                body["temperature"] = json!(t);
            }
            if let Some(tp) = ctx.top_p {
                body["top_p"] = json!(tp);
            }
            if let Some(stop) = &ctx.stop {
                let seqs = match stop {
                    serde_json::Value::String(s) => vec![json!(s)],
                    serde_json::Value::Array(arr) => arr.clone(),
                    _ => Vec::new(),
                };
                if !seqs.is_empty() {
                    body["stop_sequences"] = json!(seqs);
                }
            }
        }
        let resp = self
            .http
            .post(format!("{base_url}/messages"))
            .header("x-api-key", api_key)
            .header("anthropic-version", "2023-06-01")
            .json(&body)
            .send()
            .await
            .map_err(|e| EdkvmError::OracleFailure(format!("Anthropic request failed: {e}")))?;
        let status = resp.status();
        if !status.is_success() {
            let err_body = resp.text().await.unwrap_or_default();
            let snippet: String = err_body.chars().take(240).collect();
            return Err(EdkvmError::OracleFailure(format!(
                "Anthropic HTTP {status}: {snippet}"
            )));
        }
        #[derive(Deserialize)]
        struct AntBlock {
            text: Option<String>,
        }
        #[derive(Deserialize)]
        struct AntUsage {
            input_tokens: Option<usize>,
            output_tokens: Option<usize>,
        }
        #[derive(Deserialize)]
        struct AntResp {
            content: Option<Vec<AntBlock>>,
            stop_reason: Option<String>,
            usage: Option<AntUsage>,
        }
        let parsed: AntResp = resp
            .json()
            .await
            .map_err(|e| EdkvmError::OracleFailure(format!("Anthropic invalid JSON: {e}")))?;
        let text = parsed
            .content
            .map(|blocks| {
                blocks
                    .into_iter()
                    .filter_map(|b| b.text)
                    .collect::<Vec<_>>()
                    .join("")
            })
            .unwrap_or_default()
            .trim()
            .to_string();
        if text.is_empty() {
            return Err(EdkvmError::OracleFailure(
                "Anthropic returned empty response".into(),
            ));
        }
        let finish_reason = parsed.stop_reason.map(|sr| match sr.as_str() {
            "end_turn" | "stop_sequence" => "stop".to_string(),
            "max_tokens" => "length".to_string(),
            "tool_use" => "tool_calls".to_string(),
            other => other.to_string(),
        });
        let pt = parsed.usage.as_ref().and_then(|u| u.input_tokens);
        let ct = parsed.usage.as_ref().and_then(|u| u.output_tokens);
        let tokens = match (pt, ct) {
            (Some(p), Some(c)) => p + c,
            _ => estimate_tokens(query_text) + estimate_tokens(&text),
        };
        Ok((text, pt, ct, finish_reason, tokens))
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
                let t0 = Instant::now();
                let (text, prompt_tokens, completion_tokens, tokens) =
                    self.call_gemini(query_text, chat_ctx).await?;
                let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
                Ok(OracleResult {
                    text,
                    tokens_used: tokens,
                    provider_used: OracleProvider::Gemini,
                    tool_calls: None,
                    prompt_tokens: prompt_tokens
                        .or_else(|| Some(estimate_chat_context_tokens(query_text, chat_ctx))),
                    completion_tokens: completion_tokens.or(mock_eval.completion_tokens),
                    upstream_ttft_ms: total_ms,
                    upstream_total_ms: total_ms,
                    ..mock_eval
                })
            }
            OracleProvider::Openai => {
                let reply = self.call_openai(query_text, chat_ctx, config).await?;
                Ok(OracleResult {
                    text: reply.text,
                    tokens_used: reply.total_tokens,
                    provider_used: OracleProvider::Openai,
                    tool_calls: reply.tool_calls,
                    finish_reason: reply.finish_reason,
                    prompt_tokens: reply.prompt_tokens,
                    completion_tokens: reply.completion_tokens,
                    upstream_cached_tokens: reply.upstream_cached_tokens,
                    upstream_ttft_ms: reply.upstream_ttft_ms,
                    upstream_total_ms: reply.upstream_total_ms,
                    ..mock_eval
                })
            }
            OracleProvider::Anthropic => {
                let t0 = Instant::now();
                let (text, prompt_tokens, completion_tokens, finish_reason, tokens) =
                    self.call_anthropic(query_text, chat_ctx).await?;
                let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
                Ok(OracleResult {
                    text,
                    tokens_used: tokens,
                    provider_used: OracleProvider::Anthropic,
                    tool_calls: None,
                    finish_reason: finish_reason.or(mock_eval.finish_reason),
                    prompt_tokens: prompt_tokens
                        .or_else(|| Some(estimate_chat_context_tokens(query_text, chat_ctx))),
                    completion_tokens: completion_tokens.or(mock_eval.completion_tokens),
                    upstream_ttft_ms: total_ms,
                    upstream_total_ms: total_ms,
                    ..mock_eval
                })
            }
        }
    }

    async fn call_with_context_stream(
        &self,
        query_text: &str,
        chat_ctx: Option<&UpstreamChatContext>,
        config: &OracleRuntimeConfig,
        reference_qa: &BTreeMap<String, String>,
        chunk_tx: tokio::sync::mpsc::UnboundedSender<String>,
    ) -> EdkvmResult<OracleResult> {
        if config.provider == OracleProvider::Openai {
            let mock_eval = self.evaluate_mock(query_text, reference_qa);
            let reply = self
                .call_openai_stream(query_text, chat_ctx, config, chunk_tx)
                .await?;
            return Ok(OracleResult {
                text: reply.text,
                tokens_used: reply.total_tokens,
                provider_used: OracleProvider::Openai,
                tool_calls: reply.tool_calls,
                finish_reason: reply.finish_reason,
                prompt_tokens: reply.prompt_tokens,
                completion_tokens: reply.completion_tokens,
                upstream_cached_tokens: reply.upstream_cached_tokens,
                upstream_ttft_ms: reply.upstream_ttft_ms,
                upstream_total_ms: reply.upstream_total_ms,
                ..mock_eval
            });
        }
        let res = self
            .call_with_context(query_text, chat_ctx, config, reference_qa)
            .await?;
        if !res.text.is_empty() {
            let _ = chunk_tx.send(res.text.clone());
        }
        Ok(res)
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

/// Parsed OpenAI-compatible upstream response.
#[derive(Debug, Clone)]
struct OpenAiUpstreamReply {
    text: String,
    tool_calls: Option<Vec<serde_json::Value>>,
    finish_reason: Option<String>,
    prompt_tokens: Option<usize>,
    completion_tokens: Option<usize>,
    total_tokens: usize,
    upstream_cached_tokens: usize,
    upstream_ttft_ms: f64,
    upstream_total_ms: f64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{http::StatusCode, routing::post, Json, Router};
    use std::sync::{Arc, Mutex, OnceLock};
    use tokio::net::TcpListener;

    fn env_mutex() -> &'static tokio::sync::Mutex<()> {
        static LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| tokio::sync::Mutex::new(()))
    }

    #[tokio::test]
    async fn openai_adapter_forwards_protocol_params_and_never_falls_back_to_mock_on_error() {
        let _env_guard = env_mutex().lock().await;
        let prev_key = std::env::var("OPENAI_API_KEY").ok();
        std::env::set_var("OPENAI_API_KEY", "sk-test-oracle-key");

        let captured_bodies: Arc<Mutex<Vec<serde_json::Value>>> = Arc::new(Mutex::new(Vec::new()));
        let cap_cl = Arc::clone(&captured_bodies);
        let app = Router::new()
            .route(
                "/ok/chat/completions",
                post(move |Json(body): Json<serde_json::Value>| {
                    let cap = Arc::clone(&cap_cl);
                    async move {
                        cap.lock().unwrap().push(body);
                        Json(serde_json::json!({
                            "choices": [{
                                "message": { "content": "Upstream live reply." },
                                "finish_reason": "stop"
                            }],
                            "usage": { "prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17 }
                        }))
                    }
                }),
            )
            .route(
                "/err/chat/completions",
                post(|| async { (StatusCode::BAD_GATEWAY, "upstream overloaded") }),
            );

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let adapter = CompositeOracleAdapter::new(48);
        let ref_qa = BTreeMap::new();
        let ctx = UpstreamChatContext {
            model: Some("custom-frontier-model".to_string()),
            messages: vec![json!({ "role": "user", "content": "Hello" })],
            temperature: Some(0.4),
            max_tokens: Some(256),
            top_p: Some(0.9),
            seed: Some(42),
            stop: Some(json!(["END"])),
            ..Default::default()
        };

        let ok_cfg = OracleRuntimeConfig {
            provider: OracleProvider::Openai,
            openai_base_url: format!("http://{addr}/ok"),
            openai_model: "gpt-4o-mini".to_string(),
        };
        let res = adapter
            .call_with_context("Hello", Some(&ctx), &ok_cfg, &ref_qa)
            .await
            .expect("valid upstream should succeed");
        assert_eq!(res.text, "Upstream live reply.");
        assert_eq!(res.provider_used, OracleProvider::Openai);
        assert_eq!(res.tokens_used, 17);
        let sent = captured_bodies.lock().unwrap()[0].clone();
        assert_eq!(sent["model"], "custom-frontier-model");
        assert_eq!(sent["max_tokens"], 256);
        assert_eq!(sent["seed"], 42);
        assert_eq!(sent["stop"], json!(["END"]));
        assert!((sent["temperature"].as_f64().unwrap() - 0.4).abs() < 1e-6);
        assert!((sent["top_p"].as_f64().unwrap() - 0.9).abs() < 1e-6);

        let err_cfg = OracleRuntimeConfig {
            provider: OracleProvider::Openai,
            openai_base_url: format!("http://{addr}/err"),
            openai_model: "gpt-4o-mini".to_string(),
        };
        let err = adapter
            .call_with_context("Hello", Some(&ctx), &err_cfg, &ref_qa)
            .await
            .expect_err("upstream HTTP 502 MUST fail rather than silently returning Mock");
        assert!(matches!(err, EdkvmError::OracleFailure(ref msg) if msg.contains("502")));

        match prev_key {
            Some(k) => std::env::set_var("OPENAI_API_KEY", k),
            None => std::env::remove_var("OPENAI_API_KEY"),
        }
    }

    #[tokio::test]
    async fn openai_stream_emits_live_chunks_assembles_tool_calls_and_cached_tokens() {
        let _env_guard = env_mutex().lock().await;
        let prev_key = std::env::var("OPENAI_API_KEY").ok();
        std::env::set_var("OPENAI_API_KEY", "sk-test-stream-key");

        let app = Router::new().route(
            "/stream/chat/completions",
            post(|| async {
                let sse_body = concat!(
                    "data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Checking \"}}]}\n\n",
                    "data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"order now.\"}}]}\n\n",
                    "data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_up_1\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"\"}}]}}]}\n\n",
                    "data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"Shanghai\\\"}\"}}]}}]}\n\n",
                    "data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":120,\"completion_tokens\":18,\"total_tokens\":138,\"prompt_tokens_details\":{\"cached_tokens\":96}}}\n\n",
                    "data: [DONE]\n\n"
                );
                (
                    [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
                    sse_body,
                )
            }),
        );

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let adapter = CompositeOracleAdapter::new(48);
        let ref_qa = BTreeMap::new();
        let ctx = UpstreamChatContext {
            model: Some("gemini-4-hydrogen-low".to_string()),
            messages: vec![json!({ "role": "user", "content": "Weather?" })],
            tools: Some(vec![json!({
                "type": "function",
                "function": { "name": "get_weather", "parameters": { "b": 2, "a": 1 } }
            })]),
            ..Default::default()
        };
        let cfg = OracleRuntimeConfig {
            provider: OracleProvider::Openai,
            openai_base_url: format!("http://{addr}/stream"),
            openai_model: "gemini-4-hydrogen-low".to_string(),
        };
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let res = adapter
            .call_with_context_stream("Weather?", Some(&ctx), &cfg, &ref_qa, tx)
            .await
            .expect("stream should succeed");

        let mut chunks = Vec::new();
        while let Ok(c) = rx.try_recv() {
            chunks.push(c);
        }
        assert_eq!(chunks, vec!["Checking ", "order now."]);
        assert_eq!(res.text, "Checking order now.");
        assert_eq!(res.finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(res.upstream_cached_tokens, 96);
        let tcs = res.tool_calls.expect("assembled tool_calls");
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0]["function"]["name"], "get_weather");
        assert_eq!(tcs[0]["function"]["arguments"], "{\"city\":\"Shanghai\"}");

        match prev_key {
            Some(k) => std::env::set_var("OPENAI_API_KEY", k),
            None => std::env::remove_var("OPENAI_API_KEY"),
        }
    }

    #[test]
    fn prefix_kv_canonicalization_is_byte_identical_and_preserves_provider_fields() {
        let prev_key = std::env::var("OPENAI_API_KEY").ok();
        std::env::set_var("OPENAI_API_KEY", "test-prefix-kv-key");
        let mut extra_body = BTreeMap::new();
        extra_body.insert("thinking".to_string(), json!({"type": "enabled"}));
        let ctx = UpstreamChatContext {
            model: Some("gemini-4-hydrogen-low".to_string()),
            messages: vec![
                json!({
                    "role": "system",
                    "content": "You are a helpful agent.",
                    "cache_control": { "type": "ephemeral" }
                }),
                json!({
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": { "name": "get_date", "arguments": "{}" },
                        "extra_content": { "google": { "thought_signature": "sig_xyz_123" } }
                    }]
                }),
                json!({
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "content": "2026-04-20"
                }),
            ],
            tools: Some(vec![json!({
                "type": "function",
                "function": {
                    "name": "get_date",
                    "parameters": { "type": "object", "properties": { "z": { "type": "string" }, "a": { "type": "string" } } }
                }
            })]),
            tool_choice: Some(json!("auto")),
            prompt_cache_key: Some("edkvm:sess-1".to_string()),
            parallel_tool_calls: Some(true),
            extra_body,
            ..Default::default()
        };
        let cfg = OracleRuntimeConfig {
            provider: OracleProvider::Openai,
            openai_base_url: "http://127.0.0.1:8045/v1".to_string(),
            openai_model: "gemini-4-hydrogen-low".to_string(),
        };
        let (_, _, body_sync) =
            CompositeOracleAdapter::prepare_openai_request("today?", Some(&ctx), &cfg, false)
                .expect("sync req");
        let (_, _, body_stream) =
            CompositeOracleAdapter::prepare_openai_request("today?", Some(&ctx), &cfg, true)
                .expect("stream req");

        // Canonical prefix fields must be byte-for-byte identical between stream & non-stream.
        assert_eq!(body_sync["model"], body_stream["model"]);
        assert_eq!(body_sync["tools"], body_stream["tools"]);
        assert_eq!(body_sync["tool_choice"], body_stream["tool_choice"]);
        assert_eq!(body_sync["messages"], body_stream["messages"]);
        assert_eq!(body_sync["prompt_cache_key"], json!("edkvm:sess-1"));
        assert_eq!(body_sync["parallel_tool_calls"], json!(true));
        assert_eq!(body_sync["thinking"], json!({"type": "enabled"}));
        assert_eq!(
            body_sync["messages"][1]["tool_calls"][0]["extra_content"]["google"]
                ["thought_signature"],
            json!("sig_xyz_123")
        );
        assert_eq!(
            body_sync["messages"][0]["cache_control"]["type"],
            json!("ephemeral")
        );

        // Full prompt token estimator must reflect large tools + messages instead of raw 10-char user turn.
        let big_tool_desc = "x".repeat(24_000);
        let big_ctx = UpstreamChatContext {
            messages: vec![
                json!({"role": "system", "content": "a".repeat(4_000)}),
                json!({"role": "user", "content": "today?"}),
            ],
            tools: Some(vec![
                json!({"type": "function", "function": {"name": "t", "description": big_tool_desc}}),
            ]),
            ..Default::default()
        };
        let est = estimate_chat_context_tokens("today?", Some(&big_ctx));
        assert!(
            est >= 6_000,
            "expected full-context token estimate >= 6000 for 28KB prompt+tools, got {est}"
        );

        match prev_key {
            Some(k) => std::env::set_var("OPENAI_API_KEY", k),
            None => std::env::remove_var("OPENAI_API_KEY"),
        }
    }
}
