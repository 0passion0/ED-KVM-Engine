//! Structured Query Parser, Subproblem Topology Graph Builder, Gap Patch Compiler,
//! and Dual-Track Target Latent Encoder.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use regex::Regex;

use crate::core::fhrr::{fnv1a32, Mulberry32};
use crate::domain::{
    Clause, DomainShardId, EdgeType, EncodingMode, NumericComparator, QueryGraph, SheafEdge,
    SubtaskNode,
};
use crate::pipeline::neuro_symbolic::{
    extract_neuro_symbolic_frame_hybrid, OnlinePrototypeDistiller,
};
use crate::pipeline::tech_qa::{analyze_tech_qa_profile, extract_stress_guards, TopicAtom};
use crate::ports::DenseEmbedderPort;

/// Extracted semantic intent frame with separated polarity & numeric boundaries.
#[derive(Debug, Clone)]
pub struct ParsedSemantics {
    pub domain: DomainShardId,
    pub action: String,
    pub action_polarity: u8,
    pub entity: String,
    pub secondary_constraint: Option<String>,
    pub secondary_polarity: u8,
    pub numeric_metric: Option<String>,
    pub numeric_comparator: Option<NumericComparator>,
    pub numeric_value: Option<f64>,
    pub numeric_unit: Option<String>,
    pub precondition: Option<String>,
    pub precondition_polarity: u8,
    pub emergency_override: bool,
    pub extra_flags: Vec<String>,
    pub topic_atoms: Option<Vec<TopicAtom>>,
    pub sub_intent: Option<String>,
    pub param_guards: Option<Vec<String>>,
    pub is_compound: bool,
    pub is_tech_qa: bool,
    pub distilled_proto_id: Option<String>,
    pub distilled_regime: Option<String>,
    pub zero_shot_clauses: Option<Vec<Clause>>,
    pub causal_step_count: usize,
}

#[inline]
fn has_any(text: &str, patterns: &[&str]) -> bool {
    patterns.iter().any(|&p| text.contains(p))
}

fn synonym_rules() -> &'static Vec<(Regex, &'static str, f64)> {
    static RULES: OnceLock<Vec<(Regex, &'static str, f64)>> = OnceLock::new();
    RULES.get_or_init(|| {
        vec![
            (
                Regex::new(r"(?i)人工智能|\bai\b").expect("regex"),
                "concept:ai",
                2.4,
            ),
            (
                Regex::new(r"(?i)机器学习|machine\s+learning").expect("regex"),
                "concept:ml",
                2.4,
            ),
            (
                Regex::new(r"(?i)深度学习|deep\s+learning").expect("regex"),
                "concept:dl",
                2.4,
            ),
            (
                Regex::new(r"(?i)神经网络|neural\s+network").expect("regex"),
                "concept:neural_net",
                2.2,
            ),
            (
                Regex::new(r"(?i)自然语言处理|\bnlp\b").expect("regex"),
                "concept:nlp",
                2.2,
            ),
            (
                Regex::new(r"(?i)大语言模型|\bllm\b").expect("regex"),
                "concept:llm",
                2.2,
            ),
            (
                Regex::new(r"(?i)列表|\blist\b").expect("regex"),
                "concept:list",
                2.1,
            ),
            (
                Regex::new(r"(?i)元组|\btuple\b").expect("regex"),
                "concept:tuple",
                2.1,
            ),
            (
                Regex::new(r"(?i)字典|\bdict(?:ionary)?\b").expect("regex"),
                "concept:dict",
                2.1,
            ),
            (
                Regex::new(r"(?i)集合|\bset\b").expect("regex"),
                "concept:set",
                1.9,
            ),
            (
                Regex::new(r"(?i)数据库|database").expect("regex"),
                "concept:database",
                2.1,
            ),
            (
                Regex::new(r"(?i)索引|\bindex\b").expect("regex"),
                "concept:index",
                2.1,
            ),
            (
                Regex::new(r"(?i)容器化|containerization").expect("regex"),
                "concept:containerization",
                0.65,
            ),
            (
                Regex::new(r"(?i)读取|加载|读入|\bread\b|\bload\b").expect("regex"),
                "op:read",
                1.8,
            ),
            (
                Regex::new(r"(?i)写入|保存|\bwrite\b|\bsave\b").expect("regex"),
                "op:write",
                1.8,
            ),
        ]
    })
}

const GENERAL_ASCII_STOPWORDS: &[&str] = &[
    "what",
    "is",
    "are",
    "the",
    "a",
    "an",
    "of",
    "in",
    "on",
    "for",
    "to",
    "with",
    "and",
    "or",
    "how",
    "why",
    "which",
    "diff",
    "difference",
    "between",
    "vs",
    "use",
    "used",
];

const GENERAL_CJK_FRAME_STOPWORDS: &[&str] = &[
    "有什么区别",
    "有哪些不同",
    "有什么差异",
    "有什么作用",
    "主要是用来",
    "通常用于",
    "应该使用",
    "具体指什么",
    "是什么工具",
    "是什么技术",
    "什么方法",
    "什么场景",
    "为什么需要",
    "的概念是什么",
    "用来做什么",
    "为什么",
    "主要是",
    "什么是",
    "是什么",
    "具体指",
    "有哪些",
    "有什么",
    "通常",
    "用于",
    "应该",
    "使用",
    "通过",
    "如何",
    "怎么",
    "怎样",
    "区别",
    "不同",
    "差异",
    "作用",
    "场景",
    "概念",
    "方法",
    "工具",
    "技术",
    "具体",
    "主要",
    "用来",
    "需要",
    "建立",
    "哪些",
    "什么",
];

const GENERAL_MODIFIER_NOUNS: &[&str] = &[
    "文件", "数据", "协议", "语言", "系统", "平台", "结构", "机制",
];

fn extract_general_topic_atoms(raw: &str) -> Vec<TopicAtom> {
    static PATCH_RE: OnceLock<Regex> = OnceLock::new();
    static PUNCT_RE: OnceLock<Regex> = OnceLock::new();
    static ASCII_WORD_RE: OnceLock<Regex> = OnceLock::new();
    static ALNUM_RE: OnceLock<Regex> = OnceLock::new();
    static CJK_RE: OnceLock<Regex> = OnceLock::new();

    let patch_re =
        PATCH_RE.get_or_init(|| Regex::new(r"(?i)\[SURGICAL_PATCH[^\]]*\]").expect("re"));
    let punct_re =
        PUNCT_RE.get_or_init(|| Regex::new(r#"[?？!！。，、；;：:()（）"“”'‘’,.]"#).expect("re"));
    let ascii_re = ASCII_WORD_RE.get_or_init(|| Regex::new(r"[a-z][a-z0-9_+.-]{1,}").expect("re"));
    let alnum_re = ALNUM_RE.get_or_init(|| Regex::new(r"[a-zA-Z0-9_+.-]+").expect("re"));
    let cjk_re = CJK_RE.get_or_init(|| Regex::new(r"[\u4e00-\u9fff]+").expect("re"));

    let mut atoms: BTreeMap<String, f64> = BTreeMap::new();
    let step1 = patch_re.replace_all(raw, " ");
    let mut working = punct_re.replace_all(&step1, " ").trim().to_string();

    for (pattern, canonical, weight) in synonym_rules() {
        let replaced = pattern.replace_all(&working, " ");
        if replaced != working {
            let entry = atoms.entry((*canonical).to_string()).or_insert(0.0);
            if *weight > *entry {
                *entry = *weight;
            }
            working = replaced.into_owned();
        }
    }

    let lower_working = working.to_lowercase();
    for m in ascii_re.find_iter(&lower_working) {
        let word = m.as_str();
        if !GENERAL_ASCII_STOPWORDS.contains(&word) {
            let entry = atoms.entry(format!("term:{word}")).or_insert(0.0);
            if 2.3 > *entry {
                *entry = 2.3;
            }
        }
    }
    working = alnum_re.replace_all(&working, " ").into_owned();

    for &sw in GENERAL_CJK_FRAME_STOPWORDS {
        working = working.replace(sw, " ");
    }

    let particles: BTreeSet<char> = [
        '中', '的', '和', '与', '或', '在', '了', '吗', '呢', '是', '有', '被', '把', '给', '到',
        '做', '指',
    ]
    .into_iter()
    .collect();

    for m in cjk_re.find_iter(&working) {
        let mut span = m.as_str();
        while let Some(first) = span.chars().next() {
            if particles.contains(&first) {
                span = &span[first.len_utf8()..];
            } else {
                break;
            }
        }
        while let Some(last) = span.chars().next_back() {
            if particles.contains(&last) {
                span = &span[..span.len() - last.len_utf8()];
            } else {
                break;
            }
        }
        if span.chars().count() < 2 {
            continue;
        }
        let sub_parts: Vec<&str> = span
            .split(['和', '与', '及'])
            .filter(|p| p.chars().count() >= 2)
            .collect();
        let parts = if sub_parts.is_empty() {
            vec![span]
        } else {
            sub_parts
        };
        for part in parts {
            let w = if GENERAL_MODIFIER_NOUNS.contains(&part) {
                0.35
            } else {
                1.9
            };
            let entry = atoms.entry(format!("zh:{part}")).or_insert(0.0);
            if w > *entry {
                *entry = w;
            }
        }
    }

    if atoms.is_empty() {
        let clean: String = raw
            .chars()
            .filter(|c| !c.is_whitespace())
            .take(24)
            .collect();
        let fallback = if clean.is_empty() {
            "general_topic".to_string()
        } else {
            clean
        };
        atoms.insert(format!("raw:{fallback}"), 2.0);
    }

    atoms
        .into_iter()
        .map(|(token, weight)| TopicAtom { token, weight })
        .collect()
}

struct ExtractedNumeric {
    metric: Option<String>,
    comparator: Option<NumericComparator>,
    value: Option<f64>,
    unit: Option<String>,
}

fn extract_numeric_bound(raw: &str) -> ExtractedNumeric {
    static PATCH_RE: OnceLock<Regex> = OnceLock::new();
    static V_TAG_RE: OnceLock<Regex> = OnceLock::new();
    static P0_RE: OnceLock<Regex> = OnceLock::new();
    static NUM_RE: OnceLock<Regex> = OnceLock::new();

    let patch_re =
        PATCH_RE.get_or_init(|| Regex::new(r"(?i)\[SURGICAL_PATCH[^\]]*\]").expect("re"));
    let v_tag_re = V_TAG_RE.get_or_init(|| Regex::new(r"\bV\d+\b").expect("re"));
    let p0_re = P0_RE.get_or_init(|| Regex::new(r"(?i)\bP0\b").expect("re"));
    let num_re = NUM_RE.get_or_init(|| {
        Regex::new(r"(?i)(\d+(?:\.\d+)?)\s*(万|千元|元|块|cny|rmb|usd|\$|%|ms|毫秒|天|日|小时|年|qps|rps)?")
            .expect("re")
    });

    let text = raw.to_lowercase();
    let mut metric: Option<String> = if has_any(
        &text,
        &[
            "预算", "费用", "报销", "采购", "金额", "花费", "budget", "expense", "amount", "cost",
        ],
    ) {
        Some("budget".into())
    } else if has_any(
        &text,
        &[
            "天", "日", "小时", "期限", "周期", "days", "hours", "window",
        ],
    ) {
        Some("time_window".into())
    } else if has_any(&text, &["延迟", "p99", "rt", "latency", "ms", "毫秒"]) {
        Some("latency_ms".into())
    } else if has_any(&text, &["错误率", "故障率", "error rate", "5xx"]) {
        Some("error_rate".into())
    } else if has_any(&text, &["cpu", "内存", "负载", "使用率", "memory", "load"]) {
        Some("utilization_pct".into())
    } else if has_any(&text, &["qps", "并发", "吞吐", "rps", "concurrency"]) {
        Some("qps".into())
    } else if has_any(&text, &["工龄", "年限", "年资", "tenure", "years"]) {
        Some("tenure_years".into())
    } else if has_any(
        &text,
        &["额度", "限额", "转账", "quota", "transfer", "limit"],
    ) {
        Some("transfer_amount".into())
    } else {
        None
    };

    let s1 = patch_re.replace_all(raw, " ");
    let s2 = v_tag_re.replace_all(&s1, " ");
    let sanitized = p0_re.replace_all(&s2, " ");

    let Some(caps) = num_re.captures(&sanitized) else {
        return ExtractedNumeric {
            metric,
            comparator: None,
            value: None,
            unit: None,
        };
    };

    let mut value: f64 = caps
        .get(1)
        .and_then(|m| m.as_str().parse::<f64>().ok())
        .unwrap_or(0.0);
    let mut unit: Option<String> = caps.get(2).map(|m| m.as_str().to_lowercase());
    if unit.as_deref() == Some("万") {
        value *= 10000.0;
        unit = Some("元".into());
    } else if unit.as_deref() == Some("千元") {
        value *= 1000.0;
        unit = Some("元".into());
    }

    if metric.is_none() {
        metric = Some(match unit.as_deref() {
            Some("元" | "块" | "cny" | "rmb" | "$" | "usd") => "budget".into(),
            Some("天" | "日" | "小时") => "time_window".into(),
            Some("ms" | "毫秒") => "latency_ms".into(),
            Some("%") => "utilization_pct".into(),
            Some("年") => "tenure_years".into(),
            _ => "quantity".into(),
        });
    }

    let comparator = if has_any(
        &text,
        &[
            "以内",
            "不超过",
            "不高于",
            "不大于",
            "至多",
            "最多",
            "小于等于",
            "<=",
            "at most",
            "within",
            "no more than",
            "up to",
        ],
    ) {
        NumericComparator::Le
    } else if has_any(
        &text,
        &[
            "低于",
            "小于",
            "少于",
            "不足",
            "未满",
            "未超过",
            "不到",
            "<",
            "under",
            "below",
            "less than",
        ],
    ) {
        NumericComparator::Lt
    } else if has_any(
        &text,
        &[
            "以上",
            "不低于",
            "不少于",
            "至少",
            "满",
            "大于等于",
            ">=",
            "at least",
            "or more",
            "no less than",
        ],
    ) {
        NumericComparator::Ge
    } else if has_any(
        &text,
        &[
            "超过",
            "高于",
            "大于",
            "超出",
            "多于",
            ">",
            "over",
            "above",
            "exceeds",
            "exceed",
            "more than",
        ],
    ) {
        NumericComparator::Gt
    } else {
        NumericComparator::Eq
    };

    ExtractedNumeric {
        metric,
        comparator: Some(comparator),
        value: Some(value),
        unit,
    }
}

/// Structured Query Parser translating natural language into subproblem graphs & stalk targets.
#[derive(Debug, Clone)]
pub struct QueryParser {
    pub stalk_dim: usize,
}

impl QueryParser {
    /// Construct a parser projecting onto `stalk_dim`-dimensional vertex stalks.
    pub fn new(stalk_dim: usize) -> Self {
        Self { stalk_dim }
    }

    /// Extract normalized semantic frame with strict polarity & numeric comparator separation.
    pub fn extract_semantics(&self, query_text: &str) -> ParsedSemantics {
        let raw = query_text.trim();
        let text = raw.to_lowercase();

        let tech_qa = analyze_tech_qa_profile(raw);
        if tech_qa.is_engineering_qa {
            let atoms = if tech_qa.sub_intent.is_some() {
                tech_qa.extra_atoms
            } else {
                let mut combined = extract_general_topic_atoms(raw);
                for g in &tech_qa.param_guards {
                    combined.push(TopicAtom {
                        token: format!("guard:{g}"),
                        weight: 2.3,
                    });
                }
                combined
            };
            let core_tokens: Vec<String> = atoms
                .iter()
                .filter(|a| a.weight >= 1.0)
                .map(|a| a.token.clone())
                .collect();
            let key_tokens = if core_tokens.is_empty() {
                atoms.iter().map(|a| a.token.clone()).collect()
            } else {
                core_tokens
            };

            let entity = if let Some(sub_intent) = &tech_qa.sub_intent {
                let dom = tech_qa.tech_domain.as_deref().unwrap_or("general");
                if tech_qa.param_guards.is_empty() {
                    format!("{dom}:{sub_intent}")
                } else {
                    format!("{dom}:{sub_intent}:{}", tech_qa.param_guards.join("+"))
                }
            } else {
                key_tokens.join("+")
            };

            let is_tech_qa = tech_qa.sub_intent.is_some() || tech_qa.tech_domain.is_some();
            return ParsedSemantics {
                domain: DomainShardId::General,
                action: "info_query".into(),
                action_polarity: tech_qa.polarity,
                entity,
                secondary_constraint: None,
                secondary_polarity: 0,
                numeric_metric: None,
                numeric_comparator: None,
                numeric_value: None,
                numeric_unit: None,
                precondition: if tech_qa.has_anaphora {
                    Some("anaphoric_context".into())
                } else {
                    None
                },
                precondition_polarity: u8::from(tech_qa.has_anaphora),
                emergency_override: false,
                extra_flags: tech_qa.param_guards.clone(),
                topic_atoms: Some(atoms),
                sub_intent: tech_qa.sub_intent,
                param_guards: Some(tech_qa.param_guards),
                is_compound: tech_qa.compound_sub_intents.len() >= 2 || tech_qa.has_anaphora,
                is_tech_qa,
                distilled_proto_id: None,
                distilled_regime: None,
                zero_shot_clauses: None,
                causal_step_count: 0,
            };
        }

        let domain = if has_any(
            &text,
            &[
                "会员",
                "订阅",
                "续费",
                "退订",
                "退款",
                "vip",
                "subscription",
                "membership",
                "renew",
                "refund",
            ],
        ) {
            DomainShardId::Subscription
        } else if has_any(
            &text,
            &[
                "预算",
                "报销",
                "采购",
                "转账",
                "财务",
                "发票",
                "税",
                "额度",
                "budget",
                "expense",
                "transfer",
                "reimburse",
                "finance",
            ],
        ) {
            DomainShardId::Finance
        } else if has_any(
            &text,
            &[
                "发布",
                "部署",
                "上线",
                "回滚",
                "灰度",
                "告警",
                "扩容",
                "延迟",
                "p99",
                "cpu",
                "qps",
                "错误率",
                "防火墙",
                "deploy",
                "rollback",
                "canary",
                "latency",
                "scale",
            ],
        ) {
            DomainShardId::Devops
        } else if has_any(
            &text,
            &[
                "年假",
                "休假",
                "工龄",
                "权限",
                "导出",
                "合规",
                "隐私",
                "审计",
                "脱敏",
                "审批",
                "leave",
                "access",
                "export",
                "compliance",
                "policy",
                "pii",
            ],
        ) {
            DomainShardId::Policy
        } else {
            DomainShardId::General
        };

        let mut action = "evaluate".to_string();
        let mut action_polarity: u8 = 0;

        if has_any(
            &text,
            &[
                "取消",
                "退订",
                "关闭",
                "终止",
                "停用",
                "撤销",
                "注销",
                "cancel",
                "unsubscribe",
                "disable",
                "revoke",
            ],
        ) {
            action = match domain {
                DomainShardId::Devops => "deploy_action",
                DomainShardId::Policy => "access_action",
                DomainShardId::Finance => "transfer_action",
                _ => "membership_action",
            }
            .to_string();
            action_polarity = 1;
        } else if has_any(
            &text,
            &["暂停", "挂起", "冻结", "pause", "freeze", "suspend"],
        ) {
            action = "pause_action".to_string();
            action_polarity = 1;
        } else if has_any(&text, &["回滚", "撤回", "降级", "rollback", "revert"]) {
            action = "rollback_action".to_string();
            action_polarity = 1;
        } else if has_any(
            &text,
            &[
                "开通",
                "启用",
                "开启",
                "升级",
                "订阅",
                "激活",
                "activate",
                "subscribe",
                "enable",
                "upgrade",
            ],
        ) || (domain != DomainShardId::General && has_any(&text, &["办理"]))
        {
            action = if domain == DomainShardId::Policy {
                "access_action"
            } else {
                "membership_action"
            }
            .to_string();
            action_polarity = 0;
        } else if has_any(&text, &["退款", "退费", "退还", "refund"]) {
            action = "refund_action".to_string();
            action_polarity = u8::from(has_any(
                &text,
                &[
                    "不退",
                    "不要退",
                    "无需退",
                    "拒绝退",
                    "no refund",
                    "without refund",
                ],
            ));
        } else if has_any(
            &text,
            &["部署", "发布", "上线", "推生产", "deploy", "release"],
        ) {
            action = "deploy_action".to_string();
            action_polarity = u8::from(has_any(
                &text,
                &[
                    "不要发布",
                    "禁止发布",
                    "不上线",
                    "不部署",
                    "do not deploy",
                    "block deploy",
                ],
            ));
        } else if has_any(
            &text,
            &["扩容", "加机器", "弹性扩展", "scale up", "autoscale"],
        ) {
            action = "scale_action".to_string();
            action_polarity = u8::from(has_any(
                &text,
                &["不扩容", "禁止扩容", "缩容", "scale down"],
            ));
        } else if has_any(
            &text,
            &[
                "报销",
                "采购",
                "审批",
                "申请",
                "预算",
                "reimburse",
                "approve",
                "budget",
            ],
        ) {
            action = "budget_approval".to_string();
            action_polarity = u8::from(has_any(
                &text,
                &[
                    "拒绝",
                    "驳回",
                    "不允许",
                    "不予审批",
                    "禁止",
                    "deny",
                    "reject",
                ],
            ));
        } else if has_any(&text, &["转账", "汇款", "划拨", "打款", "transfer", "wire"]) {
            action = "transfer_action".to_string();
            action_polarity = u8::from(has_any(
                &text,
                &["禁止转账", "冻结转账", "不要转账", "block transfer"],
            ));
        } else if has_any(&text, &["导出", "下载", "提取", "export", "download"]) {
            action = "data_export".to_string();
            action_polarity = u8::from(has_any(
                &text,
                &["禁止导出", "不允许导出", "不要导出", "forbid export"],
            ));
        } else if has_any(&text, &["年假", "休假", "请假", "leave", "pto"]) {
            action = "leave_entitlement".to_string();
            action_polarity = u8::from(has_any(&text, &["无年假", "不享受", "ineligible"]));
        } else if has_any(&text, &["权限", "授权", "访问", "access", "grant"]) {
            action = "access_action".to_string();
            action_polarity = u8::from(has_any(
                &text,
                &["收回", "禁止", "撤销", "拒绝", "revoke", "deny"],
            ));
        }

        if action_polarity == 0
            && has_any(
                &text,
                &[
                    "不要开通",
                    "不开通",
                    "不要启用",
                    "禁止开通",
                    "不要授权",
                    "不予",
                    "禁止",
                    "don't activate",
                    "do not enable",
                ],
            )
        {
            action_polarity = 1;
        }

        if domain == DomainShardId::General && action == "evaluate" {
            action = "info_query".to_string();
            if has_any(
                &text,
                &[
                    "不是",
                    "不能",
                    "不可以",
                    "并非",
                    "无需",
                    "禁止",
                    "not ",
                    "cannot ",
                    "isn't",
                    "aren't",
                ],
            ) || (text.contains("不要") && !text.contains("要不要"))
            {
                action_polarity = 1;
            }
        }

        let mut entity = if has_any(&text, &["企业版", "enterprise", "pro", "高级会员", "svip"])
        {
            "enterprise_vip"
        } else if has_any(
            &text,
            &["会员", "vip", "订阅", "membership", "subscription"],
        ) {
            "vip_membership"
        } else if has_any(&text, &["生产环境", "线上", "主集群", "production", "prod"]) {
            "prod_cluster"
        } else if has_any(&text, &["测试环境", "预发", "staging", "canary", "灰度"]) {
            "staging_cluster"
        } else if has_any(
            &text,
            &["差旅", "办公", "设备", "采购", "travel", "procurement"],
        ) {
            "corporate_expense"
        } else if has_any(&text, &["对公", "跨境", "大额", "wire", "corporate"]) {
            "corporate_transfer"
        } else if has_any(&text, &["客户", "用户", "个人", "pii", "隐私", "明文"]) {
            "customer_pii_data"
        } else if has_any(&text, &["年假", "假期", "leave"]) {
            "annual_leave"
        } else if has_any(&text, &["数据库", "db", "database", "生产库"]) {
            "prod_database"
        } else {
            "standard_service"
        }
        .to_string();

        let (secondary_constraint, secondary_polarity) =
            if has_any(&text, &["自动续费", "auto-renew", "auto renew"]) {
                let p = has_any(
                    &text,
                    &[
                        "不要自动续费",
                        "关闭自动续费",
                        "取消自动续费",
                        "不自动续费",
                        "禁止自动续费",
                        "no auto-renew",
                        "without auto-renew",
                        "disable auto-renew",
                    ],
                );
                (Some("auto_renew".to_string()), u8::from(p))
            } else if has_any(&text, &["退款", "退费", "refund"]) && action != "refund_action" {
                let p = has_any(
                    &text,
                    &[
                        "不要退款",
                        "不退款",
                        "无需退款",
                        "不退费",
                        "without refund",
                        "no refund",
                    ],
                );
                (Some("refund".to_string()), u8::from(p))
            } else if has_any(&text, &["脱敏", "加密", "匿名", "mask", "anonymize"]) {
                let p = has_any(
                    &text,
                    &[
                        "未脱敏",
                        "不脱敏",
                        "明文",
                        "无脱敏",
                        "unmasked",
                        "plaintext",
                        "without masking",
                    ],
                );
                (Some("pii_masking".to_string()), u8::from(p))
            } else if has_any(&text, &["发票", "凭证", "receipt", "invoice"]) {
                let p = has_any(
                    &text,
                    &[
                        "无发票",
                        "没有发票",
                        "缺发票",
                        "无凭证",
                        "no receipt",
                        "without invoice",
                    ],
                );
                (Some("invoice_attached".to_string()), u8::from(p))
            } else if has_any(
                &text,
                &["单测", "测试", "回滚预案", "监控", "tests", "canary"],
            ) {
                let p = has_any(
                    &text,
                    &[
                        "未通过",
                        "失败",
                        "没有回滚",
                        "跳过测试",
                        "无测试",
                        "failed",
                        "without tests",
                        "no rollback",
                    ],
                );
                (Some("release_guard".to_string()), u8::from(p))
            } else if has_any(&text, &["已使用", "未使用", "使用过", "unused", "used"]) {
                let p = has_any(&text, &["已使用", "使用过", "已消耗", "already used"]);
                (Some("usage_clean".to_string()), u8::from(p))
            } else {
                (None, 0)
            };

        let num = extract_numeric_bound(raw);

        let emergency_override = has_any(&text, &["加急", "紧急", "p0", "urgent", "emergency"]);
        let (mut precondition, mut precondition_polarity) = if has_any(
            &text,
            &[
                "周五晚",
                "封网",
                "变更窗口",
                "高峰期",
                "friday",
                "freeze window",
                "peak",
            ],
        ) {
            let p = has_any(
                &text,
                &[
                    "周五晚",
                    "封网",
                    "高峰期",
                    "非变更窗口",
                    "freeze",
                    "friday evening",
                ],
            );
            (Some("change_window_open".to_string()), u8::from(p))
        } else if has_any(
            &text,
            &[
                "总监",
                "vp",
                "cfo",
                "主管",
                "经理",
                "法务",
                "安全审批",
                "dpo",
                "manager",
                "approval",
            ],
        ) {
            let p = has_any(
                &text,
                &[
                    "未获",
                    "没有审批",
                    "未审批",
                    "未经",
                    "缺少审批",
                    "unapproved",
                    "without approval",
                ],
            );
            (Some("exec_approval".to_string()), u8::from(p))
        } else if has_any(
            &text,
            &[
                "试用期",
                "正式员工",
                "外包",
                "实习",
                "probation",
                "contractor",
            ],
        ) {
            let p = has_any(
                &text,
                &[
                    "试用期",
                    "外包",
                    "实习",
                    "probation",
                    "contractor",
                    "intern",
                ],
            );
            (Some("full_time_status".to_string()), u8::from(p))
        } else if emergency_override {
            (Some("emergency_override".to_string()), 0)
        } else {
            (None, 0)
        };

        let mut extra_flags = Vec::new();
        if emergency_override {
            extra_flags.push("emergency_override".to_string());
        }
        if has_any(&text, &["双人复核", "dual review"]) {
            extra_flags.push("dual_review".to_string());
        }
        if has_any(&text, &["自动回滚", "auto rollback"]) {
            extra_flags.push("auto_rollback".to_string());
        }
        if has_any(&text, &["灰度", "canary"]) {
            extra_flags.push("canary_enabled".to_string());
        }

        let mut topic_atoms = None;
        let mut param_guards = None;
        let mut is_compound = false;
        if domain == DomainShardId::General && action == "info_query" {
            let guards = extract_stress_guards(raw);
            if guards.polarity == 1 {
                action_polarity = 1;
            }
            if guards.has_anaphora {
                precondition = Some("anaphoric_context".to_string());
                precondition_polarity = 1;
                is_compound = true;
            }
            let mut atoms = extract_general_topic_atoms(raw);
            for g in &guards.param_guards {
                atoms.push(TopicAtom {
                    token: format!("guard:{g}"),
                    weight: 2.3,
                });
                extra_flags.push(g.clone());
            }
            let core: Vec<String> = atoms
                .iter()
                .filter(|a| a.weight >= 1.0)
                .map(|a| a.token.clone())
                .collect();
            let chosen = if core.is_empty() {
                atoms.iter().map(|a| a.token.clone()).collect()
            } else {
                core
            };
            entity = chosen.join("+");
            param_guards = Some(guards.param_guards);
            topic_atoms = Some(atoms);
        }

        ParsedSemantics {
            domain,
            action,
            action_polarity,
            entity,
            secondary_constraint,
            secondary_polarity,
            numeric_metric: num.metric,
            numeric_comparator: num.comparator,
            numeric_value: num.value,
            numeric_unit: num.unit,
            precondition,
            precondition_polarity,
            emergency_override,
            extra_flags,
            topic_atoms,
            sub_intent: None,
            param_guards,
            is_compound,
            is_tech_qa: false,
            distilled_proto_id: None,
            distilled_regime: None,
            zero_shot_clauses: None,
            causal_step_count: 0,
        }
    }

    /// Build subproblem topology graph `G = (V, E)` and FHRR clauses for a query
    /// using the rule-only parser (legacy baseline without online distillation).
    pub fn decompose(&self, query_text: &str) -> (QueryGraph, ParsedSemantics) {
        self.decompose_with_distiller(query_text, None)
    }

    /// Build subproblem topology graph `G = (V, E)` and FHRR clauses, upgrading unseen
    /// `General` domain queries via Zero-Shot Neuro-Symbolic extraction + Online Prototype Distillation.
    pub fn decompose_with_distiller(
        &self,
        query_text: &str,
        distiller: Option<&OnlinePrototypeDistiller>,
    ) -> (QueryGraph, ParsedSemantics) {
        self.decompose_with_hybrid(
            query_text,
            distiller,
            None,
            None,
            EncodingMode::HybridDenseSymbolic,
        )
    }

    /// Build subproblem topology graph `G = (V, E)` using explicit Hybrid Dense + Complex-Symbolic
    /// encoding mode and optional precomputed dense embedding (for lock-free external API calls).
    pub fn decompose_with_hybrid(
        &self,
        query_text: &str,
        distiller: Option<&OnlinePrototypeDistiller>,
        embedder: Option<&dyn DenseEmbedderPort>,
        precomputed_dense: Option<&[f32]>,
        encoding_mode: EncodingMode,
    ) -> (QueryGraph, ParsedSemantics) {
        let mut sem = self.extract_semantics(query_text);

        // Zero-Shot Neuro-Symbolic & Online Distillation Path:
        // Activates strictly on unseen domains (`General` + non-tech_qa + `info_query`),
        // guaranteeing zero regression on all existing rule-covered domains and engineering QA.
        if let Some(dist) = distiller {
            if sem.domain == DomainShardId::General && !sem.is_tech_qa && sem.action == "info_query"
            {
                // Unseen General domains are governed by the universal neuro-symbolic frame
                // rather than hardcoded enterprise DevOps/Finance/Policy keyword guards.
                sem.emergency_override = false;
                if matches!(
                    sem.precondition.as_deref(),
                    Some(
                        "emergency_override"
                            | "exec_approval"
                            | "change_window_open"
                            | "full_time_status"
                    )
                ) {
                    sem.precondition = None;
                    sem.precondition_polarity = 0;
                }
                if sem.secondary_constraint.as_deref() != Some("zs_neg_scope") {
                    sem.secondary_constraint = None;
                    sem.secondary_polarity = 0;
                }

                let frame = extract_neuro_symbolic_frame_hybrid(
                    query_text,
                    dist.fhrr_dim,
                    precomputed_dense,
                    embedder,
                );
                if frame.global_polarity == 1 {
                    sem.action_polarity = 1;
                }
                if !frame.negated_predicates.is_empty() && sem.secondary_constraint.is_none() {
                    sem.secondary_constraint = Some("zs_neg_scope".to_string());
                    sem.secondary_polarity = 1;
                }
                if let Some(ref num) = frame.numeric {
                    sem.numeric_value = Some(num.value);
                    sem.numeric_comparator = Some(num.comparator);
                    sem.numeric_unit = Some(num.unit.clone());
                    sem.numeric_metric = Some(format!("zs_metric:{}", num.unit));
                }

                if let Some(pm) = dist.match_prototype_with_mode(&frame, encoding_mode, embedder) {
                    sem.distilled_proto_id = Some(pm.proto_id.clone());
                    sem.distilled_regime = pm.distilled_regime.clone();
                    sem.action = format!("zs::{}", pm.proto_id);
                    sem.entity = pm.proto_id.clone();
                    if frame.numeric_count <= 1 {
                        sem.param_guards = None;
                    }
                    sem.causal_step_count = pm.aligned_causal_steps.len();
                    sem.zero_shot_clauses = Some(pm.aligned_anchor_clauses);
                } else if !frame.causal_steps.is_empty() {
                    sem.causal_step_count = frame.causal_steps.len();
                    let mut zs = vec![Clause {
                        role: "action".into(),
                        value: sem.action.clone(),
                        polarity: sem.action_polarity,
                        weight: 0.65,
                        numeric_value: None,
                        comparator: None,
                    }];
                    for step in &frame.causal_steps {
                        zs.push(Clause {
                            role: "causal_step".into(),
                            value: format!("raw_step:{step}"),
                            polarity: sem.action_polarity,
                            weight: 3.1,
                            numeric_value: None,
                            comparator: None,
                        });
                    }
                    sem.zero_shot_clauses = Some(zs);
                }
            }
        }

        let mut nodes = Vec::new();
        let mut edges = Vec::new();
        let mut global_clauses = Vec::new();

        let mut node0_clauses = if let Some(zs_clauses) = &sem.zero_shot_clauses {
            let mut c = vec![Clause {
                role: "domain".into(),
                value: sem.domain.as_str().into(),
                polarity: 0,
                weight: 0.25,
                numeric_value: None,
                comparator: None,
            }];
            c.extend(zs_clauses.iter().cloned());
            c
        } else if sem.domain == DomainShardId::General && sem.action == "info_query" {
            if let Some(atoms) = &sem.topic_atoms {
                if !atoms.is_empty() {
                    let mut c = vec![
                        Clause {
                            role: "domain".into(),
                            value: sem.domain.as_str().into(),
                            polarity: 0,
                            weight: 0.25,
                            numeric_value: None,
                            comparator: None,
                        },
                        Clause {
                            role: "action".into(),
                            value: sem.action.clone(),
                            polarity: sem.action_polarity,
                            weight: 0.65,
                            numeric_value: None,
                            comparator: None,
                        },
                    ];
                    for atom in atoms {
                        c.push(Clause {
                            role: "topic_atom".into(),
                            value: atom.token.clone(),
                            polarity: sem.action_polarity,
                            weight: atom.weight,
                            numeric_value: None,
                            comparator: None,
                        });
                    }
                    c
                } else {
                    Self::default_node0_clauses(&sem)
                }
            } else {
                Self::default_node0_clauses(&sem)
            }
        } else {
            Self::default_node0_clauses(&sem)
        };

        if let Some(sec) = &sem.secondary_constraint {
            node0_clauses.push(Clause {
                role: "constraint".into(),
                value: sec.clone(),
                polarity: sem.secondary_polarity,
                weight: 1.8,
                numeric_value: None,
                comparator: None,
            });
        }

        let node0_key = format!(
            "{}:{}:p{}:{}:{}:sp{}",
            sem.domain.as_str(),
            sem.action,
            sem.action_polarity,
            sem.entity,
            sem.secondary_constraint.as_deref().unwrap_or("none"),
            sem.secondary_polarity
        );
        nodes.push(SubtaskNode {
            id: 0,
            label: format!(
                "{} ({}) -> {}",
                sem.action,
                if sem.action_polarity == 1 {
                    "NEG"
                } else {
                    "POS"
                },
                sem.entity
            ),
            domain: sem.domain,
            clauses: node0_clauses.clone(),
            canonical_key: node0_key,
        });
        global_clauses.extend(node0_clauses);

        let mut has_node1 = false;
        if let (Some(val), Some(cmp), Some(metric)) = (
            sem.numeric_value,
            sem.numeric_comparator,
            sem.numeric_metric.as_ref(),
        ) {
            has_node1 = true;
            let num_clause = if let Some(ref reg) = sem.distilled_regime {
                Clause {
                    role: "numeric_bound".into(),
                    value: reg.clone(),
                    polarity: 0,
                    weight: 2.2,
                    numeric_value: None,
                    comparator: None,
                }
            } else {
                Clause {
                    role: "numeric_bound".into(),
                    value: metric.clone(),
                    polarity: 0,
                    weight: 2.4,
                    numeric_value: Some(val),
                    comparator: Some(cmp),
                }
            };
            let node1_clauses = vec![
                Clause {
                    role: "domain".into(),
                    value: sem.domain.as_str().into(),
                    polarity: 0,
                    weight: 0.6,
                    numeric_value: None,
                    comparator: None,
                },
                Clause {
                    role: "entity".into(),
                    value: sem.entity.clone(),
                    polarity: 0,
                    weight: 0.8,
                    numeric_value: None,
                    comparator: None,
                },
                num_clause.clone(),
            ];
            let node1_canonical_key = if let Some(ref reg) = sem.distilled_regime {
                format!("{}:num_regime:{reg}", sem.domain.as_str())
            } else {
                format!(
                    "{}:num:{metric}:{}:{val}",
                    sem.domain.as_str(),
                    cmp.as_str()
                )
            };
            nodes.push(SubtaskNode {
                id: 1,
                label: format!(
                    "Bound: {metric} {} {val}{}",
                    cmp.as_str(),
                    sem.numeric_unit.as_deref().unwrap_or("")
                ),
                domain: sem.domain,
                clauses: node1_clauses,
                canonical_key: node1_canonical_key,
            });
            global_clauses.push(num_clause);
            edges.push(SheafEdge {
                id: "e_0_1_num".into(),
                u: 0,
                v: 1,
                edge_type: EdgeType::NumericBound,
                label: format!("{metric} {} {val}", cmp.as_str()),
                constraint_expr: format!("{metric}{}{val}", cmp.as_str()),
            });
        } else if let Some(sec) = &sem.secondary_constraint {
            has_node1 = true;
            let neg_clause = Clause {
                role: "negation_guard".into(),
                value: sec.clone(),
                polarity: sem.secondary_polarity,
                weight: 2.0,
                numeric_value: None,
                comparator: None,
            };
            nodes.push(SubtaskNode {
                id: 1,
                label: format!(
                    "Guard: {}{sec}",
                    if sem.secondary_polarity == 1 {
                        "NOT "
                    } else {
                        ""
                    }
                ),
                domain: sem.domain,
                clauses: vec![
                    Clause {
                        role: "domain".into(),
                        value: sem.domain.as_str().into(),
                        polarity: 0,
                        weight: 0.6,
                        numeric_value: None,
                        comparator: None,
                    },
                    neg_clause,
                ],
                canonical_key: format!(
                    "{}:guard:{sec}:p{}",
                    sem.domain.as_str(),
                    sem.secondary_polarity
                ),
            });
            edges.push(SheafEdge {
                id: "e_0_1_neg".into(),
                u: 0,
                v: 1,
                edge_type: EdgeType::Negation,
                label: format!(
                    "{}{sec}",
                    if sem.secondary_polarity == 1 {
                        "¬"
                    } else {
                        ""
                    }
                ),
                constraint_expr: format!(
                    "{sec}={}",
                    if sem.secondary_polarity == 0 {
                        "true"
                    } else {
                        "false"
                    }
                ),
            });
        }

        if let Some(pre) = &sem.precondition {
            let node_id = nodes.len();
            let pre_clause = Clause {
                role: "precondition".into(),
                value: pre.clone(),
                polarity: sem.precondition_polarity,
                weight: 2.1,
                numeric_value: None,
                comparator: None,
            };
            nodes.push(SubtaskNode {
                id: node_id,
                label: format!(
                    "Precond: {}{pre}",
                    if sem.precondition_polarity == 1 {
                        "MISSING/BLOCKED "
                    } else {
                        "OK "
                    }
                ),
                domain: sem.domain,
                clauses: vec![
                    Clause {
                        role: "domain".into(),
                        value: sem.domain.as_str().into(),
                        polarity: 0,
                        weight: 0.6,
                        numeric_value: None,
                        comparator: None,
                    },
                    Clause {
                        role: "entity".into(),
                        value: sem.entity.clone(),
                        polarity: 0,
                        weight: 0.7,
                        numeric_value: None,
                        comparator: None,
                    },
                    pre_clause.clone(),
                ],
                canonical_key: format!(
                    "{}:pre:{pre}:p{}",
                    sem.domain.as_str(),
                    sem.precondition_polarity
                ),
            });
            global_clauses.push(pre_clause);

            let src_node = usize::from(has_node1);
            edges.push(SheafEdge {
                id: format!("e_{src_node}_{node_id}_causal"),
                u: src_node,
                v: node_id,
                edge_type: EdgeType::CausalPrecond,
                label: format!(
                    "{}{pre}",
                    if sem.precondition_polarity == 1 {
                        "¬"
                    } else {
                        ""
                    }
                ),
                constraint_expr: format!("{pre}={}", sem.precondition_polarity == 0),
            });
            if has_node1 {
                edges.push(SheafEdge {
                    id: format!("e_0_{node_id}_coref"),
                    u: 0,
                    v: node_id,
                    edge_type: EdgeType::EntityCoref,
                    label: format!("coref({})", sem.entity),
                    constraint_expr: format!("entity=={}", sem.entity),
                });
            }
        }

        if sem.is_compound && sem.precondition.is_none() {
            let node_id = nodes.len();
            let comp_clause = Clause {
                role: "compound_intent".into(),
                value: "multi_clause_conjunction".into(),
                polarity: 1,
                weight: 2.3,
                numeric_value: None,
                comparator: None,
            };
            nodes.push(SubtaskNode {
                id: node_id,
                label: format!("Compound/Anaphora Guard ({})", sem.entity),
                domain: sem.domain,
                clauses: vec![
                    Clause {
                        role: "domain".into(),
                        value: sem.domain.as_str().into(),
                        polarity: 0,
                        weight: 0.5,
                        numeric_value: None,
                        comparator: None,
                    },
                    comp_clause.clone(),
                ],
                canonical_key: format!("{}:compound:{}", sem.domain.as_str(), sem.entity),
            });
            global_clauses.push(comp_clause);
            edges.push(SheafEdge {
                id: format!("e_0_{node_id}_compound"),
                u: 0,
                v: node_id,
                edge_type: EdgeType::CausalPrecond,
                label: "compound_subintent_split".into(),
                constraint_expr: "compound==true".into(),
            });
        }

        let intent_signature = nodes
            .iter()
            .map(|n| n.canonical_key.as_str())
            .collect::<Vec<_>>()
            .join("|");

        let graph = QueryGraph {
            query_text: query_text.to_string(),
            domain: sem.domain,
            nodes,
            edges,
            global_clauses,
            intent_signature,
        };

        (graph, sem)
    }

    fn default_node0_clauses(sem: &ParsedSemantics) -> Vec<Clause> {
        vec![
            Clause {
                role: "domain".into(),
                value: sem.domain.as_str().into(),
                polarity: 0,
                weight: 0.7,
                numeric_value: None,
                comparator: None,
            },
            Clause {
                role: "action".into(),
                value: sem.action.clone(),
                polarity: sem.action_polarity,
                weight: 2.2,
                numeric_value: None,
                comparator: None,
            },
            Clause {
                role: "entity".into(),
                value: sem.entity.clone(),
                polarity: 0,
                weight: 1.2,
                numeric_value: None,
                comparator: None,
            },
        ]
    }

    /// Compile conflicted gap edges `E_gap` into a minimal surgical patch subquery `x_patch`.
    pub fn compile_gap_subquery(
        &self,
        graph: &QueryGraph,
        gap_edges: &[SheafEdge],
    ) -> (String, Vec<usize>) {
        let mut gap_nodes = BTreeSet::new();
        let mut exprs = Vec::with_capacity(gap_edges.len());
        for e in gap_edges {
            gap_nodes.insert(e.u);
            gap_nodes.insert(e.v);
            exprs.push(format!("[{}] {}", e.edge_type.as_str(), e.label));
        }
        let patch_query = format!(
            "[SURGICAL_PATCH domain={}] Resolve boundary conflict ({}): {}",
            graph.domain.as_str(),
            exprs.join(", "),
            graph.query_text
        );
        (patch_query, gap_nodes.into_iter().collect())
    }

    /// Encode a verified Oracle outcome into a continuous target stalk vector `v_u^* in R^{stalk_dim}`.
    pub fn encode_target_stalk(
        &self,
        conclusion_code: &str,
        node_canonical_key: &str,
        sem: &ParsedSemantics,
    ) -> Vec<f32> {
        let mut vec = vec![0.0_f32; self.stalk_dim];
        let block = self.stalk_dim / 4;

        let mut rng0 = Mulberry32::new(fnv1a32(&format!(
            "sub_num::{conclusion_code}::{}::{}",
            sem.numeric_metric.as_deref().unwrap_or("none"),
            sem.numeric_comparator.map(|c| c.as_str()).unwrap_or("eq")
        )));
        for item in vec.iter_mut().take(block) {
            *item = ((rng0.next_f64() * 2.0 - 1.0) * 0.85) as f32;
        }

        let mut rng1 = Mulberry32::new(fnv1a32(&format!(
            "sub_neg::{conclusion_code}::p{}::sp{}",
            sem.action_polarity, sem.secondary_polarity
        )));
        for item in vec.iter_mut().take(2 * block).skip(block) {
            *item = ((rng1.next_f64() * 2.0 - 1.0) * 0.85) as f32;
        }

        let mut rng2 = Mulberry32::new(fnv1a32(&format!(
            "sub_cau::{conclusion_code}::{}::pp{}",
            sem.precondition.as_deref().unwrap_or("none"),
            sem.precondition_polarity
        )));
        for item in vec.iter_mut().take(3 * block).skip(2 * block) {
            *item = ((rng2.next_f64() * 2.0 - 1.0) * 0.85) as f32;
        }

        let mut rng3 = Mulberry32::new(fnv1a32(&format!(
            "sub_ent::{}::{}::{conclusion_code}",
            sem.domain.as_str(),
            sem.entity
        )));
        let mut noise_rng = Mulberry32::new(fnv1a32(node_canonical_key));
        for item in vec.iter_mut().skip(3 * block) {
            *item = ((rng3.next_f64() * 2.0 - 1.0) * 0.8
                + (noise_rng.next_f64() * 2.0 - 1.0) * 0.08) as f32;
        }

        vec
    }
}
