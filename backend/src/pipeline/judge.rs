//! Asynchronous Intelligence Divergence Evaluator `d_intel(y_hat, y^*) in [0, 1]`.

use std::collections::{BTreeMap, BTreeSet};

use crate::domain::round_n;

#[derive(Debug, PartialEq, Eq)]
enum PolarityTag {
    Positive,
    Negative,
    Neutral,
}

struct ExtractedVerdict {
    primary_decision: &'static str,
    polarity_tag: PolarityTag,
    tier_tag: Option<&'static str>,
    constraints: BTreeSet<&'static str>,
}

fn extract_verdict(text: &str) -> ExtractedVerdict {
    let t = text.to_lowercase();
    let mut constraints = BTreeSet::new();

    if t.contains("关闭自动续费") || t.contains("不会自动扣款") {
        constraints.insert("no_auto_renew");
    }
    if t.contains("不发起当期退款") || t.contains("不予退款") {
        constraints.insert("no_refund");
    }
    if t.contains("脱敏") {
        constraints.insert("masked");
    }
    if t.contains("缺少") && t.contains("发票") {
        constraints.insert("missing_invoice");
    }

    let (primary_decision, polarity_tag, tier_tag) =
        if t.contains("开通会员成功") || t.contains("已为您激活") {
            ("ACTIVATE_SUBSCRIPTION", PolarityTag::Positive, None)
        } else if t.contains("执行取消订阅") || t.contains("已取消您的") {
            ("CANCEL_SUBSCRIPTION", PolarityTag::Negative, None)
        } else if t.contains("暂停订阅") {
            ("PAUSE_SUBSCRIPTION", PolarityTag::Neutral, None)
        } else if t.contains("批准全额退款") {
            ("APPROVE_REFUND", PolarityTag::Positive, None)
        } else if t.contains("拒绝全额退款") {
            ("REJECT_REFUND", PolarityTag::Negative, None)
        } else if t.contains("不予退款") {
            ("DECLINE_REFUND_BY_USER", PolarityTag::Negative, None)
        } else if t.contains("自动审批通过") || t.contains("l1 自动审批") {
            ("FINANCE_AUTO_APPROVE", PolarityTag::Positive, Some("L1"))
        } else if t.contains("需部门经理审批") {
            ("FINANCE_REQUIRE_MANAGER", PolarityTag::Neutral, Some("L2"))
        } else if t.contains("中额财务申请已批准") {
            (
                "FINANCE_MANAGER_APPROVED",
                PolarityTag::Positive,
                Some("L2_APPROVED"),
            )
        } else if t.contains("需 vp + cfo 双重审批") {
            (
                "FINANCE_REQUIRE_DUAL_EXEC",
                PolarityTag::Negative,
                Some("L3"),
            )
        } else if t.contains("大额财务申请已核准放行") {
            (
                "FINANCE_EXEC_APPROVED",
                PolarityTag::Positive,
                Some("L3_APPROVED"),
            )
        } else if t.contains("驳回财务申请") || t.contains("财务操作已拦截") {
            ("FINANCE_REJECTED", PolarityTag::Negative, Some("REJECT"))
        } else if t.contains("准予灰度发布") {
            ("DEVOPS_APPROVE_DEPLOY", PolarityTag::Positive, None)
        } else if t.contains("阻断生产发布") {
            ("DEVOPS_BLOCK_DEPLOY", PolarityTag::Negative, None)
        } else if t.contains("立即执行版本回滚") {
            ("DEVOPS_ROLLBACK", PolarityTag::Negative, None)
        } else if t.contains("触发弹性水平扩容") {
            ("DEVOPS_SCALE_OUT", PolarityTag::Positive, None)
        } else if t.contains("暂不扩容") {
            ("DEVOPS_HOLD_CAPACITY", PolarityTag::Neutral, None)
        } else if t.contains("拒绝数据导出") {
            ("POLICY_DENY_EXPORT", PolarityTag::Negative, None)
        } else if t.contains("批准受控脱敏导出") {
            ("POLICY_APPROVE_EXPORT", PolarityTag::Positive, None)
        } else if t.contains("带薪年假为 0 天") {
            ("POLICY_LEAVE_0", PolarityTag::Negative, Some("0d"))
        } else if t.contains("享有 5 天带薪年假") {
            ("POLICY_LEAVE_5", PolarityTag::Positive, Some("5d"))
        } else if t.contains("享有 10 天带薪年假") {
            ("POLICY_LEAVE_10", PolarityTag::Positive, Some("10d"))
        } else if t.contains("享有 15 天带薪年假") {
            ("POLICY_LEAVE_15", PolarityTag::Positive, Some("15d"))
        } else if t.contains("权限拒绝/已吊销") {
            ("POLICY_DENY_ACCESS", PolarityTag::Negative, None)
        } else if t.contains("已授予受控最小权限") {
            ("POLICY_GRANT_ACCESS", PolarityTag::Positive, None)
        } else if t.contains("本地流形草稿") {
            ("UNVERIFIED_DRAFT", PolarityTag::Neutral, None)
        } else {
            ("UNKNOWN", PolarityTag::Neutral, None)
        };

    ExtractedVerdict {
        primary_decision,
        polarity_tag,
        tier_tag,
        constraints,
    }
}

fn char_bigram_f1(a: &str, b: &str) -> f64 {
    let clean = |s: &str| -> Vec<char> {
        s.chars()
            .filter(|c| !c.is_whitespace() && !"【】()（），。、：:；;,.!?".contains(*c))
            .flat_map(|c| c.to_lowercase())
            .collect()
    };

    let sa = clean(a);
    let sb = clean(b);
    if sa.len() < 2 || sb.len() < 2 {
        return if sa == sb { 1.0 } else { 0.0 };
    }

    let mut set_a: BTreeMap<(char, char), usize> = BTreeMap::new();
    for w in sa.windows(2) {
        *set_a.entry((w[0], w[1])).or_insert(0) += 1;
    }

    let mut overlap = 0_usize;
    for w in sb.windows(2) {
        if let Some(cnt) = set_a.get_mut(&(w[0], w[1])) {
            if *cnt > 0 {
                overlap += 1;
                *cnt -= 1;
            }
        }
    }

    let precision = overlap as f64 / (sa.len() - 1) as f64;
    let recall = overlap as f64 / (sb.len() - 1) as f64;
    if precision + recall == 0.0 {
        0.0
    } else {
        (2.0 * precision * recall) / (precision + recall)
    }
}

/// Evaluates semantic & logical divergence between candidate output and upstream Oracle ground truth.
#[derive(Debug, Default, Clone)]
pub struct IntelligenceJudge;

impl IntelligenceJudge {
    /// Compute normalized intelligence divergence `d_intel in [0, 1]`.
    pub fn evaluate_divergence(&self, candidate_text: &str, oracle_text: &str) -> f64 {
        if candidate_text.trim() == oracle_text.trim() {
            return 0.0;
        }

        let cand = extract_verdict(candidate_text);
        let truth = extract_verdict(oracle_text);

        if cand.primary_decision == "UNVERIFIED_DRAFT" {
            return 0.95;
        }

        if cand.primary_decision != "UNKNOWN" && cand.primary_decision == truth.primary_decision {
            let mut penalty = 0.0;
            for c in &truth.constraints {
                if !cand.constraints.contains(c) {
                    penalty += 0.35;
                }
            }
            for c in &cand.constraints {
                if !truth.constraints.contains(c) {
                    penalty += 0.25;
                }
            }
            let lexical_gap = (1.0 - char_bigram_f1(candidate_text, oracle_text)).max(0.0) * 0.08;
            return round_n(penalty + lexical_gap, 4).min(1.0);
        }

        if cand.primary_decision != "UNKNOWN" && truth.primary_decision != "UNKNOWN" {
            if cand.polarity_tag != truth.polarity_tag {
                return 1.0;
            }
            if cand.tier_tag != truth.tier_tag {
                return 0.85;
            }
            return 0.8;
        }

        let f1 = char_bigram_f1(candidate_text, oracle_text);
        round_n((1.0 - f1).max(0.0), 4).min(1.0)
    }
}
