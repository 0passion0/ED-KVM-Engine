//! Four-Dimensional Epistemic Scope & Decontextualization Promotion Engine.
//!
//! Maximizes safe cross-user sharing in the L2 global knowledge pool without compromising
//! privacy, temporal freshness, or multi-turn context fidelity:
//!   1. **PII / Tenant Taint Isolation**: PII/secret/private-flagged queries stay in L1 Private or Bypass.
//!   2. **Physical Temporal Half-Life (`tau_{1/2}`)**: Replaces brittle fixed TTL with continuous
//!      exponential decay (`0.5^(age / tau)`); volatile real-time queries get `tau = 0` (`Bypass`).
//!   3. **Decontextualization Promotion**: Resolves lightweight anaphora in general multi-turn follow-ups
//!      into standalone self-contained questions so multi-turn traffic promotes safely into L2 Shared.
//!   4. **Content-Style Decoupling**: Strips pure formatting/style directives from the semantic lookup
//!      key so different System Prompt styles share the same high-intelligence L2 knowledge core.

use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::domain::EdkvmConfig;
use crate::pipeline::guard::{RequestScope, SecurityGuard};

/// Cache storage tier determined by four-dimensional epistemic analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum CacheTier {
    /// Strictly isolated to `tenant::user[::sys_fp]` (private data, explicit tenant scope).
    L1Private,
    /// Cross-user globally shared knowledge pool (`global::l2_shared`).
    L2GlobalShared,
    /// Must never be cached or read from cache (PII/credentials, tool loops, real-time volatile).
    Bypass,
}

impl CacheTier {
    /// Wire label for HTTP headers and Prometheus labels.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::L1Private => "L1_PRIVATE",
            Self::L2GlobalShared => "L2_GLOBAL_SHARED",
            Self::Bypass => "BYPASS",
        }
    }
}

/// Physical knowledge decay class governing retrieval score decay (`0.5^(age / tau)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TemporalHalfLife {
    /// Eternal/foundational facts, math, algorithms, history (`tau = 365 days`).
    Eternal,
    /// Technical/business/policy knowledge (`tau = 30 days`).
    Medium,
    /// Fast-moving releases, recent events, seasonal topics (`tau = 24 hours`).
    Short,
    /// Real-time live state (weather, stock price, current time, order balance): `tau = 0` -> Bypass.
    ZeroVolatile,
}

impl TemporalHalfLife {
    /// Physical half-life duration in seconds (`0.0` means immediate volatile bypass).
    pub const fn half_life_secs(self) -> f64 {
        match self {
            Self::Eternal => 365.0 * 86_400.0,
            Self::Medium => 30.0 * 86_400.0,
            Self::Short => 86_400.0,
            Self::ZeroVolatile => 0.0,
        }
    }

    /// Stable label for diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Eternal => "eternal_365d",
            Self::Medium => "medium_30d",
            Self::Short => "short_24h",
            Self::ZeroVolatile => "volatile_0s",
        }
    }
}

/// Compute continuous exponential temporal decay weight in `[0.0, 1.0]`.
#[inline]
pub fn temporal_decay_weight(age_secs: f64, half_life_secs: f64) -> f64 {
    if half_life_secs <= 0.0 {
        return 0.0;
    }
    if age_secs <= 0.0 {
        return 1.0;
    }
    0.5_f64.powf(age_secs / half_life_secs).clamp(0.0, 1.0)
}

/// Complete epistemic classification produced for every incoming request.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EpistemicAssessment {
    pub tier: CacheTier,
    pub half_life: TemporalHalfLife,
    pub half_life_secs: f64,
    pub effective_namespace: String,
    pub decontextualized_query: String,
    pub content_key_query: String,
    pub was_decontextualized: bool,
    pub style_directive: Option<String>,
    pub taint_reason: Option<String>,
}

fn style_directive_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:\b(?:please\s+)?(?:answer|reply|respond|explain|format|write)\s+(?:in|as|using)\s+(?:bullet\s+points?|markdown|json|one\s+sentence|concise\s+english|plain\s+text|a\s+table)\b\.?|(?:请用|请以|用)(?:简洁中文|要点列表|条列|markdown|json|表格|一句话)(?:回答|回复|输出|总结)[。！!]?)",
        )
        .expect("valid style directive regex")
    })
}

fn anaphora_followup_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:^\s*(?:what\s+about|how\s+does|how\s+do|why\s+does|can|does|is|are|where\s+is|when\s+was)\s+(?:it|its|they|them|their|that|this|he|she)\b|\b(?:for\s+it|of\s+it|about\s+it|with\s+it|its\s+[a-z]+)\b|它们|这东西|这个东西|这个协议|这个算法|该方案|上面那个|刚才那个)",
        )
        .expect("valid anaphora regex")
    })
}

/// Matches standalone Chinese pronoun `它` while excluding compounds like `其它` / `它山` / `它人`.
fn find_standalone_zh_ta(text: &str) -> Option<(usize, usize)> {
    let mut iter = text.char_indices().peekable();
    let mut prev: Option<char> = None;
    while let Some((idx, ch)) = iter.next() {
        if ch == '它' {
            let next = iter.peek().map(|&(_, nc)| nc);
            if prev != Some('其') && !matches!(next, Some('山' | '人')) {
                return Some((idx, idx + ch.len_utf8()));
            }
        }
        prev = Some(ch);
    }
    None
}

fn current_utc_year() -> i64 {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(1_735_689_600);
    // Howard Hinnant's civil-from-days algorithm over UTC epoch days.
    let z = secs.div_euclid(86_400) + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    y + i64::from(m <= 2)
}

fn zero_volatile_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:\b(?:weather\s+(?:in|today|now|forecast)|stock\s+price|share\s+price|exchange\s+rate|current\s+time|right\s+now|live\s+score|breaking\s+news|bitcoin\s+price|btc\s+price|today's\s+news)\b|实时天气|今天.*天气|当前天气|股市行情|实时股价|今日股价|当前汇率|现在几点|实时行情|最新股价)",
        )
        .expect("valid zero volatile regex")
    })
}

fn short_half_life_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        let yr = current_utc_year();
        let pattern = format!(
            r"(?i)(?:\b(?:latest|newest|recent|this\s+year|this\s+month|current\s+version|{}|{}|{}|trending|release\s+notes)\b|最新|最近|今年|本月|新版本|刚发布)",
            yr - 1,
            yr,
            yr + 1
        );
        Regex::new(&pattern).expect("valid short half-life regex")
    })
}

fn eternal_half_life_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:\b(?:theorem|algorithm|formula|capital\s+of|born\s+in|invented|discovered|chemical|equation|derivative|integral|gravity|photosynthesis|how\s+many|calculate|what\s+is\s+the\s+sum|who\s+wrote|who\s+founded)\b|定理|算法|公式|原理|首都|历史|数学|化学|物理|计算)",
        )
        .expect("valid eternal half-life regex")
    })
}

fn private_personal_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:\b(?:my\s+company|our\s+internal|confidential|proprietary|private\s+repo|my\s+account|my\s+resume|my\s+medical)\b|我司内部|公司机密|仅限内部|我的简历|我的病例|我的订单|私人笔记)",
        )
        .expect("valid private taint regex")
    })
}

/// Extract the most salient topic subject from the prior conversation turn for decontextualization.
fn extract_anchor_subject_from_prior(prior_context: &str) -> Option<String> {
    // Take the latest user turn inside `role:content | role:content`.
    let latest_user = prior_context
        .split('|')
        .rev()
        .map(str::trim)
        .find_map(|seg| seg.strip_prefix("user:").map(str::trim))
        .unwrap_or(prior_context.trim());

    if latest_user.is_empty() {
        return None;
    }

    // Prefer capitalized proper noun phrases or quoted/technical entities in EN, or leading noun phrase in CN.
    static PROPER_RE: OnceLock<Regex> = OnceLock::new();
    let proper_re = PROPER_RE.get_or_init(|| {
        Regex::new(r"\b([A-Z][A-Za-z0-9_+.-]{1,}(?:\s+[A-Z][A-Za-z0-9_+.-]{1,}){0,3})\b")
            .expect("valid proper noun regex")
    });
    for caps in proper_re.captures_iter(latest_user) {
        let cand = caps[1].trim();
        let lower = cand.to_lowercase();
        if !matches!(
            lower.as_str(),
            "what"
                | "how"
                | "why"
                | "when"
                | "where"
                | "who"
                | "which"
                | "can"
                | "does"
                | "is"
                | "are"
                | "the"
                | "explain"
                | "tell"
                | "describe"
        ) {
            return Some(cand.to_string());
        }
    }

    // Chinese fallback: extract key subject before 什么是/的原理/是什么/有什么.
    let cleaned = latest_user
        .replace("请问", "")
        .replace("什么是", "")
        .replace("是什么", "")
        .replace("的原理", "")
        .replace("怎么用", "")
        .replace(['？', '?'], "");
    let trimmed = cleaned.trim();
    if !trimmed.is_empty() && trimmed.chars().count() <= 24 {
        return Some(trimmed.to_string());
    }
    // Fall back to first 24 chars of prior user prompt.
    let snippet: String = trimmed.chars().take(24).collect();
    if snippet.is_empty() {
        None
    } else {
        Some(snippet)
    }
}

/// Strip presentation/formatting & polite meta-directives from `query` so L2 caches pure semantic content
/// identically for both single-turn requests and DAG atomic subqueries.
pub fn decouple_content_and_style(query: &str) -> (String, Option<String>) {
    let re = style_directive_regex();
    let mut working = query.trim().to_string();
    let mut styles: Vec<String> = Vec::new();
    if let Some(m) = re.find(&working) {
        let style = m.as_str().trim().to_string();
        let content = re
            .replace_all(&working, " ")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        if !content.is_empty() {
            working = content;
            styles.push(style);
        }
    }
    let (cleaned, meta_dir) = crate::pipeline::dag::strip_meta_and_style_directives(&working);
    if let Some(md) = meta_dir {
        styles.push(md);
    }
    let style_opt = if styles.is_empty() {
        None
    } else {
        Some(styles.join(" | "))
    };
    (cleaned, style_opt)
}

/// True if `text` contains explicit pronominal/deictic anaphora referring to an external turn.
pub fn contains_anaphora(text: &str) -> bool {
    anaphora_followup_regex().is_match(text) || find_standalone_zh_ta(text).is_some()
}

/// Attempt lightweight decontextualization of a multi-turn follow-up into a standalone question.
pub fn decontextualize_followup(query: &str, multi_turn_context: Option<&str>) -> (String, bool) {
    let Some(prior) = multi_turn_context.map(str::trim).filter(|s| !s.is_empty()) else {
        return (query.trim().to_string(), false);
    };

    // Only rewrite if the query contains explicit anaphora / ellipsis referring to prior context.
    if !contains_anaphora(query) {
        return (query.trim().to_string(), false);
    }

    let Some(subject) = extract_anchor_subject_from_prior(prior) else {
        return (query.trim().to_string(), false);
    };

    // Replace leading pronouns cleanly with the resolved topic subject.
    static PRONOUN_EN: OnceLock<Regex> = OnceLock::new();
    let en_re = PRONOUN_EN.get_or_init(|| {
        Regex::new(r"(?i)\b(?:it|its|that|this|they|them|their)\b").expect("valid pronoun regex")
    });
    static PRONOUN_CN: OnceLock<Regex> = OnceLock::new();
    let cn_re = PRONOUN_CN.get_or_init(|| {
        Regex::new(r"(?:它们|这个东西|这东西|这个协议|这个算法|该方案|上面那个|刚才那个)")
            .expect("valid cn pronoun regex")
    });

    let rewritten = if cn_re.is_match(query) {
        cn_re.replace(query, subject.as_str()).into_owned()
    } else if let Some((start, end)) = find_standalone_zh_ta(query) {
        format!("{}{}{}", &query[..start], subject, &query[end..])
    } else if en_re.is_match(query) {
        en_re.replace(query, subject.as_str()).into_owned()
    } else {
        format!("[Topic: {subject}] {}", query.trim())
    };

    (rewritten.trim().to_string(), true)
}

/// Classify a request across all 4 epistemic dimensions:
/// `(PII/Tenant Taint, Temporal Half-Life, Decontextualization, Content-Style Decoupling)`.
pub fn assess_epistemic_scope(
    query: &str,
    scope: &RequestScope,
    config: &EdkvmConfig,
) -> EpistemicAssessment {
    // Dimension 1a: Hard security / Agent / Volatility bypasses (never cached in L1 or L2).
    let guard = SecurityGuard::inspect_request(query, scope, config);
    if guard.is_bypassed() {
        return EpistemicAssessment {
            tier: CacheTier::Bypass,
            half_life: TemporalHalfLife::ZeroVolatile,
            half_life_secs: 0.0,
            effective_namespace: scope.namespace_key(config.strict_tenant_isolation),
            decontextualized_query: query.trim().to_string(),
            content_key_query: query.trim().to_string(),
            was_decontextualized: false,
            style_directive: None,
            taint_reason: Some(guard.as_str().to_string()),
        };
    }

    // Dimension 1b: Trivial < 4-char opaque tokens (e.g., "NS", "ok", "yes", "1") carry no
    // self-contained semantic intent and must never pollute cross-user shared KV cache.
    if query.trim().chars().count() < 4 {
        return EpistemicAssessment {
            tier: CacheTier::Bypass,
            half_life: TemporalHalfLife::ZeroVolatile,
            half_life_secs: 0.0,
            effective_namespace: scope.namespace_key(config.strict_tenant_isolation),
            decontextualized_query: query.trim().to_string(),
            content_key_query: query.trim().to_string(),
            was_decontextualized: false,
            style_directive: None,
            taint_reason: Some("TRIVIAL_OPAQUE_QUERY".to_string()),
        };
    }

    // Dimension 3: Decontextualization promotion for general multi-turn follow-ups.
    let (decontextualized_query, was_decontextualized) =
        decontextualize_followup(query, scope.multi_turn_context.as_deref());

    // Re-check PII on the decontextualized string so private history never leaks into L2!
    let dectx_guard = SecurityGuard::inspect_request(&decontextualized_query, scope, config);
    if dectx_guard.is_bypassed() {
        return EpistemicAssessment {
            tier: CacheTier::Bypass,
            half_life: TemporalHalfLife::ZeroVolatile,
            half_life_secs: 0.0,
            effective_namespace: scope.namespace_key(config.strict_tenant_isolation),
            decontextualized_query,
            content_key_query: query.trim().to_string(),
            was_decontextualized,
            style_directive: None,
            taint_reason: Some(dectx_guard.as_str().to_string()),
        };
    }

    // Dimension 4: Content-Style decoupling so formatting prompts share L2 knowledge.
    let (content_key_query, style_directive) = decouple_content_and_style(&decontextualized_query);

    // Dimension 2: Physical Temporal Half-Life classification.
    if config.bypass_volatile_intents && zero_volatile_regex().is_match(&content_key_query) {
        return EpistemicAssessment {
            tier: CacheTier::Bypass,
            half_life: TemporalHalfLife::ZeroVolatile,
            half_life_secs: 0.0,
            effective_namespace: scope.namespace_key(config.strict_tenant_isolation),
            decontextualized_query,
            content_key_query,
            was_decontextualized,
            style_directive,
            taint_reason: Some("VOLATILE_HALF_LIFE_ZERO".to_string()),
        };
    }
    let half_life = if short_half_life_regex().is_match(&content_key_query) {
        TemporalHalfLife::Short
    } else if eternal_half_life_regex().is_match(&content_key_query) {
        TemporalHalfLife::Eternal
    } else {
        TemporalHalfLife::Medium
    };

    // Dimension 1b: L1 Private vs L2 Global Shared tier routing.
    let has_private_taint = private_personal_regex().is_match(&decontextualized_query)
        || scope
            .multi_turn_context
            .as_deref()
            .is_some_and(|ctx| !was_decontextualized && private_personal_regex().is_match(ctx));
    let has_unresolved_multiturn = scope.multi_turn_context.is_some() && !was_decontextualized;
    let explicit_tenant_lock = config.strict_tenant_isolation
        && !config.enable_l2_global_sharing
        && (scope.tenant_id != "public" || scope.user_id != "default");

    let (tier, effective_namespace, taint_reason) = if has_private_taint {
        (
            CacheTier::L1Private,
            scope.namespace_key(true),
            Some("PRIVATE_CONTENT_TAINT".to_string()),
        )
    } else if has_unresolved_multiturn {
        (
            CacheTier::L1Private,
            scope.namespace_key(true),
            Some("UNRESOLVED_MULTITURN_CONTEXT".to_string()),
        )
    } else if explicit_tenant_lock {
        (
            CacheTier::L1Private,
            scope.namespace_key(true),
            Some("TENANT_ISOLATION_POLICY".to_string()),
        )
    } else {
        let mut l2_ns =
            if scope.system_fingerprint != "default" && !scope.system_fingerprint.is_empty() {
                format!("global::l2_shared::{}", scope.system_fingerprint)
            } else {
                "global::l2_shared".to_string()
            };
        l2_ns.push_str(&scope.protocol_partition_suffix());
        (CacheTier::L2GlobalShared, l2_ns, None)
    };

    EpistemicAssessment {
        tier,
        half_life,
        half_life_secs: half_life.half_life_secs(),
        effective_namespace,
        decontextualized_query,
        content_key_query,
        was_decontextualized,
        style_directive,
        taint_reason,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pii_and_volatile_bypass_while_clean_general_promotes_to_l2_shared() {
        let cfg = EdkvmConfig {
            enable_l2_global_sharing: true,
            ..Default::default()
        };
        let scope = RequestScope::from_metadata(Some("tenant-a"), Some("user-1"), None);

        let clean = assess_epistemic_scope(
            "What is the capital of France? Please answer in bullet points.",
            &scope,
            &cfg,
        );
        assert_eq!(clean.tier, CacheTier::L2GlobalShared);
        assert_eq!(clean.half_life, TemporalHalfLife::Eternal);
        assert!(clean.style_directive.is_some());
        assert!(!clean.content_key_query.to_lowercase().contains("bullet"));

        let private =
            assess_epistemic_scope("Summarize my company confidential roadmap", &scope, &cfg);
        assert_eq!(private.tier, CacheTier::L1Private);

        let pii = assess_epistemic_scope(
            "My API key is sk-live1234567890abcdef, check it",
            &scope,
            &cfg,
        );
        assert_eq!(pii.tier, CacheTier::Bypass);

        let volatile = assess_epistemic_scope("今天北京实时天气和股市行情怎么样？", &scope, &cfg);
        assert_eq!(volatile.tier, CacheTier::Bypass);
        assert_eq!(volatile.half_life, TemporalHalfLife::ZeroVolatile);
    }

    #[test]
    fn decontextualization_promotes_general_multiturn_followup_to_l2() {
        let cfg = EdkvmConfig {
            enable_l2_global_sharing: true,
            ..Default::default()
        };
        let mut scope = RequestScope::from_metadata(Some("tenant-a"), Some("user-42"), None);
        scope.multi_turn_context =
            Some("user:Explain PostgreSQL MVCC | assistant:MVCC keeps row versions...".to_string());

        let assessed = assess_epistemic_scope("How does it handle vacuuming?", &scope, &cfg);
        assert!(assessed.was_decontextualized);
        assert!(
            assessed.decontextualized_query.contains("PostgreSQL MVCC"),
            "got: {}",
            assessed.decontextualized_query
        );
        assert_eq!(assessed.tier, CacheTier::L2GlobalShared);
    }

    #[test]
    fn exponential_half_life_decay_matches_physics() {
        let tau = TemporalHalfLife::Short.half_life_secs();
        assert!((temporal_decay_weight(0.0, tau) - 1.0).abs() < 1e-9);
        assert!((temporal_decay_weight(tau, tau) - 0.5).abs() < 1e-9);
        assert!((temporal_decay_weight(2.0 * tau, tau) - 0.25).abs() < 1e-9);
        assert_eq!(temporal_decay_weight(10.0, 0.0), 0.0);
    }

    #[test]
    fn standalone_zh_anaphora_excludes_qita_and_short_half_life_uses_current_year() {
        assert!(!contains_anaphora("其它方案相比 Raft 有哪些优缺点？"));
        assert!(contains_anaphora("它在网络分区恢复后如何选举？"));

        let cfg = EdkvmConfig {
            enable_l2_global_sharing: true,
            ..Default::default()
        };
        let scope = RequestScope::from_metadata(Some("t"), Some("u"), None);
        let yr = current_utc_year();
        let recent_q = format!("What changed in Kubernetes {yr} release?");
        let assessed = assess_epistemic_scope(&recent_q, &scope, &cfg);
        assert_eq!(assessed.half_life, TemporalHalfLife::Short);
    }
}
