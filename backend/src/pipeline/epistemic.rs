//! Phase 6 Zero-Lexicon Epistemic Scope & Temporal Decay (`epistemic.rs`).
//!
//! Replaces all hardcoded temporal/personal/pronoun/style natural-language regexes with:
//!   1. Strict Protocol & Scope Isolation (`L1Private`, `L2GlobalShared`, `Bypass`)
//!   2. Pure mathematical exponential half-life decay $w(\Delta t) = 2^{-\Delta t / \tau_{1/2}}$
//!      where $\tau_{1/2}$ is dynamically calibrated at runtime by `LatentProbes` (`p_volatile`)
//!      and `OnlineDriftHalfLifeTracker` (zero temporal keywords).
//!   3. Structural whitespace normalization only (zero polite/style phrase lists).

use serde::{Deserialize, Serialize};

use crate::domain::{BypassReason, EdkvmConfig};
use crate::pipeline::guard::{RequestScope, SecurityGuard};

/// Hierarchical cache visibility tier determined by epistemic and protocol scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum CacheTier {
    /// Strict tenant + user + system-prompt isolated cache (private or non-global requests).
    L1Private,
    /// Cross-tenant shared semantic cache (public/shared knowledge within identical protocol contract).
    L2GlobalShared,
    /// Bypass cache read/write completely (PII/secrets, volatile/real-time, tools, high-temp, multimodal).
    Bypass,
}

impl CacheTier {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::L1Private => "L1_PRIVATE",
            Self::L2GlobalShared => "L2_GLOBAL_SHARED",
            Self::Bypass => "BYPASS",
        }
    }
}

/// Knowledge temporal half-life bucket for continuous decay $w(\Delta t) = 2^{-\Delta t / \tau_{1/2}}$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TemporalHalfLife {
    /// Real-time / volatile intent (bypass cache).
    ZeroVolatile,
    /// Short half-life (default 2 hours, dynamically shortened on empirical drift).
    Short,
    /// Medium half-life (default 30 days, dynamically adapted by `OnlineDriftHalfLifeTracker`).
    Medium,
    /// Long / evergreen half-life (365 days).
    Eternal,
}

impl TemporalHalfLife {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ZeroVolatile => "volatile_0s",
            Self::Short => "short_24h",
            Self::Medium => "medium_30d",
            Self::Eternal => "eternal_365d",
        }
    }

    pub const fn half_life_secs(self) -> f64 {
        match self {
            Self::ZeroVolatile => 0.0,
            Self::Short => 7_200.0,
            Self::Medium => 2_592_000.0,
            Self::Eternal => 31_536_000.0,
        }
    }
}

/// Epistemic assessment returned before embedding (refined post-embedding by `LatentProbes`).
#[derive(Debug, Clone)]
pub struct EpistemicAssessment {
    pub tier: CacheTier,
    pub half_life: TemporalHalfLife,
    pub half_life_secs: f64,
    pub content_key_query: String,
    pub style_directive: Option<String>,
    pub effective_namespace: String,
    pub was_decontextualized: bool,
    pub taint_reason: Option<String>,
}

/// Pure exponential temporal decay weight $w(\Delta t) = 2^{-\Delta t / \tau_{1/2}} \in (0, 1]$.
#[inline]
pub fn temporal_decay_weight(age_secs: f64, half_life_secs: f64) -> f64 {
    if half_life_secs <= 0.0 {
        return 0.0;
    }
    if age_secs <= 0.0 {
        return 1.0;
    }
    2.0_f64.powf(-(age_secs / half_life_secs)).clamp(0.0, 1.0)
}

/// Zero-lexicon whitespace normalization (preserves semantic text verbatim without style phrase lists).
pub fn decouple_content_and_style(raw_query: &str) -> (String, Option<String>) {
    let collapsed = raw_query.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed = collapsed.trim().to_string();
    (trimmed, None)
}

/// Zero-lexicon multi-turn contextualization: preserves multi-turn context via structural
/// concatenation without hardcoded pronoun word lists.
pub fn decontextualize_followup(query: &str, multi_turn_context: Option<&str>) -> (String, bool) {
    let trimmed = query.trim();
    let Some(ctx) = multi_turn_context.map(str::trim).filter(|c| !c.is_empty()) else {
        return (trimmed.to_string(), false);
    };
    if trimmed.chars().count() >= 160 {
        return (trimmed.to_string(), false);
    }
    let tail: String = ctx
        .chars()
        .rev()
        .take(220)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    (format!("[ctx] {tail} | {trimmed}"), true)
}

/// Pre-embedding epistemic & protocol scope assessment (ZERO natural-language lexicons).
///
/// Post-embedding semantic PII & volatile classification is performed immediately after `bge-m3`
/// encoding via `LatentProbes::score_query(&dense_emb)` in `< 0.01ms`.
pub fn assess_epistemic_scope(
    raw_query: &str,
    scope: &RequestScope,
    config: &EdkvmConfig,
) -> EpistemicAssessment {
    let bypass_reason = SecurityGuard::inspect_request(raw_query, scope, config);
    let (base_clean, style_directive) = decouple_content_and_style(raw_query);

    if bypass_reason != BypassReason::None {
        return EpistemicAssessment {
            tier: CacheTier::Bypass,
            half_life: TemporalHalfLife::ZeroVolatile,
            half_life_secs: 0.0,
            content_key_query: base_clean,
            style_directive,
            effective_namespace: scope.namespace_key(config.strict_tenant_isolation),
            was_decontextualized: false,
            taint_reason: Some(bypass_reason.as_str().to_string()),
        };
    }

    let (content_key_query, was_decontextualized) =
        decontextualize_followup(&base_clean, scope.multi_turn_context.as_deref());

    let protocol_suffix = scope.protocol_partition_suffix();
    let has_multi_turn = scope.multi_turn_context.is_some();
    let can_use_l2 = config.enable_l2_global_sharing && !has_multi_turn;

    let (tier, effective_namespace, taint_reason) = if can_use_l2 {
        let l2_ns = if scope.system_fingerprint == "default" {
            format!("l2_global::shared{protocol_suffix}")
        } else {
            format!(
                "l2_global::shared::{}{protocol_suffix}",
                scope.system_fingerprint
            )
        };
        (CacheTier::L2GlobalShared, l2_ns, None)
    } else {
        (
            CacheTier::L1Private,
            scope.namespace_key(config.strict_tenant_isolation),
            has_multi_turn.then(|| "UNRESOLVED_MULTITURN_CONTEXT".to_string()),
        )
    };

    EpistemicAssessment {
        tier,
        half_life: TemporalHalfLife::Medium,
        half_life_secs: TemporalHalfLife::Medium.half_life_secs(),
        content_key_query,
        style_directive,
        effective_namespace,
        was_decontextualized,
        taint_reason,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn epistemic_scope_isolates_protocol_and_system_prompt_without_lexicons() {
        let cfg = EdkvmConfig {
            enable_l2_global_sharing: true,
            ..Default::default()
        };
        let s_pub = RequestScope::from_metadata(Some("t1"), Some("u1"), None);
        let a_pub = assess_epistemic_scope("What is Raft consensus?", &s_pub, &cfg);
        assert_eq!(a_pub.tier, CacheTier::L2GlobalShared);
        assert_eq!(a_pub.effective_namespace, "l2_global::shared");

        let s_sys_a = RequestScope::from_metadata(Some("t1"), Some("u1"), Some("You are a DBA."));
        let s_sys_b = RequestScope::from_metadata(Some("t2"), Some("u2"), Some("You are a DBA."));
        let s_sys_c =
            RequestScope::from_metadata(Some("t2"), Some("u2"), Some("You are a lawyer."));
        let a_sys_a = assess_epistemic_scope("What is Raft consensus?", &s_sys_a, &cfg);
        let a_sys_b = assess_epistemic_scope("What is Raft consensus?", &s_sys_b, &cfg);
        let a_sys_c = assess_epistemic_scope("What is Raft consensus?", &s_sys_c, &cfg);
        assert_eq!(a_sys_a.tier, CacheTier::L2GlobalShared);
        assert_eq!(a_sys_a.effective_namespace, a_sys_b.effective_namespace);
        assert_ne!(a_sys_a.effective_namespace, a_sys_c.effective_namespace);
        assert_ne!(a_sys_a.effective_namespace, a_pub.effective_namespace);

        let cfg_priv = EdkvmConfig {
            enable_l2_global_sharing: false,
            ..Default::default()
        };
        let a_priv = assess_epistemic_scope("What is Raft consensus?", &s_sys_a, &cfg_priv);
        assert_eq!(a_priv.tier, CacheTier::L1Private);

        let a_pii = assess_epistemic_scope("My email is dev@example.com", &s_pub, &cfg);
        assert_eq!(a_pii.tier, CacheTier::Bypass);
    }

    #[test]
    fn exponential_temporal_decay_math_is_exact() {
        assert!((temporal_decay_weight(0.0, 100.0) - 1.0).abs() < 1e-9);
        assert!((temporal_decay_weight(100.0, 100.0) - 0.5).abs() < 1e-9);
        assert!((temporal_decay_weight(200.0, 100.0) - 0.25).abs() < 1e-9);
        assert_eq!(temporal_decay_weight(10.0, 0.0), 0.0);
    }
}
