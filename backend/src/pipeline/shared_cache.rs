//! Enterprise Shared Production KV Gateway (`SharedKvGateway`).
//!
//! Orchestrates all 4 high-dimensional architectural upgrades in one lock-free, Fail-Open pipeline:
//!   1. **Four-Dimensional Epistemic Scope** (`L1Private`, `L2GlobalShared`, `Bypass`, temporal
//!      half-life decay, multi-turn decontextualization promotion, content-style decoupling).
//!   2. **Causal Semantic DAG + Topological Wavefront Partial-Hit + VoI Delta Router +
//!      Dual-Track Fusion + Async Write-Amplified Atomization**.
//!   3. **Semantic Singleflight** (Ring-LSH + complex polarity coalescing across concurrent misses).
//!   4. **Universal 5-Invariant Complex-Symbolic Guard** paired with real full-resolution dense
//!      embeddings (`CompositeDenseEmbedder::embed_raw_normalized`), W-TinyLFU + Epoch governance,
//!      Conformal Risk Control (CRC) + E-Process quality monitoring, and Prometheus observability.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};
use std::time::{Duration, Instant};

use dashmap::DashMap;
use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::adapters::embedder::CompositeDenseEmbedder;
use crate::adapters::oracle::estimate_tokens;
use crate::adapters::storage::{
    cosine_sim_f32, CacheEntryRecord, ClusterSyncEvent, InMemoryL2StorageBackend,
    PostgresPgVectorBackend, RedisSyncBus, StorageBackend,
};
use crate::core::crc::ConformalRiskController;
use crate::core::fhrr::fnv1a32;
use crate::core::wtinylfu::LifecycleStats;
use crate::domain::{
    current_epoch_ms, round_n, BypassReason, CrcStatus, EdkvmConfig, EdkvmResult, RouteTier,
};
use crate::pipeline::dag::{
    atomize_full_response, CausalDagDecomposer, CausalQueryDag, VoIConfig, VoIDecision,
    VoIDeltaRouter,
};
use crate::pipeline::epistemic::{assess_epistemic_scope, CacheTier, EpistemicAssessment};
use crate::pipeline::fusion::DualTrackFusionEngine;
use crate::pipeline::guard::{RequestScope, SecurityGuard};
use crate::pipeline::judge::IntelligenceJudge;
use crate::pipeline::resilience::{
    retry_with_backoff, ApiKeyAuthenticator, CircuitBreaker, CircuitBreakerSnapshot,
    TokenBucketLimiter,
};
use crate::pipeline::singleflight::{
    FlightTicket, InFlightSignature, SemanticSingleflight, SingleflightPayload, SingleflightStats,
};
use crate::ports::{
    EmbedderRuntimeConfig, OraclePort, OracleRuntimeConfig, SlmRendererPort, UpstreamChatContext,
};

const CLIFFORD_DIM: usize = 16;

/// Interrogative semantic answer-type class used to prevent cross-attribute collisions
/// (e.g., `"When was X born?"` vs `"Where was X born?"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterrogativeType {
    Person,
    Location,
    Temporal,
    Quantity,
    Reason,
    Method,
    Boolean,
    General,
}

/// Universal 5-invariant symbolic & Clifford exterior-algebra fingerprint extracted from any text.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SymbolicFingerprint {
    /// Sorted canonical numeric multiset (integers, decimals, percentages, normalized word numbers).
    pub numbers: Vec<String>,
    /// Bit 0 = negation parity; bits 1..64 = directional/antonym polarity markers.
    pub polarity_mask: u64,
    /// Opposite antonym group presence mask (to detect opposing poles across pairs).
    pub antonym_group_mask: u64,
    /// Exact hash of the numeric multiset for fast Ring-LSH singleflight partitioning.
    pub numeric_sig: u64,
    /// Ordered salient content tokens (lowercased, stopwords removed).
    pub content_tokens: Vec<String>,
    /// Ordered named entities / proper nouns / rare capitalized identifiers.
    pub ordered_entities: Vec<String>,
    /// Directional preposition -> head content token bindings (`from->york`, `to->florida`, etc.).
    pub prep_bindings: BTreeMap<String, Vec<String>>,
    /// Unit-normalized Clifford antisymmetric bivector (`CLIFFORD_DIM * (CLIFFORD_DIM - 1) / 2 = 120` components).
    pub clifford_bivector: Vec<f32>,
    /// Semantic interrogative answer type.
    pub interrogative: InterrogativeType,
}

/// Result of checking symbolic + Clifford guard compatibility between query and candidate.
#[derive(Debug, Clone)]
pub struct SymbolicGuardVerdict {
    pub passed: bool,
    pub reason: &'static str,
    pub clifford_sim: f64,
    pub entity_jaccard: f64,
    pub token_jaccard: f64,
}

/// Complete outcome returned by `SharedKvGateway::handle_chat_query`.
#[derive(Debug, Clone)]
pub struct SharedGatewayOutcome {
    pub response_text: String,
    pub route: RouteTier,
    pub cache_tier: CacheTier,
    pub namespace: String,
    pub guard_reason: BypassReason,
    pub writeback_skipped: bool,
    pub was_partial_hit: bool,
    pub was_coalesced: bool,
    pub was_decontextualized: bool,
    pub dag_node_count: usize,
    pub dag_cached_nodes: usize,
    pub dag_miss_nodes: usize,
    pub similarity_score: f64,
    pub risk_score: f64,
    pub lambda_t: f64,
    pub prompt_tokens_est: usize,
    pub output_tokens_est: usize,
    pub upstream_prompt_tokens: usize,
    pub upstream_output_tokens: usize,
    pub tokens_saved_est: usize,
    pub output_tokens_saved_est: usize,
    pub latency_ms: f64,
    pub tool_calls: Option<Vec<serde_json::Value>>,
    pub fail_open_triggered: bool,
}

/// Comprehensive production observability snapshot returned by `GET /v1/admin/stats`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AdminStatsSnapshot {
    pub backend_mode: String,
    pub redis_sync_enabled: bool,
    pub redis_published_events: u64,
    pub redis_publish_errors: u64,
    pub total_requests: u64,
    pub l1_private_hits: u64,
    pub l2_global_hits: u64,
    pub full_cache_hit_rate: f64,
    pub dag_partial_hits: u64,
    pub dag_partial_hit_rate: f64,
    pub dag_atomized_entries: u64,
    pub decontextualized_promotions: u64,
    pub symbolic_guard_rejections: u64,
    pub bypass_requests: u64,
    pub upstream_calls: u64,
    pub fail_open_fallbacks: u64,
    pub total_prompt_tokens_est: u64,
    pub total_output_tokens_est: u64,
    pub upstream_prompt_tokens: u64,
    pub upstream_output_tokens: u64,
    pub input_token_savings_ratio: f64,
    pub output_token_savings_ratio: f64,
    pub total_token_savings_ratio: f64,
    pub avg_latency_ms: f64,
    pub singleflight: SingleflightStats,
    pub lifecycle: LifecycleStats,
    pub crc: CrcStatus,
    pub rolling_shadow_quality: f64,
    pub shadow_audit_count: u64,
    pub rate_limiter_rejected: u64,
    pub embedding_breaker: CircuitBreakerSnapshot,
    pub storage_breaker: CircuitBreakerSnapshot,
}

fn number_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\b\d+(?:[.,]\d+)?%?\b|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|hundred|thousand|million|billion|first|second|third|fourth|fifth)\b")
            .expect("valid number regex")
    })
}

fn word_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"[A-Za-z0-9][A-Za-z0-9'_-]*|[\p{Han}]{1,4}").expect("valid token regex")
    })
}

fn normalize_word_number(raw: &str) -> Option<String> {
    let lower = raw.to_ascii_lowercase();
    let mapped = match lower.as_str() {
        "zero" => "0",
        "one" | "first" => "1",
        "two" | "second" => "2",
        "three" | "third" => "3",
        "four" | "fourth" => "4",
        "five" | "fifth" => "5",
        "six" => "6",
        "seven" => "7",
        "eight" => "8",
        "nine" => "9",
        "ten" => "10",
        "eleven" => "11",
        "twelve" => "12",
        "thirteen" => "13",
        "fourteen" => "14",
        "fifteen" => "15",
        "sixteen" => "16",
        "seventeen" => "17",
        "eighteen" => "18",
        "nineteen" => "19",
        "twenty" => "20",
        "hundred" => "100",
        "thousand" => "1000",
        "million" => "1000000",
        "billion" => "1000000000",
        _ => {
            if lower.chars().any(|c| c.is_ascii_digit()) {
                return Some(lower.replace(',', ""));
            }
            return None;
        }
    };
    Some(mapped.to_string())
}

fn is_stopword(w: &str) -> bool {
    matches!(
        w,
        "a" | "an"
            | "the"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "been"
            | "being"
            | "do"
            | "does"
            | "did"
            | "have"
            | "has"
            | "had"
            | "can"
            | "could"
            | "would"
            | "should"
            | "will"
            | "shall"
            | "may"
            | "might"
            | "must"
            | "to"
            | "of"
            | "in"
            | "on"
            | "at"
            | "for"
            | "by"
            | "with"
            | "about"
            | "as"
            | "into"
            | "from"
            | "that"
            | "this"
            | "these"
            | "those"
            | "it"
            | "its"
            | "they"
            | "them"
            | "their"
            | "we"
            | "our"
            | "you"
            | "your"
            | "i"
            | "me"
            | "my"
            | "he"
            | "him"
            | "his"
            | "she"
            | "her"
            | "and"
            | "or"
            | "but"
            | "if"
            | "then"
            | "so"
            | "than"
            | "what"
            | "which"
            | "who"
            | "whom"
            | "whose"
            | "where"
            | "when"
            | "why"
            | "how"
            | "there"
            | "here"
            | "just"
            | "very"
            | "really"
            | "some"
            | "any"
            | "many"
            | "much"
            | "please"
            | "tell"
            | "explain"
            | "describe"
            | "give"
            | "know"
            | "think"
            | "get"
            | "make"
            | "way"
            | "best"
            | "good"
    )
}

fn is_directional_prep(w: &str) -> bool {
    matches!(
        w,
        "from"
            | "to"
            | "by"
            | "between"
            | "than"
            | "before"
            | "after"
            | "into"
            | "onto"
            | "versus"
            | "vs"
            | "under"
            | "over"
    )
}

fn token_unit_vec(token: &str) -> [f32; CLIFFORD_DIM] {
    let mut v = [0.0_f32; CLIFFORD_DIM];
    let mut seed = fnv1a32(token);
    let mut norm_sq = 0.0_f32;
    for slot in &mut v {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let u = ((seed >> 8) as f32 / (1_u32 << 24) as f32) * 2.0 - 1.0;
        *slot = u;
        norm_sq += u * u;
    }
    let norm = norm_sq.sqrt().max(1e-6);
    for slot in &mut v {
        *slot /= norm;
    }
    v
}

/// Compute unit-normalized Clifford exterior-algebra bivector `sum_{i<j} w_{ij} (v_i ^ v_j)`
/// over an ordered token sequence. Swapping any pair `(i, j)` flips the wedge sign `v_j ^ v_i = -(v_i ^ v_j)`.
fn compute_clifford_bivector(tokens: &[String]) -> Vec<f32> {
    let pairs_dim = CLIFFORD_DIM * (CLIFFORD_DIM - 1) / 2;
    let mut biv = vec![0.0_f32; pairs_dim];
    let n = tokens.len().min(28);
    if n < 2 {
        return biv;
    }
    let vecs: Vec<[f32; CLIFFORD_DIM]> = tokens.iter().take(n).map(|t| token_unit_vec(t)).collect();
    for i in 0..n {
        for j in (i + 1)..n {
            if tokens[i] == tokens[j] {
                continue;
            }
            let weight = 1.0_f32 / ((j - i) as f32).sqrt();
            let vi = &vecs[i];
            let vj = &vecs[j];
            let mut idx = 0;
            for a in 0..CLIFFORD_DIM {
                for b in (a + 1)..CLIFFORD_DIM {
                    biv[idx] += weight * (vi[a] * vj[b] - vi[b] * vj[a]);
                    idx += 1;
                }
            }
        }
    }
    let norm = biv.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-9 {
        for x in &mut biv {
            *x /= norm;
        }
    }
    biv
}

fn detect_interrogative(lower: &str) -> InterrogativeType {
    let trimmed = lower.trim();
    if trimmed.contains("how many")
        || trimmed.contains("how much")
        || trimmed.contains("how old")
        || trimmed.contains("how long")
        || trimmed.contains("how tall")
        || trimmed.contains("how far")
        || trimmed.contains("population of")
        || trimmed.contains("多少")
        || trimmed.contains("几个")
    {
        return InterrogativeType::Quantity;
    }
    if trimmed.starts_with("when ")
        || trimmed.contains(" what year")
        || trimmed.starts_with("what year")
        || trimmed.contains(" what date")
        || trimmed.starts_with("what date")
        || trimmed.contains(" in what year")
        || trimmed.contains("什么时候")
        || trimmed.contains("哪一年")
    {
        return InterrogativeType::Temporal;
    }
    if trimmed.starts_with("where ")
        || trimmed.contains("which country")
        || trimmed.contains("which city")
        || trimmed.contains("which state")
        || trimmed.contains("located in")
        || trimmed.contains("capital of")
        || trimmed.contains("在哪里")
        || trimmed.contains("哪个城市")
    {
        return InterrogativeType::Location;
    }
    if trimmed.starts_with("who ")
        || trimmed.starts_with("whom ")
        || trimmed.starts_with("whose ")
        || trimmed.contains(" who is ")
        || trimmed.contains(" who was ")
        || trimmed.contains("是谁")
        || trimmed.contains("谁发明")
    {
        return InterrogativeType::Person;
    }
    if trimmed.starts_with("why ") || trimmed.contains("为什么") || trimmed.contains("原因") {
        return InterrogativeType::Reason;
    }
    if trimmed.starts_with("how ") || trimmed.contains("怎么") || trimmed.contains("如何") {
        return InterrogativeType::Method;
    }
    if trimmed.starts_with("is ")
        || trimmed.starts_with("are ")
        || trimmed.starts_with("was ")
        || trimmed.starts_with("were ")
        || trimmed.starts_with("does ")
        || trimmed.starts_with("do ")
        || trimmed.starts_with("did ")
        || trimmed.starts_with("can ")
        || trimmed.starts_with("should ")
        || trimmed.contains("是否")
    {
        return InterrogativeType::Boolean;
    }
    InterrogativeType::General
}

/// Extract the universal 5-invariant symbolic + Clifford fingerprint from `text`.
pub fn extract_symbolic_fingerprint(text: &str) -> SymbolicFingerprint {
    let lower = text.to_ascii_lowercase();

    // 1. Exact numeric multiset (sorted).
    let mut numbers: Vec<String> = number_regex()
        .find_iter(text)
        .filter_map(|m| normalize_word_number(m.as_str()))
        .collect();
    numbers.sort();
    let numeric_sig = if numbers.is_empty() {
        0
    } else {
        fnv1a32(&numbers.join("|")) as u64
    };

    // 2. Negation parity & antonym polarity bitmasks.
    let mut negation_count = 0_usize;
    let raw_tokens: Vec<&str> = word_regex().find_iter(text).map(|m| m.as_str()).collect();
    let mut polarity_mask = 0_u64;
    let mut antonym_group_mask = 0_u64;

    const ANTONYM_PAIRS: [(&str, &str); 32] = [
        ("increase", "decrease"),
        ("more", "less"),
        ("greater", "smaller"),
        ("higher", "lower"),
        ("before", "after"),
        ("above", "below"),
        ("north", "south"),
        ("east", "west"),
        ("left", "right"),
        ("older", "younger"),
        ("win", "lose"),
        ("buy", "sell"),
        ("start", "stop"),
        ("true", "false"),
        ("allow", "deny"),
        ("include", "exclude"),
        ("best", "worst"),
        ("first", "last"),
        ("delete", "recover"),
        ("create", "delete"),
        ("add", "remove"),
        ("install", "uninstall"),
        ("enable", "disable"),
        ("open", "close"),
        ("import", "export"),
        ("encode", "decode"),
        ("encrypt", "decrypt"),
        ("lock", "unlock"),
        ("connect", "disconnect"),
        ("send", "receive"),
        ("men", "women"),
        ("male", "female"),
    ];

    let mut content_tokens = Vec::new();
    let mut ordered_entities = Vec::new();
    let mut prep_bindings: BTreeMap<String, Vec<String>> = BTreeMap::new();

    for (idx, raw) in raw_tokens.iter().enumerate() {
        let tok_lower = raw.to_ascii_lowercase();
        if matches!(
            tok_lower.as_str(),
            "not"
                | "never"
                | "no"
                | "none"
                | "without"
                | "neither"
                | "nor"
                | "cannot"
                | "can't"
                | "won't"
                | "don't"
                | "doesn't"
                | "didn't"
                | "isn't"
                | "aren't"
                | "wasn't"
                | "weren't"
                | "hasn't"
                | "haven't"
                | "hadn't"
                | "shouldn't"
                | "wouldn't"
                | "couldn't"
        ) || tok_lower.ends_with("n't")
            || raw.contains('不')
            || raw.contains('没')
            || raw.contains("禁止")
            || raw.contains("无法")
        {
            negation_count += 1;
        }

        for (pair_idx, &(pos, neg)) in ANTONYM_PAIRS.iter().enumerate() {
            let bit = 1_u64 << ((pair_idx + 1).min(62));
            if tok_lower == pos {
                antonym_group_mask |= bit;
                polarity_mask |= bit;
            } else if tok_lower == neg {
                antonym_group_mask |= bit;
                // Presence in antonym_group_mask with 0 in polarity_mask distinguishes opposite pole.
            }
        }

        // Capture directional preposition -> next content token binding (`from New York` -> `from:new`, `from:york`).
        if is_directional_prep(&tok_lower) {
            let mut bound = Vec::new();
            for next_raw in raw_tokens.iter().skip(idx + 1).take(3) {
                let nl = next_raw.to_ascii_lowercase();
                if is_directional_prep(&nl) {
                    break;
                }
                if !is_stopword(&nl) && nl.len() >= 2 {
                    bound.push(nl);
                    if bound.len() >= 2 {
                        break;
                    }
                }
            }
            if !bound.is_empty() {
                prep_bindings
                    .entry(tok_lower.clone())
                    .or_default()
                    .extend(bound);
            }
        }

        // Proper nouns / acronyms / mid-sentence or non-stopword sentence-initial capitalized entities.
        let chars: Vec<char> = raw.chars().collect();
        let is_acronym = chars.len() >= 2
            && chars
                .iter()
                .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit());
        let starts_upper = chars.first().is_some_and(|c| c.is_ascii_uppercase());
        let is_non_starter_initial_cap = idx == 0
            && starts_upper
            && chars.len() >= 3
            && !is_stopword(&tok_lower)
            && !matches!(
                tok_lower.as_str(),
                "during"
                    | "after"
                    | "before"
                    | "since"
                    | "while"
                    | "although"
                    | "however"
                    | "because"
                    | "according"
                    | "between"
                    | "within"
                    | "without"
                    | "through"
                    | "under"
                    | "over"
                    | "many"
                    | "most"
                    | "several"
                    | "both"
                    | "each"
                    | "every"
                    | "all"
                    | "other"
                    | "another"
                    | "flights"
                    | "people"
                    | "users"
            );
        let is_mid_cap = idx > 0 && starts_upper && chars.len() >= 2 && !is_stopword(&tok_lower);
        if (is_acronym || is_mid_cap || is_non_starter_initial_cap)
            && !ordered_entities.contains(&tok_lower)
        {
            ordered_entities.push(tok_lower.clone());
        }

        if !is_stopword(&tok_lower) && tok_lower.chars().count() >= 2 {
            content_tokens.push(tok_lower);
        }
    }

    if negation_count % 2 == 1 {
        polarity_mask |= 1;
    }

    let clifford_bivector = compute_clifford_bivector(&content_tokens);
    let interrogative = detect_interrogative(&lower);

    SymbolicFingerprint {
        numbers,
        polarity_mask,
        antonym_group_mask,
        numeric_sig,
        content_tokens,
        ordered_entities,
        prep_bindings,
        clifford_bivector,
        interrogative,
    }
}

/// Compute order concordance in `[-1.0, 1.0]` over shared unique tokens appearing in both sequences.
fn shared_order_concordance(seq_a: &[String], seq_b: &[String]) -> (usize, f64) {
    let mut pos_b = BTreeMap::new();
    for (idx, tok) in seq_b.iter().enumerate() {
        pos_b.entry(tok.as_str()).or_insert(idx);
    }
    let mut mapped = Vec::new();
    let mut seen = BTreeSet::new();
    for tok in seq_a {
        if seen.insert(tok.as_str()) {
            if let Some(&pb) = pos_b.get(tok.as_str()) {
                mapped.push(pb);
            }
        }
    }
    let m = mapped.len();
    if m < 2 {
        return (m, 1.0);
    }
    let mut concordant = 0_i64;
    let mut discordant = 0_i64;
    for i in 0..m {
        for j in (i + 1)..m {
            if mapped[i] < mapped[j] {
                concordant += 1;
            } else if mapped[i] > mapped[j] {
                discordant += 1;
            }
        }
    }
    let total = (concordant + discordant).max(1) as f64;
    (m, (concordant - discordant) as f64 / total)
}

/// Verify all 5 universal complex-symbolic invariants between an incoming query and a candidate.
pub fn verify_symbolic_equivalence(
    q: &SymbolicFingerprint,
    c: &SymbolicFingerprint,
    dense_cosine: f64,
) -> SymbolicGuardVerdict {
    // Invariant 1: Exact Numeric Multiset.
    if q.numbers != c.numbers {
        return SymbolicGuardVerdict {
            passed: false,
            reason: "NUMERIC_MULTISET_MISMATCH",
            clifford_sim: 0.0,
            entity_jaccard: 0.0,
            token_jaccard: 0.0,
        };
    }

    // Invariant 2: Negation Parity & Antonym Polarity Orthogonality.
    if (q.polarity_mask & 1) != (c.polarity_mask & 1) {
        return SymbolicGuardVerdict {
            passed: false,
            reason: "NEGATION_POLARITY_FLIP",
            clifford_sim: -1.0,
            entity_jaccard: 0.0,
            token_jaccard: 0.0,
        };
    }
    let shared_antonym_groups = q.antonym_group_mask & c.antonym_group_mask;
    if shared_antonym_groups != 0
        && ((q.polarity_mask & shared_antonym_groups) != (c.polarity_mask & shared_antonym_groups))
    {
        return SymbolicGuardVerdict {
            passed: false,
            reason: "ANTONYM_POLARITY_FLIP",
            clifford_sim: -1.0,
            entity_jaccard: 0.0,
            token_jaccard: 0.0,
        };
    }

    // Invariant 3: Interrogative Semantic Type Compatibility.
    if q.interrogative != InterrogativeType::General
        && c.interrogative != InterrogativeType::General
        && q.interrogative != c.interrogative
    {
        // Allow Method vs General or Reason vs General, block strict clashes (When vs Where vs Who vs Quantity).
        return SymbolicGuardVerdict {
            passed: false,
            reason: "INTERROGATIVE_TYPE_CLASH",
            clifford_sim: 0.0,
            entity_jaccard: 0.0,
            token_jaccard: 0.0,
        };
    }

    // Compute token & entity overlaps.
    let q_toks: BTreeSet<&str> = q.content_tokens.iter().map(String::as_str).collect();
    let c_toks: BTreeSet<&str> = c.content_tokens.iter().map(String::as_str).collect();
    let tok_inter = q_toks.intersection(&c_toks).count();
    let tok_union = q_toks.union(&c_toks).count().max(1);
    let token_jaccard = tok_inter as f64 / tok_union as f64;

    let q_ents: BTreeSet<&str> = q.ordered_entities.iter().map(String::as_str).collect();
    let c_ents: BTreeSet<&str> = c.ordered_entities.iter().map(String::as_str).collect();
    let ent_inter = q_ents.intersection(&c_ents).count();
    let ent_union = q_ents.union(&c_ents).count();
    let entity_jaccard = if ent_union == 0 {
        1.0
    } else {
        ent_inter as f64 / ent_union as f64
    };

    // Invariant 4: Named Entity / Proper-Noun Consistency (blocks France vs Spain collisions).
    if !q_ents.is_empty() && !c_ents.is_empty() {
        let min_ent_jaccard = if dense_cosine >= 0.94 { 0.50 } else { 0.67 };
        if entity_jaccard < min_ent_jaccard {
            return SymbolicGuardVerdict {
                passed: false,
                reason: "ENTITY_MISMATCH",
                clifford_sim: 0.0,
                entity_jaccard,
                token_jaccard,
            };
        }
    }

    // Invariant 5: Clifford Antisymmetric Role-Order Bivector + Directional Preposition Binding
    // (universal mathematical defense against PAWS subject/object/from-to role swaps).
    let clifford_sim = if !q.clifford_bivector.is_empty() && !c.clifford_bivector.is_empty() {
        cosine_sim_f32(&q.clifford_bivector, &c.clifford_bivector)
    } else {
        1.0
    };

    // 5a. Directional preposition role binding check (`from X to Y` vs `from Y to X`).
    for (prep, q_objs) in &q.prep_bindings {
        if let Some(c_objs) = c.prep_bindings.get(prep) {
            let qs: BTreeSet<&str> = q_objs.iter().map(String::as_str).collect();
            let cs: BTreeSet<&str> = c_objs.iter().map(String::as_str).collect();
            if !qs.is_empty() && !cs.is_empty() && qs.is_disjoint(&cs) {
                return SymbolicGuardVerdict {
                    passed: false,
                    reason: "DIRECTIONAL_PREPOSITION_ROLE_SWAP",
                    clifford_sim,
                    entity_jaccard,
                    token_jaccard,
                };
            }
        }
    }

    // 5b. Shared Proper-Noun / Named-Entity Order Concordance (any swapped pair of named entities
    // inverts grammatical roles such as subject <-> object or origin <-> destination).
    let (shared_ent_n, ent_tau) =
        shared_order_concordance(&q.ordered_entities, &c.ordered_entities);
    if shared_ent_n >= 2 && ent_tau < 0.90 {
        return SymbolicGuardVerdict {
            passed: false,
            reason: "ENTITY_ORDER_INVERSION",
            clifford_sim,
            entity_jaccard,
            token_jaccard,
        };
    }

    // 5c. High Lexical Overlap + Clifford Bivector / Order Permutation Guard
    // (defeats bag-of-words permutations where identical words are rearranged into opposite roles,
    // without penalizing genuine synonym paraphrases which have moderate unigram overlap).
    let (shared_tok_n, tok_tau) = shared_order_concordance(&q.content_tokens, &c.content_tokens);
    if token_jaccard >= 0.72 && shared_tok_n >= 4 && (tok_tau < 0.90 || clifford_sim < 0.72) {
        return SymbolicGuardVerdict {
            passed: false,
            reason: "HIGH_OVERLAP_CLIFFORD_PERMUTATION",
            clifford_sim,
            entity_jaccard,
            token_jaccard,
        };
    }
    if token_jaccard >= 0.55 && shared_tok_n >= 4 && (tok_tau < 0.70 || clifford_sim < 0.40) {
        return SymbolicGuardVerdict {
            passed: false,
            reason: "CLIFFORD_ROLE_ORDER_INVERSION",
            clifford_sim,
            entity_jaccard,
            token_jaccard,
        };
    }

    // 5d. Local Bigram Continuity Guard under Near-Identical Vocabulary (`unigram Jaccard >= 0.80`):
    // if two sentences share >=80% identical content words yet break more than half of adjacent
    // content bigrams, syntactic role attachment has changed.
    if token_jaccard >= 0.80 && q.content_tokens.len() >= 4 && c.content_tokens.len() >= 4 {
        let q_bi: BTreeSet<(&str, &str)> = q
            .content_tokens
            .windows(2)
            .map(|w| (w[0].as_str(), w[1].as_str()))
            .collect();
        let c_bi: BTreeSet<(&str, &str)> = c
            .content_tokens
            .windows(2)
            .map(|w| (w[0].as_str(), w[1].as_str()))
            .collect();
        let bi_inter = q_bi.intersection(&c_bi).count();
        let bi_union = q_bi.union(&c_bi).count().max(1);
        let bi_jaccard = bi_inter as f64 / bi_union as f64;
        if bi_jaccard < 0.52 {
            return SymbolicGuardVerdict {
                passed: false,
                reason: "BIGRAM_SYNTACTIC_SCRAMBLE",
                clifford_sim,
                entity_jaccard,
                token_jaccard,
            };
        }
    }

    SymbolicGuardVerdict {
        passed: true,
        reason: "PASS",
        clifford_sim,
        entity_jaccard,
        token_jaccard,
    }
}

/// Normalize a query into a canonical exact-match lookup key.
pub fn canonical_cache_key(text: &str) -> String {
    text.trim()
        .to_ascii_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn alphanumeric_cache_key(text: &str) -> String {
    text.chars()
        .filter(|c| c.is_alphanumeric() || c.is_whitespace())
        .collect::<String>()
        .to_ascii_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

struct SharedTelemetryCounters {
    total_requests: AtomicU64,
    l1_private_hits: AtomicU64,
    l2_global_hits: AtomicU64,
    dag_partial_hits: AtomicU64,
    dag_atomized_entries: AtomicU64,
    decontextualized_promotions: AtomicU64,
    symbolic_guard_rejections: AtomicU64,
    bypass_requests: AtomicU64,
    upstream_calls: AtomicU64,
    fail_open_fallbacks: AtomicU64,
    total_prompt_tokens_est: AtomicU64,
    total_output_tokens_est: AtomicU64,
    upstream_prompt_tokens: AtomicU64,
    upstream_output_tokens: AtomicU64,
    total_latency_us: AtomicU64,
    shadow_audit_count: AtomicU64,
    shadow_quality_sum_bp: AtomicU64, // basis points (0..10000 per audit)
}

impl Default for SharedTelemetryCounters {
    fn default() -> Self {
        Self {
            total_requests: AtomicU64::new(0),
            l1_private_hits: AtomicU64::new(0),
            l2_global_hits: AtomicU64::new(0),
            dag_partial_hits: AtomicU64::new(0),
            dag_atomized_entries: AtomicU64::new(0),
            decontextualized_promotions: AtomicU64::new(0),
            symbolic_guard_rejections: AtomicU64::new(0),
            bypass_requests: AtomicU64::new(0),
            upstream_calls: AtomicU64::new(0),
            fail_open_fallbacks: AtomicU64::new(0),
            total_prompt_tokens_est: AtomicU64::new(0),
            total_output_tokens_est: AtomicU64::new(0),
            upstream_prompt_tokens: AtomicU64::new(0),
            upstream_output_tokens: AtomicU64::new(0),
            total_latency_us: AtomicU64::new(0),
            shadow_audit_count: AtomicU64::new(0),
            shadow_quality_sum_bp: AtomicU64::new(0),
        }
    }
}

/// Enterprise Production Shared KV Gateway.
pub struct SharedKvGateway {
    storage: Arc<dyn StorageBackend>,
    redis_bus: Arc<RedisSyncBus>,
    embedder: Arc<CompositeDenseEmbedder>,
    singleflight: Arc<SemanticSingleflight>,
    oracle: Arc<dyn OraclePort>,
    slm: Arc<dyn SlmRendererPort>,
    pub auth: ApiKeyAuthenticator,
    pub rate_limiter: TokenBucketLimiter,
    embedding_breaker: CircuitBreaker,
    storage_breaker: CircuitBreaker,
    crc: RwLock<ConformalRiskController>,
    counters: SharedTelemetryCounters,
    /// Optional deterministic Ground-Truth Oracle map for reproducible `--mode offline-real-data`
    /// evaluation over real public datasets (still executes full HTTP, real BGE embeddings, DAG,
    /// Singleflight, and storage!).
    eval_oracle_map: DashMap<String, String>,
    /// Optional simulated upstream latency (ms) used to verify concurrent Singleflight coalescing.
    eval_oracle_delay_ms: AtomicU64,
}

impl SharedKvGateway {
    /// Construct the production `SharedKvGateway` from `EdkvmConfig` and ports.
    pub fn new(
        config: &EdkvmConfig,
        oracle: Arc<dyn OraclePort>,
        slm: Arc<dyn SlmRendererPort>,
    ) -> Self {
        let hot_l1 = Arc::new(InMemoryL2StorageBackend::new(
            config.l2_capacity,
            config.openai_model.clone(),
        ));
        let storage: Arc<dyn StorageBackend> = if config.postgres_url.trim().is_empty() {
            hot_l1
        } else {
            Arc::new(PostgresPgVectorBackend::new(
                hot_l1,
                config.postgres_url.clone(),
            ))
        };
        let redis_bus = Arc::new(RedisSyncBus::new(config.redis_url.clone(), "edkvm:l2:sync"));
        let crc = ConformalRiskController::new(
            config.alpha,
            config.lambda_max,
            config.crc_step_size,
            config.surg_ratio,
            512,
        );
        Self {
            storage,
            redis_bus,
            embedder: Arc::new(CompositeDenseEmbedder::new()),
            singleflight: Arc::new(SemanticSingleflight::new()),
            oracle,
            slm,
            auth: ApiKeyAuthenticator::from_env(),
            rate_limiter: TokenBucketLimiter::new(config.rate_limit_rps),
            embedding_breaker: CircuitBreaker::new(5, Duration::from_secs(20)),
            storage_breaker: CircuitBreaker::new(5, Duration::from_secs(20)),
            crc: RwLock::new(crc),
            counters: SharedTelemetryCounters::default(),
            eval_oracle_map: DashMap::new(),
            eval_oracle_delay_ms: AtomicU64::new(0),
        }
    }

    /// Register Ground-Truth Oracle answers for real-dataset offline evaluation.
    pub fn register_eval_oracle(
        &self,
        entries: Vec<(String, String)>,
        delay_ms: Option<u64>,
    ) -> usize {
        for (q, a) in entries {
            let key = canonical_cache_key(&q);
            if !key.is_empty() {
                self.eval_oracle_map.insert(key, a.clone());
            }
            let alt_key = alphanumeric_cache_key(&q);
            if !alt_key.is_empty() {
                self.eval_oracle_map.insert(alt_key, a);
            }
        }
        if let Some(d) = delay_ms {
            self.eval_oracle_delay_ms
                .store(d.min(2000), Ordering::Relaxed);
        }
        self.eval_oracle_map.len()
    }

    /// Clear registered eval oracle entries.
    pub fn clear_eval_oracle(&self) {
        self.eval_oracle_map.clear();
        self.eval_oracle_delay_ms.store(0, Ordering::Relaxed);
    }

    /// Update rate limiter RPS and CRC alpha dynamically when `/v1/edkvm/config` changes.
    pub fn sync_config(&self, config: &EdkvmConfig) {
        self.rate_limiter.set_rate(config.rate_limit_rps);
        if let Ok(mut crc) = self.crc.write() {
            crc.alpha = config.alpha;
            crc.lambda_max = config.lambda_max;
            crc.surg_ratio = config.surg_ratio;
            crc.step_size = config.crc_step_size;
        }
    }

    /// One-click O(1) knowledge-epoch invalidation (broadcast over RedisSyncBus in cluster mode).
    pub async fn invalidate_epoch(&self, new_model_version: Option<String>) -> u64 {
        let new_epoch = self
            .storage
            .invalidate_epoch(new_model_version.clone())
            .await;
        self.redis_bus
            .publish(&ClusterSyncEvent::InvalidateEpoch {
                new_epoch,
                model_version: new_model_version,
            })
            .await;
        new_epoch
    }

    /// Reset cache storage and telemetry counters cleanly.
    pub async fn reset(&self) {
        self.storage.clear().await;
        self.singleflight.reset_stats();
        if let Ok(mut crc) = self.crc.write() {
            *crc = ConformalRiskController::new(
                crc.alpha,
                crc.lambda_max,
                crc.step_size,
                crc.surg_ratio,
                512,
            );
        }
        self.counters.total_requests.store(0, Ordering::Relaxed);
        self.counters.l1_private_hits.store(0, Ordering::Relaxed);
        self.counters.l2_global_hits.store(0, Ordering::Relaxed);
        self.counters.dag_partial_hits.store(0, Ordering::Relaxed);
        self.counters
            .dag_atomized_entries
            .store(0, Ordering::Relaxed);
        self.counters
            .decontextualized_promotions
            .store(0, Ordering::Relaxed);
        self.counters
            .symbolic_guard_rejections
            .store(0, Ordering::Relaxed);
        self.counters.bypass_requests.store(0, Ordering::Relaxed);
        self.counters.upstream_calls.store(0, Ordering::Relaxed);
        self.counters
            .fail_open_fallbacks
            .store(0, Ordering::Relaxed);
        self.counters
            .total_prompt_tokens_est
            .store(0, Ordering::Relaxed);
        self.counters
            .total_output_tokens_est
            .store(0, Ordering::Relaxed);
        self.counters
            .upstream_prompt_tokens
            .store(0, Ordering::Relaxed);
        self.counters
            .upstream_output_tokens
            .store(0, Ordering::Relaxed);
        self.counters.total_latency_us.store(0, Ordering::Relaxed);
        self.counters.shadow_audit_count.store(0, Ordering::Relaxed);
        self.counters
            .shadow_quality_sum_bp
            .store(0, Ordering::Relaxed);
    }

    /// Compute full-resolution L2-normalized embedding with Fail-Open circuit breaker protection.
    async fn embed_fail_open(&self, text: &str, config: &EdkvmConfig) -> (Vec<f32>, bool) {
        let emb_cfg = EmbedderRuntimeConfig {
            embedding_base_url: config.embedding_base_url.clone(),
            embedding_model: config.embedding_model.clone(),
        };
        if !config.embedding_base_url.trim().is_empty() && self.embedding_breaker.allow_call() {
            let (vec, used_remote) = self.embedder.embed_raw_normalized(text, &emb_cfg).await;
            if used_remote {
                self.embedding_breaker.record_success();
                return (vec, false);
            }
            self.embedding_breaker.record_failure();
            return (vec, true);
        }
        let local_cfg = EmbedderRuntimeConfig {
            embedding_base_url: String::new(),
            embedding_model: config.embedding_model.clone(),
        };
        let (vec, _) = self.embedder.embed_raw_normalized(text, &local_cfg).await;
        (vec, !config.embedding_base_url.trim().is_empty())
    }

    /// Probe L1/L2 storage for a single atomic query using Exact Key -> Dense Embedding ->
    /// Universal 5-Invariant Complex-Symbolic Guard -> Temporal Half-Life Decay.
    async fn lookup_atomic(
        &self,
        namespace: &str,
        query: &str,
        embedding: &[f32],
        fp: &SymbolicFingerprint,
        threshold: f64,
    ) -> Option<(CacheEntryRecord, f64)> {
        if !self.storage_breaker.allow_call() {
            return None;
        }
        let key = canonical_cache_key(query);
        if let Some(exact) = self.storage.get_exact(namespace, &key).await {
            self.storage_breaker.record_success();
            return Some((exact, 1.0));
        }

        let candidates = self
            .storage
            .search_candidates(namespace, embedding, 8, (threshold - 0.03).max(0.55))
            .await;
        self.storage_breaker.record_success();

        for cand in candidates {
            if cand.effective_score < threshold {
                continue;
            }
            let cand_fp: SymbolicFingerprint = serde_json::from_str(&cand.record.symbolic_json)
                .unwrap_or_else(|_| extract_symbolic_fingerprint(&cand.record.normalized_query));
            let verdict = verify_symbolic_equivalence(fp, &cand_fp, cand.raw_cosine);
            if verdict.passed {
                return Some((cand.record, cand.effective_score));
            } else {
                self.counters
                    .symbolic_guard_rejections
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
        None
    }

    /// Store an atomic Q&A entry into L1/L2 storage and broadcast upsert over RedisSyncBus.
    #[allow(clippy::too_many_arguments)]
    async fn store_atomic(
        &self,
        assessment: &EpistemicAssessment,
        query: &str,
        answer: &str,
        embedding: Vec<f32>,
        fp: &SymbolicFingerprint,
        model_version: &str,
        prompt_tokens: usize,
        output_tokens: usize,
        config: &EdkvmConfig,
    ) -> bool {
        if assessment.tier == CacheTier::Bypass {
            return false;
        }
        // Bidirectional PII / Credential guard on output before any L1/L2 writeback!
        if SecurityGuard::inspect_response(answer, config).is_bypassed() {
            return false;
        }
        let key = canonical_cache_key(query);
        if key.is_empty() || answer.trim().is_empty() {
            return false;
        }
        let symbolic_json = serde_json::to_string(fp).unwrap_or_else(|_| "{}".to_string());
        let rec = CacheEntryRecord {
            key: key.clone(),
            namespace: assessment.effective_namespace.clone(),
            tier: assessment.tier,
            normalized_query: query.trim().to_string(),
            answer: answer.to_string(),
            embedding,
            half_life: assessment.half_life,
            half_life_secs: assessment.half_life_secs,
            created_at_ms: current_epoch_ms(),
            knowledge_epoch: self.storage.lifecycle_stats().knowledge_epoch.max(1),
            model_version: model_version.to_string(),
            prompt_tokens,
            output_tokens,
            symbolic_json,
        };
        let epoch = rec.knowledge_epoch;
        let ns = rec.namespace.clone();
        let admitted = self.storage.put(rec).await;
        if admitted && assessment.tier == CacheTier::L2GlobalShared {
            self.redis_bus
                .publish(&ClusterSyncEvent::Upsert {
                    key,
                    namespace: ns,
                    knowledge_epoch: epoch,
                })
                .await;
        }
        admitted
    }

    /// Invoke upstream Oracle (or registered real-dataset eval Oracle) with bounded retry & backoff.
    async fn call_upstream_oracle(
        &self,
        prompt: &str,
        upstream_context: Option<&UpstreamChatContext>,
        config: &EdkvmConfig,
        reference_qa: &Arc<BTreeMap<String, String>>,
    ) -> EdkvmResult<(String, usize, usize, Option<Vec<serde_json::Value>>)> {
        self.counters.upstream_calls.fetch_add(1, Ordering::Relaxed);

        let delay = self.eval_oracle_delay_ms.load(Ordering::Relaxed);
        if delay > 0 {
            tokio::time::sleep(Duration::from_millis(delay)).await;
        }

        // Check deterministic real-dataset eval Oracle registry first (when benchmarking offline).
        if !self.eval_oracle_map.is_empty() {
            let key = canonical_cache_key(prompt);
            if let Some(ans) = self.eval_oracle_map.get(&key) {
                let text = ans.value().clone();
                let ptok = estimate_tokens(prompt).max(6);
                let otok = estimate_tokens(&text).max(4);
                return Ok((text, ptok, otok, None));
            }
            let alt = alphanumeric_cache_key(prompt);
            if let Some(ans) = self.eval_oracle_map.get(&alt) {
                let text = ans.value().clone();
                let ptok = estimate_tokens(prompt).max(6);
                let otok = estimate_tokens(&text).max(4);
                return Ok((text, ptok, otok, None));
            }
            // Handle delta prompts built by DualTrackFusionEngine (extract unanswered sub-question line).
            if let Some(delta_ans) = self.resolve_eval_delta_prompt(prompt) {
                let ptok = estimate_tokens(prompt).max(6);
                let otok = estimate_tokens(&delta_ans).max(4);
                return Ok((delta_ans, ptok, otok, None));
            }
        }

        let oracle_cfg = OracleRuntimeConfig {
            provider: config.oracle_provider,
            openai_base_url: config.openai_base_url.clone(),
            openai_model: config.openai_model.clone(),
        };
        let res = retry_with_backoff(2, Duration::from_millis(80), |_| {
            self.oracle
                .call_with_context(prompt, upstream_context, &oracle_cfg, reference_qa)
        })
        .await?;
        let ptok = estimate_tokens(prompt).max(6);
        let otok = estimate_tokens(&res.text).max(4);
        Ok((res.text, ptok, otok, res.tool_calls))
    }

    fn resolve_eval_delta_prompt(&self, delta_prompt: &str) -> Option<String> {
        // 1. Single unanswered question after "Answer ONLY the following unanswered question concisely:"
        if let Some((_, tail)) = delta_prompt.split_once("unanswered question concisely:\n") {
            let q = tail.trim();
            if let Some(ans) = self
                .eval_oracle_map
                .get(&canonical_cache_key(q))
                .or_else(|| self.eval_oracle_map.get(&alphanumeric_cache_key(q)))
            {
                return Some(ans.value().clone());
            }
        }
        // 2. Numbered delta sub-questions after "preserving numbering:"
        if let Some((_, tail)) = delta_prompt.split_once("preserving numbering:\n") {
            let mut lines = Vec::new();
            let mut matched = 0_usize;
            for (idx, line) in tail.lines().enumerate() {
                let stripped = line.trim().trim_start_matches(|c: char| {
                    c.is_ascii_digit() || c == '.' || c == ')' || c == ' '
                });
                if stripped.is_empty() {
                    continue;
                }
                if let Some(ans) = self
                    .eval_oracle_map
                    .get(&canonical_cache_key(stripped))
                    .or_else(|| self.eval_oracle_map.get(&alphanumeric_cache_key(stripped)))
                {
                    lines.push(format!("{}. {}", idx + 1, ans.value()));
                    matched += 1;
                }
            }
            if matched > 0 {
                return Some(lines.join("\n"));
            }
        }
        None
    }

    /// Execute an atomic miss through Semantic Singleflight so concurrent paraphrased requests
    /// across different users trigger only 1 upstream call.
    #[allow(clippy::too_many_arguments)]
    async fn resolve_with_singleflight(
        &self,
        assessment: &EpistemicAssessment,
        query: &str,
        upstream_prompt: &str,
        embedding: &[f32],
        fp: &SymbolicFingerprint,
        upstream_context: Option<&UpstreamChatContext>,
        config: &EdkvmConfig,
        reference_qa: &Arc<BTreeMap<String, String>>,
    ) -> EdkvmResult<(String, usize, usize, Option<Vec<serde_json::Value>>, bool)> {
        if !config.enable_semantic_singleflight || assessment.tier == CacheTier::Bypass {
            let (ans, ptok, otok, tools) = self
                .call_upstream_oracle(upstream_prompt, upstream_context, config, reference_qa)
                .await?;
            return Ok((ans, ptok, otok, tools, false));
        }

        let bucket_key = SemanticSingleflight::compute_lsh_bucket_key(
            &assessment.effective_namespace,
            embedding,
            fp.polarity_mask,
            fp.numeric_sig,
        );
        let sym_hash = fnv1a32(&format!(
            "{:?}::{:?}::{:?}",
            fp.interrogative, fp.ordered_entities, fp.numbers
        )) as u64;
        let sig = InFlightSignature {
            bucket_key,
            canonical_query: canonical_cache_key(query),
            embedding: embedding.to_vec(),
            symbolic_hash: sym_hash,
        };
        let sf_thresh = config.l2_similarity_threshold.max(0.86);
        let q_vec = embedding.to_vec();

        match self.singleflight.acquire(sig, |leader| {
            leader.symbolic_hash == sym_hash
                && cosine_sim_f32(&leader.embedding, &q_vec) >= sf_thresh
        }) {
            FlightTicket::Leader(guard) => {
                match self
                    .call_upstream_oracle(upstream_prompt, upstream_context, config, reference_qa)
                    .await
                {
                    Ok((ans, ptok, otok, tools)) => {
                        guard.complete_ok(SingleflightPayload {
                            answer: ans.clone(),
                            prompt_tokens: ptok,
                            output_tokens: otok,
                            model: config.openai_model.clone(),
                        });
                        Ok((ans, ptok, otok, tools, false))
                    }
                    Err(err) => {
                        guard.complete_err(err.to_string());
                        Err(err)
                    }
                }
            }
            FlightTicket::Follower(mut rx) => match rx.recv().await {
                Ok(Ok(payload)) => {
                    self.singleflight
                        .record_saved_tokens(payload.prompt_tokens + payload.output_tokens);
                    Ok((payload.answer, 0, 0, None, true))
                }
                _ => {
                    // Fail-Open: if leader failed or channel lagged, invoke upstream directly!
                    self.counters
                        .fail_open_fallbacks
                        .fetch_add(1, Ordering::Relaxed);
                    let (ans, ptok, otok, tools) = self
                        .call_upstream_oracle(
                            upstream_prompt,
                            upstream_context,
                            config,
                            reference_qa,
                        )
                        .await?;
                    Ok((ans, ptok, otok, tools, false))
                }
            },
        }
    }

    /// Preview the Causal Semantic DAG decomposition & VoI routing plan for diagnostics.
    pub fn preview_dag(&self, query: &str) -> CausalQueryDag {
        CausalDagDecomposer::decompose(query)
    }

    /// Main production request pipeline for `POST /v1/chat/completions`.
    ///
    /// Guarantees strict **Fail-Open**: any internal embedding/storage/cache error gracefully
    /// degrades to transparent upstream passthrough without failing the user request.
    pub async fn handle_chat_query(
        self: &Arc<Self>,
        raw_query: &str,
        scope: &RequestScope,
        upstream_context: Option<&UpstreamChatContext>,
        config: &EdkvmConfig,
        reference_qa: &Arc<BTreeMap<String, String>>,
    ) -> EdkvmResult<SharedGatewayOutcome> {
        let t0 = Instant::now();
        self.counters.total_requests.fetch_add(1, Ordering::Relaxed);

        let assessment = assess_epistemic_scope(raw_query, scope, config);
        if assessment.was_decontextualized && assessment.tier == CacheTier::L2GlobalShared {
            self.counters
                .decontextualized_promotions
                .fetch_add(1, Ordering::Relaxed);
        }

        let prompt_tokens_est = estimate_tokens(raw_query).max(6);

        // 1. Hard Bypass path (PII/credentials, Agent tool loops, volatile real-time queries).
        if assessment.tier == CacheTier::Bypass {
            self.counters
                .bypass_requests
                .fetch_add(1, Ordering::Relaxed);
            let (ans, up_ptok, up_otok, tools) = self
                .call_upstream_oracle(raw_query, upstream_context, config, reference_qa)
                .await?;
            let latency_ms = round_n(t0.elapsed().as_secs_f64() * 1000.0, 2);
            self.record_token_totals(prompt_tokens_est, up_otok, up_ptok, up_otok, t0);
            return Ok(SharedGatewayOutcome {
                response_text: ans,
                route: RouteTier::FullOracle,
                cache_tier: CacheTier::Bypass,
                namespace: assessment.effective_namespace,
                guard_reason: SecurityGuard::inspect_request(raw_query, scope, config),
                writeback_skipped: true,
                was_partial_hit: false,
                was_coalesced: false,
                was_decontextualized: assessment.was_decontextualized,
                dag_node_count: 1,
                dag_cached_nodes: 0,
                dag_miss_nodes: 1,
                similarity_score: 0.0,
                risk_score: 1.0,
                lambda_t: self.current_lambda_t(),
                prompt_tokens_est,
                output_tokens_est: up_otok,
                upstream_prompt_tokens: up_ptok,
                upstream_output_tokens: up_otok,
                tokens_saved_est: 0,
                output_tokens_saved_est: 0,
                latency_ms,
                tool_calls: tools,
                fail_open_triggered: false,
            });
        }

        let effective_query = assessment.content_key_query.as_str();
        let threshold = config.l2_similarity_threshold;

        // 2. Full-Query Fast Probe (L1 or L2) first before DAG decomposition overhead.
        let (full_emb, emb_fail_open) = self.embed_fail_open(effective_query, config).await;
        if emb_fail_open {
            self.counters
                .fail_open_fallbacks
                .fetch_add(1, Ordering::Relaxed);
        }
        let full_fp = extract_symbolic_fingerprint(effective_query);
        if let Some((hit_rec, score)) = self
            .lookup_atomic(
                &assessment.effective_namespace,
                effective_query,
                &full_emb,
                &full_fp,
                threshold,
            )
            .await
        {
            match assessment.tier {
                CacheTier::L1Private => {
                    self.counters
                        .l1_private_hits
                        .fetch_add(1, Ordering::Relaxed);
                }
                CacheTier::L2GlobalShared => {
                    self.counters.l2_global_hits.fetch_add(1, Ordering::Relaxed);
                }
                CacheTier::Bypass => {}
            }
            let out_est = hit_rec
                .output_tokens
                .max(estimate_tokens(&hit_rec.answer).max(4));
            self.record_token_totals(prompt_tokens_est, out_est, 0, 0, t0);
            let latency_ms = round_n(t0.elapsed().as_secs_f64() * 1000.0, 2);
            let risk = round_n((1.0 - score).max(0.0), 4);
            return Ok(SharedGatewayOutcome {
                response_text: hit_rec.answer,
                route: RouteTier::LocalDirect,
                cache_tier: assessment.tier,
                namespace: assessment.effective_namespace,
                guard_reason: BypassReason::None,
                writeback_skipped: false,
                was_partial_hit: false,
                was_coalesced: false,
                was_decontextualized: assessment.was_decontextualized,
                dag_node_count: 1,
                dag_cached_nodes: 1,
                dag_miss_nodes: 0,
                similarity_score: round_n(score, 4),
                risk_score: risk,
                lambda_t: self.current_lambda_t(),
                prompt_tokens_est,
                output_tokens_est: out_est,
                upstream_prompt_tokens: 0,
                upstream_output_tokens: 0,
                tokens_saved_est: prompt_tokens_est + out_est,
                output_tokens_saved_est: out_est,
                latency_ms,
                tool_calls: None,
                fail_open_triggered: emb_fail_open,
            });
        }

        // 3. Causal Semantic DAG Decomposition + Topological Wavefront Lookup (for compound queries).
        if config.enable_dag_partial_hit {
            let dag = CausalDagDecomposer::decompose(effective_query);
            if dag.is_compound && dag.nodes.len() >= 2 {
                let waves = dag.topological_wavefronts();
                let mut hit_mask = vec![false; dag.nodes.len()];
                let mut cached_answers: BTreeMap<usize, String> = BTreeMap::new();
                let mut cached_output_tokens = 0_usize;
                let mut node_embs: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
                let mut node_fps: BTreeMap<usize, SymbolicFingerprint> = BTreeMap::new();
                let mut min_hit_score = 1.0_f64;

                for wave in waves {
                    // Probe each wavefront node against the shared KV pool.
                    for node_id in wave {
                        let node = &dag.nodes[node_id];
                        // If a CorefPremise predecessor hit, substitute `#k` anchor into the node query
                        // so wave-2 lookup can also hit the L2 pool directly!
                        let mut resolved_q = node.normalized_query.clone();
                        for pred in dag.premise_predecessors(node_id) {
                            if let Some(pred_ans) = cached_answers.get(&pred) {
                                let marker = format!("#{}", pred + 1);
                                if resolved_q.contains(&marker) {
                                    resolved_q = resolved_q.replace(&marker, pred_ans.trim());
                                }
                            }
                        }
                        let (emb, _) = self.embed_fail_open(&resolved_q, config).await;
                        let fp = extract_symbolic_fingerprint(&resolved_q);
                        if let Some((rec, score)) = self
                            .lookup_atomic(
                                &assessment.effective_namespace,
                                &resolved_q,
                                &emb,
                                &fp,
                                threshold,
                            )
                            .await
                        {
                            hit_mask[node_id] = true;
                            min_hit_score = min_hit_score.min(score);
                            cached_output_tokens +=
                                rec.output_tokens.max(estimate_tokens(&rec.answer).max(4));
                            cached_answers.insert(node_id, rec.answer);
                        }
                        node_embs.insert(node_id, emb);
                        node_fps.insert(node_id, fp);
                    }
                }

                let decision = VoIDeltaRouter::evaluate(&dag, &hit_mask, VoIConfig::default());
                match decision {
                    VoIDecision::AllCached { hit_nodes, .. } => {
                        let fused = DualTrackFusionEngine::fuse_with_optional_slm(
                            &dag,
                            &cached_answers,
                            hit_nodes.len(),
                            0,
                            Some(self.slm.as_ref()),
                            &config.local_decoder_base_url,
                            &config.local_decoder_model,
                        )
                        .await;
                        match assessment.tier {
                            CacheTier::L1Private => {
                                self.counters
                                    .l1_private_hits
                                    .fetch_add(1, Ordering::Relaxed);
                            }
                            CacheTier::L2GlobalShared => {
                                self.counters.l2_global_hits.fetch_add(1, Ordering::Relaxed);
                            }
                            CacheTier::Bypass => {}
                        }
                        self.counters
                            .dag_partial_hits
                            .fetch_add(1, Ordering::Relaxed);
                        let out_est = estimate_tokens(&fused.text).max(cached_output_tokens);
                        // Cache the composite answer for future O(1) full hits!
                        let _ = self
                            .store_atomic(
                                &assessment,
                                effective_query,
                                &fused.text,
                                full_emb,
                                &full_fp,
                                &config.openai_model,
                                prompt_tokens_est,
                                out_est,
                                config,
                            )
                            .await;
                        self.record_token_totals(prompt_tokens_est, out_est, 0, 0, t0);
                        let latency_ms = round_n(t0.elapsed().as_secs_f64() * 1000.0, 2);
                        return Ok(SharedGatewayOutcome {
                            response_text: fused.text,
                            route: RouteTier::LocalDirect,
                            cache_tier: assessment.tier,
                            namespace: assessment.effective_namespace,
                            guard_reason: BypassReason::None,
                            writeback_skipped: false,
                            was_partial_hit: true,
                            was_coalesced: false,
                            was_decontextualized: assessment.was_decontextualized,
                            dag_node_count: dag.nodes.len(),
                            dag_cached_nodes: hit_nodes.len(),
                            dag_miss_nodes: 0,
                            similarity_score: round_n(min_hit_score, 4),
                            risk_score: round_n((1.0 - min_hit_score).max(0.0), 4),
                            lambda_t: self.current_lambda_t(),
                            prompt_tokens_est,
                            output_tokens_est: out_est,
                            upstream_prompt_tokens: 0,
                            upstream_output_tokens: 0,
                            tokens_saved_est: prompt_tokens_est + out_est,
                            output_tokens_saved_est: out_est,
                            latency_ms,
                            tool_calls: None,
                            fail_open_triggered: emb_fail_open,
                        });
                    }
                    VoIDecision::DeltaPartialHit {
                        hit_nodes,
                        miss_nodes,
                        ..
                    } => {
                        let delta_prompt = DualTrackFusionEngine::build_delta_prompt(
                            &dag,
                            &cached_answers,
                            &miss_nodes,
                        );
                        let (delta_emb, _) = self.embed_fail_open(&delta_prompt, config).await;
                        let delta_fp = extract_symbolic_fingerprint(&delta_prompt);
                        let (delta_text, up_ptok, up_otok, tools, was_coalesced) = self
                            .resolve_with_singleflight(
                                &assessment,
                                &delta_prompt,
                                &delta_prompt,
                                &delta_emb,
                                &delta_fp,
                                None,
                                config,
                                reference_qa,
                            )
                            .await?;

                        let delta_parts =
                            DualTrackFusionEngine::split_delta_response(&miss_nodes, &delta_text);
                        let mut resolved_all = cached_answers.clone();
                        for (&mid, ans) in &delta_parts {
                            resolved_all.insert(mid, ans.clone());
                            // Write newly solved atomic sub-question back to L2 shared cache!
                            if let Some(node) = dag.nodes.get(mid) {
                                let emb =
                                    node_embs.remove(&mid).unwrap_or_else(|| delta_emb.clone());
                                let fp = node_fps.remove(&mid).unwrap_or_else(|| {
                                    extract_symbolic_fingerprint(&node.normalized_query)
                                });
                                let _ = self
                                    .store_atomic(
                                        &assessment,
                                        &node.normalized_query,
                                        ans,
                                        emb,
                                        &fp,
                                        &config.openai_model,
                                        node.estimated_prompt_tokens,
                                        estimate_tokens(ans).max(4),
                                        config,
                                    )
                                    .await;
                            }
                        }

                        let fused = DualTrackFusionEngine::fuse_with_optional_slm(
                            &dag,
                            &resolved_all,
                            hit_nodes.len(),
                            miss_nodes.len(),
                            Some(self.slm.as_ref()),
                            &config.local_decoder_base_url,
                            &config.local_decoder_model,
                        )
                        .await;
                        let total_out_est =
                            estimate_tokens(&fused.text).max(cached_output_tokens + up_otok);
                        let out_saved = total_out_est.saturating_sub(up_otok);
                        let total_saved =
                            (prompt_tokens_est + total_out_est).saturating_sub(up_ptok + up_otok);

                        let _ = self
                            .store_atomic(
                                &assessment,
                                effective_query,
                                &fused.text,
                                full_emb,
                                &full_fp,
                                &config.openai_model,
                                prompt_tokens_est,
                                total_out_est,
                                config,
                            )
                            .await;

                        self.counters
                            .dag_partial_hits
                            .fetch_add(1, Ordering::Relaxed);
                        self.record_token_totals(
                            prompt_tokens_est,
                            total_out_est,
                            up_ptok,
                            up_otok,
                            t0,
                        );
                        let latency_ms = round_n(t0.elapsed().as_secs_f64() * 1000.0, 2);
                        return Ok(SharedGatewayOutcome {
                            response_text: fused.text,
                            route: RouteTier::SurgicalPatch,
                            cache_tier: assessment.tier,
                            namespace: assessment.effective_namespace,
                            guard_reason: BypassReason::None,
                            writeback_skipped: false,
                            was_partial_hit: true,
                            was_coalesced,
                            was_decontextualized: assessment.was_decontextualized,
                            dag_node_count: dag.nodes.len(),
                            dag_cached_nodes: hit_nodes.len(),
                            dag_miss_nodes: miss_nodes.len(),
                            similarity_score: round_n(min_hit_score, 4),
                            risk_score: round_n(dag.coherence_energy, 4),
                            lambda_t: self.current_lambda_t(),
                            prompt_tokens_est,
                            output_tokens_est: total_out_est,
                            upstream_prompt_tokens: up_ptok,
                            upstream_output_tokens: up_otok,
                            tokens_saved_est: total_saved,
                            output_tokens_saved_est: out_saved,
                            latency_ms,
                            tool_calls: tools,
                            fail_open_triggered: emb_fail_open,
                        });
                    }
                    VoIDecision::FullBypassWithAtomization { .. } => {
                        // Send full prompt upstream via Semantic Singleflight, then asynchronously
                        // atomize the full response into L2 shared cache off the critical path!
                        let (ans, up_ptok, up_otok, tools, was_coalesced) = self
                            .resolve_with_singleflight(
                                &assessment,
                                effective_query,
                                raw_query,
                                &full_emb,
                                &full_fp,
                                upstream_context,
                                config,
                                reference_qa,
                            )
                            .await?;

                        let out_est = estimate_tokens(&ans).max(up_otok).max(4);
                        let wb_ok = self
                            .store_atomic(
                                &assessment,
                                effective_query,
                                &ans,
                                full_emb,
                                &full_fp,
                                &config.openai_model,
                                prompt_tokens_est,
                                out_est,
                                config,
                            )
                            .await;

                        // Spawn lock-free background Write-Amplified Atomization!
                        let atoms = atomize_full_response(&dag, &ans);
                        if !atoms.is_empty() && wb_ok {
                            let gw = Arc::clone(self);
                            let assess_cl = assessment.clone();
                            let cfg_cl = config.clone();
                            tokio::spawn(async move {
                                for (aq, aa) in atoms {
                                    let (aemb, _) = gw.embed_fail_open(&aq, &cfg_cl).await;
                                    let afp = extract_symbolic_fingerprint(&aq);
                                    if gw
                                        .store_atomic(
                                            &assess_cl,
                                            &aq,
                                            &aa,
                                            aemb,
                                            &afp,
                                            &cfg_cl.openai_model,
                                            estimate_tokens(&aq).max(6),
                                            estimate_tokens(&aa).max(4),
                                            &cfg_cl,
                                        )
                                        .await
                                    {
                                        gw.counters
                                            .dag_atomized_entries
                                            .fetch_add(1, Ordering::Relaxed);
                                    }
                                }
                            });
                        }

                        let tokens_saved = if was_coalesced {
                            prompt_tokens_est + out_est
                        } else {
                            0
                        };
                        let out_saved = if was_coalesced { out_est } else { 0 };
                        self.record_token_totals(prompt_tokens_est, out_est, up_ptok, up_otok, t0);
                        let latency_ms = round_n(t0.elapsed().as_secs_f64() * 1000.0, 2);
                        return Ok(SharedGatewayOutcome {
                            response_text: ans,
                            route: if was_coalesced {
                                RouteTier::LocalDirect
                            } else {
                                RouteTier::FullOracle
                            },
                            cache_tier: assessment.tier,
                            namespace: assessment.effective_namespace,
                            guard_reason: BypassReason::None,
                            writeback_skipped: !wb_ok,
                            was_partial_hit: false,
                            was_coalesced,
                            was_decontextualized: assessment.was_decontextualized,
                            dag_node_count: dag.nodes.len(),
                            dag_cached_nodes: 0,
                            dag_miss_nodes: dag.nodes.len(),
                            similarity_score: 0.0,
                            risk_score: round_n(dag.coherence_energy.max(0.5), 4),
                            lambda_t: self.current_lambda_t(),
                            prompt_tokens_est,
                            output_tokens_est: out_est,
                            upstream_prompt_tokens: up_ptok,
                            upstream_output_tokens: up_otok,
                            tokens_saved_est: tokens_saved,
                            output_tokens_saved_est: out_saved,
                            latency_ms,
                            tool_calls: tools,
                            fail_open_triggered: emb_fail_open,
                        });
                    }
                }
            }
        }

        // 4. Atomic Miss -> Semantic Singleflight -> Upstream Oracle -> Store in L1/L2.
        let (ans, up_ptok, up_otok, tools, was_coalesced) = self
            .resolve_with_singleflight(
                &assessment,
                effective_query,
                raw_query,
                &full_emb,
                &full_fp,
                upstream_context,
                config,
                reference_qa,
            )
            .await?;

        let out_est = estimate_tokens(&ans).max(up_otok).max(4);
        let wb_ok = if !was_coalesced {
            self.store_atomic(
                &assessment,
                effective_query,
                &ans,
                full_emb,
                &full_fp,
                &config.openai_model,
                prompt_tokens_est,
                out_est,
                config,
            )
            .await
        } else {
            true
        };

        let tokens_saved = if was_coalesced {
            prompt_tokens_est + out_est
        } else {
            0
        };
        let out_saved = if was_coalesced { out_est } else { 0 };
        self.record_token_totals(prompt_tokens_est, out_est, up_ptok, up_otok, t0);
        let latency_ms = round_n(t0.elapsed().as_secs_f64() * 1000.0, 2);

        Ok(SharedGatewayOutcome {
            response_text: ans,
            route: if was_coalesced {
                RouteTier::LocalDirect
            } else {
                RouteTier::FullOracle
            },
            cache_tier: assessment.tier,
            namespace: assessment.effective_namespace,
            guard_reason: BypassReason::None,
            writeback_skipped: !wb_ok,
            was_partial_hit: false,
            was_coalesced,
            was_decontextualized: assessment.was_decontextualized,
            dag_node_count: 1,
            dag_cached_nodes: usize::from(was_coalesced),
            dag_miss_nodes: usize::from(!was_coalesced),
            similarity_score: if was_coalesced { 1.0 } else { 0.0 },
            risk_score: if was_coalesced { 0.0 } else { 1.0 },
            lambda_t: self.current_lambda_t(),
            prompt_tokens_est,
            output_tokens_est: out_est,
            upstream_prompt_tokens: up_ptok,
            upstream_output_tokens: up_otok,
            tokens_saved_est: tokens_saved,
            output_tokens_saved_est: out_saved,
            latency_ms,
            tool_calls: tools,
            fail_open_triggered: emb_fail_open,
        })
    }

    /// Record a shadow quality observation into CRC + E-Process online risk monitor.
    pub fn record_shadow_quality(
        &self,
        risk_score: f64,
        candidate: &str,
        oracle_truth: &str,
    ) -> f64 {
        let loss = IntelligenceJudge.evaluate_divergence(candidate, oracle_truth);
        let qual = (1.0 - loss).clamp(0.0, 1.0);
        if let Ok(mut crc) = self.crc.write() {
            crc.online_update(risk_score, loss, None);
        }
        self.counters
            .shadow_audit_count
            .fetch_add(1, Ordering::Relaxed);
        self.counters
            .shadow_quality_sum_bp
            .fetch_add((qual * 10_000.0).round() as u64, Ordering::Relaxed);
        qual
    }

    fn current_lambda_t(&self) -> f64 {
        self.crc
            .read()
            .map(|c| round_n(c.lambda_t, 4))
            .unwrap_or(0.85)
    }

    fn record_token_totals(
        &self,
        prompt_est: usize,
        output_est: usize,
        up_prompt: usize,
        up_output: usize,
        t0: Instant,
    ) {
        self.counters
            .total_prompt_tokens_est
            .fetch_add(prompt_est as u64, Ordering::Relaxed);
        self.counters
            .total_output_tokens_est
            .fetch_add(output_est as u64, Ordering::Relaxed);
        self.counters
            .upstream_prompt_tokens
            .fetch_add(up_prompt as u64, Ordering::Relaxed);
        self.counters
            .upstream_output_tokens
            .fetch_add(up_output as u64, Ordering::Relaxed);
        self.counters
            .total_latency_us
            .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
    }

    /// Snapshot full enterprise admin statistics (`GET /v1/admin/stats`).
    pub fn admin_stats(&self) -> AdminStatsSnapshot {
        let total = self.counters.total_requests.load(Ordering::Relaxed);
        let l1 = self.counters.l1_private_hits.load(Ordering::Relaxed);
        let l2 = self.counters.l2_global_hits.load(Ordering::Relaxed);
        let dag_partial = self.counters.dag_partial_hits.load(Ordering::Relaxed);
        let sf = self.singleflight.stats();
        let full_hits = l1 + l2 + sf.follower_coalesced_hits;

        let tot_p = self
            .counters
            .total_prompt_tokens_est
            .load(Ordering::Relaxed);
        let tot_o = self
            .counters
            .total_output_tokens_est
            .load(Ordering::Relaxed);
        let up_p = self.counters.upstream_prompt_tokens.load(Ordering::Relaxed);
        let up_o = self.counters.upstream_output_tokens.load(Ordering::Relaxed);

        let in_save = if tot_p > 0 {
            1.0 - (up_p as f64 / tot_p as f64)
        } else {
            0.0
        };
        let out_save = if tot_o > 0 {
            1.0 - (up_o as f64 / tot_o as f64)
        } else {
            0.0
        };
        let tot_all = tot_p + tot_o;
        let tot_save = if tot_all > 0 {
            1.0 - ((up_p + up_o) as f64 / tot_all as f64)
        } else {
            0.0
        };

        let avg_latency_ms = if total > 0 {
            (self.counters.total_latency_us.load(Ordering::Relaxed) as f64 / total as f64) / 1000.0
        } else {
            0.0
        };

        let audit_cnt = self.counters.shadow_audit_count.load(Ordering::Relaxed);
        let rolling_shadow_quality = if audit_cnt > 0 {
            (self.counters.shadow_quality_sum_bp.load(Ordering::Relaxed) as f64
                / (audit_cnt as f64 * 10_000.0))
                .clamp(0.0, 1.0)
        } else {
            1.0
        };

        let crc_status =
            self.crc.read().map(|c| c.status()).unwrap_or_else(|_| {
                ConformalRiskController::new(0.05, 4.0, 0.08, 2.35, 512).status()
            });

        let (redis_pub, redis_err) = self.redis_bus.stats();

        AdminStatsSnapshot {
            backend_mode: self.storage.backend_mode().to_string(),
            redis_sync_enabled: self.redis_bus.is_enabled(),
            redis_published_events: redis_pub,
            redis_publish_errors: redis_err,
            total_requests: total,
            l1_private_hits: l1,
            l2_global_hits: l2,
            full_cache_hit_rate: if total > 0 {
                round_n(full_hits as f64 / total as f64, 4)
            } else {
                0.0
            },
            dag_partial_hits: dag_partial,
            dag_partial_hit_rate: if total > 0 {
                round_n(dag_partial as f64 / total as f64, 4)
            } else {
                0.0
            },
            dag_atomized_entries: self.counters.dag_atomized_entries.load(Ordering::Relaxed),
            decontextualized_promotions: self
                .counters
                .decontextualized_promotions
                .load(Ordering::Relaxed),
            symbolic_guard_rejections: self
                .counters
                .symbolic_guard_rejections
                .load(Ordering::Relaxed),
            bypass_requests: self.counters.bypass_requests.load(Ordering::Relaxed),
            upstream_calls: self.counters.upstream_calls.load(Ordering::Relaxed),
            fail_open_fallbacks: self.counters.fail_open_fallbacks.load(Ordering::Relaxed),
            total_prompt_tokens_est: tot_p,
            total_output_tokens_est: tot_o,
            upstream_prompt_tokens: up_p,
            upstream_output_tokens: up_o,
            input_token_savings_ratio: round_n(in_save.clamp(0.0, 1.0), 4),
            output_token_savings_ratio: round_n(out_save.clamp(0.0, 1.0), 4),
            total_token_savings_ratio: round_n(tot_save.clamp(0.0, 1.0), 4),
            avg_latency_ms: round_n(avg_latency_ms, 3),
            singleflight: sf,
            lifecycle: self.storage.lifecycle_stats(),
            crc: crc_status,
            rolling_shadow_quality: round_n(rolling_shadow_quality, 4),
            shadow_audit_count: audit_cnt,
            rate_limiter_rejected: self.rate_limiter.rejected_total(),
            embedding_breaker: self.embedding_breaker.snapshot(),
            storage_breaker: self.storage_breaker.snapshot(),
        }
    }

    /// Render Prometheus text exposition format (`GET /metrics`).
    pub fn render_prometheus_metrics(&self) -> String {
        let s = self.admin_stats();
        format!(
            "# HELP edkvm_requests_total Total chat completion requests handled by SharedKvGateway\n\
             # TYPE edkvm_requests_total counter\n\
             edkvm_requests_total {}\n\
             # HELP edkvm_cache_hits_total Cache hits partitioned by tier\n\
             # TYPE edkvm_cache_hits_total counter\n\
             edkvm_cache_hits_total{{tier=\"l1_private\"}} {}\n\
             edkvm_cache_hits_total{{tier=\"l2_global\"}} {}\n\
             edkvm_cache_hits_total{{tier=\"dag_partial\"}} {}\n\
             edkvm_cache_hits_total{{tier=\"singleflight_coalesced\"}} {}\n\
             # HELP edkvm_upstream_calls_total Actual upstream LLM invocations\n\
             # TYPE edkvm_upstream_calls_total counter\n\
             edkvm_upstream_calls_total {}\n\
             # HELP edkvm_symbolic_guard_rejections_total False-hit candidates blocked by complex-symbolic guard\n\
             # TYPE edkvm_symbolic_guard_rejections_total counter\n\
             edkvm_symbolic_guard_rejections_total {}\n\
             # HELP edkvm_dag_atomized_entries_total Atomic entries created via async write-amplified atomization\n\
             # TYPE edkvm_dag_atomized_entries_total counter\n\
             edkvm_dag_atomized_entries_total {}\n\
             # HELP edkvm_token_savings_ratio Real token savings ratio\n\
             # TYPE edkvm_token_savings_ratio gauge\n\
             edkvm_token_savings_ratio{{kind=\"input\"}} {:.4}\n\
             edkvm_token_savings_ratio{{kind=\"output\"}} {:.4}\n\
             edkvm_token_savings_ratio{{kind=\"total\"}} {:.4}\n\
             # HELP edkvm_crc_lambda_t Current online Conformal Risk Control threshold\n\
             # TYPE edkvm_crc_lambda_t gauge\n\
             edkvm_crc_lambda_t {:.4}\n\
             # HELP edkvm_e_process_value Anytime-valid E-Process martingale statistic\n\
             # TYPE edkvm_e_process_value gauge\n\
             edkvm_e_process_value {:.4}\n\
             # HELP edkvm_shadow_quality_score Rolling shadow-audited equivalent quality score\n\
             # TYPE edkvm_shadow_quality_score gauge\n\
             edkvm_shadow_quality_score {:.4}\n\
             # HELP edkvm_wtinylfu_entries Live W-TinyLFU managed cache entries\n\
             # TYPE edkvm_wtinylfu_entries gauge\n\
             edkvm_wtinylfu_entries {}\n\
             # HELP edkvm_knowledge_epoch Current O(1) cache invalidation epoch\n\
             # TYPE edkvm_knowledge_epoch gauge\n\
             edkvm_knowledge_epoch {}\n\
             # HELP edkvm_fail_open_fallbacks_total Fail-Open transparent degradations\n\
             # TYPE edkvm_fail_open_fallbacks_total counter\n\
             edkvm_fail_open_fallbacks_total {}\n\
             # HELP edkvm_rate_limiter_rejected_total HTTP 429 rate-limited requests\n\
             # TYPE edkvm_rate_limiter_rejected_total counter\n\
             edkvm_rate_limiter_rejected_total {}\n",
            s.total_requests,
            s.l1_private_hits,
            s.l2_global_hits,
            s.dag_partial_hits,
            s.singleflight.follower_coalesced_hits,
            s.upstream_calls,
            s.symbolic_guard_rejections,
            s.dag_atomized_entries,
            s.input_token_savings_ratio,
            s.output_token_savings_ratio,
            s.total_token_savings_ratio,
            s.crc.lambda_t,
            s.crc.e_value,
            s.rolling_shadow_quality,
            s.lifecycle.live_entries,
            s.lifecycle.knowledge_epoch,
            s.fail_open_fallbacks,
            s.rate_limiter_rejected,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapters::{CompositeOracleAdapter, ReqwestSlmRenderer};

    #[test]
    fn universal_symbolic_guard_blocks_paws_swaps_gsm8k_numbers_and_entity_clashes() {
        // 1. PAWS directional role swap ("from New York to Florida" vs "from Florida to New York").
        let fp_a = extract_symbolic_fingerprint("Flights from New York to Florida are expensive.");
        let fp_b = extract_symbolic_fingerprint("Flights from Florida to New York are expensive.");
        let v_paws = verify_symbolic_equivalence(&fp_a, &fp_b, 0.98);
        assert!(
            !v_paws.passed,
            "PAWS role swap must be rejected despite 0.98 dense cosine, got {v_paws:?}"
        );

        // 2. GSM8K numeric change (16 eggs vs 18 eggs).
        let fp_n1 = extract_symbolic_fingerprint("Janet's ducks lay 16 eggs per day. She eats 3.");
        let fp_n2 = extract_symbolic_fingerprint("Janet's ducks lay 18 eggs per day. She eats 3.");
        let v_num = verify_symbolic_equivalence(&fp_n1, &fp_n2, 0.99);
        assert!(!v_num.passed);
        assert_eq!(v_num.reason, "NUMERIC_MULTISET_MISMATCH");

        // 3. Cross-entity collision ("capital of France" vs "capital of Germany").
        let fp_e1 = extract_symbolic_fingerprint("What is the capital of France?");
        let fp_e2 = extract_symbolic_fingerprint("What is the capital of Germany?");
        let v_ent = verify_symbolic_equivalence(&fp_e1, &fp_e2, 0.90);
        assert!(!v_ent.passed);
        assert_eq!(v_ent.reason, "ENTITY_MISMATCH");

        // 4. Interrogative clash ("When was Einstein born?" vs "Where was Einstein born?").
        let fp_i1 = extract_symbolic_fingerprint("When was Albert Einstein born?");
        let fp_i2 = extract_symbolic_fingerprint("Where was Albert Einstein born?");
        let v_int = verify_symbolic_equivalence(&fp_i1, &fp_i2, 0.93);
        assert!(!v_int.passed);
        assert_eq!(v_int.reason, "INTERROGATIVE_TYPE_CLASH");

        // 5. Legitimate paraphrase passes cleanly!
        let fp_p1 = extract_symbolic_fingerprint("How can I learn Python programming quickly?");
        let fp_p2 = extract_symbolic_fingerprint("What is the fastest way to learn Python coding?");
        let v_ok = verify_symbolic_equivalence(&fp_p1, &fp_p2, 0.91);
        assert!(v_ok.passed, "legitimate paraphrase should pass: {v_ok:?}");
    }

    #[tokio::test]
    async fn shared_gateway_performs_cross_user_l2_hit_and_dag_partial_hit() {
        let cfg = EdkvmConfig {
            enable_l2_global_sharing: true,
            enable_dag_partial_hit: true,
            l2_similarity_threshold: 0.85,
            ..Default::default()
        };

        let oracle: Arc<dyn OraclePort> = Arc::new(CompositeOracleAdapter::new(cfg.stalk_dim));
        let slm: Arc<dyn SlmRendererPort> = Arc::new(ReqwestSlmRenderer::new());
        let gw = Arc::new(SharedKvGateway::new(&cfg, oracle, slm));
        gw.register_eval_oracle(
            vec![
                (
                    "What is the capital of France?".to_string(),
                    "Paris".to_string(),
                ),
                (
                    "What is the capital of Japan?".to_string(),
                    "Tokyo".to_string(),
                ),
            ],
            None,
        );
        let ref_qa = Arc::new(BTreeMap::new());

        // User A asks Q1 -> populates L2 global shared pool.
        let scope_a = RequestScope::from_metadata(Some("tenant-a"), Some("user-a"), None);
        let r1 = gw
            .handle_chat_query(
                "What is the capital of France?",
                &scope_a,
                None,
                &cfg,
                &ref_qa,
            )
            .await
            .expect("q1 ok");
        assert_eq!(r1.response_text, "Paris");
        assert_eq!(r1.route, RouteTier::FullOracle);

        // User B asks a compound prompt containing Q1 (cached!) + Q2 (uncached!) -> DAG Delta Partial Hit!
        let scope_b = RequestScope::from_metadata(Some("tenant-b"), Some("user-b"), None);
        let r2 = gw
            .handle_chat_query(
                "1. What is the capital of France? 2. What is the capital of Japan?",
                &scope_b,
                None,
                &cfg,
                &ref_qa,
            )
            .await
            .expect("q2 ok");
        assert!(r2.was_partial_hit, "expected DAG partial hit");
        assert_eq!(r2.dag_cached_nodes, 1);
        assert_eq!(r2.dag_miss_nodes, 1);
        assert!(r2.response_text.contains("Paris"));
        assert!(r2.response_text.contains("Tokyo"));

        // User C now asks Q2 alone -> hits L2 global cache directly (0 upstream calls)!
        let scope_c = RequestScope::from_metadata(Some("tenant-c"), Some("user-c"), None);
        let r3 = gw
            .handle_chat_query(
                "What is the capital of Japan?",
                &scope_c,
                None,
                &cfg,
                &ref_qa,
            )
            .await
            .expect("q3 ok");
        assert_eq!(r3.route, RouteTier::LocalDirect);
        assert_eq!(r3.response_text, "Tokyo");
        assert_eq!(gw.admin_stats().upstream_calls, 2);
    }
}
