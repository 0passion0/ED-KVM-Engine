//! Phase 6 Zero-Lexicon Pure Mathematical & Subword Geometric Invariants (`subword_math.rs`).
//!
//! Replaces all hardcoded natural-language word lists (stopwords, antonyms, negation tables,
//! entity aliases, and Chinese/English regex lexicons) with language-agnostic primitives:
//!   1. `bge-m3` Native Sparse Salient Diff ($\mathcal{D}_{\text{salient}}$ and peak ratio $\rho_{\max}$)
//!   2. Subword Weighted Kendall-Tau Inversion ($\mathcal{I}_{\text{order}}$) over Top-K shared tokens
//!   3. Pure Unicode Math/Numeric Lexer (`\p{Nd}`, decimals, scientific notation, math operators)
//!   4. Codepoint Diff-Window Long-Text Extractor for full-resolution Stage 2 NLI verification
//!   5. Pure Math & Protocol Security Detectors (Luhn checksum, Shannon entropy $H(s) > 4.5$,
//!      and strict protocol syntax regexes with zero natural-language keywords).

use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

/// Ordered subword token returned by `bge-m3` `/v1/embeddings/hybrid` (or pure math fallback).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SparseToken {
    /// Subword vocabulary ID (or deterministic FNV-1a token hash in offline fallback mode).
    pub id: u32,
    /// First/current sequence position index (0-based) for order-inversion geometry.
    pub pos: u32,
    /// Native model lexical salience weight $w(t) > 0$.
    pub weight: f32,
}

/// Pure mathematical summary of symmetric salient subword difference between two queries.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SparseSalientDiff {
    /// Symmetric salient diff mass ratio $\mathcal{D}_{\text{salient}} \in [0, 1]$.
    pub salient_diff: f64,
    /// Peak unmatched token salience normalized by mean union salience $\rho_{\max} \ge 0$.
    pub rho_max: f64,
    /// Symmetric substitution peak $\min(\rho_{A\setminus B}, \rho_{B\setminus A}) \ge 0$ (non-zero only on two-sided token swap).
    pub rho_bi_min: f64,
    /// Weighted Jaccard overlap $1 - \mathcal{D}_{\text{salient}} \in [0, 1]$.
    pub overlap: f64,
    /// Mean token weight in query A (salience density).
    pub mean_weight_a: f64,
    /// Mean token weight in query B (salience density).
    pub mean_weight_b: f64,
    /// Number of unmatched salient token IDs in $T_1 \triangle T_2$.
    pub diff_token_count: usize,
    /// True when any genuinely salient subword differs (strips Fast-Path -> forces NLI).
    pub has_salient_perturbation: bool,
    /// Fraction of query A's salient sparse weight absent from query B in `[0, 1]`.
    #[serde(default)]
    pub uncovered_mass_a: f64,
    /// Fraction of query B's salient sparse weight absent from query A in `[0, 1]`.
    #[serde(default)]
    pub uncovered_mass_b: f64,
}

/// Extracted pure mathematical symbols from text (zero natural-language words).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MathNumericSignature {
    /// Sorted deduplicated canonical Arabic numerals (including decimals/scientific/percent).
    pub numbers: Vec<String>,
    /// Sequence-ordered canonical Arabic numerals (captures operand swaps like `10 - 3` vs `3 - 10`).
    pub ordered_numbers: Vec<String>,
    /// Sequence-ordered pure mathematical comparison/relation operators (`<=`, `>=`, `!=`, `<`, `>`, `=`).
    pub math_operators: Vec<String>,
}

fn fnv1a_32(bytes: &[u8]) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for &b in bytes {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

/// Pure Unicode numeric & math-operator lexer (language-agnostic, zero NL lexicons).
pub fn extract_math_signature(text: &str) -> MathNumericSignature {
    static NUM_RE: OnceLock<Regex> = OnceLock::new();
    static OP_RE: OnceLock<Regex> = OnceLock::new();
    let num_re = NUM_RE.get_or_init(|| {
        Regex::new(
            r"(?x)
            (?P<val>
                (?:\d{1,3}(?:,\d{3})+|\d+)
                (?:\.\d+)?
                (?:[eE][+-]?\d+)?
                %?
            )
        ",
        )
        .expect("valid numeric regex")
    });
    let op_re = OP_RE.get_or_init(|| {
        Regex::new(r"(<=|>=|!=|==|<>|≤|≥|≠|<|>|=)").expect("valid math operator regex")
    });

    let mut ordered_numbers = Vec::new();
    for cap in num_re.captures_iter(text) {
        if let Some(m) = cap.name("val") {
            let raw = m.as_str().replace(',', "");
            let canon = canonicalize_arabic_number(&raw);
            if !canon.is_empty() {
                ordered_numbers.push(canon);
            }
        }
    }

    let mut numbers = ordered_numbers.clone();
    numbers.sort();
    numbers.dedup();

    let mut math_operators = Vec::new();
    for m in op_re.find_iter(text) {
        let norm = match m.as_str() {
            "≤" => "<=",
            "≥" => ">=",
            "≠" | "<>" => "!=",
            "==" => "=",
            other => other,
        };
        math_operators.push(norm.to_string());
    }

    MathNumericSignature {
        numbers,
        ordered_numbers,
        math_operators,
    }
}

fn canonicalize_arabic_number(raw: &str) -> String {
    let is_pct = raw.ends_with('%');
    let body = raw.trim_end_matches('%');
    if let Ok(val) = body.parse::<f64>() {
        if !val.is_finite() {
            return String::new();
        }
        let formatted = if (val - val.round()).abs() <= 1e-9 && val.abs() < 1e15 {
            format!("{}", val.round() as i64)
        } else {
            let s = format!("{val:.6}");
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        };
        if is_pct {
            format!("{formatted}%")
        } else {
            formatted
        }
    } else {
        raw.to_string()
    }
}

/// Deterministic language-agnostic fallback sparse tokenizer when remote `bge-m3` is offline.
///
/// Uses zero natural-language word lists or dictionaries: splits purely on Unicode script/ASCII
/// boundaries (keeping code identifiers & numerals intact, emitting Unicode char unigrams +
/// bigrams for non-ASCII CJK/ideographic runs) and hashes spans via FNV-1a to `u32` IDs.
pub fn fallback_sparse_tokens(text: &str) -> Vec<SparseToken> {
    let mut raw_spans: Vec<(u32, u32, f32)> = Vec::new();
    let mut pos: u32 = 0;

    let chars: Vec<char> = text.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        if ch.is_ascii_alphanumeric() || ch == '_' {
            let start = i;
            while i < chars.len()
                && (chars[i].is_ascii_alphanumeric() || chars[i] == '_' || chars[i] == '-')
            {
                i += 1;
            }
            let span: String = chars[start..i]
                .iter()
                .map(|c| c.to_ascii_lowercase())
                .collect();
            let trimmed = span.trim_matches('-');
            if !trimmed.is_empty() {
                let id = fnv1a_32(trimmed.as_bytes());
                let len_bonus = (trimmed.len().min(12) as f32).ln_1p() * 0.45;
                raw_spans.push((id, pos, 0.35 + len_bonus));
                pos += 1;
            }
        } else if ch.is_alphabetic() {
            // Non-ASCII alphabetic/ideographic run (CJK, Cyrillic, Arabic, Greek, etc.):
            // emit character unigrams + adjacent bigrams purely mathematically without any lexicon.
            let start = i;
            while i < chars.len() && chars[i].is_alphabetic() && !chars[i].is_ascii() {
                i += 1;
            }
            let run = &chars[start..i];
            for (idx, &c) in run.iter().enumerate() {
                let mut buf = [0u8; 4];
                let s = c.encode_utf8(&mut buf);
                raw_spans.push((fnv1a_32(s.as_bytes()), pos, 0.55));
                if idx + 1 < run.len() {
                    let mut bg = String::with_capacity(8);
                    bg.push(c);
                    bg.push(run[idx + 1]);
                    raw_spans.push((fnv1a_32(bg.as_bytes()), pos, 0.95));
                }
                pos += 1;
            }
        } else {
            i += 1;
        }
    }

    // Aggregate per token ID keeping earliest sequence position & sublinear TF salience.
    let mut by_id: HashMap<u32, (u32, f32, u32)> = HashMap::new();
    for (id, p, base_w) in raw_spans {
        let entry = by_id.entry(id).or_insert((p, base_w, 0));
        if p < entry.0 {
            entry.0 = p;
        }
        if base_w > entry.1 {
            entry.1 = base_w;
        }
        entry.2 += 1;
    }

    let mut out: Vec<SparseToken> = by_id
        .into_iter()
        .map(|(id, (first_pos, base_w, count))| SparseToken {
            id,
            pos: first_pos,
            weight: base_w * (1.0 + (count as f32).ln() * 0.25),
        })
        .collect();
    out.sort_by_key(|t| (t.pos, t.id));
    out
}

/// Convert legacy `BTreeMap<String, f32>` sparse lexical weights (from older cache records)
/// into deterministic `Vec<SparseToken>` when `sparse_tokens` is empty.
pub fn sparse_tokens_from_map(map: &BTreeMap<String, f32>) -> Vec<SparseToken> {
    let mut out: Vec<SparseToken> = map
        .iter()
        .enumerate()
        .filter(|(_, (_, &w))| w > 1e-4)
        .map(|(idx, (k, &w))| SparseToken {
            id: k.parse::<u32>().unwrap_or_else(|_| fnv1a_32(k.as_bytes())),
            pos: idx as u32,
            weight: w,
        })
        .collect();
    out.sort_by_key(|t| (t.pos, t.id));
    out
}

/// Compute `bge-m3` Native Sparse Salient Diff ($\mathcal{D}_{\text{salient}}$ and $\rho_{\max}$).
///
/// Even on a 500-token code prompt with 99% dense cosine similarity, a single high-salience
/// token flip (e.g. `保留` vs `移除`, `大于` vs `小于`) yields a large $\rho_{\max}$ and sets
/// `has_salient_perturbation = true`, stripping Fast-Path eligibility and forcing Stage 2 NLI.
pub fn compute_sparse_salient_diff(a: &[SparseToken], b: &[SparseToken]) -> SparseSalientDiff {
    if a.is_empty() && b.is_empty() {
        return SparseSalientDiff {
            salient_diff: 0.0,
            rho_max: 0.0,
            rho_bi_min: 0.0,
            overlap: 1.0,
            mean_weight_a: 0.0,
            mean_weight_b: 0.0,
            diff_token_count: 0,
            has_salient_perturbation: false,
            uncovered_mass_a: 0.0,
            uncovered_mass_b: 0.0,
        };
    }

    let mut map_a: HashMap<u32, f64> = HashMap::with_capacity(a.len());
    let mut max_a = 0.0_f64;
    for t in a {
        let w = (t.weight as f64).max(0.0);
        if w > max_a {
            max_a = w;
        }
        let e = map_a.entry(t.id).or_insert(0.0);
        if w > *e {
            *e = w;
        }
    }

    let mut map_b: HashMap<u32, f64> = HashMap::with_capacity(b.len());
    let mut max_b = 0.0_f64;
    for t in b {
        let w = (t.weight as f64).max(0.0);
        if w > max_b {
            max_b = w;
        }
        let e = map_b.entry(t.id).or_insert(0.0);
        if w > *e {
            *e = w;
        }
    }

    // Filter out near-zero background punctuation noise (< 8% of peak weight) purely by weight.
    let floor_a = max_a * 0.08;
    let floor_b = max_b * 0.08;
    map_a.retain(|_, w| *w > floor_a);
    map_b.retain(|_, w| *w > floor_b);

    let mean_weight_a = if map_a.is_empty() {
        0.0
    } else {
        map_a.values().sum::<f64>() / map_a.len() as f64
    };
    let mean_weight_b = if map_b.is_empty() {
        0.0
    } else {
        map_b.values().sum::<f64>() / map_b.len() as f64
    };

    let mut union_sum = 0.0_f64;
    let mut union_count = 0usize;
    let mut sym_diff_sum = 0.0_f64;
    let mut max_unmatched_a = 0.0_f64;
    let mut max_unmatched_b = 0.0_f64;
    let mut sum_a = 0.0_f64;
    let mut unmatched_sum_a = 0.0_f64;
    let mut sum_b = 0.0_f64;
    let mut unmatched_sum_b = 0.0_f64;
    let mut diff_token_count = 0usize;

    for (&id, &wa) in &map_a {
        sum_a += wa;
        if let Some(&wb) = map_b.get(&id) {
            union_sum += wa.max(wb);
            union_count += 1;
        } else {
            union_sum += wa;
            union_count += 1;
            sym_diff_sum += wa;
            unmatched_sum_a += wa;
            diff_token_count += 1;
            if wa > max_unmatched_a {
                max_unmatched_a = wa;
            }
        }
    }
    for (&id, &wb) in &map_b {
        sum_b += wb;
        if !map_a.contains_key(&id) {
            union_sum += wb;
            union_count += 1;
            sym_diff_sum += wb;
            unmatched_sum_b += wb;
            diff_token_count += 1;
            if wb > max_unmatched_b {
                max_unmatched_b = wb;
            }
        }
    }

    let mean_union = if union_count > 0 {
        union_sum / union_count as f64
    } else {
        0.0
    };
    let salient_diff = if union_sum > 1e-9 {
        (sym_diff_sum / union_sum).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let rho_a = if mean_union > 1e-9 {
        (max_unmatched_a / mean_union).max(0.0)
    } else {
        0.0
    };
    let rho_b = if mean_union > 1e-9 {
        (max_unmatched_b / mean_union).max(0.0)
    } else {
        0.0
    };
    let rho_max = rho_a.max(rho_b);
    let rho_bi_min = rho_a.min(rho_b);
    let overlap = (1.0 - salient_diff).clamp(0.0, 1.0);

    // Any unmatched salient token at >= 0.72x average salience (or >= 4% total diff mass)
    // is a genuine semantic/micro-perturbation that MUST strip Fast-Path and invoke NLI.
    let has_salient_perturbation =
        diff_token_count > 0 && (rho_max >= 0.72 || salient_diff >= 0.04);
    let uncovered_mass_a = if sum_a > 1e-9 {
        (unmatched_sum_a / sum_a).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let uncovered_mass_b = if sum_b > 1e-9 {
        (unmatched_sum_b / sum_b).clamp(0.0, 1.0)
    } else {
        0.0
    };

    SparseSalientDiff {
        salient_diff,
        rho_max,
        rho_bi_min,
        overlap,
        mean_weight_a,
        mean_weight_b,
        diff_token_count,
        has_salient_perturbation,
        uncovered_mass_a,
        uncovered_mass_b,
    }
}

/// Subword Weighted Kendall-Tau Inversion ($\mathcal{I}_{\text{order}} \in [0, 1]$).
///
/// Computes pairwise rank inversions over the Top-`top_k` (default 16) shared high-salience
/// subword IDs weighted by $\sqrt{w_a(i) w_b(i) w_a(j) w_b(j)}$.
/// Captures PAWS / PAWS-X subject-object and role swaps across ALL languages without any
/// tokenizer lexicon, POS tagger, or directional preposition list.
pub fn compute_weighted_kendall_tau_inversion(
    a: &[SparseToken],
    b: &[SparseToken],
    top_k: usize,
) -> f64 {
    if a.len() < 2 || b.len() < 2 || top_k < 2 {
        return 0.0;
    }

    // Map token ID -> (earliest pos, max weight)
    let mut map_a: HashMap<u32, (u32, f64)> = HashMap::with_capacity(a.len());
    for t in a {
        let w = (t.weight as f64).max(0.0);
        map_a
            .entry(t.id)
            .and_modify(|(p, mw)| {
                if t.pos < *p {
                    *p = t.pos;
                }
                if w > *mw {
                    *mw = w;
                }
            })
            .or_insert((t.pos, w));
    }

    let mut map_b: HashMap<u32, (u32, f64)> = HashMap::with_capacity(b.len());
    for t in b {
        let w = (t.weight as f64).max(0.0);
        map_b
            .entry(t.id)
            .and_modify(|(p, mw)| {
                if t.pos < *p {
                    *p = t.pos;
                }
                if w > *mw {
                    *mw = w;
                }
            })
            .or_insert((t.pos, w));
    }

    // Collect shared salient tokens: (pos_a, pos_b, combined_weight)
    let mut shared: Vec<(u32, u32, f64)> = Vec::new();
    for (&id, &(pa, wa)) in &map_a {
        if let Some(&(pb, wb)) = map_b.get(&id) {
            let joint = (wa * wb).sqrt();
            if joint > 1e-4 {
                shared.push((pa, pb, joint));
            }
        }
    }

    if shared.len() < 2 {
        return 0.0;
    }

    // Keep Top-K highest-salience shared subwords.
    shared.sort_by(|x, y| y.2.total_cmp(&x.2));
    shared.truncate(top_k);
    // Order by pos_a for clean pairwise inversion scan.
    shared.sort_by_key(|x| x.0);

    let mut total_w = 0.0_f64;
    let mut discordant_w = 0.0_f64;
    let n = shared.len();
    for i in 0..n {
        for j in (i + 1)..n {
            if shared[i].0 == shared[j].0 || shared[i].1 == shared[j].1 {
                continue;
            }
            let pair_w = shared[i].2 * shared[j].2;
            total_w += pair_w;
            if shared[i].1 > shared[j].1 {
                discordant_w += pair_w;
            }
        }
    }

    if total_w <= 1e-12 {
        0.0
    } else {
        (discordant_w / total_w).clamp(0.0, 1.0)
    }
}

/// Pure-math subword adjacency order-break invariant ($\mathcal{I}_{\text{adj}} \in [0, 1]$).
///
/// Defined over ordered subword ID sequences $T_1, T_2$ with unigram sets $U_1, U_2$ and adjacent
/// bigram sets $B_1, B_2$ as:
///   $\mathcal{I}_{\text{adj}} = \frac{|U_1 \cap U_2|}{\min(|U_1|, |U_2|)} \cdot \left(1 - \frac{|B_1 \cap B_2|}{\min(|B_1|, |B_2|)}\right)$.
///
/// Key properties (zero natural-language lexicons):
///   - Exact matches and one-sided prefix/suffix additions satisfy $B_1 \subseteq B_2 \implies \mathcal{I}_{\text{adj}} = 0$.
///   - Adversarial bag-of-words swaps (PAWS / PAWS-X) have high unigram containment with broken
///     adjacent bigrams, causing $\mathcal{I}_{\text{adj}}$ to spike even when only two entities swap.
pub fn compute_subword_adjacency_break(a: &[SparseToken], b: &[SparseToken]) -> f64 {
    if a.len() < 2 || b.len() < 2 {
        return 0.0;
    }
    let mut sa: Vec<(u32, u32)> = a.iter().map(|t| (t.pos, t.id)).collect();
    let mut sb: Vec<(u32, u32)> = b.iter().map(|t| (t.pos, t.id)).collect();
    sa.sort_unstable();
    sb.sort_unstable();

    let ua: std::collections::HashSet<u32> = sa.iter().map(|&(_, id)| id).collect();
    let ub: std::collections::HashSet<u32> = sb.iter().map(|&(_, id)| id).collect();
    let min_u = ua.len().min(ub.len());
    if min_u < 2 {
        return 0.0;
    }
    let uni_inter = ua.iter().filter(|id| ub.contains(id)).count();
    let uni_contain = uni_inter as f64 / min_u as f64;

    let ba: std::collections::HashSet<(u32, u32)> =
        sa.windows(2).map(|w| (w[0].1, w[1].1)).collect();
    let bb: std::collections::HashSet<(u32, u32)> =
        sb.windows(2).map(|w| (w[0].1, w[1].1)).collect();
    let min_b = ba.len().min(bb.len());
    if min_b == 0 {
        return 0.0;
    }
    let bi_inter = ba.iter().filter(|bg| bb.contains(bg)).count();
    let bi_contain = bi_inter as f64 / min_b as f64;

    (uni_contain * (1.0 - bi_contain)).clamp(0.0, 1.0)
}

/// Pure codepoint Diff-Window extractor for long prompts (`> trigger_chars`, e.g. 220 chars).
///
/// Locates the exact longest common prefix and suffix between `q1` and `q2` purely mathematically,
/// then returns compact windows `[head_anchor ... symmetric_diff_context ... tail_anchor]` that
/// fit cleanly inside a 256-token Cross-Encoder / mDeBERTa NLI sequence window so micro-edits
/// buried at token 450 of a 600-token code prompt are never truncated away!
pub fn extract_diff_window_pair(
    q1: &str,
    q2: &str,
    trigger_chars: usize,
) -> Option<(String, String)> {
    let c1: Vec<char> = q1.chars().collect();
    let c2: Vec<char> = q2.chars().collect();
    if c1.len() <= trigger_chars && c2.len() <= trigger_chars {
        return None;
    }

    let min_len = c1.len().min(c2.len());
    let mut prefix = 0usize;
    while prefix < min_len && c1[prefix] == c2[prefix] {
        prefix += 1;
    }
    let mut suffix = 0usize;
    while suffix < (min_len - prefix) && c1[c1.len() - 1 - suffix] == c2[c2.len() - 1 - suffix] {
        suffix += 1;
    }

    let build_window = |chars: &[char]| -> String {
        let n = chars.len();
        if n <= trigger_chars {
            return chars.iter().collect();
        }
        let head_len = 20usize.min(n);
        let ctx_radius = 36usize;
        let diff_start = prefix.saturating_sub(ctx_radius);
        let diff_end = (n.saturating_sub(suffix) + ctx_radius).min(n);
        let max_diff_span = 96usize;
        let clamped_diff_end = if diff_end > diff_start + max_diff_span {
            diff_start + max_diff_span
        } else {
            diff_end
        };

        let mut parts: Vec<String> = Vec::new();
        if diff_start > head_len + 8 {
            parts.push(
                chars[..head_len]
                    .iter()
                    .collect::<String>()
                    .trim()
                    .to_string(),
            );
            parts.push(
                chars[diff_start..clamped_diff_end]
                    .iter()
                    .collect::<String>()
                    .trim()
                    .to_string(),
            );
        } else {
            parts.push(
                chars[..clamped_diff_end]
                    .iter()
                    .collect::<String>()
                    .trim()
                    .to_string(),
            );
        }

        let tail_len = 16usize;
        if clamped_diff_end + tail_len + 8 < n {
            parts.push(
                chars[n - tail_len..]
                    .iter()
                    .collect::<String>()
                    .trim()
                    .to_string(),
            );
        }
        parts.retain(|p| !p.is_empty());
        parts.join(" ... ")
    };

    let w1 = build_window(&c1);
    let w2 = build_window(&c2);
    if w1.is_empty() || w2.is_empty() {
        None
    } else {
        Some((w1, w2))
    }
}

/// Standard Luhn mod-10 checksum verification over contiguous 13..=19 digit card candidates.
pub fn has_luhn_credit_card(text: &str) -> bool {
    static CARD_RE: OnceLock<Regex> = OnceLock::new();
    let re = CARD_RE.get_or_init(|| {
        Regex::new(r"(?x)(?:^|[^\d])((?:\d[\s-]?){13,19})(?:[^\d]|$)").expect("card regex")
    });
    for cap in re.captures_iter(text) {
        if let Some(m) = cap.get(1) {
            let digits: Vec<u32> = m.as_str().chars().filter_map(|c| c.to_digit(10)).collect();
            if !(13..=19).contains(&digits.len()) {
                continue;
            }
            if digits.iter().all(|&d| d == digits[0]) {
                continue;
            }
            // Reject simple ascending/descending synthetic sequences like 1234567890123.
            let is_sequential = digits
                .windows(2)
                .all(|w| (w[0] + 1) % 10 == w[1] || (w[1] + 1) % 10 == w[0]);
            if is_sequential {
                continue;
            }
            if luhn_valid(&digits) {
                return true;
            }
        }
    }
    false
}

fn luhn_valid(digits: &[u32]) -> bool {
    let mut sum = 0u32;
    let mut double = false;
    for &d in digits.iter().rev() {
        let mut v = d;
        if double {
            v *= 2;
            if v > 9 {
                v -= 9;
            }
        }
        sum += v;
        double = !double;
    }
    sum.is_multiple_of(10)
}

/// Shannon character entropy $H(s) = -\sum p_c \log_2 p_c$ in bits per character.
pub fn shannon_entropy_bits(s: &str) -> f64 {
    let len = s.chars().count();
    if len == 0 {
        return 0.0;
    }
    let mut counts: HashMap<char, usize> = HashMap::new();
    for c in s.chars() {
        *counts.entry(c).or_insert(0) += 1;
    }
    let total = len as f64;
    let mut h = 0.0_f64;
    for &cnt in counts.values() {
        let p = cnt as f64 / total;
        if p > 0.0 {
            h -= p * p.log2();
        }
    }
    h
}

/// Detect high-entropy secret/token strings purely mathematically ($H(s) > 4.5$ bits/char).
///
/// Only flags non-URL, non-whitespace ASCII token strings of length `>= 20` containing at least
/// 3 character classes (uppercase, lowercase, digit, symbol) so ordinary prose and code identifiers
/// (`ERR_CONNECTION_REFUSED`, `Arc<Mutex<T>>`) never false-positive.
pub fn has_high_entropy_secret(text: &str) -> bool {
    for raw_tok in text.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '"' | '\'' | ',' | ';' | '(' | ')' | '[' | ']' | '{' | '}'
            )
    }) {
        let tok = raw_tok.trim_matches(|c: char| matches!(c, ':' | '=' | '<' | '>'));
        if tok.len() < 20 || !tok.is_ascii() {
            continue;
        }
        if tok.starts_with("http://") || tok.starts_with("https://") {
            continue;
        }
        let has_upper = tok.bytes().any(|b| b.is_ascii_uppercase());
        let has_lower = tok.bytes().any(|b| b.is_ascii_lowercase());
        let has_digit = tok.bytes().any(|b| b.is_ascii_digit());
        let has_sym = tok
            .bytes()
            .any(|b| matches!(b, b'-' | b'_' | b'+' | b'/' | b'=' | b'.'));
        let classes =
            u8::from(has_upper) + u8::from(has_lower) + u8::from(has_digit) + u8::from(has_sym);
        if classes >= 3 && has_digit && shannon_entropy_bits(tok) > 4.5 {
            return true;
        }
    }
    false
}

/// Pure protocol/format security detector (ZERO natural-language semantic words).
///
/// Detects:
///   - Email addresses (`local@domain.tld`)
///   - IPv4 & IPv6 literals
///   - JWT tokens (`eyJ...`)
///   - PEM private key blocks (`-----BEGIN ... PRIVATE KEY-----`)
///   - Standard credential prefixes (`sk-`, `gh[pousr]_`, `AIza`, `AKIA`, `Bearer <token>`)
///   - Structured phone / national ID numeric formats (US SSN `NNN-NN-NNNN`, 18-digit ID, 11-digit mobile)
///   - Luhn-valid credit card numbers
///   - High-entropy opaque secrets ($H(s) > 4.5$ bits/char)
pub fn has_protocol_secret_or_pii(text: &str) -> bool {
    static PROTO_RE: OnceLock<Regex> = OnceLock::new();
    let re = PROTO_RE.get_or_init(|| {
        Regex::new(
            r"(?x)
            (
                # Standard API key / cloud credential prefixes
                \bsk-[A-Za-z0-9_-]{12,}
                | \bgh[pousr]_[A-Za-z0-9]{16,}
                | \bAIza[0-9A-Za-z_-]{20,}
                | \bAKIA[0-9A-Z]{16}\b
                | \bBearer\s+[A-Za-z0-9._-]{16,}
                # JWT header.payload.signature
                | \beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}
                # PEM Private Key header
                | -----\s*BEGIN\s+[A-Z0-9\s-]*PRIVATE\s+KEY\s*-----
                # Email address
                | [A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}
                # IPv4 address (non-version-like: 4 octets bounded by non-digit/dot)
                | (?:^|[^\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?:$|[^\d.])
                # IPv6 address (at least 3 colon-separated hex groups)
                | (?:[0-9a-fA-F]{1,4}:){3,7}[0-9a-fA-F]{1,4}
                # Structured SSN (NNN-NN-NNNN)
                | \b\d{3}-\d{2}-\d{4}\b
                # Structured 18-digit national ID
                | (?:^|[^\d])\d{17}[\dXx](?:$|[^\d])
                # Structured 11-digit mobile (1[3-9]xxxxxxxxx)
                | (?:^|[^\d])1[3-9]\d{9}(?:$|[^\d])
            )
        ",
        )
        .expect("valid protocol regex")
    });

    re.is_match(text) || has_luhn_credit_card(text) || has_high_entropy_secret(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_salient_diff_catches_single_token_micro_perturbation() {
        let mut a: Vec<SparseToken> = (0..40)
            .map(|i| SparseToken {
                id: 1000 + i,
                pos: i,
                weight: 0.40,
            })
            .collect();
        let mut b = a.clone();
        // Flip a single high-salience token inside a 40-token prompt
        a[25] = SparseToken {
            id: 59772,
            pos: 25,
            weight: 0.85,
        };
        b[25] = SparseToken {
            id: 20373,
            pos: 25,
            weight: 0.92,
        };

        let diff = compute_sparse_salient_diff(&a, &b);
        assert!(
            diff.rho_max > 2.0,
            "expected peak diff ratio > 2.0, got {}",
            diff.rho_max
        );
        assert!(
            diff.has_salient_perturbation,
            "single high-salience token flip must strip fast-path"
        );
    }

    #[test]
    fn weighted_kendall_tau_catches_subject_object_inversion() {
        let a = vec![
            SparseToken {
                id: 10,
                pos: 0,
                weight: 0.9,
            },
            SparseToken {
                id: 20,
                pos: 1,
                weight: 0.8,
            },
            SparseToken {
                id: 30,
                pos: 2,
                weight: 0.9,
            },
        ];
        let b_swapped = vec![
            SparseToken {
                id: 30,
                pos: 0,
                weight: 0.9,
            },
            SparseToken {
                id: 20,
                pos: 1,
                weight: 0.8,
            },
            SparseToken {
                id: 10,
                pos: 2,
                weight: 0.9,
            },
        ];
        let b_same = a.clone();

        let inv_same = compute_weighted_kendall_tau_inversion(&a, &b_same, 16);
        let inv_swap = compute_weighted_kendall_tau_inversion(&a, &b_swapped, 16);
        assert!(inv_same < 1e-6);
        assert!(
            inv_swap > 0.95,
            "full inversion must score ~1.0, got {inv_swap}"
        );
    }

    #[test]
    fn diff_window_extractor_preserves_late_micro_edit_inside_long_prompt() {
        let prefix = "pub fn handle_request(ctx: &Context, req: Request) -> Response { ".repeat(10);
        let suffix = " return ok_response(ctx); }".repeat(5);
        let q1 = format!("{prefix}// constraint: 保留旧接口兼容 {suffix}");
        let q2 = format!("{prefix}// constraint: 移除旧接口兼容 {suffix}");
        let (w1, w2) = extract_diff_window_pair(&q1, &q2, 220).expect("long pair must window");
        assert!(w1.contains("保留旧接口兼容"), "w1 lost diff: {w1}");
        assert!(w2.contains("移除旧接口兼容"), "w2 lost diff: {w2}");
        assert!(w1.chars().count() < 400);
        assert!(w2.chars().count() < 400);
    }

    #[test]
    fn luhn_entropy_and_protocol_detectors_are_zero_lexicon_and_accurate() {
        assert!(has_protocol_secret_or_pii("contact alice@example.com now"));
        assert!(has_protocol_secret_or_pii("token sk-proj1234567890abcdef"));
        assert!(has_protocol_secret_or_pii("card 4532-0151-1283-0366"));
        assert!(has_high_entropy_secret("aZ9kL2mP8qR4vW7xY3bN6cT1dF5gH0jK"));
        assert!(!has_protocol_secret_or_pii(
            "Compare Arc<Mutex<T>> vs RwLock in Rust with ERR_CONNECTION_REFUSED"
        ));
    }
}
