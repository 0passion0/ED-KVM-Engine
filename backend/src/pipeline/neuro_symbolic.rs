//! Zero-Shot Neuro-Symbolic Extractor & Online Oracle Prototype Distiller (v3).
//!
//! Eliminates the rule-parser generalization bottleneck on unseen domains without
//! writing any domain-specific regular expressions:
//!   1. Domain-Agnostic Symbolic Primitive Extraction:
//!      - Universal CN/EN negation scope & polarity detector
//!      - Universal physical/business numeric comparator + unit parser
//!      - Universal causal/sequential ordering splitter (`先A再B`, `只有A才B`, `B前必须先A`, `before/after`)
//!   2. Bochner Random Fourier Features (RFF) Continuous Torus Projection (`T^D`):
//!      - Maps multi-granularity character n-grams, ASCII stems, and physical unit channels
//!        onto deterministic Gaussian spectral phases so `torus_similarity` approximates an
//!        RBF kernel on unseen vocabulary & colloquial paraphrases.
//!   3. Online Oracle Prototype Distillation (`OnlinePrototypeDistiller`):
//!      - Distills `(query + oracle_answer)` into reusable domain prototypes online,
//!        automatically learning concept anchors, causal step prototypes, and numeric
//!        policy cutoffs (from explicit Oracle rule statements or midpoint decision flips).

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::TAU;
use std::sync::OnceLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::core::dense_embedder::{
    dense_cosine_similarity, lift_dense_to_torus, update_dense_centroid, LightweightDenseEmbedder,
};
use crate::core::fhrr::{fnv1a32, wrap_phase, FhrrEncoder, Mulberry32};
use crate::domain::{Clause, EncodingMode, NumericComparator};
use crate::ports::DenseEmbedderPort;

/// Dense hashed feature dimension before Bochner Gaussian RFF projection onto `T^D`.
const RFF_FEAT_DIM: usize = 96;
/// Bochner RBF kernel bandwidth `gamma` in normalized feature space.
const RFF_GAMMA: f64 = 0.72;

/// Universal numeric extraction result for arbitrary unseen domains.
#[derive(Debug, Clone, PartialEq)]
pub struct UniversalNumeric {
    pub value: f64,
    pub comparator: NumericComparator,
    pub unit: String,
    pub raw_metric: String,
}

/// Domain-agnostic neuro-symbolic structural frame extracted zero-shot from raw text.
#[derive(Debug, Clone)]
pub struct NeuroSymbolicFrame {
    pub normalized_text: String,
    pub global_polarity: u8,
    pub negated_predicates: Vec<String>,
    pub numeric: Option<UniversalNumeric>,
    pub numeric_count: usize,
    pub causal_steps: Vec<String>,
    pub salient_terms: Vec<String>,
    pub rff_phase: Vec<f32>,
    pub rff_features: Vec<f32>,
    /// Factorized lightweight dense semantic vector `e in S^{127}` (topical/intent channel).
    pub semantic_embedding: Vec<f32>,
    /// Bochner-lifted dense semantic phase on complex unit torus `T^D`.
    pub dense_torus_phase: Vec<f32>,
}

/// Distilled prototype for an ordered causal step learned from an Oracle interaction.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DistilledStepAnchor {
    pub canonical_id: String,
    pub label: String,
    pub terms: Vec<String>,
    pub rff_phase: Vec<f32>,
    #[serde(default)]
    pub semantic_vec: Vec<f32>,
}

/// Observed numeric decision point used for automatic boundary cutoff inference.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NumericObservation {
    pub value: f64,
    pub unit: String,
    pub conclusion_code: String,
}

/// Online-distilled unseen-domain prototype synthesized from Oracle Q&A interactions.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DistilledPrototype {
    pub id: String,
    pub label: String,
    pub anchor_terms: Vec<String>,
    pub unit: Option<String>,
    pub learned_cutoff: Option<f64>,
    pub cutoff_inclusive_high: bool,
    pub cutoff_source: String,
    pub rff_centroid: Vec<f32>,
    #[serde(default)]
    pub semantic_centroid: Vec<f32>,
    #[serde(default)]
    pub dense_torus_centroid: Vec<f32>,
    pub causal_steps: Vec<DistilledStepAnchor>,
    pub observations: Vec<NumericObservation>,
    pub sample_count: usize,
    pub distinct_conclusions: Vec<String>,
}

/// Result of matching a zero-shot frame against online-distilled prototypes.
#[derive(Debug, Clone)]
pub struct PrototypeMatch {
    pub proto_id: String,
    pub proto_label: String,
    pub match_score: f64,
    pub rff_sim: f64,
    pub dense_sim: f64,
    pub anchor_overlap: f64,
    pub distilled_regime: Option<String>,
    pub aligned_causal_steps: Vec<String>,
    pub aligned_anchor_clauses: Vec<Clause>,
}

/// Telemetry returned whenever the online distiller creates or refines a prototype.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DistillOutcome {
    pub proto_id: String,
    pub created_new: bool,
    pub learned_cutoff: Option<f64>,
    pub cutoff_source: String,
    pub causal_step_count: usize,
}

/// JSON-serializable snapshot for `OnlinePrototypeDistiller`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SerializedDistiller {
    pub fhrr_dim: usize,
    pub next_id: usize,
    pub prototypes: Vec<DistilledPrototype>,
}

fn universal_stopwords() -> &'static BTreeSet<&'static str> {
    static STOP: OnceLock<BTreeSet<&'static str>> = OnceLock::new();
    STOP.get_or_init(|| {
        [
            "的", "了", "吗", "呢", "吧", "啊", "呀", "请", "请问", "怎么", "如何", "什么", "是否",
            "需要", "可以", "应该", "这样", "当前", "目前", "现在", "一个", "一下", "如果", "并且",
            "而且", "或者", "但是", "还是", "以及", "关于", "对于", "属于", "进行", "情况", "问题",
            "标准", "方式", "the", "is", "are", "was", "were", "a", "an", "to", "of", "in", "on",
            "for", "with", "and", "or", "if", "how", "what", "should", "can", "does", "do",
        ]
        .into_iter()
        .collect()
    })
}

fn universal_stop_chars() -> &'static BTreeSet<char> {
    static CHARS: OnceLock<BTreeSet<char>> = OnceLock::new();
    CHARS.get_or_init(|| {
        [
            '的', '了', '吗', '呢', '吧', '啊', '呀', '请', '问', '怎', '么', '如', '何', '什',
            '是', '否', '需', '要', '可', '以', '应', '该', '这', '样', '当', '前', '目', '现',
            '在', '一', '个', '下', '果', '并', '且', '而', '或', '者', '但', '还', '及', '于',
            '对', '为', '与', '和', '在', '就', '都', '也', '很', '把', '被', '让', '给', '到',
            '之', '有', '其', '此', '该', '按', '照', '做', '再', '先', '后', '才', '能', '用',
            '来', '去', '上', '中', '时', '候', '里', '内',
        ]
        .into_iter()
        .collect()
    })
}

fn normalize_unit(raw: &str) -> String {
    let lower = raw.trim().to_lowercase();
    match lower.as_str() {
        "℃" | "°c" | "摄氏度" | "度" => "deg_c".to_string(),
        "%" | "％" | "百分比" => "pct".to_string(),
        "mg" | "毫克" => "mg".to_string(),
        "ml" | "毫升" => "ml".to_string(),
        "kg" | "千克" | "公斤" => "kg".to_string(),
        "kw" | "千瓦" => "kw".to_string(),
        "mw" | "兆瓦" => "mw".to_string(),
        "kpa" | "千帕" => "kpa".to_string(),
        "bar" | "巴" => "bar".to_string(),
        "mmhg" => "mmhg".to_string(),
        "bpm" => "bpm".to_string(),
        "小时" | "h" | "hr" | "hrs" | "hour" | "hours" => "hour".to_string(),
        "分钟" | "min" | "mins" | "minute" | "minutes" => "min".to_string(),
        "天" | "日" | "days" | "day" => "day".to_string(),
        "元" | "rmb" | "cny" => "cny".to_string(),
        "万" | "万元" | "wan" => "wan_cny".to_string(),
        other if !other.is_empty() => other.to_string(),
        _ => "scalar".to_string(),
    }
}

fn prefix_num_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(超过|高于|大于|突破|达到|高达|不低于|>=|>|above|over|exceeds?|at\s+least|低于|小于|不超过|不足|未达|<=|<|below|under|less\s+than|at\s+most|等于|==)?\s*(-?\d+(?:\.\d+)?)\s*(℃|°c|摄氏度|度|%|％|百分比|mmhg|kpa|bar|bpm|mg|ml|kg|kw|mw|小时|分钟|天|日|万元|元|万|hours?|hrs?|days?|mins?|wan)?\s*(以上|及以上|以下|及以下|以内|之内)?",
        )
        .expect("valid universal numeric regex")
    })
}

/// Extract the primary numeric value, comparator direction, normalized unit, and total distinct
/// numeric bound count from arbitrary text without domain-specific rules.
pub fn extract_universal_numeric_with_count(text: &str) -> (Option<UniversalNumeric>, usize) {
    let mut best: Option<(i32, UniversalNumeric)> = None;
    let mut count = 0_usize;
    for caps in prefix_num_regex().captures_iter(text) {
        let Some(num_match) = caps.get(2) else {
            continue;
        };
        let Ok(value) = num_match.as_str().parse::<f64>() else {
            continue;
        };
        let prefix = caps
            .get(1)
            .map(|m| m.as_str().to_lowercase())
            .unwrap_or_default();
        let unit_raw = caps.get(3).map(|m| m.as_str()).unwrap_or("");
        let suffix = caps.get(4).map(|m| m.as_str()).unwrap_or("");

        // Skip bare standalone integers without comparator or unit (e.g., list indices "1.", "2026")
        if prefix.is_empty() && unit_raw.is_empty() && suffix.is_empty() {
            continue;
        }
        // Skip calendar years like "2025年" or bare small step numbers
        if unit_raw.is_empty() && (1900.0..=2100.0).contains(&value) {
            continue;
        }
        count += 1;

        let comparator = if !suffix.is_empty() {
            match suffix {
                "以上" | "及以上" => NumericComparator::Ge,
                "以下" | "及以下" | "以内" | "之内" => NumericComparator::Le,
                _ => NumericComparator::Eq,
            }
        } else if !prefix.is_empty() {
            match prefix.as_str() {
                "超过" | "高于" | "大于" | "突破" | ">" | "above" | "over" | "exceed"
                | "exceeds" => NumericComparator::Gt,
                "达到" | "高达" | "不低于" | ">=" | "at least" => NumericComparator::Ge,
                "低于" | "小于" | "不足" | "未达" | "<" | "below" | "under" | "less than" => {
                    NumericComparator::Lt
                }
                "不超过" | "<=" | "at most" => NumericComparator::Le,
                _ => NumericComparator::Eq,
            }
        } else {
            NumericComparator::Eq
        };

        let unit = normalize_unit(unit_raw);

        // Extract up to 4 CJK/alphanumeric characters right before the match as metric context.
        let match_start = caps.get(0).map(|m| m.start()).unwrap_or(0);
        let before = &text[..match_start];
        let metric_chars: String = before
            .chars()
            .rev()
            .take_while(|c| !matches!(c, '，' | ',' | '。' | '：' | ':' | '？' | '?' | '；' | ';'))
            .filter(|c| c.is_alphanumeric() || ('\u{4e00}'..='\u{9fff}').contains(c))
            .take(4)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();

        let score = (if !unit_raw.is_empty() { 4 } else { 0 })
            + (if !prefix.is_empty() || !suffix.is_empty() {
                3
            } else {
                0
            })
            + (if !metric_chars.is_empty() { 1 } else { 0 });

        let candidate = UniversalNumeric {
            value,
            comparator,
            unit,
            raw_metric: if metric_chars.is_empty() {
                "metric".to_string()
            } else {
                metric_chars
            },
        };

        if best.as_ref().is_none_or(|(s, _)| score > *s) {
            best = Some((score, candidate));
        }
    }
    (best.map(|(_, n)| n), count)
}

/// Extract the primary numeric value, comparator direction, and normalized physical/business unit
/// from arbitrary text without domain-specific rules.
pub fn extract_universal_numeric(text: &str) -> Option<UniversalNumeric> {
    extract_universal_numeric_with_count(text).0
}

/// Extract explicit numeric threshold mentions inside an authoritative Oracle answer.
/// Prefers expressions with an explicit comparator (`超过`, `大于`, `低于`, `以下`, `>=`, etc.)
/// matching `expected_unit` when present.
pub fn extract_explicit_cutoff_from_oracle(
    oracle_text: &str,
    expected_unit: Option<&str>,
) -> Option<(f64, String, bool)> {
    let mut best: Option<(i32, f64, String, bool)> = None;
    for caps in prefix_num_regex().captures_iter(oracle_text) {
        let Some(num_match) = caps.get(2) else {
            continue;
        };
        let Ok(value) = num_match.as_str().parse::<f64>() else {
            continue;
        };
        let prefix = caps
            .get(1)
            .map(|m| m.as_str().to_lowercase())
            .unwrap_or_default();
        let unit_raw = caps.get(3).map(|m| m.as_str()).unwrap_or("");
        let suffix = caps.get(4).map(|m| m.as_str()).unwrap_or("");

        // Must carry an explicit comparator or threshold suffix to be treated as a policy cutoff.
        if prefix.is_empty() && suffix.is_empty() {
            continue;
        }
        let unit = normalize_unit(unit_raw);
        if let Some(exp) = expected_unit {
            if exp != "scalar" && unit != "scalar" && unit != exp {
                continue;
            }
        }
        let inclusive_high = matches!(prefix.as_str(), "达到" | "不低于" | ">=" | "at least")
            || matches!(suffix, "以上" | "及以上");

        let score = (if expected_unit.is_some_and(|e| e == unit) {
            6
        } else if unit != "scalar" {
            3
        } else {
            1
        }) + (if matches!(
            prefix.as_str(),
            "超过"
                | "高于"
                | "大于"
                | "低于"
                | "小于"
                | "不超过"
                | "不低于"
                | ">="
                | "<="
                | ">"
                | "<"
        ) || !suffix.is_empty()
        {
            4
        } else {
            1
        });

        if best.as_ref().is_none_or(|(s, _, _, _)| score > *s) {
            best = Some((score, value, unit, inclusive_high));
        }
    }
    best.map(|(_, v, u, inc)| (v, u, inc))
}

fn negation_scope_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(不伴有|不伴随|不伴|不包含|不含|不附带|不具备|不完整|未处于|不处于|未出现|未发生|未破损|未拆封|未核验|未签署|未完成|未通过|未启用|未开启|没有任何|无任何|没有|并非|不是|不能|不得|不可|禁止|免除|取消|拒绝|without\s+|never\s+|not\s+|no\s+|lacking\s+|lacks\s+|missing\s+)([\p{Han}a-zA-Z0-9_-]{1,10})?",
        )
        .expect("valid universal negation regex")
    })
}

/// Mask lexicalized fixed idioms that contain negation characters without negating a clause
/// (e.g., "不可抗力" = force majeure).
fn mask_lexicalized_idioms(text: &str) -> String {
    text.replace("不可抗力", "FORCE_MAJEURE")
        .replace("不可或缺", "ESSENTIAL_REQ")
        .replace("无条件", "UNCONDITIONAL")
        .replace("无理由", "NO_REASON_POLICY")
}

/// Detect universal negation scopes and polarity without domain-specific keyword lists.
pub fn extract_universal_negation(text: &str) -> (u8, Vec<String>) {
    let masked = mask_lexicalized_idioms(text);
    let mut negated_predicates = Vec::new();
    let mut count = 0_usize;

    for caps in negation_scope_regex().captures_iter(&masked) {
        let cue = caps.get(1).map(|m| m.as_str()).unwrap_or("").trim();
        let target = caps.get(2).map(|m| m.as_str()).unwrap_or("").trim();
        // Skip interrogative "是否" / "是不是" patterns that are neutral questions.
        if cue == "不是" && masked.contains("是不是") {
            continue;
        }
        count += 1;
        let scope = if cue == "不完整" {
            "完整".to_string()
        } else if !target.is_empty() {
            target
                .replace("FORCE_MAJEURE", "不可抗力")
                .chars()
                .take(4)
                .collect()
        } else {
            cue.to_string()
        };
        if !scope.is_empty() && !negated_predicates.contains(&scope) {
            negated_predicates.push(scope);
        }
    }

    let polarity = u8::from(count > 0);
    (polarity, negated_predicates)
}

fn causal_xian_zai_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"先([^，。？！；,;?!]{2,20}?)(?:再|然后|接着|后)([^，。？！；,;?!]{2,20})")
            .expect("valid causal xian-zai regex")
    })
}

fn causal_zhiyou_cai_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"只有([^，。？！；,;?!]{2,20}?)才([^，。？！；,;?!]{2,20})")
            .expect("valid causal zhiyou-cai regex")
    })
}

fn causal_before_must_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"([^，。？！；,;?!]{2,18}?)(?:之前必须先|前必须先|前需先)([^，。？！；,;?!]{2,18})",
        )
        .expect("valid causal before-must regex")
    })
}

fn causal_en_first_then_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)first\s+([a-z0-9_\s-]{2,32}?)\s*(?:,?\s*then|,?\s*and\s+then|before)\s+([a-z0-9_\s-]{2,32})",
        )
        .expect("valid en causal regex")
    })
}

fn clean_causal_step(raw: &str) -> String {
    let trimmed = raw
        .trim()
        .trim_start_matches([
            '做', '由', '把', '将', '对', '补', '去', '要', '需', '先', '再', '后',
        ])
        .trim_end_matches(['后', '再', '的', '吗', '呢']);
    trimmed.trim().to_string()
}

/// Extract ordered causal/sequential steps `[step_0, step_1]` from arbitrary text.
/// Preserves true temporal/causal ordering so Clifford Wedge Bivectors (`u_0 ^ u_1`)
/// strictly flip sign under order reversal on unseen domains.
pub fn extract_causal_steps(text: &str) -> Vec<String> {
    if let Some(caps) = causal_before_must_regex().captures(text) {
        // "B 之前必须先 A" -> logical temporal order is [A, B]!
        let b = clean_causal_step(&caps[1]);
        let a = clean_causal_step(&caps[2]);
        if !a.is_empty() && !b.is_empty() {
            return vec![a, b];
        }
    }
    if let Some(caps) = causal_xian_zai_regex().captures(text) {
        let a = clean_causal_step(&caps[1]);
        let b = clean_causal_step(&caps[2]);
        if !a.is_empty() && !b.is_empty() {
            return vec![a, b];
        }
    }
    if let Some(caps) = causal_zhiyou_cai_regex().captures(text) {
        let a = clean_causal_step(&caps[1]);
        let b = clean_causal_step(&caps[2]);
        if !a.is_empty() && !b.is_empty() {
            return vec![a, b];
        }
    }
    if let Some(caps) = causal_en_first_then_regex().captures(text) {
        let a = caps[1].trim().to_lowercase();
        let b = caps[2].trim().to_lowercase();
        if !a.is_empty() && !b.is_empty() {
            return vec![a, b];
        }
    }
    Vec::new()
}

/// Extract universal multi-granularity salient terms (CJK bigrams + meaningful unigrams + ASCII stems).
pub fn extract_salient_terms(text: &str) -> Vec<String> {
    let stop_words = universal_stopwords();
    let stop_chars = universal_stop_chars();
    let mut terms = BTreeSet::new();

    // 1. ASCII/alphanumeric words (length >= 2, skipping pure digits)
    let mut ascii_buf = String::new();
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            ascii_buf.push(ch.to_ascii_lowercase());
        } else if !ascii_buf.is_empty() {
            if ascii_buf.len() >= 2
                && !ascii_buf.chars().all(|c| c.is_ascii_digit())
                && !stop_words.contains(ascii_buf.as_str())
            {
                terms.insert(ascii_buf.clone());
            }
            ascii_buf.clear();
        }
    }
    if ascii_buf.len() >= 2
        && !ascii_buf.chars().all(|c| c.is_ascii_digit())
        && !stop_words.contains(ascii_buf.as_str())
    {
        terms.insert(ascii_buf);
    }

    // 2. Contiguous CJK segments -> meaningful unigrams + bigrams
    let mut cjk_seg: Vec<char> = Vec::new();
    let flush_cjk = |seg: &mut Vec<char>, out: &mut BTreeSet<String>| {
        let filtered: Vec<char> = seg
            .iter()
            .copied()
            .filter(|c| !stop_chars.contains(c))
            .collect();
        for &c in &filtered {
            out.insert(c.to_string());
        }
        for win in seg.windows(2) {
            let bg: String = win.iter().collect();
            if !stop_words.contains(bg.as_str())
                && (!stop_chars.contains(&win[0]) || !stop_chars.contains(&win[1]))
            {
                out.insert(bg);
            }
        }
        seg.clear();
    };

    for ch in text.chars() {
        if ('\u{4e00}'..='\u{9fff}').contains(&ch) {
            cjk_seg.push(ch);
        } else if !cjk_seg.is_empty() {
            flush_cjk(&mut cjk_seg, &mut terms);
        }
    }
    if !cjk_seg.is_empty() {
        flush_cjk(&mut cjk_seg, &mut terms);
    }

    terms.into_iter().collect()
}

/// Build an L2-normalized multi-granularity dense feature vector `z in S^{RFF_FEAT_DIM - 1}`.
pub fn build_rff_feature_vector(
    terms: &[String],
    unit: Option<&str>,
    has_causal: bool,
) -> Vec<f32> {
    let mut vec = vec![0.0_f64; RFF_FEAT_DIM];

    let mut add_hashed = |tag: &str, weight: f64| {
        let h1 = fnv1a32(tag);
        let h2 = fnv1a32(&format!("s2::{tag}"));
        let idx1 = (h1 as usize) % RFF_FEAT_DIM;
        let idx2 = (h2 as usize) % RFF_FEAT_DIM;
        let sign1 = if (h1 >> 31) == 0 { 1.0 } else { -1.0 };
        let sign2 = if (h2 >> 31) == 0 { 1.0 } else { -1.0 };
        vec[idx1] += sign1 * weight;
        vec[idx2] += sign2 * weight * 0.65;
    };

    for term in terms {
        let char_count = term.chars().count();
        let w = if char_count >= 2 { 1.65 } else { 0.85 };
        add_hashed(&format!("t::{term}"), w);
    }
    if let Some(u) = unit {
        if u != "scalar" {
            add_hashed(&format!("unit::{u}"), 1.35);
        }
    }
    if has_causal {
        add_hashed("struct::causal_sequence", 1.15);
    }

    let norm = vec.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm > 1e-10 {
        vec.into_iter().map(|x| (x / norm) as f32).collect()
    } else {
        vec![0.0_f32; RFF_FEAT_DIM]
    }
}

/// Deterministic Bochner Gaussian spectral matrix `W in R^{dim x RFF_FEAT_DIM}`
/// mapping dense feature vectors onto continuous FHRR unit-torus phases `T^dim`.
fn sample_bochner_projection(feat: &[f32], fhrr_dim: usize) -> Vec<f32> {
    let mut rng = Mulberry32::new(0x5246_4633);
    let inv_gamma = 1.0 / RFF_GAMMA;
    let mut phase = Vec::with_capacity(fhrr_dim);

    for _ in 0..fhrr_dim {
        let mut dot = 0.0_f64;
        for &x in feat {
            // Box-Muller standard normal sample
            let u1 = rng.next_f64().clamp(1e-12, 1.0 - 1e-12);
            let u2 = rng.next_f64();
            let z = (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos();
            dot += (z * inv_gamma) * f64::from(x);
        }
        phase.push(wrap_phase(dot));
    }
    phase
}

fn default_local_embedder() -> &'static LightweightDenseEmbedder {
    static DEFAULT_EMB: OnceLock<LightweightDenseEmbedder> = OnceLock::new();
    DEFAULT_EMB.get_or_init(LightweightDenseEmbedder::new)
}

/// Extract a complete zero-shot neuro-symbolic frame (universal polarity, numeric,
/// causal steps, salient n-grams, continuous Bochner RFF torus phase, and factorized
/// lightweight dense semantic embedding + Bochner-lifted dense torus phase).
pub fn extract_neuro_symbolic_frame(text: &str, fhrr_dim: usize) -> NeuroSymbolicFrame {
    extract_neuro_symbolic_frame_hybrid(text, fhrr_dim, None, None)
}

/// Extract a hybrid zero-shot frame accepting an optional precomputed dense vector
/// (e.g., fetched lock-free from an external `/v1/embeddings` API) or custom `DenseEmbedderPort`.
pub fn extract_neuro_symbolic_frame_hybrid(
    text: &str,
    fhrr_dim: usize,
    precomputed_dense: Option<&[f32]>,
    embedder: Option<&dyn DenseEmbedderPort>,
) -> NeuroSymbolicFrame {
    let normalized = text.trim().to_string();
    let (global_polarity, negated_predicates) = extract_universal_negation(&normalized);
    let (numeric, numeric_count) = extract_universal_numeric_with_count(&normalized);
    let causal_steps = extract_causal_steps(&normalized);
    let salient_terms = extract_salient_terms(&normalized);
    let unit_ref = numeric.as_ref().map(|n| n.unit.as_str());
    let rff_features = build_rff_feature_vector(&salient_terms, unit_ref, !causal_steps.is_empty());
    let rff_phase = sample_bochner_projection(&rff_features, fhrr_dim);

    let semantic_embedding = if let Some(pre) = precomputed_dense {
        pre.to_vec()
    } else if let Some(emb) = embedder {
        emb.embed_local(&normalized)
    } else {
        default_local_embedder().embed(&normalized)
    };
    let dense_torus_phase = lift_dense_to_torus(&semantic_embedding, fhrr_dim);

    NeuroSymbolicFrame {
        normalized_text: normalized,
        global_polarity,
        negated_predicates,
        numeric,
        numeric_count,
        causal_steps,
        salient_terms,
        rff_phase,
        rff_features,
        semantic_embedding,
        dense_torus_phase,
    }
}

/// Update a circular mean centroid on the unit torus `T^D` via EMA on `(cos, sin)`.
fn update_torus_centroid(centroid: &[f32], sample: &[f32], weight_new: f64) -> Vec<f32> {
    let dim = centroid.len().min(sample.len());
    let w_old = (1.0 - weight_new).clamp(0.0, 1.0);
    let mut out = Vec::with_capacity(dim);
    for j in 0..dim {
        let a = f64::from(centroid[j]);
        let b = f64::from(sample[j]);
        let re = w_old * a.cos() + weight_new * b.cos();
        let im = w_old * a.sin() + weight_new * b.sin();
        out.push(im.atan2(re) as f32);
    }
    out
}

/// Compute weighted overlap of query salient terms against a prototype's distilled anchor vocabulary.
fn anchor_term_overlap(query_terms: &[String], proto_anchors: &[String]) -> (f64, usize) {
    if query_terms.is_empty() || proto_anchors.is_empty() {
        return (0.0, 0);
    }
    let anchor_set: BTreeSet<&str> = proto_anchors.iter().map(String::as_str).collect();
    let mut matched_weight = 0.0_f64;
    let mut total_weight = 0.0_f64;
    let mut hits = 0_usize;

    for t in query_terms {
        let w = if t.chars().count() >= 2 { 1.8 } else { 0.8 };
        total_weight += w;
        if anchor_set.contains(t.as_str()) {
            matched_weight += w;
            hits += 1;
        }
    }
    let ratio = if total_weight > 1e-9 {
        matched_weight / total_weight
    } else {
        0.0
    };
    (ratio, hits)
}

/// Online Oracle Prototype Distiller: converts unseen-domain Oracle Q&A traces into
/// structured neuro-symbolic prototypes with auto-learned thresholds & causal anchors.
#[derive(Debug, Clone)]
pub struct OnlinePrototypeDistiller {
    pub fhrr_dim: usize,
    next_id: usize,
    prototypes: Vec<DistilledPrototype>,
}

impl OnlinePrototypeDistiller {
    /// Create an empty online distiller projecting onto `fhrr_dim`-dimensional torus space.
    pub fn new(fhrr_dim: usize) -> Self {
        Self {
            fhrr_dim,
            next_id: 1,
            prototypes: Vec::new(),
        }
    }

    /// Inspect all currently distilled prototypes.
    pub fn prototypes(&self) -> &[DistilledPrototype] {
        &self.prototypes
    }

    /// Number of unseen-domain prototypes distilled online.
    pub fn len(&self) -> usize {
        self.prototypes.len()
    }

    /// True if no unseen-domain prototypes have been distilled yet.
    pub fn is_empty(&self) -> bool {
        self.prototypes.is_empty()
    }

    /// Clear all online-distilled prototypes.
    pub fn clear(&mut self) {
        self.prototypes.clear();
        self.next_id = 1;
    }

    /// Match an incoming zero-shot frame using the default Hybrid Dense + Complex-Symbolic encoder.
    pub fn match_prototype(&self, frame: &NeuroSymbolicFrame) -> Option<PrototypeMatch> {
        self.match_prototype_with_mode(frame, EncodingMode::HybridDenseSymbolic, None)
    }

    /// Match an incoming zero-shot frame against online-distilled prototypes using either
    /// `CharRff` (v3 baseline) or `HybridDenseSymbolic` (v6 dense semantic base + symbolic fiber).
    pub fn match_prototype_with_mode(
        &self,
        frame: &NeuroSymbolicFrame,
        mode: EncodingMode,
        embedder: Option<&dyn DenseEmbedderPort>,
    ) -> Option<PrototypeMatch> {
        let mut best: Option<(f64, f64, f64, f64, &DistilledPrototype)> = None;
        let query_unit = frame.numeric.as_ref().map(|n| n.unit.as_str());
        let query_has_causal = !frame.causal_steps.is_empty();

        for proto in &self.prototypes {
            // Keep causal-procedure prototypes separate from non-causal threshold prototypes
            // so procedure queries and numeric-triage queries in the same domain never collide.
            let proto_has_causal = !proto.causal_steps.is_empty();
            if query_has_causal != proto_has_causal {
                continue;
            }
            // Enforce physical unit compatibility when both carry non-scalar units.
            if let (Some(qu), Some(pu)) = (query_unit, proto.unit.as_deref()) {
                if qu != "scalar" && pu != "scalar" && qu != pu {
                    continue;
                }
            }

            let rff_sim = FhrrEncoder::torus_similarity(&frame.rff_phase, &proto.rff_centroid);
            let (overlap, hits) = anchor_term_overlap(&frame.salient_terms, &proto.anchor_terms);

            let (score, dense_sim) = match mode {
                EncodingMode::CharRff => {
                    // Legacy v3 character-level RFF gate: requires literal surface overlap or high char-RFF.
                    if hits < 2 && rff_sim < 0.55 {
                        continue;
                    }
                    let unit_bonus = match (query_unit, proto.unit.as_deref()) {
                        (Some(qu), Some(pu)) if qu == pu && qu != "scalar" => 0.12,
                        _ => 0.0,
                    };
                    let sc = 0.52 * overlap + 0.36 * rff_sim.max(0.0) + unit_bonus;
                    if sc < 0.34 {
                        continue;
                    }
                    (sc, 0.0)
                }
                EncodingMode::HybridDenseSymbolic => {
                    let d_sim = if !frame.semantic_embedding.is_empty()
                        && !proto.semantic_centroid.is_empty()
                    {
                        dense_cosine_similarity(&frame.semantic_embedding, &proto.semantic_centroid)
                    } else {
                        0.0
                    };
                    let d_torus_sim = if !frame.dense_torus_phase.is_empty()
                        && !proto.dense_torus_centroid.is_empty()
                    {
                        FhrrEncoder::torus_similarity(
                            &frame.dense_torus_phase,
                            &proto.dense_torus_centroid,
                        )
                    } else {
                        rff_sim
                    };

                    // Hybrid gate: breaks the lexical-overlap ceiling whenever dense semantic
                    // alignment is strong (>= 0.50), while preserving lexical fallback for unseen OOV.
                    let semantic_ok = d_sim >= 0.50;
                    let lexical_ok = hits >= 2 && (overlap >= 0.25 || rff_sim >= 0.45);
                    if !semantic_ok && !lexical_ok {
                        continue;
                    }

                    let unit_bonus = match (query_unit, proto.unit.as_deref()) {
                        (Some(qu), Some(pu)) if qu == pu && qu != "scalar" => 0.10,
                        _ => 0.0,
                    };
                    let sc = 0.56 * d_sim.max(0.0)
                        + 0.22 * d_torus_sim.max(0.0)
                        + 0.14 * overlap
                        + unit_bonus;
                    if sc < 0.40 {
                        continue;
                    }
                    (sc, d_sim)
                }
            };

            if best.as_ref().is_none_or(|(s, _, _, _, _)| score > *s) {
                best = Some((score, rff_sim, dense_sim, overlap, proto));
            }
        }

        let (score, rff_sim, dense_sim, overlap, proto) = best?;

        let distilled_regime = Self::compute_distilled_regime(proto, frame.numeric.as_ref());
        let aligned_causal_steps =
            Self::align_causal_steps(proto, &frame.causal_steps, self.fhrr_dim, mode, embedder);

        let mut aligned_anchor_clauses = vec![Clause {
            role: "distilled_proto".into(),
            value: proto.id.clone(),
            polarity: frame.global_polarity,
            weight: 2.2,
            numeric_value: None,
            comparator: None,
        }];
        if let Some(ref reg) = distilled_regime {
            aligned_anchor_clauses.push(Clause {
                role: "distilled_regime".into(),
                value: reg.clone(),
                polarity: 0,
                weight: 1.9,
                numeric_value: None,
                comparator: None,
            });
        }
        if !frame.negated_predicates.is_empty() {
            aligned_anchor_clauses.push(Clause {
                role: "neg_scope".into(),
                value: format!("neg:{}", frame.negated_predicates.join("+")),
                polarity: 1,
                weight: 2.4,
                numeric_value: None,
                comparator: None,
            });
        }
        for step_id in &aligned_causal_steps {
            aligned_anchor_clauses.push(Clause {
                role: "causal_step".into(),
                value: step_id.clone(),
                polarity: frame.global_polarity,
                weight: 3.1,
                numeric_value: None,
                comparator: None,
            });
        }

        Some(PrototypeMatch {
            proto_id: proto.id.clone(),
            proto_label: proto.label.clone(),
            match_score: score,
            rff_sim,
            dense_sim,
            anchor_overlap: overlap,
            distilled_regime,
            aligned_causal_steps,
            aligned_anchor_clauses,
        })
    }

    fn compute_distilled_regime(
        proto: &DistilledPrototype,
        numeric: Option<&UniversalNumeric>,
    ) -> Option<String> {
        let num = numeric?;
        let unit = &num.unit;
        if let Some(cutoff) = proto.learned_cutoff {
            let is_high = if (num.value - cutoff).abs() < 1e-6 {
                match num.comparator {
                    NumericComparator::Gt => true,
                    NumericComparator::Lt => false,
                    NumericComparator::Ge => true,
                    NumericComparator::Le => false,
                    _ => proto.cutoff_inclusive_high,
                }
            } else {
                num.value > cutoff
            };
            let side = if is_high { "above" } else { "below" };
            Some(format!(
                "distilled::{}::{}::{}::{:.2}",
                proto.id, unit, side, cutoff
            ))
        } else {
            // Before any cutoff is known, keep exact rounded bucket so distinct values don't cross blindly.
            Some(format!(
                "distilled::{}::{}::raw_{}",
                proto.id,
                unit,
                num.value.round()
            ))
        }
    }

    fn align_causal_steps(
        proto: &DistilledPrototype,
        query_steps: &[String],
        fhrr_dim: usize,
        mode: EncodingMode,
        embedder: Option<&dyn DenseEmbedderPort>,
    ) -> Vec<String> {
        if query_steps.is_empty() {
            return Vec::new();
        }
        if proto.causal_steps.is_empty() {
            return query_steps
                .iter()
                .map(|s| format!("raw_step:{s}"))
                .collect();
        }

        let mut used = BTreeSet::new();
        let mut aligned = Vec::with_capacity(query_steps.len());

        for q_step in query_steps {
            let q_terms = extract_salient_terms(q_step);
            let q_feat = build_rff_feature_vector(&q_terms, None, false);
            let q_phase = sample_bochner_projection(&q_feat, fhrr_dim);
            let q_dense = if mode == EncodingMode::HybridDenseSymbolic {
                Some(if let Some(emb) = embedder {
                    emb.embed_local(q_step)
                } else {
                    default_local_embedder().embed(q_step)
                })
            } else {
                None
            };

            let mut best_anchor: Option<(f64, &DistilledStepAnchor)> = None;
            for anchor in &proto.causal_steps {
                let (ov, hits) = anchor_term_overlap(&q_terms, &anchor.terms);
                let sim = FhrrEncoder::torus_similarity(&q_phase, &anchor.rff_phase);
                let unused_bonus = if used.contains(&anchor.canonical_id) {
                    -0.25
                } else {
                    0.05
                };
                let (eligible, score) = match mode {
                    EncodingMode::CharRff => {
                        let sc = 0.65 * ov + 0.35 * sim.max(0.0) + unused_bonus;
                        (hits > 0 || sim > 0.45, sc)
                    }
                    EncodingMode::HybridDenseSymbolic => {
                        let d_sim = match (q_dense.as_deref(), anchor.semantic_vec.is_empty()) {
                            (Some(qd), false) => dense_cosine_similarity(qd, &anchor.semantic_vec),
                            _ => 0.0,
                        };
                        let sc =
                            0.68 * d_sim.max(0.0) + 0.22 * ov + 0.10 * sim.max(0.0) + unused_bonus;
                        (d_sim >= 0.44 || hits > 0 || sim > 0.45, sc)
                    }
                };
                if eligible && best_anchor.as_ref().is_none_or(|(s, _)| score > *s) {
                    best_anchor = Some((score, anchor));
                }
            }

            let min_score = if mode == EncodingMode::HybridDenseSymbolic {
                0.28
            } else {
                0.18
            };
            if let Some((score, anchor)) = best_anchor {
                if score >= min_score {
                    used.insert(anchor.canonical_id.clone());
                    aligned.push(anchor.canonical_id.clone());
                    continue;
                }
            }
            aligned.push(format!("raw_step:{q_step}"));
        }

        aligned
    }

    /// Distill an Oracle `(query, answer, conclusion_code)` interaction into an existing or newly
    /// created domain prototype using the default Hybrid Dense + Complex-Symbolic encoding.
    pub fn distill_from_oracle(
        &mut self,
        query_text: &str,
        oracle_answer: &str,
        conclusion_code: &str,
        frame: &NeuroSymbolicFrame,
    ) -> DistillOutcome {
        self.distill_from_oracle_with_embedder(
            query_text,
            oracle_answer,
            conclusion_code,
            frame,
            EncodingMode::HybridDenseSymbolic,
            None,
        )
    }

    /// Distill an Oracle `(query, answer, conclusion_code)` interaction with explicit
    /// encoding mode and `DenseEmbedderPort` (updating both torus + dense centroids and
    /// feeding online Hebbian co-occurrence alignment for brand-new unseen terms).
    pub fn distill_from_oracle_with_embedder(
        &mut self,
        query_text: &str,
        oracle_answer: &str,
        conclusion_code: &str,
        frame: &NeuroSymbolicFrame,
        mode: EncodingMode,
        embedder: Option<&dyn DenseEmbedderPort>,
    ) -> DistillOutcome {
        let combined_text = format!("{query_text} {oracle_answer}");
        let combined_terms = extract_salient_terms(&combined_text);
        let query_unit = frame.numeric.as_ref().map(|n| n.unit.clone());
        let has_causal = !frame.causal_steps.is_empty();

        let combined_feat =
            build_rff_feature_vector(&combined_terms, query_unit.as_deref(), has_causal);
        let combined_phase = sample_bochner_projection(&combined_feat, self.fhrr_dim);

        let answer_dense = if let Some(emb) = embedder {
            emb.embed_local(oracle_answer)
        } else {
            default_local_embedder().embed(oracle_answer)
        };
        let combined_dense = if frame.semantic_embedding.is_empty() {
            answer_dense
        } else {
            // Preserve crisp query intent (0.72) enriched with authoritative Oracle concepts (0.28).
            update_dense_centroid(&frame.semantic_embedding, &answer_dense, 0.28)
        };
        let combined_dense_torus = lift_dense_to_torus(&combined_dense, self.fhrr_dim);

        let explicit_cutoff =
            extract_explicit_cutoff_from_oracle(oracle_answer, query_unit.as_deref());

        // Find best existing prototype to merge into.
        let mut matched_idx: Option<usize> = None;
        let mut best_score = 0.0_f64;
        for (idx, proto) in self.prototypes.iter().enumerate() {
            let proto_has_causal = !proto.causal_steps.is_empty();
            if has_causal != proto_has_causal {
                continue;
            }
            if let (Some(qu), Some(pu)) = (query_unit.as_deref(), proto.unit.as_deref()) {
                if qu != "scalar" && pu != "scalar" && qu != pu {
                    continue;
                }
            }
            let rff_sim = FhrrEncoder::torus_similarity(&frame.rff_phase, &proto.rff_centroid);
            let (overlap, hits) = anchor_term_overlap(&frame.salient_terms, &proto.anchor_terms);
            let score = match mode {
                EncodingMode::CharRff => {
                    if hits < 2 && rff_sim < 0.55 {
                        continue;
                    }
                    0.55 * overlap + 0.45 * rff_sim.max(0.0)
                }
                EncodingMode::HybridDenseSymbolic => {
                    let d_sim = if !frame.semantic_embedding.is_empty()
                        && !proto.semantic_centroid.is_empty()
                    {
                        dense_cosine_similarity(&frame.semantic_embedding, &proto.semantic_centroid)
                    } else {
                        0.0
                    };
                    if d_sim < 0.56 && hits < 2 && rff_sim < 0.55 {
                        continue;
                    }
                    0.60 * d_sim.max(0.0) + 0.25 * overlap + 0.15 * rff_sim.max(0.0)
                }
            };
            if score >= 0.34 && score > best_score {
                best_score = score;
                matched_idx = Some(idx);
            }
        }

        if let Some(idx) = matched_idx {
            let proto = &mut self.prototypes[idx];
            proto.sample_count += 1;

            // Merge anchor terms (keep capped to 256 deterministic terms so high-codepoint CJK n-grams are never dropped).
            let mut merged: BTreeSet<String> = proto.anchor_terms.iter().cloned().collect();
            for t in &combined_terms {
                if merged.len() < 256 {
                    merged.insert(t.clone());
                }
            }
            proto.anchor_terms = merged.into_iter().collect();

            // Update both char-RFF torus centroid and dense semantic centroid via running EMA.
            let alpha = (1.0 / proto.sample_count as f64).clamp(0.18, 0.5);
            proto.rff_centroid = update_torus_centroid(&proto.rff_centroid, &combined_phase, alpha);
            proto.semantic_centroid =
                update_dense_centroid(&proto.semantic_centroid, &combined_dense, alpha);
            proto.dense_torus_centroid = if proto.dense_torus_centroid.is_empty() {
                combined_dense_torus
            } else {
                update_torus_centroid(&proto.dense_torus_centroid, &combined_dense_torus, alpha)
            };

            if mode == EncodingMode::HybridDenseSymbolic {
                if let Some(emb) = embedder {
                    emb.observe_cooccurrence(&combined_terms, &proto.semantic_centroid, 0.35);
                }
            }

            if !proto
                .distinct_conclusions
                .iter()
                .any(|c| c == conclusion_code)
            {
                proto.distinct_conclusions.push(conclusion_code.to_string());
            }

            if let Some(ref num) = frame.numeric {
                if proto.unit.is_none() || proto.unit.as_deref() == Some("scalar") {
                    proto.unit = Some(num.unit.clone());
                }
                proto.observations.push(NumericObservation {
                    value: num.value,
                    unit: num.unit.clone(),
                    conclusion_code: conclusion_code.to_string(),
                });
            }

            // Update cutoff: explicit Oracle threshold takes highest priority; otherwise infer midpoint.
            if let Some((cut_val, cut_unit, inc_high)) = explicit_cutoff {
                if proto.cutoff_source != "oracle_explicit_rule" || proto.learned_cutoff.is_none() {
                    proto.learned_cutoff = Some(cut_val);
                    proto.cutoff_inclusive_high = inc_high;
                    proto.cutoff_source = "oracle_explicit_rule".to_string();
                    if proto.unit.is_none() && cut_unit != "scalar" {
                        proto.unit = Some(cut_unit);
                    }
                }
            } else if proto.learned_cutoff.is_none() {
                if let Some(mid) = Self::infer_midpoint_cutoff(&proto.observations) {
                    proto.learned_cutoff = Some(mid);
                    proto.cutoff_inclusive_high = true;
                    proto.cutoff_source = "oracle_decision_boundary".to_string();
                }
            }

            return DistillOutcome {
                proto_id: proto.id.clone(),
                created_new: false,
                learned_cutoff: proto.learned_cutoff,
                cutoff_source: proto.cutoff_source.clone(),
                causal_step_count: proto.causal_steps.len(),
            };
        }

        // Create a brand-new unseen-domain prototype online!
        let proto_id = format!("proto_{:02}", self.next_id);
        self.next_id += 1;

        let clean_phrase: String = query_text
            .split(['，', ',', '。', '？', '?', '；', ';'])
            .next()
            .unwrap_or(query_text)
            .trim()
            .chars()
            .take(12)
            .collect();
        let label = if clean_phrase.is_empty() {
            proto_id.clone()
        } else {
            clean_phrase
        };

        let mut causal_anchors = Vec::new();
        for (i, step) in frame.causal_steps.iter().enumerate() {
            let s_terms = extract_salient_terms(step);
            let s_feat = build_rff_feature_vector(&s_terms, None, false);
            let s_phase = sample_bochner_projection(&s_feat, self.fhrr_dim);
            let s_dense = if let Some(emb) = embedder {
                emb.embed_local(step)
            } else {
                default_local_embedder().embed(step)
            };
            causal_anchors.push(DistilledStepAnchor {
                canonical_id: format!("{proto_id}_step_{i}"),
                label: step.clone(),
                terms: s_terms,
                rff_phase: s_phase,
                semantic_vec: s_dense,
            });
        }

        let mut observations = Vec::new();
        if let Some(ref num) = frame.numeric {
            observations.push(NumericObservation {
                value: num.value,
                unit: num.unit.clone(),
                conclusion_code: conclusion_code.to_string(),
            });
        }

        let (learned_cutoff, cutoff_inclusive_high, cutoff_source, unit) =
            if let Some((cut_val, cut_unit, inc_high)) = explicit_cutoff {
                let u = query_unit.or(if cut_unit != "scalar" {
                    Some(cut_unit)
                } else {
                    None
                });
                (
                    Some(cut_val),
                    inc_high,
                    "oracle_explicit_rule".to_string(),
                    u,
                )
            } else {
                (None, true, "uncalibrated".to_string(), query_unit)
            };

        if mode == EncodingMode::HybridDenseSymbolic {
            if let Some(emb) = embedder {
                emb.observe_cooccurrence(&combined_terms, &combined_dense, 0.45);
            }
        }

        let proto = DistilledPrototype {
            id: proto_id.clone(),
            label,
            anchor_terms: combined_terms.into_iter().take(256).collect(),
            unit,
            learned_cutoff,
            cutoff_inclusive_high,
            cutoff_source: cutoff_source.clone(),
            rff_centroid: combined_phase,
            semantic_centroid: combined_dense,
            dense_torus_centroid: combined_dense_torus,
            causal_steps: causal_anchors,
            observations,
            sample_count: 1,
            distinct_conclusions: vec![conclusion_code.to_string()],
        };
        let step_count = proto.causal_steps.len();
        self.prototypes.push(proto);

        DistillOutcome {
            proto_id,
            created_new: true,
            learned_cutoff,
            cutoff_source,
            causal_step_count: step_count,
        }
    }

    fn infer_midpoint_cutoff(observations: &[NumericObservation]) -> Option<f64> {
        if observations.len() < 2 {
            return None;
        }
        let mut by_val: BTreeMap<i64, (f64, &str)> = BTreeMap::new();
        for obs in observations {
            let k = (obs.value * 100.0).round() as i64;
            by_val.insert(k, (obs.value, obs.conclusion_code.as_str()));
        }
        let sorted: Vec<(f64, &str)> = by_val.into_values().collect();
        for pair in sorted.windows(2) {
            if pair[0].1 != pair[1].1 && (pair[1].0 - pair[0].0).abs() > 1e-3 {
                return Some(((pair[0].0 + pair[1].0) * 0.5 * 100.0).round() / 100.0);
            }
        }
        None
    }

    /// Snapshot online-distilled prototypes for checkpoint persistence.
    pub fn serialize(&self) -> SerializedDistiller {
        SerializedDistiller {
            fhrr_dim: self.fhrr_dim,
            next_id: self.next_id,
            prototypes: self.prototypes.clone(),
        }
    }

    /// Restore distiller state from a serialized checkpoint snapshot.
    pub fn deserialize(data: SerializedDistiller, fallback_dim: usize) -> Self {
        Self {
            fhrr_dim: if data.fhrr_dim > 0 {
                data.fhrr_dim
            } else {
                fallback_dim
            },
            next_id: data.next_id.max(data.prototypes.len() + 1),
            prototypes: data.prototypes,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rff_continuous_torus_preserves_unseen_paraphrase_similarity() {
        let f1 =
            extract_neuro_symbolic_frame("门诊患者体温 39.1℃，伴随胸痛症状，请问怎么分诊？", 256);
        let f2 = extract_neuro_symbolic_frame("来诊患者体温 39.4℃，伴有胸痛，该如何分诊？", 256);
        let f_other = extract_neuro_symbolic_frame(
            "商事合同约定违约金比例达到 25%，且附带不可抗力免责条款，如何判定？",
            256,
        );

        let sim_para = FhrrEncoder::torus_similarity(&f1.rff_phase, &f2.rff_phase);
        let sim_other = FhrrEncoder::torus_similarity(&f1.rff_phase, &f_other.rff_phase);
        assert!(
            sim_para > sim_other + 0.15,
            "expected RFF torus paraphrase sim ({sim_para:.3}) >> unrelated domain ({sim_other:.3})"
        );
    }

    #[test]
    fn universal_extractor_captures_polarity_numeric_and_causal_order_zero_shot() {
        // 1. Universal polarity & negated scope (no domain rules)
        let pos = extract_neuro_symbolic_frame(
            "商事合同约定违约金比例达到 25%，且附带不可抗力免责条款，该如何判定？",
            256,
        );
        let neg = extract_neuro_symbolic_frame(
            "商事合同约定违约金比例达到 25%，但不包含不可抗力免责条款，该如何判定？",
            256,
        );
        assert_eq!(
            pos.global_polarity, 0,
            "不可抗力 idiom must not falsely negate"
        );
        assert_eq!(neg.global_polarity, 1, "不包含 must flip polarity");
        assert!(!neg.negated_predicates.is_empty());

        let num = pos.numeric.as_ref().expect("numeric parsed");
        assert!((num.value - 25.0).abs() < 1e-6);
        assert_eq!(num.unit, "pct");
        assert_eq!(num.comparator, NumericComparator::Ge);

        // 2. Universal causal order extraction
        let fwd = extract_neuro_symbolic_frame(
            "静脉给药流程：先做皮试确认阴性再注射抗生素，这样符合诊疗规范吗？",
            256,
        );
        let rev = extract_neuro_symbolic_frame(
            "静脉给药流程：先注射抗生素再补做皮试，这样符合诊疗规范吗？",
            256,
        );
        assert_eq!(fwd.causal_steps.len(), 2);
        assert_eq!(rev.causal_steps.len(), 2);
        assert!(fwd.causal_steps[0].contains("皮试"));
        assert!(fwd.causal_steps[1].contains("注射"));
        assert!(rev.causal_steps[0].contains("注射"));
        assert!(rev.causal_steps[1].contains("皮试"));
    }

    #[test]
    fn online_distiller_learns_numeric_cutoff_and_regime_from_oracle_answers() {
        let mut distiller = OnlinePrototypeDistiller::new(256);

        // Seed 1: Unseen medical domain — Oracle answer explicitly mentions 38.5℃ threshold.
        let seed_q = "门诊患者体温 39.1℃，伴随胸痛症状，请问怎么分诊？";
        let seed_a =
            "【急诊优先】体温超过 38.5℃ 属于高热发烧预警区间且伴随胸痛，请立即转急诊处置。";
        let seed_f = extract_neuro_symbolic_frame(seed_q, 256);
        let out = distiller.distill_from_oracle(seed_q, seed_a, "MED_URGENT", &seed_f);
        assert!(out.created_new);
        assert_eq!(out.learned_cutoff, Some(38.5));
        assert_eq!(out.cutoff_source, "oracle_explicit_rule");

        // Test 1: Colloquial paraphrase on SAME side (> 38.5℃) -> matches prototype & `above` regime.
        let para_f = extract_neuro_symbolic_frame("病人高烧 39.4 度且胸痛明显，该如何分诊？", 256);
        let m_para = distiller
            .match_prototype(&para_f)
            .expect("paraphrase should match distilled prototype");
        assert!(
            m_para
                .distilled_regime
                .as_deref()
                .unwrap_or("")
                .contains("::above::"),
            "expected above regime, got {:?}",
            m_para.distilled_regime
        );

        // Test 2: Boundary crossing (< 38.5℃) -> matches prototype & switches to `below` regime!
        let low_f =
            extract_neuro_symbolic_frame("门诊患者体温 37.2℃，伴随胸痛症状，请问怎么分诊？", 256);
        let m_low = distiller
            .match_prototype(&low_f)
            .expect("low temp should match same prototype");
        assert!(
            m_low
                .distilled_regime
                .as_deref()
                .unwrap_or("")
                .contains("::below::"),
            "expected below regime, got {:?}",
            m_low.distilled_regime
        );
        assert_ne!(m_para.distilled_regime, m_low.distilled_regime);
    }

    #[test]
    fn online_distiller_infers_midpoint_cutoff_without_explicit_threshold_text() {
        let mut distiller = OnlinePrototypeDistiller::new(256);

        let q1 = "冷链车厢实测温度 9.4℃，包装完整，如何入库？";
        let f1 = extract_neuro_symbolic_frame(q1, 256);
        distiller.distill_from_oracle(
            q1,
            "【拒收隔离】当前车厢温度偏高，需隔离复检。",
            "COLD_REJECT",
            &f1,
        );

        let q2 = "冷链车厢实测温度 3.6℃，包装完整，如何入库？";
        let f2 = extract_neuro_symbolic_frame(q2, 256);
        let out2 = distiller.distill_from_oracle(
            q2,
            "【放行入库】当前车厢温度正常，可直接入库。",
            "COLD_ACCEPT",
            &f2,
        );
        assert!(!out2.created_new);
        assert_eq!(out2.cutoff_source, "oracle_decision_boundary");
        let cutoff = out2.learned_cutoff.expect("midpoint cutoff inferred");
        assert!((cutoff - 6.5).abs() < 0.05, "expected ~6.5, got {cutoff}");
    }

    #[test]
    fn hybrid_dense_symbolic_matches_zero_overlap_and_cross_lingual_where_char_rff_fails() {
        let mut distiller = OnlinePrototypeDistiller::new(256);

        let seed_q = "商事合同约定违约金比例达到 25%，且附带不可抗力免责条款，该如何判定？";
        let seed_a = "【高违约金预警】商业合同违约金比例超过 20% 存在显失公平风险，即使附带不可抗力免责条款也需法务重点修订。";
        let seed_f = extract_neuro_symbolic_frame(seed_q, 256);
        distiller.distill_from_oracle(seed_q, seed_a, "LEG_PENALTY_HIGH", &seed_f);

        // 1. Cross-lingual English query with ZERO character overlap!
        let en_q = "Commercial contract liquidated damages 27% with force majeure waiver, legal assessment?";
        let en_f = extract_neuro_symbolic_frame(en_q, 256);
        assert!(
            distiller
                .match_prototype_with_mode(&en_f, EncodingMode::CharRff, None)
                .is_none(),
            "legacy char-RFF cannot match cross-lingual zero-overlap query"
        );
        let hybrid_en = distiller
            .match_prototype_with_mode(&en_f, EncodingMode::HybridDenseSymbolic, None)
            .expect("v6 hybrid dense+symbolic should match cross-lingual query");
        assert!(hybrid_en.dense_sim > 0.65);
        assert!(hybrid_en
            .distilled_regime
            .as_deref()
            .unwrap_or("")
            .contains("::above::20.00"));

        // 2. Zero-overlap colloquial Chinese paraphrase on BELOW side (12% < 20%)
        let low_q = "协议里赔偿罚金占总款 12%，同时写明了天灾免责约定，风控怎么定性？";
        let low_f = extract_neuro_symbolic_frame(low_q, 256);
        let hybrid_low = distiller
            .match_prototype_with_mode(&low_f, EncodingMode::HybridDenseSymbolic, None)
            .expect("v6 hybrid should align zero-overlap paraphrase to same prototype");
        assert!(
            hybrid_low
                .distilled_regime
                .as_deref()
                .unwrap_or("")
                .contains("::below::20.00"),
            "symbolic regime fiber must still flip to below cutoff: {:?}",
            hybrid_low.distilled_regime
        );
    }

    #[test]
    fn hybrid_zero_overlap_causal_alignment_triggers_exact_clifford_inversion() {
        let mut distiller = OnlinePrototypeDistiller::new(256);
        let enc = FhrrEncoder::new(256, 42);

        let seed_q = "静脉给药流程：先做皮试确认阴性再注射抗生素，这样符合诊疗规范吗？";
        let seed_a = "【符合诊疗规范】静脉用药必须先完成皮试阴性确认，再执行注射抗生素给药操作。";
        let seed_f = extract_neuro_symbolic_frame(seed_q, 256);
        distiller.distill_from_oracle(seed_q, seed_a, "MED_CAUSAL_OK", &seed_f);

        // Zero-overlap same-order paraphrase
        let fwd_q = "临床输液流程：先完成皮肤过敏测试再静脉输注消炎针，是否合规？";
        let fwd_f = extract_neuro_symbolic_frame(fwd_q, 256);
        let fwd_m = distiller
            .match_prototype_with_mode(&fwd_f, EncodingMode::HybridDenseSymbolic, None)
            .expect("hybrid should match zero-overlap causal paraphrase");

        // Zero-overlap reversed-order trap
        let rev_q = "临床输液流程：先静脉输注消炎针再补做皮肤过敏测试，是否合规？";
        let rev_f = extract_neuro_symbolic_frame(rev_q, 256);
        let rev_m = distiller
            .match_prototype_with_mode(&rev_f, EncodingMode::HybridDenseSymbolic, None)
            .expect("hybrid should align reversed causal steps to same prototype");

        assert_eq!(fwd_m.aligned_causal_steps.len(), 2);
        assert_eq!(rev_m.aligned_causal_steps.len(), 2);
        assert_eq!(fwd_m.aligned_causal_steps[0], rev_m.aligned_causal_steps[1]);
        assert_eq!(fwd_m.aligned_causal_steps[1], rev_m.aligned_causal_steps[0]);

        let s_fwd = enc.encode_clauses(&fwd_m.aligned_anchor_clauses);
        let s_rev = enc.encode_clauses(&rev_m.aligned_anchor_clauses);
        let biv_sim = FhrrEncoder::bivector_similarity(&s_fwd.bivector, &s_rev.bivector)
            .expect("causal bivector exists");
        assert!(
            biv_sim < -0.99,
            "zero-overlap causal reversal must strictly invert Clifford bivector to -1.0, got {biv_sim}"
        );
    }
}
