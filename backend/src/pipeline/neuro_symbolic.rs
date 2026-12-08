//! Zero-Lexicon Neuro-Symbolic Extractor & Online Oracle Prototype Distiller (Phase 6).
//!
//! Contains ZERO hardcoded natural-language word lists (no stopwords, no language-specific
//! comparator words, no negation word lists, no causal connector words).
//! Operates strictly on language-agnostic Unicode math symbols, character n-grams,
//! Bochner Random Fourier Features (RFF), and dense embeddings.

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

/// Universal numeric extraction result derived solely from Unicode math symbols & digits.
#[derive(Debug, Clone, PartialEq)]
pub struct UniversalNumeric {
    pub value: f64,
    pub comparator: NumericComparator,
    pub unit: String,
    pub raw_metric: String,
}

/// Zero-lexicon structural frame extracted from raw text.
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
    pub semantic_embedding: Vec<f32>,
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

/// Online-distilled prototype synthesized from Oracle Q&A interactions.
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

/// Result of matching a frame against online-distilled prototypes.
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

fn pure_math_num_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(<=|>=|!=|==|<|>)?\s*(-?\d+(?:\.\d+)?)\s*(%|％|℃|°[CF]|ms|kW|MW|kPa|mg|ml|kg)?",
        )
        .expect("valid pure math regex")
    })
}

fn normalize_math_unit(raw: &str) -> String {
    match raw.trim() {
        "%" | "％" => "pct".to_string(),
        "℃" | "°C" | "°c" => "deg_c".to_string(),
        "°F" | "°f" => "deg_f".to_string(),
        "" => "scalar".to_string(),
        other => other.to_lowercase(),
    }
}

/// Extract numeric values & pure math comparators (`<`, `<=`, `>`, `>=`, `==`) with zero lexicons.
pub fn extract_universal_numeric_with_count(text: &str) -> (Option<UniversalNumeric>, usize) {
    let mut best: Option<(i32, UniversalNumeric)> = None;
    let mut count = 0_usize;
    for caps in pure_math_num_regex().captures_iter(text) {
        let Some(num_match) = caps.get(2) else {
            continue;
        };
        let Ok(value) = num_match.as_str().parse::<f64>() else {
            continue;
        };
        let op = caps.get(1).map(|m| m.as_str()).unwrap_or("");
        let unit_raw = caps.get(3).map(|m| m.as_str()).unwrap_or("");
        if op.is_empty() && unit_raw.is_empty() && (1900.0..=2100.0).contains(&value) {
            continue;
        }
        count += 1;

        let comparator = match op {
            ">" => NumericComparator::Gt,
            ">=" => NumericComparator::Ge,
            "<" => NumericComparator::Lt,
            "<=" => NumericComparator::Le,
            _ => NumericComparator::Eq,
        };
        let unit = normalize_math_unit(unit_raw);
        let score =
            (if !unit_raw.is_empty() { 4 } else { 0 }) + (if !op.is_empty() { 3 } else { 0 }) + 1;
        let candidate = UniversalNumeric {
            value,
            comparator,
            unit,
            raw_metric: "metric".to_string(),
        };
        if best.as_ref().is_none_or(|(s, _)| score > *s) {
            best = Some((score, candidate));
        }
    }
    (best.map(|(_, n)| n), count)
}

/// Extract the primary numeric value from text using pure math syntax.
pub fn extract_universal_numeric(text: &str) -> Option<UniversalNumeric> {
    extract_universal_numeric_with_count(text).0
}

/// Extract explicit math-comparator threshold mentions (`>= 38.5`, `> 20%`, etc.) from an Oracle answer.
pub fn extract_explicit_cutoff_from_oracle(
    oracle_text: &str,
    expected_unit: Option<&str>,
) -> Option<(f64, String, bool)> {
    let mut best: Option<(i32, f64, String, bool)> = None;
    for caps in pure_math_num_regex().captures_iter(oracle_text) {
        let op = caps.get(1).map(|m| m.as_str()).unwrap_or("");
        if op.is_empty() {
            continue;
        }
        let Some(num_match) = caps.get(2) else {
            continue;
        };
        let Ok(value) = num_match.as_str().parse::<f64>() else {
            continue;
        };
        let unit_raw = caps.get(3).map(|m| m.as_str()).unwrap_or("");
        let unit = normalize_math_unit(unit_raw);
        if let Some(exp) = expected_unit {
            if exp != "scalar" && unit != "scalar" && unit != exp {
                continue;
            }
        }
        let inclusive_high = op == ">=";
        let score = if expected_unit.is_some_and(|e| e == unit) {
            6
        } else if unit != "scalar" {
            3
        } else {
            1
        };
        if best.as_ref().is_none_or(|(s, _, _, _)| score > *s) {
            best = Some((score, value, unit, inclusive_high));
        }
    }
    best.map(|(_, v, u, inc)| (v, u, inc))
}

/// Extract language-agnostic character n-grams & ASCII tokens (zero stopwords).
pub fn extract_salient_terms(text: &str) -> Vec<String> {
    let mut terms = BTreeSet::new();
    let mut ascii_buf = String::new();
    let mut non_ascii: Vec<char> = Vec::new();

    let flush_ascii = |buf: &mut String, out: &mut BTreeSet<String>| {
        if buf.len() >= 2 && !buf.chars().all(|c| c.is_ascii_digit()) {
            out.insert(buf.clone());
        }
        buf.clear();
    };

    let flush_non_ascii = |seg: &mut Vec<char>, out: &mut BTreeSet<String>| {
        for &c in seg.iter() {
            out.insert(c.to_string());
        }
        for win in seg.windows(2) {
            out.insert(win.iter().collect());
        }
        seg.clear();
    };

    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            if !non_ascii.is_empty() {
                flush_non_ascii(&mut non_ascii, &mut terms);
            }
            ascii_buf.push(ch.to_ascii_lowercase());
        } else if ch.is_alphabetic() {
            if !ascii_buf.is_empty() {
                flush_ascii(&mut ascii_buf, &mut terms);
            }
            non_ascii.push(ch);
        } else {
            if !ascii_buf.is_empty() {
                flush_ascii(&mut ascii_buf, &mut terms);
            }
            if !non_ascii.is_empty() {
                flush_non_ascii(&mut non_ascii, &mut terms);
            }
        }
    }
    if !ascii_buf.is_empty() {
        flush_ascii(&mut ascii_buf, &mut terms);
    }
    if !non_ascii.is_empty() {
        flush_non_ascii(&mut non_ascii, &mut terms);
    }

    terms.into_iter().collect()
}

/// Build an L2-normalized dense feature vector `z in S^{RFF_FEAT_DIM - 1}`.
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

fn sample_bochner_projection(feat: &[f32], fhrr_dim: usize) -> Vec<f32> {
    let mut rng = Mulberry32::new(0x5246_4633);
    let inv_gamma = 1.0 / RFF_GAMMA;
    let mut phase = Vec::with_capacity(fhrr_dim);

    for _ in 0..fhrr_dim {
        let mut dot = 0.0_f64;
        for &x in feat {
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

/// Extract a zero-lexicon neuro-symbolic frame.
pub fn extract_neuro_symbolic_frame(text: &str, fhrr_dim: usize) -> NeuroSymbolicFrame {
    extract_neuro_symbolic_frame_hybrid(text, fhrr_dim, None, None)
}

/// Extract a hybrid zero-lexicon frame accepting optional precomputed dense vectors.
pub fn extract_neuro_symbolic_frame_hybrid(
    text: &str,
    fhrr_dim: usize,
    precomputed_dense: Option<&[f32]>,
    embedder: Option<&dyn DenseEmbedderPort>,
) -> NeuroSymbolicFrame {
    let normalized = text.trim().to_string();
    let (numeric, numeric_count) = extract_universal_numeric_with_count(&normalized);
    let salient_terms = extract_salient_terms(&normalized);
    let unit_ref = numeric.as_ref().map(|n| n.unit.as_str());
    let rff_features = build_rff_feature_vector(&salient_terms, unit_ref, false);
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
        global_polarity: 0,
        negated_predicates: Vec::new(),
        numeric,
        numeric_count,
        causal_steps: Vec::new(),
        salient_terms,
        rff_phase,
        rff_features,
        semantic_embedding,
        dense_torus_phase,
    }
}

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

/// Online Oracle Prototype Distiller (zero-lexicon).
#[derive(Debug, Clone)]
pub struct OnlinePrototypeDistiller {
    pub fhrr_dim: usize,
    next_id: usize,
    prototypes: Vec<DistilledPrototype>,
}

impl OnlinePrototypeDistiller {
    pub fn new(fhrr_dim: usize) -> Self {
        Self {
            fhrr_dim,
            next_id: 1,
            prototypes: Vec::new(),
        }
    }

    pub fn prototypes(&self) -> &[DistilledPrototype] {
        &self.prototypes
    }

    pub fn len(&self) -> usize {
        self.prototypes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.prototypes.is_empty()
    }

    pub fn clear(&mut self) {
        self.prototypes.clear();
        self.next_id = 1;
    }

    pub fn match_prototype(&self, frame: &NeuroSymbolicFrame) -> Option<PrototypeMatch> {
        self.match_prototype_with_mode(frame, EncodingMode::HybridDenseSymbolic, None)
    }

    pub fn match_prototype_with_mode(
        &self,
        frame: &NeuroSymbolicFrame,
        mode: EncodingMode,
        _embedder: Option<&dyn DenseEmbedderPort>,
    ) -> Option<PrototypeMatch> {
        let mut best: Option<(f64, f64, f64, f64, &DistilledPrototype)> = None;
        let query_unit = frame.numeric.as_ref().map(|n| n.unit.as_str());

        for proto in &self.prototypes {
            if let (Some(qu), Some(pu)) = (query_unit, proto.unit.as_deref()) {
                if qu != "scalar" && pu != "scalar" && qu != pu {
                    continue;
                }
            }
            let rff_sim = FhrrEncoder::torus_similarity(&frame.rff_phase, &proto.rff_centroid);
            let (overlap, hits) = anchor_term_overlap(&frame.salient_terms, &proto.anchor_terms);

            let (score, dense_sim) = match mode {
                EncodingMode::CharRff => {
                    if hits < 2 && rff_sim < 0.55 {
                        continue;
                    }
                    let sc = 0.52 * overlap + 0.36 * rff_sim.max(0.0);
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
                    let semantic_ok = d_sim >= 0.50;
                    let lexical_ok = hits >= 2 && (overlap >= 0.25 || rff_sim >= 0.45);
                    if !semantic_ok && !lexical_ok {
                        continue;
                    }
                    let sc = 0.56 * d_sim.max(0.0) + 0.22 * d_torus_sim.max(0.0) + 0.14 * overlap;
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

        Some(PrototypeMatch {
            proto_id: proto.id.clone(),
            proto_label: proto.label.clone(),
            match_score: score,
            rff_sim,
            dense_sim,
            anchor_overlap: overlap,
            distilled_regime,
            aligned_causal_steps: Vec::new(),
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
                    NumericComparator::Gt | NumericComparator::Ge => true,
                    NumericComparator::Lt | NumericComparator::Le => false,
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
            Some(format!(
                "distilled::{}::{}::raw_{}",
                proto.id,
                unit,
                num.value.round()
            ))
        }
    }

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

        let combined_feat = build_rff_feature_vector(&combined_terms, query_unit.as_deref(), false);
        let combined_phase = sample_bochner_projection(&combined_feat, self.fhrr_dim);

        let answer_dense = if let Some(emb) = embedder {
            emb.embed_local(oracle_answer)
        } else {
            default_local_embedder().embed(oracle_answer)
        };
        let combined_dense = if frame.semantic_embedding.is_empty() {
            answer_dense
        } else {
            update_dense_centroid(&frame.semantic_embedding, &answer_dense, 0.28)
        };
        let combined_dense_torus = lift_dense_to_torus(&combined_dense, self.fhrr_dim);
        let explicit_cutoff =
            extract_explicit_cutoff_from_oracle(oracle_answer, query_unit.as_deref());

        let mut matched_idx: Option<usize> = None;
        let mut best_score = 0.0_f64;
        for (idx, proto) in self.prototypes.iter().enumerate() {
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

            let mut merged: BTreeSet<String> = proto.anchor_terms.iter().cloned().collect();
            for t in &combined_terms {
                if merged.len() < 256 {
                    merged.insert(t.clone());
                }
            }
            proto.anchor_terms = merged.into_iter().collect();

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
            causal_steps: Vec::new(),
            observations,
            sample_count: 1,
            distinct_conclusions: vec![conclusion_code.to_string()],
        };
        self.prototypes.push(proto);

        DistillOutcome {
            proto_id,
            created_new: true,
            learned_cutoff,
            cutoff_source,
            causal_step_count: 0,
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

    pub fn serialize(&self) -> SerializedDistiller {
        SerializedDistiller {
            fhrr_dim: self.fhrr_dim,
            next_id: self.next_id,
            prototypes: self.prototypes.clone(),
        }
    }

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
        let f1 = extract_neuro_symbolic_frame(
            "Kubernetes pod CrashLoopBackOff exit code 137 OOMKilled",
            256,
        );
        let f2 = extract_neuro_symbolic_frame(
            "Kubernetes pod CrashLoopBackOff exit code 137 memory limit",
            256,
        );
        let f_other = extract_neuro_symbolic_frame(
            "PostgreSQL vacuum analyze btree index bloat query planner",
            256,
        );

        let sim_para = FhrrEncoder::torus_similarity(&f1.rff_phase, &f2.rff_phase);
        let sim_other = FhrrEncoder::torus_similarity(&f1.rff_phase, &f_other.rff_phase);
        assert!(
            sim_para > sim_other + 0.10,
            "expected RFF torus paraphrase sim ({sim_para:.3}) >> unrelated domain ({sim_other:.3})"
        );
    }

    #[test]
    fn online_distiller_infers_midpoint_cutoff_purely_from_math() {
        let mut distiller = OnlinePrototypeDistiller::new(256);

        let q1 = "cold chain sensor temp 9.4℃ intake check";
        let f1 = extract_neuro_symbolic_frame(q1, 256);
        distiller.distill_from_oracle(q1, "reject_high_temp", "COLD_REJECT", &f1);

        let q2 = "cold chain sensor temp 3.6℃ intake check";
        let f2 = extract_neuro_symbolic_frame(q2, 256);
        let out2 = distiller.distill_from_oracle(q2, "accept_normal_temp", "COLD_ACCEPT", &f2);
        assert!(!out2.created_new);
        assert_eq!(out2.cutoff_source, "oracle_decision_boundary");
        let cutoff = out2.learned_cutoff.expect("midpoint cutoff inferred");
        assert!((cutoff - 6.5).abs() < 0.05, "expected ~6.5, got {cutoff}");
    }
}
