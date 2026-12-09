//! Phase 6 Zero-Lexicon Structural Causal Semantic DAG Decomposer & VoI Delta Router (`dag.rs`).
//!
//! Strictly obeys the Zero Natural-Language Lexicon Iron Law:
//!   - Splitting relies EXCLUSIVELY on universal structural punctuation & numbering syntax:
//!     `1.`, `2.`, `(1)`, `（1）`, `[1]`, `①..⑩`, `\n`, `?`, `？`, `;`, `；`
//!   - Strips an optional leading `<header>:` / `<header>：` immediately preceding a numbered list
//!     purely via structural colon/newline geometry (zero phrase lists!).
//!   - Dependency edges:
//!     1. Explicit structural reference markers (`#1`, `#2`, `[1]`) -> `CorefPremise`
//!     2. Runtime Geometric Coreference Detection (`refine_edges_geometrically`) using standalone
//!        `bge-m3` sparse salience density + context-concatenated embedding cosine shift
//!        (zero pronoun or connective word lists!).
//!   - Economic VoI Delta Router (`VoIDeltaRouter`): decides `AllCached`, `DeltaPartialHit`,
//!     or `FullBypassWithAtomization` purely from token economics.

use std::collections::BTreeSet;
use std::sync::OnceLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::adapters::estimate_tokens;
use crate::adapters::storage::cosine_sim_f32;
use crate::pipeline::subword_math::SparseToken;

/// Structural edge type between sub-question nodes in a compound prompt DAG.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DependencyEdgeKind {
    Independent,
    /// Sub-question `to` depends on cached/computed output of `from` (detected structurally or geometrically).
    CorefPremise,
    /// Cross-clause synthesis dependency.
    Synthesis,
}

/// Directed dependency edge `from -> to`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CausalDagEdge {
    pub from: usize,
    pub to: usize,
    pub kind: DependencyEdgeKind,
}

/// Atomic sub-question node extracted from a compound prompt.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CausalDagNode {
    pub id: usize,
    pub raw_text: String,
    pub normalized_query: String,
    pub estimated_prompt_tokens: usize,
    pub estimated_output_tokens: usize,
    pub has_coref_premise: bool,
}

/// Complete Causal Semantic DAG for a user prompt.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CausalQueryDag {
    pub original_query: String,
    pub style_directive: Option<String>,
    pub is_compound: bool,
    pub nodes: Vec<CausalDagNode>,
    pub edges: Vec<CausalDagEdge>,
    pub coherence_energy: f64,
}

impl CausalQueryDag {
    pub fn premise_predecessors(&self, node_id: usize) -> Vec<usize> {
        self.edges
            .iter()
            .filter(|e| e.to == node_id && matches!(e.kind, DependencyEdgeKind::CorefPremise))
            .map(|e| e.from)
            .collect()
    }

    /// Group nodes into topological execution wavefronts (Kahn layering).
    pub fn topological_wavefronts(&self) -> Vec<Vec<usize>> {
        let n = self.nodes.len();
        if n == 0 {
            return Vec::new();
        }
        let mut in_deg = vec![0usize; n];
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for e in &self.edges {
            if e.from < n && e.to < n && e.from != e.to {
                adj[e.from].push(e.to);
                in_deg[e.to] += 1;
            }
        }
        let mut visited = vec![false; n];
        let mut waves = Vec::new();
        let mut remaining = n;
        while remaining > 0 {
            let mut wave = Vec::new();
            for i in 0..n {
                if !visited[i] && in_deg[i] == 0 {
                    wave.push(i);
                }
            }
            if wave.is_empty() {
                for (i, v) in visited.iter().enumerate() {
                    if !*v {
                        wave.push(i);
                    }
                }
            }
            for &u in &wave {
                visited[u] = true;
                remaining = remaining.saturating_sub(1);
                for &v in &adj[u] {
                    in_deg[v] = in_deg[v].saturating_sub(1);
                }
            }
            waves.push(wave);
        }
        waves
    }

    /// Add a `CorefPremise` edge `from -> to` if not already present.
    pub fn add_coref_edge(&mut self, from: usize, to: usize) {
        if from >= to || to >= self.nodes.len() {
            return;
        }
        let exists = self.edges.iter().any(|e| {
            e.from == from && e.to == to && matches!(e.kind, DependencyEdgeKind::CorefPremise)
        });
        if !exists {
            self.edges.push(CausalDagEdge {
                from,
                to,
                kind: DependencyEdgeKind::CorefPremise,
            });
            self.nodes[to].has_coref_premise = true;
            self.coherence_energy = (self.coherence_energy + 0.15).min(1.0);
        }
    }

    /// Pure-geometry Phase 6 Coreference Detection (zero pronoun word lists!).
    ///
    /// A subsequent node `i > 0` is geometrically flagged as `CorefPremise(i - 1 -> i)` when:
    ///   - Its standalone embedding `e(q_i)` shifts substantially (`1 - cos(e(q_i), e(q_{i-1} + " " + q_i)) >= 0.24`)
    ///     when concatenated with its predecessor `q_{i-1}`, AND
    ///   - `q_i` has low standalone salient token mass (short/underspecified clause with
    ///     `<= 6` salient sparse tokens or `<= 30` chars) relative to `q_{i-1}` (ratio `< 0.72`).
    pub fn refine_edges_geometrically(
        &mut self,
        node_embeddings: &[Vec<f32>],
        context_concat_embeddings: &[Option<Vec<f32>>],
        node_sparse_tokens: &[Vec<SparseToken>],
    ) {
        if self.nodes.len() < 2 {
            return;
        }
        for i in 1..self.nodes.len() {
            if self.nodes[i].has_coref_premise {
                continue;
            }
            let Some(emb_i) = node_embeddings.get(i) else {
                continue;
            };
            let Some(Some(emb_ctx)) = context_concat_embeddings.get(i) else {
                continue;
            };
            let cos_shift = 1.0 - cosine_sim_f32(emb_i, emb_ctx);

            let mass_i: f64 = node_sparse_tokens
                .get(i)
                .map(|v| v.iter().map(|t| t.weight as f64).sum())
                .unwrap_or(0.0);
            let mass_prev: f64 = node_sparse_tokens
                .get(i - 1)
                .map(|v| v.iter().map(|t| t.weight as f64).sum())
                .unwrap_or(1.0)
                .max(1e-6);
            let count_i = node_sparse_tokens.get(i).map(|v| v.len()).unwrap_or(0);
            let len_i = self.nodes[i].normalized_query.chars().count();

            let is_underspecified = (count_i <= 6 || len_i <= 30) && (mass_i / mass_prev) < 0.72;
            if is_underspecified && cos_shift >= 0.24 {
                self.add_coref_edge(i - 1, i);
            }
        }
    }
}

/// Economic parameters for the VoI Delta Router.
#[derive(Debug, Clone, Copy)]
pub struct VoIConfig {
    /// Relative price ratio of Output Tokens vs Input Tokens (`C_out / C_in`, typically 3.0-5.0).
    pub output_to_input_cost_ratio: f64,
    /// Fixed prompt framing overhead for delta prompt construction (in input tokens).
    pub delta_framing_tokens: f64,
    /// Maximum coherence energy tolerated before falling back to full synthesis.
    pub max_coherence_energy: f64,
    /// Minimum net equivalent-input-token savings required to prefer Path B over Path C.
    pub min_net_gain_tokens: f64,
}

impl Default for VoIConfig {
    fn default() -> Self {
        Self {
            output_to_input_cost_ratio: 4.0,
            delta_framing_tokens: 18.0,
            max_coherence_energy: 0.75,
            min_net_gain_tokens: 16.0,
        }
    }
}

/// Economic routing decision for a compound DAG query.
#[derive(Debug, Clone, PartialEq)]
pub enum VoIDecision {
    /// 100% of nodes hit cache -> Path A: zero upstream tokens!
    AllCached {
        hit_nodes: Vec<usize>,
        net_gain_tokens: f64,
    },
    /// Subset of nodes hit cache and delta prompt yields positive net token savings -> Path B.
    DeltaPartialHit {
        hit_nodes: Vec<usize>,
        miss_nodes: Vec<usize>,
        net_gain_tokens: f64,
        coherence_energy: f64,
    },
    /// Too few hits or anchor overhead destroys ROI -> Path C: full upstream + background atomization.
    FullBypassWithAtomization {
        reason: String,
        net_gain_tokens: f64,
        coherence_energy: f64,
    },
}

/// Economic Value-of-Information (VoI) router for partial DAG cache hits.
pub struct VoIDeltaRouter;

impl VoIDeltaRouter {
    pub fn evaluate(dag: &CausalQueryDag, hit_mask: &[bool], cfg: VoIConfig) -> VoIDecision {
        if !dag.is_compound || dag.nodes.len() < 2 {
            return VoIDecision::FullBypassWithAtomization {
                reason: "single_node_query".to_string(),
                net_gain_tokens: 0.0,
                coherence_energy: dag.coherence_energy,
            };
        }

        let mut hit_nodes = Vec::new();
        let mut miss_nodes = Vec::new();
        for node in &dag.nodes {
            if hit_mask.get(node.id).copied().unwrap_or(false) {
                hit_nodes.push(node.id);
            } else {
                miss_nodes.push(node.id);
            }
        }

        if hit_nodes.is_empty() {
            return VoIDecision::FullBypassWithAtomization {
                reason: "zero_cached_nodes".to_string(),
                net_gain_tokens: 0.0,
                coherence_energy: dag.coherence_energy,
            };
        }

        let saved_in: f64 = hit_nodes
            .iter()
            .filter_map(|&id| dag.nodes.get(id))
            .map(|n| n.estimated_prompt_tokens as f64)
            .sum();
        let saved_out: f64 = hit_nodes
            .iter()
            .filter_map(|&id| dag.nodes.get(id))
            .map(|n| n.estimated_output_tokens as f64)
            .sum();

        if miss_nodes.is_empty() {
            let gain = saved_in + cfg.output_to_input_cost_ratio * saved_out;
            return VoIDecision::AllCached {
                hit_nodes,
                net_gain_tokens: gain,
            };
        }

        if dag.coherence_energy > cfg.max_coherence_energy {
            return VoIDecision::FullBypassWithAtomization {
                reason: "coherence_energy_too_high".to_string(),
                net_gain_tokens: 0.0,
                coherence_energy: dag.coherence_energy,
            };
        }

        // Anchor injection overhead only for `CorefPremise` predecessors that were hit.
        let mut anchor_overhead = 0.0_f64;
        let mut counted_anchors = BTreeSet::new();
        for &m in &miss_nodes {
            for pred in dag.premise_predecessors(m) {
                if hit_mask.get(pred).copied().unwrap_or(false) && counted_anchors.insert(pred) {
                    let est = dag
                        .nodes
                        .get(pred)
                        .map(|n| n.estimated_output_tokens as f64)
                        .unwrap_or(48.0);
                    anchor_overhead += est + 16.0;
                }
            }
        }

        let net_gain = saved_in + cfg.output_to_input_cost_ratio * saved_out
            - cfg.delta_framing_tokens
            - anchor_overhead;
        if net_gain >= cfg.min_net_gain_tokens {
            VoIDecision::DeltaPartialHit {
                hit_nodes,
                miss_nodes,
                net_gain_tokens: net_gain,
                coherence_energy: dag.coherence_energy,
            }
        } else {
            VoIDecision::FullBypassWithAtomization {
                reason: "voi_net_gain_below_threshold".to_string(),
                net_gain_tokens: net_gain,
                coherence_energy: dag.coherence_energy,
            }
        }
    }
}

/// Pure structural numbered-list item splitter (`1.`, `(1)`, `（1）`, `[1]`, `①..⑩`).
fn numbered_list_marker_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?x)
            (?:^|[\n\r]|[\s。；;？?!！:：])
            (
                (?:[1-9]\d?[\.、\)）]\s*)
                | (?:\([1-9]\d?\)\s*)
                | (?:（[1-9]\d?）\s*)
                | (?:\[[1-9]\d?\]\s*)
                | (?:[①②③④⑤⑥⑦⑧⑨⑩]\s*)
            )
        ",
        )
        .expect("valid numbered list regex")
    })
}

/// Pure structural leading marker stripper for an individual segment.
fn leading_marker_strip_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"^(?:\s*(?:[1-9]\d?[\.、\)）]|\([1-9]\d?\)|（[1-9]\d?）|\[[1-9]\d?\]|[①②③④⑤⑥⑦⑧⑨⑩]|[-*•])\s*)+",
        )
        .expect("valid leading marker strip regex")
    })
}

/// Pure structural explicit numeric anchor reference (`#1`, `#2`, `[1]`).
fn explicit_ref_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?:#([1-9]\d?)|\[([1-9]\d?)\])").expect("valid ref regex"))
}

/// Pure structural leading list-marker stripper (zero natural-language phrase lists).
pub fn strip_structural_prefix(text: &str) -> String {
    leading_marker_strip_regex()
        .replace(text.trim(), "")
        .trim()
        .to_string()
}

/// Zero-lexicon structural DAG decomposer using ONLY universal punctuation & list numbering.
pub struct CausalDagDecomposer;

impl CausalDagDecomposer {
    pub fn decompose(raw_query: &str) -> CausalQueryDag {
        let trimmed = raw_query.trim();
        let segments = Self::split_structural_segments(trimmed);

        let mut nodes = Vec::with_capacity(segments.len());
        let mut edges = Vec::new();

        for (idx, seg) in segments.into_iter().enumerate() {
            let norm = seg.split_whitespace().collect::<Vec<_>>().join(" ");
            let est_prompt = estimate_tokens(&norm).max(4);
            let est_output = (est_prompt * 3).clamp(48, 280);
            nodes.push(CausalDagNode {
                id: idx,
                raw_text: seg,
                normalized_query: norm,
                estimated_prompt_tokens: est_prompt,
                estimated_output_tokens: est_output,
                has_coref_premise: false,
            });
        }

        // Wire explicit structural anchor references (`#1`, `#2`, `[1]`) purely syntactically.
        for (i, node) in nodes.iter_mut().enumerate().skip(1) {
            let mut refs = BTreeSet::new();
            for cap in explicit_ref_regex().captures_iter(&node.normalized_query) {
                let num_str = cap.get(1).or_else(|| cap.get(2)).map(|m| m.as_str());
                if let Some(ns) = num_str {
                    if let Ok(one_based) = ns.parse::<usize>() {
                        if one_based >= 1 && one_based <= i {
                            refs.insert(one_based - 1);
                        }
                    }
                }
            }
            for from in refs {
                edges.push(CausalDagEdge {
                    from,
                    to: i,
                    kind: DependencyEdgeKind::CorefPremise,
                });
                node.has_coref_premise = true;
            }
        }

        let coherence_energy = if edges.is_empty() {
            0.0
        } else {
            (edges.len() as f64 * 0.15).min(1.0)
        };
        let is_compound = nodes.len() >= 2;

        CausalQueryDag {
            original_query: trimmed.to_string(),
            style_directive: None,
            is_compound,
            nodes,
            edges,
            coherence_energy,
        }
    }

    fn split_structural_segments(text: &str) -> Vec<String> {
        if text.is_empty() {
            return vec![String::new()];
        }
        // Never shatter code blocks or JSON payloads into DAG nodes.
        if text.contains("```") || (text.starts_with('{') && text.ends_with('}')) {
            return vec![text.to_string()];
        }

        // Strategy 1: Numbered list markers (`1.`, `(1)`, `（1）`, `[1]`, `①..⑩`).
        // Defensive guard: DAG decomposition must NEVER operate on a `[ctx] ... | ` history prefix.
        let text = if let Some(rest) = text.strip_prefix("[ctx] ") {
            rest.split_once(" | ")
                .map(|(_, tail)| tail.trim())
                .unwrap_or(text)
        } else {
            text
        };

        let marker_starts: Vec<usize> = numbered_list_marker_regex()
            .captures_iter(text)
            .filter_map(|cap| cap.get(1).map(|m| m.start()))
            .collect();
        if marker_starts.len() >= 2 && marker_starts.len() <= 8 {
            let mut out = Vec::new();
            let preamble = text[..marker_starts[0]].trim();
            // Drop any leading `<header>:` / `<header>：` structurally; only keep an independent `?` question.
            if !preamble.is_empty()
                && !preamble.ends_with(':')
                && !preamble.ends_with('：')
                && (preamble.ends_with('?') || preamble.ends_with('？'))
                && preamble.chars().count() >= 6
            {
                out.push(preamble.to_string());
            }

            for (i, &start) in marker_starts.iter().enumerate() {
                let end = marker_starts.get(i + 1).copied().unwrap_or(text.len());
                let raw_piece = text[start..end].trim();
                let cleaned = strip_structural_prefix(raw_piece);
                if cleaned.chars().count() >= 4 {
                    out.push(cleaned);
                }
            }
            if out.len() >= 2 {
                return out;
            }
        }

        // Strategy 2: Multiple explicit `?` / `？` terminated questions.
        let mut q_segments = Vec::new();
        let mut cur = String::new();
        for ch in text.chars() {
            cur.push(ch);
            if ch == '?' || ch == '？' {
                let seg = strip_structural_prefix(&cur);
                if seg.chars().count() >= 6 {
                    q_segments.push(seg);
                }
                cur.clear();
            }
        }
        let rem = strip_structural_prefix(&cur);
        if !rem.is_empty() && rem.chars().count() >= 6 {
            q_segments.push(rem);
        }
        if q_segments.len() >= 2 && q_segments.len() <= 6 {
            return q_segments;
        }

        // Strategy 3: Multi-line or semicolon-delimited structured prompts without code braces.
        if !text.contains('{') && !text.contains('}') {
            let line_parts: Vec<String> = text
                .lines()
                .map(strip_structural_prefix)
                .filter(|s| s.chars().count() >= 10 && !s.ends_with(':') && !s.ends_with('：'))
                .collect();
            if line_parts.len() >= 2 && line_parts.len() <= 6 {
                return line_parts;
            }

            let semi_parts: Vec<String> = text
                .split([';', '；'])
                .map(strip_structural_prefix)
                .filter(|s| s.chars().count() >= 10)
                .collect();
            if semi_parts.len() >= 2 && semi_parts.len() <= 5 {
                return semi_parts;
            }

            // Strategy 4 (Zero-Lexicon Structural Comma Multi-Clause):
            // Splits single-line comma-delimited compound queries (`，` / `,`) ONLY when clauses
            // satisfy strict length & balance invariants so plain single sentences with an
            // introductory clause or short enumerated items are NOT false-split.
            if !text.contains('\n') && !text.contains('`') {
                let comma_parts: Vec<String> = text
                    .split([',', '\u{ff0c}'])
                    .map(strip_structural_prefix)
                    .filter(|s| !s.is_empty())
                    .collect();
                if (2..=4).contains(&comma_parts.len()) {
                    let total_chars = text.chars().count();
                    let non_ascii = text.chars().filter(|c| !c.is_ascii()).count();
                    let is_cjk_heavy = non_ascii * 5 >= total_chars * 2;
                    let valid_compound = if is_cjk_heavy {
                        if comma_parts.len() >= 3 {
                            // 3-4 clauses: every clause >= 4 chars, at least 2 substantial (>= 6 chars).
                            comma_parts.iter().all(|s| s.chars().count() >= 4)
                                && comma_parts
                                    .iter()
                                    .filter(|s| s.chars().count() >= 6)
                                    .count()
                                    >= 2
                        } else {
                            // 2 clauses: both must be substantial standalone-length clauses (>= 9 chars each).
                            comma_parts.iter().all(|s| s.chars().count() >= 9)
                        }
                    } else if comma_parts.len() >= 3 {
                        // Latin-script 3-4 clauses: every clause >= 3 words, at least 2 >= 4 words.
                        comma_parts
                            .iter()
                            .all(|s| s.split_whitespace().count() >= 3)
                            && comma_parts
                                .iter()
                                .filter(|s| s.split_whitespace().count() >= 4)
                                .count()
                                >= 2
                    } else {
                        // Latin-script 2 clauses: both >= 5 words and >= 22 chars.
                        comma_parts
                            .iter()
                            .all(|s| s.split_whitespace().count() >= 5 && s.chars().count() >= 22)
                    };
                    if valid_compound {
                        return comma_parts;
                    }
                }
            }
        }

        vec![text.to_string()]
    }
}

/// Atomize a structured multi-item upstream response back into `(atom_query, atom_answer)` pairs
/// for background Write-Amplified Atomization.
pub fn atomize_full_response(dag: &CausalQueryDag, full_response: &str) -> Vec<(String, String)> {
    let trimmed = full_response.trim();
    if dag.nodes.len() < 2 || trimmed.is_empty() {
        return Vec::new();
    }

    let mut buckets: Vec<String> = vec![String::new(); dag.nodes.len()];
    let mut current: Option<usize> = None;
    for line in trimmed.lines() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        let unheaded = l.trim_start_matches('#').trim();
        let mut matched = false;
        for (k, bucket) in buckets.iter_mut().enumerate() {
            let p1 = format!("{}.", k + 1);
            let p2 = format!("{})", k + 1);
            let p3 = format!("{}、", k + 1);
            let p4 = format!("({})", k + 1);
            let p5 = format!("（{}）", k + 1);
            if let Some(rest) = unheaded
                .strip_prefix(&p1)
                .or_else(|| unheaded.strip_prefix(&p2))
                .or_else(|| unheaded.strip_prefix(&p3))
                .or_else(|| unheaded.strip_prefix(&p4))
                .or_else(|| unheaded.strip_prefix(&p5))
            {
                current = Some(k);
                let clean = rest.trim();
                if !clean.is_empty() {
                    if !bucket.is_empty() {
                        bucket.push('\n');
                    }
                    bucket.push_str(clean);
                }
                matched = true;
                break;
            }
        }
        if !matched {
            if let Some(k) = current {
                if !buckets[k].is_empty() {
                    buckets[k].push('\n');
                }
                buckets[k].push_str(l);
            }
        }
    }

    if buckets.iter().all(|b| !b.trim().is_empty()) {
        return dag
            .nodes
            .iter()
            .enumerate()
            .filter(|(k, node)| !node.has_coref_premise && !buckets[*k].trim().is_empty())
            .map(|(k, node)| (node.normalized_query.clone(), buckets[k].trim().to_string()))
            .collect();
    }

    let paras: Vec<&str> = trimmed
        .split("\n\n")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if paras.len() == dag.nodes.len() {
        return dag
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, node)| !node.has_coref_premise)
            .map(|(k, node)| (node.normalized_query.clone(), paras[k].to_string()))
            .collect();
    }
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn structural_decomposer_splits_numbered_lists_and_strips_colon_header() {
        let q = "Questions:\n1. What is the capital of France?\n2. What is the capital of Japan?";
        let dag = CausalDagDecomposer::decompose(q);
        assert!(dag.is_compound);
        assert_eq!(dag.nodes.len(), 2);
        assert_eq!(
            dag.nodes[0].normalized_query,
            "What is the capital of France?"
        );
        assert_eq!(
            dag.nodes[1].normalized_query,
            "What is the capital of Japan?"
        );

        let q_cn = "请解答：\n（1）什么是 Raft 共识算法？\n（2）什么是 MVCC？";
        let dag_cn = CausalDagDecomposer::decompose(q_cn);
        assert_eq!(dag_cn.nodes.len(), 2);
        assert_eq!(dag_cn.nodes[0].normalized_query, "什么是 Raft 共识算法？");
        assert_eq!(dag_cn.nodes[1].normalized_query, "什么是 MVCC？");
    }

    #[test]
    fn explicit_structural_anchor_and_geometric_coref_wire_premise_edges() {
        let dag = CausalDagDecomposer::decompose("1. Who founded SpaceX? 2. Where was #1 born?");
        assert_eq!(dag.nodes.len(), 2);
        assert_eq!(dag.premise_predecessors(1), vec![0]);

        let mut dag_geo =
            CausalDagDecomposer::decompose("1. Who founded SpaceX? 2. Where was he born?");
        assert!(dag_geo.premise_predecessors(1).is_empty());
        let e0 = vec![1.0, 0.0, 0.0, 0.0];
        let e1 = vec![0.0, 1.0, 0.0, 0.0];
        let e1_ctx = vec![0.75, 0.66, 0.0, 0.0];
        let sp0 = vec![
            SparseToken {
                id: 1,
                pos: 0,
                weight: 1.0,
            },
            SparseToken {
                id: 2,
                pos: 1,
                weight: 1.0,
            },
            SparseToken {
                id: 3,
                pos: 2,
                weight: 1.0,
            },
        ];
        let sp1 = vec![
            SparseToken {
                id: 4,
                pos: 0,
                weight: 0.7,
            },
            SparseToken {
                id: 5,
                pos: 1,
                weight: 0.7,
            },
        ];
        dag_geo.refine_edges_geometrically(&[e0, e1], &[None, Some(e1_ctx)], &[sp0, sp1]);
        assert_eq!(dag_geo.premise_predecessors(1), vec![0]);
    }

    #[test]
    fn dag_strips_ctx_prefix_and_splits_comma_multiclause_without_false_splits() {
        let polluted = "[ctx] Line1\nLine2\nLine3 | 请问红红楼梦的作者是谁，还有贾宝玉是第几章出现的，今天几号";
        let dag = CausalDagDecomposer::decompose(polluted);
        assert!(dag.is_compound);
        assert_eq!(
            dag.nodes.len(),
            3,
            "expected 3 clean user clauses without [ctx] leakage, got {:?}",
            dag.nodes
                .iter()
                .map(|n| n.normalized_query.as_str())
                .collect::<Vec<_>>()
        );
        assert!(dag.nodes.iter().all(|n| !n.raw_text.contains("Line1")));
        assert_eq!(dag.nodes[0].normalized_query, "请问红红楼梦的作者是谁");
        assert_eq!(dag.nodes[1].normalized_query, "还有贾宝玉是第几章出现的");
        assert_eq!(dag.nodes[2].normalized_query, "今天几号");

        // Single-clause sentences with a comma must NOT be falsely split.
        let single_zh = CausalDagDecomposer::decompose("在Rust中，如何实现零拷贝");
        assert!(!single_zh.is_compound);
        assert_eq!(single_zh.nodes.len(), 1);

        let single_en = CausalDagDecomposer::decompose("In Rust, how does zero-copy work?");
        assert!(!single_en.is_compound);
        assert_eq!(single_en.nodes.len(), 1);
    }
}
