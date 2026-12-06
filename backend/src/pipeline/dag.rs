//! Causal Semantic DAG Decomposer, Topological Wavefront Planner, VoI Delta Router,
//! and Write-Amplified Atomizer.
//!
//! Solves partial cache reuse for compound / multi-hop user prompts:
//!   1. Decomposes compound queries into a Directed Acyclic Graph `G = (V, E)` with typed
//!      dependency edges (`Independent`, `CorefPremise`, `Synthesis`).
//!   2. Schedules atomic lookups in topological wavefront order, injecting resolved upstream
//!      cache hits `y_u` as read-only evidence anchors for dependent `CorefPremise` nodes.
//!   3. Applies Value-of-Information (VoI) Pareto routing:
//!      `NetGain = C_full - (C_delta(V_miss) + C_fuse) - lambda_qual * E_coherence(G)`.
//!   4. When bypassing directly to upstream on high-miss or high-synthesis queries, triggers
//!      lock-free asynchronous **Write-Amplified Atomization** to store individual atomic Q&A
//!      pairs into L2 shared cache for future partial hits.

use std::collections::{BTreeMap, VecDeque};
use std::sync::OnceLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::adapters::estimate_tokens;

/// Dependency relation between atomic sub-questions in a Causal Semantic DAG.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DependencyEdgeKind {
    /// Parallel independent sub-questions (zero coupling, safe local alignment).
    Independent,
    /// Coreference or factual premise dependency (`v` requires `u`'s answer `y_u` as evidence anchor).
    CorefPremise,
    /// Tight synthesis / comparison / holistic reasoning coupling across sub-questions.
    Synthesis,
}

/// Directed edge `from -> to` inside the causal sub-question DAG.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CausalDagEdge {
    pub from: usize,
    pub to: usize,
    pub kind: DependencyEdgeKind,
}

/// Atomic sub-question vertex in `G = (V, E)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CausalDagNode {
    pub id: usize,
    pub raw_text: String,
    pub normalized_query: String,
    pub estimated_prompt_tokens: usize,
    pub estimated_output_tokens: usize,
}

/// Complete Causal Semantic DAG for a user request.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CausalQueryDag {
    pub original_query: String,
    pub nodes: Vec<CausalDagNode>,
    pub edges: Vec<CausalDagEdge>,
    pub coherence_energy: f64,
    pub is_compound: bool,
}

impl CausalQueryDag {
    /// Compute topological wavefronts (layers of nodes whose dependencies are all in earlier waves).
    pub fn topological_wavefronts(&self) -> Vec<Vec<usize>> {
        let n = self.nodes.len();
        if n == 0 {
            return Vec::new();
        }
        let mut indegree = vec![0_usize; n];
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for e in &self.edges {
            if e.kind != DependencyEdgeKind::Independent && e.from < n && e.to < n && e.from != e.to
            {
                adj[e.from].push(e.to);
                indegree[e.to] += 1;
            }
        }

        let mut waves = Vec::new();
        let mut queue: VecDeque<usize> = (0..n).filter(|&i| indegree[i] == 0).collect();
        let mut visited = 0_usize;

        while !queue.is_empty() {
            let mut wave = Vec::with_capacity(queue.len());
            for _ in 0..queue.len() {
                if let Some(u) = queue.pop_front() {
                    wave.push(u);
                    visited += 1;
                }
            }
            for &u in &wave {
                for &v in &adj[u] {
                    indegree[v] = indegree[v].saturating_sub(1);
                    if indegree[v] == 0 {
                        queue.push_back(v);
                    }
                }
            }
            waves.push(wave);
        }

        // Cycle safety fallback (guarantees progress even on malformed graphs).
        if visited < n {
            let remaining: Vec<usize> = (0..n).filter(|&i| indegree[i] > 0).collect();
            if !remaining.is_empty() {
                waves.push(remaining);
            }
        }
        waves
    }

    /// Return all predecessor node IDs on `CorefPremise` or `Synthesis` edges feeding into `node_id`.
    pub fn premise_predecessors(&self, node_id: usize) -> Vec<usize> {
        self.edges
            .iter()
            .filter(|e| {
                e.to == node_id
                    && matches!(
                        e.kind,
                        DependencyEdgeKind::CorefPremise | DependencyEdgeKind::Synthesis
                    )
            })
            .map(|e| e.from)
            .collect()
    }
}

/// Pareto VoI decision produced after probing the DAG nodes against the shared KV cache.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum VoIDecision {
    /// Every atomic sub-question hit the cache: zero upstream Oracle calls!
    AllCached {
        hit_nodes: Vec<usize>,
        net_gain_tokens: f64,
    },
    /// High-value partial hit: only `miss_nodes` are dispatched upstream with cached anchors.
    DeltaPartialHit {
        hit_nodes: Vec<usize>,
        miss_nodes: Vec<usize>,
        net_gain_tokens: f64,
        coherence_energy: f64,
    },
    /// Miss fraction or synthesis coherence penalty too high: bypass whole prompt upstream,
    /// then asynchronously atomize the full answer into L2 shared cache.
    FullBypassWithAtomization {
        reason: String,
        net_gain_tokens: f64,
        coherence_energy: f64,
    },
}

/// Tunable Value-of-Information cost weights.
#[derive(Debug, Clone, Copy)]
pub struct VoIConfig {
    /// Quality-preservation penalty weight `lambda_qual` multiplying coherence energy.
    pub lambda_qual: f64,
    /// Maximum tolerable synthesis coherence energy before forcing full-prompt bypass.
    pub max_coherence_energy: f64,
    /// Minimum net token gain required to justify delta orchestration overhead.
    pub min_net_gain_tokens: f64,
}

impl Default for VoIConfig {
    fn default() -> Self {
        Self {
            lambda_qual: 45.0,
            max_coherence_energy: 0.72,
            min_net_gain_tokens: 8.0,
        }
    }
}

fn numbered_split_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?:^|\n|\s+)(?:\(\d+\)|\[\d+\]|\d+[.)、]|[①②③④⑤⑥⑦⑧⑨⑩]|[一二三四五六七八九十]、|[Qq]\d+[:：]|问题\s*\d+[:：])\s*",
        )
        .expect("valid numbered question regex")
    })
}

fn clause_conjunction_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:[;；]\s*|\s+(?:also|additionally|furthermore|secondly|and\s+also),?\s+|(?:另外|此外|顺便问一下|顺便问下|还有就是|同时请问|同时|另一方面|第二个问题是)[，,:：\s]*)",
        )
        .expect("valid conjunction splitter regex")
    })
}

fn synthesis_cue_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:\b(?:compare|contrast|versus|\bvs\.?\b|difference\s+between|synthesize|combine\s+both|trade-?offs?\s+between|which\s+is\s+better\s+between)\b|对比|比较两|综合分析|综合上面|两者区别|以及.{1,16}的区别|哪个更好|一方面.{2,24}另一方面)",
        )
        .expect("valid synthesis regex")
    })
}

fn coref_premise_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:\b(?:based\s+on\s+(?:that|the\s+above|it)|using\s+(?:that|this|the\s+result)|from\s+(?:that|above)|its\s+[a-z]+|their\s+[a-z]+|where\s+is\s+(?:it|that)|when\s+was\s+(?:it|he|she)|who\s+founded\s+it|what\s+is\s+(?:its|their|that))\b|#[1-9]\b|据此|基于上述|基于此|根据上面|它的|它|其|前者|后者|上面那个|这种情况|上述结果|这个结果|那个)",
        )
        .expect("valid coref premise regex")
    })
}

/// Decompose an incoming prompt into a Causal Semantic DAG `G = (V, E)`.
pub struct CausalDagDecomposer;

impl CausalDagDecomposer {
    /// Decompose `query` into atomic sub-question nodes and typed dependency edges.
    pub fn decompose(query: &str) -> CausalQueryDag {
        let trimmed = query.trim();
        let raw_segments = Self::split_into_candidate_segments(trimmed);

        if raw_segments.len() <= 1 {
            let prompt_tok = estimate_tokens(trimmed).max(8);
            let out_tok = (prompt_tok * 2).clamp(24, 160);
            return CausalQueryDag {
                original_query: trimmed.to_string(),
                nodes: vec![CausalDagNode {
                    id: 0,
                    raw_text: trimmed.to_string(),
                    normalized_query: trimmed.to_string(),
                    estimated_prompt_tokens: prompt_tok,
                    estimated_output_tokens: out_tok,
                }],
                edges: Vec::new(),
                coherence_energy: 0.0,
                is_compound: false,
            };
        }

        let mut nodes = Vec::with_capacity(raw_segments.len());
        for (idx, seg) in raw_segments.into_iter().enumerate() {
            let norm = seg.trim().to_string();
            let prompt_tok = estimate_tokens(&norm).max(6);
            let out_tok = (prompt_tok * 2).clamp(20, 140);
            nodes.push(CausalDagNode {
                id: idx,
                raw_text: seg,
                normalized_query: norm,
                estimated_prompt_tokens: prompt_tok,
                estimated_output_tokens: out_tok,
            });
        }

        let mut edges = Vec::new();
        let mut coherence_energy = 0.0_f64;
        let full_has_synthesis = synthesis_cue_regex().is_match(trimmed);

        for (i, node_i) in nodes.iter().enumerate().skip(1) {
            let text_i = &node_i.normalized_query;
            if synthesis_cue_regex().is_match(text_i) {
                // Synthesis node couples all prior nodes tightly.
                for prev in 0..i {
                    edges.push(CausalDagEdge {
                        from: prev,
                        to: i,
                        kind: DependencyEdgeKind::Synthesis,
                    });
                }
                coherence_energy += 0.55;
            } else if coref_premise_regex().is_match(text_i) {
                // Resolve explicit `#k` anchor index if present, otherwise depend on immediate predecessor.
                let pred = Self::extract_explicit_anchor_idx(text_i, i).unwrap_or(i - 1);
                edges.push(CausalDagEdge {
                    from: pred,
                    to: i,
                    kind: DependencyEdgeKind::CorefPremise,
                });
                coherence_energy += 0.16;
            } else {
                edges.push(CausalDagEdge {
                    from: i - 1,
                    to: i,
                    kind: DependencyEdgeKind::Independent,
                });
            }
        }

        if full_has_synthesis
            && !edges
                .iter()
                .any(|e| e.kind == DependencyEdgeKind::Synthesis)
        {
            coherence_energy += 0.45;
        }
        coherence_energy = coherence_energy.clamp(0.0, 1.0);

        CausalQueryDag {
            original_query: trimmed.to_string(),
            nodes,
            edges,
            coherence_energy,
            is_compound: true,
        }
    }

    fn extract_explicit_anchor_idx(text: &str, current_idx: usize) -> Option<usize> {
        static ANCHOR_RE: OnceLock<Regex> = OnceLock::new();
        let re = ANCHOR_RE.get_or_init(|| Regex::new(r"#([1-9])").expect("valid anchor regex"));
        let caps = re.captures(text)?;
        let one_based = caps[1].parse::<usize>().ok()?;
        let zero_based = one_based.checked_sub(1)?;
        if zero_based < current_idx {
            Some(zero_based)
        } else {
            None
        }
    }

    fn split_into_candidate_segments(text: &str) -> Vec<String> {
        // Strategy 1: Explicit numbered list (`1. ... 2. ...` / `Q1: ... Q2: ...` / `问题1：...`).
        let num_re = numbered_split_regex();
        let num_matches: Vec<_> = num_re.find_iter(text).collect();
        if num_matches.len() >= 2 {
            let mut segs = Vec::new();
            for i in 0..num_matches.len() {
                let start = num_matches[i].end();
                let end = if i + 1 < num_matches.len() {
                    num_matches[i + 1].start()
                } else {
                    text.len()
                };
                let piece = text[start..end]
                    .trim()
                    .trim_matches(|c| matches!(c, ';' | '；'));
                if piece.chars().count() >= 4 {
                    segs.push(piece.to_string());
                }
            }
            if segs.len() >= 2 {
                return segs;
            }
        }

        // Strategy 2: Multiple question marks (`?` / `？`) separating distinct questions.
        let mut q_segs = Vec::new();
        let mut start = 0_usize;
        for (idx, ch) in text.char_indices() {
            if ch == '?' || ch == '？' {
                let end = idx + ch.len_utf8();
                let piece = text[start..end].trim();
                if piece.chars().count() >= 5 {
                    q_segs.push(piece.to_string());
                }
                start = end;
            }
        }
        let trailing = text[start..].trim();
        if !q_segs.is_empty() && trailing.chars().count() >= 6 {
            let tl = trailing.to_ascii_lowercase();
            let trailing_is_subrequest = q_segs.len() >= 2
                || [
                    "and ",
                    "also",
                    "additionally",
                    "explain",
                    "describe",
                    "list ",
                    "tell ",
                    "give ",
                    "compare",
                    "contrast",
                    "what ",
                    "how ",
                    "why ",
                    "who ",
                    "where ",
                    "when ",
                    "which ",
                    "请",
                    "另外",
                    "以及",
                    "并且",
                ]
                .iter()
                .any(|p| tl.starts_with(p) || trailing.starts_with(p));
            if trailing_is_subrequest {
                q_segs.push(trailing.to_string());
            }
        }
        if q_segs.len() >= 2 {
            // Strip leading conjunction connectors like "And ", "Also, ", "另外，" from subsequent questions.
            let cleaned: Vec<String> = q_segs
                .into_iter()
                .enumerate()
                .map(|(i, s)| {
                    if i == 0 {
                        s
                    } else {
                        Self::strip_leading_connector(&s)
                    }
                })
                .filter(|s| s.chars().count() >= 4)
                .collect();
            if cleaned.len() >= 2 {
                return cleaned;
            }
        }

        // Strategy 3: Semicolon or explicit multi-question conjunctions (`Also, ...`, `另外...`).
        let conj_re = clause_conjunction_regex();
        if conj_re.is_match(text) {
            let parts: Vec<String> = conj_re
                .split(text)
                .map(str::trim)
                .filter(|s| s.chars().count() >= 6)
                .map(ToString::to_string)
                .collect();
            if parts.len() >= 2 {
                return parts;
            }
        }

        vec![text.to_string()]
    }

    fn strip_leading_connector(s: &str) -> String {
        static LEAD_RE: OnceLock<Regex> = OnceLock::new();
        let re = LEAD_RE.get_or_init(|| {
            Regex::new(
                r"(?i)^(?:(?:and\s+also|and|also|additionally|furthermore|secondly|next|then|finally)[,:\s]+|(?:并且|以及|另外|此外|同时|还有|接着|然后|顺便问一下)[，,：:\s]*)",
            )
            .expect("valid leading connector regex")
        });
        re.replace(s.trim(), "").trim().to_string()
    }
}

/// Value-of-Information (VoI) Pareto Delta Router.
pub struct VoIDeltaRouter;

impl VoIDeltaRouter {
    /// Evaluate `NetGain = C_full - (C_delta(V_miss) + C_fuse) - lambda_qual * E_coherence(G)`.
    pub fn evaluate(dag: &CausalQueryDag, hit_mask: &[bool], cfg: VoIConfig) -> VoIDecision {
        let mut hit_nodes = Vec::new();
        let mut miss_nodes = Vec::new();
        for (idx, node) in dag.nodes.iter().enumerate() {
            if hit_mask.get(idx).copied().unwrap_or(false) {
                hit_nodes.push(node.id);
            } else {
                miss_nodes.push(node.id);
            }
        }

        // Output tokens cost ~3x prompt tokens on modern frontier LLM APIs.
        let output_weight = 3.0_f64;
        let c_full: f64 = dag
            .nodes
            .iter()
            .map(|n| {
                n.estimated_prompt_tokens as f64 + output_weight * n.estimated_output_tokens as f64
            })
            .sum();

        if miss_nodes.is_empty() && !hit_nodes.is_empty() {
            let c_fuse = if dag.nodes.len() > 1 { 4.0 } else { 0.0 };
            return VoIDecision::AllCached {
                hit_nodes,
                net_gain_tokens: (c_full - c_fuse).max(0.0),
            };
        }

        if hit_nodes.is_empty() {
            return VoIDecision::FullBypassWithAtomization {
                reason: "ZERO_ATOMIC_HITS".to_string(),
                net_gain_tokens: 0.0,
                coherence_energy: dag.coherence_energy,
            };
        }

        if dag.coherence_energy > cfg.max_coherence_energy {
            let net_gain = -cfg.lambda_qual * dag.coherence_energy;
            return VoIDecision::FullBypassWithAtomization {
                reason: "SYNTHESIS_COHERENCE_OBSTRUCTION".to_string(),
                net_gain_tokens: net_gain,
                coherence_energy: dag.coherence_energy,
            };
        }

        // Delta cost = miss nodes' prompt + 3x output + anchor context overhead (14 tokens per injected premise).
        let mut anchor_overhead = 0.0_f64;
        for &m in &miss_nodes {
            let preds = dag.premise_predecessors(m);
            for p in preds {
                if hit_mask.get(p).copied().unwrap_or(false) {
                    anchor_overhead += 14.0;
                }
            }
        }
        let c_delta: f64 = miss_nodes
            .iter()
            .filter_map(|&id| dag.nodes.get(id))
            .map(|n| {
                n.estimated_prompt_tokens as f64 + output_weight * n.estimated_output_tokens as f64
            })
            .sum::<f64>()
            + anchor_overhead;
        let c_fuse = 10.0;
        let net_gain = c_full - (c_delta + c_fuse) - cfg.lambda_qual * dag.coherence_energy;

        if net_gain >= cfg.min_net_gain_tokens {
            VoIDecision::DeltaPartialHit {
                hit_nodes,
                miss_nodes,
                net_gain_tokens: net_gain,
                coherence_energy: dag.coherence_energy,
            }
        } else {
            VoIDecision::FullBypassWithAtomization {
                reason: "NEGATIVE_VOI_NET_GAIN".to_string(),
                net_gain_tokens: net_gain,
                coherence_energy: dag.coherence_energy,
            }
        }
    }
}

/// Write-Amplified Atomization: extract individual `(atomic_question, atomic_answer)` pairs
/// from a full upstream LLM response so subsequent users hit individual pieces in L2 cache.
pub fn atomize_full_response(dag: &CausalQueryDag, full_answer: &str) -> Vec<(String, String)> {
    if !dag.is_compound || dag.nodes.len() < 2 {
        return Vec::new();
    }

    let trimmed = full_answer.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    // Try matching numbered answer sections (`1. ...`, `[1] ...`, `A1: ...`, paragraph splits).
    let num_re = numbered_split_regex();
    let matches: Vec<_> = num_re.find_iter(trimmed).collect();
    let mut answer_parts: Vec<String> = Vec::new();
    if matches.len() >= dag.nodes.len() {
        for i in 0..dag.nodes.len() {
            let start = matches[i].end();
            let end = if i + 1 < matches.len() {
                matches[i + 1].start()
            } else {
                trimmed.len()
            };
            let part = trimmed[start..end].trim();
            if !part.is_empty() {
                answer_parts.push(part.to_string());
            }
        }
    } else {
        // Fallback: split on blank lines or double newlines if count aligns with DAG nodes.
        let paras: Vec<String> = trimmed
            .split("\n\n")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .collect();
        if paras.len() == dag.nodes.len() {
            answer_parts = paras;
        }
    }

    if answer_parts.len() != dag.nodes.len() {
        return Vec::new();
    }

    // Only write-amplify self-contained (non-CorefPremise-dependent) atomic nodes or nodes
    // whose normalized query is clear standalone.
    let mut pairs = Vec::new();
    let dep_targets: BTreeMap<usize, bool> = dag
        .edges
        .iter()
        .filter(|e| e.kind != DependencyEdgeKind::Independent)
        .map(|e| (e.to, true))
        .collect();

    for (node, ans) in dag.nodes.iter().zip(answer_parts) {
        if !dep_targets.contains_key(&node.id) && ans.chars().count() >= 2 {
            pairs.push((node.normalized_query.clone(), ans));
        }
    }
    pairs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decomposes_independent_multi_question_and_routes_delta_partial_hit() {
        let q = "1. What is the capital of France? 2. What is the boiling point of water at sea level? 3. Who wrote Hamlet?";
        let dag = CausalDagDecomposer::decompose(q);
        assert!(dag.is_compound);
        assert_eq!(dag.nodes.len(), 3);
        assert_eq!(dag.coherence_energy, 0.0);

        let waves = dag.topological_wavefronts();
        assert_eq!(waves.len(), 1);
        assert_eq!(waves[0], vec![0, 1, 2]);

        // Nodes 0 and 1 cached, only node 2 missed -> strong positive VoI delta partial hit!
        let decision = VoIDeltaRouter::evaluate(&dag, &[true, true, false], VoIConfig::default());
        match decision {
            VoIDecision::DeltaPartialHit {
                hit_nodes,
                miss_nodes,
                net_gain_tokens,
                ..
            } => {
                assert_eq!(hit_nodes, vec![0, 1]);
                assert_eq!(miss_nodes, vec![2]);
                assert!(net_gain_tokens > 50.0);
            }
            other => panic!("expected DeltaPartialHit, got {other:?}"),
        }
    }

    #[test]
    fn detects_coref_premise_wavefronts_and_synthesis_bypass() {
        let q_hop = "1. Who founded SpaceX? 2. Based on that, where was he born?";
        let dag_hop = CausalDagDecomposer::decompose(q_hop);
        assert_eq!(dag_hop.nodes.len(), 2);
        assert!(dag_hop
            .edges
            .iter()
            .any(|e| e.from == 0 && e.to == 1 && e.kind == DependencyEdgeKind::CorefPremise));
        let waves = dag_hop.topological_wavefronts();
        assert_eq!(waves, vec![vec![0], vec![1]]);

        let q_synth =
            "1. Explain Raft consensus? 2. Explain Paxos consensus? 3. Compare and synthesize the trade-offs between both protocols?";
        let dag_synth = CausalDagDecomposer::decompose(q_synth);
        assert!(dag_synth.coherence_energy >= 0.5);
        let decision = VoIDeltaRouter::evaluate(
            &dag_synth,
            &[true, false, false],
            VoIConfig {
                max_coherence_energy: 0.5,
                ..VoIConfig::default()
            },
        );
        assert!(matches!(
            decision,
            VoIDecision::FullBypassWithAtomization { .. }
        ));
    }

    #[test]
    fn write_amplified_atomization_extracts_numbered_answers() {
        let q = "1. What is the capital of Japan? 2. What is the capital of Italy?";
        let dag = CausalDagDecomposer::decompose(q);
        let full = "1. Tokyo is the capital of Japan.\n2. Rome is the capital of Italy.";
        let atoms = atomize_full_response(&dag, full);
        assert_eq!(atoms.len(), 2);
        assert!(atoms[0].0.contains("Japan"));
        assert!(atoms[0].1.contains("Tokyo"));
        assert!(atoms[1].0.contains("Italy"));
        assert!(atoms[1].1.contains("Rome"));
    }
}
