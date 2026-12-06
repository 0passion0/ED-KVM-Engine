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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format_directive: Option<String>,
    pub nodes: Vec<CausalDagNode>,
    pub edges: Vec<CausalDagEdge>,
    pub coherence_energy: f64,
    pub is_compound: bool,
}

impl CausalQueryDag {
    /// True if any edge enforces tight cross-clause synthesis coupling that cannot be stitched locally.
    pub fn has_blocking_synthesis(&self) -> bool {
        self.edges
            .iter()
            .any(|e| e.kind == DependencyEdgeKind::Synthesis)
    }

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
            r"(?:^|\n|\s+|[：:，,。；;])(?:\(\d+\)|（\d+）|\[\d+\]|\d+\.(?:[^\d]|$)|\d+[)）、]|[①②③④⑤⑥⑦⑧⑨⑩]|[一二三四五六七八九十]、|[Qq]\d+[:：]|问题\s*\d+[:：])\s*",
        )
        .expect("valid numbered question regex")
    })
}

fn numbered_token_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?:^|\n|\s+|[：:，,。；;])(?:\(\d+\)|（\d+）|\[\d+\]|\d+[.)）、]|[①②③④⑤⑥⑦⑧⑨⑩]|[一二三四五六七八九十]、|[Qq]\d+[:：]|问题\s*\d+[:：])\s*",
        )
        .expect("valid numbered token regex")
    })
}

fn clause_conjunction_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:[;；]\s*|\s+(?:also|additionally|furthermore|secondly|and\s+also),?\s+|(?:另外|此外|顺便问一下|顺便问下|顺便帮我解释一下|顺便解释一下|还有就是|同时请问|同时|另一方面|第二个问题是)[，,:：\s]*)",
        )
        .expect("valid conjunction splitter regex")
    })
}

fn sequential_enumerator_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:(?:^|\n|\s+|[，,。；;])(?:首先|其次|最后|第一|第二|第三)[，,：:\s]+|(?:^|\n|\s+)(?:first(?:ly)?|second(?:ly)?|third(?:ly)?|finally)[,:\s]+)",
        )
        .expect("valid sequential enumerator regex")
    })
}

fn synthesis_cue_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:\b(?:compare|contrast|versus|\bvs\.?\b|difference\s+between|synthesize|combine\s+both|trade-?offs?\s+between|which\s+is\s+better\s+between)\b|对比|比较两|综合分析|综合上面|两者区别|两者异同|交互权衡|统一方案|结合两者|结合以上|以及.{1,16}的区别|哪个更好|一方面.{2,24}另一方面)",
        )
        .expect("valid synthesis regex")
    })
}

/// Strictly cross-clause synthesis cues (referring back to prior sub-questions / combining them).
fn cross_clause_synthesis_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:\b(?:compare\s+(?:both|them|these|the\s+two|above)|contrast\s+(?:both|them|these|the\s+two|above)|synthesize|combine\s+both|trade-?offs?\s+between\s+(?:both|them|these|the\s+two)|which\s+is\s+better\s+between\s+(?:both|them|these|the\s+two)|between\s+both\s+protocols?)\b|对比以上|对比两|比较两|两者异同|两者区别|综合分析|综合上面|结合以上|结合两者|统一方案|交互权衡|综合以上|哪个更好|哪个更优)",
        )
        .expect("valid cross-clause synthesis regex")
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

fn compound_header_meta_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)^(?:(?:请|麻烦|能否|可以)?(?:帮我)?(?:分别|依次|逐一)?(?:回答|解答|解释|说明|阐述|回复)(?:一下)?(?:以下|如下|下面)?(?:这?[几两三四五六七八九十\d]+个)?(?:问题|子问题|条目|点|方面|内容)?[：:]\s*|(?:以下|如下|下面)(?:是|有)?(?:这?[几两三四五六七八九十\d]+个)?(?:问题|子问题)[：:]\s*|(?:please\s+|could\s+you\s+(?:please\s+)?|can\s+you\s+(?:please\s+)?)?(?:help\s+me\s+)?(?:answer|explain|address|respond\s+to|solve)\s+(?:each\s+of\s+|all\s+of\s+|both\s+of\s+)?(?:the\s+following(?:\s+(?:\d+|two|three|four|five))?\s+(?:questions|sub-?questions|items|prompts|points))?[：:]\s*)",
        )
        .expect("valid compound header meta regex")
    })
}

fn trailing_meta_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:[，,。；;\s]*(?:请)?(?:简洁|简明|简短|分点|分条|逐条|条理清晰|扼要|地|的|并|\s)+(?:回答|说明|作答|列出|解释|总结)(?:一下)?[。！!]*$|[，,。；;\s]*(?:谢谢|多谢|感谢)[。！!]*$|[,.;\s]*(?:please\s+)?(?:answer\s+concisely|explain\s+briefly|keep\s+it\s+brief|in\s+bullet\s+points?|be\s+concise)[.!]*$)",
        )
        .expect("valid trailing meta regex")
    })
}

fn polite_question_prefix_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)^(?:请问(?:一下)?[：:，,\s]*|顺便(?:帮我)?(?:问一下|问下|解释一下|说明一下)[：:，,\s]*|(?:请|麻烦(?:帮我)?)(?:简要|简单|简短)?(?:解释|说明|介绍|回答|阐述)(?:一下)?[：:，,\s]*|(?:请)?(?:简要|简单|简短)(?:解释|说明|介绍|回答|阐述)(?:一下)?[：:，,\s]*|(?:please\s+|could\s+you\s+(?:please\s+)?|can\s+you\s+(?:please\s+)?)?(?:briefly\s+)?(?:explain|describe|tell\s+me)\s+)",
        )
        .expect("valid polite question prefix regex")
    })
}

fn has_standalone_question_predicate(text: &str) -> bool {
    static PRED_RE: OnceLock<Regex> = OnceLock::new();
    let re = PRED_RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:[？?]|什么|如何|怎么|怎样|为什么|为何|是否|吗|呢|区别|含义|意思|原理|流程|机制|\b(?:what|how|why|when|where|who|which)\b)",
        )
        .expect("valid predicate check regex")
    });
    re.is_match(text)
}

/// Strip non-semantic framing/politeness/presentation meta-directives from `text`,
/// returning `(cleaned_text, extracted_format_directive)` so single-query L2 entries
/// and DAG atomic subqueries project into the identical canonical proposition space.
pub fn strip_meta_and_style_directives(text: &str) -> (String, Option<String>) {
    let mut cur = text.trim().to_string();
    let mut directives: Vec<String> = Vec::new();

    if let Some(m) = compound_header_meta_regex().find(&cur) {
        let dir = m.as_str().trim().trim_end_matches([':', '：']).trim();
        let rest = cur[m.end()..].trim();
        if rest.chars().count() >= 4 {
            if !dir.is_empty() {
                directives.push(dir.to_string());
            }
            cur = rest.to_string();
        }
    }

    if let Some(m) = trailing_meta_regex().find(&cur) {
        let dir = m
            .as_str()
            .trim_matches(|c: char| matches!(c, '，' | ',' | '。' | ';' | '；' | ' '))
            .trim();
        let rest = cur[..m.start()].trim();
        if rest.chars().count() >= 4 {
            if !dir.is_empty() {
                directives.push(dir.to_string());
            }
            cur = rest.to_string();
        }
    }

    if let Some(m) = polite_question_prefix_regex().find(&cur) {
        let rest = cur[m.end()..].trim();
        // Only strip leading polite verb when the remaining proposition is already a full
        // self-contained question/predicate (prevents turning "解释一下 Rust" into bare noun "Rust").
        if rest.chars().count() >= 4 && has_standalone_question_predicate(rest) {
            let dir = m.as_str().trim();
            if !dir.is_empty() {
                directives.push(dir.to_string());
            }
            cur = rest.to_string();
        }
    }

    let directive_opt = if directives.is_empty() {
        None
    } else {
        Some(directives.join(" | "))
    };
    (cur, directive_opt)
}

/// Strip leading list markers (`1.`, `(1)`, `（1）`, `首先，`) and conjunctions from an atomic clause.
fn strip_leading_list_and_connector(s: &str) -> String {
    static LIST_LEAD_RE: OnceLock<Regex> = OnceLock::new();
    let list_re = LIST_LEAD_RE.get_or_init(|| {
        Regex::new(
            r"^(?:\(\d+\)|（\d+）|\[\d+\]|\d+[)）、]|[①②③④⑤⑥⑦⑧⑨⑩]|[一二三四五六七八九十]、|[Qq]\d+[:：]|问题\s*\d+[:：])\s*",
        )
        .expect("valid list prefix regex")
    });
    static NUM_DOT_RE: OnceLock<Regex> = OnceLock::new();
    let num_dot_re = NUM_DOT_RE.get_or_init(|| Regex::new(r"^\d+\.").expect("valid num dot regex"));

    let mut cur = s.trim().to_string();
    loop {
        let mut next = list_re.replace(&cur, "").trim().to_string();
        if let Some(m) = num_dot_re.find(&next) {
            let after = &next[m.end()..];
            if !after.starts_with(|c: char| c.is_ascii_digit()) {
                next = after.trim().to_string();
            }
        }
        let next2 = CausalDagDecomposer::strip_leading_connector(&next);
        if next2 == cur {
            break;
        }
        cur = next2;
    }
    cur.trim_matches(|c| matches!(c, ';' | '；' | ',' | '，' | ':' | '：'))
        .trim()
        .to_string()
}

/// Decompose an incoming prompt into a Causal Semantic DAG `G = (V, E)`.
pub struct CausalDagDecomposer;

impl CausalDagDecomposer {
    /// Decompose `query` into atomic sub-question nodes and typed dependency edges.
    pub fn decompose(query: &str) -> CausalQueryDag {
        let trimmed = query.trim();
        let (stripped_header_body, global_directive) =
            if let Some(m) = compound_header_meta_regex().find(trimmed) {
                let rest = trimmed[m.end()..].trim();
                if rest.chars().count() >= 4 {
                    (
                        rest.to_string(),
                        Some(
                            m.as_str()
                                .trim()
                                .trim_end_matches([':', '：'])
                                .trim()
                                .to_string(),
                        ),
                    )
                } else {
                    (trimmed.to_string(), None)
                }
            } else {
                (trimmed.to_string(), None)
            };

        let (body_no_meta, tail_directive) =
            if let Some(m) = trailing_meta_regex().find(&stripped_header_body) {
                let rest = stripped_header_body[..m.start()].trim();
                if rest.chars().count() >= 4 {
                    (
                        rest.to_string(),
                        Some(
                            m.as_str()
                                .trim_matches(|c: char| {
                                    matches!(c, '，' | ',' | '。' | ';' | '；' | ' ')
                                })
                                .trim()
                                .to_string(),
                        ),
                    )
                } else {
                    (stripped_header_body, None)
                }
            } else {
                (stripped_header_body, None)
            };

        let raw_segments = Self::split_into_candidate_segments(&body_no_meta);

        let mut directive_parts: Vec<String> = Vec::new();
        if let Some(d) = global_directive.filter(|s| !s.is_empty()) {
            directive_parts.push(d);
        }
        if let Some(d) = tail_directive.filter(|s| !s.is_empty()) {
            directive_parts.push(d);
        }

        if raw_segments.len() <= 1 {
            let (clean_single, inner_dir) = strip_meta_and_style_directives(trimmed);
            let combined_dir = inner_dir.or_else(|| {
                if directive_parts.is_empty() {
                    None
                } else {
                    Some(directive_parts.join(" | "))
                }
            });
            let prompt_tok = estimate_tokens(&clean_single).max(8);
            let out_tok = (prompt_tok * 2).clamp(24, 160);
            return CausalQueryDag {
                original_query: trimmed.to_string(),
                format_directive: combined_dir,
                nodes: vec![CausalDagNode {
                    id: 0,
                    raw_text: trimmed.to_string(),
                    normalized_query: clean_single,
                    estimated_prompt_tokens: prompt_tok,
                    estimated_output_tokens: out_tok,
                }],
                edges: Vec::new(),
                coherence_energy: 0.0,
                is_compound: false,
            };
        }

        let mut nodes = Vec::with_capacity(raw_segments.len());
        for seg in raw_segments {
            let no_list = strip_leading_list_and_connector(&seg);
            let (clean_atom, seg_dir) = strip_meta_and_style_directives(&no_list);
            if clean_atom.chars().count() < 4
                || !clean_atom
                    .chars()
                    .any(|c| c.is_alphanumeric() || ('\u{4E00}'..='\u{9FFF}').contains(&c))
            {
                continue;
            }
            if let Some(d) = seg_dir {
                if !directive_parts.contains(&d) {
                    directive_parts.push(d);
                }
            }
            let prompt_tok = estimate_tokens(&clean_atom).max(6);
            let out_tok = (prompt_tok * 2).clamp(20, 140);
            let idx = nodes.len();
            nodes.push(CausalDagNode {
                id: idx,
                raw_text: seg,
                normalized_query: clean_atom,
                estimated_prompt_tokens: prompt_tok,
                estimated_output_tokens: out_tok,
            });
        }

        if nodes.len() <= 1 {
            let (clean_single, inner_dir) = strip_meta_and_style_directives(trimmed);
            let combined_dir = inner_dir.or_else(|| {
                if directive_parts.is_empty() {
                    None
                } else {
                    Some(directive_parts.join(" | "))
                }
            });
            let prompt_tok = estimate_tokens(&clean_single).max(8);
            let out_tok = (prompt_tok * 2).clamp(24, 160);
            return CausalQueryDag {
                original_query: trimmed.to_string(),
                format_directive: combined_dir,
                nodes: vec![CausalDagNode {
                    id: 0,
                    raw_text: trimmed.to_string(),
                    normalized_query: clean_single,
                    estimated_prompt_tokens: prompt_tok,
                    estimated_output_tokens: out_tok,
                }],
                edges: Vec::new(),
                coherence_energy: 0.0,
                is_compound: false,
            };
        }

        let format_directive = if directive_parts.is_empty() {
            None
        } else {
            Some(directive_parts.join(" | "))
        };

        let mut edges = Vec::new();
        let mut coherence_energy = 0.0_f64;
        let directive_has_synthesis = format_directive
            .as_deref()
            .is_some_and(|d| synthesis_cue_regex().is_match(d));

        for (i, node_i) in nodes.iter().enumerate().skip(1) {
            let text_i = &node_i.normalized_query;
            if cross_clause_synthesis_regex().is_match(text_i) || directive_has_synthesis {
                // Cross-clause synthesis node couples all prior nodes tightly.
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

        coherence_energy = coherence_energy.clamp(0.0, 1.0);

        CausalQueryDag {
            original_query: trimmed.to_string(),
            format_directive,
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
        // Strategy 1: Explicit numbered list (`1. ... 2. ...` / `（1）...` / `Q1: ... Q2: ...` / `问题1：...`).
        let num_re = numbered_split_regex();
        let num_matches: Vec<_> = num_re.find_iter(text).collect();
        if num_matches.len() >= 2 {
            let mut segs = Vec::new();
            for i in 0..num_matches.len() {
                // Careful with `\d+\.(?:[^\d]|$)` consuming the first character after `.` when no space follows!
                let mut start = num_matches[i].end();
                let matched_str = num_matches[i].as_str();
                if let Some(last_ch) = matched_str.chars().last() {
                    if !last_ch.is_whitespace()
                        && !matches!(last_ch, '.' | ')' | '）' | '、' | ':' | '：' | '①'..='⑩')
                    {
                        start = start.saturating_sub(last_ch.len_utf8());
                    }
                }
                let end = if i + 1 < num_matches.len() {
                    num_matches[i + 1].start()
                } else {
                    text.len()
                };
                if start >= end {
                    continue;
                }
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

        // Strategy 4: Sequential enumerators (`首先... 其次...` / `第一... 第二...`) when each part is a sub-question.
        let seq_re = sequential_enumerator_regex();
        if seq_re.find_iter(text).count() >= 2 {
            let parts: Vec<String> = seq_re
                .split(text)
                .map(str::trim)
                .filter(|s| s.chars().count() >= 6)
                .map(ToString::to_string)
                .collect();
            let q_count = parts
                .iter()
                .filter(|p| has_standalone_question_predicate(p))
                .count();
            if parts.len() >= 2 && q_count >= 2 {
                return parts;
            }
        }

        vec![text.to_string()]
    }

    fn strip_leading_connector(s: &str) -> String {
        static LEAD_RE: OnceLock<Regex> = OnceLock::new();
        let re = LEAD_RE.get_or_init(|| {
            Regex::new(
                r"(?i)^(?:(?:and\s+also|and|also|additionally|furthermore|secondly|next|then|finally|firstly)[,:\s]+|(?:并且|以及|另外|此外|同时|还有|接着|然后|首先|其次|最后|第一|第二|第三|顺便问一下|顺便帮我解释一下|顺便解释一下)[，,：:\s]*)",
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

        // Hard synthesis guard FIRST: tight cross-clause synthesis cannot be answered by
        // stitching isolated cached fragments (even if all individual sub-topics hit cache).
        if dag.has_blocking_synthesis() || dag.coherence_energy > cfg.max_coherence_energy {
            let net_gain = -cfg.lambda_qual * dag.coherence_energy;
            return VoIDecision::FullBypassWithAtomization {
                reason: "SYNTHESIS_COHERENCE_OBSTRUCTION".to_string(),
                net_gain_tokens: net_gain,
                coherence_energy: dag.coherence_energy,
            };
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
            // Path B-Zero (`DAG_FULL_ASSEMBLY`): local structured alignment has ~0 LLM fusion cost.
            return VoIDecision::AllCached {
                hit_nodes,
                net_gain_tokens: c_full.max(0.0),
            };
        }

        if hit_nodes.is_empty() {
            return VoIDecision::FullBypassWithAtomization {
                reason: "ZERO_ATOMIC_HITS".to_string(),
                net_gain_tokens: 0.0,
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
        // Independent edges assemble deterministically in Rust with ~0 LLM fusion overhead.
        let c_fuse = if dag.coherence_energy <= 0.01 {
            0.0
        } else {
            6.0
        };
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

    let mut answer_parts: Vec<String> = Vec::new();

    // Strategy A: Markdown headings (`### 1. ...` / `## 1. ...`) matching exact node count
    // (immune to nested numbered sub-bullets inside each section!).
    static MD_HEADING_RE: OnceLock<Regex> = OnceLock::new();
    let heading_re = MD_HEADING_RE.get_or_init(|| {
        Regex::new(r"(?m)^#{1,4}\s+\S[^\n]*$").expect("valid markdown heading regex")
    });
    let heading_matches: Vec<_> = heading_re.find_iter(trimmed).collect();
    if heading_matches.len() == dag.nodes.len() {
        for i in 0..dag.nodes.len() {
            let start = heading_matches[i].end();
            let end = if i + 1 < heading_matches.len() {
                heading_matches[i + 1].start()
            } else {
                trimmed.len()
            };
            let part = trimmed[start..end]
                .trim()
                .trim_matches(|c: char| c == '-' || c.is_whitespace())
                .trim();
            if !part.is_empty() {
                answer_parts.push(part.to_string());
            }
        }
    }

    // Strategy B: Sequential top-level line-start numbered items (`1. ...`, `2. ...`, ...)
    // matching exact 1..=N node indices (ignores nested sub-bullets).
    if answer_parts.len() != dag.nodes.len() {
        answer_parts.clear();
        let mut anchors: Vec<(usize, usize)> = Vec::new();
        let mut search_from = 0_usize;
        let mut found_all = true;
        for idx in 1..=dag.nodes.len() {
            let pat = format!(
                r"(?m)^(?:\*\*)?(?:{idx}[.)、]|\({idx}\)|（{idx}）|\[{idx}\]|[Qq]{idx}[:：]|问题\s*{idx}[:：])(?:\*\*)?\s*"
            );
            if let Ok(re) = Regex::new(&pat) {
                if let Some(m) = re.find(&trimmed[search_from..]) {
                    let abs_start = search_from + m.start();
                    let abs_end = search_from + m.end();
                    anchors.push((abs_start, abs_end));
                    search_from = abs_end;
                    continue;
                }
            }
            found_all = false;
            break;
        }
        if found_all && anchors.len() == dag.nodes.len() {
            for i in 0..dag.nodes.len() {
                let start = anchors[i].1;
                let end = if i + 1 < anchors.len() {
                    anchors[i + 1].0
                } else {
                    trimmed.len()
                };
                let part = trimmed[start..end]
                    .trim()
                    .trim_matches(|c: char| c == '-' || c.is_whitespace())
                    .trim();
                if !part.is_empty() {
                    answer_parts.push(part.to_string());
                }
            }
        }
    }

    // Strategy C: Generic inline numbered splitter (e.g., single-line `1. Tokyo 2. Rome`).
    if answer_parts.len() != dag.nodes.len() {
        answer_parts.clear();
        let num_re = numbered_token_regex();
        let matches: Vec<_> = num_re.find_iter(trimmed).collect();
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
    }

    if answer_parts.len() != dag.nodes.len() {
        return Vec::new();
    }

    // Only write-amplify self-contained (non-CorefPremise-dependent) atomic nodes.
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

    #[test]
    fn meta_directive_stripping_and_bilingual_splitting_avoid_garbage_and_false_synthesis() {
        let q = "请分别回答以下两个问题：1. 分布式系统 CAP 定理中的 P（分区容错性）是什么意思？ 2. Raft 共识算法中的 Leader Election（领导者选举）是如何触发的？请简洁分点说明。";
        let dag = CausalDagDecomposer::decompose(q);
        assert!(dag.is_compound);
        assert_eq!(dag.nodes.len(), 2);
        assert!(dag.format_directive.is_some());
        assert_eq!(
            dag.nodes[0].normalized_query,
            "分布式系统 CAP 定理中的 P（分区容错性）是什么意思？"
        );
        assert_eq!(
            dag.nodes[1].normalized_query,
            "Raft 共识算法中的 Leader Election（领导者选举）是如何触发的？"
        );
        assert!(!dag.has_blocking_synthesis());
        assert_eq!(dag.coherence_energy, 0.0);

        // Also test Chinese fullwidth parentheses + sequential connectors without false synthesis.
        let q2 = "请帮我解答以下问题：（1）什么是 MVCC？（2）另外，什么是 WAL 日志？";
        let dag2 = CausalDagDecomposer::decompose(q2);
        assert_eq!(dag2.nodes.len(), 2);
        assert_eq!(dag2.nodes[0].normalized_query, "什么是 MVCC？");
        assert_eq!(dag2.nodes[1].normalized_query, "什么是 WAL 日志？");
        assert!(!dag2.has_blocking_synthesis());

        // Intra-clause comparison in node 0 + independent node 1 must NOT trigger Synthesis block.
        let q3 = "1. 对比 HTTP 429 和 503 的区别？ 2. 什么是 Merkle Tree？";
        let dag3 = CausalDagDecomposer::decompose(q3);
        assert_eq!(dag3.nodes.len(), 2);
        assert!(!dag3.has_blocking_synthesis());

        // True cross-clause synthesis MUST be marked Synthesis and blocked by VoI even if all cached.
        let q4 = "1. 解释 CAP 定理中的 P？ 2. 解释 Raft 选举？ 3. 对比以上两者的交互权衡？";
        let dag4 = CausalDagDecomposer::decompose(q4);
        assert!(dag4.has_blocking_synthesis());
        let decision = VoIDeltaRouter::evaluate(&dag4, &[true, true, true], VoIConfig::default());
        assert!(matches!(
            decision,
            VoIDecision::FullBypassWithAtomization { ref reason, .. }
            if reason == "SYNTHESIS_COHERENCE_OBSTRUCTION"
        ));
    }

    #[test]
    fn atomize_handles_markdown_headings_with_nested_subbullets() {
        let q = "1. 什么是 CAP 定理中的 P？ 2. 什么是 Raft Leader Election？";
        let dag = CausalDagDecomposer::decompose(q);
        let full = "### 1. CAP 定理中的 P\n\n网络分区容错。\n1. 节点通信中断\n2. 保持系统可用或一致\n\n### 2. Raft 选举\n\n由选举超时触发。\n1. Follower 超时\n2. 转为 Candidate 发起投票";
        let atoms = atomize_full_response(&dag, full);
        assert_eq!(atoms.len(), 2);
        assert!(atoms[0].1.contains("网络分区容错"));
        assert!(atoms[0].1.contains("节点通信中断"));
        assert!(atoms[1].1.contains("由选举超时触发"));
        assert!(atoms[1].1.contains("转为 Candidate"));
    }
}
