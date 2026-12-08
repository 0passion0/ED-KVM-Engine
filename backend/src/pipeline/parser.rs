//! Zero-Lexicon Structural Query Parser, Subproblem Topology Graph Builder, Gap Patch Compiler,
//! and Dual-Track Target Latent Encoder (Phase 6).
//!
//! Contains ZERO hardcoded natural-language word tables, synonym rules, domain keyword lists,
//! or stopword tables. Operates purely on Unicode math/number primitives and character n-grams.

use std::collections::{BTreeMap, BTreeSet};

use crate::core::fhrr::{fnv1a32, Mulberry32};
use crate::domain::{
    Clause, DomainShardId, EdgeType, EncodingMode, NumericComparator, QueryGraph, SheafEdge,
    SubtaskNode,
};
use crate::pipeline::neuro_symbolic::{
    extract_neuro_symbolic_frame_hybrid, OnlinePrototypeDistiller,
};
use crate::pipeline::subword_math::extract_math_signature;
use crate::ports::DenseEmbedderPort;

/// Weighted atomic token extracted purely from Unicode structure (zero lexicons).
#[derive(Debug, Clone, PartialEq)]
pub struct TopicAtom {
    pub token: String,
    pub weight: f64,
}

/// Extracted structural frame with zero natural-language keyword dependencies.
#[derive(Debug, Clone)]
pub struct ParsedSemantics {
    pub domain: DomainShardId,
    pub action: String,
    pub action_polarity: u8,
    pub entity: String,
    pub secondary_constraint: Option<String>,
    pub secondary_polarity: u8,
    pub numeric_metric: Option<String>,
    pub numeric_comparator: Option<NumericComparator>,
    pub numeric_value: Option<f64>,
    pub numeric_unit: Option<String>,
    pub precondition: Option<String>,
    pub precondition_polarity: u8,
    pub emergency_override: bool,
    pub extra_flags: Vec<String>,
    pub topic_atoms: Option<Vec<TopicAtom>>,
    pub sub_intent: Option<String>,
    pub param_guards: Option<Vec<String>>,
    pub is_compound: bool,
    pub is_tech_qa: bool,
    pub distilled_proto_id: Option<String>,
    pub distilled_regime: Option<String>,
    pub zero_shot_clauses: Option<Vec<Clause>>,
    pub causal_step_count: usize,
}

/// Extract language-agnostic structural atoms (ASCII tokens + Unicode character bigrams)
/// with zero natural-language stopword or synonym tables.
fn extract_structural_topic_atoms(raw: &str) -> Vec<TopicAtom> {
    let mut atoms: BTreeMap<String, f64> = BTreeMap::new();
    let mut ascii_buf = String::new();
    let mut non_ascii: Vec<char> = Vec::new();

    let flush_ascii = |buf: &mut String, map: &mut BTreeMap<String, f64>| {
        if buf.len() >= 2 && !buf.chars().all(|c| c.is_ascii_digit()) {
            let entry = map.entry(format!("term:{buf}")).or_insert(0.0);
            if 2.0 > *entry {
                *entry = 2.0;
            }
        }
        buf.clear();
    };

    let flush_non_ascii = |seg: &mut Vec<char>, map: &mut BTreeMap<String, f64>| {
        for w in seg.windows(2) {
            let bg: String = w.iter().collect();
            let entry = map.entry(format!("u2:{bg}")).or_insert(0.0);
            if 1.8 > *entry {
                *entry = 1.8;
            }
        }
        if seg.len() == 1 {
            let entry = map.entry(format!("u1:{}", seg[0])).or_insert(0.0);
            if 1.0 > *entry {
                *entry = 1.0;
            }
        }
        seg.clear();
    };

    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            if !non_ascii.is_empty() {
                flush_non_ascii(&mut non_ascii, &mut atoms);
            }
            ascii_buf.push(ch.to_ascii_lowercase());
        } else if ch.is_alphabetic() {
            if !ascii_buf.is_empty() {
                flush_ascii(&mut ascii_buf, &mut atoms);
            }
            non_ascii.push(ch);
        } else {
            if !ascii_buf.is_empty() {
                flush_ascii(&mut ascii_buf, &mut atoms);
            }
            if !non_ascii.is_empty() {
                flush_non_ascii(&mut non_ascii, &mut atoms);
            }
        }
    }
    if !ascii_buf.is_empty() {
        flush_ascii(&mut ascii_buf, &mut atoms);
    }
    if !non_ascii.is_empty() {
        flush_non_ascii(&mut non_ascii, &mut atoms);
    }

    if atoms.is_empty() {
        let clean: String = raw
            .chars()
            .filter(|c| !c.is_whitespace())
            .take(24)
            .collect();
        let fallback = if clean.is_empty() {
            "general_topic".to_string()
        } else {
            clean
        };
        atoms.insert(format!("raw:{fallback}"), 2.0);
    }

    atoms
        .into_iter()
        .take(32)
        .map(|(token, weight)| TopicAtom { token, weight })
        .collect()
}

/// Zero-Lexicon Structural Query Parser projecting queries onto vertex stalks & graphs.
#[derive(Debug, Clone)]
pub struct QueryParser {
    pub stalk_dim: usize,
}

impl QueryParser {
    /// Construct a parser projecting onto `stalk_dim`-dimensional vertex stalks.
    pub fn new(stalk_dim: usize) -> Self {
        Self { stalk_dim }
    }

    /// Extract pure structural & math-literal frame with ZERO natural-language lexicons.
    pub fn extract_semantics(&self, query_text: &str) -> ParsedSemantics {
        let raw = query_text.trim();
        let atoms = extract_structural_topic_atoms(raw);
        let math_sig = extract_math_signature(raw);

        let numeric_value = math_sig.numbers.first().and_then(|s| s.parse::<f64>().ok());
        let numeric_comparator = if numeric_value.is_some() {
            let cmp = if math_sig.math_operators.iter().any(|o| o == "<=") {
                NumericComparator::Le
            } else if math_sig.math_operators.iter().any(|o| o == ">=") {
                NumericComparator::Ge
            } else if math_sig.math_operators.iter().any(|o| o == "<") {
                NumericComparator::Lt
            } else if math_sig.math_operators.iter().any(|o| o == ">") {
                NumericComparator::Gt
            } else {
                NumericComparator::Eq
            };
            Some(cmp)
        } else {
            None
        };
        let numeric_metric = numeric_value.map(|_| "scalar".to_string());
        let numeric_unit = if math_sig.math_operators.iter().any(|o| o == "%") {
            Some("%".to_string())
        } else {
            None
        };

        let entity_tokens: Vec<String> = atoms.iter().take(6).map(|a| a.token.clone()).collect();
        let entity = if entity_tokens.is_empty() {
            "general".to_string()
        } else {
            entity_tokens.join("+")
        };

        let param_guards: Vec<String> = math_sig
            .numbers
            .iter()
            .map(|n| format!("num:{n}"))
            .chain(math_sig.math_operators.iter().map(|op| format!("op:{op}")))
            .collect();

        ParsedSemantics {
            domain: DomainShardId::General,
            action: "info_query".to_string(),
            action_polarity: 0,
            entity,
            secondary_constraint: None,
            secondary_polarity: 0,
            numeric_metric,
            numeric_comparator,
            numeric_value,
            numeric_unit,
            precondition: None,
            precondition_polarity: 0,
            emergency_override: false,
            extra_flags: param_guards.clone(),
            topic_atoms: Some(atoms),
            sub_intent: None,
            param_guards: if param_guards.is_empty() {
                None
            } else {
                Some(param_guards)
            },
            is_compound: false,
            is_tech_qa: false,
            distilled_proto_id: None,
            distilled_regime: None,
            zero_shot_clauses: None,
            causal_step_count: 0,
        }
    }

    /// Build subproblem topology graph `G = (V, E)` and FHRR clauses for a query.
    pub fn decompose(&self, query_text: &str) -> (QueryGraph, ParsedSemantics) {
        self.decompose_with_distiller(query_text, None)
    }

    /// Build subproblem topology graph `G = (V, E)` using optional Online Prototype Distiller.
    pub fn decompose_with_distiller(
        &self,
        query_text: &str,
        distiller: Option<&OnlinePrototypeDistiller>,
    ) -> (QueryGraph, ParsedSemantics) {
        self.decompose_with_hybrid(
            query_text,
            distiller,
            None,
            None,
            EncodingMode::HybridDenseSymbolic,
        )
    }

    /// Build subproblem topology graph `G = (V, E)` with explicit encoding mode and optional embedder.
    pub fn decompose_with_hybrid(
        &self,
        query_text: &str,
        distiller: Option<&OnlinePrototypeDistiller>,
        embedder: Option<&dyn DenseEmbedderPort>,
        precomputed_dense: Option<&[f32]>,
        encoding_mode: EncodingMode,
    ) -> (QueryGraph, ParsedSemantics) {
        let mut sem = self.extract_semantics(query_text);

        if let Some(dist) = distiller {
            let frame = extract_neuro_symbolic_frame_hybrid(
                query_text,
                dist.fhrr_dim,
                precomputed_dense,
                embedder,
            );
            if let Some(ref num) = frame.numeric {
                sem.numeric_value = Some(num.value);
                sem.numeric_comparator = Some(num.comparator);
                sem.numeric_unit = Some(num.unit.clone());
                sem.numeric_metric = Some(format!("zs_metric:{}", num.unit));
            }
            if let Some(pm) = dist.match_prototype_with_mode(&frame, encoding_mode, embedder) {
                sem.distilled_proto_id = Some(pm.proto_id.clone());
                sem.distilled_regime = pm.distilled_regime.clone();
                sem.action = format!("zs::{}", pm.proto_id);
                sem.entity = pm.proto_id.clone();
                if frame.numeric_count <= 1 {
                    sem.param_guards = None;
                }
                sem.causal_step_count = pm.aligned_causal_steps.len();
                sem.zero_shot_clauses = Some(pm.aligned_anchor_clauses);
            }
        }

        let mut nodes = Vec::new();
        let mut edges = Vec::new();
        let mut global_clauses = Vec::new();

        let node0_clauses = if let Some(zs_clauses) = &sem.zero_shot_clauses {
            let mut c = vec![Clause {
                role: "domain".into(),
                value: sem.domain.as_str().into(),
                polarity: 0,
                weight: 0.25,
                numeric_value: None,
                comparator: None,
            }];
            c.extend(zs_clauses.iter().cloned());
            c
        } else if let Some(atoms) = &sem.topic_atoms {
            if !atoms.is_empty() {
                let mut c = vec![
                    Clause {
                        role: "domain".into(),
                        value: sem.domain.as_str().into(),
                        polarity: 0,
                        weight: 0.25,
                        numeric_value: None,
                        comparator: None,
                    },
                    Clause {
                        role: "action".into(),
                        value: sem.action.clone(),
                        polarity: sem.action_polarity,
                        weight: 0.65,
                        numeric_value: None,
                        comparator: None,
                    },
                ];
                for atom in atoms {
                    c.push(Clause {
                        role: "topic_atom".into(),
                        value: atom.token.clone(),
                        polarity: sem.action_polarity,
                        weight: atom.weight,
                        numeric_value: None,
                        comparator: None,
                    });
                }
                c
            } else {
                Self::default_node0_clauses(&sem)
            }
        } else {
            Self::default_node0_clauses(&sem)
        };

        let node0_key = format!(
            "{}:{}:p{}:{}",
            sem.domain.as_str(),
            sem.action,
            sem.action_polarity,
            sem.entity
        );
        nodes.push(SubtaskNode {
            id: 0,
            label: format!("{} -> {}", sem.action, sem.entity),
            domain: sem.domain,
            clauses: node0_clauses.clone(),
            canonical_key: node0_key,
        });
        global_clauses.extend(node0_clauses);

        if let (Some(val), Some(cmp), Some(metric)) = (
            sem.numeric_value,
            sem.numeric_comparator,
            sem.numeric_metric.as_ref(),
        ) {
            let num_clause = if let Some(ref reg) = sem.distilled_regime {
                Clause {
                    role: "numeric_bound".into(),
                    value: reg.clone(),
                    polarity: 0,
                    weight: 2.2,
                    numeric_value: None,
                    comparator: None,
                }
            } else {
                Clause {
                    role: "numeric_bound".into(),
                    value: metric.clone(),
                    polarity: 0,
                    weight: 2.4,
                    numeric_value: Some(val),
                    comparator: Some(cmp),
                }
            };
            let node1_clauses = vec![
                Clause {
                    role: "domain".into(),
                    value: sem.domain.as_str().into(),
                    polarity: 0,
                    weight: 0.6,
                    numeric_value: None,
                    comparator: None,
                },
                Clause {
                    role: "entity".into(),
                    value: sem.entity.clone(),
                    polarity: 0,
                    weight: 0.8,
                    numeric_value: None,
                    comparator: None,
                },
                num_clause.clone(),
            ];
            let node1_canonical_key = if let Some(ref reg) = sem.distilled_regime {
                format!("{}:num_regime:{reg}", sem.domain.as_str())
            } else {
                format!(
                    "{}:num:{metric}:{}:{val}",
                    sem.domain.as_str(),
                    cmp.as_str()
                )
            };
            nodes.push(SubtaskNode {
                id: 1,
                label: format!(
                    "Bound: {metric} {} {val}{}",
                    cmp.as_str(),
                    sem.numeric_unit.as_deref().unwrap_or("")
                ),
                domain: sem.domain,
                clauses: node1_clauses,
                canonical_key: node1_canonical_key,
            });
            global_clauses.push(num_clause);
            edges.push(SheafEdge {
                id: "e_0_1_num".into(),
                u: 0,
                v: 1,
                edge_type: EdgeType::NumericBound,
                label: format!("{metric} {} {val}", cmp.as_str()),
                constraint_expr: format!("{metric}{}{val}", cmp.as_str()),
            });
        }

        let intent_signature = nodes
            .iter()
            .map(|n| n.canonical_key.as_str())
            .collect::<Vec<_>>()
            .join("|");

        let graph = QueryGraph {
            query_text: query_text.to_string(),
            domain: sem.domain,
            nodes,
            edges,
            global_clauses,
            intent_signature,
        };

        (graph, sem)
    }

    fn default_node0_clauses(sem: &ParsedSemantics) -> Vec<Clause> {
        vec![
            Clause {
                role: "domain".into(),
                value: sem.domain.as_str().into(),
                polarity: 0,
                weight: 0.7,
                numeric_value: None,
                comparator: None,
            },
            Clause {
                role: "action".into(),
                value: sem.action.clone(),
                polarity: sem.action_polarity,
                weight: 2.2,
                numeric_value: None,
                comparator: None,
            },
            Clause {
                role: "entity".into(),
                value: sem.entity.clone(),
                polarity: 0,
                weight: 1.2,
                numeric_value: None,
                comparator: None,
            },
        ]
    }

    /// Compile conflicted gap edges `E_gap` into a minimal surgical patch subquery `x_patch`.
    pub fn compile_gap_subquery(
        &self,
        graph: &QueryGraph,
        gap_edges: &[SheafEdge],
    ) -> (String, Vec<usize>) {
        let mut gap_nodes = BTreeSet::new();
        let mut exprs = Vec::with_capacity(gap_edges.len());
        for e in gap_edges {
            gap_nodes.insert(e.u);
            gap_nodes.insert(e.v);
            exprs.push(format!("[{}] {}", e.edge_type.as_str(), e.label));
        }
        let patch_query = format!(
            "[SURGICAL_PATCH domain={}] Resolve boundary conflict ({}): {}",
            graph.domain.as_str(),
            exprs.join(", "),
            graph.query_text
        );
        (patch_query, gap_nodes.into_iter().collect())
    }

    /// Encode a verified Oracle outcome into a continuous target stalk vector `v_u^* in R^{stalk_dim}`.
    pub fn encode_target_stalk(
        &self,
        conclusion_code: &str,
        node_canonical_key: &str,
        sem: &ParsedSemantics,
    ) -> Vec<f32> {
        let mut vec = vec![0.0_f32; self.stalk_dim];
        let block = self.stalk_dim / 4;

        let mut rng0 = Mulberry32::new(fnv1a32(&format!(
            "sub_num::{conclusion_code}::{}::{}",
            sem.numeric_metric.as_deref().unwrap_or("none"),
            sem.numeric_comparator.map(|c| c.as_str()).unwrap_or("eq")
        )));
        for item in vec.iter_mut().take(block) {
            *item = ((rng0.next_f64() * 2.0 - 1.0) * 0.85) as f32;
        }

        let mut rng1 = Mulberry32::new(fnv1a32(&format!(
            "sub_neg::{conclusion_code}::p{}::sp{}",
            sem.action_polarity, sem.secondary_polarity
        )));
        for item in vec.iter_mut().take(2 * block).skip(block) {
            *item = ((rng1.next_f64() * 2.0 - 1.0) * 0.85) as f32;
        }

        let mut rng2 = Mulberry32::new(fnv1a32(&format!(
            "sub_cau::{conclusion_code}::{}::pp{}",
            sem.precondition.as_deref().unwrap_or("none"),
            sem.precondition_polarity
        )));
        for item in vec.iter_mut().take(3 * block).skip(2 * block) {
            *item = ((rng2.next_f64() * 2.0 - 1.0) * 0.85) as f32;
        }

        let mut rng3 = Mulberry32::new(fnv1a32(&format!(
            "sub_ent::{}::{}::{conclusion_code}",
            sem.domain.as_str(),
            sem.entity
        )));
        let mut noise_rng = Mulberry32::new(fnv1a32(node_canonical_key));
        for item in vec.iter_mut().skip(3 * block) {
            *item = ((rng3.next_f64() * 2.0 - 1.0) * 0.8
                + (noise_rng.next_f64() * 2.0 - 1.0) * 0.08) as f32;
        }

        vec
    }
}
