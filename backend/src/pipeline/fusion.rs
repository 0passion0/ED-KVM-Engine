//! Phase 6 Zero-Lexicon Dual-Track Fusion Engine for Causal DAG Partial Hits (`fusion.rs`).
//!
//! - Builds minimal delta prompts containing ONLY `V_miss` sub-questions plus read-only
//!   evidence anchors `y_u` from cached `CorefPremise` predecessors.
//! - Deterministically aligns resolved node outputs in original DAG order with zero hardcoded
//!   conversational-opener word lists and zero extra LLM cost.

use std::collections::BTreeMap;

use crate::pipeline::dag::CausalQueryDag;
use crate::ports::SlmRendererPort;

/// Result of fusing cached hit answers `H` and upstream delta answers `M`.
#[derive(Debug, Clone)]
pub struct FusedAnswer {
    pub text: String,
    pub used_slm_stitch: bool,
    pub cached_node_count: usize,
    pub delta_node_count: usize,
}

/// Dual-Track fusion engine combining cached atomic outputs with delta upstream completions.
pub struct DualTrackFusionEngine;

impl DualTrackFusionEngine {
    /// Build a minimal delta prompt for `miss_nodes`, injecting read-only cached answers `y_u`
    /// only when a `CorefPremise` edge links cached node `u` to missed node `v`.
    pub fn build_delta_prompt(
        dag: &CausalQueryDag,
        cached_answers: &BTreeMap<usize, String>,
        miss_nodes: &[usize],
    ) -> String {
        let mut lines = Vec::new();

        let mut injected_anchors: Vec<(usize, &str)> = Vec::new();
        for &m in miss_nodes {
            for pred in dag.premise_predecessors(m) {
                if let Some(ans) = cached_answers.get(&pred) {
                    if !injected_anchors.iter().any(|(id, _)| *id == pred) {
                        injected_anchors.push((pred, ans.as_str()));
                    }
                }
            }
        }

        if !injected_anchors.is_empty() {
            lines.push("[Read-Only Context Anchors]:".to_string());
            for (pred_id, ans) in injected_anchors {
                let q = dag
                    .nodes
                    .get(pred_id)
                    .map(|n| n.normalized_query.as_str())
                    .unwrap_or("");
                lines.push(format!("- #{}: Q=\"{q}\" => A=\"{ans}\"", pred_id + 1));
            }
            lines.push(String::new());
        }

        if miss_nodes.len() == 1 {
            if let Some(node) = dag.nodes.get(miss_nodes[0]) {
                if lines.is_empty() {
                    return node.normalized_query.clone();
                }
                lines.push(node.normalized_query.clone());
                return lines.join("\n");
            }
        }

        for (pos, &node_id) in miss_nodes.iter().enumerate() {
            if let Some(node) = dag.nodes.get(node_id) {
                lines.push(format!("{}. {}", pos + 1, node.normalized_query));
            }
        }
        lines.join("\n")
    }

    /// Parse a multi-item delta upstream response back into per-node atomic answers.
    pub fn split_delta_response(miss_nodes: &[usize], delta_text: &str) -> BTreeMap<usize, String> {
        let mut out = BTreeMap::new();
        let trimmed = delta_text.trim();
        if miss_nodes.is_empty() || trimmed.is_empty() {
            return out;
        }
        if miss_nodes.len() == 1 {
            out.insert(miss_nodes[0], trimmed.to_string());
            return out;
        }

        let mut current_idx: Option<usize> = None;
        let mut buckets: Vec<String> = vec![String::new(); miss_nodes.len()];
        for line in trimmed.lines() {
            let l = line.trim();
            if l.is_empty() {
                continue;
            }
            let mut matched_new = false;
            for (k, bucket) in buckets.iter_mut().enumerate() {
                let prefix_dot = format!("{}.", k + 1);
                let prefix_paren = format!("{})", k + 1);
                let prefix_cn = format!("{}、", k + 1);
                if let Some(rest) = l
                    .strip_prefix(&prefix_dot)
                    .or_else(|| l.strip_prefix(&prefix_paren))
                    .or_else(|| l.strip_prefix(&prefix_cn))
                {
                    current_idx = Some(k);
                    bucket.push_str(rest.trim());
                    matched_new = true;
                    break;
                }
            }
            if !matched_new {
                if let Some(k) = current_idx {
                    if !buckets[k].is_empty() {
                        buckets[k].push(' ');
                    }
                    buckets[k].push_str(l);
                }
            }
        }

        if buckets.iter().all(|b| !b.is_empty()) {
            for (k, &node_id) in miss_nodes.iter().enumerate() {
                out.insert(node_id, buckets[k].clone());
            }
            return out;
        }

        let paras: Vec<&str> = trimmed
            .split("\n\n")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if paras.len() == miss_nodes.len() {
            for (k, &node_id) in miss_nodes.iter().enumerate() {
                out.insert(node_id, paras[k].to_string());
            }
            return out;
        }

        out.insert(miss_nodes[0], trimmed.to_string());
        out
    }

    fn clean_topic_heading(raw_query: &str) -> String {
        let mut s = raw_query
            .trim()
            .trim_end_matches(['?', '？', '.', '。', ':', '：'])
            .trim()
            .to_string();
        if s.chars().count() > 54 {
            s = s.chars().take(54).collect::<String>() + "...";
        }
        s
    }

    /// Deterministically stitch resolved answers in original DAG node order (zero extra LLM cost).
    pub fn fuse_deterministic(
        dag: &CausalQueryDag,
        resolved_answers: &BTreeMap<usize, String>,
        cached_node_count: usize,
        delta_node_count: usize,
    ) -> FusedAnswer {
        if dag.nodes.len() == 1 {
            let text = resolved_answers.get(&0).cloned().unwrap_or_default();
            return FusedAnswer {
                text,
                used_slm_stitch: false,
                cached_node_count,
                delta_node_count,
            };
        }

        let cleaned_entries: Vec<(&crate::pipeline::dag::CausalDagNode, String)> = dag
            .nodes
            .iter()
            .filter_map(|node| {
                resolved_answers.get(&node.id).and_then(|ans| {
                    let clean = ans.trim().to_string();
                    if clean.is_empty() {
                        None
                    } else {
                        Some((node, clean))
                    }
                })
            })
            .collect();

        let all_compact_single_line = cleaned_entries.iter().all(|(_, text)| {
            !text.contains('\n') && text.chars().count() <= 100 && !text.starts_with('#')
        });

        if all_compact_single_line {
            let parts: Vec<String> = cleaned_entries
                .into_iter()
                .map(|(node, clean)| format!("{}. {}", node.id + 1, clean))
                .collect();
            return FusedAnswer {
                text: parts.join("\n"),
                used_slm_stitch: false,
                cached_node_count,
                delta_node_count,
            };
        }

        let mut sections = Vec::with_capacity(cleaned_entries.len());
        for (node, clean) in cleaned_entries {
            let heading = Self::clean_topic_heading(&node.normalized_query);
            let body = if clean.starts_with('#') {
                clean
            } else {
                format!("### {}. {}\n\n{}", node.id + 1, heading, clean)
            };
            sections.push(body);
        }

        FusedAnswer {
            text: sections.join("\n\n---\n\n"),
            used_slm_stitch: false,
            cached_node_count,
            delta_node_count,
        }
    }

    /// Optionally perform a 1-pass lightweight SLM stitch when `slm_base_url` is configured
    /// and coherence energy indicates cross-clause narrative smoothing is helpful.
    pub async fn fuse_with_optional_slm(
        dag: &CausalQueryDag,
        resolved_answers: &BTreeMap<usize, String>,
        cached_node_count: usize,
        delta_node_count: usize,
        slm: Option<&dyn SlmRendererPort>,
        slm_base_url: &str,
        slm_model: &str,
    ) -> FusedAnswer {
        let base =
            Self::fuse_deterministic(dag, resolved_answers, cached_node_count, delta_node_count);
        if dag.coherence_energy > 0.1 && !slm_base_url.trim().is_empty() {
            if let Some(renderer) = slm {
                if let Some(polished) = renderer
                    .polish(
                        slm_base_url,
                        slm_model,
                        &dag.original_query,
                        &base.text,
                        "{}",
                    )
                    .await
                {
                    if !polished.trim().is_empty() {
                        return FusedAnswer {
                            text: polished,
                            used_slm_stitch: true,
                            cached_node_count,
                            delta_node_count,
                        };
                    }
                }
            }
        }
        base
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::dag::CausalDagDecomposer;

    #[test]
    fn delta_prompt_injects_only_needed_coref_anchor_and_fuses_in_order() {
        let dag = CausalDagDecomposer::decompose("1. Who founded SpaceX? 2. Where was #1 born?");
        let mut cached = BTreeMap::new();
        cached.insert(0, "Elon Musk founded SpaceX.".to_string());

        let prompt = DualTrackFusionEngine::build_delta_prompt(&dag, &cached, &[1]);
        assert!(prompt.contains("#1"));
        assert!(prompt.contains("Elon Musk"));
        assert!(prompt.contains("Where was #1 born"));

        let mut resolved = cached;
        resolved.insert(1, "Pretoria, South Africa.".to_string());
        let fused = DualTrackFusionEngine::fuse_deterministic(&dag, &resolved, 1, 1);
        assert!(fused.text.contains("1. Elon Musk founded SpaceX."));
        assert!(fused.text.contains("2. Pretoria, South Africa."));
    }
}
