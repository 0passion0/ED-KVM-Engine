//! Dual-Track Low-Entropy Fusion Engine for Causal DAG Partial Hits.
//!
//! - Constructs compact delta prompts containing ONLY `V_miss` sub-questions plus read-only
//!   evidence anchors `y_u` from cached `CorefPremise` predecessors, explicitly instructing the
//!   upstream model NOT to repeat already-cached answers (maximizing Output Token savings).
//! - Performs deterministic zero-LLM-cost structured alignment for independent sub-questions
//!   (compatible with OpenAI SSE chunk streaming), with optional 1-pass SLM prose stitching.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use regex::Regex;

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

        // Collect strictly needed read-only evidence anchors from cached predecessors.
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
            lines.push(
                "[Read-Only Verified Context Anchors — DO NOT repeat these in your output]:"
                    .to_string(),
            );
            for (pred_id, ans) in injected_anchors {
                let q = dag
                    .nodes
                    .get(pred_id)
                    .map(|n| n.normalized_query.as_str())
                    .unwrap_or("");
                lines.push(format!(
                    "- Anchor #{}: Q=\"{q}\" => A=\"{ans}\"",
                    pred_id + 1
                ));
            }
            lines.push(String::new());
        }

        if miss_nodes.len() == 1 {
            if let Some(node) = dag.nodes.get(miss_nodes[0]) {
                if lines.is_empty() {
                    return node.normalized_query.clone();
                }
                lines.push("Answer ONLY the following unanswered question concisely:".to_string());
                lines.push(node.normalized_query.clone());
                return lines.join("\n");
            }
        }

        lines.push(
            "Answer ONLY the following numbered sub-questions (do not repeat any cached anchors above), preserving numbering:"
                .to_string(),
        );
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

        // Split numbered lines `1. ... 2. ...`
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

        // Paragraph fallback.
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

        // Safe fallback: attach combined delta response to first missed node so zero information is lost.
        out.insert(miss_nodes[0], trimmed.to_string());
        out
    }

    /// Strip redundant conversational filler openers ("好的，下面为你解释…", "Sure, here is...")
    /// when assembling multiple independent answers so the merged output reads naturally.
    fn strip_redundant_opener(ans: &str) -> String {
        static OPENER_RE: OnceLock<Regex> = OnceLock::new();
        let re = OPENER_RE.get_or_init(|| {
            Regex::new(
                r"(?i)^(?:(?:好的|当然|没问题|明白了|您好|你好)[，,！!。:\s]*(?:(?:下面|以下|接下来|现在)?(?:为您|为你|帮你|我来)?(?:简要|简单)?(?:解释|解答|回答|介绍|说明)(?:一下)?[：:。\n]+)?|^(?:sure|certainly|of\s+course|happy\s+to\s+help)[,!.\s]*(?:here\s+(?:is|are)\s+(?:a\s+)?(?:brief\s+)?(?:explanation|answer|overview)[^:\n]*[:.\n]+)?)",
            )
            .expect("valid opener strip regex")
        });
        let trimmed = ans.trim();
        let replaced = re.replace(trimmed, "");
        let stripped = replaced.trim();
        if stripped.chars().count() >= 10 {
            stripped.to_string()
        } else {
            trimmed.to_string()
        }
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
                    let clean = Self::strip_redundant_opener(ans);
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
            // Avoid duplicating a top-level heading if the cached answer already begins with one.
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
        let dag = CausalDagDecomposer::decompose(
            "1. Who founded SpaceX? 2. Based on that, where was he born?",
        );
        let mut cached = BTreeMap::new();
        cached.insert(0, "Elon Musk founded SpaceX.".to_string());

        let prompt = DualTrackFusionEngine::build_delta_prompt(&dag, &cached, &[1]);
        assert!(prompt.contains("Anchor #1"));
        assert!(prompt.contains("Elon Musk"));
        assert!(prompt.contains("DO NOT repeat"));
        assert!(prompt.contains("where was he born"));

        let mut resolved = cached;
        resolved.insert(1, "Pretoria, South Africa.".to_string());
        let fused = DualTrackFusionEngine::fuse_deterministic(&dag, &resolved, 1, 1);
        assert!(fused.text.contains("1. Elon Musk founded SpaceX."));
        assert!(fused.text.contains("2. Pretoria, South Africa."));
    }
}
