//! Dual-Track Section Store & Local Lightweight Natural Language Decoder.
//!
//! Pairs FHRR continuous phases and TTT latent attractors with verified structured
//! reasoning skeletons, preventing policy threshold or polarity crossings.

use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::core::fhrr::FhrrEncoder;
use crate::core::torus_index::TorusLshHnswIndex;
use crate::domain::{
    current_epoch_ms, DecoderMode, DomainShardId, NumericComparator, QueryGraph, ReasoningSkeleton,
    SlotValue,
};
use crate::pipeline::parser::ParsedSemantics;
use crate::ports::SlmRendererPort;

fn default_entry_namespace() -> String {
    "public::default".to_string()
}

/// Stored Dual-Track entry pairing continuous manifold coordinates with a symbolic skeleton.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DualTrackEntry {
    pub key: String,
    #[serde(default = "default_entry_namespace")]
    pub namespace: String,
    pub domain: DomainShardId,
    pub phase: Vec<f32>,
    #[serde(default)]
    pub bivector: Vec<f32>,
    pub latent: Vec<f32>,
    pub skeleton: ReasoningSkeleton,
    pub numeric_comparator: Option<String>,
    pub numeric_regime: Option<String>,
    pub constraint_signature: String,
}

/// JSON-serializable snapshot for `LocalDualTrackDecoder`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SerializedDualTrackStore {
    pub entries: Vec<DualTrackEntry>,
}

/// Local decoder runtime configuration.
#[derive(Debug, Clone)]
pub struct DecoderConfig {
    pub mode: DecoderMode,
    pub local_slm_base_url: String,
    pub local_slm_model: String,
}

/// Result of matching a local node or global query against Dual-Track sections.
#[derive(Debug, Clone)]
pub struct SkeletonMatch {
    pub entry: Option<DualTrackEntry>,
    pub holo_sim: f64,
    pub latent_sim: f64,
    pub combined_score: f64,
    pub candidates_visited: usize,
}

/// Rendered natural-language response, live slot bindings, and explanation trace.
#[derive(Debug, Clone)]
pub struct RenderedOutput {
    pub text: String,
    pub slots: BTreeMap<String, SlotValue>,
    pub steps: Vec<String>,
}

fn vector_cosine(a: &[f32], b: &[f32]) -> f64 {
    let len = a.len().min(b.len());
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for i in 0..len {
        let av = f64::from(a[i]);
        let bv = f64::from(b[i]);
        dot += av * bv;
        na += av * av;
        nb += bv * bv;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom < 1e-9 {
        0.0
    } else {
        dot / denom
    }
}

/// Map numeric thresholds onto discrete policy regimes so skeleton reuse never crosses a cutoff.
pub fn compute_numeric_regime(sem: &ParsedSemantics) -> Option<String> {
    if let Some(ref distilled) = sem.distilled_regime {
        return Some(distilled.clone());
    }
    let (v, cmp, metric) = (
        sem.numeric_value?,
        sem.numeric_comparator?,
        sem.numeric_metric.as_deref()?,
    );
    let le_lt_eq = matches!(
        cmp,
        NumericComparator::Le | NumericComparator::Lt | NumericComparator::Eq
    );
    let ge_gt_eq = matches!(
        cmp,
        NumericComparator::Ge | NumericComparator::Gt | NumericComparator::Eq
    );

    if sem.domain == DomainShardId::Finance {
        if le_lt_eq && v <= 500.0 {
            return Some("fin_small_le500".into());
        }
        if (cmp == NumericComparator::Gt && v >= 10000.0)
            || (cmp == NumericComparator::Ge && v > 10000.0)
            || (cmp == NumericComparator::Eq && v > 10000.0)
        {
            return Some("fin_large_gt10000".into());
        }
        return Some("fin_mid_500_10000".into());
    }
    if sem.domain == DomainShardId::Subscription {
        return Some(if le_lt_eq && v <= 7.0 {
            "sub_le7d".into()
        } else {
            "sub_gt7d".into()
        });
    }
    if sem.domain == DomainShardId::Devops {
        if metric == "error_rate" {
            return Some(if ge_gt_eq && v >= 0.5 {
                "ops_err_high".into()
            } else {
                "ops_err_safe".into()
            });
        }
        if metric == "latency_ms" {
            return Some(if ge_gt_eq && v >= 100.0 {
                "ops_lat_high".into()
            } else {
                "ops_lat_safe".into()
            });
        }
        if metric == "utilization_pct" {
            return Some(if ge_gt_eq && v >= 80.0 {
                "ops_util_high".into()
            } else {
                "ops_util_safe".into()
            });
        }
        if metric == "qps" {
            return Some(if ge_gt_eq && v >= 5000.0 {
                "ops_qps_high".into()
            } else {
                "ops_qps_safe".into()
            });
        }
    }
    if sem.domain == DomainShardId::Policy && metric == "tenure_years" {
        if le_lt_eq && v < 1.0 {
            return Some("pol_lt1y".into());
        }
        if ge_gt_eq && v >= 10.0 {
            return Some("pol_ge10y".into());
        }
        if ge_gt_eq && v >= 3.0 {
            return Some("pol_ge3y".into());
        }
        return Some("pol_1_3y".into());
    }
    Some(format!("{metric}:{}:{}", cmp.as_str(), v.round()))
}

fn live_template_num_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(<=|>=|<|>|==)\s*\d+(?:\.\d+)?\s*(元|天|ms|%|年|qps)?")
            .expect("valid template substitution regex")
    })
}

/// Dual-Track Section Store and Lightweight Natural Language Decoder backed by
/// a Circular Torus LSH + Multi-Layer HNSW Index.
#[derive(Debug, Clone)]
pub struct LocalDualTrackDecoder {
    entries: BTreeMap<String, DualTrackEntry>,
    torus_index: TorusLshHnswIndex,
    config: DecoderConfig,
}

impl LocalDualTrackDecoder {
    /// Construct an empty Dual-Track decoder with explicit configuration.
    pub fn new(config: DecoderConfig) -> Self {
        Self {
            entries: BTreeMap::new(),
            torus_index: TorusLshHnswIndex::new(),
            config,
        }
    }

    /// Apply partial updates to decoder mode or local SLM endpoint.
    pub fn update_config(&mut self, config: DecoderConfig) {
        self.config = config;
    }

    /// Inspect current decoder runtime settings.
    pub fn config(&self) -> &DecoderConfig {
        &self.config
    }

    /// Total number of Dual-Track skeletons indexed in Ring-LSH + HNSW.
    pub fn total_entries(&self) -> usize {
        self.entries.len()
    }

    /// Number of active exact partition buckets maintained by the Ring-LSH + HNSW index.
    pub fn index_partition_count(&self) -> usize {
        self.torus_index.partition_count()
    }

    fn build_constraint_signature(sem: &ParsedSemantics) -> String {
        let guards = sem
            .param_guards
            .as_ref()
            .map(|g| g.join(","))
            .unwrap_or_default();
        format!(
            "act:{}|ap:{}|sc:{}:{}|pc:{}:{}|em:{}|si:{}|pg:{}|cmp:{}|dp:{}",
            sem.action,
            sem.action_polarity,
            sem.secondary_constraint.as_deref().unwrap_or("none"),
            sem.secondary_polarity,
            sem.precondition.as_deref().unwrap_or("none"),
            sem.precondition_polarity,
            u8::from(sem.emergency_override),
            sem.sub_intent.as_deref().unwrap_or("none"),
            guards,
            u8::from(sem.is_compound),
            sem.distilled_proto_id.as_deref().unwrap_or("none"),
        )
    }

    fn build_partition_key(
        namespace: &str,
        domain: DomainShardId,
        constraint_sig: &str,
        numeric_regime: Option<&str>,
    ) -> String {
        format!(
            "{namespace}|{}|{constraint_sig}|{}",
            domain.as_str(),
            numeric_regime.unwrap_or("none")
        )
    }

    /// Directly insert a pre-constructed `DualTrackEntry` (used by WAL replay and upsert).
    pub fn upsert_entry(&mut self, entry: DualTrackEntry) -> DualTrackEntry {
        let scoped_key = format!("{}::{}", entry.namespace, entry.key);
        let partition_key = Self::build_partition_key(
            &entry.namespace,
            entry.domain,
            &entry.constraint_signature,
            entry.numeric_regime.as_deref(),
        );
        self.torus_index
            .upsert(&scoped_key, &partition_key, &entry.phase);
        self.entries.insert(scoped_key, entry.clone());
        entry
    }

    /// Store or refresh a verified Dual-Track section pairing manifold state with its skeleton.
    #[allow(clippy::too_many_arguments)]
    pub fn upsert_skeleton(
        &mut self,
        namespace: &str,
        key: &str,
        domain: DomainShardId,
        phase: &[f32],
        bivector: &[f32],
        latent: &[f32],
        mut skeleton: ReasoningSkeleton,
        sem: &ParsedSemantics,
    ) -> DualTrackEntry {
        skeleton.updated_at = current_epoch_ms();
        let entry = DualTrackEntry {
            key: key.to_string(),
            namespace: namespace.to_string(),
            domain,
            phase: phase.to_vec(),
            bivector: bivector.to_vec(),
            latent: latent.to_vec(),
            skeleton,
            numeric_comparator: sem.numeric_comparator.map(|c| c.as_str().to_string()),
            numeric_regime: compute_numeric_regime(sem),
            constraint_signature: Self::build_constraint_signature(sem),
        };
        self.upsert_entry(entry)
    }

    /// Match a node/query section strictly guarding namespace isolation, polarity, preconditions,
    /// numeric regimes, and Clifford non-commutative order orientation via Circular Torus LSH + HNSW.
    #[allow(clippy::too_many_arguments)]
    pub fn match_skeleton(
        &self,
        namespace: &str,
        strict_isolation: bool,
        domain: DomainShardId,
        query_phase: &[f32],
        query_bivector: &[f32],
        predicted_latent: &[f32],
        sem: &ParsedSemantics,
    ) -> SkeletonMatch {
        let query_regime = compute_numeric_regime(sem);
        let query_sig = Self::build_constraint_signature(sem);

        let mut best: Option<&DualTrackEntry> = None;
        let mut best_holo = -1.0_f64;
        let mut best_latent = -1.0_f64;
        let mut best_score = -1.0_f64;
        let candidates_visited: usize;

        if strict_isolation {
            let partition_key =
                Self::build_partition_key(namespace, domain, &query_sig, query_regime.as_deref());
            let search =
                self.torus_index
                    .search_lsh_hnsw(query_phase, Some(&partition_key), 12, 24);
            candidates_visited = search.candidates_visited;
            for hit in &search.hits {
                let Some(entry) = self.entries.get(&hit.scoped_key) else {
                    continue;
                };
                let holo_sim = FhrrEncoder::clifford_torus_similarity(
                    query_phase,
                    query_bivector,
                    &entry.phase,
                    &entry.bivector,
                );
                let latent_sim = vector_cosine(predicted_latent, &entry.latent);
                let combined = 0.65 * holo_sim + 0.35 * latent_sim.max(0.0);
                if combined > best_score {
                    best_score = combined;
                    best_holo = holo_sim;
                    best_latent = latent_sim;
                    best = Some(entry);
                }
            }
        } else {
            // Non-isolated public fallback uses global LSH + HNSW top-32 candidate refinement.
            let search = self.torus_index.search_lsh_hnsw(query_phase, None, 32, 32);
            candidates_visited = search.candidates_visited;
            for hit in &search.hits {
                let Some(entry) = self.entries.get(&hit.scoped_key) else {
                    continue;
                };
                if entry.domain != domain
                    || entry.constraint_signature != query_sig
                    || entry.numeric_regime != query_regime
                {
                    continue;
                }
                let holo_sim = FhrrEncoder::clifford_torus_similarity(
                    query_phase,
                    query_bivector,
                    &entry.phase,
                    &entry.bivector,
                );
                let latent_sim = vector_cosine(predicted_latent, &entry.latent);
                let combined = 0.65 * holo_sim + 0.35 * latent_sim.max(0.0);
                if combined > best_score {
                    best_score = combined;
                    best_holo = holo_sim;
                    best_latent = latent_sim;
                    best = Some(entry);
                }
            }
        }

        match best {
            Some(entry) if best_holo >= 0.72 => SkeletonMatch {
                entry: Some(entry.clone()),
                holo_sim: best_holo,
                latent_sim: best_latent,
                combined_score: best_score,
                candidates_visited,
            },
            _ => SkeletonMatch {
                entry: None,
                holo_sim: best_holo.max(0.0),
                latent_sim: best_latent.max(0.0),
                combined_score: best_score.max(0.0),
                candidates_visited,
            },
        }
    }

    /// Detect when a skeleton carries multiple interdependent comparator thresholds whose
    /// naive single-regex substitution would risk contradictory numerical outputs.
    pub fn has_multi_numeric_rewrite_risk(
        &self,
        skel: &ReasoningSkeleton,
        sem: &ParsedSemantics,
    ) -> bool {
        if sem.distilled_proto_id.is_some() {
            return false;
        }
        let Some(live_val) = sem.numeric_value else {
            return false;
        };
        let template_matches = live_template_num_regex()
            .find_iter(&skel.template_text)
            .count();
        if template_matches <= 1 {
            return false;
        }
        match skel.slots.get("liveNumericValue").and_then(|v| v.as_f64()) {
            Some(prev_val) => (prev_val - live_val).abs() > 1e-6,
            None => true,
        }
    }

    /// Count distinct active isolated namespaces stored in Dual-Track memory.
    pub fn active_namespaces(&self) -> usize {
        self.entries
            .values()
            .map(|e| e.namespace.as_str())
            .collect::<std::collections::BTreeSet<_>>()
            .len()
    }

    /// Count stored verified Dual-Track skeletons per domain shard.
    pub fn counts_by_domain(&self) -> BTreeMap<DomainShardId, usize> {
        let mut counts = BTreeMap::new();
        for &d in &DomainShardId::ALL {
            counts.insert(d, 0);
        }
        for entry in self.entries.values() {
            *counts.entry(entry.domain).or_insert(0) += 1;
        }
        counts
    }

    /// Synthesize synchronous skeleton output (`<1ms` pure computation) without external HTTP calls.
    pub fn render_deterministic(
        &self,
        graph: &QueryGraph,
        sem: &ParsedSemantics,
        primary_skeleton: Option<&ReasoningSkeleton>,
        patched_text: Option<&str>,
        repaired_slot_overrides: Option<&BTreeMap<String, SlotValue>>,
    ) -> RenderedOutput {
        if let (Some(patched), None) = (patched_text, primary_skeleton) {
            let mut slots = repaired_slot_overrides.cloned().unwrap_or_default();
            slots.insert("mode".into(), json!("surgical_glued"));
            return RenderedOutput {
                text: patched.to_string(),
                slots,
                steps: vec![
                    "局部拓扑裂缝已由上游神谕补丁钉扎".into(),
                    "经胞腔层热扩散重整后直接合成输出".into(),
                ],
            };
        }

        let Some(skel) = primary_skeleton else {
            let snippet: String = graph.query_text.chars().take(40).collect();
            let mut slots = BTreeMap::new();
            slots.insert("domain".into(), json!(graph.domain.as_str()));
            slots.insert("verified".into(), json!(false));
            return RenderedOutput {
                text: format!(
                    "【本地流形草稿（低置信度）】尚未针对「{snippet}」建立已验证推理骨架。"
                ),
                slots,
                steps: vec!["当前区域尚未完成流形测绘".into()],
            };
        };

        let mut bound_slots = skel.slots.clone();
        if let Some(overrides) = repaired_slot_overrides {
            for (k, v) in overrides {
                bound_slots.insert(k.clone(), v.clone());
            }
        }
        if let Some(val) = sem.numeric_value {
            bound_slots.insert("liveNumericValue".into(), json!(val));
        }
        if let Some(cmp) = sem.numeric_comparator {
            bound_slots.insert("liveComparator".into(), json!(cmp.as_str()));
        }
        bound_slots.insert("liveEntity".into(), json!(sem.entity));

        let mut rendered = patched_text.unwrap_or(&skel.template_text).to_string();
        if patched_text.is_none() && sem.distilled_proto_id.is_none() {
            if let (Some(val), Some(cmp)) = (sem.numeric_value, sem.numeric_comparator) {
                let unit_str = sem.numeric_unit.as_deref().unwrap_or(
                    if sem.domain == DomainShardId::Finance {
                        "元"
                    } else {
                        ""
                    },
                );
                let replacement = if unit_str.is_empty() {
                    format!("{} {val}", cmp.as_str())
                } else {
                    format!("{} {val} {unit_str}", cmp.as_str())
                };
                rendered = live_template_num_regex()
                    .replace(&rendered, replacement.as_str())
                    .into_owned();
            }
        }

        RenderedOutput {
            text: rendered,
            slots: bound_slots,
            steps: skel.reasoning_steps.clone(),
        }
    }

    /// Optionally polish a deterministically rendered output via external 1B-3B SLM HTTP endpoint.
    /// Runs completely lock-free without holding any reference to `LocalDualTrackDecoder`.
    pub async fn polish_rendered_output(
        config: &DecoderConfig,
        slm: &Arc<dyn SlmRendererPort>,
        query_text: &str,
        has_skeleton: bool,
        mut out: RenderedOutput,
    ) -> RenderedOutput {
        if has_skeleton
            && config.mode == DecoderMode::LocalSlm
            && !config.local_slm_base_url.trim().is_empty()
        {
            let slots_json = serde_json::to_string(&out.slots).unwrap_or_else(|_| "{}".into());
            if let Some(polished) = slm
                .polish(
                    &config.local_slm_base_url,
                    &config.local_slm_model,
                    query_text,
                    &out.text,
                    &slots_json,
                )
                .await
            {
                out.text = polished;
            }
        }
        out
    }

    /// Render output and optionally polish prose via an external local 1B-3B SLM HTTP endpoint.
    pub async fn render(
        &self,
        graph: &QueryGraph,
        sem: &ParsedSemantics,
        primary_skeleton: Option<&ReasoningSkeleton>,
        patched_text: Option<&str>,
        repaired_slot_overrides: Option<&BTreeMap<String, SlotValue>>,
        slm: &Arc<dyn SlmRendererPort>,
    ) -> RenderedOutput {
        let out = self.render_deterministic(
            graph,
            sem,
            primary_skeleton,
            patched_text,
            repaired_slot_overrides,
        );
        Self::polish_rendered_output(
            &self.config,
            slm,
            &graph.query_text,
            primary_skeleton.is_some(),
            out,
        )
        .await
    }

    /// Clear all stored skeletons and rebuild an empty Ring-LSH + HNSW index.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.torus_index.clear();
    }

    /// Snapshot Dual-Track skeletons for checkpoint persistence.
    pub fn serialize(&self) -> SerializedDualTrackStore {
        SerializedDualTrackStore {
            entries: self.entries.values().cloned().collect(),
        }
    }

    /// Restore Dual-Track skeletons from checkpoint snapshot and rebuild Ring-LSH + HNSW index.
    pub fn deserialize(data: SerializedDualTrackStore, config: DecoderConfig) -> Self {
        let mut dec = Self::new(config);
        for item in data.entries {
            dec.upsert_entry(item);
        }
        dec
    }
}
