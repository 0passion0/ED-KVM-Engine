//! Circular Torus LSH + Hierarchical Navigable Small-World (HNSW) Index.
//!
//! Replaces O(N) brute-force skeleton scanning over the complex unit torus T^D with:
//!   1. Algebraic Torus Embedding: theta in [-pi, pi)^D -> (cos theta, sin theta) in S^{2D-1},
//!      eliminating phase wrap-around discontinuities while keeping exact torus similarity:
//!      (1/D) * sum_j (cos a_j cos b_j + sin a_j sin b_j) == (1/D) * sum_j cos(a_j - b_j).
//!   2. Multi-Table Circular Torus LSH (L=6 tables x K=8 SimHash hyperplanes) for O(1) entry seeds.
//!   3. Multi-Layer HNSW Small-World Graph (M=12, M0=20) for sub-linear O(log N) greedy + beam search.
//!   4. O(1) Partition Inverted Index for strict `(namespace, domain, constraint, regime)` routing.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashSet};

use crate::core::fhrr::{fnv1a32, Mulberry32};

const LSH_TABLES: usize = 8;
const LSH_BITS: usize = 8;
const LSH_TAPS_PER_BIT: usize = 24;
const HNSW_M: usize = 8;
const HNSW_M0: usize = 12;
const HNSW_MAX_LEVEL: usize = 4;
const HNSW_EF_CONSTRUCTION: usize = 24;

#[derive(Debug, Clone)]
struct IndexedNode {
    scoped_key: String,
    partition_key: String,
    /// Precomputed `[cos(theta_0), sin(theta_0), ...]` for exact wrap-free torus dot products.
    unit_xy: Vec<f32>,
    dim: usize,
    level: usize,
    /// Adjacency lists per layer `0..=level`.
    neighbors: Vec<Vec<usize>>,
}

#[derive(Debug, Clone, Copy)]
struct HeapCandidate {
    sim: f64,
    id: usize,
}

impl PartialEq for HeapCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id && self.sim.to_bits() == other.sim.to_bits()
    }
}

impl Eq for HeapCandidate {}

impl PartialOrd for HeapCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.sim
            .partial_cmp(&other.sim)
            .unwrap_or(Ordering::Equal)
            .then_with(|| self.id.cmp(&other.id))
    }
}

/// Search hit returned by `TorusLshHnswIndex`.
#[derive(Debug, Clone)]
pub struct TorusSearchHit {
    pub scoped_key: String,
    pub torus_sim: f64,
}

/// Sub-linear retrieval output with visited-candidate telemetry.
#[derive(Debug, Clone)]
pub struct TorusSearchResult {
    pub hits: Vec<TorusSearchHit>,
    pub candidates_visited: usize,
    pub total_indexed: usize,
    pub used_index: bool,
}

/// Circular Torus LSH + Multi-Layer HNSW Graph Index.
#[derive(Debug, Clone)]
pub struct TorusLshHnswIndex {
    nodes: Vec<IndexedNode>,
    key_to_id: BTreeMap<String, usize>,
    /// Exact O(1) partition inverted buckets `(namespace|domain|sig|regime) -> node ids`.
    partition_buckets: BTreeMap<String, Vec<usize>>,
    /// Multi-table circular torus LSH buckets `[table][u8 hash] -> node ids`.
    lsh_tables: Vec<Vec<Vec<usize>>>,
    /// Deterministic sparse Rademacher hyperplanes: `[table][bit] -> Vec<(coord_idx, sign)>`.
    hyperplanes: Vec<Vec<Vec<(usize, f32)>>>,
    plane_dim: usize,
    embed_model_id: String,
    vector_dim: usize,
    entry_point: Option<usize>,
    max_level: usize,
}

impl Default for TorusLshHnswIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl TorusLshHnswIndex {
    /// Construct an empty Circular Torus LSH + HNSW index.
    pub fn new() -> Self {
        let lsh_tables = (0..LSH_TABLES)
            .map(|_| (0..(1usize << LSH_BITS)).map(|_| Vec::new()).collect())
            .collect();
        Self {
            nodes: Vec::new(),
            key_to_id: BTreeMap::new(),
            partition_buckets: BTreeMap::new(),
            lsh_tables,
            hyperplanes: Vec::new(),
            plane_dim: 0,
            embed_model_id: String::new(),
            vector_dim: 0,
            entry_point: None,
            max_level: 0,
        }
    }

    /// Bind this index to a specific `embed_model_id` and `vector_dim`; resets index cleanly on switch.
    pub fn bind_embed_model(&mut self, embed_model_id: &str, vector_dim: usize) {
        if self.embed_model_id != embed_model_id
            || (vector_dim > 0 && self.vector_dim > 0 && self.vector_dim != vector_dim)
        {
            self.clear();
            self.embed_model_id = embed_model_id.to_string();
            self.vector_dim = vector_dim;
        }
    }

    /// Number of indexed torus entries.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// True if no entries are indexed.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Number of distinct exact partition buckets.
    pub fn partition_count(&self) -> usize {
        self.partition_buckets.len()
    }

    /// Clear all nodes, graph links, and LSH/partition buckets.
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.key_to_id.clear();
        self.partition_buckets.clear();
        for table in &mut self.lsh_tables {
            for bucket in table.iter_mut() {
                bucket.clear();
            }
        }
        self.entry_point = None;
        self.max_level = 0;
    }

    fn ensure_hyperplanes(&mut self, xy_dim: usize) {
        if self.plane_dim == xy_dim && !self.hyperplanes.is_empty() {
            return;
        }
        self.plane_dim = xy_dim;
        let taps = LSH_TAPS_PER_BIT.min(xy_dim.max(1));
        let mut rng = Mulberry32::new(0x5EED_70A5);
        let mut tables = Vec::with_capacity(LSH_TABLES);
        for _ in 0..LSH_TABLES {
            let mut bits = Vec::with_capacity(LSH_BITS);
            for _ in 0..LSH_BITS {
                let mut plane = Vec::with_capacity(taps);
                for _ in 0..taps {
                    let idx = ((rng.next_f64() * xy_dim.max(1) as f64) as usize)
                        .min(xy_dim.saturating_sub(1));
                    let sign = if rng.next_f64() >= 0.5 {
                        1.0_f32
                    } else {
                        -1.0_f32
                    };
                    plane.push((idx, sign));
                }
                bits.push(plane);
            }
            tables.push(bits);
        }
        self.hyperplanes = tables;
    }

    #[inline]
    fn phase_to_unit_xy(phase: &[f32]) -> Vec<f32> {
        let mut xy = Vec::with_capacity(phase.len() * 2);
        for &theta in phase {
            let t = f64::from(theta);
            xy.push(t.cos() as f32);
            xy.push(t.sin() as f32);
        }
        xy
    }

    #[inline]
    fn xy_torus_similarity(xy_a: &[f32], xy_b: &[f32], dim: usize) -> f64 {
        let len = xy_a.len().min(xy_b.len());
        if len == 0 || dim == 0 {
            return 0.0;
        }
        let mut dot = 0.0_f64;
        for i in 0..len {
            dot += f64::from(xy_a[i]) * f64::from(xy_b[i]);
        }
        dot / dim as f64
    }

    fn compute_lsh_hashes(&self, unit_xy: &[f32]) -> [usize; LSH_TABLES] {
        let mut hashes = [0usize; LSH_TABLES];
        if self.hyperplanes.len() != LSH_TABLES || unit_xy.is_empty() {
            return hashes;
        }
        for (t, table_planes) in self.hyperplanes.iter().enumerate() {
            let mut h = 0usize;
            for (b, plane) in table_planes.iter().enumerate() {
                let mut sum = 0.0_f32;
                for &(idx, sign) in plane {
                    if idx < unit_xy.len() {
                        sum += unit_xy[idx] * sign;
                    }
                }
                if sum >= 0.0 {
                    h |= 1usize << b;
                }
            }
            hashes[t] = h;
        }
        hashes
    }

    fn sample_level(scoped_key: &str) -> usize {
        let h = fnv1a32(&format!("hnsw_lvl::{scoped_key}"));
        let u = ((h as f64) + 1.0) / ((u32::MAX as f64) + 2.0);
        let ml = 1.0 / (HNSW_M as f64).ln();
        let lvl = (-u.ln() * ml).floor() as usize;
        lvl.min(HNSW_MAX_LEVEL)
    }

    /// Insert or update a torus phase vector into the Partition, Circular LSH, and HNSW structures.
    pub fn upsert(&mut self, scoped_key: &str, partition_key: &str, phase: &[f32]) {
        let dim = phase.len();
        if dim == 0 {
            return;
        }
        if self.vector_dim == 0 {
            self.vector_dim = dim;
        } else if self.vector_dim != dim {
            // Strict dimension isolation: never mix mismatched vector dimensions in HNSW.
            return;
        }
        let unit_xy = Self::phase_to_unit_xy(phase);
        self.ensure_hyperplanes(unit_xy.len());

        if let Some(&existing_id) = self.key_to_id.get(scoped_key) {
            let old_partition = self.nodes[existing_id].partition_key.clone();
            if old_partition != partition_key {
                if let Some(bucket) = self.partition_buckets.get_mut(&old_partition) {
                    bucket.retain(|&id| id != existing_id);
                }
                self.partition_buckets
                    .entry(partition_key.to_string())
                    .or_default()
                    .push(existing_id);
            }
            self.nodes[existing_id].partition_key = partition_key.to_string();
            self.nodes[existing_id].unit_xy = unit_xy;
            self.nodes[existing_id].dim = dim;
            return;
        }

        let new_id = self.nodes.len();
        let level = Self::sample_level(scoped_key);
        let hashes = self.compute_lsh_hashes(&unit_xy);

        self.nodes.push(IndexedNode {
            scoped_key: scoped_key.to_string(),
            partition_key: partition_key.to_string(),
            unit_xy,
            dim,
            level,
            neighbors: (0..=level).map(|_| Vec::new()).collect(),
        });
        self.key_to_id.insert(scoped_key.to_string(), new_id);
        self.partition_buckets
            .entry(partition_key.to_string())
            .or_default()
            .push(new_id);

        for (t, &bucket_hash) in hashes.iter().enumerate() {
            self.lsh_tables[t][bucket_hash].push(new_id);
        }

        let Some(mut curr_ep) = self.entry_point else {
            self.entry_point = Some(new_id);
            self.max_level = level;
            return;
        };

        let query_xy = self.nodes[new_id].unit_xy.clone();
        // Phase 1: Greedy descent on upper layers > level.
        for lc in (level + 1..=self.max_level).rev() {
            curr_ep = self.greedy_search_layer(&query_xy, dim, curr_ep, lc);
        }

        // Phase 2: Beam search & bidirectional neighbor linking on layers min(level, max_level)..=0.
        let top_connect = level.min(self.max_level);
        for lc in (0..=top_connect).rev() {
            let max_m = if lc == 0 { HNSW_M0 } else { HNSW_M };
            let (candidates, _) =
                self.search_layer_beam(&query_xy, dim, &[curr_ep], HNSW_EF_CONSTRUCTION, lc);
            let selected: Vec<usize> = candidates
                .iter()
                .filter(|c| c.id != new_id)
                .take(max_m)
                .map(|c| c.id)
                .collect();
            if let Some(best) = selected.first().copied() {
                curr_ep = best;
            }
            self.nodes[new_id].neighbors[lc] = selected.clone();

            for nb_id in selected {
                if lc <= self.nodes[nb_id].level {
                    if !self.nodes[nb_id].neighbors[lc].contains(&new_id) {
                        self.nodes[nb_id].neighbors[lc].push(new_id);
                    }
                    if self.nodes[nb_id].neighbors[lc].len() > max_m {
                        let nb_xy = self.nodes[nb_id].unit_xy.clone();
                        let nb_dim = self.nodes[nb_id].dim;
                        let mut scored: Vec<(usize, f64)> = self.nodes[nb_id].neighbors[lc]
                            .iter()
                            .map(|&other| {
                                (
                                    other,
                                    Self::xy_torus_similarity(
                                        &nb_xy,
                                        &self.nodes[other].unit_xy,
                                        nb_dim,
                                    ),
                                )
                            })
                            .collect();
                        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
                        self.nodes[nb_id].neighbors[lc] =
                            scored.into_iter().take(max_m).map(|(id, _)| id).collect();
                    }
                }
            }
        }

        if level > self.max_level {
            self.max_level = level;
            self.entry_point = Some(new_id);
        }
    }

    fn greedy_search_layer(
        &self,
        query_xy: &[f32],
        dim: usize,
        mut curr: usize,
        layer: usize,
    ) -> usize {
        let mut curr_sim = Self::xy_torus_similarity(query_xy, &self.nodes[curr].unit_xy, dim);
        loop {
            let mut improved = false;
            if layer <= self.nodes[curr].level {
                for &nb in &self.nodes[curr].neighbors[layer] {
                    let s = Self::xy_torus_similarity(query_xy, &self.nodes[nb].unit_xy, dim);
                    if s > curr_sim + 1e-12 {
                        curr_sim = s;
                        curr = nb;
                        improved = true;
                    }
                }
            }
            if !improved {
                break;
            }
        }
        curr
    }

    fn search_layer_beam(
        &self,
        query_xy: &[f32],
        dim: usize,
        entry_points: &[usize],
        ef: usize,
        layer: usize,
    ) -> (Vec<HeapCandidate>, usize) {
        let mut visited: HashSet<usize> = HashSet::with_capacity(ef * 4);
        let mut candidates: BinaryHeap<HeapCandidate> = BinaryHeap::new();
        let mut top_results: Vec<HeapCandidate> = Vec::with_capacity(ef + 1);
        let mut visits = 0usize;

        for &ep in entry_points {
            if ep < self.nodes.len() && visited.insert(ep) {
                let sim = Self::xy_torus_similarity(query_xy, &self.nodes[ep].unit_xy, dim);
                visits += 1;
                let hc = HeapCandidate { sim, id: ep };
                candidates.push(hc);
                top_results.push(hc);
            }
        }
        top_results.sort_by(|a, b| b.cmp(a));
        if top_results.len() > ef {
            top_results.truncate(ef);
        }

        while let Some(curr) = candidates.pop() {
            let worst_sim = top_results.last().map(|w| w.sim).unwrap_or(-2.0);
            if top_results.len() >= ef && curr.sim < worst_sim - 1e-9 {
                break;
            }
            if layer > self.nodes[curr.id].level {
                continue;
            }
            for &nb in &self.nodes[curr.id].neighbors[layer] {
                if !visited.insert(nb) {
                    continue;
                }
                let sim = Self::xy_torus_similarity(query_xy, &self.nodes[nb].unit_xy, dim);
                visits += 1;
                let worst = top_results.last().map(|w| w.sim).unwrap_or(-2.0);
                if top_results.len() < ef || sim > worst {
                    let hc = HeapCandidate { sim, id: nb };
                    candidates.push(hc);
                    let pos = top_results.partition_point(|x| x.sim >= sim);
                    top_results.insert(pos, hc);
                    if top_results.len() > ef {
                        top_results.pop();
                    }
                }
            }
        }

        (top_results, visits)
    }

    /// Sub-linear Circular Torus LSH + HNSW nearest-neighbor search.
    /// When `partition_filter` is provided and small (`<= 32` entries), performs an exact O(1)
    /// partition lookup; otherwise combines Multi-Table Circular LSH seeds with HNSW Layer-0 beam search.
    pub fn search_lsh_hnsw(
        &self,
        query_phase: &[f32],
        partition_filter: Option<&str>,
        top_k: usize,
        ef_search: usize,
    ) -> TorusSearchResult {
        let total_indexed = self.nodes.len();
        if total_indexed == 0
            || query_phase.is_empty()
            || (self.vector_dim > 0 && query_phase.len() != self.vector_dim)
        {
            return TorusSearchResult {
                hits: Vec::new(),
                candidates_visited: 0,
                total_indexed,
                used_index: true,
            };
        }

        let dim = query_phase.len();
        let query_xy = Self::phase_to_unit_xy(query_phase);

        // Fast O(1) exact partition path when strict partition has <= 48 items.
        if let Some(part) = partition_filter {
            let Some(bucket) = self.partition_buckets.get(part) else {
                return TorusSearchResult {
                    hits: Vec::new(),
                    candidates_visited: 0,
                    total_indexed,
                    used_index: true,
                };
            };
            if bucket.len() <= 48 {
                let mut scored: Vec<TorusSearchHit> = bucket
                    .iter()
                    .map(|&id| TorusSearchHit {
                        scoped_key: self.nodes[id].scoped_key.clone(),
                        torus_sim: Self::xy_torus_similarity(
                            &query_xy,
                            &self.nodes[id].unit_xy,
                            dim,
                        ),
                    })
                    .collect();
                scored.sort_by(|a, b| {
                    b.torus_sim
                        .partial_cmp(&a.torus_sim)
                        .unwrap_or(Ordering::Equal)
                });
                scored.truncate(top_k);
                return TorusSearchResult {
                    hits: scored,
                    candidates_visited: bucket.len(),
                    total_indexed,
                    used_index: true,
                };
            }
        }

        // Gather multi-start entry seeds from HNSW hierarchical descent + Circular Torus LSH
        // multi-table collision voting (true torus neighbors collide across multiple tables).
        let mut seeds: Vec<usize> = Vec::with_capacity(8);
        let mut seed_seen: HashSet<usize> = HashSet::with_capacity(16);

        if let Some(mut ep) = self.entry_point {
            for lc in (1..=self.max_level).rev() {
                ep = self.greedy_search_layer(&query_xy, dim, ep, lc);
            }
            if seed_seen.insert(ep) {
                seeds.push(ep);
            }
        }

        let hashes = self.compute_lsh_hashes(&query_xy);
        let mut lsh_votes: BTreeMap<usize, usize> = BTreeMap::new();
        for (t, &h) in hashes.iter().enumerate() {
            for &id in &self.lsh_tables[t][h] {
                if let Some(part) = partition_filter {
                    if self.nodes[id].partition_key != part {
                        continue;
                    }
                }
                *lsh_votes.entry(id).or_insert(0) += 1;
            }
        }
        let mut ranked_lsh: Vec<(usize, usize)> = lsh_votes.into_iter().collect();
        ranked_lsh.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for (id, _votes) in ranked_lsh.into_iter().take(6) {
            if seed_seen.insert(id) {
                seeds.push(id);
            }
        }

        // Fallback seed from target partition if LSH buckets had zero hits in that partition.
        if seeds.is_empty() {
            if let Some(part) = partition_filter {
                if let Some(bucket) = self.partition_buckets.get(part) {
                    if let Some(&first_id) = bucket.first() {
                        seeds.push(first_id);
                    }
                }
            }
        }

        let ef = ef_search.max(top_k).clamp(8, 16);
        let (results, visits) = self.search_layer_beam(&query_xy, dim, &seeds, ef, 0);

        let mut hits: Vec<TorusSearchHit> = results
            .into_iter()
            .filter(|c| match partition_filter {
                Some(part) => self.nodes[c.id].partition_key == part,
                None => true,
            })
            .take(top_k)
            .map(|c| TorusSearchHit {
                scoped_key: self.nodes[c.id].scoped_key.clone(),
                torus_sim: c.sim,
            })
            .collect();

        // If strict partition filter yielded empty via global HNSW traversal, fall back to partition scan.
        let mut total_visits = visits;
        if hits.is_empty() {
            if let Some(part) = partition_filter {
                if let Some(bucket) = self.partition_buckets.get(part) {
                    let mut scored: Vec<TorusSearchHit> = bucket
                        .iter()
                        .map(|&id| TorusSearchHit {
                            scoped_key: self.nodes[id].scoped_key.clone(),
                            torus_sim: Self::xy_torus_similarity(
                                &query_xy,
                                &self.nodes[id].unit_xy,
                                dim,
                            ),
                        })
                        .collect();
                    total_visits += bucket.len();
                    scored.sort_by(|a, b| {
                        b.torus_sim
                            .partial_cmp(&a.torus_sim)
                            .unwrap_or(Ordering::Equal)
                    });
                    scored.truncate(top_k);
                    hits = scored;
                }
            }
        }

        TorusSearchResult {
            hits,
            candidates_visited: total_visits,
            total_indexed,
            used_index: true,
        }
    }

    /// Exact O(N) brute-force linear scan across all indexed torus nodes (used as benchmark baseline).
    pub fn search_linear_scan(
        &self,
        query_phase: &[f32],
        partition_filter: Option<&str>,
        top_k: usize,
    ) -> TorusSearchResult {
        let total_indexed = self.nodes.len();
        if total_indexed == 0 || query_phase.is_empty() {
            return TorusSearchResult {
                hits: Vec::new(),
                candidates_visited: 0,
                total_indexed,
                used_index: false,
            };
        }
        let dim = query_phase.len();
        let query_xy = Self::phase_to_unit_xy(query_phase);
        let mut scored: Vec<TorusSearchHit> = Vec::with_capacity(total_indexed);
        let mut visits = 0usize;

        for node in &self.nodes {
            if let Some(part) = partition_filter {
                if node.partition_key != part {
                    continue;
                }
            }
            visits += 1;
            scored.push(TorusSearchHit {
                scoped_key: node.scoped_key.clone(),
                torus_sim: Self::xy_torus_similarity(&query_xy, &node.unit_xy, dim),
            });
        }

        scored.sort_by(|a, b| {
            b.torus_sim
                .partial_cmp(&a.torus_sim)
                .unwrap_or(Ordering::Equal)
        });
        scored.truncate(top_k);

        TorusSearchResult {
            hits: scored,
            candidates_visited: visits,
            total_indexed,
            used_index: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::fhrr::FhrrEncoder;

    #[test]
    fn ring_lsh_hnsw_achieves_high_recall_and_sublinear_visits_at_scale() {
        let dim = 128;
        let mut rng = Mulberry32::new(2026);
        let mut index = TorusLshHnswIndex::new();
        let mut phases: Vec<Vec<f32>> = Vec::with_capacity(1000);

        for i in 0..1000 {
            let phase: Vec<f32> = (0..dim)
                .map(|_| ((rng.next_f64() * 2.0 - 1.0) * std::f64::consts::PI) as f32)
                .collect();
            index.upsert(&format!("k_{i}"), "hot_partition", &phase);
            phases.push(phase);
        }

        // Verify algebraic parity between unit_xy dot product and exact FHRR torus_similarity.
        let exact = FhrrEncoder::torus_similarity(&phases[0], &phases[1]);
        let xy0 = TorusLshHnswIndex::phase_to_unit_xy(&phases[0]);
        let xy1 = TorusLshHnswIndex::phase_to_unit_xy(&phases[1]);
        let fast = TorusLshHnswIndex::xy_torus_similarity(&xy0, &xy1, dim);
        assert!((exact - fast).abs() < 1e-5, "exact={exact}, fast={fast}");

        let mut hits = 0usize;
        let mut total_visits = 0usize;
        let queries = 40;
        for q in 0..queries {
            let target_idx = (q * 23) % phases.len();
            // Perturb target phase slightly to test approximate nearest-neighbor retrieval.
            let query: Vec<f32> = phases[target_idx]
                .iter()
                .map(|&t| t + ((rng.next_f64() - 0.5) * 0.25) as f32)
                .collect();

            let linear = index.search_linear_scan(&query, None, 1);
            let indexed = index.search_lsh_hnsw(&query, None, 1, 24);
            total_visits += indexed.candidates_visited;
            if indexed.hits.first().map(|h| h.scoped_key.as_str())
                == linear.hits.first().map(|h| h.scoped_key.as_str())
            {
                hits += 1;
            }
        }

        let recall = hits as f64 / queries as f64;
        let avg_visit_ratio = (total_visits as f64 / queries as f64) / 1000.0;
        assert!(
            recall >= 0.95,
            "Ring-LSH + HNSW recall should be >= 95%, got {:.1}%",
            recall * 100.0
        );
        assert!(
            avg_visit_ratio < 0.25,
            "Ring-LSH + HNSW should visit < 25% of nodes, got {:.1}%",
            avg_visit_ratio * 100.0
        );
    }
}
