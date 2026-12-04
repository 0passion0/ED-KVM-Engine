//! Primitive 3: Cellular Sheaf Gluing & Cohomology Obstruction Engine.
//!
//! Defines a Cellular Sheaf F over subproblem topology graph G = (V, E):
//!   - Vertex stalks F(u) ~= R^{d_u} carrying local deduced sections s_u
//!   - Edge stalks   F(e) ~= R^{d_e} carrying shared logical boundary constraints
//!   - Edge-type-routed restriction maps F_{u <= e}, F_{v <= e} in R^{d_e x d_u}
//!   - Coboundary operator (delta s)_e = F_{u <= e} s_u - F_{v <= e} s_v
//!   - Global cohomology obstruction energy E_F(s) = s^T L_F s = sum_e ||(delta s)_e||_2^2
//!   - Boundary-pinned sheaf heat diffusion + self-supervised restriction map fine-tuning

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::core::fhrr::{fnv1a32, Mulberry32};
use crate::domain::{DiffusionStepLog, EdgeObstructionDetail, EdgeType, SheafEdge};

/// Result of scanning edge coboundary energy across `G = (V, E)`.
#[derive(Debug, Clone)]
pub struct ObstructionResult {
    pub total_energy: f64,
    pub edge_details: Vec<EdgeObstructionDetail>,
    pub gap_edges: Vec<SheafEdge>,
    pub gap_node_ids: Vec<usize>,
}

/// Output of boundary-pinned sheaf heat diffusion across `V \ V_gap`.
#[derive(Debug, Clone)]
pub struct DiffusionResult {
    pub repaired_sections: BTreeMap<usize, Vec<f32>>,
    pub energy_curve: Vec<DiffusionStepLog>,
    pub initial_energy: f64,
    pub final_energy: f64,
}

/// Topological obstruction regime classified by Betti numbers `(beta_0, beta_1)` and harmonic `H^1` energy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum TopologicalRegime {
    /// Connected consistent sections (`beta_0 == 1`, low harmonic `H^1`).
    Consistent,
    /// Disconnected knowledge islands (`beta_0 > 1`) — missing bridge premise.
    MissingBridge,
    /// Irreducible cohomology obstruction around a cycle (`beta_1 > 0` with non-zero harmonic `H^1`) — logical contradiction.
    ContradictionCycle,
}

/// Topological Betti and sheaf cohomology `H^1` diagnostic report.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TopologicalDiagnostic {
    pub betti_0: usize,
    pub betti_1: usize,
    pub harmonic_h1_energy: f64,
    pub gap_edge_count: usize,
    pub regime: TopologicalRegime,
}

/// JSON-serializable state for `CellularSheafEngine`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SerializedSheaf {
    pub stalk_dim: usize,
    pub edge_dim: usize,
    pub restrict_src: BTreeMap<EdgeType, Vec<f32>>,
    pub restrict_dst: BTreeMap<EdgeType, Vec<f32>>,
}

/// Cellular Sheaf cohomology obstruction detector and heat diffusion engine.
#[derive(Debug, Clone)]
pub struct CellularSheafEngine {
    pub stalk_dim: usize,
    pub edge_dim: usize,
    restrict_src: BTreeMap<EdgeType, Vec<f32>>,
    restrict_dst: BTreeMap<EdgeType, Vec<f32>>,
}

impl CellularSheafEngine {
    /// Construct paired block-orthogonal restriction maps for each constraint edge type.
    pub fn new(stalk_dim: usize, edge_dim: usize, seed: u32) -> Self {
        let mut restrict_src = BTreeMap::new();
        let mut restrict_dst = BTreeMap::new();

        for (type_idx, &edge_type) in EdgeType::ALL.iter().enumerate() {
            let mut rng =
                Mulberry32::new(fnv1a32(&format!("sheaf::{}::{seed}", edge_type.as_str())));
            let base = Self::create_projection_matrix(stalk_dim, edge_dim, type_idx, &mut rng);
            restrict_src.insert(edge_type, base.clone());
            restrict_dst.insert(edge_type, base);
        }

        Self {
            stalk_dim,
            edge_dim,
            restrict_src,
            restrict_dst,
        }
    }

    /// Couple `edge_type` into the shared `CausalPrecond` subspace with inverted destination map
    /// `-F_src`, inducing non-trivial signed Z_2 holonomy around logical contradiction cycles (`H^1 != 0`).
    pub fn enable_antisymmetric_holonomy(&mut self, edge_type: EdgeType) {
        if let Some(shared) = self
            .restrict_src
            .get(&EdgeType::CausalPrecond)
            .or_else(|| self.restrict_src.get(&edge_type))
            .cloned()
        {
            let negated: Vec<f32> = shared.iter().map(|&v| -v).collect();
            self.restrict_src.insert(edge_type, shared);
            self.restrict_dst.insert(edge_type, negated);
        }
    }

    fn create_projection_matrix(
        stalk_dim: usize,
        edge_dim: usize,
        type_index: usize,
        rng: &mut Mulberry32,
    ) -> Vec<f32> {
        let mut mat = vec![0.0_f32; edge_dim * stalk_dim];
        let block_start = (type_index * edge_dim) % stalk_dim.max(1);

        for r in 0..edge_dim {
            let row_offset = r * stalk_dim;
            let primary_col = (block_start + r) % stalk_dim.max(1);
            let mut norm_sq = 0.0_f64;
            for c in 0..stalk_dim {
                let noise = (rng.next_f64() * 2.0 - 1.0) * 0.08;
                let val = if c == primary_col { 1.0 + noise } else { noise };
                mat[row_offset + c] = val as f32;
                norm_sq += val * val;
            }
            let inv_norm = 1.0 / (norm_sq.sqrt() + 1e-8);
            for c in 0..stalk_dim {
                mat[row_offset + c] = (f64::from(mat[row_offset + c]) * inv_norm) as f32;
            }
        }
        mat
    }

    fn mat_vec(&self, mat: &[f32], vec: &[f32]) -> Vec<f64> {
        let mut out = vec![0.0_f64; self.edge_dim];
        for (r, out_r) in out.iter_mut().enumerate() {
            let row = r * self.stalk_dim;
            let mut sum = 0.0_f64;
            for c in 0..self.stalk_dim {
                sum += f64::from(mat[row + c]) * f64::from(vec[c]);
            }
            *out_r = sum;
        }
        out
    }

    fn add_mat_transpose_vec(&self, target: &mut [f64], mat: &[f32], v: &[f64], sign: f64) {
        for (r, &v_r) in v.iter().enumerate() {
            let vr = sign * v_r;
            let row = r * self.stalk_dim;
            for c in 0..self.stalk_dim {
                target[c] += f64::from(mat[row + c]) * vr;
            }
        }
    }

    /// Compute global cohomology obstruction `E_F(s)` and minimal gap subgraph `E_gap`.
    pub fn compute_obstruction(
        &self,
        sections: &BTreeMap<usize, Vec<f32>>,
        edges: &[SheafEdge],
        edge_thresh: f64,
    ) -> ObstructionResult {
        let mut total_energy = 0.0_f64;
        let mut edge_details = Vec::with_capacity(edges.len());
        let mut gap_edges = Vec::new();
        let mut gap_node_set = BTreeSet::new();

        for e in edges {
            let (Some(su), Some(sv)) = (sections.get(&e.u), sections.get(&e.v)) else {
                continue;
            };
            let (Some(fu), Some(fv)) = (
                self.restrict_src.get(&e.edge_type),
                self.restrict_dst.get(&e.edge_type),
            ) else {
                continue;
            };

            let proj_u = self.mat_vec(fu, su);
            let proj_v = self.mat_vec(fv, sv);
            let mut edge_energy = 0.0_f64;
            for r in 0..self.edge_dim {
                let d = proj_u[r] - proj_v[r];
                edge_energy += d * d;
            }

            total_energy += edge_energy;
            let is_gap = edge_energy > edge_thresh;
            edge_details.push(EdgeObstructionDetail {
                edge_id: e.id.clone(),
                u: e.u,
                v: e.v,
                edge_type: e.edge_type,
                label: e.label.clone(),
                energy: edge_energy,
                is_gap,
            });

            if is_gap {
                gap_edges.push(e.clone());
                gap_node_set.insert(e.u);
                gap_node_set.insert(e.v);
            }
        }

        ObstructionResult {
            total_energy,
            edge_details,
            gap_edges,
            gap_node_ids: gap_node_set.into_iter().collect(),
        }
    }

    /// Analyze topological Betti numbers `(\beta_0, \beta_1)` and harmonic `H^1` cohomology energy.
    ///
    /// Distinguishes:
    /// - `MissingBridge` (`beta_0 > 1` on consistent edges): disconnected knowledge islands.
    /// - `ContradictionCycle` (`beta_1 > 0` with irreducible harmonic `H^1` energy after free sheaf diffusion):
    ///   non-trivial holonomy around a cycle that cannot be eliminated by any consistent global section.
    /// - `Consistent`: globally gluable manifold section.
    pub fn analyze_topology(
        &self,
        num_nodes: usize,
        edges: &[SheafEdge],
        sections: &BTreeMap<usize, Vec<f32>>,
        edge_thresh: f64,
    ) -> TopologicalDiagnostic {
        let obs = self.compute_obstruction(sections, edges, edge_thresh);
        let n = num_nodes.max(1);

        // Union-Find on full topology for graph beta_1 (cycle rank = E - V + C_full)
        let count_components = |active_edges: &[(usize, usize)]| -> usize {
            let mut parent: Vec<usize> = (0..n).collect();
            fn find(p: &mut [usize], mut x: usize) -> usize {
                while p[x] != x {
                    p[x] = p[p[x]];
                    x = p[x];
                }
                x
            }
            for &(u, v) in active_edges {
                if u < n && v < n {
                    let ru = find(&mut parent, u);
                    let rv = find(&mut parent, v);
                    if ru != rv {
                        parent[ru] = rv;
                    }
                }
            }
            let mut roots = BTreeSet::new();
            for i in 0..n {
                roots.insert(find(&mut parent, i));
            }
            roots.len()
        };

        let all_pairs: Vec<(usize, usize)> = edges.iter().map(|e| (e.u, e.v)).collect();
        let full_components = count_components(&all_pairs);
        let graph_beta_1 = edges
            .len()
            .saturating_add(full_components)
            .saturating_sub(n);

        let clean_pairs: Vec<(usize, usize)> = obs
            .edge_details
            .iter()
            .filter(|d| !d.is_gap)
            .map(|d| (d.u, d.v))
            .collect();
        let betti_0 = count_components(&clean_pairs);

        // Measure irreducible H^1 harmonic obstruction via anchored-norm sheaf heat flow:
        // keep vertex 0 pinned (to avoid trivial zero-section collapse) and diffuse all other stalks.
        let harmonic_h1_energy = if edges.is_empty() || sections.is_empty() {
            0.0
        } else {
            let mut anchor = BTreeMap::new();
            if let Some((&first_id, first_vec)) = sections.iter().next() {
                anchor.insert(first_id, first_vec.clone());
            }
            let diffused = self.boundary_pinned_diffusion(sections, edges, &anchor, 25, 0.22);
            diffused.final_energy
        };

        let regime = if graph_beta_1 > 0 && harmonic_h1_energy > edge_thresh {
            TopologicalRegime::ContradictionCycle
        } else if betti_0 > 1 {
            TopologicalRegime::MissingBridge
        } else {
            TopologicalRegime::Consistent
        };

        TopologicalDiagnostic {
            betti_0,
            betti_1: graph_beta_1,
            harmonic_h1_energy,
            gap_edge_count: obs.gap_edges.len(),
            regime,
        }
    }

    /// Boundary-pinned sheaf heat diffusion keeping conflict patches fixed via Dirichlet boundary conditions.
    pub fn boundary_pinned_diffusion(
        &self,
        sections: &BTreeMap<usize, Vec<f32>>,
        edges: &[SheafEdge],
        pinned_patches: &BTreeMap<usize, Vec<f32>>,
        steps: usize,
        dt: f64,
    ) -> DiffusionResult {
        let mut state: BTreeMap<usize, Vec<f32>> = sections.clone();
        for (&u, patch_vec) in pinned_patches {
            state.insert(u, patch_vec.clone());
        }

        let mut deg: BTreeMap<usize, usize> = BTreeMap::new();
        for e in edges {
            *deg.entry(e.u).or_insert(0) += 1;
            *deg.entry(e.v).or_insert(0) += 1;
        }
        let max_deg = deg.values().copied().max().unwrap_or(1).max(1) as f64;
        let dt_eff = dt.min(0.45 / max_deg);

        let initial_energy = self.compute_obstruction(&state, edges, 1e9).total_energy;
        let mut energy_curve = Vec::with_capacity(steps + 1);
        energy_curve.push(DiffusionStepLog {
            step: 0,
            total_energy: initial_energy,
        });

        for step in 1..=steps {
            let mut laplacian_delta: BTreeMap<usize, Vec<f64>> = state
                .keys()
                .map(|&u| (u, vec![0.0_f64; self.stalk_dim]))
                .collect();

            for e in edges {
                let (Some(su), Some(sv)) = (state.get(&e.u), state.get(&e.v)) else {
                    continue;
                };
                let (Some(fu), Some(fv)) = (
                    self.restrict_src.get(&e.edge_type),
                    self.restrict_dst.get(&e.edge_type),
                ) else {
                    continue;
                };

                let proj_u = self.mat_vec(fu, su);
                let proj_v = self.mat_vec(fv, sv);
                let diff: Vec<f64> = proj_u
                    .iter()
                    .zip(proj_v.iter())
                    .map(|(a, b)| a - b)
                    .collect();

                if let Some(delta_u) = laplacian_delta.get_mut(&e.u) {
                    self.add_mat_transpose_vec(delta_u, fu, &diff, 1.0);
                }
                if let Some(delta_v) = laplacian_delta.get_mut(&e.v) {
                    self.add_mat_transpose_vec(delta_v, fv, &diff, -1.0);
                }
            }

            for (&u, vec) in &mut state {
                if pinned_patches.contains_key(&u) {
                    continue;
                }
                if let Some(delta) = laplacian_delta.get(&u) {
                    for c in 0..self.stalk_dim {
                        vec[c] = (f64::from(vec[c]) - dt_eff * delta[c]) as f32;
                    }
                }
            }

            let step_energy = self.compute_obstruction(&state, edges, 1e9).total_energy;
            energy_curve.push(DiffusionStepLog {
                step,
                total_energy: step_energy,
            });
        }

        let final_energy = energy_curve
            .last()
            .map(|l| l.total_energy)
            .unwrap_or(initial_energy);

        DiffusionResult {
            repaired_sections: state,
            energy_curve,
            initial_energy,
            final_energy,
        }
    }

    /// Self-supervised restriction map fine-tuning on consistent Oracle sections with row-norm preservation.
    pub fn fine_tune_restriction_maps(
        &mut self,
        oracle_sections: &BTreeMap<usize, Vec<f32>>,
        edges: &[SheafEdge],
        lr: f64,
    ) -> f64 {
        let mut total_loss = 0.0_f64;
        for e in edges {
            let (Some(su), Some(sv)) = (oracle_sections.get(&e.u), oracle_sections.get(&e.v))
            else {
                continue;
            };
            let (Some(fu_ro), Some(fv_ro)) = (
                self.restrict_src.get(&e.edge_type),
                self.restrict_dst.get(&e.edge_type),
            ) else {
                continue;
            };
            let proj_u = self.mat_vec(fu_ro, su);
            let proj_v = self.mat_vec(fv_ro, sv);

            let norm_sq_su: f64 = su.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
            let norm_sq_sv: f64 = sv.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
            let step_scale = lr.min(0.45) / (norm_sq_su + norm_sq_sv + 1e-6);

            let mut fu = fu_ro.clone();
            let mut fv = fv_ro.clone();

            for r in 0..self.edge_dim {
                let diff = proj_u[r] - proj_v[r];
                total_loss += diff * diff;
                let row = r * self.stalk_dim;
                let mut norm_sq_u = 0.0_f64;
                let mut norm_sq_v = 0.0_f64;

                for c in 0..self.stalk_dim {
                    let next_u = f64::from(fu[row + c]) - step_scale * diff * f64::from(su[c]);
                    let next_v = f64::from(fv[row + c]) + step_scale * diff * f64::from(sv[c]);
                    fu[row + c] = next_u as f32;
                    fv[row + c] = next_v as f32;
                    norm_sq_u += next_u * next_u;
                    norm_sq_v += next_v * next_v;
                }

                let inv_u = 1.0 / (norm_sq_u.sqrt() + 1e-8);
                let inv_v = 1.0 / (norm_sq_v.sqrt() + 1e-8);
                for c in 0..self.stalk_dim {
                    fu[row + c] = (f64::from(fu[row + c]) * inv_u) as f32;
                    fv[row + c] = (f64::from(fv[row + c]) * inv_v) as f32;
                }
            }

            self.restrict_src.insert(e.edge_type, fu);
            self.restrict_dst.insert(e.edge_type, fv);
        }
        total_loss
    }

    /// v2 Counterfactual Symbolic Perturbation (CSP) Dreaming Repulsion Step.
    ///
    /// Given synthesized counterfactual (polarity-flipped / boundary-violated) negative sections,
    /// pushes coboundary energy `||(delta s^-)_e||_2^2` above `target_margin` via hinge-margin
    /// gradient ascent on the restriction maps with unit row-norm projection.
    pub fn csp_repel_counterfactual(
        &mut self,
        negative_sections: &BTreeMap<usize, Vec<f32>>,
        edges: &[SheafEdge],
        target_margin: f64,
        lr: f64,
    ) -> f64 {
        let mut total_energy = 0.0_f64;
        for e in edges {
            let (Some(su), Some(sv)) = (negative_sections.get(&e.u), negative_sections.get(&e.v))
            else {
                continue;
            };
            let (Some(fu_ro), Some(fv_ro)) = (
                self.restrict_src.get(&e.edge_type),
                self.restrict_dst.get(&e.edge_type),
            ) else {
                continue;
            };
            let proj_u = self.mat_vec(fu_ro, su);
            let proj_v = self.mat_vec(fv_ro, sv);
            let edge_energy: f64 = proj_u
                .iter()
                .zip(proj_v.iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum();
            total_energy += edge_energy;

            if edge_energy >= target_margin {
                continue;
            }

            let norm_sq_su: f64 = su.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
            let norm_sq_sv: f64 = sv.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
            let step_scale = lr.min(0.40) / (norm_sq_su + norm_sq_sv + 1e-6);

            let mut fu = fu_ro.clone();
            let mut fv = fv_ro.clone();

            for r in 0..self.edge_dim {
                // If diff is nearly zero, inject deterministic directional symmetry breaker
                let raw_diff = proj_u[r] - proj_v[r];
                let diff = if raw_diff.abs() < 1e-4 {
                    if r % 2 == 0 {
                        0.15
                    } else {
                        -0.15
                    }
                } else {
                    raw_diff
                };
                let row = r * self.stalk_dim;
                let mut norm_sq_u = 0.0_f64;
                let mut norm_sq_v = 0.0_f64;

                for c in 0..self.stalk_dim {
                    // Gradient ascent on ||F_u s_u - F_v s_v||^2 pushes negative sections apart
                    let next_u = f64::from(fu[row + c]) + step_scale * diff * f64::from(su[c]);
                    let next_v = f64::from(fv[row + c]) - step_scale * diff * f64::from(sv[c]);
                    fu[row + c] = next_u as f32;
                    fv[row + c] = next_v as f32;
                    norm_sq_u += next_u * next_u;
                    norm_sq_v += next_v * next_v;
                }

                let inv_u = 1.0 / (norm_sq_u.sqrt() + 1e-8);
                let inv_v = 1.0 / (norm_sq_v.sqrt() + 1e-8);
                for c in 0..self.stalk_dim {
                    fu[row + c] = (f64::from(fu[row + c]) * inv_u) as f32;
                    fv[row + c] = (f64::from(fv[row + c]) * inv_v) as f32;
                }
            }

            self.restrict_src.insert(e.edge_type, fu);
            self.restrict_dst.insert(e.edge_type, fv);
        }
        total_energy
    }

    /// Snapshot restriction maps to serializable JSON structure.
    pub fn serialize(&self) -> SerializedSheaf {
        SerializedSheaf {
            stalk_dim: self.stalk_dim,
            edge_dim: self.edge_dim,
            restrict_src: self.restrict_src.clone(),
            restrict_dst: self.restrict_dst.clone(),
        }
    }

    /// Rehydrate cellular sheaf restriction maps from serialized checkpoint.
    pub fn deserialize(data: SerializedSheaf) -> Self {
        let mut eng = Self::new(data.stalk_dim, data.edge_dim, 777);
        for &edge_type in &EdgeType::ALL {
            if let Some(m) = data.restrict_src.get(&edge_type) {
                eng.restrict_src.insert(edge_type, m.clone());
            }
            if let Some(m) = data.restrict_dst.get(&edge_type) {
                eng.restrict_dst.insert(edge_type, m.clone());
            }
        }
        eng
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn obstruction_detection_monotonic_diffusion_and_fine_tuning() {
        let mut sheaf = CellularSheafEngine::new(32, 8, 777);
        let edges = vec![
            SheafEdge {
                id: "e01".into(),
                u: 0,
                v: 1,
                edge_type: EdgeType::NumericBound,
                label: "budget <= 500".into(),
                constraint_expr: "budget<=500".into(),
            },
            SheafEdge {
                id: "e12".into(),
                u: 1,
                v: 2,
                edge_type: EdgeType::CausalPrecond,
                label: "approval -> deploy".into(),
                constraint_expr: "approval".into(),
            },
        ];

        let base: Vec<f32> = (0..32).map(|i| (i as f64 * 0.3).cos() as f32).collect();
        let mut consistent = BTreeMap::new();
        consistent.insert(0, base.clone());
        consistent.insert(1, base.clone());
        consistent.insert(2, base.clone());

        let obs_clean = sheaf.compute_obstruction(&consistent, &edges, 0.15);
        assert!(obs_clean.total_energy < 1e-8);
        assert_eq!(obs_clean.gap_edges.len(), 0);

        let mut conflicted = BTreeMap::new();
        conflicted.insert(0, base.iter().map(|&x| -x * 1.5).collect());
        conflicted.insert(1, base.clone());
        conflicted.insert(2, base.clone());

        let obs_conflict = sheaf.compute_obstruction(&conflicted, &edges, 0.15);
        assert!(obs_conflict.total_energy > 1.0);
        assert_eq!(obs_conflict.gap_edges.len(), 1);
        assert_eq!(obs_conflict.gap_edges[0].id, "e01");

        let patch_vec: Vec<f32> = base.iter().map(|&x| x * 1.8 + 0.2).collect();
        let mut pinned = BTreeMap::new();
        pinned.insert(0, patch_vec.clone());
        let diff_res = sheaf.boundary_pinned_diffusion(&conflicted, &edges, &pinned, 12, 0.2);

        for w in diff_res.energy_curve.windows(2) {
            assert!(w[1].total_energy <= w[0].total_energy + 1e-7);
        }
        assert!(diff_res.final_energy < diff_res.initial_energy * 0.3);
        assert_eq!(diff_res.repaired_sections.get(&0), Some(&patch_vec));

        let s_a: Vec<f32> = (0..32).map(|i| (i as f64 * 0.4).sin() as f32).collect();
        let s_b: Vec<f32> = (0..32)
            .map(|i| (i as f64 * 0.4 + 0.3).sin() as f32)
            .collect();
        let mut oracle_pair = BTreeMap::new();
        oracle_pair.insert(0, s_a);
        oracle_pair.insert(1, s_b);
        let single = vec![edges[0].clone()];
        let energy_before = sheaf
            .compute_obstruction(&oracle_pair, &single, 0.15)
            .total_energy;
        for _ in 0..10 {
            sheaf.fine_tune_restriction_maps(&oracle_pair, &single, 0.05);
        }
        let energy_after = sheaf
            .compute_obstruction(&oracle_pair, &single, 0.15)
            .total_energy;
        assert!(energy_after < energy_before * 0.5);
    }

    #[test]
    fn topological_betti_h1_and_csp_counterfactual_repulsion() {
        let mut sheaf = CellularSheafEngine::new(32, 8, 777);
        let base: Vec<f32> = (0..32).map(|i| (i as f64 * 0.25).cos() as f32).collect();

        // 1. MissingBridge: 3 nodes, only edge 0-1 present => beta_0 == 2
        let bridge_edges = vec![SheafEdge {
            id: "e01".into(),
            u: 0,
            v: 1,
            edge_type: EdgeType::CausalPrecond,
            label: "premise -> lemma".into(),
            constraint_expr: "p->q".into(),
        }];
        let mut secs_bridge = BTreeMap::new();
        secs_bridge.insert(0, base.clone());
        secs_bridge.insert(1, base.clone());
        secs_bridge.insert(2, base.clone());
        let diag_bridge = sheaf.analyze_topology(3, &bridge_edges, &secs_bridge, 0.15);
        assert_eq!(diag_bridge.betti_0, 2);
        assert_eq!(diag_bridge.regime, TopologicalRegime::MissingBridge);

        // 2. ContradictionCycle: triangle 0->1 (identity), 1->2 (identity), 2->0 (negation)
        // Non-trivial holonomy (-1) around loop produces irreducible H^1 harmonic energy!
        sheaf.enable_antisymmetric_holonomy(EdgeType::Negation);
        let cycle_edges = vec![
            SheafEdge {
                id: "c01".into(),
                u: 0,
                v: 1,
                edge_type: EdgeType::CausalPrecond,
                label: "A -> B".into(),
                constraint_expr: "a->b".into(),
            },
            SheafEdge {
                id: "c12".into(),
                u: 1,
                v: 2,
                edge_type: EdgeType::CausalPrecond,
                label: "B -> C".into(),
                constraint_expr: "b->c".into(),
            },
            SheafEdge {
                id: "c20".into(),
                u: 2,
                v: 0,
                edge_type: EdgeType::Negation,
                label: "C != A".into(),
                constraint_expr: "c!=a".into(),
            },
        ];
        let diag_cycle = sheaf.analyze_topology(3, &cycle_edges, &secs_bridge, 0.15);
        assert_eq!(diag_cycle.betti_1, 1);
        assert!(
            diag_cycle.harmonic_h1_energy > 0.15,
            "harmonic_h1={}",
            diag_cycle.harmonic_h1_energy
        );
        assert_eq!(diag_cycle.regime, TopologicalRegime::ContradictionCycle);

        // 3. CSP counterfactual contrastive dreaming widens energy gap between consistent & counterfactual pairs
        let single_edge = vec![SheafEdge {
            id: "csp01".into(),
            u: 0,
            v: 1,
            edge_type: EdgeType::NumericBound,
            label: "amount <= 500".into(),
            constraint_expr: "amt<=500".into(),
        }];
        let s_pos_u: Vec<f32> = (0..32).map(|i| (i as f64 * 0.35).cos() as f32).collect();
        let s_pos_v: Vec<f32> = (0..32)
            .map(|i| (i as f64 * 0.35 + 0.12).cos() as f32)
            .collect();
        // Genuine hard counterfactual negative: matches primary block 0..8 (evading initial diagonal
        // projection) while inverting policy/precondition dimensions 8..24.
        let s_neg_v: Vec<f32> = (0..32)
            .map(|i| {
                let v = (i as f64 * 0.35).cos() as f32;
                if (8..24).contains(&i) {
                    -v * 1.4
                } else {
                    v * 0.96
                }
            })
            .collect();

        let mut pos_map = BTreeMap::new();
        pos_map.insert(0, s_pos_u.clone());
        pos_map.insert(1, s_pos_v);
        let mut neg_map = BTreeMap::new();
        neg_map.insert(0, s_pos_u);
        neg_map.insert(1, s_neg_v);

        let margin_before = sheaf
            .compute_obstruction(&neg_map, &single_edge, 0.15)
            .total_energy
            - sheaf
                .compute_obstruction(&pos_map, &single_edge, 0.15)
                .total_energy;

        for _ in 0..16 {
            sheaf.fine_tune_restriction_maps(&pos_map, &single_edge, 0.08);
            sheaf.csp_repel_counterfactual(&neg_map, &single_edge, 6.0, 0.12);
        }

        let pos_after = sheaf
            .compute_obstruction(&pos_map, &single_edge, 0.15)
            .total_energy;
        let neg_after = sheaf
            .compute_obstruction(&neg_map, &single_edge, 0.15)
            .total_energy;
        let margin_after = neg_after - pos_after;
        assert!(
            margin_after > margin_before + 0.8 && neg_after > pos_after * 3.0,
            "CSP dreaming must widen margin: before={margin_before:.4}, after={margin_after:.4} (pos={pos_after:.4}, neg={neg_after:.4})"
        );
    }
}
