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
}
