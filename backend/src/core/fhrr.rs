//! Primitive 1: FHRR Holographic Hyperdimensional Algebra Engine (Torus Space T^D).
//!
//! Implements complex unit-torus phase algebra z = exp(i * theta), theta in [-pi, pi)^D:
//!   - Isometric O(D) phase binding (theta_a + theta_b mod 2pi)
//!   - Exact zero-noise conjugate unbinding (theta_a - theta_b mod 2pi)
//!   - Global quasi-orthogonal polarity negation operator N in T^D
//!   - Fractional Power Encoding (FPE) for numeric boundary sensitivity
//!   - Torus holographic similarity sim_T(h1, h2) = (1/D) sum cos(theta1_j - theta2_j)
//!   - Operator-level analogical transfer h_{B'} = h_{A'} o (h_B / h_A)

use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};
use std::sync::RwLock;

use serde::{Deserialize, Serialize};

use crate::domain::Clause;

/// Deterministic FNV-1a 32-bit hash iterating UTF-16 code units for exact cross-runtime parity.
pub fn fnv1a32(input: &str) -> u32 {
    let mut hash: u32 = 0x811c_9dc5;
    for unit in input.encode_utf16() {
        hash ^= u32::from(unit);
        hash = hash.wrapping_mul(0x0100_0193);
    }
    hash
}

/// Deterministic Mulberry32 PRNG producing floats uniformly in `[0.0, 1.0)`.
#[derive(Debug, Clone)]
pub struct Mulberry32 {
    state: u32,
}

impl Mulberry32 {
    /// Create a new seeded Mulberry32 generator.
    pub fn new(seed: u32) -> Self {
        Self { state: seed }
    }

    /// Generate the next deterministic sample in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x6d2b_79f5);
        let mut t = (self.state ^ (self.state >> 15)).wrapping_mul(1 | self.state);
        t = (t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t))) ^ t;
        let out = t ^ (t >> 14);
        f64::from(out) / 4_294_967_296.0
    }
}

/// Wrap an arbitrary phase angle in radians into `[-pi, pi)`.
#[inline]
pub fn wrap_phase(angle: f64) -> f32 {
    let mut r = (angle + PI) % TAU;
    if r < 0.0 {
        r += TAU;
    }
    (r - PI) as f32
}

/// Dimension of the antisymmetric Clifford bivector space `Lambda^2(R^8)`: `C(8, 2) = 28`.
pub const CLIFFORD_VEC_DIM: usize = 8;
pub const CLIFFORD_BIVECTOR_DIM: usize = (CLIFFORD_VEC_DIM * (CLIFFORD_VEC_DIM - 1)) / 2;

/// Holographic FHRR + Clifford bivector encoded state on product manifold `T^D x Lambda^2`.
#[derive(Debug, Clone)]
pub struct FhrrEncodedState {
    pub phase: Vec<f32>,
    pub key: Vec<f32>,
    /// Antisymmetric order-sensitive Clifford wedge bivector `sum_{i<j} w_i w_j (u_i ^ u_j)`.
    pub bivector: Vec<f32>,
}

/// JSON-serializable state snapshot for `FhrrEncoder`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FhrrSerializedState {
    pub dim: usize,
    pub seed: u32,
    pub neg_phase: Vec<f32>,
    pub numeric_base_phase: Vec<f32>,
    pub role_bank: BTreeMap<String, Vec<f32>>,
    pub filler_cache: BTreeMap<String, Vec<f32>>,
}

/// Holographic complex-torus algebra encoder `T^D` with read-concurrent symbol caches.
#[derive(Debug)]
pub struct FhrrEncoder {
    pub dim: usize,
    pub seed: u32,
    pub neg_phase: Vec<f32>,
    numeric_base_phase: Vec<f32>,
    role_bank: RwLock<BTreeMap<String, Vec<f32>>>,
    filler_cache: RwLock<BTreeMap<String, Vec<f32>>>,
}

impl Clone for FhrrEncoder {
    fn clone(&self) -> Self {
        let role_bank = self.role_bank.read().map(|g| g.clone()).unwrap_or_default();
        let filler_cache = self
            .filler_cache
            .read()
            .map(|g| g.clone())
            .unwrap_or_default();
        Self {
            dim: self.dim,
            seed: self.seed,
            neg_phase: self.neg_phase.clone(),
            numeric_base_phase: self.numeric_base_phase.clone(),
            role_bank: RwLock::new(role_bank),
            filler_cache: RwLock::new(filler_cache),
        }
    }
}

impl FhrrEncoder {
    /// Initialize a deterministic FHRR encoder of complex dimension `dim`.
    pub fn new(dim: usize, seed: u32) -> Self {
        let neg_phase = Self::sample_quasi_orthogonal_operator(dim, seed ^ 0x9e37_79b9);
        let numeric_base_phase = Self::sample_uniform_phase(dim, seed ^ 0x85eb_ca6b);
        Self {
            dim,
            seed,
            neg_phase,
            numeric_base_phase,
            role_bank: RwLock::new(BTreeMap::new()),
            filler_cache: RwLock::new(BTreeMap::new()),
        }
    }

    fn sample_quasi_orthogonal_operator(dim: usize, seed: u32) -> Vec<f32> {
        let mut rng = Mulberry32::new(seed);
        let mut phase = Vec::with_capacity(dim);
        for _ in 0..dim {
            let u = rng.next_f64();
            phase.push(((u * 2.0 - 1.0) * PI) as f32);
        }

        let mut sum_cos: f64 = phase.iter().map(|&p| f64::from(p).cos()).sum();
        if (sum_cos / dim as f64).abs() > 0.02 {
            for item in &mut phase {
                if (sum_cos / dim as f64).abs() <= 0.01 {
                    break;
                }
                let c = f64::from(*item).cos();
                if (sum_cos > 0.0 && c > 0.2) || (sum_cos < 0.0 && c < -0.2) {
                    *item = wrap_phase(f64::from(*item) + PI);
                    sum_cos -= 2.0 * c;
                }
            }
        }
        phase
    }

    fn sample_uniform_phase(dim: usize, seed: u32) -> Vec<f32> {
        let mut rng = Mulberry32::new(seed);
        let mut phase = Vec::with_capacity(dim);
        for _ in 0..dim {
            phase.push(((rng.next_f64() * 2.0 - 1.0) * PI) as f32);
        }
        phase
    }

    /// Retrieve or lazily allocate quasi-orthogonal role vector `R_r` in `T^D`.
    pub fn get_role_phase(&self, role: &str) -> Vec<f32> {
        let key = role.trim().to_lowercase();
        if let Ok(bank) = self.role_bank.read() {
            if let Some(existing) = bank.get(&key) {
                return existing.clone();
            }
        }
        let h = fnv1a32(&format!("role::{key}::{}", self.seed));
        let vec = Self::sample_uniform_phase(self.dim, h);
        if let Ok(mut bank) = self.role_bank.write() {
            bank.entry(key).or_insert_with(|| vec.clone());
        }
        vec
    }

    /// Retrieve or lazily allocate deterministic semantic filler vector `phi(v)` in `T^D`.
    pub fn get_token_phase(&self, token: &str) -> Vec<f32> {
        let key = token.trim().to_lowercase();
        if let Ok(cache) = self.filler_cache.read() {
            if let Some(existing) = cache.get(&key) {
                return existing.clone();
            }
        }
        let h = fnv1a32(&format!("filler::{key}::{}", self.seed));
        let vec = Self::sample_uniform_phase(self.dim, h);
        if let Ok(mut cache) = self.filler_cache.write() {
            cache.entry(key).or_insert_with(|| vec.clone());
        }
        vec
    }

    /// Fractional Power Encoding (FPE) binding comparator direction, unit/metric, and log-scaled value.
    pub fn encode_numeric_filler(
        &self,
        comparator: &str,
        numeric_value: f64,
        unit_or_tag: &str,
    ) -> Vec<f32> {
        let comp_phase = self.get_token_phase(&format!("cmp::{comparator}"));
        let tag_phase = self.get_token_phase(&format!("unit::{unit_or_tag}"));
        let sign = if numeric_value > 0.0 {
            1.0
        } else if numeric_value < 0.0 {
            -1.0
        } else {
            0.0
        };
        let signed_log = sign * (1.0 + numeric_value.abs()).ln();
        let mut fpe = Vec::with_capacity(self.dim);
        for &base in &self.numeric_base_phase {
            fpe.push(wrap_phase(f64::from(base) * signed_log * 1.75));
        }
        let bound_tag = Self::bind(&comp_phase, &tag_phase);
        Self::bind(&bound_tag, &fpe)
    }

    /// Complex unit-torus binding: `theta_a o theta_b = wrap(theta_a + theta_b)`.
    pub fn bind(theta_a: &[f32], theta_b: &[f32]) -> Vec<f32> {
        theta_a
            .iter()
            .zip(theta_b.iter())
            .map(|(&a, &b)| wrap_phase(f64::from(a) + f64::from(b)))
            .collect()
    }

    /// Exact zero-noise conjugate unbinding: `theta_a / theta_b = wrap(theta_a - theta_b)`.
    pub fn unbind(theta_a: &[f32], theta_b: &[f32]) -> Vec<f32> {
        theta_a
            .iter()
            .zip(theta_b.iter())
            .map(|(&a, &b)| wrap_phase(f64::from(a) - f64::from(b)))
            .collect()
    }

    /// Apply polarity negation operator `N o theta`.
    pub fn apply_negation(&self, theta: &[f32]) -> Vec<f32> {
        Self::bind(theta, &self.neg_phase)
    }

    /// Torus holographic similarity: `(1/D) * sum cos(theta1_j - theta2_j)`.
    pub fn torus_similarity(phase_a: &[f32], phase_b: &[f32]) -> f64 {
        let dim = phase_a.len().min(phase_b.len());
        if dim == 0 {
            return 0.0;
        }
        let mut acc = 0.0_f64;
        for j in 0..dim {
            acc += (f64::from(phase_a[j]) - f64::from(phase_b[j])).cos();
        }
        acc / dim as f64
    }

    /// Operator-level analogical transfer on the torus group:
    /// `h_{B'} = h_{A'} o (h_B / h_A)`.
    pub fn analogical_transfer(
        phase_a: &[f32],
        phase_b: &[f32],
        phase_a_prime: &[f32],
    ) -> Vec<f32> {
        let transform = Self::unbind(phase_b, phase_a);
        Self::bind(phase_a_prime, &transform)
    }

    /// Project phase vector `theta in [-pi, pi)^D` to real/imag key in `R^{2D}`.
    pub fn phase_to_key(phase: &[f32]) -> Vec<f32> {
        let dim = phase.len();
        let mut key = vec![0.0_f32; dim * 2];
        for (j, &p) in phase.iter().enumerate() {
            let p64 = f64::from(p);
            key[j] = p64.cos() as f32;
            key[dim + j] = p64.sin() as f32;
        }
        key
    }

    /// Project a bound phase vector `theta in T^D` onto an 8-D unit vector `u in R^8`
    /// for exact antisymmetric Clifford wedge product computation `u_i ^ u_j in Lambda^2(R^8)`.
    fn phase_to_clifford_vec(phase: &[f32]) -> [f64; CLIFFORD_VEC_DIM] {
        let mut out = [0.0_f64; CLIFFORD_VEC_DIM];
        if phase.is_empty() {
            return out;
        }
        let block = (phase.len() / CLIFFORD_VEC_DIM).max(1);
        for (slot, dst) in out.iter_mut().enumerate() {
            let start = slot * block;
            let end = if slot + 1 == CLIFFORD_VEC_DIM {
                phase.len()
            } else {
                (start + block).min(phase.len())
            };
            if start >= end {
                continue;
            }
            let mut sum = 0.0_f64;
            for (offset, &p) in phase[start..end].iter().enumerate() {
                let p64 = f64::from(p);
                sum += if (slot + offset) % 2 == 0 {
                    p64.cos()
                } else {
                    p64.sin()
                };
            }
            *dst = sum / (end - start) as f64;
        }
        let norm = out.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 1e-10 {
            for x in &mut out {
                *x /= norm;
            }
        }
        out
    }

    /// Compute exact antisymmetric Clifford wedge bivector `sum_{i<j} w_i w_j (u_i ^ u_j)`.
    /// Reversing the sequence `(A, B) -> (B, A)` strictly negates the bivector (`cos = -1.0`).
    fn compute_clifford_bivector(ordered_vecs: &[([f64; CLIFFORD_VEC_DIM], f64)]) -> Vec<f32> {
        let mut biv = vec![0.0_f64; CLIFFORD_BIVECTOR_DIM];
        if ordered_vecs.len() < 2 {
            return vec![0.0_f32; CLIFFORD_BIVECTOR_DIM];
        }
        for i in 0..ordered_vecs.len() {
            let (ui, wi) = ordered_vecs[i];
            for &(uj, wj) in &ordered_vecs[(i + 1)..] {
                let weight = wi * wj;
                let mut idx = 0;
                for p in 0..CLIFFORD_VEC_DIM {
                    for q in (p + 1)..CLIFFORD_VEC_DIM {
                        biv[idx] += weight * (ui[p] * uj[q] - ui[q] * uj[p]);
                        idx += 1;
                    }
                }
            }
        }
        let norm = biv.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 1e-10 {
            biv.into_iter().map(|x| (x / norm) as f32).collect()
        } else {
            vec![0.0_f32; CLIFFORD_BIVECTOR_DIM]
        }
    }

    /// Cosine similarity between two Clifford bivectors in `Lambda^2(R^8)`.
    /// Returns `None` when either state has no multi-clause ordering energy.
    pub fn bivector_similarity(biv_a: &[f32], biv_b: &[f32]) -> Option<f64> {
        let dim = biv_a.len().min(biv_b.len());
        if dim == 0 {
            return None;
        }
        let mut dot = 0.0_f64;
        let mut na = 0.0_f64;
        let mut nb = 0.0_f64;
        for i in 0..dim {
            let a = f64::from(biv_a[i]);
            let b = f64::from(biv_b[i]);
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
        if na < 1e-8 || nb < 1e-8 {
            return None;
        }
        Some((dot / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0))
    }

    /// Composite product-manifold similarity on `T^D x Lambda^2(R^8)`.
    /// Preserves commutative torus recall while strictly penalizing causal/order inversions.
    pub fn clifford_torus_similarity(
        phase_a: &[f32],
        biv_a: &[f32],
        phase_b: &[f32],
        biv_b: &[f32],
    ) -> f64 {
        let torus = Self::torus_similarity(phase_a, phase_b);
        match Self::bivector_similarity(biv_a, biv_b) {
            Some(biv_sim) if biv_sim < -0.25 => (0.35 * torus + 0.65 * biv_sim).clamp(-1.0, 1.0),
            Some(biv_sim) => (0.78 * torus + 0.22 * biv_sim).clamp(-1.0, 1.0),
            None => torus,
        }
    }

    /// Encode ordered clauses into `T^D x Lambda^2(R^8)` via FHRR torus superposition + Clifford wedge bivector.
    pub fn encode_clauses(&self, clauses: &[Clause]) -> FhrrEncodedState {
        if clauses.is_empty() {
            let zero_phase = self.get_token_phase("__empty__");
            let key = Self::phase_to_key(&zero_phase);
            return FhrrEncodedState {
                phase: zero_phase,
                key,
                bivector: vec![0.0_f32; CLIFFORD_BIVECTOR_DIM],
            };
        }

        let mut acc_real = vec![0.0_f64; self.dim];
        let mut acc_imag = vec![0.0_f64; self.dim];
        let mut ordered_clifford_vecs = Vec::with_capacity(clauses.len());
        let mut causal_clifford_vecs = Vec::new();

        for clause in clauses {
            let role_phase = self.get_role_phase(&clause.role);
            let filler_phase = match (clause.numeric_value, clause.comparator) {
                (Some(num_val), Some(cmp)) => {
                    self.encode_numeric_filler(cmp.as_str(), num_val, &clause.value)
                }
                _ => self.get_token_phase(&clause.value),
            };

            let mut bound = Self::bind(&role_phase, &filler_phase);
            if clause.polarity == 1 {
                bound = Self::bind(&bound, &self.neg_phase);
            }

            let w = clause.weight;
            let cvec = Self::phase_to_clifford_vec(&bound);
            ordered_clifford_vecs.push((cvec, w));
            if clause.role == "causal_step" {
                causal_clifford_vecs.push((cvec, w));
            }
            for j in 0..self.dim {
                let theta = f64::from(bound[j]);
                acc_real[j] += w * theta.cos();
                acc_imag[j] += w * theta.sin();
            }
        }

        let mut norm_phase = vec![0.0_f32; self.dim];
        let mut key = vec![0.0_f32; self.dim * 2];
        for j in 0..self.dim {
            let r = acc_real[j];
            let im = acc_imag[j];
            let mag = r.hypot(im);
            if mag < 1e-10 {
                norm_phase[j] = 0.0;
                key[j] = 1.0;
                key[self.dim + j] = 0.0;
            } else {
                norm_phase[j] = im.atan2(r) as f32;
                key[j] = (r / mag) as f32;
                key[self.dim + j] = (im / mag) as f32;
            }
        }

        let bivector = if causal_clifford_vecs.len() >= 2 {
            Self::compute_clifford_bivector(&causal_clifford_vecs)
        } else {
            Self::compute_clifford_bivector(&ordered_clifford_vecs)
        };

        FhrrEncodedState {
            phase: norm_phase,
            key,
            bivector,
        }
    }

    /// Number of allocated role basis vectors.
    pub fn role_count(&self) -> usize {
        self.role_bank.read().map(|g| g.len()).unwrap_or(0)
    }

    /// Serialize encoder state including deterministic operator & cached symbol banks.
    pub fn serialize(&self) -> FhrrSerializedState {
        let role_bank = self.role_bank.read().map(|g| g.clone()).unwrap_or_default();
        let filler_cache = self
            .filler_cache
            .read()
            .map(|g| g.clone())
            .unwrap_or_default();
        FhrrSerializedState {
            dim: self.dim,
            seed: self.seed,
            neg_phase: self.neg_phase.clone(),
            numeric_base_phase: self.numeric_base_phase.clone(),
            role_bank,
            filler_cache,
        }
    }

    /// Restore an encoder from a previously serialized snapshot.
    pub fn deserialize(data: FhrrSerializedState) -> Self {
        Self {
            dim: data.dim,
            seed: data.seed,
            neg_phase: data.neg_phase,
            numeric_base_phase: data.numeric_base_phase,
            role_bank: RwLock::new(data.role_bank),
            filler_cache: RwLock::new(data.filler_cache),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::NumericComparator;

    #[test]
    fn exact_bind_unbind_inverse_and_polarity_orthogonality() {
        let enc = FhrrEncoder::new(512, 42);
        let a = enc.get_token_phase("open_membership");
        let b = enc.get_role_phase("action");

        let bound = FhrrEncoder::bind(&a, &b);
        let recovered = FhrrEncoder::unbind(&bound, &b);
        for (idx, (&orig, &rec)) in a.iter().zip(recovered.iter()).enumerate() {
            let diff = wrap_phase(f64::from(rec) - f64::from(orig)).abs();
            assert!(diff < 1e-5, "unbind error at {idx}: {diff}");
        }

        let zeros = vec![0.0_f32; 512];
        let neg_id_sim = FhrrEncoder::torus_similarity(&enc.neg_phase, &zeros).abs();
        assert!(neg_id_sim < 0.03, "neg_id_sim={neg_id_sim}");

        let pos = enc.encode_clauses(&[Clause {
            role: "action".into(),
            value: "refund".into(),
            polarity: 0,
            weight: 1.0,
            numeric_value: None,
            comparator: None,
        }]);
        let neg = enc.encode_clauses(&[Clause {
            role: "action".into(),
            value: "refund".into(),
            polarity: 1,
            weight: 1.0,
            numeric_value: None,
            comparator: None,
        }]);
        let flip_sim = FhrrEncoder::torus_similarity(&pos.phase, &neg.phase).abs();
        assert!(flip_sim < 0.03, "flip_sim={flip_sim}");

        let under_500 = enc.encode_clauses(&[Clause {
            role: "constraint".into(),
            value: "budget_cny".into(),
            polarity: 0,
            weight: 1.0,
            numeric_value: Some(500.0),
            comparator: Some(NumericComparator::Le),
        }]);
        let over_500 = enc.encode_clauses(&[Clause {
            role: "constraint".into(),
            value: "budget_cny".into(),
            polarity: 0,
            weight: 1.0,
            numeric_value: Some(500.0),
            comparator: Some(NumericComparator::Ge),
        }]);
        let under_5000 = enc.encode_clauses(&[Clause {
            role: "constraint".into(),
            value: "budget_cny".into(),
            polarity: 0,
            weight: 1.0,
            numeric_value: Some(5000.0),
            comparator: Some(NumericComparator::Le),
        }]);

        assert!(
            FhrrEncoder::torus_similarity(&under_500.phase, &over_500.phase).abs() < 0.15,
            "comparator flip should separate phases"
        );
        assert!(
            FhrrEncoder::torus_similarity(&under_500.phase, &under_5000.phase).abs() < 0.25,
            "magnitude shift should separate phases"
        );
    }

    #[test]
    fn operator_level_analogical_transfer_and_persistence() {
        let enc = FhrrEncoder::new(512, 42);
        let role_a = enc.get_role_phase("action");
        let op_upgrade = enc.get_token_phase("upgrade_transform");
        let tier_basic = enc.get_token_phase("tier_basic");
        let tier_pro = enc.get_token_phase("tier_pro");

        let h_a = FhrrEncoder::bind(&role_a, &tier_basic);
        let h_b = FhrrEncoder::bind(&h_a, &op_upgrade);
        let h_a_prime = FhrrEncoder::bind(&role_a, &tier_pro);
        let expected_b_prime = FhrrEncoder::bind(&h_a_prime, &op_upgrade);

        let transferred = FhrrEncoder::analogical_transfer(&h_a, &h_b, &h_a_prime);
        let sim = FhrrEncoder::torus_similarity(&transferred, &expected_b_prime);
        assert!(sim > 0.9999, "transfer sim={sim}");

        let restored = FhrrEncoder::deserialize(enc.serialize());
        let sim_restored = FhrrEncoder::torus_similarity(
            &restored.get_role_phase("action"),
            &enc.get_role_phase("action"),
        );
        assert!(sim_restored > 0.999999);
    }

    #[test]
    fn clifford_bivector_wedge_strictly_inverts_under_causal_order_reversal() {
        let enc = FhrrEncoder::new(512, 42);
        let c_approve = Clause {
            role: "step".into(),
            value: "security_approval".into(),
            polarity: 0,
            weight: 1.0,
            numeric_value: None,
            comparator: None,
        };
        let c_release = Clause {
            role: "step".into(),
            value: "production_release".into(),
            polarity: 0,
            weight: 1.0,
            numeric_value: None,
            comparator: None,
        };

        let fwd = enc.encode_clauses(&[c_approve.clone(), c_release.clone()]);
        let rev = enc.encode_clauses(&[c_release, c_approve]);

        // Pure commutative FHRR torus cannot distinguish (A -> B) from (B -> A).
        let pure_torus = FhrrEncoder::torus_similarity(&fwd.phase, &rev.phase);
        assert!(pure_torus > 0.9999, "pure_torus={pure_torus}");

        // Antisymmetric Clifford wedge bivector strictly inverts: u ^ v = -(v ^ u).
        let biv_sim = FhrrEncoder::bivector_similarity(&fwd.bivector, &rev.bivector)
            .expect("multi-clause bivector exists");
        assert!(
            biv_sim < -0.999,
            "expected exact antisymmetric inversion -1.0, got {biv_sim}"
        );

        let composite = FhrrEncoder::clifford_torus_similarity(
            &fwd.phase,
            &fwd.bivector,
            &rev.phase,
            &rev.bivector,
        );
        assert!(
            composite < 0.0,
            "composite should penalize order reversal: {composite}"
        );
    }
}
