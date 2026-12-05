//! Primitive 2: Surprise-Driven Multi-Timescale Fast-Weight TTT Memory
//! (HOPE Nested Consolidation + Per-Tenant LoRA Adapters + Orthogonal Gradient Projection).
//!
//! Real two-head neural network with exact analytical forward & backward passes:
//!   Backbone:   Linear(keyDim -> hiddenDim) -> SiLU -> LayerNorm(hiddenDim)
//!   val_head:   f_W(h) + scale * B_val^(ns) A_val^(ns) h
//!   rec_head:   g_W(h) + scale * B_rec^(ns) A_rec^(ns) h
//!   forgetGate: alpha_t = 0.05 * sigmoid(w_alpha^T k_t + b_alpha) in [0, 0.05]
//!   HOPE Slow:  EMA slow anchors (w_val_slow, w_rec_slow) preventing forget-gate collapse
//!   OGP Guard:  Modified Gram-Schmidt orthogonal projection G_perp = G (I - U^T U)

use std::collections::BTreeMap;
use std::f64::consts::TAU;

use serde::{Deserialize, Serialize};

use crate::core::fhrr::{fnv1a32, Mulberry32};
use crate::domain::{round_n, DomainShardId, DomainShardStats};

const LN_EPS: f64 = 1e-5;
/// Canonical public namespace that trains the shared OGP-protected base manifold.
pub const PUBLIC_NAMESPACE: &str = "public::default";
/// Low-rank bottleneck dimension for per-tenant fast-weight LoRA adapters.
pub const TENANT_LORA_RANK: usize = 16;
/// Scaling factor `alpha / r` applied to LoRA residual deltas.
const TENANT_LORA_SCALE: f64 = 1.0;
/// Maximum orthonormal basis vectors preserved per OGP subspace (input + hidden).
const MAX_OGP_BASIS: usize = 16;
/// HOPE slow consolidation EMA rate.
const HOPE_SLOW_TAU: f64 = 0.08;

#[inline]
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        let e = (-x).exp();
        1.0 / (1.0 + e)
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn vec_cosine_f32(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for i in 0..n {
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

/// Insert a new direction into an orthonormal basis via Modified Gram-Schmidt.
/// Returns `true` if the vector added a new independent basis direction.
fn mgs_insert(basis: &mut Vec<Vec<f32>>, candidate: &[f32], max_basis: usize) -> bool {
    if candidate.is_empty() || basis.len() >= max_basis {
        return false;
    }
    let mut v: Vec<f64> = candidate.iter().map(|&x| f64::from(x)).collect();
    let orig_norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if orig_norm < 1e-6 {
        return false;
    }
    for u in basis.iter() {
        if u.len() != v.len() {
            continue;
        }
        let dot: f64 = v
            .iter()
            .zip(u.iter())
            .map(|(&vi, &ui)| vi * f64::from(ui))
            .sum();
        for (vi, &ui) in v.iter_mut().zip(u.iter()) {
            *vi -= dot * f64::from(ui);
        }
    }
    let res_norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if res_norm / orig_norm < 0.12 {
        return false;
    }
    let unit: Vec<f32> = v.into_iter().map(|x| (x / res_norm) as f32).collect();
    basis.push(unit);
    true
}

/// Project every row `g_i in R^{cols}` of a row-major matrix gradient onto the orthogonal
/// complement of `basis`: `g_i <- g_i - sum_u (g_i . u) u`.
/// Returns `(orig_norm_sq, removed_norm_sq)` for telemetry.
fn project_rows_orthogonal(mat: &mut [f32], cols: usize, basis: &[Vec<f32>]) -> (f64, f64) {
    if basis.is_empty() || cols == 0 || !mat.len().is_multiple_of(cols) {
        return (0.0, 0.0);
    }
    let rows = mat.len() / cols;
    let mut orig_sq = 0.0_f64;
    let mut removed_sq = 0.0_f64;
    for r in 0..rows {
        let row = &mut mat[r * cols..(r + 1) * cols];
        let mut row_orig = 0.0_f64;
        for &val in row.iter() {
            let f = f64::from(val);
            row_orig += f * f;
        }
        orig_sq += row_orig;
        for u in basis {
            if u.len() != cols {
                continue;
            }
            let mut dot = 0.0_f64;
            for (g, &ui) in row.iter().zip(u.iter()) {
                dot += f64::from(*g) * f64::from(ui);
            }
            if dot.abs() > 1e-12 {
                removed_sq += dot * dot;
                for (g, &ui) in row.iter_mut().zip(u.iter()) {
                    *g = (f64::from(*g) - dot * f64::from(ui)) as f32;
                }
            }
        }
    }
    (orig_sq, removed_sq)
}

/// Forward evaluation and epistemic surprise output.
#[derive(Debug, Clone)]
pub struct TttForwardResult {
    pub v_hat: Vec<f32>,
    pub k_rec: Vec<f32>,
    pub rec_loss: f64,
    pub grad_norm_sq: f64,
    pub surprise: f64,
}

/// Online fast-weight gradient compression hyperparameters (MIRAS Huber + Titans Momentum + OGP).
#[derive(Debug, Clone, Copy)]
pub struct TttUpdateOptions {
    pub eta: f64,
    pub base_lr: f64,
    pub gamma: f64,
    pub clip_norm: f64,
    pub inner_steps: usize,
    /// MIRAS-Yaad Huber attentional bias cutoff `delta`. Use `f64::INFINITY` for classical L2 MSE.
    pub huber_delta: f64,
    /// Enable HOPE slow-anchor decay + Orthogonal Gradient Projection (OGP) for anti-forgetting.
    pub enable_ogp: bool,
}

impl Default for TttUpdateOptions {
    fn default() -> Self {
        Self {
            eta: 0.65,
            base_lr: 0.04,
            gamma: 1.0,
            clip_norm: 1.0,
            inner_steps: 3,
            huber_delta: 0.35,
            enable_ogp: true,
        }
    }
}

/// Telemetry report produced by one online fast-weight update cycle.
#[derive(Debug, Clone)]
pub struct TttUpdateReport {
    pub mem_loss: f64,
    pub val_loss: f64,
    pub rec_loss: f64,
    pub grad_norm_before_clip: f64,
    pub forget_alpha: f64,
    pub theta_t: f64,
    pub huber_clamped_ratio: f64,
    pub surprise_momentum: f64,
    pub ogp_projected_ratio: f64,
    pub lora_adapter_used: bool,
}

/// Per-tenant low-rank LoRA fast-weight residual adapter (`delta W = scale * B @ A`).
/// Isolates tenant-specific online adaptations from both the shared public manifold and other tenants.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TenantLoraAdapter {
    pub rank: usize,
    pub scale: f64,
    pub a_val: Vec<f32>,
    pub b_val: Vec<f32>,
    pub a_rec: Vec<f32>,
    pub b_rec: Vec<f32>,
    pub m_a_val: Vec<f32>,
    pub m_b_val: Vec<f32>,
    pub m_a_rec: Vec<f32>,
    pub m_b_rec: Vec<f32>,
    pub update_count: usize,
    pub avg_surprise: f64,
    pub surprise_momentum: f64,
}

impl TenantLoraAdapter {
    /// Orthonormalize rows of an `r x cols` matrix via Modified Gram-Schmidt so low-rank
    /// tenant projections form a well-conditioned Stiefel / Johnson-Lindenstrauss frame.
    fn init_orthonormal_rows(rows: usize, cols: usize, rng: &mut Mulberry32) -> Vec<f32> {
        let mut mat = SurpriseTttMemory::init_matrix(rows * cols, 1.0, rng);
        for r in 0..rows {
            let mut v: Vec<f64> = (0..cols).map(|c| f64::from(mat[r * cols + c])).collect();
            for prev in 0..r {
                let mut dot = 0.0_f64;
                for c in 0..cols {
                    dot += v[c] * f64::from(mat[prev * cols + c]);
                }
                for c in 0..cols {
                    v[c] -= dot * f64::from(mat[prev * cols + c]);
                }
            }
            let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-6);
            for c in 0..cols {
                mat[r * cols + c] = (v[c] / norm) as f32;
            }
        }
        mat
    }

    /// Construct a canonical LoRA adapter (`A` row-orthonormal Stiefel frame, `B` zero-initialized
    /// so initial forward predictions match the shared slow backbone identically).
    pub fn new(key_dim: usize, val_dim: usize, hidden_dim: usize, seed: u32) -> Self {
        let rank = TENANT_LORA_RANK.min(hidden_dim.max(1));
        let mut rng = Mulberry32::new(seed);
        let a_val = Self::init_orthonormal_rows(rank, hidden_dim, &mut rng);
        let b_val = vec![0.0_f32; val_dim * rank];
        let a_rec = Self::init_orthonormal_rows(rank, hidden_dim, &mut rng);
        let b_rec = vec![0.0_f32; key_dim * rank];
        Self {
            rank,
            scale: TENANT_LORA_SCALE,
            m_a_val: vec![0.0_f32; a_val.len()],
            m_b_val: vec![0.0_f32; b_val.len()],
            m_a_rec: vec![0.0_f32; a_rec.len()],
            m_b_rec: vec![0.0_f32; b_rec.len()],
            a_val,
            b_val,
            a_rec,
            b_rec,
            update_count: 0,
            avg_surprise: 0.0,
            surprise_momentum: 0.0,
        }
    }

    fn apply_residual(
        &self,
        h: &[f32],
        v_hat: &mut [f32],
        k_rec: &mut [f32],
    ) -> (Vec<f64>, Vec<f64>) {
        let r = self.rank;
        let hidden = h.len();
        let mut z_val = vec![0.0_f64; r];
        let mut z_rec = vec![0.0_f64; r];
        for ri in 0..r {
            let row = ri * hidden;
            let mut sv = 0.0_f64;
            let mut sr = 0.0_f64;
            for j in 0..hidden {
                let hj = f64::from(h[j]);
                sv += f64::from(self.a_val[row + j]) * hj;
                sr += f64::from(self.a_rec[row + j]) * hj;
            }
            z_val[ri] = sv;
            z_rec[ri] = sr;
        }
        for (i, v) in v_hat.iter_mut().enumerate() {
            let row = i * r;
            let mut delta = 0.0_f64;
            for ri in 0..r {
                delta += f64::from(self.b_val[row + ri]) * z_val[ri];
            }
            *v = (f64::from(*v) + self.scale * delta) as f32;
        }
        for (i, kr) in k_rec.iter_mut().enumerate() {
            let row = i * r;
            let mut delta = 0.0_f64;
            for ri in 0..r {
                delta += f64::from(self.b_rec[row + ri]) * z_rec[ri];
            }
            *kr = (f64::from(*kr) + self.scale * delta) as f32;
        }
        (z_val, z_rec)
    }
}

/// JSON-serializable state for a single domain fast-weight TTT shard.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SerializedTttShard {
    pub key_dim: usize,
    pub val_dim: usize,
    pub hidden_dim: usize,
    pub update_count: usize,
    pub avg_surprise: f64,
    pub last_forget_alpha: f64,
    pub last_grad_norm: f64,
    #[serde(default)]
    pub surprise_momentum: f64,
    #[serde(default)]
    pub last_huber_clamped_ratio: f64,
    pub params: BTreeMap<String, Vec<f32>>,
    pub momentum: BTreeMap<String, Vec<f32>>,
    #[serde(default)]
    pub w_val_slow: Vec<f32>,
    #[serde(default)]
    pub w_rec_slow: Vec<f32>,
    #[serde(default)]
    pub ogp_key_basis: Vec<Vec<f32>>,
    #[serde(default)]
    pub ogp_hidden_basis: Vec<Vec<f32>>,
    #[serde(default)]
    pub tenant_adapters: BTreeMap<String, TenantLoraAdapter>,
}

struct ForwardCache {
    z1: Vec<f32>,
    xhat: Vec<f32>,
    inv_std: f64,
    h: Vec<f32>,
    v_hat: Vec<f32>,
    k_rec: Vec<f32>,
}

/// Analytical gradients matching named parameter buffers.
pub struct GradientEvaluation {
    pub val_loss: f64,
    pub rec_loss: f64,
    pub total_loss: f64,
    pub huber_clamped_ratio: f64,
    pub grads: BTreeMap<String, Vec<f32>>,
    v_hat: Vec<f32>,
    k_rec: Vec<f32>,
}

/// Multi-Timescale Titans/HOPE Fast-Weight Neural Memory with MIRAS Huber Bias,
/// Per-Namespace Tenant LoRA Isolation, and Orthogonal Gradient Projection (OGP).
#[derive(Debug, Clone)]
pub struct SurpriseTttMemory {
    pub key_dim: usize,
    pub val_dim: usize,
    pub hidden_dim: usize,

    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub ln_gamma: Vec<f32>,
    pub ln_beta: Vec<f32>,
    pub w_val: Vec<f32>,
    pub b_val: Vec<f32>,
    pub w_rec: Vec<f32>,
    pub b_rec: Vec<f32>,
    pub w_forget: Vec<f32>,
    pub b_forget: Vec<f32>,

    /// HOPE slow-timescale consolidated anchors (prevents forget-gate decay toward zero).
    pub w_val_slow: Vec<f32>,
    pub w_rec_slow: Vec<f32>,
    /// OGP protected orthonormal subspaces for previously consolidated tasks.
    pub ogp_key_basis: Vec<Vec<f32>>,
    pub ogp_hidden_basis: Vec<Vec<f32>>,
    /// Tracks the last converged key so switching to a distinct task auto-consolidates the prior task.
    last_converged_key: Option<Vec<f32>>,
    /// Isolated per-tenant LoRA fast-weight adapters keyed by `namespace`.
    pub tenant_adapters: BTreeMap<String, TenantLoraAdapter>,

    momentum: BTreeMap<String, Vec<f32>>,

    pub update_count: usize,
    pub avg_surprise: f64,
    pub last_forget_alpha: f64,
    pub last_grad_norm: f64,
    pub surprise_momentum: f64,
    pub last_huber_clamped_ratio: f64,
    pub last_ogp_projected_ratio: f64,
}

impl SurpriseTttMemory {
    /// Construct a Kaiming-initialized fast-weight network with HOPE slow anchors and momentum buffers.
    pub fn new(key_dim: usize, val_dim: usize, hidden_dim: usize, seed: u32) -> Self {
        let mut rng = Mulberry32::new(seed);
        let kaiming = |fan_in: usize| (2.0 / fan_in as f64).sqrt();

        let w1 = Self::init_matrix(hidden_dim * key_dim, kaiming(key_dim) * 0.5, &mut rng);
        let b1 = vec![0.0_f32; hidden_dim];
        let ln_gamma = vec![1.0_f32; hidden_dim];
        let ln_beta = vec![0.0_f32; hidden_dim];
        let w_val = Self::init_matrix(val_dim * hidden_dim, kaiming(hidden_dim) * 0.5, &mut rng);
        let b_val = vec![0.0_f32; val_dim];
        let w_rec = Self::init_matrix(key_dim * hidden_dim, kaiming(hidden_dim) * 0.5, &mut rng);
        let b_rec = vec![0.0_f32; key_dim];
        let w_forget = Self::init_matrix(key_dim, 0.02 / (key_dim as f64).sqrt(), &mut rng);
        let b_forget = vec![-3.2_f32];

        let w_val_slow = w_val.clone();
        let w_rec_slow = w_rec.clone();

        let mut momentum = BTreeMap::new();
        for (name, len) in [
            ("w1", w1.len()),
            ("b1", b1.len()),
            ("lnGamma", ln_gamma.len()),
            ("lnBeta", ln_beta.len()),
            ("wVal", w_val.len()),
            ("bVal", b_val.len()),
            ("wRec", w_rec.len()),
            ("bRec", b_rec.len()),
            ("wForget", w_forget.len()),
            ("bForget", b_forget.len()),
        ] {
            momentum.insert(name.to_string(), vec![0.0_f32; len]);
        }

        Self {
            key_dim,
            val_dim,
            hidden_dim,
            w1,
            b1,
            ln_gamma,
            ln_beta,
            w_val,
            b_val,
            w_rec,
            b_rec,
            w_forget,
            b_forget,
            w_val_slow,
            w_rec_slow,
            ogp_key_basis: Vec::new(),
            ogp_hidden_basis: Vec::new(),
            last_converged_key: None,
            tenant_adapters: BTreeMap::new(),
            momentum,
            update_count: 0,
            avg_surprise: 0.0,
            last_forget_alpha: 0.0,
            last_grad_norm: 0.0,
            surprise_momentum: 0.0,
            last_huber_clamped_ratio: 0.0,
            last_ogp_projected_ratio: 0.0,
        }
    }

    pub(crate) fn init_matrix(size: usize, std: f64, rng: &mut Mulberry32) -> Vec<f32> {
        let mut out = vec![0.0_f32; size];
        let mut i = 0;
        while i < size {
            let u1 = rng.next_f64().max(1e-7);
            let u2 = rng.next_f64();
            let mag = std * (-2.0 * u1.ln()).sqrt();
            let ang = TAU * u2;
            out[i] = (mag * ang.cos()) as f32;
            if i + 1 < size {
                out[i + 1] = (mag * ang.sin()) as f32;
            }
            i += 2;
        }
        out
    }

    fn forward_cache(&self, k: &[f32]) -> ForwardCache {
        let cap_k = self.key_dim;
        let cap_h = self.hidden_dim;
        let cap_v = self.val_dim;

        let mut z1 = vec![0.0_f32; cap_h];
        let mut silu = vec![0.0_f64; cap_h];
        for i in 0..cap_h {
            let row = i * cap_k;
            let mut sum = f64::from(self.b1[i]);
            for j in 0..cap_k {
                sum += f64::from(self.w1[row + j]) * f64::from(k[j]);
            }
            z1[i] = sum as f32;
            silu[i] = sum * sigmoid(sum);
        }

        let mean = silu.iter().sum::<f64>() / cap_h as f64;
        let variance = silu
            .iter()
            .map(|&s| {
                let d = s - mean;
                d * d
            })
            .sum::<f64>()
            / cap_h as f64;
        let inv_std = 1.0 / (variance + LN_EPS).sqrt();

        let mut xhat = vec![0.0_f32; cap_h];
        let mut h = vec![0.0_f32; cap_h];
        for i in 0..cap_h {
            let xh = (silu[i] - mean) * inv_std;
            xhat[i] = xh as f32;
            h[i] = (f64::from(self.ln_gamma[i]) * xh + f64::from(self.ln_beta[i])) as f32;
        }

        let mut v_hat = vec![0.0_f32; cap_v];
        for i in 0..cap_v {
            let row = i * cap_h;
            let mut sum = f64::from(self.b_val[i]);
            for j in 0..cap_h {
                sum += f64::from(self.w_val[row + j]) * f64::from(h[j]);
            }
            v_hat[i] = sum as f32;
        }

        let mut k_rec = vec![0.0_f32; cap_k];
        for i in 0..cap_k {
            let row = i * cap_h;
            let mut sum = f64::from(self.b_rec[i]);
            for j in 0..cap_h {
                sum += f64::from(self.w_rec[row + j]) * f64::from(h[j]);
            }
            k_rec[i] = sum as f32;
        }

        ForwardCache {
            z1,
            xhat,
            inv_std,
            h,
            v_hat,
            k_rec,
        }
    }

    /// MIRAS-Yaad scaled Huber loss `2 * L_delta(e)` and exact derivative w.r.t. `e`.
    /// Matches `e^2` identically inside `|e| <= delta` and saturates gradient at `+-2*delta`
    /// beyond `delta` to neutralize adversarial memory poisoning outliers.
    #[inline]
    fn huber_loss_and_grad(diff: f64, delta: f64) -> (f64, f64, bool) {
        let abs_d = diff.abs();
        if !delta.is_finite() || abs_d <= delta {
            (diff * diff, 2.0 * diff, false)
        } else {
            let loss = 2.0 * delta * (abs_d - 0.5 * delta);
            let grad = 2.0 * delta * diff.signum();
            (loss, grad, true)
        }
    }

    /// Exact analytical backpropagation using MIRAS Huber robust attentional bias (default `delta = 0.35`).
    pub fn compute_gradients(
        &self,
        k: &[f32],
        v_target: Option<&[f32]>,
        val_weight: f64,
        rec_weight: f64,
    ) -> GradientEvaluation {
        self.compute_gradients_with_bias(k, v_target, val_weight, rec_weight, 0.35)
    }

    /// Exact analytical backpropagation parameterized by Huber cutoff `huber_delta`
    /// (`f64::INFINITY` recovers classical L2 MSE).
    pub fn compute_gradients_with_bias(
        &self,
        k: &[f32],
        v_target: Option<&[f32]>,
        val_weight: f64,
        rec_weight: f64,
        huber_delta: f64,
    ) -> GradientEvaluation {
        let cache = self.forward_cache(k);
        let cap_k = self.key_dim;
        let cap_h = self.hidden_dim;
        let cap_v = self.val_dim;

        let mut val_loss = 0.0_f64;
        let mut rec_loss = 0.0_f64;
        let mut val_clamped_count = 0_usize;
        let mut val_total_coords = 0_usize;
        let mut rec_clamped_count = 0_usize;
        let mut rec_total_coords = 0_usize;
        let mut dh = vec![0.0_f64; cap_h];
        let mut grads = BTreeMap::new();

        if val_weight > 0.0 {
            if let Some(target) = v_target {
                let mut dw_val = vec![0.0_f32; cap_v * cap_h];
                let mut db_val = vec![0.0_f32; cap_v];
                let scale_v = val_weight / cap_v as f64;

                for i in 0..cap_v {
                    let diff = f64::from(cache.v_hat[i]) - f64::from(target[i]);
                    let (l_i, g_i, clamped) = Self::huber_loss_and_grad(diff, huber_delta);
                    val_loss += l_i;
                    if clamped {
                        val_clamped_count += 1;
                    }
                    val_total_coords += 1;
                    let dy = g_i * scale_v;
                    db_val[i] = dy as f32;
                    let row = i * cap_h;
                    for j in 0..cap_h {
                        dw_val[row + j] = (dy * f64::from(cache.h[j])) as f32;
                        dh[j] += f64::from(self.w_val[row + j]) * dy;
                    }
                }
                val_loss /= cap_v as f64;
                grads.insert("wVal".to_string(), dw_val);
                grads.insert("bVal".to_string(), db_val);
            }
        }

        if rec_weight > 0.0 {
            let mut dw_rec = vec![0.0_f32; cap_k * cap_h];
            let mut db_rec = vec![0.0_f32; cap_k];
            let scale_k = rec_weight / cap_k as f64;

            for i in 0..cap_k {
                let diff = f64::from(cache.k_rec[i]) - f64::from(k[i]);
                let (l_i, g_i, clamped) = Self::huber_loss_and_grad(diff, huber_delta);
                rec_loss += l_i;
                if clamped {
                    rec_clamped_count += 1;
                }
                rec_total_coords += 1;
                let dy = g_i * scale_k;
                db_rec[i] = dy as f32;
                let row = i * cap_h;
                for j in 0..cap_h {
                    dw_rec[row + j] = (dy * f64::from(cache.h[j])) as f32;
                    dh[j] += f64::from(self.w_rec[row + j]) * dy;
                }
            }
            rec_loss /= cap_k as f64;
            grads.insert("wRec".to_string(), dw_rec);
            grads.insert("bRec".to_string(), db_rec);
        }

        // LayerNorm backward
        let mut d_ln_gamma = vec![0.0_f32; cap_h];
        let mut d_ln_beta = vec![0.0_f32; cap_h];
        let mut dxhat = vec![0.0_f64; cap_h];
        let mut sum_dxhat = 0.0_f64;
        let mut sum_dxhat_xhat = 0.0_f64;

        for i in 0..cap_h {
            let xh = f64::from(cache.xhat[i]);
            d_ln_gamma[i] = (dh[i] * xh) as f32;
            d_ln_beta[i] = dh[i] as f32;
            let dxh = dh[i] * f64::from(self.ln_gamma[i]);
            dxhat[i] = dxh;
            sum_dxhat += dxh;
            sum_dxhat_xhat += dxh * xh;
        }

        let mut d_silu = vec![0.0_f64; cap_h];
        let factor = cache.inv_std / cap_h as f64;
        for i in 0..cap_h {
            d_silu[i] = factor
                * (cap_h as f64 * dxhat[i] - sum_dxhat - f64::from(cache.xhat[i]) * sum_dxhat_xhat);
        }

        // SiLU backward
        let mut dz1 = vec![0.0_f64; cap_h];
        for i in 0..cap_h {
            let z = f64::from(cache.z1[i]);
            let s = sigmoid(z);
            let d_act = s * (1.0 + z * (1.0 - s));
            dz1[i] = d_silu[i] * d_act;
        }

        // Linear1 backward
        let mut dw1 = vec![0.0_f32; cap_h * cap_k];
        let mut db1 = vec![0.0_f32; cap_h];
        for i in 0..cap_h {
            let dz = dz1[i];
            db1[i] = dz as f32;
            let row = i * cap_k;
            for j in 0..cap_k {
                dw1[row + j] = (dz * f64::from(k[j])) as f32;
            }
        }

        grads.insert("lnGamma".to_string(), d_ln_gamma);
        grads.insert("lnBeta".to_string(), d_ln_beta);
        grads.insert("w1".to_string(), dw1);
        grads.insert("b1".to_string(), db1);

        let total_loss = val_weight * val_loss + rec_weight * rec_loss;
        let huber_clamped_ratio = if val_total_coords > 0 {
            val_clamped_count as f64 / val_total_coords as f64
        } else if rec_total_coords > 0 {
            rec_clamped_count as f64 / rec_total_coords as f64
        } else {
            0.0
        };
        GradientEvaluation {
            val_loss,
            rec_loss,
            total_loss,
            huber_clamped_ratio,
            grads,
            v_hat: cache.v_hat,
            k_rec: cache.k_rec,
        }
    }

    /// Consolidate a mastered key's input & hidden subspaces into the HOPE slow anchor + OGP basis.
    /// Future base-manifold updates on new tasks will be projected orthogonal to these directions.
    pub fn consolidate_ogp_anchor(&mut self, k: &[f32]) -> bool {
        let max_key_basis = MAX_OGP_BASIS.min(self.key_dim / 3).max(1);
        let max_hidden_basis = MAX_OGP_BASIS.min(self.hidden_dim / 3).max(1);
        let cache = self.forward_cache(k);
        let added_k = mgs_insert(&mut self.ogp_key_basis, k, max_key_basis);
        let added_h = mgs_insert(&mut self.ogp_hidden_basis, &cache.h, max_hidden_basis);
        if added_k || added_h {
            self.w_val_slow.copy_from_slice(&self.w_val);
            self.w_rec_slow.copy_from_slice(&self.w_rec);
            true
        } else {
            false
        }
    }

    /// Number of orthonormal hidden directions currently protected by OGP.
    pub fn ogp_basis_len(&self) -> usize {
        self.ogp_hidden_basis.len()
    }

    /// Number of active per-tenant LoRA adapters stored in this shard.
    pub fn tenant_adapter_count(&self) -> usize {
        self.tenant_adapters.len()
    }

    /// Pure read-only (`&self`) namespace-aware forward deduction + Pre-Oracle Epistemic Surprise.
    /// Safe for unlimited concurrent readers under a shared `RwLock::read()` guard.
    pub fn forward_with_surprise_readonly(
        &self,
        namespace: &str,
        k: &[f32],
        beta: f64,
    ) -> TttForwardResult {
        if namespace == PUBLIC_NAMESPACE {
            let eval = self.compute_gradients(k, None, 0.0, 1.0);
            let grad_norm_sq: f64 = eval
                .grads
                .values()
                .flat_map(|g| g.iter())
                .map(|&v| {
                    let f = f64::from(v);
                    f * f
                })
                .sum();
            let surprise = eval.rec_loss + beta * grad_norm_sq;
            return TttForwardResult {
                v_hat: eval.v_hat,
                k_rec: eval.k_rec,
                rec_loss: eval.rec_loss,
                grad_norm_sq,
                surprise,
            };
        }

        let mut cache = self.forward_cache(k);
        let key_dim = self.key_dim;
        let hidden_dim = self.hidden_dim;
        let (z_rec, has_adapter, rank, scale) =
            if let Some(adapter) = self.tenant_adapters.get(namespace) {
                let (_, zr) = adapter.apply_residual(&cache.h, &mut cache.v_hat, &mut cache.k_rec);
                (zr, true, adapter.rank, adapter.scale)
            } else {
                (Vec::new(), false, 0, TENANT_LORA_SCALE)
            };

        let mut rec_loss = 0.0_f64;
        let scale_k = 1.0 / key_dim as f64;
        let mut dy_rec = vec![0.0_f64; key_dim];
        for i in 0..key_dim {
            let diff = f64::from(cache.k_rec[i]) - f64::from(k[i]);
            let (l_i, g_i, _) = Self::huber_loss_and_grad(diff, 0.35);
            rec_loss += l_i;
            dy_rec[i] = g_i * scale_k;
        }
        rec_loss /= key_dim as f64;

        let grad_norm_sq = if has_adapter {
            let z_norm_sq: f64 = z_rec.iter().map(|&z| z * z).sum();
            let dy_norm_sq: f64 = dy_rec.iter().map(|&d| d * d).sum();
            let scale_sq = scale * scale;
            dy_norm_sq * (1.0 + scale_sq * z_norm_sq / rank.max(1) as f64)
        } else {
            let h_norm_sq: f64 = cache
                .h
                .iter()
                .map(|&v| {
                    let f = f64::from(v);
                    f * f
                })
                .sum();
            let dy_norm_sq: f64 = dy_rec.iter().map(|&d| d * d).sum();
            dy_norm_sq * (1.0 + h_norm_sq.min(hidden_dim as f64))
        };

        let surprise = rec_loss + beta * grad_norm_sq;
        TttForwardResult {
            v_hat: cache.v_hat,
            k_rec: cache.k_rec,
            rec_loss,
            grad_norm_sq,
            surprise,
        }
    }

    /// Update rolling EMA surprise telemetry during brief write commit.
    pub fn record_surprise_ema(&mut self, namespace: &str, surprise: f64) {
        if namespace == PUBLIC_NAMESPACE {
            self.avg_surprise = if self.avg_surprise == 0.0 {
                surprise
            } else {
                0.9 * self.avg_surprise + 0.1 * surprise
            };
        } else if let Some(adapter) = self.tenant_adapters.get_mut(namespace) {
            adapter.avg_surprise = if adapter.avg_surprise == 0.0 {
                surprise
            } else {
                0.9 * adapter.avg_surprise + 0.1 * surprise
            };
        }
    }

    /// Non-mutating forward deduction + Pre-Oracle Epistemic Surprise `S_pre(x_t)` on the public manifold.
    pub fn forward_with_surprise(&mut self, k: &[f32], beta: f64) -> TttForwardResult {
        self.forward_with_surprise_for_namespace(PUBLIC_NAMESPACE, k, beta)
    }

    /// Namespace-aware forward deduction + Pre-Oracle Epistemic Surprise.
    /// Isolated tenant namespaces add their private LoRA residual (`scale * B_ns A_ns h`) on top
    /// of the shared slow backbone without reading or perturbing any other tenant's adapter.
    pub fn forward_with_surprise_for_namespace(
        &mut self,
        namespace: &str,
        k: &[f32],
        beta: f64,
    ) -> TttForwardResult {
        let res = self.forward_with_surprise_readonly(namespace, k, beta);
        self.record_surprise_ema(namespace, res.surprise);
        res
    }

    /// Compute data-driven forget gate `alpha_t in [0, 0.05]`.
    pub fn compute_forget_gate(&self, k: &[f32]) -> f64 {
        let mut logit = f64::from(self.b_forget[0]);
        for j in 0..self.key_dim {
            logit += f64::from(self.w_forget[j]) * f64::from(k[j]);
        }
        0.05 * sigmoid(logit)
    }

    /// Titans/HOPE online fast-weight gradient compression update on the public base manifold.
    pub fn ttt_online_update(
        &mut self,
        k: &[f32],
        v_target: &[f32],
        opts: TttUpdateOptions,
    ) -> TttUpdateReport {
        self.ttt_online_update_for_namespace(PUBLIC_NAMESPACE, k, v_target, opts)
    }

    /// Namespace-isolated fast-weight online update:
    /// - For `public::default`, updates the shared base network with HOPE slow-anchor decay + OGP.
    /// - For any tenant namespace, updates ONLY that tenant's private rank-8 LoRA adapter,
    ///   guaranteeing bit-exact `0.000000` fast-weight drift for every other tenant.
    pub fn ttt_online_update_for_namespace(
        &mut self,
        namespace: &str,
        k: &[f32],
        v_target: &[f32],
        opts: TttUpdateOptions,
    ) -> TttUpdateReport {
        if namespace != PUBLIC_NAMESPACE {
            return self.update_tenant_lora(namespace, k, v_target, opts);
        }

        // Auto-consolidate prior mastered key when switching to a distinct key in OGP mode.
        let prev_mastered_hit = opts.enable_ogp
            && self
                .last_converged_key
                .as_ref()
                .map(|prev| vec_cosine_f32(prev, k) > 0.85)
                .unwrap_or(false);
        if opts.enable_ogp && !prev_mastered_hit {
            let should_consolidate_prev = self
                .last_converged_key
                .as_ref()
                .map(|prev| vec_cosine_f32(prev, k) < 0.65 && self.update_count >= 48)
                .unwrap_or(false);
            if should_consolidate_prev {
                if let Some(prev_k) = self.last_converged_key.take() {
                    self.consolidate_ogp_anchor(&prev_k);
                }
            }
        }

        let mut last_report = TttUpdateReport {
            mem_loss: 0.0,
            val_loss: 0.0,
            rec_loss: 0.0,
            grad_norm_before_clip: 0.0,
            forget_alpha: 0.0,
            theta_t: opts.base_lr,
            huber_clamped_ratio: 0.0,
            surprise_momentum: self.surprise_momentum,
            ogp_projected_ratio: 0.0,
            lora_adapter_used: false,
        };

        let ogp_active = opts.enable_ogp && !self.ogp_hidden_basis.is_empty();

        for _ in 0..opts.inner_steps {
            let mut eval = self.compute_gradients_with_bias(
                k,
                Some(v_target),
                1.0,
                opts.gamma,
                opts.huber_delta,
            );

            let mut ogp_orig_sq = 0.0_f64;
            let mut ogp_removed_sq = 0.0_f64;
            if ogp_active {
                if let Some(dw1) = eval.grads.get_mut("w1") {
                    let (o, r) = project_rows_orthogonal(dw1, self.key_dim, &self.ogp_key_basis);
                    ogp_orig_sq += o;
                    ogp_removed_sq += r;
                }
                if let Some(dw_val) = eval.grads.get_mut("wVal") {
                    let (o, r) =
                        project_rows_orthogonal(dw_val, self.hidden_dim, &self.ogp_hidden_basis);
                    ogp_orig_sq += o;
                    ogp_removed_sq += r;
                }
                // Dampen backbone & value biases when prior tasks are locked so new tasks learn
                // inside the orthogonal matrix subspace without value drift, while keeping bRec free
                // to track self-supervised epistemic familiarity.
                for bias_name in ["b1", "lnGamma", "lnBeta", "bVal"] {
                    if let Some(gb) = eval.grads.get_mut(bias_name) {
                        for g in gb.iter_mut() {
                            *g *= 0.05;
                        }
                    }
                }
            }
            let ogp_projected_ratio = if ogp_orig_sq > 1e-12 {
                (ogp_removed_sq / ogp_orig_sq).sqrt().clamp(0.0, 1.0)
            } else {
                0.0
            };

            let total_norm_sq: f64 = eval
                .grads
                .values()
                .flat_map(|g| g.iter())
                .map(|&v| {
                    let f = f64::from(v);
                    f * f
                })
                .sum();
            let total_norm = total_norm_sq.sqrt();
            let clip_scale = if total_norm > opts.clip_norm {
                opts.clip_norm / (total_norm + 1e-8)
            } else {
                1.0
            };

            self.surprise_momentum = 0.7 * self.surprise_momentum + 0.3 * eval.total_loss;
            let alpha_t = self.compute_forget_gate(k).clamp(0.0, 0.05);
            let momentum_gain = (1.0 + self.surprise_momentum.max(0.0).ln_1p()).min(2.6);
            let theta_t = opts.base_lr * momentum_gain;
            let decay_factor = 1.0 - alpha_t;

            // Update momentum and parameters with HOPE slow-anchor preservation when OGP is active.
            for (name, param) in [
                ("w1", &mut self.w1),
                ("b1", &mut self.b1),
                ("lnGamma", &mut self.ln_gamma),
                ("lnBeta", &mut self.ln_beta),
                ("wVal", &mut self.w_val),
                ("bVal", &mut self.b_val),
                ("wRec", &mut self.w_rec),
                ("bRec", &mut self.b_rec),
                ("wForget", &mut self.w_forget),
                ("bForget", &mut self.b_forget),
            ] {
                if let (Some(g), Some(m)) = (eval.grads.get(name), self.momentum.get_mut(name)) {
                    for i in 0..param.len() {
                        let m_new =
                            opts.eta * f64::from(m[i]) - theta_t * (f64::from(g[i]) * clip_scale);
                        m[i] = m_new as f32;
                    }
                    if ogp_active {
                        match name {
                            "w1" => {
                                project_rows_orthogonal(m, self.key_dim, &self.ogp_key_basis);
                            }
                            "wVal" => {
                                project_rows_orthogonal(m, self.hidden_dim, &self.ogp_hidden_basis);
                            }
                            _ => {}
                        }
                    }

                    let slow_anchor = if ogp_active {
                        match name {
                            "wVal" => Some(self.w_val_slow.as_slice()),
                            _ => None,
                        }
                    } else {
                        None
                    };

                    if let Some(anchor) = slow_anchor {
                        for i in 0..param.len() {
                            let base = f64::from(anchor[i]);
                            let delta = f64::from(param[i]) - base;
                            param[i] = (base + decay_factor * delta + f64::from(m[i])) as f32;
                        }
                    } else if ogp_active {
                        // Avoid exponential weight-decay shrinkage on protected backbone matrices.
                        for i in 0..param.len() {
                            param[i] = (f64::from(param[i]) + f64::from(m[i])) as f32;
                        }
                    } else {
                        for i in 0..param.len() {
                            param[i] =
                                (decay_factor * f64::from(param[i]) + f64::from(m[i])) as f32;
                        }
                    }
                }
            }

            // HOPE slow consolidation EMA when not locked or gently tracking stable fast weights.
            if !ogp_active {
                for (s, &f) in self.w_val_slow.iter_mut().zip(self.w_val.iter()) {
                    *s = ((1.0 - HOPE_SLOW_TAU) * f64::from(*s) + HOPE_SLOW_TAU * f64::from(f))
                        as f32;
                }
                for (s, &f) in self.w_rec_slow.iter_mut().zip(self.w_rec.iter()) {
                    *s = ((1.0 - HOPE_SLOW_TAU) * f64::from(*s) + HOPE_SLOW_TAU * f64::from(f))
                        as f32;
                }
            }

            self.update_count += 1;
            self.last_forget_alpha = alpha_t;
            self.last_grad_norm = total_norm;
            self.last_huber_clamped_ratio = eval.huber_clamped_ratio;
            self.last_ogp_projected_ratio = ogp_projected_ratio;
            last_report = TttUpdateReport {
                mem_loss: eval.total_loss,
                val_loss: eval.val_loss,
                rec_loss: eval.rec_loss,
                grad_norm_before_clip: total_norm,
                forget_alpha: alpha_t,
                theta_t,
                huber_clamped_ratio: eval.huber_clamped_ratio,
                surprise_momentum: self.surprise_momentum,
                ogp_projected_ratio,
                lora_adapter_used: false,
            };
        }

        if opts.enable_ogp && self.update_count >= 36 && last_report.val_loss < 0.015 {
            self.last_converged_key = Some(k.to_vec());
        }

        last_report
    }

    fn update_tenant_lora(
        &mut self,
        namespace: &str,
        k: &[f32],
        v_target: &[f32],
        opts: TttUpdateOptions,
    ) -> TttUpdateReport {
        let base_cache = self.forward_cache(k);
        let key_dim = self.key_dim;
        let val_dim = self.val_dim;
        let hidden_dim = self.hidden_dim;
        let alpha_t = self.compute_forget_gate(k).clamp(0.0, 0.05);

        let adapter = self
            .tenant_adapters
            .entry(namespace.to_string())
            .or_insert_with(|| {
                TenantLoraAdapter::new(
                    key_dim,
                    val_dim,
                    hidden_dim,
                    fnv1a32(&format!("lora::{namespace}")),
                )
            });

        let r = adapter.rank;
        let scale = adapter.scale;
        let mut last_report = TttUpdateReport {
            mem_loss: 0.0,
            val_loss: 0.0,
            rec_loss: 0.0,
            grad_norm_before_clip: 0.0,
            forget_alpha: alpha_t,
            theta_t: opts.base_lr,
            huber_clamped_ratio: 0.0,
            surprise_momentum: adapter.surprise_momentum,
            ogp_projected_ratio: 0.0,
            lora_adapter_used: true,
        };

        let steps = opts.inner_steps.max(12);
        for _ in 0..steps {
            let mut v_hat = base_cache.v_hat.clone();
            let mut k_rec = base_cache.k_rec.clone();
            let (z_val, z_rec) = adapter.apply_residual(&base_cache.h, &mut v_hat, &mut k_rec);

            let mut val_loss = 0.0_f64;
            let mut clamped_val = 0_usize;
            let mut d_b_val = vec![0.0_f32; val_dim * r];
            let mut dz_val = vec![0.0_f64; r];
            let scale_v = 1.0 / val_dim as f64;
            for i in 0..val_dim {
                let diff = f64::from(v_hat[i]) - f64::from(v_target[i]);
                let (l_i, g_i, clamped) = Self::huber_loss_and_grad(diff, opts.huber_delta);
                val_loss += l_i;
                if clamped {
                    clamped_val += 1;
                }
                let dy = g_i * scale_v;
                let row = i * r;
                for ri in 0..r {
                    d_b_val[row + ri] = (scale * dy * z_val[ri]) as f32;
                    dz_val[ri] += scale * f64::from(adapter.b_val[row + ri]) * dy;
                }
            }
            val_loss /= val_dim as f64;

            let mut d_a_val = vec![0.0_f32; r * hidden_dim];
            for (ri, &dz) in dz_val.iter().enumerate().take(r) {
                let row = ri * hidden_dim;
                for j in 0..hidden_dim {
                    d_a_val[row + j] = (dz * f64::from(base_cache.h[j])) as f32;
                }
            }

            let mut rec_loss = 0.0_f64;
            let mut d_b_rec = vec![0.0_f32; key_dim * r];
            let mut dz_rec = vec![0.0_f64; r];
            let scale_k = opts.gamma / key_dim as f64;
            for i in 0..key_dim {
                let diff = f64::from(k_rec[i]) - f64::from(k[i]);
                let (l_i, g_i, _) = Self::huber_loss_and_grad(diff, opts.huber_delta);
                rec_loss += l_i;
                let dy = g_i * scale_k;
                let row = i * r;
                for ri in 0..r {
                    d_b_rec[row + ri] = (scale * dy * z_rec[ri]) as f32;
                    dz_rec[ri] += scale * f64::from(adapter.b_rec[row + ri]) * dy;
                }
            }
            rec_loss /= key_dim as f64;

            let mut d_a_rec = vec![0.0_f32; r * hidden_dim];
            for (ri, &dz) in dz_rec.iter().enumerate().take(r) {
                let row = ri * hidden_dim;
                for j in 0..hidden_dim {
                    d_a_rec[row + j] = (dz * f64::from(base_cache.h[j])) as f32;
                }
            }

            let val_norm_sq: f64 = d_a_val
                .iter()
                .chain(d_b_val.iter())
                .map(|&v| {
                    let f = f64::from(v);
                    f * f
                })
                .sum();
            let rec_norm_sq: f64 = d_a_rec
                .iter()
                .chain(d_b_rec.iter())
                .map(|&v| {
                    let f = f64::from(v);
                    f * f
                })
                .sum();
            let val_norm = val_norm_sq.sqrt();
            let rec_norm = rec_norm_sq.sqrt();
            let total_norm = (val_norm_sq + rec_norm_sq).sqrt();
            let clip_val = if val_norm > opts.clip_norm {
                opts.clip_norm / (val_norm + 1e-8)
            } else {
                1.0
            };
            let clip_rec = if rec_norm > opts.clip_norm {
                opts.clip_norm / (rec_norm + 1e-8)
            } else {
                1.0
            };

            let total_loss = val_loss + opts.gamma * rec_loss;
            adapter.surprise_momentum = 0.7 * adapter.surprise_momentum + 0.3 * total_loss;
            let lr_ratio = (opts.base_lr / 0.04).clamp(0.25, 2.5);
            // Monotone Normalized Subspace (Kaczmarz) contraction on orthonormal Stiefel projections:
            // contracts Huber-clamped errors smoothly to zero across all nodes without overshoot.
            let z_val_norm_sq: f64 = z_val.iter().map(|&z| z * z).sum();
            let z_rec_norm_sq: f64 = z_rec.iter().map(|&z| z * z).sum();
            let s2 = (scale * scale).max(1e-6);
            let eta_lora = 0.05;
            let theta_a = opts.base_lr * 0.04;
            let theta_b_val =
                ((0.55 * lr_ratio * val_dim as f64) / (2.0 * s2 * z_val_norm_sq.max(0.5))).min(4.0);
            let theta_b_rec = ((0.45 * lr_ratio * key_dim as f64)
                / (2.0 * s2 * opts.gamma.max(0.1) * z_rec_norm_sq.max(0.5)))
            .min(28.0);
            let decay_factor = 1.0 - alpha_t * 0.05;

            for (param, grad, mom, lr, clip) in [
                (
                    &mut adapter.a_val,
                    &d_a_val,
                    &mut adapter.m_a_val,
                    theta_a,
                    clip_val,
                ),
                (
                    &mut adapter.b_val,
                    &d_b_val,
                    &mut adapter.m_b_val,
                    theta_b_val,
                    clip_val,
                ),
                (
                    &mut adapter.a_rec,
                    &d_a_rec,
                    &mut adapter.m_a_rec,
                    theta_a,
                    clip_rec,
                ),
                (
                    &mut adapter.b_rec,
                    &d_b_rec,
                    &mut adapter.m_b_rec,
                    theta_b_rec,
                    clip_rec,
                ),
            ] {
                for i in 0..param.len() {
                    let m_new = eta_lora * f64::from(mom[i]) - lr * (f64::from(grad[i]) * clip);
                    mom[i] = m_new as f32;
                    param[i] = (decay_factor * f64::from(param[i]) + m_new) as f32;
                }
            }

            adapter.update_count += 1;
            let huber_clamped_ratio = clamped_val as f64 / val_dim.max(1) as f64;
            last_report = TttUpdateReport {
                mem_loss: total_loss,
                val_loss,
                rec_loss,
                grad_norm_before_clip: total_norm,
                forget_alpha: alpha_t,
                theta_t: theta_b_val,
                huber_clamped_ratio,
                surprise_momentum: adapter.surprise_momentum,
                ogp_projected_ratio: 0.0,
                lora_adapter_used: true,
            };
        }

        self.update_count += steps;
        self.last_forget_alpha = alpha_t;
        self.last_grad_norm = last_report.grad_norm_before_clip;
        self.last_huber_clamped_ratio = last_report.huber_clamped_ratio;
        last_report
    }

    /// Snapshot all weights, HOPE slow anchors, OGP subspaces, and tenant LoRA adapters.
    pub fn serialize(&self) -> SerializedTttShard {
        let mut params = BTreeMap::new();
        params.insert("w1".into(), self.w1.clone());
        params.insert("b1".into(), self.b1.clone());
        params.insert("lnGamma".into(), self.ln_gamma.clone());
        params.insert("lnBeta".into(), self.ln_beta.clone());
        params.insert("wVal".into(), self.w_val.clone());
        params.insert("bVal".into(), self.b_val.clone());
        params.insert("wRec".into(), self.w_rec.clone());
        params.insert("bRec".into(), self.b_rec.clone());
        params.insert("wForget".into(), self.w_forget.clone());
        params.insert("bForget".into(), self.b_forget.clone());

        SerializedTttShard {
            key_dim: self.key_dim,
            val_dim: self.val_dim,
            hidden_dim: self.hidden_dim,
            update_count: self.update_count,
            avg_surprise: self.avg_surprise,
            last_forget_alpha: self.last_forget_alpha,
            last_grad_norm: self.last_grad_norm,
            surprise_momentum: self.surprise_momentum,
            last_huber_clamped_ratio: self.last_huber_clamped_ratio,
            params,
            momentum: self.momentum.clone(),
            w_val_slow: self.w_val_slow.clone(),
            w_rec_slow: self.w_rec_slow.clone(),
            ogp_key_basis: self.ogp_key_basis.clone(),
            ogp_hidden_basis: self.ogp_hidden_basis.clone(),
            tenant_adapters: self.tenant_adapters.clone(),
        }
    }

    /// Restore a shard from serialized tensors, HOPE slow anchors, OGP basis, and LoRA adapters.
    pub fn deserialize(data: SerializedTttShard) -> Self {
        let mut mem = Self::new(data.key_dim, data.val_dim, data.hidden_dim, 101);
        mem.update_count = data.update_count;
        mem.avg_surprise = data.avg_surprise;
        mem.last_forget_alpha = data.last_forget_alpha;
        mem.last_grad_norm = data.last_grad_norm;
        mem.surprise_momentum = data.surprise_momentum;
        mem.last_huber_clamped_ratio = data.last_huber_clamped_ratio;

        let copy_vec = |src: Option<&Vec<f32>>, dst: &mut Vec<f32>| {
            if let Some(s) = src {
                if s.len() == dst.len() {
                    dst.copy_from_slice(s);
                }
            }
        };

        copy_vec(data.params.get("w1"), &mut mem.w1);
        copy_vec(data.params.get("b1"), &mut mem.b1);
        copy_vec(data.params.get("lnGamma"), &mut mem.ln_gamma);
        copy_vec(data.params.get("lnBeta"), &mut mem.ln_beta);
        copy_vec(data.params.get("wVal"), &mut mem.w_val);
        copy_vec(data.params.get("bVal"), &mut mem.b_val);
        copy_vec(data.params.get("wRec"), &mut mem.w_rec);
        copy_vec(data.params.get("bRec"), &mut mem.b_rec);
        copy_vec(data.params.get("wForget"), &mut mem.w_forget);
        copy_vec(data.params.get("bForget"), &mut mem.b_forget);

        if data.w_val_slow.len() == mem.w_val_slow.len() {
            mem.w_val_slow.copy_from_slice(&data.w_val_slow);
        } else {
            mem.w_val_slow.copy_from_slice(&mem.w_val);
        }
        if data.w_rec_slow.len() == mem.w_rec_slow.len() {
            mem.w_rec_slow.copy_from_slice(&data.w_rec_slow);
        } else {
            mem.w_rec_slow.copy_from_slice(&mem.w_rec);
        }

        mem.ogp_key_basis = data.ogp_key_basis;
        mem.ogp_hidden_basis = data.ogp_hidden_basis;
        mem.tenant_adapters = data.tenant_adapters;

        for (name, values) in data.momentum {
            if let Some(dst) = mem.momentum.get_mut(&name) {
                if values.len() == dst.len() {
                    dst.copy_from_slice(&values);
                }
            }
        }

        mem
    }
}

/// JSON-serializable state for all domain-isolated TTT shards.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SerializedDomainShardedTtt {
    pub key_dim: usize,
    pub val_dim: usize,
    pub hidden_dim: usize,
    pub shards: BTreeMap<DomainShardId, SerializedTttShard>,
}

/// Domain-sharded fast-weight TTT memory isolating online updates per domain & tenant namespace.
#[derive(Debug, Clone)]
pub struct DomainShardedTttMemory {
    pub key_dim: usize,
    pub val_dim: usize,
    pub hidden_dim: usize,
    shards: BTreeMap<DomainShardId, SurpriseTttMemory>,
}

impl DomainShardedTttMemory {
    /// Initialize isolated TTT shards across all canonical domains.
    pub fn new(key_dim: usize, val_dim: usize, hidden_dim: usize, base_seed: u32) -> Self {
        let mut shards = BTreeMap::new();
        for &domain in &DomainShardId::ALL {
            let shard_seed = fnv1a32(&format!("shard::{}::{base_seed}", domain.as_str()));
            shards.insert(
                domain,
                SurpriseTttMemory::new(key_dim, val_dim, hidden_dim, shard_seed),
            );
        }
        Self {
            key_dim,
            val_dim,
            hidden_dim,
            shards,
        }
    }

    fn get_shard_mut(&mut self, domain: DomainShardId) -> &mut SurpriseTttMemory {
        self.shards.entry(domain).or_insert_with(|| {
            SurpriseTttMemory::new(
                self.key_dim,
                self.val_dim,
                self.hidden_dim,
                fnv1a32(domain.as_str()),
            )
        })
    }

    /// Pure read-only (`&self`) namespace-aware forward deduction + epistemic surprise.
    /// Allows unlimited parallel readers under `RwLock::read()`.
    pub fn forward_with_surprise_readonly(
        &self,
        domain: DomainShardId,
        namespace: &str,
        k: &[f32],
        beta: f64,
    ) -> TttForwardResult {
        if let Some(shard) = self.shards.get(&domain) {
            shard.forward_with_surprise_readonly(namespace, k, beta)
        } else {
            let fallback = SurpriseTttMemory::new(
                self.key_dim,
                self.val_dim,
                self.hidden_dim,
                fnv1a32(domain.as_str()),
            );
            fallback.forward_with_surprise_readonly(namespace, k, beta)
        }
    }

    /// Record surprise EMA telemetry on the corresponding domain shard during Phase-3 write commit.
    pub fn record_surprise_ema(&mut self, domain: DomainShardId, namespace: &str, surprise: f64) {
        self.get_shard_mut(domain)
            .record_surprise_ema(namespace, surprise);
    }

    /// Evaluate forward deduction and epistemic surprise on a specific domain shard (public namespace).
    pub fn forward_with_surprise(
        &mut self,
        domain: DomainShardId,
        k: &[f32],
        beta: f64,
    ) -> TttForwardResult {
        self.get_shard_mut(domain).forward_with_surprise(k, beta)
    }

    /// Namespace-aware forward deduction + epistemic surprise using tenant-private LoRA adapters.
    pub fn forward_with_surprise_for_namespace(
        &mut self,
        domain: DomainShardId,
        namespace: &str,
        k: &[f32],
        beta: f64,
    ) -> TttForwardResult {
        self.get_shard_mut(domain)
            .forward_with_surprise_for_namespace(namespace, k, beta)
    }

    /// Run momentum fast-weight update inside a single domain shard (public namespace).
    pub fn ttt_online_update(
        &mut self,
        domain: DomainShardId,
        k: &[f32],
        v_target: &[f32],
        opts: TttUpdateOptions,
    ) -> TttUpdateReport {
        self.get_shard_mut(domain)
            .ttt_online_update(k, v_target, opts)
    }

    /// Run namespace-isolated fast-weight update (shared OGP base for public, private LoRA for tenants).
    pub fn ttt_online_update_for_namespace(
        &mut self,
        domain: DomainShardId,
        namespace: &str,
        k: &[f32],
        v_target: &[f32],
        opts: TttUpdateOptions,
    ) -> TttUpdateReport {
        self.get_shard_mut(domain)
            .ttt_online_update_for_namespace(namespace, k, v_target, opts)
    }

    /// Explicitly consolidate a mastered key into the domain shard's HOPE slow anchor & OGP subspace.
    pub fn consolidate_ogp_anchor(&mut self, domain: DomainShardId, k: &[f32]) -> bool {
        self.get_shard_mut(domain).consolidate_ogp_anchor(k)
    }

    /// Total count of active tenant LoRA adapters across all domain shards.
    pub fn total_tenant_lora_adapters(&self) -> usize {
        self.shards
            .values()
            .map(SurpriseTttMemory::tenant_adapter_count)
            .sum()
    }

    /// Total count of protected OGP hidden basis directions across all domain shards.
    pub fn total_ogp_basis_vectors(&self) -> usize {
        self.shards
            .values()
            .map(SurpriseTttMemory::ogp_basis_len)
            .sum()
    }

    /// Collect shard telemetry paired with stored skeleton counts.
    pub fn stats(&self, skeleton_counts: &BTreeMap<DomainShardId, usize>) -> Vec<DomainShardStats> {
        DomainShardId::ALL
            .iter()
            .filter_map(|domain| {
                self.shards.get(domain).map(|shard| DomainShardStats {
                    domain: *domain,
                    update_count: shard.update_count,
                    avg_surprise: round_n(shard.avg_surprise, 5),
                    last_forget_alpha: round_n(shard.last_forget_alpha, 5),
                    last_grad_norm: round_n(shard.last_grad_norm, 5),
                    skeleton_count: *skeleton_counts.get(domain).unwrap_or(&0),
                })
            })
            .collect()
    }

    /// Snapshot all shards for disk persistence.
    pub fn serialize(&self) -> SerializedDomainShardedTtt {
        let shards = self
            .shards
            .iter()
            .map(|(&domain, shard)| (domain, shard.serialize()))
            .collect();
        SerializedDomainShardedTtt {
            key_dim: self.key_dim,
            val_dim: self.val_dim,
            hidden_dim: self.hidden_dim,
            shards,
        }
    }

    /// Rehydrate domain shards from checkpoint data.
    pub fn deserialize(data: SerializedDomainShardedTtt) -> Self {
        let mut mgr = Self::new(data.key_dim, data.val_dim, data.hidden_dim, 101);
        for (domain, shard_data) in data.shards {
            mgr.shards
                .insert(domain, SurpriseTttMemory::deserialize(shard_data));
        }
        mgr
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::fhrr::FhrrEncoder;
    use crate::domain::Clause;

    #[test]
    fn analytical_backpropagation_matches_finite_differences() {
        let mut mem = SurpriseTttMemory::new(16, 6, 8, 99);
        let enc = FhrrEncoder::new(8, 7);
        let k = enc
            .encode_clauses(&[Clause {
                role: "act".into(),
                value: "check".into(),
                polarity: 0,
                weight: 1.0,
                numeric_value: None,
                comparator: None,
            }])
            .key;
        let v_target = [0.4_f32, -0.2, 0.7, -0.5, 0.1, 0.9];
        let eval = mem.compute_gradients(&k, Some(&v_target), 1.0, 0.5);
        let eps = 1e-3_f32;

        let check = |mem: &mut SurpriseTttMemory, name: &str, indices: &[usize]| {
            let grad = eval.grads.get(name).expect("gradient key exists");
            for &idx in indices {
                let orig = match name {
                    "wVal" => mem.w_val[idx],
                    "wRec" => mem.w_rec[idx],
                    "lnGamma" => mem.ln_gamma[idx],
                    "lnBeta" => mem.ln_beta[idx],
                    "w1" => mem.w1[idx],
                    _ => unreachable!(),
                };
                let set_val = |m: &mut SurpriseTttMemory, v: f32| match name {
                    "wVal" => m.w_val[idx] = v,
                    "wRec" => m.w_rec[idx] = v,
                    "lnGamma" => m.ln_gamma[idx] = v,
                    "lnBeta" => m.ln_beta[idx] = v,
                    "w1" => m.w1[idx] = v,
                    _ => unreachable!(),
                };
                set_val(mem, orig + eps);
                let loss_plus = mem
                    .compute_gradients(&k, Some(&v_target), 1.0, 0.5)
                    .total_loss;
                set_val(mem, orig - eps);
                let loss_minus = mem
                    .compute_gradients(&k, Some(&v_target), 1.0, 0.5)
                    .total_loss;
                set_val(mem, orig);

                let num_grad = (loss_plus - loss_minus) / (2.0 * f64::from(eps));
                let ana_grad = f64::from(grad[idx]);
                let rel_err =
                    (num_grad - ana_grad).abs() / (num_grad.abs() + ana_grad.abs()).max(1e-3);
                assert!(
                    rel_err < 0.02,
                    "mismatch on {name}[{idx}]: ana={ana_grad}, num={num_grad}, rel={rel_err}"
                );
            }
        };

        check(&mut mem, "wVal", &[0, 5, 13]);
        check(&mut mem, "wRec", &[0, 7, 21]);
        check(&mut mem, "lnGamma", &[0, 3, 7]);
        check(&mut mem, "lnBeta", &[1, 4]);
        check(&mut mem, "w1", &[0, 17, 45]);
    }

    #[test]
    fn online_compression_reduces_surprise_and_isolates_shards() {
        let enc = FhrrEncoder::new(256, 42);
        let mut sharded = DomainShardedTttMemory::new(512, 32, 64, 101);

        let k_seen = enc
            .encode_clauses(&[
                Clause {
                    role: "action".into(),
                    value: "activate".into(),
                    polarity: 0,
                    weight: 1.0,
                    numeric_value: None,
                    comparator: None,
                },
                Clause {
                    role: "entity".into(),
                    value: "membership".into(),
                    polarity: 0,
                    weight: 1.0,
                    numeric_value: None,
                    comparator: None,
                },
            ])
            .key;
        let k_unseen = enc
            .encode_clauses(&[
                Clause {
                    role: "action".into(),
                    value: "cancel".into(),
                    polarity: 1,
                    weight: 1.0,
                    numeric_value: None,
                    comparator: None,
                },
                Clause {
                    role: "entity".into(),
                    value: "firewall".into(),
                    polarity: 0,
                    weight: 1.0,
                    numeric_value: None,
                    comparator: None,
                },
            ])
            .key;

        let v_target: Vec<f32> = (0..32).map(|i| (i as f64 * 0.5).sin() as f32).collect();

        let before_seen = sharded.forward_with_surprise(DomainShardId::Subscription, &k_seen, 0.25);
        let before_finance = sharded.forward_with_surprise(DomainShardId::Finance, &k_seen, 0.25);

        let mut report = sharded.ttt_online_update(
            DomainShardId::Subscription,
            &k_seen,
            &v_target,
            TttUpdateOptions {
                inner_steps: 6,
                base_lr: 0.05,
                ..Default::default()
            },
        );
        for _ in 0..5 {
            report = sharded.ttt_online_update(
                DomainShardId::Subscription,
                &k_seen,
                &v_target,
                TttUpdateOptions {
                    inner_steps: 4,
                    base_lr: 0.04,
                    ..Default::default()
                },
            );
        }
        assert!((0.0..=0.05).contains(&report.forget_alpha));

        let after_seen = sharded.forward_with_surprise(DomainShardId::Subscription, &k_seen, 0.25);
        let after_unseen =
            sharded.forward_with_surprise(DomainShardId::Subscription, &k_unseen, 0.25);
        let after_finance = sharded.forward_with_surprise(DomainShardId::Finance, &k_seen, 0.25);

        assert!(after_seen.surprise < before_seen.surprise * 0.5);
        assert!(after_seen.surprise < after_unseen.surprise * 0.6);

        let mse: f64 = after_seen
            .v_hat
            .iter()
            .zip(v_target.iter())
            .map(|(&a, &b)| {
                let d = f64::from(a) - f64::from(b);
                d * d
            })
            .sum::<f64>()
            / 32.0;
        assert!(mse < 0.05, "mse={mse}");
        assert_eq!(after_finance.surprise, before_finance.surprise);

        let restored = DomainShardedTttMemory::deserialize(sharded.serialize());
        let mut restored_mut = restored;
        let out = restored_mut.forward_with_surprise(DomainShardId::Subscription, &k_seen, 0.25);
        assert!((out.surprise - after_seen.surprise).abs() < 1e-6);
    }

    #[test]
    fn miras_huber_attentional_bias_resists_adversarial_outlier_poisoning() {
        let enc = FhrrEncoder::new(64, 17);
        let k_clean = enc
            .encode_clauses(&[Clause {
                role: "action".into(),
                value: "approve_reimbursement".into(),
                polarity: 0,
                weight: 1.0,
                numeric_value: None,
                comparator: None,
            }])
            .key;
        let v_clean: Vec<f32> = (0..16).map(|i| ((i as f64) * 0.4).sin() as f32).collect();
        let v_poison: Vec<f32> = vec![45.0_f32; 16]; // Extreme outlier poisoning spike

        let mut mem_l2 = SurpriseTttMemory::new(128, 16, 32, 303);
        let mut mem_huber = SurpriseTttMemory::new(128, 16, 32, 303);

        for _ in 0..8 {
            mem_l2.ttt_online_update(
                &k_clean,
                &v_clean,
                TttUpdateOptions {
                    huber_delta: f64::INFINITY,
                    clip_norm: 100.0,
                    ..Default::default()
                },
            );
            mem_huber.ttt_online_update(
                &k_clean,
                &v_clean,
                TttUpdateOptions {
                    huber_delta: 0.35,
                    clip_norm: 100.0,
                    ..Default::default()
                },
            );
        }

        let rep_l2 = mem_l2.ttt_online_update(
            &k_clean,
            &v_poison,
            TttUpdateOptions {
                huber_delta: f64::INFINITY,
                clip_norm: 100.0,
                inner_steps: 2,
                ..Default::default()
            },
        );
        let rep_huber = mem_huber.ttt_online_update(
            &k_clean,
            &v_poison,
            TttUpdateOptions {
                huber_delta: 0.35,
                clip_norm: 100.0,
                inner_steps: 2,
                ..Default::default()
            },
        );

        assert!(rep_huber.huber_clamped_ratio > 0.5);
        assert!(
            rep_huber.grad_norm_before_clip < rep_l2.grad_norm_before_clip * 0.1,
            "Huber should damp outlier gradient sharply: huber={}, l2={}",
            rep_huber.grad_norm_before_clip,
            rep_l2.grad_norm_before_clip
        );

        let pred_l2 = mem_l2.forward_with_surprise(&k_clean, 0.25).v_hat;
        let pred_huber = mem_huber.forward_with_surprise(&k_clean, 0.25).v_hat;
        let mse = |a: &[f32], b: &[f32]| -> f64 {
            a.iter()
                .zip(b.iter())
                .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
                .sum::<f64>()
                / a.len() as f64
        };
        let err_l2 = mse(&pred_l2, &v_clean);
        let err_huber = mse(&pred_huber, &v_clean);
        assert!(
            err_huber < err_l2 * 0.15,
            "Huber should retain clean memory under poisoning: err_huber={err_huber}, err_l2={err_l2}"
        );
    }

    #[test]
    fn tenant_lora_adapters_guarantee_zero_cross_tenant_weight_interference() {
        let enc = FhrrEncoder::new(128, 73);
        let mut mem = SurpriseTttMemory::new(256, 24, 64, 505);

        let k_shared = enc
            .encode_clauses(&[Clause {
                role: "action".into(),
                value: "approve_quota".into(),
                polarity: 0,
                weight: 1.0,
                numeric_value: None,
                comparator: None,
            }])
            .key;
        let v_tenant_a: Vec<f32> = (0..24).map(|i| (i as f64 * 0.3).sin() as f32).collect();
        let v_tenant_b: Vec<f32> = (0..24).map(|i| -(i as f64 * 0.3).cos() as f32).collect();

        // Warm Tenant B first so it has an active LoRA adapter.
        for _ in 0..8 {
            mem.ttt_online_update_for_namespace(
                "tenant:beta",
                &k_shared,
                &v_tenant_b,
                TttUpdateOptions {
                    inner_steps: 4,
                    ..Default::default()
                },
            );
        }
        let b_before = mem.forward_with_surprise_for_namespace("tenant:beta", &k_shared, 0.25);

        // Heavily train Tenant A on the exact same key with an opposite target vector.
        for _ in 0..16 {
            let rep = mem.ttt_online_update_for_namespace(
                "tenant:alpha",
                &k_shared,
                &v_tenant_a,
                TttUpdateOptions {
                    inner_steps: 4,
                    ..Default::default()
                },
            );
            assert!(rep.lora_adapter_used);
        }

        let b_after = mem.forward_with_surprise_for_namespace("tenant:beta", &k_shared, 0.25);
        let a_after = mem.forward_with_surprise_for_namespace("tenant:alpha", &k_shared, 0.25);

        let max_b_drift = b_before
            .v_hat
            .iter()
            .zip(b_after.v_hat.iter())
            .map(|(&x, &y)| (f64::from(x) - f64::from(y)).abs())
            .fold(0.0_f64, f64::max);
        assert_eq!(
            max_b_drift, 0.0,
            "Tenant A LoRA training must cause exactly 0.0 drift on Tenant B"
        );
        assert_eq!(b_before.surprise, b_after.surprise);

        let mse_a: f64 = a_after
            .v_hat
            .iter()
            .zip(v_tenant_a.iter())
            .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
            .sum::<f64>()
            / 24.0;
        assert!(
            mse_a < 0.08,
            "Tenant A LoRA should converge cleanly: mse={mse_a}"
        );
        assert_eq!(mem.tenant_adapter_count(), 2);
    }

    #[test]
    fn orthogonal_gradient_projection_prevents_catastrophic_forgetting_across_tasks() {
        let mut enc = FhrrEncoder::new(128, 91);
        let mut mem_plain = SurpriseTttMemory::new(256, 24, 64, 707);
        let mut mem_ogp = SurpriseTttMemory::new(256, 24, 64, 707);

        let make_task = |enc: &mut FhrrEncoder, idx: usize| {
            let k = enc
                .encode_clauses(&[
                    Clause {
                        role: "task".into(),
                        value: format!("workflow_domain_{idx}"),
                        polarity: 0,
                        weight: 1.0,
                        numeric_value: None,
                        comparator: None,
                    },
                    Clause {
                        role: "policy".into(),
                        value: format!("rule_variant_{idx}"),
                        polarity: (idx % 2) as u8,
                        weight: 1.0,
                        numeric_value: None,
                        comparator: None,
                    },
                ])
                .key;
            let v: Vec<f32> = (0..24)
                .map(|j| (((idx as f64 + 1.0) * (j as f64 + 0.5) * 0.45).sin()) as f32)
                .collect();
            (k, v)
        };

        let (k0, v0) = make_task(&mut enc, 0);
        for _ in 0..10 {
            mem_plain.ttt_online_update(
                &k0,
                &v0,
                TttUpdateOptions {
                    enable_ogp: false,
                    inner_steps: 4,
                    ..Default::default()
                },
            );
            mem_ogp.ttt_online_update(
                &k0,
                &v0,
                TttUpdateOptions {
                    enable_ogp: true,
                    inner_steps: 4,
                    ..Default::default()
                },
            );
        }
        mem_ogp.consolidate_ogp_anchor(&k0);
        assert_eq!(mem_ogp.ogp_basis_len(), 1);

        let mse = |a: &[f32], b: &[f32]| -> f64 {
            a.iter()
                .zip(b.iter())
                .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
                .sum::<f64>()
                / a.len() as f64
        };

        let before_ogp = mse(&mem_ogp.forward_with_surprise(&k0, 0.25).v_hat, &v0);
        assert!(
            before_ogp < 0.05,
            "Task 0 should converge before drift: {before_ogp}"
        );

        // Stream 10 interfering sequential tasks.
        for t in 1..=10 {
            let (kt, vt) = make_task(&mut enc, t);
            for _ in 0..4 {
                mem_plain.ttt_online_update(
                    &kt,
                    &vt,
                    TttUpdateOptions {
                        enable_ogp: false,
                        inner_steps: 3,
                        ..Default::default()
                    },
                );
                mem_ogp.ttt_online_update(
                    &kt,
                    &vt,
                    TttUpdateOptions {
                        enable_ogp: true,
                        inner_steps: 3,
                        ..Default::default()
                    },
                );
            }
        }

        let after_plain = mse(&mem_plain.forward_with_surprise(&k0, 0.25).v_hat, &v0);
        let after_ogp = mse(&mem_ogp.forward_with_surprise(&k0, 0.25).v_hat, &v0);
        assert!(
            after_ogp < after_plain * 0.45,
            "HOPE + OGP must sharply reduce Task 0 catastrophic forgetting: ogp={after_ogp}, plain={after_plain}"
        );
    }
}
