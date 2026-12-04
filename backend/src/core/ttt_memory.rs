//! Primitive 2: Surprise-Driven Fast-Weight TTT Memory (Titans-Style Momentum Fast Weights).
//!
//! Real two-head neural network with exact analytical forward & backward passes:
//!   Backbone:   Linear(keyDim -> hiddenDim) -> SiLU -> LayerNorm(hiddenDim)
//!   val_head:   f_W: Linear(hiddenDim -> valDim)
//!   rec_head:   g_W: Linear(hiddenDim -> keyDim)
//!   forgetGate: alpha_t = 0.05 * sigmoid(w_alpha^T k_t + b_alpha) in [0, 0.05]

use std::collections::BTreeMap;
use std::f64::consts::TAU;

use serde::{Deserialize, Serialize};

use crate::core::fhrr::{fnv1a32, Mulberry32};
use crate::domain::{round_n, DomainShardId, DomainShardStats};

const LN_EPS: f64 = 1e-5;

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

/// Forward evaluation and epistemic surprise output.
#[derive(Debug, Clone)]
pub struct TttForwardResult {
    pub v_hat: Vec<f32>,
    pub k_rec: Vec<f32>,
    pub rec_loss: f64,
    pub grad_norm_sq: f64,
    pub surprise: f64,
}

/// Online fast-weight gradient compression hyperparameters.
#[derive(Debug, Clone, Copy)]
pub struct TttUpdateOptions {
    pub eta: f64,
    pub base_lr: f64,
    pub gamma: f64,
    pub clip_norm: f64,
    pub inner_steps: usize,
}

impl Default for TttUpdateOptions {
    fn default() -> Self {
        Self {
            eta: 0.65,
            base_lr: 0.04,
            gamma: 1.0,
            clip_norm: 1.0,
            inner_steps: 3,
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
    pub params: BTreeMap<String, Vec<f32>>,
    pub momentum: BTreeMap<String, Vec<f32>>,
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
    pub grads: BTreeMap<String, Vec<f32>>,
    v_hat: Vec<f32>,
    k_rec: Vec<f32>,
}

/// Titans-style Momentum Fast-Weight Neural Memory Network.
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

    momentum: BTreeMap<String, Vec<f32>>,

    pub update_count: usize,
    pub avg_surprise: f64,
    pub last_forget_alpha: f64,
    pub last_grad_norm: f64,
}

impl SurpriseTttMemory {
    /// Construct a Kaiming-initialized fast-weight network with momentum buffers.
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
            momentum,
            update_count: 0,
            avg_surprise: 0.0,
            last_forget_alpha: 0.0,
            last_grad_norm: 0.0,
        }
    }

    fn init_matrix(size: usize, std: f64, rng: &mut Mulberry32) -> Vec<f32> {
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

    /// Exact analytical backpropagation for `L = valWeight * MSE(vHat, vTarget) + recWeight * MSE(kRec, k)`.
    pub fn compute_gradients(
        &self,
        k: &[f32],
        v_target: Option<&[f32]>,
        val_weight: f64,
        rec_weight: f64,
    ) -> GradientEvaluation {
        let cache = self.forward_cache(k);
        let cap_k = self.key_dim;
        let cap_h = self.hidden_dim;
        let cap_v = self.val_dim;

        let mut val_loss = 0.0_f64;
        let mut rec_loss = 0.0_f64;
        let mut dh = vec![0.0_f64; cap_h];
        let mut grads = BTreeMap::new();

        if val_weight > 0.0 {
            if let Some(target) = v_target {
                let mut dw_val = vec![0.0_f32; cap_v * cap_h];
                let mut db_val = vec![0.0_f32; cap_v];
                let scale_v = (2.0 * val_weight) / cap_v as f64;

                for i in 0..cap_v {
                    let diff = f64::from(cache.v_hat[i]) - f64::from(target[i]);
                    val_loss += diff * diff;
                    let dy = diff * scale_v;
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
            let scale_k = (2.0 * rec_weight) / cap_k as f64;

            for i in 0..cap_k {
                let diff = f64::from(cache.k_rec[i]) - f64::from(k[i]);
                rec_loss += diff * diff;
                let dy = diff * scale_k;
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
        GradientEvaluation {
            val_loss,
            rec_loss,
            total_loss,
            grads,
            v_hat: cache.v_hat,
            k_rec: cache.k_rec,
        }
    }

    /// Non-mutating forward deduction + Pre-Oracle Epistemic Surprise `S_pre(x_t)`.
    pub fn forward_with_surprise(&mut self, k: &[f32], beta: f64) -> TttForwardResult {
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
        self.avg_surprise = if self.avg_surprise == 0.0 {
            surprise
        } else {
            0.9 * self.avg_surprise + 0.1 * surprise
        };
        TttForwardResult {
            v_hat: eval.v_hat,
            k_rec: eval.k_rec,
            rec_loss: eval.rec_loss,
            grad_norm_sq,
            surprise,
        }
    }

    /// Compute data-driven forget gate `alpha_t in [0, 0.05]`.
    pub fn compute_forget_gate(&self, k: &[f32]) -> f64 {
        let mut logit = f64::from(self.b_forget[0]);
        for j in 0..self.key_dim {
            logit += f64::from(self.w_forget[j]) * f64::from(k[j]);
        }
        0.05 * sigmoid(logit)
    }

    /// Titans-style online fast-weight gradient compression update.
    pub fn ttt_online_update(
        &mut self,
        k: &[f32],
        v_target: &[f32],
        opts: TttUpdateOptions,
    ) -> TttUpdateReport {
        let mut last_report = TttUpdateReport {
            mem_loss: 0.0,
            val_loss: 0.0,
            rec_loss: 0.0,
            grad_norm_before_clip: 0.0,
            forget_alpha: 0.0,
            theta_t: opts.base_lr,
        };

        for _ in 0..opts.inner_steps {
            let eval = self.compute_gradients(k, Some(v_target), 1.0, opts.gamma);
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

            let alpha_t = self.compute_forget_gate(k).clamp(0.0, 0.05);
            let theta_t = opts.base_lr * (1.0 + eval.total_loss.max(0.0).ln_1p()).min(3.0);
            let decay_factor = 1.0 - alpha_t;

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
                        param[i] = (decay_factor * f64::from(param[i]) + m_new) as f32;
                    }
                }
            }

            self.update_count += 1;
            self.last_forget_alpha = alpha_t;
            self.last_grad_norm = total_norm;
            last_report = TttUpdateReport {
                mem_loss: eval.total_loss,
                val_loss: eval.val_loss,
                rec_loss: eval.rec_loss,
                grad_norm_before_clip: total_norm,
                forget_alpha: alpha_t,
                theta_t,
            };
        }

        last_report
    }

    /// Snapshot all weights and momentum buffers for disk persistence.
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
            params,
            momentum: self.momentum.clone(),
        }
    }

    /// Restore a shard from serialized tensors and momentum buffers.
    pub fn deserialize(data: SerializedTttShard) -> Self {
        let mut mem = Self::new(data.key_dim, data.val_dim, data.hidden_dim, 101);
        mem.update_count = data.update_count;
        mem.avg_surprise = data.avg_surprise;
        mem.last_forget_alpha = data.last_forget_alpha;
        mem.last_grad_norm = data.last_grad_norm;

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

/// Domain-sharded fast-weight TTT memory isolating online updates per domain.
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

    /// Evaluate forward deduction and epistemic surprise on a specific domain shard.
    pub fn forward_with_surprise(
        &mut self,
        domain: DomainShardId,
        k: &[f32],
        beta: f64,
    ) -> TttForwardResult {
        self.get_shard_mut(domain).forward_with_surprise(k, beta)
    }

    /// Run momentum fast-weight update inside a single domain shard.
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
        let mut enc = FhrrEncoder::new(8, 7);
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
        let mut enc = FhrrEncoder::new(256, 42);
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
}
