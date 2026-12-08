//! Phase 6 Binary Latent Linear Probes (`models/latent_probes.bin`) & Online Drift Half-Life Tracker.
//!
//! Replaces all hardcoded natural-language volatile/PII/refusal keyword lists with three
//! compact L2-regularized logistic regression hyperplanes in the 1024-d `bge-m3` embedding space:
//!   - Probe 0: `w_volatile` (real-time / volatile query intent)
//!   - Probe 1: `w_pii`      (personal / private PII query intent)
//!   - Probe 2: `w_refusal`  (upstream refusal / error response admission filter)
//!
//! Binary file format (`models/latent_probes.bin`, ~12 KB, little-endian):
//!   - `[0..4]`   magic `"EDKP"`
//!   - `[4..8]`   version `u32` (`1`)
//!   - `[8..12]`  dim `u32` (`1024`)
//!   - `[12..16]` num_probes `u32` (`3`)
//!   - For each probe: `bias: f32`, `threshold: f32`, `weights: [f32; dim]`
//!
//! Scoring executes a pure 1024-d dot product (`sigmoid(w · e + b)`) in `< 0.01ms` with zero
//! allocations and zero natural-language strings.

use std::path::{Path, PathBuf};

use dashmap::DashMap;
use serde::{Deserialize, Serialize};
use tracing::{info, warn};

const MAGIC: &[u8; 4] = b"EDKP";
const EXPECTED_VERSION: u32 = 1;
const EXPECTED_NUM_PROBES: usize = 3;

#[derive(Debug, Clone)]
struct LinearHyperplane {
    bias: f32,
    threshold: f32,
    weights: Vec<f32>,
}

impl LinearHyperplane {
    #[inline]
    fn score(&self, emb: &[f32]) -> f64 {
        if emb.len() != self.weights.len() {
            return 0.0;
        }
        let mut dot = self.bias as f64;
        for (&w, &x) in self.weights.iter().zip(emb.iter()) {
            dot += (w as f64) * (x as f64);
        }
        1.0 / (1.0 + (-dot.clamp(-30.0, 30.0)).exp())
    }
}

/// Sub-10µs latent hyperplane classification outputs for a 1024-d `bge-m3` embedding.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LatentProbeScores {
    pub p_volatile: f64,
    pub p_pii: f64,
    pub p_refusal: f64,
    pub is_volatile: bool,
    pub is_pii: bool,
    pub is_refusal: bool,
}

/// Zero-lexicon 12KB binary hyperplane classifier operating on `bge-m3` dense embeddings.
#[derive(Debug, Clone, Default)]
pub struct LatentProbes {
    dim: usize,
    volatile: Option<LinearHyperplane>,
    pii: Option<LinearHyperplane>,
    refusal: Option<LinearHyperplane>,
    source_path: Option<String>,
}

impl LatentProbes {
    /// Load probes from explicit path or standard runtime search locations (`EDKVM_LATENT_PROBES_PATH`,
    /// `./models/latent_probes.bin`, `../models/latent_probes.bin`).
    /// Falls back gracefully to an unloaded no-op state if the binary asset is absent (e.g. unit tests).
    pub fn load_default(configured_path: &str) -> Self {
        let mut candidates: Vec<PathBuf> = Vec::new();
        if !configured_path.trim().is_empty() {
            candidates.push(PathBuf::from(configured_path.trim()));
        }
        if let Ok(env_path) = std::env::var("EDKVM_LATENT_PROBES_PATH") {
            let trimmed = env_path.trim();
            if !trimmed.is_empty() {
                candidates.push(PathBuf::from(trimmed));
            }
        }
        candidates.push(PathBuf::from("./models/latent_probes.bin"));
        candidates.push(PathBuf::from("../models/latent_probes.bin"));
        candidates.push(PathBuf::from("models/latent_probes.bin"));

        for path in candidates {
            if path.is_file() {
                match Self::load_from_file(&path) {
                    Ok(probes) => {
                        info!(
                            path = %path.display(),
                            dim = probes.dim,
                            "loaded Phase 6 binary latent linear probes"
                        );
                        return probes;
                    }
                    Err(err) => {
                        warn!(path = %path.display(), error = %err, "failed to parse latent_probes.bin");
                    }
                }
            }
        }

        Self::default()
    }

    /// Parse `latent_probes.bin` from disk.
    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("io error: {e}"))?;
        let mut parsed = Self::from_bytes(&bytes)?;
        parsed.source_path = Some(path.display().to_string());
        Ok(parsed)
    }

    /// Parse `latent_probes.bin` from an in-memory byte slice.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 16 {
            return Err("file too short (< 16 bytes)".into());
        }
        if &bytes[0..4] != MAGIC {
            return Err("invalid magic header (expected EDKP)".into());
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if version != EXPECTED_VERSION {
            return Err(format!("unsupported probe version {version}"));
        }
        let dim = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let num_probes = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        if dim == 0 || num_probes < EXPECTED_NUM_PROBES {
            return Err(format!(
                "invalid probe header dim={dim}, num_probes={num_probes}"
            ));
        }

        let probe_stride = (2 + dim) * 4;
        let expected_len = 16 + num_probes * probe_stride;
        if bytes.len() < expected_len {
            return Err(format!(
                "truncated probe binary: got {} bytes, expected >= {expected_len}",
                bytes.len()
            ));
        }

        let read_f32 = |offset: usize| -> f32 {
            f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
        };

        let mut planes = Vec::with_capacity(num_probes);
        let mut cursor = 16usize;
        for _ in 0..num_probes {
            let bias = read_f32(cursor);
            let threshold = read_f32(cursor + 4);
            cursor += 8;
            let mut weights = Vec::with_capacity(dim);
            for _ in 0..dim {
                weights.push(read_f32(cursor));
                cursor += 4;
            }
            planes.push(LinearHyperplane {
                bias,
                threshold,
                weights,
            });
        }

        Ok(Self {
            dim,
            volatile: Some(planes[0].clone()),
            pii: Some(planes[1].clone()),
            refusal: Some(planes[2].clone()),
            source_path: None,
        })
    }

    pub fn is_loaded(&self) -> bool {
        self.dim > 0 && self.volatile.is_some() && self.pii.is_some() && self.refusal.is_some()
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn source_path(&self) -> Option<&str> {
        self.source_path.as_deref()
    }

    /// Evaluate all three hyperplanes on a dense embedding vector (`< 0.01ms`).
    /// Returns `None` if probes are unloaded or embedding dimension does not match `self.dim`.
    #[inline]
    pub fn score_query(&self, emb: &[f32]) -> Option<LatentProbeScores> {
        if !self.is_loaded() || emb.len() != self.dim {
            return None;
        }
        let v = self.volatile.as_ref()?;
        let p = self.pii.as_ref()?;
        let r = self.refusal.as_ref()?;

        let p_volatile = v.score(emb);
        let p_pii = p.score(emb);
        let p_refusal = r.score(emb);

        Some(LatentProbeScores {
            p_volatile,
            p_pii,
            p_refusal,
            is_volatile: p_volatile >= v.threshold as f64,
            is_pii: p_pii >= p.threshold as f64,
            is_refusal: p_refusal >= r.threshold as f64,
        })
    }

    /// Evaluate the refusal/error admission probe on an upstream response embedding.
    #[inline]
    pub fn score_response_refusal(&self, resp_emb: &[f32]) -> Option<(f64, bool)> {
        if !self.is_loaded() || resp_emb.len() != self.dim {
            return None;
        }
        let r = self.refusal.as_ref()?;
        let prob = r.score(resp_emb);
        Some((prob, prob >= r.threshold as f64))
    }
}

/// Online empirical drift half-life tracker (`OnlineDriftHalfLifeTracker`).
///
/// Dynamically calibrates per-namespace effective half-life $\tau_{1/2}$ from Shadow Audit
/// observations without any hardcoded temporal/freshness keyword regexes:
///   - High empirical drift (stale oracle disagreements) smoothly contracts $\tau_{1/2}$ down
///     toward a short floor (`300s`).
///   - Sustained zero-drift audits expand $\tau_{1/2}$ toward long-term evergreen caching (`30d`).
#[derive(Debug, Default)]
pub struct OnlineDriftHalfLifeTracker {
    namespaces: DashMap<String, DriftState>,
}

#[derive(Debug, Clone)]
struct DriftState {
    ema_drift_rate: f64,
    observations: u64,
    half_life_scale: f64,
}

impl Default for DriftState {
    fn default() -> Self {
        Self {
            ema_drift_rate: 0.0,
            observations: 0,
            half_life_scale: 1.0,
        }
    }
}

impl OnlineDriftHalfLifeTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a Shadow Audit observation (`drift_loss` in `[0, 1]`) for `namespace`.
    pub fn observe_audit(&self, namespace: &str, drift_loss: f64) {
        let loss = drift_loss.clamp(0.0, 1.0);
        let mut entry = self.namespaces.entry(namespace.to_string()).or_default();
        entry.observations += 1;
        let alpha = 0.20;
        entry.ema_drift_rate = (1.0 - alpha) * entry.ema_drift_rate + alpha * loss;
        if entry.ema_drift_rate > 0.15 {
            // Rapidly contract half-life when empirical drift appears.
            entry.half_life_scale = (entry.half_life_scale * 0.65).max(0.01);
        } else if entry.ema_drift_rate < 0.02 && entry.observations >= 4 {
            // Slowly relax toward longer caching when cluster proves stable.
            entry.half_life_scale = (entry.half_life_scale * 1.15).min(12.0);
        }
    }

    /// Compute the dynamically adjusted half-life in seconds for a namespace.
    pub fn effective_half_life_secs(&self, namespace: &str, base_secs: f64) -> f64 {
        let scale = self
            .namespaces
            .get(namespace)
            .map(|s| s.half_life_scale)
            .unwrap_or(1.0);
        (base_secs * scale).clamp(300.0, 86_400.0 * 30.0)
    }

    pub fn clear(&self) {
        self.namespaces.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_probe_roundtrip_and_scoring_works() {
        let dim = 4usize;
        let mut buf = Vec::new();
        buf.extend_from_slice(b"EDKP");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&(dim as u32).to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());

        // Probe 0 (volatile): w=[2,0,0,0], b=-0.5, th=0.6
        for (bias, th, w) in [
            (-0.5_f32, 0.6_f32, [2.0_f32, 0.0, 0.0, 0.0]),
            (-0.5_f32, 0.6_f32, [0.0, 2.0, 0.0, 0.0]),
            (-0.5_f32, 0.6_f32, [0.0, 0.0, 2.0, 0.0]),
        ] {
            buf.extend_from_slice(&bias.to_le_bytes());
            buf.extend_from_slice(&th.to_le_bytes());
            for v in w {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }

        let probes = LatentProbes::from_bytes(&buf).expect("valid binary");
        assert!(probes.is_loaded());
        assert_eq!(probes.dim(), 4);

        let s_vol = probes.score_query(&[1.0, 0.0, 0.0, 0.0]).unwrap();
        assert!(s_vol.is_volatile);
        assert!(!s_vol.is_pii);
        assert!(!s_vol.is_refusal);

        let (p_ref, is_ref) = probes
            .score_response_refusal(&[0.0, 0.0, 1.0, 0.0])
            .unwrap();
        assert!(is_ref && p_ref > 0.7);
    }

    #[test]
    fn online_drift_tracker_contracts_and_expands_half_life() {
        let tracker = OnlineDriftHalfLifeTracker::new();
        let base = 86_400.0;
        for _ in 0..5 {
            tracker.observe_audit("ns:volatile", 0.9);
        }
        assert!(tracker.effective_half_life_secs("ns:volatile", base) < base * 0.5);

        for _ in 0..8 {
            tracker.observe_audit("ns:evergreen", 0.0);
        }
        assert!(tracker.effective_half_life_secs("ns:evergreen", base) > base);
    }
}
