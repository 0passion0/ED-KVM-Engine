//! Zero-Lexicon Subword Dense Embedder & Bochner Torus Lifter.
//!
//! Pure language-agnostic geometric fallback embedder in `S^{127}` (when external
//! neural dense embeddings such as `bge-m3` are unavailable):
//!   1. **Pure Subword / Character N-gram Distributional Hashing** (zero hardcoded
//!      natural-language word tables, zero stopwords, zero concept lexicons).
//!   2. **Online Hebbian Co-occurrence Alignment** (`observe_cooccurrence`) for
//!      online adaptation without any static dictionaries.
//!   3. **Bochner-RFF Torus Lifting (`S^{127} -> T^D`)** & **Johnson-Lindenstrauss Projection**
//!      preserving cosine geometry of arbitrary external neural embeddings (384/768/1024/1536-d).

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::TAU;
use std::sync::RwLock;

use crate::core::fhrr::{fnv1a32, wrap_phase, Mulberry32};

/// Canonical lightweight dense semantic embedding dimension (`S^{127}`).
pub const DENSE_EMBED_DIM: usize = 128;

/// Bochner Gaussian bandwidth for lifting unit-sphere dense vectors onto `T^D`.
const DENSE_BOCHNER_GAMMA: f64 = 0.80;

/// Maximum online-learned co-occurrence term embeddings retained in memory.
const MAX_ONLINE_TERMS: usize = 4096;

/// Strip ASCII numeric literals and pure math comparison operators (`<`, `>`, `=`, `.`)
/// using zero natural-language word lists.
pub fn strip_logical_operators_for_dense(text: &str) -> String {
    text.to_lowercase()
        .chars()
        .map(|c| {
            if c.is_ascii_digit() || matches!(c, '.' | '<' | '>' | '=') {
                ' '
            } else {
                c
            }
        })
        .collect()
}

/// Normalize a vector onto the unit hypersphere `S^{d-1}`.
pub fn l2_normalize(vec: &[f64]) -> Vec<f32> {
    let norm = vec.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm > 1e-10 {
        vec.iter().map(|x| (x / norm) as f32).collect()
    } else {
        vec![0.0_f32; vec.len()]
    }
}

/// Cosine similarity between two dense semantic vectors in `R^d`.
pub fn dense_cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    let dim = a.len().min(b.len());
    if dim == 0 {
        return 0.0;
    }
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for i in 0..dim {
        let x = f64::from(a[i]);
        let y = f64::from(b[i]);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na < 1e-10 || nb < 1e-10 {
        return 0.0;
    }
    (dot / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0)
}

/// Update an L2-normalized semantic centroid via exponential moving average.
pub fn update_dense_centroid(centroid: &[f32], sample: &[f32], alpha: f64) -> Vec<f32> {
    if centroid.is_empty() {
        return sample.to_vec();
    }
    if sample.is_empty() {
        return centroid.to_vec();
    }
    let dim = centroid.len().min(sample.len());
    let w_new = alpha.clamp(0.0, 1.0);
    let w_old = 1.0 - w_new;
    let mut acc = vec![0.0_f64; dim];
    for i in 0..dim {
        acc[i] = w_old * f64::from(centroid[i]) + w_new * f64::from(sample[i]);
    }
    l2_normalize(&acc)
}

/// Deterministically project an external dense embedding of arbitrary dimension
/// (e.g., 384 / 768 / 1024 / 1536 from BGE-M3 / OpenAI / Ollama) into `S^{127}`
/// via a Gaussian Johnson-Lindenstrauss random projection (preserving cosine geometry).
pub fn project_external_embedding(raw: &[f32]) -> Vec<f32> {
    if raw.is_empty() {
        return vec![0.0_f32; DENSE_EMBED_DIM];
    }
    if raw.len() == DENSE_EMBED_DIM {
        let as_f64: Vec<f64> = raw.iter().map(|&v| f64::from(v)).collect();
        return l2_normalize(&as_f64);
    }
    let scale = 1.0 / (DENSE_EMBED_DIM as f64).sqrt();
    let mut out = vec![0.0_f64; DENSE_EMBED_DIM];
    for (row, dst) in out.iter_mut().enumerate() {
        let mut rng = Mulberry32::new(0x4A4C_5052 ^ ((row as u32).wrapping_mul(0x9E37_79B9)));
        let mut sum = 0.0_f64;
        for &val in raw {
            let u1 = rng.next_f64().clamp(1e-12, 1.0 - 1e-12);
            let u2 = rng.next_f64();
            let z = (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos();
            sum += z * f64::from(val);
        }
        *dst = sum * scale;
    }
    l2_normalize(&out)
}

/// Lift an L2-normalized dense semantic vector `e in S^{d-1}` onto the FHRR complex unit torus
/// `T^{fhrr_dim}` via deterministic Bochner Random Fourier Features (`W * e / gamma_sem mod 2pi`).
pub fn lift_dense_to_torus(dense_vec: &[f32], fhrr_dim: usize) -> Vec<f32> {
    if dense_vec.is_empty() || fhrr_dim == 0 {
        return vec![0.0_f32; fhrr_dim];
    }
    let mut rng = Mulberry32::new(0x5636_4445);
    let inv_gamma = 1.0 / DENSE_BOCHNER_GAMMA;
    let mut phase = Vec::with_capacity(fhrr_dim);

    for _ in 0..fhrr_dim {
        let mut dot = 0.0_f64;
        for &x in dense_vec {
            let u1 = rng.next_f64().clamp(1e-12, 1.0 - 1e-12);
            let u2 = rng.next_f64();
            let z = (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos();
            dot += (z * inv_gamma) * f64::from(x);
        }
        phase.push(wrap_phase(dot));
    }
    phase
}

/// Zero-lexicon, read-concurrent subword dense encoder (`S^{127}`).
#[derive(Debug)]
pub struct LightweightDenseEmbedder {
    online_terms: RwLock<BTreeMap<String, Vec<f32>>>,
}

impl Default for LightweightDenseEmbedder {
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for LightweightDenseEmbedder {
    fn clone(&self) -> Self {
        let snap = self
            .online_terms
            .read()
            .map(|g| g.clone())
            .unwrap_or_default();
        Self {
            online_terms: RwLock::new(snap),
        }
    }
}

impl LightweightDenseEmbedder {
    /// Initialize a zero-lexicon local subword embedder.
    pub fn new() -> Self {
        Self {
            online_terms: RwLock::new(BTreeMap::new()),
        }
    }

    /// Encode arbitrary text into an L2-normalized dense vector `e in S^{127}`
    /// using purely Unicode character/subword hashing + optional online Hebbian alignment.
    pub fn embed(&self, text: &str) -> Vec<f32> {
        let cleaned = strip_logical_operators_for_dense(text);
        let subword_tokens = extract_dense_subwords(&cleaned);

        // Channel 1: Pure Unicode Subword / Character N-gram Distributional Sketch
        let mut subword_acc = vec![0.0_f64; DENSE_EMBED_DIM];
        for tok in &subword_tokens {
            let len = tok.chars().count();
            let w = if len >= 3 {
                1.55
            } else if len == 2 {
                1.25
            } else {
                0.55
            };
            let h1 = fnv1a32(&format!("sw1::{tok}"));
            let h2 = fnv1a32(&format!("sw2::{tok}"));
            let h3 = fnv1a32(&format!("sw3::{tok}"));
            let i1 = (h1 as usize) % DENSE_EMBED_DIM;
            let i2 = (h2 as usize) % DENSE_EMBED_DIM;
            let i3 = (h3 as usize) % DENSE_EMBED_DIM;
            let s1 = if (h1 >> 31) == 0 { 1.0 } else { -1.0 };
            let s2 = if (h2 >> 31) == 0 { 1.0 } else { -1.0 };
            let s3 = if (h3 >> 31) == 0 { 1.0 } else { -1.0 };
            subword_acc[i1] += s1 * w;
            subword_acc[i2] += s2 * w * 0.72;
            subword_acc[i3] += s3 * w * 0.45;
        }

        // Channel 2: Online Hebbian Co-occurrence Embeddings
        let mut online_acc = vec![0.0_f64; DENSE_EMBED_DIM];
        let mut online_hits = 0_usize;
        if let Ok(table) = self.online_terms.read() {
            if !table.is_empty() {
                for tok in &subword_tokens {
                    if let Some(vec) = table.get(tok) {
                        online_hits += 1;
                        for j in 0..DENSE_EMBED_DIM.min(vec.len()) {
                            online_acc[j] += f64::from(vec[j]);
                        }
                    }
                }
            }
        }

        let subword_unit = l2_normalize(&subword_acc);
        if online_hits == 0 {
            return subword_unit;
        }
        let online_unit = l2_normalize(&online_acc);
        let mut fused = vec![0.0_f64; DENSE_EMBED_DIM];
        for j in 0..DENSE_EMBED_DIM {
            fused[j] = 0.48 * f64::from(subword_unit[j]) + 0.78 * f64::from(online_unit[j]);
        }
        l2_normalize(&fused)
    }

    /// Online Hebbian co-occurrence refinement.
    pub fn observe_cooccurrence(&self, terms: &[String], target_centroid: &[f32], lr: f32) {
        if terms.is_empty() || target_centroid.len() < DENSE_EMBED_DIM {
            return;
        }
        let Ok(mut table) = self.online_terms.write() else {
            return;
        };
        let alpha = f64::from(lr.clamp(0.05, 0.85));
        for term in terms {
            let subwords = extract_dense_subwords(&term.to_lowercase());
            for sub in subwords {
                if sub.chars().count() < 2 {
                    continue;
                }
                if !table.contains_key(&sub) && table.len() >= MAX_ONLINE_TERMS {
                    continue;
                }
                let updated = match table.get(&sub) {
                    Some(prev) => update_dense_centroid(prev, target_centroid, alpha),
                    None => target_centroid[..DENSE_EMBED_DIM].to_vec(),
                };
                table.insert(sub, updated);
            }
        }
    }

    /// Number of online-aligned domain terms learned from Oracle co-occurrence.
    pub fn learned_term_count(&self) -> usize {
        self.online_terms.read().map(|g| g.len()).unwrap_or(0)
    }

    /// Reset online-aligned term embeddings.
    pub fn clear_online_terms(&self) {
        if let Ok(mut table) = self.online_terms.write() {
            table.clear();
        }
    }
}

/// Extract language-agnostic ASCII stems + 3-grams and non-ASCII Unicode unigrams/bigrams/trigrams
/// with zero natural-language stopword lists.
fn extract_dense_subwords(cleaned: &str) -> Vec<String> {
    let mut out = BTreeSet::new();
    let mut ascii = String::new();
    let mut non_ascii = Vec::new();

    let flush_ascii = |buf: &mut String, set: &mut BTreeSet<String>| {
        if buf.len() >= 2 && !buf.chars().all(|c| c.is_ascii_digit()) {
            set.insert(buf.clone());
            if buf.len() >= 4 {
                let chars: Vec<char> = buf.chars().collect();
                for w in chars.windows(3) {
                    set.insert(w.iter().collect());
                }
            }
        }
        buf.clear();
    };

    let flush_non_ascii = |seg: &mut Vec<char>, set: &mut BTreeSet<String>| {
        for &c in seg.iter() {
            set.insert(c.to_string());
        }
        for w in seg.windows(2) {
            set.insert(w.iter().collect());
        }
        for w in seg.windows(3) {
            set.insert(w.iter().collect());
        }
        seg.clear();
    };

    for ch in cleaned.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            if !non_ascii.is_empty() {
                flush_non_ascii(&mut non_ascii, &mut out);
            }
            ascii.push(ch.to_ascii_lowercase());
        } else if ch.is_alphabetic() {
            if !ascii.is_empty() {
                flush_ascii(&mut ascii, &mut out);
            }
            non_ascii.push(ch);
        } else {
            if !ascii.is_empty() {
                flush_ascii(&mut ascii, &mut out);
            }
            if !non_ascii.is_empty() {
                flush_non_ascii(&mut non_ascii, &mut out);
            }
        }
    }
    if !ascii.is_empty() {
        flush_ascii(&mut ascii, &mut out);
    }
    if !non_ascii.is_empty() {
        flush_non_ascii(&mut non_ascii, &mut out);
    }

    out.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::fhrr::FhrrEncoder;

    #[test]
    fn bochner_dense_lifting_preserves_similarity_ordering_on_unit_torus() {
        let emb = LightweightDenseEmbedder::new();
        let e1 = emb.embed("Rust ownership borrow checker memory safety guarantees");
        let e2 = emb.embed("Rust ownership and borrow checker memory safety model");
        let e_other = emb.embed("Kubernetes ingress TLS certificate renewal configuration");

        let t1 = lift_dense_to_torus(&e1, 256);
        let t2 = lift_dense_to_torus(&e2, 256);
        let t_other = lift_dense_to_torus(&e_other, 256);

        let torus_same = FhrrEncoder::torus_similarity(&t1, &t2);
        let torus_diff = FhrrEncoder::torus_similarity(&t1, &t_other);
        assert!(
            torus_same > torus_diff + 0.15,
            "Bochner lifted torus sim should separate same ({torus_same:.3}) >> diff ({torus_diff:.3})"
        );
    }

    #[test]
    fn online_cooccurrence_aligns_brand_new_unseen_jargon_into_dense_space() {
        let emb = LightweightDenseEmbedder::new();
        let seed_text = "tokamak divertor thermal flux plasma mitigation protocol";
        let novel_jargon = "magnetic confinement divertor heat load quench";

        let c_seed = emb.embed(seed_text);
        let before = dense_cosine_similarity(&c_seed, &emb.embed(novel_jargon));

        let terms: Vec<String> = vec![
            "magnetic".into(),
            "confinement".into(),
            "heat".into(),
            "quench".into(),
        ];
        emb.observe_cooccurrence(&terms, &c_seed, 0.75);
        let after = dense_cosine_similarity(&c_seed, &emb.embed(novel_jargon));
        assert!(
            after > before + 0.15,
            "online co-occurrence should lift novel jargon alignment: before={before:.3}, after={after:.3}"
        );
    }

    #[test]
    fn johnson_lindenstrauss_projection_preserves_cosine_geometry() {
        let mut a = vec![0.0_f32; 768];
        let mut b = vec![0.0_f32; 768];
        let mut c = vec![0.0_f32; 768];
        for i in 0..768 {
            a[i] = ((i as f32) * 0.13).sin();
            b[i] = a[i] + 0.15 * ((i as f32) * 0.37).cos();
            c[i] = ((i as f32) * 1.19 + 0.7).cos();
        }
        let pa = project_external_embedding(&a);
        let pb = project_external_embedding(&b);
        let pc = project_external_embedding(&c);
        assert_eq!(pa.len(), DENSE_EMBED_DIM);
        let sim_ab = dense_cosine_similarity(&pa, &pb);
        let sim_ac = dense_cosine_similarity(&pa, &pc);
        assert!(sim_ab > 0.85, "JL should preserve high sim: {sim_ab:.3}");
        assert!(
            sim_ac.abs() < 0.25,
            "JL should preserve low sim: {sim_ac:.3}"
        );
    }
}
