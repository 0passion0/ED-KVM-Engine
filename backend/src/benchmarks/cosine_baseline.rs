//! Traditional Cosine-Similarity Semantic Cache Baseline (representative of GPTCache / Redis Vector Cache).
//!
//! Encodes normalized text via character unigrams (weight 1.0) and bigrams (weight 1.2)
//! and returns a cached verbatim response whenever cosine similarity >= threshold.

use std::collections::BTreeMap;

use crate::domain::round_n;

#[derive(Debug, Clone)]
struct BaselineEntry {
    vec: BTreeMap<String, f64>,
    norm: f64,
    answer: String,
}

/// Outcome of querying the traditional cosine semantic cache baseline.
#[derive(Debug, Clone)]
pub struct CosineQueryOutcome {
    pub hit: bool,
    pub sim: f64,
    pub answer: String,
}

/// Read-write character unigram+bigram TF cosine cache baseline.
#[derive(Debug, Clone)]
pub struct CosineSemanticCacheBaseline {
    threshold: f64,
    entries: Vec<BaselineEntry>,
}

impl CosineSemanticCacheBaseline {
    /// Create a cosine baseline with fixed similarity cutoff `threshold`.
    pub fn new(threshold: f64) -> Self {
        Self {
            threshold,
            entries: Vec::new(),
        }
    }

    fn vectorize(text: &str) -> (BTreeMap<String, f64>, f64) {
        let clean: Vec<char> = text
            .chars()
            .filter(|c| !c.is_whitespace() && !"，。、：:；;,.!?()（）".contains(*c))
            .flat_map(|c| c.to_lowercase())
            .collect();

        let mut vec = BTreeMap::new();
        for i in 0..clean.len() {
            let u = format!("u:{}", clean[i]);
            *vec.entry(u).or_insert(0.0) += 1.0;
            if i + 1 < clean.len() {
                let b = format!("b:{}{}", clean[i], clean[i + 1]);
                *vec.entry(b).or_insert(0.0) += 1.2;
            }
        }
        let norm_sq: f64 = vec.values().map(|v| v * v).sum();
        (vec, norm_sq.sqrt() + 1e-9)
    }

    fn cosine(
        a: &BTreeMap<String, f64>,
        a_norm: f64,
        b: &BTreeMap<String, f64>,
        b_norm: f64,
    ) -> f64 {
        let mut dot = 0.0_f64;
        for (k, &v) in a {
            if let Some(&bv) = b.get(k) {
                dot += v * bv;
            }
        }
        dot / (a_norm * b_norm)
    }

    /// Evaluate query against cache, mutating cache with `oracle_answer` on a miss.
    pub fn query(&mut self, text: &str, oracle_answer: &str) -> CosineQueryOutcome {
        let outcome = self.probe_readonly(text);
        if outcome.hit {
            return outcome;
        }
        let (vec, norm) = Self::vectorize(text);
        self.entries.push(BaselineEntry {
            vec,
            norm,
            answer: oracle_answer.to_string(),
        });
        CosineQueryOutcome {
            hit: false,
            sim: outcome.sim,
            answer: oracle_answer.to_string(),
        }
    }

    /// Probe similarity against existing entries without inserting on miss.
    pub fn probe_readonly(&self, text: &str) -> CosineQueryOutcome {
        let (q_vec, q_norm) = Self::vectorize(text);
        let mut best_sim = 0.0_f64;
        let mut best_ans: Option<&str> = None;

        for entry in &self.entries {
            let sim = Self::cosine(&q_vec, q_norm, &entry.vec, entry.norm);
            if sim > best_sim {
                best_sim = sim;
                best_ans = Some(&entry.answer);
            }
        }

        if let Some(ans) = best_ans {
            if best_sim >= self.threshold {
                return CosineQueryOutcome {
                    hit: true,
                    sim: round_n(best_sim, 4),
                    answer: ans.to_string(),
                };
            }
        }

        CosineQueryOutcome {
            hit: false,
            sim: round_n(best_sim, 4),
            answer: String::new(),
        }
    }
}
