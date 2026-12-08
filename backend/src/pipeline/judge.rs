//! Zero-Lexicon Asynchronous Intelligence Divergence Evaluator `d_intel(y_hat, y^*) in [0, 1]`.
//!
//! Computes divergence purely from Unicode character bigram F1 and mathematical/numeric
//! literal consistency (zero hardcoded natural-language verdict tables).

use std::collections::BTreeMap;

use crate::domain::round_n;
use crate::pipeline::subword_math::extract_math_signature;

fn char_bigram_f1(a: &str, b: &str) -> f64 {
    let clean = |s: &str| -> Vec<char> {
        s.chars()
            .filter(|c| !c.is_whitespace() && !"【】()（），。、：:；;,.!?".contains(*c))
            .flat_map(|c| c.to_lowercase())
            .collect()
    };

    let sa = clean(a);
    let sb = clean(b);
    if sa.len() < 2 || sb.len() < 2 {
        return if sa == sb { 1.0 } else { 0.0 };
    }

    let mut set_a: BTreeMap<(char, char), usize> = BTreeMap::new();
    for w in sa.windows(2) {
        *set_a.entry((w[0], w[1])).or_insert(0) += 1;
    }

    let mut overlap = 0_usize;
    for w in sb.windows(2) {
        if let Some(cnt) = set_a.get_mut(&(w[0], w[1])) {
            if *cnt > 0 {
                overlap += 1;
                *cnt -= 1;
            }
        }
    }

    let precision = overlap as f64 / (sa.len() - 1) as f64;
    let recall = overlap as f64 / (sb.len() - 1) as f64;
    if precision + recall == 0.0 {
        0.0
    } else {
        (2.0 * precision * recall) / (precision + recall)
    }
}

/// Evaluates semantic & mathematical divergence between candidate output and Oracle ground truth.
#[derive(Debug, Default, Clone)]
pub struct IntelligenceJudge;

impl IntelligenceJudge {
    /// Compute normalized intelligence divergence `d_intel in [0, 1]` using pure Unicode
    /// character bigram F1 + numeric literal divergence (zero lexicons).
    pub fn evaluate_divergence(&self, candidate_text: &str, oracle_text: &str) -> f64 {
        if candidate_text.trim() == oracle_text.trim() {
            return 0.0;
        }
        if candidate_text.trim().is_empty() || oracle_text.trim().is_empty() {
            return 1.0;
        }

        let f1 = char_bigram_f1(candidate_text, oracle_text);
        let mut div = (1.0 - f1).clamp(0.0, 1.0);

        let sig_c = extract_math_signature(candidate_text);
        let sig_o = extract_math_signature(oracle_text);
        if (!sig_c.numbers.is_empty() || !sig_o.numbers.is_empty())
            && sig_c.numbers != sig_o.numbers
        {
            div = (div + 0.35).min(1.0);
        }

        round_n(div, 4)
    }
}
