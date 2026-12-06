//! Phase 3: Cost-Aware Value-of-Information (VoI) Dynamic Rerank Gate (`CostAwareRoiGate`).
//!
//! Ensures the gateway NEVER burns more local ONNX Cross-Encoder compute than the expected
//! upstream API dollars it can save (fixing negative ROI on ultra-low-cost models like
//! DeepSeek-V3 on short responses):
//!
//!   `P_hit(s_cos) * (C_in * L_in + C_out * L_out_ema) > eta * C_rerank`
//!
//! When the inequality fails, the gateway skips ONNX Cross-Encoder inference, increments
//! `edkvm_rerank_bypassed_roi_total`, and falls back to the independently calibrated strict
//! fast-path threshold `lambda_fast` from Conditional-on-Hit CRC.

use std::sync::atomic::{AtomicU64, Ordering};

use dashmap::DashMap;
use serde::{Deserialize, Serialize};

/// Economic pricing & safety configuration for the Cost-Aware VoI rerank gate.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RoiGateConfig {
    /// Master toggle for Cost-Aware VoI rerank gating (default: `true`).
    pub enabled: bool,
    /// Upstream model input token price in USD per 1,000,000 tokens.
    pub input_price_per_1m: f64,
    /// Upstream model output token price in USD per 1,000,000 tokens.
    pub output_price_per_1m: f64,
    /// Amortized local ONNX Cross-Encoder inference cost in USD per 1,000,000 calls.
    pub rerank_cost_per_1m: f64,
    /// Required safety return multiple `eta` (default: `1.5`, i.e., expected savings >= 1.5x cost).
    pub safety_multiplier: f64,
    /// Prior expected output token length before a namespace warms its EMA window.
    pub default_output_tokens: f64,
}

impl Default for RoiGateConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            input_price_per_1m: 2.50,  // GPT-4o class default
            output_price_per_1m: 10.0, // GPT-4o class default
            rerank_cost_per_1m: 45.0,  // $0.000045 / local ONNX CE call
            safety_multiplier: 1.5,
            default_output_tokens: 180.0,
        }
    }
}

/// Decision outcome returned by `CostAwareRoiGate::evaluate`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RoiGateDecision {
    pub allow_rerank: bool,
    pub p_hit_est: f64,
    pub expected_api_savings_usd: f64,
    pub required_threshold_usd: f64,
    pub output_tokens_ema: f64,
}

/// Telemetry snapshot for the Cost-Aware VoI rerank gate.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RoiGateStats {
    pub enabled: bool,
    pub evaluated_total: u64,
    pub allowed_total: u64,
    pub bypassed_roi_total: u64,
    pub tracked_namespaces: usize,
}

/// Resolve published per-1M-token USD pricing from a model identifier when explicit
/// config prices are left at zero/unspecified.
pub fn infer_model_pricing_usd_per_1m(model: &str) -> Option<(f64, f64)> {
    let m = model.trim().to_ascii_lowercase();
    if m.contains("claude-3-7") || m.contains("claude-3.7") || m.contains("claude-sonnet") {
        Some((3.00, 15.00))
    } else if m.contains("claude-opus") {
        Some((15.00, 75.00))
    } else if m.contains("gpt-4o-mini") {
        Some((0.15, 0.60))
    } else if m.contains("gpt-4o") {
        Some((2.50, 10.00))
    } else if m.contains("deepseek") {
        Some((0.27, 1.10))
    } else if m.contains("gemini-2.5-pro") || m.contains("gemini-1.5-pro") {
        Some((1.25, 10.00))
    } else if m.contains("gemini") && m.contains("flash") {
        Some((0.15, 0.60))
    } else {
        None
    }
}

/// Smooth monotonic estimate of cache-hit probability `P_hit(s_cos)` inside the grey zone.
pub fn estimate_grey_zone_hit_prob(raw_cosine: f64, grey_low: f64, grey_high: f64) -> f64 {
    let span = (grey_high - grey_low).max(0.02);
    let u = ((raw_cosine - grey_low) / span).clamp(0.0, 1.0);
    // Smooth concave ramp: 0.14 at grey_low rising to 0.78 near grey_high.
    (0.14 + 0.64 * u.powf(0.85)).clamp(0.05, 0.90)
}

/// Lock-free per-namespace EMA output-length tracker & VoI ROI rerank gate.
pub struct CostAwareRoiGate {
    ns_output_ema: DashMap<String, f64>,
    evaluated_total: AtomicU64,
    allowed_total: AtomicU64,
    bypassed_roi_total: AtomicU64,
}

impl Default for CostAwareRoiGate {
    fn default() -> Self {
        Self::new()
    }
}

impl CostAwareRoiGate {
    /// Construct a new empty Cost-Aware VoI rerank gate.
    pub fn new() -> Self {
        Self {
            ns_output_ema: DashMap::new(),
            evaluated_total: AtomicU64::new(0),
            allowed_total: AtomicU64::new(0),
            bypassed_roi_total: AtomicU64::new(0),
        }
    }

    /// Update the sliding exponential moving average `L_out_ema` for a namespace.
    pub fn observe_output_tokens(&self, namespace: &str, output_tokens: usize) {
        let obs = (output_tokens.max(1)) as f64;
        self.ns_output_ema
            .entry(namespace.to_string())
            .and_modify(|ema| {
                *ema = 0.85 * (*ema) + 0.15 * obs;
            })
            .or_insert(obs);
    }

    /// Return current EMA output token estimate for `namespace`, falling back to `default_out`.
    pub fn current_output_ema(&self, namespace: &str, default_out: f64) -> f64 {
        self.ns_output_ema
            .get(namespace)
            .map(|v| *v)
            .unwrap_or_else(|| default_out.max(4.0))
    }

    /// Evaluate the exact VoI inequality:
    ///   `P_hit(s_cos) * (C_in * L_in + C_out * L_out_ema) > eta * C_rerank`
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate(
        &self,
        namespace: &str,
        model: &str,
        raw_cosine: f64,
        grey_low: f64,
        grey_high: f64,
        input_tokens: usize,
        cfg: &RoiGateConfig,
    ) -> RoiGateDecision {
        let out_ema = self.current_output_ema(namespace, cfg.default_output_tokens);
        let p_hit = estimate_grey_zone_hit_prob(raw_cosine, grey_low, grey_high);

        // Explicit positive prices in config override model-name inference; zero falls back to inference.
        let (in_per_1m, out_per_1m) =
            if cfg.input_price_per_1m > 0.0 || cfg.output_price_per_1m > 0.0 {
                (
                    cfg.input_price_per_1m.max(0.0),
                    cfg.output_price_per_1m.max(0.0),
                )
            } else {
                infer_model_pricing_usd_per_1m(model).unwrap_or((2.50, 10.00))
            };

        let c_in = in_per_1m / 1_000_000.0;
        let c_out = out_per_1m / 1_000_000.0;
        let c_rerank = cfg.rerank_cost_per_1m.max(0.0) / 1_000_000.0;
        let eta = cfg.safety_multiplier.max(0.1);

        let expected_api_savings_usd = p_hit * (c_in * (input_tokens as f64) + c_out * out_ema);
        let required_threshold_usd = eta * c_rerank;

        self.evaluated_total.fetch_add(1, Ordering::Relaxed);
        let allow_rerank = !cfg.enabled || expected_api_savings_usd > required_threshold_usd;
        if allow_rerank {
            self.allowed_total.fetch_add(1, Ordering::Relaxed);
        } else {
            self.bypassed_roi_total.fetch_add(1, Ordering::Relaxed);
        }

        RoiGateDecision {
            allow_rerank,
            p_hit_est: p_hit,
            expected_api_savings_usd,
            required_threshold_usd,
            output_tokens_ema: out_ema,
        }
    }

    /// Total grey-zone reranker calls bypassed due to negative expected ROI (`edkvm_rerank_bypassed_roi_total`).
    pub fn bypassed_total(&self) -> u64 {
        self.bypassed_roi_total.load(Ordering::Relaxed)
    }

    /// Snapshot ROI gate telemetry for `/v1/admin/stats`.
    pub fn stats(&self, enabled: bool) -> RoiGateStats {
        RoiGateStats {
            enabled,
            evaluated_total: self.evaluated_total.load(Ordering::Relaxed),
            allowed_total: self.allowed_total.load(Ordering::Relaxed),
            bypassed_roi_total: self.bypassed_roi_total.load(Ordering::Relaxed),
            tracked_namespaces: self.ns_output_ema.len(),
        }
    }

    /// Clear counters & namespace EMAs (used on admin reset).
    pub fn reset(&self) {
        self.ns_output_ema.clear();
        self.evaluated_total.store(0, Ordering::Relaxed);
        self.allowed_total.store(0, Ordering::Relaxed);
        self.bypassed_roi_total.store(0, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voi_roi_gate_allows_frontier_models_and_protects_cheap_short_responses() {
        let gate = CostAwareRoiGate::new();

        // 1. GPT-4o ($2.50 / $10.00) with 300 output tokens -> clearly profitable to rerank!
        gate.observe_output_tokens("ns_gpt4o", 300);
        let gpt4o_cfg = RoiGateConfig {
            enabled: true,
            input_price_per_1m: 2.50,
            output_price_per_1m: 10.00,
            rerank_cost_per_1m: 45.0,
            safety_multiplier: 1.5,
            default_output_tokens: 300.0,
        };
        let d_gpt = gate.evaluate("ns_gpt4o", "gpt-4o", 0.88, 0.78, 0.95, 120, &gpt4o_cfg);
        assert!(
            d_gpt.allow_rerank,
            "GPT-4o 300-token query should pass VoI ROI gate: {d_gpt:?}"
        );

        // 2. DeepSeek-V3 ($0.27 / $1.10) with short 20-token academic replies -> MUST bypass ONNX CE!
        for _ in 0..10 {
            gate.observe_output_tokens("ns_ds_short", 20);
        }
        let ds_cfg = RoiGateConfig {
            enabled: true,
            input_price_per_1m: 0.27,
            output_price_per_1m: 1.10,
            rerank_cost_per_1m: 45.0,
            safety_multiplier: 1.5,
            default_output_tokens: 20.0,
        };
        let d_ds_short = gate.evaluate("ns_ds_short", "deepseek-v3", 0.88, 0.78, 0.95, 30, &ds_cfg);
        assert!(
            !d_ds_short.allow_rerank,
            "DeepSeek-V3 20-token short reply MUST bypass ONNX rerank to prevent negative ROI: {d_ds_short:?}"
        );
        assert_eq!(gate.bypassed_total(), 1);

        // 3. DeepSeek-V3 with 600-token enterprise output & high grey-zone cosine -> positive ROI, allowed!
        for _ in 0..20 {
            gate.observe_output_tokens("ns_ds_long", 600);
        }
        let d_ds_long = gate.evaluate("ns_ds_long", "deepseek-v3", 0.93, 0.78, 0.95, 250, &ds_cfg);
        assert!(
            d_ds_long.allow_rerank,
            "DeepSeek-V3 600-token enterprise query should pass VoI ROI gate: {d_ds_long:?}"
        );
    }
}
