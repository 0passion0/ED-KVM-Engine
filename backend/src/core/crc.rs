//! Primitive 4: Distribution-Free Conformal Risk Control (CRC / OCRC).
//!
//! Guarantees expected intelligence >= 1 - alpha (default alpha = 0.06 => >= 94%):
//!   1. Cold-start safety lock: lambda_t == 0 while n < ceil(1 / alpha) (= 17)
//!   2. Finite-sample grid supremum solver
//!   3. Online Adaptive CRC (OCRC) projected subgradient tracking

use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::domain::{current_epoch_ms, round_n, CrcStatus, RouteTier};

/// Recorded calibration observation pairing routing risk score with realized intelligence loss.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CalibrationPoint {
    pub risk_score: f64,
    pub loss: f64,
    pub timestamp: u64,
}

fn default_e_value() -> f64 {
    1.0
}

fn default_e_threshold() -> f64 {
    20.0
}

fn default_true() -> bool {
    true
}

/// JSON-serializable state for `ConformalRiskController`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SerializedCrc {
    pub alpha: f64,
    pub lambda_max: f64,
    pub surg_ratio: f64,
    pub step_size: f64,
    #[serde(rename = "lambdaT")]
    pub lambda_t: f64,
    pub calib_buffer: Vec<CalibrationPoint>,
    #[serde(default = "default_e_value")]
    pub e_value: f64,
    #[serde(default = "default_e_threshold")]
    pub e_threshold: f64,
    #[serde(default)]
    pub drift_alerts: usize,
    #[serde(default = "default_true")]
    pub e_process_enabled: bool,
}

/// Conformal bound evaluation result at threshold `lambda`.
#[derive(Debug, Clone, Copy)]
pub struct ConformalBound {
    pub empirical_risk: f64,
    pub upper_bound: f64,
}

/// Distribution-free Online Conformal Risk Controller (CRC / OCRC + Anytime-Valid e-CRC).
#[derive(Debug, Clone)]
pub struct ConformalRiskController {
    pub alpha: f64,
    pub lambda_max: f64,
    pub surg_ratio: f64,
    pub step_size: f64,
    pub lambda_t: f64,
    pub calib_buffer: VecDeque<CalibrationPoint>,
    pub max_window_size: usize,
    /// Anytime-Valid Ville betting e-detector wealth `E_t >= 1.0`.
    pub e_value: f64,
    /// Ville rejection threshold `1 / delta` (default `20.0` for `delta = 0.05`).
    pub e_threshold: f64,
    /// Number of non-stationary distribution-shift alerts triggered by `E_t >= e_threshold`.
    pub drift_alerts: usize,
    /// Toggle for v2 Anytime-Valid e-process (set `false` to compare against v1 OCRC).
    pub e_process_enabled: bool,
    /// Betting fraction `gamma` for the wealth process `1 + gamma * (L_t - alpha)`.
    pub bet_fraction: f64,
}

impl ConformalRiskController {
    /// Construct a new CRC controller locked at `lambda_t = 0.0` until `ceil(1/alpha)` samples arrive.
    pub fn new(
        alpha: f64,
        lambda_max: f64,
        step_size: f64,
        surg_ratio: f64,
        max_window_size: usize,
    ) -> Self {
        Self {
            alpha: alpha.clamp(0.01, 0.49),
            lambda_max: lambda_max.max(0.1),
            surg_ratio: surg_ratio.max(1.1),
            step_size: step_size.max(0.001),
            lambda_t: 0.0,
            calib_buffer: VecDeque::with_capacity(max_window_size),
            max_window_size,
            e_value: 1.0,
            e_threshold: 20.0,
            drift_alerts: 0,
            e_process_enabled: true,
            bet_fraction: 0.85,
        }
    }

    /// Minimum sample count required by finite-sample CRC safety theorem: `ceil(1 / alpha)`.
    pub fn min_calib_n(&self) -> usize {
        (1.0 / self.alpha).ceil() as usize
    }

    /// Whether the cold-start safety lock is currently active.
    pub fn is_cold_start_locked(&self) -> bool {
        self.calib_buffer.len() < self.min_calib_n()
    }

    /// Surgical penetration threshold `lambda_surg = kappa * lambda_t`.
    pub fn lambda_surg(&self) -> f64 {
        self.surg_ratio * self.lambda_t
    }

    /// Evaluate finite-sample empirical risk and conformal upper bound at `lam`.
    pub fn evaluate_conformal_bound(&self, lam: f64) -> ConformalBound {
        let n = self.calib_buffer.len();
        if n == 0 {
            return ConformalBound {
                empirical_risk: 0.0,
                upper_bound: 1.0,
            };
        }
        let sum_loss: f64 = self
            .calib_buffer
            .iter()
            .filter(|pt| pt.risk_score <= lam)
            .map(|pt| pt.loss)
            .sum();
        let n_f = n as f64;
        let empirical_risk = sum_loss / n_f;
        let upper_bound = (n_f / (n_f + 1.0)) * empirical_risk + 1.0 / (n_f + 1.0);
        ConformalBound {
            empirical_risk,
            upper_bound,
        }
    }

    /// Finite-sample conformal grid solver returning supremum `lambda <= lambda_max`.
    pub fn calibrate_finite_sample(&mut self, grid_points: usize) -> f64 {
        if self.calib_buffer.len() < self.min_calib_n() {
            self.lambda_t = 0.0;
            return self.lambda_t;
        }
        let mut best_lam = 0.0;
        for idx in 0..=grid_points {
            let lam = (self.lambda_max * idx as f64) / grid_points as f64;
            let bound = self.evaluate_conformal_bound(lam);
            if bound.upper_bound <= self.alpha + 1e-12 {
                best_lam = lam;
            }
        }
        self.lambda_t = best_lam;
        self.lambda_t
    }

    /// Online Adaptive CRC (OCRC) step with Anytime-Valid Ville Betting E-Process (`e-CRC`).
    pub fn online_update(
        &mut self,
        risk_score: f64,
        observed_loss: f64,
        timestamp: Option<u64>,
    ) -> f64 {
        let clamped_loss = observed_loss.clamp(0.0, 1.0);
        if self.calib_buffer.len() >= self.max_window_size {
            self.calib_buffer.pop_front();
        }
        self.calib_buffer.push_back(CalibrationPoint {
            risk_score,
            loss: clamped_loss,
            timestamp: timestamp.unwrap_or_else(current_epoch_ms),
        });

        let n = self.calib_buffer.len();
        let min_n = self.min_calib_n();
        if n < min_n {
            self.lambda_t = 0.0;
            self.e_value = 1.0;
            return self.lambda_t;
        }
        if n == min_n {
            self.e_value = 1.0;
            return self.calibrate_finite_sample(250);
        }

        let in_trust_region = risk_score <= self.lambda_surg();
        let effective_loss = if in_trust_region { clamped_loss } else { 0.0 };
        let next_lam = self.lambda_t - self.step_size * (effective_loss - self.alpha);
        self.lambda_t = next_lam.clamp(0.0, self.lambda_max);

        // v2 Anytime-Valid Ville Betting E-Detector (Ramdas-Grünwald e-CRC):
        // Under H0 (E[L_t] <= alpha), M_t = prod (1 + gamma * (L_i - alpha)) is a nonnegative
        // supermartingale with P(sup_t M_t >= 1/delta) <= delta. Using the running-reset
        // Page-CUSUM e-detector E_t = max(1, E_{t-1} * (1 + gamma * (L_t - alpha))) yields
        // zero-lag exponential detection on sudden non-stationary distribution shifts.
        if self.e_process_enabled && in_trust_region {
            let max_safe_gamma = 0.90 / self.alpha.max(0.05);
            let gamma = self.bet_fraction.clamp(0.1, max_safe_gamma.min(1.5));
            let wealth_factor = (1.0 + gamma * (clamped_loss - self.alpha)).max(0.05);
            self.e_value = (self.e_value * wealth_factor).max(1.0);

            if self.e_value >= self.e_threshold {
                self.drift_alerts += 1;
                self.lambda_t = (self.lambda_t * 0.42).clamp(0.0, self.lambda_max);
                self.e_value = 1.0;
            }
        }

        let bound = self.evaluate_conformal_bound(self.lambda_t);
        if bound.upper_bound > self.alpha + 1e-9 {
            self.calibrate_finite_sample(250);
        }

        self.lambda_t
    }

    /// Decide between Path A (`LOCAL_DIRECT`), Path B (`SURGICAL_PATCH`), and Path C (`FULL_ORACLE`).
    pub fn decide_route(&self, risk_score: f64, has_gap_edges: bool) -> RouteTier {
        if self.is_cold_start_locked() || self.lambda_t <= 1e-9 {
            return RouteTier::FullOracle;
        }
        if risk_score <= self.lambda_t {
            return RouteTier::LocalDirect;
        }
        if risk_score <= self.lambda_surg() && has_gap_edges {
            return RouteTier::SurgicalPatch;
        }
        RouteTier::FullOracle
    }

    /// Snapshot live conformal telemetry for dashboards.
    pub fn status(&self) -> CrcStatus {
        let bound = self.evaluate_conformal_bound(self.lambda_t);
        CrcStatus {
            alpha: self.alpha,
            target_intelligence: round_n(1.0 - self.alpha, 4),
            lambda_t: round_n(self.lambda_t, 5),
            lambda_max: self.lambda_max,
            lambda_surg: round_n(self.lambda_surg(), 5),
            surg_ratio: self.surg_ratio,
            step_size: self.step_size,
            calib_count: self.calib_buffer.len(),
            min_calib_n: self.min_calib_n(),
            cold_start_locked: self.is_cold_start_locked(),
            empirical_risk_at_lambda: round_n(bound.empirical_risk, 5),
            conformal_upper_bound: round_n(bound.upper_bound, 5),
            e_value: round_n(self.e_value, 4),
            e_threshold: self.e_threshold,
            drift_alerts: self.drift_alerts,
            anytime_valid_cert_ok: self.e_value < self.e_threshold,
        }
    }

    /// Serialize controller state for atomic checkpoints.
    pub fn serialize(&self) -> SerializedCrc {
        SerializedCrc {
            alpha: self.alpha,
            lambda_max: self.lambda_max,
            surg_ratio: self.surg_ratio,
            step_size: self.step_size,
            lambda_t: self.lambda_t,
            calib_buffer: self.calib_buffer.iter().cloned().collect(),
            e_value: self.e_value,
            e_threshold: self.e_threshold,
            drift_alerts: self.drift_alerts,
            e_process_enabled: self.e_process_enabled,
        }
    }

    /// Restore CRC controller from checkpoint snapshot.
    pub fn deserialize(data: SerializedCrc) -> Self {
        let mut ctrl = Self::new(
            data.alpha,
            data.lambda_max,
            data.step_size,
            data.surg_ratio,
            500,
        );
        ctrl.lambda_t = data.lambda_t;
        ctrl.calib_buffer = data.calib_buffer.into_iter().collect();
        ctrl.e_value = data.e_value.max(1.0);
        ctrl.e_threshold = data.e_threshold.max(2.0);
        ctrl.drift_alerts = data.drift_alerts;
        ctrl.e_process_enabled = data.e_process_enabled;
        ctrl
    }
}

// ============================================================================
// Phase 3: Conditional-on-Hit Selective Risk Control (Conditional-on-Hit CRC)
// ============================================================================

/// Identifies which cache-hit execution path produced a hit, enabling independent
/// conditional precision guarantees for CE-reranked hits vs. fast-path hits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HitRoutePath {
    /// Hit verified by grey-zone ONNX Cross-Encoder.
    CeReranked,
    /// Hit accepted without ONNX Cross-Encoder (high-confidence fast path or ROI-bypassed path).
    FastNoCe,
}

/// Finite-sample conditional-on-hit risk bound evaluated at threshold `lambda`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConditionalHitCrcBound {
    pub hit_count: usize,
    pub hit_loss_sum: f64,
    pub empirical_hit_risk: f64,
    /// Selective CRC + Empirical-Bernstein finite-sample upper confidence bound on `E[l | Hit=1]`.
    pub ucb_hit_risk: f64,
    /// Exact Clopper-Pearson Binomial upper bound at confidence `1 - delta`.
    pub clopper_pearson_ucb: f64,
    /// Guaranteed lower bound on hit-only precision `1 - ucb_hit_risk`.
    pub hit_precision_lower_bound: f64,
}

/// Per-namespace Conditional-on-Hit OCRC status (enabling domain-isolated online adaptation).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NamespaceCrcStatus {
    pub namespace: String,
    pub lambda_ce: f64,
    pub lambda_fast: f64,
    pub audited_hits: usize,
    pub hit_only_precision: f64,
    pub ce_e_value: f64,
    pub fast_e_value: f64,
    pub drift_alerts: u64,
}

/// Live telemetry snapshot for Phase 3/4 Conditional-on-Hit CRC exposed in `/v1/admin/stats`
/// and Prometheus `/metrics` (`edkvm_hit_only_precision`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConditionalCrcStatus {
    pub alpha_hit: f64,
    pub target_hit_precision: f64,
    pub delta: f64,
    pub lambda_ce: f64,
    pub lambda_fast: f64,
    pub audited_hits_total: u64,
    pub rolling_hit_only_precision: f64,
    pub ce_audited_hits: usize,
    pub ce_hit_precision: f64,
    pub ce_e_value: f64,
    pub fast_audited_hits: usize,
    pub fast_hit_precision: f64,
    pub fast_e_value: f64,
    pub drift_alerts: u64,
    pub e_threshold: f64,
    #[serde(default)]
    pub namespaces: BTreeMap<String, NamespaceCrcStatus>,
}

/// Exact one-sided Clopper-Pearson upper confidence bound `p_upper` for `k` failures in `n` trials
/// at confidence level `1 - delta` (solved via binomial lower-tail CDF bisection in O(log(1/eps))).
pub fn clopper_pearson_upper(k: usize, n: usize, delta: f64) -> f64 {
    if n == 0 || k >= n {
        return 1.0;
    }
    let delta = delta.clamp(1e-6, 0.49);
    if k == 0 {
        return (1.0 - delta.powf(1.0 / n as f64)).clamp(0.0, 1.0);
    }
    // Find p in (k/n, 1) such that P(Binomial(n, p) <= k) = delta.
    let mut lo = (k as f64 / n as f64).clamp(0.0, 1.0);
    let mut hi = 1.0_f64;
    for _ in 0..48 {
        let mid = 0.5 * (lo + hi);
        let cdf = binomial_cdf_le(k, n, mid);
        if cdf > delta {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    hi.clamp(0.0, 1.0)
}

fn binomial_cdf_le(k: usize, n: usize, p: f64) -> f64 {
    if p <= 0.0 {
        return 1.0;
    }
    if p >= 1.0 {
        return if k >= n { 1.0 } else { 0.0 };
    }
    let ln_p = p.ln();
    let ln_1mp = (1.0 - p).ln();
    let ln_n_fact = log_gamma_int(n + 1);
    let mut sum = 0.0_f64;
    for i in 0..=k {
        let ln_comb = ln_n_fact - log_gamma_int(i + 1) - log_gamma_int(n - i + 1);
        let ln_term = ln_comb + (i as f64) * ln_p + ((n - i) as f64) * ln_1mp;
        sum += ln_term.exp();
    }
    sum.clamp(0.0, 1.0)
}

fn log_gamma_int(m: usize) -> f64 {
    // Exact log((m-1)!) for small/moderate calibration counts.
    if m <= 2 {
        return 0.0;
    }
    let mut acc = 0.0_f64;
    for i in 2..m {
        acc += (i as f64).ln();
    }
    acc
}

/// Evaluate conditional-on-hit empirical risk and finite-sample UCB at threshold `lam`
/// over a slice of `(risk_score, loss)` calibration points (where `loss in [0, 1]`).
pub fn evaluate_conditional_hit_bound(
    points: &[(f64, f64)],
    lam: f64,
    delta: f64,
) -> ConditionalHitCrcBound {
    let mut n_hit = 0_usize;
    let mut loss_sum = 0.0_f64;
    for &(risk, loss) in points {
        if risk <= lam {
            n_hit += 1;
            loss_sum += loss.clamp(0.0, 1.0);
        }
    }
    if n_hit == 0 {
        return ConditionalHitCrcBound {
            hit_count: 0,
            hit_loss_sum: 0.0,
            empirical_hit_risk: 0.0,
            ucb_hit_risk: 1.0,
            clopper_pearson_ucb: 1.0,
            hit_precision_lower_bound: 0.0,
        };
    }
    let n_f = n_hit as f64;
    let emp = (loss_sum / n_f).clamp(0.0, 1.0);
    // Finite-sample Selective CRC upper bound: (sum(loss) + 1) / (n_hit + 1)
    let crc_selective_ucb = ((loss_sum + 1.0) / (n_f + 1.0)).clamp(0.0, 1.0);
    // Empirical Bernstein variance-aware UCB at confidence 1 - delta
    let log_inv_d = (1.0 / delta.clamp(1e-6, 0.49)).ln();
    let emp_var = (emp * (1.0 - emp)).max(0.0);
    let bernstein_ucb =
        (emp + (2.0 * emp_var * log_inv_d / n_f).sqrt() + (log_inv_d / (3.0 * n_f)))
            .clamp(0.0, 1.0);
    let k_fail = loss_sum.ceil() as usize;
    let cp_ucb = clopper_pearson_upper(k_fail.min(n_hit), n_hit, delta);
    // Combine finite-sample selective CRC with Empirical Bernstein for tight yet valid coverage
    let ucb = crc_selective_ucb.max(if n_hit >= 40 {
        bernstein_ucb.min(cp_ucb)
    } else {
        crc_selective_ucb
    });
    ConditionalHitCrcBound {
        hit_count: n_hit,
        hit_loss_sum: loss_sum,
        empirical_hit_risk: emp,
        ucb_hit_risk: ucb,
        clopper_pearson_ucb: cp_ucb,
        hit_precision_lower_bound: (1.0 - ucb).clamp(0.0, 1.0),
    }
}

/// Grid-calibrate the maximum risk threshold `lambda_hat` that satisfies conditional-on-hit
/// selective risk control `UCB_hit(lambda) <= alpha_hit` with at least `min_hits` hits.
pub fn calibrate_conditional_hit_threshold(
    points: &[(f64, f64)],
    alpha_hit: f64,
    delta: f64,
    min_hits: usize,
    lambda_max: f64,
    grid_points: usize,
) -> (f64, ConditionalHitCrcBound) {
    let alpha_hit = alpha_hit.clamp(0.005, 0.49);
    let steps = grid_points.max(20);
    let mut best_lam = 0.0_f64;
    let mut best_bound = evaluate_conditional_hit_bound(points, 0.0, delta);
    for idx in 1..=steps {
        let lam = (lambda_max * idx as f64) / steps as f64;
        let b = evaluate_conditional_hit_bound(points, lam, delta);
        if b.hit_count >= min_hits && b.ucb_hit_risk <= alpha_hit + 1e-12 {
            best_lam = lam;
            best_bound = b;
        }
    }
    (best_lam, best_bound)
}

#[derive(Debug, Clone)]
struct PathAuditState {
    lambda: f64,
    min_lambda: f64,
    max_lambda: f64,
    window: VecDeque<CalibrationPoint>,
    e_value: f64,
}

impl PathAuditState {
    fn new(initial_lambda: f64, min_lambda: f64, max_lambda: f64, cap: usize) -> Self {
        Self {
            lambda: initial_lambda.clamp(min_lambda, max_lambda),
            min_lambda,
            max_lambda,
            window: VecDeque::with_capacity(cap),
            e_value: 1.0,
        }
    }

    fn hit_precision(&self) -> f64 {
        if self.window.is_empty() {
            return 1.0;
        }
        let loss_sum: f64 = self.window.iter().map(|p| p.loss).sum();
        (1.0 - loss_sum / self.window.len() as f64).clamp(0.0, 1.0)
    }
}

#[derive(Debug, Clone)]
struct NamespaceAuditState {
    ce_state: PathAuditState,
    fast_state: PathAuditState,
    drift_alerts: u64,
}

impl NamespaceAuditState {
    fn new(lambda_ce: f64, lambda_fast: f64, cap: usize) -> Self {
        Self {
            ce_state: PathAuditState::new(lambda_ce, 0.03, 0.65, cap),
            fast_state: PathAuditState::new(lambda_fast, 0.02, 0.45, cap),
            drift_alerts: 0,
        }
    }

    fn hit_only_precision(&self) -> f64 {
        let total = self.ce_state.window.len() + self.fast_state.window.len();
        if total == 0 {
            return 1.0;
        }
        let loss_sum: f64 = self
            .ce_state
            .window
            .iter()
            .chain(self.fast_state.window.iter())
            .map(|p| p.loss)
            .sum();
        (1.0 - loss_sum / total as f64).clamp(0.0, 1.0)
    }

    fn status(&self, ns: &str) -> NamespaceCrcStatus {
        NamespaceCrcStatus {
            namespace: ns.to_string(),
            lambda_ce: round_n(self.ce_state.lambda, 4),
            lambda_fast: round_n(self.fast_state.lambda, 4),
            audited_hits: self.ce_state.window.len() + self.fast_state.window.len(),
            hit_only_precision: round_n(self.hit_only_precision(), 4),
            ce_e_value: round_n(self.ce_state.e_value, 4),
            fast_e_value: round_n(self.fast_state.e_value, 4),
            drift_alerts: self.drift_alerts,
        }
    }
}

/// Phase 3/4 Conditional-on-Hit Selective Risk Controller with independent CE & Fast-Path
/// thresholds, per-namespace online OCRC isolation, and Hit-Only Ville Betting E-Process monitoring.
#[derive(Debug, Clone)]
pub struct ConditionalHitCrcController {
    pub alpha_hit: f64,
    pub delta: f64,
    pub e_threshold: f64,
    pub bet_fraction: f64,
    pub step_size: f64,
    pub max_window: usize,
    ce_state: PathAuditState,
    fast_state: PathAuditState,
    namespace_states: BTreeMap<String, NamespaceAuditState>,
    audited_hits_total: u64,
    drift_alerts: u64,
}

impl ConditionalHitCrcController {
    /// Construct a new Conditional-on-Hit CRC controller with target `Q_hit >= 1 - alpha_hit`
    /// (default `alpha_hit = 0.05` => `>= 95.0%` Hit-Only Precision).
    pub fn new(alpha_hit: f64, initial_lambda_ce: f64, initial_lambda_fast: f64) -> Self {
        let cap = 256;
        Self {
            alpha_hit: alpha_hit.clamp(0.005, 0.25),
            delta: 0.05,
            e_threshold: 20.0,
            bet_fraction: 0.90,
            step_size: 0.035,
            max_window: cap,
            ce_state: PathAuditState::new(initial_lambda_ce, 0.03, 0.65, cap),
            fast_state: PathAuditState::new(initial_lambda_fast, 0.02, 0.45, cap),
            namespace_states: BTreeMap::new(),
            audited_hits_total: 0,
            drift_alerts: 0,
        }
    }

    /// Active conditional risk threshold for the given hit route path (global baseline).
    pub fn threshold_for(&self, path: HitRoutePath) -> f64 {
        match path {
            HitRoutePath::CeReranked => self.ce_state.lambda,
            HitRoutePath::FastNoCe => self.fast_state.lambda,
        }
    }

    /// Active conditional risk threshold for a specific `namespace` and `HitRoutePath`.
    /// Falls back to global baseline when the namespace has no domain-specific audit adaptation yet.
    pub fn threshold_for_namespace(&self, namespace: &str, path: HitRoutePath) -> f64 {
        if let Some(ns_state) = self.namespace_states.get(namespace) {
            match path {
                HitRoutePath::CeReranked => ns_state.ce_state.lambda,
                HitRoutePath::FastNoCe => ns_state.fast_state.lambda,
            }
        } else {
            self.threshold_for(path)
        }
    }

    /// Synchronize configured baseline thresholds (e.g., after `dev` calibration update).
    pub fn sync_thresholds(&mut self, alpha_hit: f64, lambda_ce: f64, lambda_fast: f64) {
        self.alpha_hit = alpha_hit.clamp(0.005, 0.25);
        self.ce_state.lambda = lambda_ce.clamp(self.ce_state.min_lambda, self.ce_state.max_lambda);
        self.fast_state.lambda =
            lambda_fast.clamp(self.fast_state.min_lambda, self.fast_state.max_lambda);
        for ns_state in self.namespace_states.values_mut() {
            if ns_state.ce_state.window.is_empty() {
                ns_state.ce_state.lambda = self.ce_state.lambda;
            }
            if ns_state.fast_state.window.is_empty() {
                ns_state.fast_state.lambda = self.fast_state.lambda;
            }
        }
    }

    /// Reset online audit windows, per-namespace states, and E-Process wealth (used on admin reset).
    pub fn reset_audit_state(&mut self) {
        self.ce_state.window.clear();
        self.ce_state.e_value = 1.0;
        self.fast_state.window.clear();
        self.fast_state.e_value = 1.0;
        self.namespace_states.clear();
        self.audited_hits_total = 0;
        self.drift_alerts = 0;
    }

    /// Calibrate `lambda_ce` or `lambda_fast` from a `dev` calibration set of `(risk_score, loss)` pairs
    /// strictly enforcing `UCB_hit(lambda) <= alpha_hit`.
    pub fn calibrate_path_from_dev(
        &mut self,
        path: HitRoutePath,
        points: &[(f64, f64)],
        min_hits: usize,
    ) -> (f64, ConditionalHitCrcBound) {
        let max_l = match path {
            HitRoutePath::CeReranked => self.ce_state.max_lambda,
            HitRoutePath::FastNoCe => self.fast_state.max_lambda,
        };
        let (lam, bound) = calibrate_conditional_hit_threshold(
            points,
            self.alpha_hit,
            self.delta,
            min_hits,
            max_l,
            200,
        );
        match path {
            HitRoutePath::CeReranked => {
                self.ce_state.lambda =
                    lam.clamp(self.ce_state.min_lambda, self.ce_state.max_lambda);
            }
            HitRoutePath::FastNoCe => {
                self.fast_state.lambda =
                    lam.clamp(self.fast_state.min_lambda, self.fast_state.max_lambda);
            }
        }
        (self.threshold_for(path), bound)
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_path_audit_step(
        st: &mut PathAuditState,
        alpha_hit: f64,
        e_thresh: f64,
        gamma: f64,
        step: f64,
        max_win: usize,
        risk_score: f64,
        clamped_loss: f64,
        ts: u64,
    ) -> (f64, bool) {
        if st.window.len() >= max_win {
            st.window.pop_front();
        }
        st.window.push_back(CalibrationPoint {
            risk_score,
            loss: clamped_loss,
            timestamp: ts,
        });

        let delta_lam = if clamped_loss > alpha_hit {
            -step * (clamped_loss - alpha_hit)
        } else {
            step * 0.15 * (alpha_hit - clamped_loss)
        };
        st.lambda = (st.lambda + delta_lam).clamp(st.min_lambda, st.max_lambda);

        // Hit-Only Ville Betting E-Process: detects precision dip below (1 - alpha_hit) with zero lag.
        let mut alert_fired = false;
        let wealth_factor = (1.0 + gamma * (clamped_loss - alpha_hit)).max(0.05);
        st.e_value = (st.e_value * wealth_factor).max(1.0);
        if st.e_value >= e_thresh {
            alert_fired = true;
            st.lambda = (st.lambda * 0.72).clamp(st.min_lambda, st.max_lambda);
            st.e_value = 1.0;
        }

        // Sliding-window safeguard: if >= 8 hits audited and empirical hit precision
        // falls below target `1 - alpha_hit`, tighten threshold toward observed clean risk band.
        if st.window.len() >= 8 && st.hit_precision() < (1.0 - alpha_hit) {
            let cap_to_err = if clamped_loss > 0.5 && risk_score < st.lambda {
                (risk_score * 0.92).max(st.min_lambda)
            } else {
                st.lambda * 0.85
            };
            st.lambda = cap_to_err.clamp(st.min_lambda, st.max_lambda);
        }

        (st.lambda, alert_fired)
    }

    /// Record an asynchronous Shadow Audit observation STRICTLY for a cache hit (`Hit = 1`)
    /// against the global controller.
    pub fn record_hit_audit(
        &mut self,
        path: HitRoutePath,
        risk_score: f64,
        observed_loss: f64,
        timestamp: Option<u64>,
    ) -> f64 {
        let clamped_loss = observed_loss.clamp(0.0, 1.0);
        self.audited_hits_total = self.audited_hits_total.saturating_add(1);

        let alpha_hit = self.alpha_hit;
        let e_thresh = self.e_threshold;
        let max_win = self.max_window;
        let step = self.step_size;
        let max_safe_gamma = 0.90 / alpha_hit.max(0.05);
        let gamma = self.bet_fraction.clamp(0.1, max_safe_gamma.min(3.0));
        let ts = timestamp.unwrap_or_else(current_epoch_ms);

        let st = match path {
            HitRoutePath::CeReranked => &mut self.ce_state,
            HitRoutePath::FastNoCe => &mut self.fast_state,
        };
        let (new_lam, alerted) = Self::apply_path_audit_step(
            st,
            alpha_hit,
            e_thresh,
            gamma,
            step,
            max_win,
            risk_score,
            clamped_loss,
            ts,
        );
        if alerted {
            self.drift_alerts = self.drift_alerts.saturating_add(1);
        }
        new_lam
    }

    /// Phase 4 Per-Namespace Hit-Only Shadow Audit: adapts `(lambda_ce, lambda_fast)` STRICTLY
    /// for `namespace` so distribution shift in one domain (e.g. AFQMC finance) tightens ONLY
    /// that namespace without degrading recall in unrelated namespaces.
    pub fn record_hit_audit_for_namespace(
        &mut self,
        namespace: &str,
        path: HitRoutePath,
        risk_score: f64,
        observed_loss: f64,
        timestamp: Option<u64>,
    ) -> f64 {
        if namespace.trim().is_empty() {
            return self.record_hit_audit(path, risk_score, observed_loss, timestamp);
        }
        let clamped_loss = observed_loss.clamp(0.0, 1.0);
        self.audited_hits_total = self.audited_hits_total.saturating_add(1);

        let alpha_hit = self.alpha_hit;
        let e_thresh = self.e_threshold;
        let max_win = self.max_window;
        let step = self.step_size;
        let max_safe_gamma = 0.90 / alpha_hit.max(0.05);
        let gamma = self.bet_fraction.clamp(0.1, max_safe_gamma.min(3.0));
        let ts = timestamp.unwrap_or_else(current_epoch_ms);
        let base_ce = self.ce_state.lambda;
        let base_fast = self.fast_state.lambda;

        let ns_entry = self
            .namespace_states
            .entry(namespace.to_string())
            .or_insert_with(|| NamespaceAuditState::new(base_ce, base_fast, max_win));
        let st = match path {
            HitRoutePath::CeReranked => &mut ns_entry.ce_state,
            HitRoutePath::FastNoCe => &mut ns_entry.fast_state,
        };
        let (new_lam, alerted) = Self::apply_path_audit_step(
            st,
            alpha_hit,
            e_thresh,
            gamma,
            step,
            max_win,
            risk_score,
            clamped_loss,
            ts,
        );
        if alerted {
            ns_entry.drift_alerts = ns_entry.drift_alerts.saturating_add(1);
            self.drift_alerts = self.drift_alerts.saturating_add(1);
        }
        new_lam
    }

    /// Aggregate sliding hit-only precision across global + all namespaces (`edkvm_hit_only_precision`).
    pub fn rolling_hit_only_precision(&self) -> f64 {
        let mut total = self.ce_state.window.len() + self.fast_state.window.len();
        let mut loss_sum: f64 = self
            .ce_state
            .window
            .iter()
            .chain(self.fast_state.window.iter())
            .map(|p| p.loss)
            .sum();
        for ns in self.namespace_states.values() {
            total += ns.ce_state.window.len() + ns.fast_state.window.len();
            loss_sum += ns
                .ce_state
                .window
                .iter()
                .chain(ns.fast_state.window.iter())
                .map(|p| p.loss)
                .sum::<f64>();
        }
        if total == 0 {
            return 1.0;
        }
        (1.0 - loss_sum / total as f64).clamp(0.0, 1.0)
    }

    /// Snapshot Conditional-on-Hit CRC telemetry (including per-namespace states) for `/v1/admin/stats` & Prometheus.
    pub fn status(&self) -> ConditionalCrcStatus {
        let namespaces: BTreeMap<String, NamespaceCrcStatus> = self
            .namespace_states
            .iter()
            .map(|(k, v)| (k.clone(), v.status(k)))
            .collect();
        ConditionalCrcStatus {
            alpha_hit: self.alpha_hit,
            target_hit_precision: round_n(1.0 - self.alpha_hit, 4),
            delta: self.delta,
            lambda_ce: round_n(self.ce_state.lambda, 4),
            lambda_fast: round_n(self.fast_state.lambda, 4),
            audited_hits_total: self.audited_hits_total,
            rolling_hit_only_precision: round_n(self.rolling_hit_only_precision(), 4),
            ce_audited_hits: self.ce_state.window.len(),
            ce_hit_precision: round_n(self.ce_state.hit_precision(), 4),
            ce_e_value: round_n(self.ce_state.e_value, 4),
            fast_audited_hits: self.fast_state.window.len(),
            fast_hit_precision: round_n(self.fast_state.hit_precision(), 4),
            fast_e_value: round_n(self.fast_state.e_value, 4),
            drift_alerts: self.drift_alerts,
            e_threshold: self.e_threshold,
            namespaces,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cold_start_lock_finite_sample_bound_and_ocrc_tracking() {
        let mut crc = ConformalRiskController::new(0.06, 5.0, 0.1, 2.2, 500);
        assert_eq!(crc.min_calib_n(), 17);
        assert!(crc.is_cold_start_locked());
        assert_eq!(crc.lambda_t, 0.0);

        for i in 0..16 {
            let lam =
                crc.online_update(0.1 + i as f64 * 0.05, if i < 12 { 0.0 } else { 0.8 }, None);
            assert_eq!(lam, 0.0, "cold-start lock violated at sample {}", i + 1);
            assert_eq!(crc.decide_route(0.05, true), RouteTier::FullOracle);
        }

        let unlocked = crc.online_update(2.5, 0.9, None);
        assert!(!crc.is_cold_start_locked());
        assert!(unlocked > 0.5 && unlocked < 0.75, "unlocked={unlocked}");

        let bound = crc.evaluate_conformal_bound(unlocked);
        assert!(bound.upper_bound <= 0.06 + 1e-9);

        assert_eq!(
            crc.decide_route(unlocked * 0.5, false),
            RouteTier::LocalDirect
        );
        assert_eq!(
            crc.decide_route(unlocked * 1.5, true),
            RouteTier::SurgicalPatch
        );
        assert_eq!(
            crc.decide_route(unlocked * 1.5, false),
            RouteTier::FullOracle
        );
        assert_eq!(
            crc.decide_route(unlocked * 3.0, true),
            RouteTier::FullOracle
        );

        let before = crc.lambda_t;
        let after = crc.online_update(unlocked * 0.4, 0.95, None);
        assert!(after < before);
    }

    #[test]
    fn anytime_valid_e_process_detects_sudden_distribution_shift() {
        let mut v1 = ConformalRiskController::new(0.06, 4.0, 0.06, 2.2, 500);
        v1.e_process_enabled = false;
        let mut v2 = ConformalRiskController::new(0.06, 4.0, 0.06, 2.2, 500);
        v2.e_process_enabled = true;

        // 40 nominal clean samples build a generous trust radius in both controllers
        for i in 0..40 {
            let risk = if i < 36 { 0.25 } else { 2.8 };
            let loss = if i < 36 { 0.0 } else { 0.85 };
            v1.online_update(risk, loss, None);
            v2.online_update(risk, loss, None);
        }
        assert_eq!(v2.drift_alerts, 0);
        let pre_shift_lambda = v2.lambda_t;
        assert!(pre_shift_lambda > 1.2, "pre_shift={pre_shift_lambda}");

        // Sudden non-stationary policy shift: previously safe risk=0.65 now suffers 0.90 error
        for _ in 0..8 {
            v1.online_update(0.65, 0.90, None);
            v2.online_update(0.65, 0.90, None);
        }

        assert!(
            v2.drift_alerts >= 1,
            "v2 e-CRC must fire a Ville drift alert within 8 post-shift steps"
        );
        assert!(
            v2.lambda_t < v1.lambda_t * 0.75,
            "v2 e-CRC lambda ({:.4}) must contract much faster than v1 OCRC ({:.4})",
            v2.lambda_t,
            v1.lambda_t
        );
    }

    #[test]
    fn conditional_hit_crc_blocks_denominator_dilution_and_tightens_on_hit_drift() {
        // 1. Construct a dataset with 90% Oracle misses (risk > 0.5) and 10% hits (risk <= 0.30):
        //    Inside the hit region: 18 TP (risk <= 0.15, loss=0.0) + 4 FP (risk=0.25, loss=1.0).
        //    Marginal risk at lam=0.30 would look like 4/200 = 2.0% (falsely PASSING <= 5%!),
        //    while TRUE Hit-Only Risk is 4/22 = 18.2% (Hit-Only Precision = 81.8% << 95%!).
        let mut dev_points = Vec::new();
        for _ in 0..24 {
            dev_points.push((0.10, 0.0)); // 24 clean hits -> UCB = 1/25 = 0.04 <= 0.05!
        }
        for _ in 0..4 {
            dev_points.push((0.25, 1.0)); // 4 false hits at risk=0.25 -> must be EXCLUDED!
        }
        for _ in 0..180 {
            dev_points.push((0.85, 0.0)); // 180 Oracle misses (must NEVER dilute hit denominator!)
        }

        let b_unsafe = evaluate_conditional_hit_bound(&dev_points, 0.30, 0.05);
        assert_eq!(b_unsafe.hit_count, 28);
        assert!(
            b_unsafe.ucb_hit_risk > 0.15,
            "Conditional UCB must reject lam=0.30 despite 180 misses, got {:?}",
            b_unsafe
        );

        // Calibrate CE & Fast paths independently via Conditional-on-Hit CRC
        let mut ctrl = ConditionalHitCrcController::new(0.05, 0.30, 0.18);
        let (lam_ce, bound_ce) =
            ctrl.calibrate_path_from_dev(HitRoutePath::CeReranked, &dev_points, 10);
        assert!(
            (0.10..0.25).contains(&lam_ce),
            "calibrated lambda_ce={lam_ce} must exclude the risk=0.25 false hits"
        );
        assert!(bound_ce.ucb_hit_risk <= 0.05 + 1e-9);
        assert!(bound_ce.hit_precision_lower_bound >= 0.95 - 1e-9);

        // 2. Online Hit-Only Ville E-Process: feed 5 consecutive false hits on FastNoCe path
        let fast_before = ctrl.threshold_for(HitRoutePath::FastNoCe);
        for _ in 0..5 {
            ctrl.record_hit_audit(HitRoutePath::FastNoCe, 0.14, 1.0, None);
        }
        let fast_after = ctrl.threshold_for(HitRoutePath::FastNoCe);
        let st = ctrl.status();
        assert!(
            fast_after < fast_before * 0.70,
            "Hit-Only E-Process must contract fast threshold rapidly: before={fast_before}, after={fast_after}"
        );
        assert!(st.drift_alerts >= 1);
        assert!(st.rolling_hit_only_precision < 0.5);
        // CE path threshold must remain untouched when drift only happened on FastNoCe path!
        assert!((ctrl.threshold_for(HitRoutePath::CeReranked) - lam_ce).abs() < 1e-9);
    }

    #[test]
    fn per_namespace_ocrc_isolates_domain_tightening() {
        let mut ctrl = ConditionalHitCrcController::new(0.05, 0.28, 0.16);
        let init_general =
            ctrl.threshold_for_namespace("tenant::general", HitRoutePath::CeReranked);
        let init_afqmc = ctrl.threshold_for_namespace("tenant::afqmc", HitRoutePath::CeReranked);
        assert!((init_general - 0.28).abs() < 1e-9);
        assert!((init_afqmc - 0.28).abs() < 1e-9);

        // Domain shift inside `tenant::afqmc`: 5 false hits on CE path
        for _ in 0..5 {
            ctrl.record_hit_audit_for_namespace(
                "tenant::afqmc",
                HitRoutePath::CeReranked,
                0.20,
                1.0,
                None,
            );
        }
        let tightened_afqmc =
            ctrl.threshold_for_namespace("tenant::afqmc", HitRoutePath::CeReranked);
        let untouched_general =
            ctrl.threshold_for_namespace("tenant::general", HitRoutePath::CeReranked);

        assert!(
            tightened_afqmc < 0.18,
            "AFQMC namespace must tighten rapidly under drift, got {tightened_afqmc}"
        );
        assert!(
            (untouched_general - 0.28).abs() < 1e-9,
            "Unrelated general namespace must stay unaffected, got {untouched_general}"
        );
        let st = ctrl.status();
        assert!(st.namespaces.contains_key("tenant::afqmc"));
    }
}
