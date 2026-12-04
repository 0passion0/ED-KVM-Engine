//! Primitive 4: Distribution-Free Conformal Risk Control (CRC / OCRC).
//!
//! Guarantees expected intelligence >= 1 - alpha (default alpha = 0.06 => >= 94%):
//!   1. Cold-start safety lock: lambda_t == 0 while n < ceil(1 / alpha) (= 17)
//!   2. Finite-sample grid supremum solver
//!   3. Online Adaptive CRC (OCRC) projected subgradient tracking

use std::collections::VecDeque;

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
}
