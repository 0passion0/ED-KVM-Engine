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
}

/// Conformal bound evaluation result at threshold `lambda`.
#[derive(Debug, Clone, Copy)]
pub struct ConformalBound {
    pub empirical_risk: f64,
    pub upper_bound: f64,
}

/// Distribution-free Online Conformal Risk Controller (CRC / OCRC).
#[derive(Debug, Clone)]
pub struct ConformalRiskController {
    pub alpha: f64,
    pub lambda_max: f64,
    pub surg_ratio: f64,
    pub step_size: f64,
    pub lambda_t: f64,
    pub calib_buffer: VecDeque<CalibrationPoint>,
    pub max_window_size: usize,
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

    /// Online Adaptive CRC (OCRC) step updating the calibration buffer and `lambda_t`.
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
            return self.lambda_t;
        }
        if n == min_n {
            return self.calibrate_finite_sample(250);
        }

        let effective_loss = if risk_score <= self.lambda_surg() {
            clamped_loss
        } else {
            0.0
        };
        let next_lam = self.lambda_t - self.step_size * (effective_loss - self.alpha);
        self.lambda_t = next_lam.clamp(0.0, self.lambda_max);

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
}
