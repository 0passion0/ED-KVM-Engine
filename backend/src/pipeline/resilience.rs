//! Production Gateway Guardrails: Constant-Time API Key Auth, Per-Key Token-Bucket Rate Limiter,
//! Circuit Breaker, Exponential Backoff Retry, and Fail-Open Resilience Telemetry.

use std::future::Future;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::RwLock;
use std::time::{Duration, Instant};

use dashmap::DashMap;
use serde::{Deserialize, Serialize};

/// Constant-time byte comparison preventing timing side-channels on API key checks.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0_u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Optional API Key authentication layer driven by `EDKVM_API_KEYS` (comma-separated).
/// When `EDKVM_API_KEYS` is unset/empty, local development requests are allowed openly.
#[derive(Debug, Clone)]
pub struct ApiKeyAuthenticator {
    allowed_keys: Vec<String>,
}

impl ApiKeyAuthenticator {
    /// Load allowed API keys from `EDKVM_API_KEYS` environment variable.
    pub fn from_env() -> Self {
        let raw = std::env::var("EDKVM_API_KEYS").unwrap_or_default();
        Self::from_csv(&raw)
    }

    /// Construct from a comma-separated key list (useful for unit tests).
    pub fn from_csv(raw: &str) -> Self {
        let allowed_keys = raw
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .collect();
        Self { allowed_keys }
    }

    /// True if API key authentication is enforced.
    pub fn is_enforced(&self) -> bool {
        !self.allowed_keys.is_empty()
    }

    /// Validate `Authorization: Bearer <key>` or `X-API-Key: <key>` in constant time.
    /// Returns the authenticated key bucket identifier (for rate limiting) or `Err`.
    pub fn verify(
        &self,
        auth_header: Option<&str>,
        x_api_key: Option<&str>,
    ) -> Result<String, &'static str> {
        let candidate = auth_header
            .and_then(|h| {
                h.strip_prefix("Bearer ")
                    .or_else(|| h.strip_prefix("bearer "))
            })
            .map(str::trim)
            .or_else(|| x_api_key.map(str::trim))
            .filter(|s| !s.is_empty());

        if !self.is_enforced() {
            return Ok(candidate.unwrap_or("anonymous").to_string());
        }

        let Some(token) = candidate else {
            return Err("missing API key (provide Authorization: Bearer <key> or X-API-Key)");
        };
        for allowed in &self.allowed_keys {
            if constant_time_eq(token.as_bytes(), allowed.as_bytes()) {
                // Hash key prefix for bucket isolation without logging raw secret.
                let prefix_len = token.len().min(6);
                return Ok(format!("key_{}", &token[..prefix_len]));
            }
        }
        Err("invalid API key")
    }
}

#[derive(Debug, Clone)]
struct BucketState {
    tokens: f64,
    last_refill: Instant,
}

/// Lock-free per-caller token-bucket rate limiter.
pub struct TokenBucketLimiter {
    buckets: DashMap<String, BucketState>,
    rate_per_sec: AtomicU64,
    burst_multiplier: f64,
    rejected_total: AtomicU64,
}

impl TokenBucketLimiter {
    /// Construct a token bucket rate limiter with initial `rate_per_sec` RPS.
    pub fn new(rate_per_sec: u32) -> Self {
        Self {
            buckets: DashMap::new(),
            rate_per_sec: AtomicU64::new(rate_per_sec.max(1) as u64),
            burst_multiplier: 2.0,
            rejected_total: AtomicU64::new(0),
        }
    }

    /// Update allowed requests-per-second dynamically at runtime.
    pub fn set_rate(&self, rate_per_sec: u32) {
        self.rate_per_sec
            .store(rate_per_sec.max(1) as u64, Ordering::Relaxed);
    }

    /// Attempt to consume 1 request token for `caller_id`.
    pub fn allow(&self, caller_id: &str) -> bool {
        let rps = self.rate_per_sec.load(Ordering::Relaxed) as f64;
        let capacity = (rps * self.burst_multiplier).max(4.0);
        let now = Instant::now();

        let mut entry = self
            .buckets
            .entry(caller_id.to_string())
            .or_insert(BucketState {
                tokens: capacity,
                last_refill: now,
            });
        let elapsed = now.duration_since(entry.last_refill).as_secs_f64();
        entry.tokens = (entry.tokens + elapsed * rps).min(capacity);
        entry.last_refill = now;

        if entry.tokens >= 1.0 {
            entry.tokens -= 1.0;
            true
        } else {
            self.rejected_total.fetch_add(1, Ordering::Relaxed);
            false
        }
    }

    /// Total requests rejected with HTTP 429.
    pub fn rejected_total(&self) -> u64 {
        self.rejected_total.load(Ordering::Relaxed)
    }
}

/// Circuit breaker state for external cache / embedding / storage subsystems.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum BreakerState {
    Closed,
    Open,
    HalfOpen,
}

#[derive(Debug)]
struct BreakerInner {
    state: BreakerState,
    consecutive_failures: u32,
    opened_at: Option<Instant>,
}

/// Fail-Open circuit breaker preventing slow or unhealthy subsystems from blocking requests.
pub struct CircuitBreaker {
    failure_threshold: u32,
    recovery_timeout: Duration,
    inner: RwLock<BreakerInner>,
    trips_total: AtomicU64,
    fail_open_bypasses: AtomicU64,
}

impl CircuitBreaker {
    /// Construct a circuit breaker opening after `failure_threshold` consecutive errors.
    pub fn new(failure_threshold: u32, recovery_timeout: Duration) -> Self {
        Self {
            failure_threshold: failure_threshold.max(1),
            recovery_timeout,
            inner: RwLock::new(BreakerInner {
                state: BreakerState::Closed,
                consecutive_failures: 0,
                opened_at: None,
            }),
            trips_total: AtomicU64::new(0),
            fail_open_bypasses: AtomicU64::new(0),
        }
    }

    /// True if calls are permitted (`Closed` or `HalfOpen` probe). When `Open`, increments
    /// `fail_open_bypasses` so callers transparently bypass to upstream!
    pub fn allow_call(&self) -> bool {
        let Ok(mut inner) = self.inner.write() else {
            return true;
        };
        match inner.state {
            BreakerState::Closed | BreakerState::HalfOpen => true,
            BreakerState::Open => {
                if inner
                    .opened_at
                    .is_some_and(|t| t.elapsed() >= self.recovery_timeout)
                {
                    inner.state = BreakerState::HalfOpen;
                    true
                } else {
                    self.fail_open_bypasses.fetch_add(1, Ordering::Relaxed);
                    false
                }
            }
        }
    }

    /// Record a successful subsystem call, resetting the circuit back to `Closed`.
    pub fn record_success(&self) {
        if let Ok(mut inner) = self.inner.write() {
            inner.state = BreakerState::Closed;
            inner.consecutive_failures = 0;
            inner.opened_at = None;
        }
    }

    /// Record a subsystem failure; opens the circuit once `failure_threshold` is reached.
    pub fn record_failure(&self) {
        if let Ok(mut inner) = self.inner.write() {
            inner.consecutive_failures = inner.consecutive_failures.saturating_add(1);
            if inner.consecutive_failures >= self.failure_threshold {
                if inner.state != BreakerState::Open {
                    self.trips_total.fetch_add(1, Ordering::Relaxed);
                }
                inner.state = BreakerState::Open;
                inner.opened_at = Some(Instant::now());
            }
        }
    }

    /// Snapshot current breaker state and counters.
    pub fn snapshot(&self) -> CircuitBreakerSnapshot {
        let state = self
            .inner
            .read()
            .map(|i| i.state)
            .unwrap_or(BreakerState::Closed);
        CircuitBreakerSnapshot {
            state,
            trips_total: self.trips_total.load(Ordering::Relaxed),
            fail_open_bypasses: self.fail_open_bypasses.load(Ordering::Relaxed),
        }
    }
}

/// Serializable circuit breaker status exposed in `/v1/admin/stats`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CircuitBreakerSnapshot {
    pub state: BreakerState,
    pub trips_total: u64,
    pub fail_open_bypasses: u64,
}

impl Default for CircuitBreakerSnapshot {
    fn default() -> Self {
        Self {
            state: BreakerState::Closed,
            trips_total: 0,
            fail_open_bypasses: 0,
        }
    }
}

/// Execute an async upstream operation with bounded exponential backoff retries.
pub async fn retry_with_backoff<T, E, F, Fut>(
    max_attempts: usize,
    base_delay: Duration,
    mut op: F,
) -> Result<T, E>
where
    F: FnMut(usize) -> Fut,
    Fut: Future<Output = Result<T, E>>,
{
    let attempts = max_attempts.max(1);
    let mut last_err = None;
    for attempt in 0..attempts {
        match op(attempt).await {
            Ok(val) => return Ok(val),
            Err(err) => {
                last_err = Some(err);
                if attempt + 1 < attempts {
                    let shift = (attempt as u32).min(5);
                    let delay = base_delay.saturating_mul(1_u32 << shift);
                    tokio::time::sleep(delay).await;
                }
            }
        }
    }
    Err(last_err.expect("at least one attempt ran"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn api_key_auth_rate_limiter_and_fail_open_circuit_breaker_work() {
        let auth = ApiKeyAuthenticator::from_csv("secret-key-1,secret-key-2");
        assert!(auth.is_enforced());
        assert!(auth.verify(Some("Bearer secret-key-1"), None).is_ok());
        assert!(auth.verify(None, Some("secret-key-2")).is_ok());
        assert!(auth.verify(Some("Bearer wrong-key"), None).is_err());

        let limiter = TokenBucketLimiter::new(2);
        assert!(limiter.allow("caller_a"));
        assert!(limiter.allow("caller_a"));
        assert!(limiter.allow("caller_a"));
        assert!(limiter.allow("caller_a"));
        assert!(!limiter.allow("caller_a"));
        assert!(limiter.rejected_total() >= 1);

        let cb = CircuitBreaker::new(2, Duration::from_secs(30));
        assert!(cb.allow_call());
        cb.record_failure();
        assert!(cb.allow_call());
        cb.record_failure();
        // Now Open -> Fail-Open bypass!
        assert!(!cb.allow_call());
        let snap = cb.snapshot();
        assert_eq!(snap.state, BreakerState::Open);
        assert_eq!(snap.trips_total, 1);
        assert_eq!(snap.fail_open_bypasses, 1);
    }
}
