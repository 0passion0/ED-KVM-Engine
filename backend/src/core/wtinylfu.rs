//! W-TinyLFU (Window-TinyLFU) Cache Admission, Capacity Eviction & Epoch Lifecycle Manager.
//!
//! Combines a 4-bit Count-Min Sketch frequency estimator (with periodic aging/halving) and
//! a segmented Window + Main (Probation / Protected) LRU policy so scan bursts never evict
//! high-value hot shared KV entries. Also supports O(1) knowledge-epoch / model-version
//! invalidation.

use std::collections::{HashMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::core::fhrr::fnv1a32;

const SKETCH_ROWS: usize = 4;

/// Compact 4-bit Count-Min Sketch with periodic halving (TinyLFU frequency filter).
#[derive(Debug, Clone)]
pub struct CountMinSketch4 {
    width: usize,
    rows: [Vec<u8>; SKETCH_ROWS],
    additions: usize,
    reset_threshold: usize,
}

impl CountMinSketch4 {
    /// Create a Count-Min Sketch sized proportionally to cache capacity.
    pub fn new(capacity: usize) -> Self {
        let width = capacity.max(64).next_power_of_two();
        let reset_threshold = width.saturating_mul(10);
        Self {
            width,
            rows: [
                vec![0; width],
                vec![0; width],
                vec![0; width],
                vec![0; width],
            ],
            additions: 0,
            reset_threshold,
        }
    }

    #[inline]
    fn bucket(&self, key: &str, row: usize) -> usize {
        const SEEDS: [u32; SKETCH_ROWS] = [0x9e37_79b9, 0x85eb_ca6b, 0xc2b2_ae35, 0x27d4_eb2f];
        let h = fnv1a32(key).wrapping_mul(SEEDS[row]) ^ (SEEDS[row] >> 13);
        (h as usize) & (self.width - 1)
    }

    /// Increment frequency counters for `key` (capped at 15) and halve periodically to age old items.
    pub fn increment(&mut self, key: &str) {
        for r in 0..SKETCH_ROWS {
            let idx = self.bucket(key, r);
            self.rows[r][idx] = self.rows[r][idx].saturating_add(1).min(15);
        }
        self.additions += 1;
        if self.additions >= self.reset_threshold {
            self.reset_halving();
        }
    }

    /// Estimate recency-weighted frequency of `key` in `[0, 15]`.
    pub fn estimate(&self, key: &str) -> u8 {
        let mut min_val = u8::MAX;
        for r in 0..SKETCH_ROWS {
            let idx = self.bucket(key, r);
            min_val = min_val.min(self.rows[r][idx]);
        }
        min_val
    }

    /// Halve all counters to keep frequency estimates adaptive to workload shifts.
    fn reset_halving(&mut self) {
        for row in &mut self.rows {
            for cell in row.iter_mut() {
                *cell >>= 1;
            }
        }
        self.additions = 0;
    }

    /// Reset all counters to zero.
    pub fn clear(&mut self) {
        for row in &mut self.rows {
            row.fill(0);
        }
        self.additions = 0;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Segment {
    Window,
    Probation,
    Protected,
}

/// Lifecycle & eviction telemetry for the W-TinyLFU policy.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LifecycleStats {
    pub capacity: usize,
    pub live_entries: usize,
    pub window_entries: usize,
    pub probation_entries: usize,
    pub protected_entries: usize,
    pub knowledge_epoch: u64,
    pub active_model_version: String,
    pub total_admissions: u64,
    pub total_rejections: u64,
    pub total_evictions: u64,
    pub total_epoch_invalidations: u64,
}

/// Outcome returned when admitting a new key into the bounded W-TinyLFU cache.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdmissionOutcome {
    /// True if the new candidate should be stored in the backing map.
    pub admitted: bool,
    /// Keys evicted from the backing map to respect `capacity`.
    pub evicted_keys: Vec<String>,
}

/// W-TinyLFU + Knowledge-Epoch / Model-Version Cache Governance Engine.
#[derive(Debug, Clone)]
pub struct WTinyLfuPolicy {
    capacity: usize,
    window_cap: usize,
    protected_cap: usize,
    probation_cap: usize,
    sketch: CountMinSketch4,
    window: VecDeque<String>,
    probation: VecDeque<String>,
    protected: VecDeque<String>,
    locations: HashMap<String, (Segment, u64, String)>,
    knowledge_epoch: u64,
    active_model_version: String,
    total_admissions: u64,
    total_rejections: u64,
    total_evictions: u64,
    total_epoch_invalidations: u64,
}

impl WTinyLfuPolicy {
    /// Create a W-TinyLFU manager with 1% Window, 80% Protected, 19% Probation split.
    pub fn new(capacity: usize, model_version: impl Into<String>) -> Self {
        let cap = capacity.max(8);
        let window_cap = ((cap as f64 * 0.10).round() as usize).clamp(1, cap / 2);
        let main_cap = cap.saturating_sub(window_cap).max(4);
        let protected_cap = ((main_cap as f64 * 0.75).round() as usize).max(2);
        let probation_cap = main_cap.saturating_sub(protected_cap).max(2);
        Self {
            capacity: cap,
            window_cap,
            protected_cap,
            probation_cap,
            sketch: CountMinSketch4::new(cap),
            window: VecDeque::with_capacity(window_cap + 1),
            probation: VecDeque::with_capacity(probation_cap + 1),
            protected: VecDeque::with_capacity(protected_cap + 1),
            locations: HashMap::with_capacity(cap + 4),
            knowledge_epoch: 1,
            active_model_version: model_version.into(),
            total_admissions: 0,
            total_rejections: 0,
            total_evictions: 0,
            total_epoch_invalidations: 0,
        }
    }

    /// Current knowledge epoch (incremented on one-click invalidation).
    pub fn knowledge_epoch(&self) -> u64 {
        self.knowledge_epoch
    }

    /// Active upstream model version tag associated with newly admitted entries.
    pub fn active_model_version(&self) -> &str {
        &self.active_model_version
    }

    /// Check whether a stored key's `(epoch, model_version)` is still valid under current governance.
    pub fn is_version_valid(&self, entry_epoch: u64, entry_model: &str) -> bool {
        entry_epoch == self.knowledge_epoch
            && (entry_model.is_empty()
                || self.active_model_version.is_empty()
                || entry_model == self.active_model_version)
    }

    /// One-click O(1) epoch bump (and optional model version update) invalidating stale entries.
    pub fn bump_epoch(&mut self, new_model_version: Option<String>) -> u64 {
        self.knowledge_epoch = self.knowledge_epoch.saturating_add(1);
        if let Some(m) = new_model_version {
            if !m.trim().is_empty() {
                self.active_model_version = m.trim().to_string();
            }
        }
        self.total_epoch_invalidations = self.total_epoch_invalidations.saturating_add(1);
        self.knowledge_epoch
    }

    /// Deterministically advance local epoch to match a higher cluster-wide remote epoch lease.
    /// Returns `true` if local state was behind and invalidated.
    pub fn sync_to_epoch(&mut self, remote_epoch: u64, new_model_version: Option<String>) -> bool {
        if remote_epoch <= self.knowledge_epoch {
            return false;
        }
        self.knowledge_epoch = remote_epoch;
        if let Some(m) = new_model_version {
            if !m.trim().is_empty() {
                self.active_model_version = m.trim().to_string();
            }
        }
        self.total_epoch_invalidations = self.total_epoch_invalidations.saturating_add(1);
        true
    }

    /// Record a cache hit: update Count-Min Sketch and promote Probation -> Protected.
    pub fn record_access(&mut self, key: &str) {
        self.sketch.increment(key);
        let Some(&(seg, epoch, _)) = self.locations.get(key) else {
            return;
        };
        let model = self
            .locations
            .get(key)
            .map(|(_, _, m)| m.clone())
            .unwrap_or_default();
        match seg {
            Segment::Window => {
                Self::move_to_back(&mut self.window, key);
            }
            Segment::Protected => {
                Self::move_to_back(&mut self.protected, key);
            }
            Segment::Probation => {
                Self::remove_from_deque(&mut self.probation, key);
                self.protected.push_back(key.to_string());
                self.locations
                    .insert(key.to_string(), (Segment::Protected, epoch, model));
                // Demote LRU protected entry back to probation if over protected capacity.
                while self.protected.len() > self.protected_cap {
                    if let Some(demoted) = self.protected.pop_front() {
                        if let Some((_, de, dm)) = self.locations.get(&demoted).cloned() {
                            self.probation.push_back(demoted.clone());
                            self.locations.insert(demoted, (Segment::Probation, de, dm));
                        }
                    }
                }
            }
        }
    }

    /// Admit a newly written entry using W-TinyLFU frequency filtering against probation victims.
    pub fn admit(&mut self, key: &str, model_version: &str) -> AdmissionOutcome {
        self.sketch.increment(key);
        let epoch = self.knowledge_epoch;
        let model = if model_version.trim().is_empty() {
            self.active_model_version.clone()
        } else {
            model_version.trim().to_string()
        };

        if let Some((seg, _, _)) = self.locations.get(key).cloned() {
            self.locations.insert(key.to_string(), (seg, epoch, model));
            self.record_access(key);
            return AdmissionOutcome {
                admitted: true,
                evicted_keys: Vec::new(),
            };
        }

        let mut evicted_keys = Vec::new();
        self.window.push_back(key.to_string());
        self.locations
            .insert(key.to_string(), (Segment::Window, epoch, model));
        self.total_admissions += 1;

        // If Window overflows, move oldest window candidate to Main via TinyLFU admission filter.
        while self.window.len() > self.window_cap {
            let Some(candidate) = self.window.pop_front() else {
                break;
            };
            let main_len = self.probation.len() + self.protected.len();
            let main_cap = self.probation_cap + self.protected_cap;

            if main_len < main_cap {
                if let Some((_, ce, cm)) = self.locations.get(&candidate).cloned() {
                    self.probation.push_back(candidate.clone());
                    self.locations
                        .insert(candidate, (Segment::Probation, ce, cm));
                }
            } else if let Some(victim) = self.probation.front().cloned() {
                let cand_freq = self.sketch.estimate(&candidate);
                let victim_freq = self.sketch.estimate(&victim);
                // Always prefer evicting stale-epoch victims first!
                let victim_stale = self
                    .locations
                    .get(&victim)
                    .map(|(_, ve, vm)| !self.is_version_valid(*ve, vm))
                    .unwrap_or(true);

                if victim_stale || cand_freq >= victim_freq {
                    self.probation.pop_front();
                    self.locations.remove(&victim);
                    evicted_keys.push(victim);
                    self.total_evictions += 1;

                    if let Some((_, ce, cm)) = self.locations.get(&candidate).cloned() {
                        self.probation.push_back(candidate.clone());
                        self.locations
                            .insert(candidate, (Segment::Probation, ce, cm));
                    }
                } else {
                    // Reject low-frequency candidate to protect hot cache working set.
                    self.locations.remove(&candidate);
                    evicted_keys.push(candidate);
                    self.total_rejections += 1;
                }
            } else if let Some(victim) = self.protected.pop_front() {
                self.locations.remove(&victim);
                evicted_keys.push(victim);
                self.total_evictions += 1;
                if let Some((_, ce, cm)) = self.locations.get(&candidate).cloned() {
                    self.probation.push_back(candidate.clone());
                    self.locations
                        .insert(candidate, (Segment::Probation, ce, cm));
                }
            }
        }

        // Hard capacity safety net.
        while self.locations.len() > self.capacity {
            if let Some(victim) = self
                .probation
                .pop_front()
                .or_else(|| self.window.pop_front())
                .or_else(|| self.protected.pop_front())
            {
                self.locations.remove(&victim);
                evicted_keys.push(victim);
                self.total_evictions += 1;
            } else {
                break;
            }
        }

        let admitted = self.locations.contains_key(key);
        AdmissionOutcome {
            admitted,
            evicted_keys,
        }
    }

    /// Explicitly remove a key (e.g., on TTL/half-life expiration).
    pub fn remove(&mut self, key: &str) {
        if let Some((seg, _, _)) = self.locations.remove(key) {
            match seg {
                Segment::Window => Self::remove_from_deque(&mut self.window, key),
                Segment::Probation => Self::remove_from_deque(&mut self.probation, key),
                Segment::Protected => Self::remove_from_deque(&mut self.protected, key),
            }
        }
    }

    /// Clear all tracked entries and reset frequency counters.
    pub fn clear(&mut self) {
        self.window.clear();
        self.probation.clear();
        self.protected.clear();
        self.locations.clear();
        self.sketch.clear();
    }

    /// Snapshot live W-TinyLFU governance metrics.
    pub fn stats(&self) -> LifecycleStats {
        LifecycleStats {
            capacity: self.capacity,
            live_entries: self.locations.len(),
            window_entries: self.window.len(),
            probation_entries: self.probation.len(),
            protected_entries: self.protected.len(),
            knowledge_epoch: self.knowledge_epoch,
            active_model_version: self.active_model_version.clone(),
            total_admissions: self.total_admissions,
            total_rejections: self.total_rejections,
            total_evictions: self.total_evictions,
            total_epoch_invalidations: self.total_epoch_invalidations,
        }
    }

    fn move_to_back(q: &mut VecDeque<String>, key: &str) {
        if let Some(pos) = q.iter().position(|k| k == key) {
            if let Some(item) = q.remove(pos) {
                q.push_back(item);
            }
        }
    }

    fn remove_from_deque(q: &mut VecDeque<String>, key: &str) {
        if let Some(pos) = q.iter().position(|k| k == key) {
            q.remove(pos);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wtinylfu_protects_hot_entries_against_cold_scan_burst() {
        let mut policy = WTinyLfuPolicy::new(16, "gpt-4o-mini");

        // Warm up 4 hot keys with repeated accesses.
        for i in 0..4 {
            let k = format!("hot_{i}");
            let out = policy.admit(&k, "gpt-4o-mini");
            assert!(out.admitted);
            for _ in 0..8 {
                policy.record_access(&k);
            }
        }

        // Flood with 40 one-hit-wonder cold scan keys.
        for j in 0..40 {
            let _ = policy.admit(&format!("cold_scan_{j}"), "gpt-4o-mini");
        }

        let st = policy.stats();
        assert!(st.live_entries <= 16, "capacity must never be exceeded");
        // All 4 hot keys must survive in the cache despite 40 cold scan insertions!
        for i in 0..4 {
            assert!(
                policy.locations.contains_key(&format!("hot_{i}")),
                "hot_{i} should survive cold scan burst under W-TinyLFU"
            );
        }
        assert!(
            st.total_rejections > 0 || st.total_evictions > 0,
            "W-TinyLFU should evict or reject low-frequency scan items"
        );
    }

    #[test]
    fn epoch_bump_and_model_version_invalidate_stale_entries_o1() {
        let mut policy = WTinyLfuPolicy::new(32, "gpt-4o-mini");
        let e1 = policy.knowledge_epoch();
        assert!(policy.is_version_valid(e1, "gpt-4o-mini"));

        let e2 = policy.bump_epoch(Some("gpt-4.1-mini".to_string()));
        assert_eq!(e2, e1 + 1);
        assert!(!policy.is_version_valid(e1, "gpt-4o-mini"));
        assert!(!policy.is_version_valid(e2, "gpt-4o-mini"));
        assert!(policy.is_version_valid(e2, "gpt-4.1-mini"));
    }
}
