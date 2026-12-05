//! Semantic Singleflight: Ring-LSH + Complex Polarity Coalescing for In-Flight Misses.
//!
//! Unlike naive exact-hash singleflight, `SemanticSingleflight` partitions in-flight requests
//! by `(namespace, Ring-LSH bucket, polarity_mask, numeric_signature)` inside a lock-free
//! `DashMap` backed by `tokio::sync::broadcast`. When concurrent users ask differently-worded
//! yet semantically equivalent uncached questions (passing both dense cosine and symbolic guard),
//! only **1 Leader** calls the upstream LLM while all Followers wait on the broadcast channel
//! and share the exact result (including SSE chunk streaming) with zero duplicate billing.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use dashmap::DashMap;
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;

/// Completed upstream payload broadcast from a Leader to all coalesced Followers.
#[derive(Debug, Clone)]
pub struct SingleflightPayload {
    pub answer: String,
    pub prompt_tokens: usize,
    pub output_tokens: usize,
    pub model: String,
}

/// Metadata identifying an active in-flight Leader so Followers can verify semantic equivalence.
#[derive(Debug, Clone)]
pub struct InFlightSignature {
    pub bucket_key: String,
    pub canonical_query: String,
    pub embedding: Vec<f32>,
    pub symbolic_hash: u64,
}

#[derive(Debug)]
struct InFlightSlot {
    leader_sig: InFlightSignature,
    tx: broadcast::Sender<Result<SingleflightPayload, String>>,
}

/// Guard held by the single elected Leader; automatically cleans up the slot on drop.
pub struct LeaderGuard {
    map: Arc<DashMap<String, Vec<InFlightSlot>>>,
    bucket_key: String,
    canonical_query: String,
    tx: broadcast::Sender<Result<SingleflightPayload, String>>,
    finished: bool,
}

impl LeaderGuard {
    /// Broadcast a successful upstream answer to all coalesced Followers and clear the slot.
    pub fn complete_ok(mut self, payload: SingleflightPayload) {
        let _ = self.tx.send(Ok(payload));
        self.finished = true;
        self.remove_slot();
    }

    /// Broadcast an upstream error to all Followers so they Fail-Open cleanly.
    pub fn complete_err(mut self, err: String) {
        let _ = self.tx.send(Err(err));
        self.finished = true;
        self.remove_slot();
    }

    fn remove_slot(&self) {
        if let Some(mut bucket) = self.map.get_mut(&self.bucket_key) {
            bucket.retain(|slot| slot.leader_sig.canonical_query != self.canonical_query);
            let empty = bucket.is_empty();
            drop(bucket);
            if empty {
                self.map.remove(&self.bucket_key);
            }
        }
    }
}

impl Drop for LeaderGuard {
    fn drop(&mut self) {
        if !self.finished {
            let _ = self
                .tx
                .send(Err("singleflight leader dropped unexpectedly".to_string()));
            self.remove_slot();
        }
    }
}

/// Result of attempting to join an in-flight semantic singleflight group.
pub enum FlightTicket {
    /// Caller is elected Leader and must invoke the upstream Oracle.
    Leader(LeaderGuard),
    /// Caller joined an existing semantically equivalent Leader and should await `rx`.
    Follower(broadcast::Receiver<Result<SingleflightPayload, String>>),
}

/// Snapshot of Semantic Singleflight deduplication telemetry.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SingleflightStats {
    pub leader_executions: u64,
    pub follower_coalesced_hits: u64,
    pub active_in_flight_groups: usize,
    pub estimated_tokens_saved: u64,
}

/// Lock-free Semantic Singleflight coordinator.
#[derive(Debug)]
pub struct SemanticSingleflight {
    in_flight: Arc<DashMap<String, Vec<InFlightSlot>>>,
    leader_executions: AtomicU64,
    follower_coalesced_hits: AtomicU64,
    estimated_tokens_saved: AtomicU64,
}

impl Default for SemanticSingleflight {
    fn default() -> Self {
        Self::new()
    }
}

impl SemanticSingleflight {
    /// Create a new lock-free Semantic Singleflight registry.
    pub fn new() -> Self {
        Self {
            in_flight: Arc::new(DashMap::new()),
            leader_executions: AtomicU64::new(0),
            follower_coalesced_hits: AtomicU64::new(0),
            estimated_tokens_saved: AtomicU64::new(0),
        }
    }

    /// Compute a Ring-LSH locality-preserving bucket key from a normalized dense vector,
    /// namespace, polarity mask, and numeric signature.
    pub fn compute_lsh_bucket_key(
        namespace: &str,
        embedding: &[f32],
        polarity_mask: u64,
        numeric_sig: u64,
    ) -> String {
        // 8 deterministic SimHash hyperplanes over embedding dimensions -> 256 semantic buckets.
        // Kept coarse enough that true paraphrases land in the same bucket while exact cosine +
        // symbolic verifier (`is_equivalent`) inside the bucket enforces strict precision.
        let mut bits: u8 = 0;
        if !embedding.is_empty() {
            for plane in 0..8_u32 {
                let mut dot = 0.0_f64;
                for (i, &val) in embedding.iter().enumerate() {
                    let h = (i as u32)
                        .wrapping_mul(0x9e37_79b9)
                        .wrapping_add(plane.wrapping_mul(0x85eb_ca6b));
                    let sign = if (h ^ (h >> 15)) & 1 == 0 { 1.0 } else { -1.0 };
                    dot += (val as f64) * sign;
                }
                if dot >= 0.0 {
                    bits |= 1 << plane;
                }
            }
        }
        format!("{namespace}::lsh{bits:02x}::p{polarity_mask:x}::n{numeric_sig:x}")
    }

    /// Either join an existing semantically equivalent in-flight Leader (`Follower`) or become
    /// the elected `Leader` for this query.
    ///
    /// `is_equivalent` receives `(leader_query, leader_embedding, leader_symbolic_hash)` and
    /// returns `true` only when the incoming query passes both cosine similarity and complex-symbolic
    /// equivalence guards against the active Leader.
    pub fn acquire<F>(&self, sig: InFlightSignature, is_equivalent: F) -> FlightTicket
    where
        F: Fn(&InFlightSignature) -> bool,
    {
        let mut entry = self.in_flight.entry(sig.bucket_key.clone()).or_default();
        for slot in entry.iter() {
            if slot.leader_sig.canonical_query == sig.canonical_query
                || is_equivalent(&slot.leader_sig)
            {
                self.follower_coalesced_hits.fetch_add(1, Ordering::Relaxed);
                return FlightTicket::Follower(slot.tx.subscribe());
            }
        }

        let (tx, _rx) = broadcast::channel(16);
        let bucket_key = sig.bucket_key.clone();
        let canonical_query = sig.canonical_query.clone();
        entry.push(InFlightSlot {
            leader_sig: sig,
            tx: tx.clone(),
        });
        drop(entry);

        self.leader_executions.fetch_add(1, Ordering::Relaxed);
        FlightTicket::Leader(LeaderGuard {
            map: Arc::clone(&self.in_flight),
            bucket_key,
            canonical_query,
            tx,
            finished: false,
        })
    }

    /// Record estimated token savings whenever a Follower successfully reuses a Leader response.
    pub fn record_saved_tokens(&self, tokens: usize) {
        self.estimated_tokens_saved
            .fetch_add(tokens as u64, Ordering::Relaxed);
    }

    /// Return live Semantic Singleflight telemetry.
    pub fn stats(&self) -> SingleflightStats {
        SingleflightStats {
            leader_executions: self.leader_executions.load(Ordering::Relaxed),
            follower_coalesced_hits: self.follower_coalesced_hits.load(Ordering::Relaxed),
            active_in_flight_groups: self.in_flight.len(),
            estimated_tokens_saved: self.estimated_tokens_saved.load(Ordering::Relaxed),
        }
    }

    /// Reset telemetry counters (used on benchmark resets).
    pub fn reset_stats(&self) {
        self.leader_executions.store(0, Ordering::Relaxed);
        self.follower_coalesced_hits.store(0, Ordering::Relaxed);
        self.estimated_tokens_saved.store(0, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    fn dot(a: &[f32], b: &[f32]) -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (*x as f64) * (*y as f64))
            .sum()
    }

    #[tokio::test]
    async fn ten_concurrent_paraphrased_requests_trigger_only_one_upstream_leader_call() {
        let sf = Arc::new(SemanticSingleflight::new());
        let upstream_calls = Arc::new(AtomicUsize::new(0));

        // 10 slightly differently-worded paraphrases with >= 0.96 normalized cosine similarity.
        let base_vec = [0.8_f32, 0.5_f32, 0.3_f32, 0.1_f32];
        let norm: f32 = base_vec.iter().map(|v| v * v).sum::<f32>().sqrt();
        let base_unit: Vec<f32> = base_vec.iter().map(|v| v / norm).collect();

        let mut handles = Vec::new();
        for i in 0..10_usize {
            let sf_cl = Arc::clone(&sf);
            let calls_cl = Arc::clone(&upstream_calls);
            let mut v = base_unit.clone();
            v[3] += (i as f32) * 0.002;
            let vn: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            for x in &mut v {
                *x /= vn;
            }
            handles.push(tokio::spawn(async move {
                let bucket =
                    SemanticSingleflight::compute_lsh_bucket_key("global::l2_shared", &v, 0, 0);
                let sig = InFlightSignature {
                    bucket_key: bucket,
                    canonical_query: format!("what is the capital of france variant {i}"),
                    embedding: v.clone(),
                    symbolic_hash: 42,
                };
                match sf_cl.acquire(sig, |leader| {
                    leader.symbolic_hash == 42 && dot(&leader.embedding, &v) >= 0.90
                }) {
                    FlightTicket::Leader(guard) => {
                        calls_cl.fetch_add(1, Ordering::SeqCst);
                        tokio::time::sleep(Duration::from_millis(60)).await;
                        let payload = SingleflightPayload {
                            answer: "Paris is the capital of France.".to_string(),
                            prompt_tokens: 18,
                            output_tokens: 12,
                            model: "oracle".to_string(),
                        };
                        guard.complete_ok(payload.clone());
                        payload.answer
                    }
                    FlightTicket::Follower(mut rx) => {
                        let res = rx.recv().await.expect("broadcast ok").expect("leader ok");
                        sf_cl.record_saved_tokens(res.prompt_tokens + res.output_tokens);
                        res.answer
                    }
                }
            }));
        }

        let mut answers = Vec::new();
        for h in handles {
            answers.push(h.await.expect("task joined"));
        }
        assert_eq!(upstream_calls.load(Ordering::SeqCst), 1);
        assert!(answers
            .iter()
            .all(|a| a == "Paris is the capital of France."));
        let st = sf.stats();
        assert_eq!(st.leader_executions, 1);
        assert_eq!(st.follower_coalesced_hits, 9);
        assert_eq!(st.active_in_flight_groups, 0);
        assert!(st.estimated_tokens_saved >= 9 * 30);
    }
}
