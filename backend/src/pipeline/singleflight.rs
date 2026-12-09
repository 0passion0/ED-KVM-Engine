//! Semantic Singleflight: Detached Ring-LSH + Complex Polarity Coalescing for In-Flight Misses.
//!
//! Phase 5 Detached Lifecycle:
//! - When concurrent users send semantically equivalent uncached requests, only **1 Leader**
//!   spawns a **detached `tokio::spawn` upstream task** decoupled from the triggering HTTP handler's
//!   future lifecycle.
//! - Both the triggering Leader HTTP handler AND all Followers subscribe to a `broadcast` stream of
//!   `SingleflightEvent` (`Chunk`, `Complete`, `Error`).
//! - Dropping or disconnecting the triggering Leader HTTP client mid-stream NEVER aborts the
//!   upstream task or cache writeback as long as `receiver_count() > 0`; upstream cancellation
//!   occurs ONLY when `receiver_count() == 0` and keepalive is disabled.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use dashmap::DashMap;
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;

/// Completed upstream payload broadcast from a detached Leader task to all subscribers.
#[derive(Debug, Clone)]
pub struct SingleflightPayload {
    pub answer: String,
    pub prompt_tokens: usize,
    pub output_tokens: usize,
    pub model: String,
    pub finish_reason: Option<String>,
    pub tool_calls: Option<Vec<serde_json::Value>>,
    pub writeback_admitted: bool,
    pub upstream_cached_tokens: usize,
    pub upstream_ttft_ms: f64,
    pub upstream_total_ms: f64,
}

/// Real-time streaming or terminal event emitted by a detached Singleflight Leader task.
#[derive(Debug, Clone)]
pub enum SingleflightEvent {
    /// Incremental streamed text delta chunk (forwarded live to SSE subscribers).
    Chunk(String),
    /// Upstream call finished cleanly with final assembled payload.
    Complete(SingleflightPayload),
    /// Upstream call failed or all subscribers disconnected without keepalive.
    Error(String),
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
    tx: broadcast::Sender<SingleflightEvent>,
    history: Arc<std::sync::Mutex<Vec<String>>>,
}

/// Guard held by the detached Leader background task; cleans up the in-flight slot on completion or drop.
pub struct LeaderGuard {
    map: Arc<DashMap<String, Vec<InFlightSlot>>>,
    bucket_key: String,
    canonical_query: String,
    tx: broadcast::Sender<SingleflightEvent>,
    history: Arc<std::sync::Mutex<Vec<String>>>,
    finished: bool,
}

impl LeaderGuard {
    /// Number of currently live HTTP/caller receivers (Leader handler + Followers).
    pub fn receiver_count(&self) -> usize {
        self.tx.receiver_count()
    }

    /// Emit a live incremental text delta chunk to all connected subscribers, atomically
    /// recording it in `history` so late-joining Followers receive a lossless prefix replay.
    pub fn send_chunk(&self, chunk: String) {
        if !chunk.is_empty() {
            let mut hist = self.history.lock().unwrap_or_else(|e| e.into_inner());
            hist.push(chunk.clone());
            let _ = self.tx.send(SingleflightEvent::Chunk(chunk));
        }
    }

    /// Broadcast a successful upstream answer to all subscribers and clear the slot.
    pub fn complete_ok(mut self, payload: SingleflightPayload) {
        let _ = self.tx.send(SingleflightEvent::Complete(payload));
        self.finished = true;
        self.remove_slot();
    }

    /// Broadcast an upstream error to all subscribers so they Fail-Open cleanly.
    pub fn complete_err(mut self, err: String) {
        let _ = self.tx.send(SingleflightEvent::Error(err));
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
            let _ = self.tx.send(SingleflightEvent::Error(
                "singleflight detached leader dropped unexpectedly".to_string(),
            ));
            self.remove_slot();
        }
    }
}

/// Result of attempting to join an in-flight semantic singleflight group.
pub enum FlightTicket {
    /// Caller is elected Leader: move `LeaderGuard` into a detached `tokio::spawn` task,
    /// while the HTTP handler consumes events from `Receiver`.
    Leader(LeaderGuard, broadcast::Receiver<SingleflightEvent>),
    /// Caller joined an existing semantically equivalent Leader: replay `prefill_chunks` first
    /// (already emitted before subscription), then consume live events from `Receiver`.
    Follower(Vec<String>, broadcast::Receiver<SingleflightEvent>),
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
    /// the elected `Leader` for this query (returning both the detached-task `LeaderGuard` and
    /// the triggering caller's own `broadcast::Receiver`).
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
                let hist = slot.history.lock().unwrap_or_else(|e| e.into_inner());
                let prefill = hist.clone();
                let rx = slot.tx.subscribe();
                drop(hist);
                return FlightTicket::Follower(prefill, rx);
            }
        }

        let (tx, rx) = broadcast::channel(128);
        let history = Arc::new(std::sync::Mutex::new(Vec::new()));
        let bucket_key = sig.bucket_key.clone();
        let canonical_query = sig.canonical_query.clone();
        entry.push(InFlightSlot {
            leader_sig: sig,
            tx: tx.clone(),
            history: Arc::clone(&history),
        });
        drop(entry);

        self.leader_executions.fetch_add(1, Ordering::Relaxed);
        FlightTicket::Leader(
            LeaderGuard {
                map: Arc::clone(&self.in_flight),
                bucket_key,
                canonical_query,
                tx,
                history,
                finished: false,
            },
            rx,
        )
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

/// Drain a `SingleflightEvent` receiver until terminal `Complete` or `Error` (used by non-streaming callers).
pub async fn await_singleflight_completion(
    mut rx: broadcast::Receiver<SingleflightEvent>,
) -> Result<SingleflightPayload, String> {
    loop {
        match rx.recv().await {
            Ok(SingleflightEvent::Chunk(_)) => continue,
            Ok(SingleflightEvent::Complete(payload)) => return Ok(payload),
            Ok(SingleflightEvent::Error(err)) => return Err(err),
            Err(broadcast::error::RecvError::Lagged(_)) => continue,
            Err(broadcast::error::RecvError::Closed) => {
                return Err("singleflight channel closed before completion".to_string());
            }
        }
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
                    FlightTicket::Leader(guard, rx) => {
                        tokio::spawn(async move {
                            calls_cl.fetch_add(1, Ordering::SeqCst);
                            tokio::time::sleep(Duration::from_millis(60)).await;
                            guard.complete_ok(SingleflightPayload {
                                answer: "Paris is the capital of France.".to_string(),
                                prompt_tokens: 18,
                                output_tokens: 12,
                                model: "oracle".to_string(),
                                finish_reason: Some("stop".to_string()),
                                tool_calls: None,
                                writeback_admitted: true,
                                upstream_cached_tokens: 0,
                                upstream_ttft_ms: 0.0,
                                upstream_total_ms: 0.0,
                            });
                        });
                        await_singleflight_completion(rx)
                            .await
                            .expect("leader rx ok")
                            .answer
                    }
                    FlightTicket::Follower(_, rx) => {
                        let res = await_singleflight_completion(rx)
                            .await
                            .expect("follower ok");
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

    #[tokio::test]
    async fn detached_leader_survives_triggering_client_disconnect_for_remaining_followers() {
        let sf = Arc::new(SemanticSingleflight::new());
        let cache_written = Arc::new(AtomicUsize::new(0));
        let v = vec![1.0_f32, 0.0, 0.0, 0.0];
        let bucket = SemanticSingleflight::compute_lsh_bucket_key("global::l2_shared", &v, 0, 0);

        let sig0 = InFlightSignature {
            bucket_key: bucket.clone(),
            canonical_query: "explain raft consensus".to_string(),
            embedding: v.clone(),
            symbolic_hash: 7,
        };
        let (guard, mut leader_rx) = match sf.acquire(sig0, |_| true) {
            FlightTicket::Leader(g, rx) => (g, rx),
            FlightTicket::Follower(_, _) => panic!("first caller must be leader"),
        };

        // 4 Followers join before Leader disconnects mid-stream.
        let mut follower_rxs = Vec::new();
        for i in 1..=4 {
            let sig = InFlightSignature {
                bucket_key: bucket.clone(),
                canonical_query: format!("explain raft consensus v{i}"),
                embedding: v.clone(),
                symbolic_hash: 7,
            };
            match sf.acquire(sig, |l| l.symbolic_hash == 7) {
                FlightTicket::Follower(_, rx) => follower_rxs.push(rx),
                FlightTicket::Leader(_, _) => panic!("expected follower"),
            }
        }
        assert_eq!(guard.receiver_count(), 5);

        let written_cl = Arc::clone(&cache_written);
        tokio::spawn(async move {
            guard.send_chunk("Part 1 ".to_string());
            tokio::time::sleep(Duration::from_millis(40)).await;
            // Even after triggering client disconnects, 4 Followers remain subscribed!
            assert!(guard.receiver_count() >= 4);
            guard.send_chunk("Part 2".to_string());
            written_cl.fetch_add(1, Ordering::SeqCst);
            guard.complete_ok(SingleflightPayload {
                answer: "Part 1 Part 2".to_string(),
                prompt_tokens: 10,
                output_tokens: 8,
                model: "oracle".to_string(),
                finish_reason: Some("stop".to_string()),
                tool_calls: None,
                writeback_admitted: true,
                upstream_cached_tokens: 0,
                upstream_ttft_ms: 0.0,
                upstream_total_ms: 0.0,
            });
        });

        // Triggering Leader HTTP client receives first chunk and disconnects mid-stream!
        match leader_rx.recv().await.expect("chunk 1") {
            SingleflightEvent::Chunk(c) => assert_eq!(c, "Part 1 "),
            other => panic!("expected chunk 1, got {other:?}"),
        }
        drop(leader_rx);

        // All 4 surviving Followers MUST still receive the complete answer AND cache writeback succeeds.
        for rx in follower_rxs {
            let res = await_singleflight_completion(rx)
                .await
                .expect("follower must survive leader disconnect");
            assert_eq!(res.answer, "Part 1 Part 2");
            assert!(res.writeback_admitted);
        }
        assert_eq!(cache_written.load(Ordering::SeqCst), 1);
    }
}
