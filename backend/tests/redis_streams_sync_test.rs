//! End-to-end fault-injection integration tests for Phase 2:
//!   1. Multi-Pod Redis Streams (`XADD` / `XREAD`) disconnect -> invalidate -> reconnect recovery.
//!   2. Prolonged disconnect where Redis Stream `MAXLEN` trims missed events -> Global Epoch Lease
//!      heartbeat (`GET`/`MGET`) deterministically resyncs L1 cache & increments `edkvm_epoch_resync_total`.
//!   3. Redis total outage -> strict Fail-Open degradation without blocking user chat completions.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;
use tokio::sync::Mutex;

use edkvm_engine::adapters::{CompositeOracleAdapter, RedisHealthState, ReqwestSlmRenderer};
use edkvm_engine::domain::{EdkvmConfig, RouteTier};
use edkvm_engine::pipeline::{RequestScope, SharedKvGateway};
use edkvm_engine::ports::{OraclePort, SlmRendererPort};

#[derive(Default)]
struct MockRedisState {
    kv_ints: HashMap<String, i64>,
    stream: Vec<(String, Vec<(String, String)>)>,
    next_seq: u64,
}

impl MockRedisState {
    fn encode_bulk(s: &str) -> Vec<u8> {
        format!("${}\r\n{}\r\n", s.len(), s).into_bytes()
    }

    fn trim_stream(&mut self) {
        self.stream.clear();
    }
}

async fn read_resp_command(reader: &mut BufReader<tokio::net::TcpStream>) -> Option<Vec<String>> {
    let mut header = String::new();
    let n = reader.read_line(&mut header).await.ok()?;
    if n == 0 {
        return None;
    }
    let count: usize = header.trim().strip_prefix('*')?.parse().ok()?;
    let mut args = Vec::with_capacity(count);
    for _ in 0..count {
        let mut len_line = String::new();
        reader.read_line(&mut len_line).await.ok()?;
        let len: usize = len_line.trim().strip_prefix('$')?.parse().ok()?;
        let mut buf = vec![0_u8; len];
        reader.read_exact(&mut buf).await.ok()?;
        let mut crlf = [0_u8; 2];
        reader.read_exact(&mut crlf).await.ok()?;
        args.push(String::from_utf8_lossy(&buf).to_string());
    }
    Some(args)
}

async fn spawn_mock_redis_streams_server() -> (String, Arc<Mutex<MockRedisState>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind redis");
    let addr = listener.local_addr().expect("addr");
    let state = Arc::new(Mutex::new(MockRedisState::default()));
    {
        let mut guard = state.lock().await;
        guard.kv_ints.insert("edkvm:epoch:global".to_string(), 1);
    }

    let state_cl = Arc::clone(&state);
    tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            let st = Arc::clone(&state_cl);
            tokio::spawn(async move {
                let mut reader = BufReader::new(stream);
                let Some(args) = read_resp_command(&mut reader).await else {
                    return;
                };
                if args.is_empty() {
                    return;
                }
                let cmd = args[0].to_ascii_uppercase();
                let resp: Vec<u8> = {
                    let mut guard = st.lock().await;
                    match cmd.as_str() {
                        "INCR" if args.len() >= 2 => {
                            let val = guard.kv_ints.entry(args[1].clone()).or_insert(1);
                            *val += 1;
                            format!(":{}\r\n", *val).into_bytes()
                        }
                        "GET" if args.len() >= 2 => match guard.kv_ints.get(&args[1]) {
                            Some(v) => MockRedisState::encode_bulk(&v.to_string()),
                            None => b"$-1\r\n".to_vec(),
                        },
                        "MGET" => {
                            let mut out = format!("*{}\r\n", args.len() - 1).into_bytes();
                            for k in &args[1..] {
                                match guard.kv_ints.get(k) {
                                    Some(v) => out.extend_from_slice(&MockRedisState::encode_bulk(
                                        &v.to_string(),
                                    )),
                                    None => out.extend_from_slice(b"$-1\r\n"),
                                }
                            }
                            out
                        }
                        "XADD" => {
                            guard.next_seq += 1;
                            let id = format!("1700000000000-{}", guard.next_seq);
                            // Extract `payload <json>` from trailing args
                            let mut fields = Vec::new();
                            if args.len() >= 2 {
                                let payload = args.last().cloned().unwrap_or_default();
                                fields.push(("payload".to_string(), payload));
                            }
                            guard.stream.push((id.clone(), fields));
                            MockRedisState::encode_bulk(&id)
                        }
                        "XREAD" => {
                            let stream_name = args
                                .get(args.len().saturating_sub(2))
                                .cloned()
                                .unwrap_or_else(|| "edkvm:events:stream".to_string());
                            let cursor = args.last().cloned().unwrap_or_else(|| "0-0".to_string());
                            let cursor_seq: u64 = cursor
                                .split('-')
                                .nth(1)
                                .and_then(|s| s.parse().ok())
                                .unwrap_or(0);
                            let matched: Vec<_> = guard
                                .stream
                                .iter()
                                .filter(|(id, _)| {
                                    id.split('-')
                                        .nth(1)
                                        .and_then(|s| s.parse::<u64>().ok())
                                        .unwrap_or(0)
                                        > cursor_seq
                                })
                                .cloned()
                                .collect();
                            if matched.is_empty() {
                                b"*-1\r\n".to_vec()
                            } else {
                                let mut out = b"*1\r\n*2\r\n".to_vec();
                                out.extend_from_slice(&MockRedisState::encode_bulk(&stream_name));
                                out.extend_from_slice(format!("*{}\r\n", matched.len()).as_bytes());
                                for (id, fields) in matched {
                                    out.extend_from_slice(b"*2\r\n");
                                    out.extend_from_slice(&MockRedisState::encode_bulk(&id));
                                    out.extend_from_slice(
                                        format!("*{}\r\n", fields.len() * 2).as_bytes(),
                                    );
                                    for (fk, fv) in fields {
                                        out.extend_from_slice(&MockRedisState::encode_bulk(&fk));
                                        out.extend_from_slice(&MockRedisState::encode_bulk(&fv));
                                    }
                                }
                                out
                            }
                        }
                        _ => b"+OK\r\n".to_vec(),
                    }
                };
                let mut inner = reader.into_inner();
                let _ = inner.write_all(&resp).await;
            });
        }
    });

    (format!("redis://{addr}"), state)
}

#[tokio::test]
async fn node_a_disconnect_then_node_b_invalidate_then_node_a_reconnect_purges_stale_cache() {
    let (redis_url, redis_state) = spawn_mock_redis_streams_server().await;

    let cfg = EdkvmConfig {
        enable_l2_global_sharing: true,
        redis_url: redis_url.clone(),
        l2_similarity_threshold: 0.85,
        ..Default::default()
    };

    let oracle_a: Arc<dyn OraclePort> = Arc::new(CompositeOracleAdapter::new(cfg.stalk_dim));
    let oracle_b: Arc<dyn OraclePort> = Arc::new(CompositeOracleAdapter::new(cfg.stalk_dim));
    let slm: Arc<dyn SlmRendererPort> = Arc::new(ReqwestSlmRenderer::new());

    let node_a = Arc::new(SharedKvGateway::new(&cfg, oracle_a, slm.clone()));
    let node_b = Arc::new(SharedKvGateway::new(&cfg, oracle_b, slm));

    let q = "What is the current production API rate limit policy?";
    node_a.register_eval_oracle(vec![(q.to_string(), "STALE_POLICY_V1".to_string())], None);
    node_b.register_eval_oracle(vec![(q.to_string(), "STALE_POLICY_V1".to_string())], None);

    let scope = RequestScope::from_metadata(Some("acme"), Some("alice"), None);
    let ref_qa = Arc::new(BTreeMap::new());

    // 1. Both Pod A and Pod B populate their local L1 cache with STALE_POLICY_V1 at Epoch 1.
    let r_a1 = node_a
        .handle_chat_query(q, &scope, None, &cfg, &ref_qa)
        .await
        .expect("node_a seed");
    assert_eq!(r_a1.response_text, "STALE_POLICY_V1");
    let r_a_hit = node_a
        .handle_chat_query(q, &scope, None, &cfg, &ref_qa)
        .await
        .expect("node_a cached hit");
    assert_eq!(r_a_hit.route, RouteTier::LocalDirect);
    assert_eq!(r_a_hit.response_text, "STALE_POLICY_V1");

    // 2. Pod A is disconnected (does not poll); meanwhile Pod B runs `invalidate_epoch` (Epoch 1 -> 2)!
    let new_epoch = node_b.invalidate_epoch(None).await;
    assert_eq!(new_epoch, 2);

    // Upstream now returns the updated policy V2.
    node_a.register_eval_oracle(vec![(q.to_string(), "FRESH_POLICY_V2".to_string())], None);

    // 3. Pod A reconnects and executes its Redis Streams + Epoch Lease reconciliation pass!
    let rec = node_a.reconcile_cluster_sync().await;
    assert!(rec.redis_reachable);
    assert!(
        rec.epoch_resynced,
        "Node A must detect Epoch 2 via Redis Streams"
    );
    assert!(rec.stream_events_applied >= 1);

    // Pod A must NOT return STALE_POLICY_V1 — it must miss to upstream and serve FRESH_POLICY_V2!
    let r_a2 = node_a
        .handle_chat_query(q, &scope, None, &cfg, &ref_qa)
        .await
        .expect("node_a post-resync");
    assert_eq!(r_a2.route, RouteTier::FullOracle);
    assert_eq!(r_a2.response_text, "FRESH_POLICY_V2");

    // 4. Scenario B: Prolonged disconnect where Redis Stream `MAXLEN ~ 10000` trimmed the event!
    let epoch3 = node_b.invalidate_epoch(None).await;
    assert_eq!(epoch3, 3);
    {
        // Simulate MAXLEN trimming wiping out the missed stream event before Node A reconnects!
        let mut st = redis_state.lock().await;
        st.trim_stream();
    }
    node_a.register_eval_oracle(vec![(q.to_string(), "FRESH_POLICY_V3".to_string())], None);

    // Node A reconnects: XREAD gets 0 events, yet Global Epoch Lease heartbeat catches Epoch 3!
    let rec_lease = node_a.reconcile_cluster_sync().await;
    assert_eq!(rec_lease.stream_events_applied, 0);
    assert!(
        rec_lease.epoch_resynced,
        "Global Epoch Lease heartbeat MUST catch Epoch 3 even after Redis Stream MAXLEN trimming!"
    );
    assert_eq!(rec_lease.remote_epoch, Some(3));

    let r_a3 = node_a
        .handle_chat_query(q, &scope, None, &cfg, &ref_qa)
        .await
        .expect("node_a post-epoch-lease-resync");
    assert_eq!(r_a3.route, RouteTier::FullOracle);
    assert_eq!(r_a3.response_text, "FRESH_POLICY_V3");

    let stats_a = node_a.admin_stats();
    assert!(
        stats_a.redis_sync.epoch_resync_total >= 2,
        "expected >=2 epoch resyncs recorded, got {}",
        stats_a.redis_sync.epoch_resync_total
    );
    assert_eq!(stats_a.redis_sync.health_state, RedisHealthState::Healthy);

    // Verify Prometheus exposition includes `edkvm_epoch_resync_total`.
    let prom = node_a.render_prometheus_metrics();
    assert!(prom.contains("edkvm_epoch_resync_total 2"));
}

#[tokio::test]
async fn redis_outage_degrades_fail_open_without_blocking_requests() {
    let cfg = EdkvmConfig {
        enable_l2_global_sharing: true,
        // Point to an unreachable closed port to simulate Redis total outage.
        redis_url: "redis://127.0.0.1:1".to_string(),
        ..Default::default()
    };
    let oracle: Arc<dyn OraclePort> = Arc::new(CompositeOracleAdapter::new(cfg.stalk_dim));
    let slm: Arc<dyn SlmRendererPort> = Arc::new(ReqwestSlmRenderer::new());
    let gw = Arc::new(SharedKvGateway::new(&cfg, oracle, slm));
    gw.register_eval_oracle(
        vec![(
            "Explain Fail-Open".to_string(),
            "Gateway stays available.".to_string(),
        )],
        None,
    );
    let scope = RequestScope::from_metadata(Some("acme"), Some("bob"), None);
    let ref_qa = Arc::new(BTreeMap::new());

    let out = gw
        .handle_chat_query("Explain Fail-Open", &scope, None, &cfg, &ref_qa)
        .await
        .expect("must succeed Fail-Open even when Redis is down");
    assert_eq!(out.response_text, "Gateway stays available.");

    let rec = gw.reconcile_cluster_sync().await;
    assert!(!rec.redis_reachable);
    assert_eq!(
        gw.admin_stats().redis_sync.health_state,
        RedisHealthState::DegradedFailOpen
    );
}
