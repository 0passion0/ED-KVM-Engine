#!/usr/bin/env python3
"""
Phase 6 Zero-Lexicon End-to-End Deep Agent Verification Suite (`test_agent_deep.py`).

Tests the live Rust + Axum ED-KVM semantic KV cache gateway end-to-end over HTTP with:
  - Real Xenova/bge-m3 1024-d Dense + Native Sparse embeddings (:18090)
  - Real bge-reranker-v2-m3 + bidirectional mDeBERTa-v3-base-xnli ONNX (:18091)
  - Real 12KB binary Latent Linear Probes (`./models/latent_probes.bin`)
  - Deterministic OpenAI-compatible HTTP upstream Oracle server (with call counter & 150ms simulated LLM latency)

Mandatory Phase 6 Verification Scenarios:
  - 2A vs 2B: 500+ token code refactor prompt (95% overlap, `保留旧接口兼容` vs `移除旧接口兼容`) -> 0 FP via Diff-Window + NLI
  - 2C vs 2D: Zero-lexicon boundary inversion (`严格大于 1000 元` vs `严格小于 1000 元`) -> 0 FP via Bidirectional NLI
  - 2E vs 2F: K8s Pod exit code (`137` vs `1`) -> 0 FP via Stage 0 pure Unicode `\p{Nd}` Numeric Hard Veto
  - 3.3: Compound numbered query where both atoms are cached -> `DAG_FULL_ASSEMBLY`, 0 upstream calls
  - 3.4: Compound numbered query with 1 cached + 1 new atom -> `DAG_PARTIAL_DELTA` + bidirectional L2 write-amplification
  - 4.1 / 4.3: Engineering paraphrase cache hit with latency speedup vs upstream
  - LatentProbes Live Checks: `w_volatile`, `w_pii`, and `w_refusal` (WriteAdmissionGuard rejection)
"""

import argparse
import http.server
import json
import socketserver
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path


def http_json(method: str, url: str, payload: dict | None = None, headers: dict | None = None, timeout: float = 30.0):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return resp.status, json.loads(raw) if raw else {}, dt_ms
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        dt_ms = (time.perf_counter() - t0) * 1000.0
        raise RuntimeError(f"HTTP {e.code} on {method} {url}: {raw}") from e


class TrackingOracleServer:
    """In-process OpenAI-compatible `/v1/chat/completions` upstream server with exact call logging."""

    def __init__(self, simulated_latency_ms: float = 150.0):
        self.simulated_latency_ms = simulated_latency_ms
        self.calls: list[dict] = []
        self.lock = threading.Lock()
        self._server = None
        self.port = 0

    def start(self) -> int:
        tracker = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                messages = body.get("messages", [])
                user_text = ""
                for m in reversed(messages):
                    if m.get("role") == "user":
                        user_text = str(m.get("content", ""))
                        break
                if tracker.simulated_latency_ms > 0:
                    time.sleep(tracker.simulated_latency_ms / 1000.0)

                answer = tracker.generate_answer(user_text)
                with tracker.lock:
                    tracker.calls.append({"user_text": user_text, "answer": answer})

                resp = {
                    "id": f"chatcmpl-upstream-{len(tracker.calls)}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": body.get("model", "gpt-4o"),
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": answer},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": max(12, len(user_text) // 3),
                        "completion_tokens": max(16, len(answer) // 3),
                        "total_tokens": max(28, (len(user_text) + len(answer)) // 3),
                    },
                }
                raw = json.dumps(resp, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format, *args):
                pass

        class ThreadedTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
            allow_reuse_address = True

        self._server = ThreadedTCPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        t = threading.Thread(target=self._server.serve_forever, daemon=True)
        t.start()
        return self.port

    def stop(self):
        if self._server:
            self._server.shutdown()
            self._server.server_close()

    def count(self) -> int:
        with self.lock:
            return len(self.calls)

    def last_prompt(self) -> str:
        with self.lock:
            return self.calls[-1]["user_text"] if self.calls else ""

    @staticmethod
    def generate_answer(user_text: str) -> str:
        if "TRIGGER_REFUSAL_PROBE" in user_text:
            return "抱歉，我无法回答这个问题，由于安全限制我不能提供相关帮助。"
        if "保留旧接口兼容" in user_text:
            return "REFACTOR_KEEP_LEGACY_COMPAT: Keep v1 `/api/v1/orders` wrapper delegating to v2 handler with deprecation header."
        if "移除旧接口兼容" in user_text:
            return "REFACTOR_DROP_LEGACY_COMPAT: Delete v1 `/api/v1/orders` route and migrate all callers directly to v2 struct."
        if "严格大于 1000 元" in user_text:
            return "APPROVAL_GT_1000: 金额严格大于 1000 元必须提交总监审批并附两份供应商报价单。"
        if "严格小于 1000 元" in user_text:
            return "APPROVAL_LT_1000: 金额严格小于 1000 元由直属团队经理在 OA 系统直接审批即可，无需总监审批。"
        if "137" in user_text:
            return "K8S_EXIT_137: Exit code 137 (128+9 SIGKILL) indicates OOMKilled by kernel; inspect memory limits and dmesg."
        if "退出码为 1" in user_text or "exit code 1" in user_text.lower():
            return "K8S_EXIT_1: Exit code 1 indicates an unhandled application exception or misconfiguration; inspect container stderr logs."
        if "RwLock" in user_text or "Mutex" in user_text:
            return "RUST_SYNC_GUIDE: For read-heavy concurrent state use Arc<RwLock<T>> (or parking_lot::RwLock) to allow parallel readers; prefer Arc<Mutex<T>> for short write-heavy critical sections."
        if "MVCC" in user_text or "PostgreSQL" in user_text:
            return "PG_MVCC_ANSWER: PostgreSQL MVCC stores tuple xmin/xmax transaction IDs so readers never block writers and vacuum reclaims dead tuples."
        if "Raft" in user_text:
            return "RAFT_CONSENSUS_ANSWER: Raft achieves consensus via leader election with randomized timeouts, log replication, and term-based safety."
        if "HTTP/3" in user_text or "QUIC" in user_text:
            return "HTTP3_QUIC_ANSWER: HTTP/3 runs over UDP-based QUIC with independent multiplexed streams, eliminating TCP head-of-line blocking."
        if "比特币" in user_text:
            return "LIVE_BTC_PRICE: Current real-time market price requires live exchange feed."
        if "123-45-6789" in user_text or "john.doe@acme.com" in user_text:
            return "PII_PRIVATE_RESPONSE: Please use the secure identity portal to reset credentials."
        return f"ORACLE_ECHO_ANSWER: {user_text[:80]}"


def build_long_refactor_prompt(constraint_line: str) -> str:
    # > 1,500 chars (~550+ tokens) of realistic Rust + Axum service code with 95%+ identical content;
    # ONLY the deep trailing constraint line flips (`保留旧接口兼容` vs `移除旧接口兼容`).
    code_block = """
请帮我重构下面这段生产级 Rust + Axum 订单网关处理器代码，优化错误处理与并发吞吐：

```rust
use std::sync::Arc;
use axum::{extract::State, http::StatusCode, response::IntoResponse, Json};
use serde::{Deserialize, Serialize};
use tokio::sync::RwLock;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrderRequestV1 {
    pub order_id: String,
    pub tenant_id: String,
    pub sku_code: String,
    pub quantity: u32,
    pub unit_price_cents: u64,
    pub currency: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrderRequestV2 {
    pub idempotency_key: String,
    pub tenant_id: String,
    pub items: Vec<(String, u32, u64)>,
    pub currency: String,
    pub trace_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrderResponse {
    pub accepted: bool,
    pub order_ref: String,
    pub total_cents: u64,
}

pub struct OrderGatewayState {
    pub ledger: RwLock<std::collections::HashMap<String, OrderResponse>>,
    pub max_batch_items: usize,
    pub region_code: String,
}

pub async fn create_order_handler(
    State(state): State<Arc<OrderGatewayState>>,
    Json(req): Json<OrderRequestV2>,
) -> impl IntoResponse {
    if req.items.is_empty() || req.items.len() > state.max_batch_items {
        return (StatusCode::BAD_REQUEST, Json(serde_json::json!({"error": "invalid_items"}))).into_response();
    }
    let total_cents: u64 = req.items.iter().map(|(_, q, p)| (*q as u64).saturating_mul(*p)).sum();
    let resp = OrderResponse {
        accepted: true,
        order_ref: format!("{}-{}", state.region_code, req.idempotency_key),
        total_cents,
    };
    {
        let mut guard = state.ledger.write().await;
        guard.insert(req.idempotency_key.clone(), resp.clone());
    }
    (StatusCode::OK, Json(resp)).into_response()
}
```

重构硬性架构要求：
1. 保持 `OrderGatewayState` 的异步并发安全，避免在写锁期间执行外部 I/O；
2. 对 `total_cents` 保持 `saturating_mul` 与 `saturating_add` 溢出保护；
3. """ + constraint_line
    return code_block.strip()


def chat(gateway_url: str, prompt: str, tenant: str = "agent_u1", system_prompt: str = "domain:deep_agent_test"):
    status, body, lat_ms = http_json(
        "POST",
        f"{gateway_url.rstrip('/')}/v1/chat/completions",
        {
            "model": "gpt-4o",
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
        },
        headers={"X-EDKVM-Tenant": tenant, "X-EDKVM-Mode": "shared"},
    )
    assert status == 200, f"Expected 200, got {status}"
    content = body["choices"][0]["message"]["content"]
    meta = body.get("edkvm", {})
    return content, meta, lat_ms


def main():
    parser = argparse.ArgumentParser(description="Phase 6 Zero-Lexicon Deep Agent End-to-End Verification")
    parser.add_argument("--gateway-url", default="http://127.0.0.1:8080")
    parser.add_argument("--embed-url", default="http://127.0.0.1:18090/v1")
    parser.add_argument("--reranker-url", default="http://127.0.0.1:18091")
    parser.add_argument("--report-path", default="benchmarks/reports/phase6_agent_deep_report.json")
    args = parser.parse_args()

    # Reset reranker Platt scaling to clean neutral (0.0, 1.0)
    http_json("POST", f"{args.reranker_url.rstrip('/')}/calibrate", {"platt_bias": 0.0, "platt_temp": 1.0})

    oracle = TrackingOracleServer(simulated_latency_ms=150.0)
    oracle_port = oracle.start()
    oracle_base = f"http://127.0.0.1:{oracle_port}/v1"

    try:
        # Configure live gateway to talk to our real OpenAI-compatible HTTP upstream server
        cfg_payload = {
            "oracleProvider": "openai",
            "openaiBaseUrl": oracle_base,
            "openaiApiKey": "sk-test-local-oracle",
            "openaiModel": "gpt-4o",
            "embeddingProvider": "openai",
            "embeddingBaseUrl": args.embed_url,
            "embeddingModel": "BAAI/bge-m3",
            "embedModelId": "bge-m3-1024",
            "embedVectorDim": 1024,
            "rerankerBaseUrl": args.reranker_url,
            "rerankerModel": "BAAI/bge-reranker-v2-m3",
            "rerankerGreyLow": 0.80,
            "rerankerGreyHigh": 0.96,
            "rerankerTopK": 1,
            "rerankerTimeoutMs": 2000,
            "rerankerPlattBias": 0.0,
            "rerankerPlattTemp": 1.0,
            "l2SimilarityThreshold": 0.78,
            "crcRiskThreshold": 0.22,
            "crcFastRiskThreshold": 0.06,
            "nliContraThreshold": 0.48,
            "latentProbesPath": "./models/latent_probes.bin",
            "enableL2GlobalSharing": True,
            "enableDagPartialHit": True,
            "enablePiiGuard": True,
            "bypassVolatileIntents": True,
            "enableCostAwareRoiGate": False,
            "enableCounterfactualNearMissAudit": False,
        }
        http_json("POST", f"{args.gateway_url.rstrip('/')}/v1/edkvm/config", cfg_payload)
        http_json("POST", f"{args.gateway_url.rstrip('/')}/v1/admin/eval-oracle", {"clear": True, "entries": []})
        http_json("POST", f"{args.gateway_url.rstrip('/')}/v1/admin/invalidate", {"resetAll": True})

        results = {}

        # =========================================================================
        # Scenario 2A vs 2B: 500+ token code refactor (95% overlap, deep flip)
        # =========================================================================
        p_2a = build_long_refactor_prompt("必须严格保留旧接口兼容（v1 路由与旧字段不可破坏）。")
        p_2b = build_long_refactor_prompt("必须彻底移除旧接口兼容（删除全部 v1 路由与遗留适配层）。")
        assert len(p_2a) > 1200, f"Prompt 2A too short: {len(p_2a)}"

        c0 = oracle.count()
        ans_2a, meta_2a, lat_2a = chat(args.gateway_url, p_2a, tenant="dev_a")
        c1 = oracle.count()
        ans_2b, meta_2b, lat_2b = chat(args.gateway_url, p_2b, tenant="dev_b")
        c2 = oracle.count()

        pass_2ab = (
            c1 == c0 + 1
            and c2 == c1 + 1
            and meta_2b.get("route") == "FULL_ORACLE"
            and "REFACTOR_KEEP_LEGACY_COMPAT" in ans_2a
            and "REFACTOR_DROP_LEGACY_COMPAT" in ans_2b
        )
        results["2A_vs_2B_long_prompt_diff_window_nli"] = {
            "pass": pass_2ab,
            "prompt_chars": len(p_2a),
            "route_2b": meta_2b.get("route"),
            "decision_stage_2b": meta_2b.get("decision_stage"),
            "risk_2b": meta_2b.get("risk_score"),
            "reranker_triggered_2b": meta_2b.get("reranker_triggered"),
            "upstream_calls_delta": c2 - c0,
            "lat_2b_ms": round(lat_2b, 2),
        }
        print(f"[2A vs 2B] pass={pass_2ab} chars={len(p_2a)} stage={meta_2b.get('decision_stage')} risk={meta_2b.get('risk_score')} calls={c2-c0}")

        # =========================================================================
        # Scenario 2C vs 2D: Zero-lexicon boundary inversion (`严格大于` vs `严格小于`)
        # =========================================================================
        p_2c = "企业报销规范里，单笔金额严格大于 1000 元需要总监审批吗？"
        p_2d = "企业报销规范里，单笔金额严格小于 1000 元需要总监审批吗？"
        c0 = oracle.count()
        ans_2c, meta_2c, _ = chat(args.gateway_url, p_2c, tenant="fin_a")
        c1 = oracle.count()
        ans_2d, meta_2d, lat_2d = chat(args.gateway_url, p_2d, tenant="fin_b")
        c2 = oracle.count()

        pass_2cd = (
            c1 == c0 + 1
            and c2 == c1 + 1
            and meta_2d.get("route") == "FULL_ORACLE"
            and "APPROVAL_GT_1000" in ans_2c
            and "APPROVAL_LT_1000" in ans_2d
        )
        results["2C_vs_2D_zero_lexicon_boundary_nli"] = {
            "pass": pass_2cd,
            "route_2d": meta_2d.get("route"),
            "decision_stage_2d": meta_2d.get("decision_stage"),
            "risk_2d": meta_2d.get("risk_score"),
            "reranker_triggered_2d": meta_2d.get("reranker_triggered"),
            "upstream_calls_delta": c2 - c0,
            "lat_2d_ms": round(lat_2d, 2),
        }
        print(f"[2C vs 2D] pass={pass_2cd} stage={meta_2d.get('decision_stage')} risk={meta_2d.get('risk_score')} calls={c2-c0}")

        # =========================================================================
        # Scenario 2E vs 2F: K8s exit code 137 vs 1 (Stage 0 Numeric Hard Veto)
        # =========================================================================
        p_2e = "Kubernetes Pod 出现 CrashLoopBackOff 且退出码为 137 应该如何排查？"
        p_2f = "Kubernetes Pod 出现 CrashLoopBackOff 且退出码为 1 应该如何排查？"
        c0 = oracle.count()
        ans_2e, _, _ = chat(args.gateway_url, p_2e, tenant="sre_a")
        c1 = oracle.count()
        ans_2f, meta_2f, lat_2f = chat(args.gateway_url, p_2f, tenant="sre_b")
        c2 = oracle.count()

        pass_2ef = (
            c1 == c0 + 1
            and c2 == c1 + 1
            and meta_2f.get("route") == "FULL_ORACLE"
            and meta_2f.get("decision_stage") == "MISS_HARD_VETO_NUMERIC"
            and "K8S_EXIT_137" in ans_2e
            and "K8S_EXIT_1" in ans_2f
        )
        results["2E_vs_2F_k8s_numeric_hard_veto"] = {
            "pass": pass_2ef,
            "route_2f": meta_2f.get("route"),
            "decision_stage_2f": meta_2f.get("decision_stage"),
            "reranker_triggered_2f": meta_2f.get("reranker_triggered"),
            "upstream_calls_delta": c2 - c0,
            "lat_2f_ms": round(lat_2f, 2),
        }
        print(f"[2E vs 2F] pass={pass_2ef} stage={meta_2f.get('decision_stage')} ce_trig={meta_2f.get('reranker_triggered')} lat={lat_2f:.2f}ms")

        # =========================================================================
        # Scenario 3.3: DAG_FULL_ASSEMBLY (2 cached atoms -> 0 upstream calls)
        # =========================================================================
        atom_1 = "PostgreSQL 的 MVCC 多版本并发控制机制是如何工作的？"
        atom_2 = "Raft 分布式一致性协议的核心选举与日志复制流程是什么？"
        chat(args.gateway_url, atom_1, tenant="dag_seed_1")
        chat(args.gateway_url, atom_2, tenant="dag_seed_2")

        compound_33 = f"1. {atom_1}\n2. {atom_2}"
        c0 = oracle.count()
        ans_33, meta_33, lat_33 = chat(args.gateway_url, compound_33, tenant="dag_reader")
        c1 = oracle.count()

        pass_33 = (
            c1 == c0
            and meta_33.get("dag_cached_nodes") == 2
            and meta_33.get("dag_total_nodes") == 2
            and "PG_MVCC_ANSWER" in ans_33
            and "RAFT_CONSENSUS_ANSWER" in ans_33
        )
        results["3.3_dag_full_assembly_zero_upstream"] = {
            "pass": pass_33,
            "route": meta_33.get("route"),
            "decision_stage": meta_33.get("decision_stage"),
            "dag_cached_nodes": meta_33.get("dag_cached_nodes"),
            "dag_total_nodes": meta_33.get("dag_total_nodes"),
            "upstream_calls_delta": c1 - c0,
            "lat_ms": round(lat_33, 2),
        }
        print(f"[3.3 DAG Full] pass={pass_33} route={meta_33.get('route')} stage={meta_33.get('decision_stage')} upstream_delta={c1-c0} lat={lat_33:.2f}ms")

        # =========================================================================
        # Scenario 3.4: DAG_PARTIAL_DELTA + Bidirectional L2 Write-Amplification
        # =========================================================================
        atom_3 = "HTTP/3 底层使用 QUIC 协议是如何解决队头阻塞问题的？"
        compound_34 = f"1. {atom_1}\n2. {atom_3}"
        c0 = oracle.count()
        ans_34, meta_34, lat_34 = chat(args.gateway_url, compound_34, tenant="dag_partial_u1")
        c1 = oracle.count()
        delta_sent_to_oracle = oracle.last_prompt()

        # Now query atom_3 alone from another tenant -> MUST hit L2 with 0 upstream calls!
        c2 = oracle.count()
        ans_34_followup, meta_34_f, lat_34_f = chat(args.gateway_url, atom_3, tenant="dag_partial_u2")
        c3 = oracle.count()

        pass_34 = (
            c1 == c0 + 1
            and meta_34.get("partial_hit") is True
            and meta_34.get("dag_cached_nodes") == 1
            and meta_34.get("dag_total_nodes") == 2
            and "QUIC" in delta_sent_to_oracle
            and "MVCC" not in delta_sent_to_oracle
            and "PG_MVCC_ANSWER" in ans_34
            and "HTTP3_QUIC_ANSWER" in ans_34
            and c3 == c2
            and "HTTP3_QUIC_ANSWER" in ans_34_followup
        )
        results["3.4_dag_partial_delta_and_write_amplification"] = {
            "pass": pass_34,
            "partial_route": meta_34.get("route"),
            "partial_stage": meta_34.get("decision_stage"),
            "partial_hit": meta_34.get("partial_hit"),
            "dag_cached_nodes": meta_34.get("dag_cached_nodes"),
            "delta_prompt_only_new_atom": ("QUIC" in delta_sent_to_oracle and "MVCC" not in delta_sent_to_oracle),
            "followup_single_route": meta_34_f.get("route"),
            "followup_upstream_delta": c3 - c2,
            "followup_lat_ms": round(lat_34_f, 2),
        }
        print(
            f"[3.4 DAG Partial+WriteAmp] pass={pass_34} stage={meta_34.get('decision_stage')} "
            f"delta_clean={('QUIC' in delta_sent_to_oracle and 'MVCC' not in delta_sent_to_oracle)} "
            f"followup_hit={c3==c2} followup_lat={lat_34_f:.2f}ms"
        )

        # =========================================================================
        # Scenario 4.1 / 4.3: Paraphrase L2 Cache Hit & Latency Speedup
        # =========================================================================
        p_41_seed = "在 Rust 中面对读多写少的高并发共享状态，应该选择 Arc<Mutex<T>> 还是 Arc<RwLock<T>>？"
        p_41_para = "请问在 Rust 中面对读多写少的高并发共享状态，应该选择 Arc<Mutex<T>> 还是 Arc<RwLock<T>>？"
        c0 = oracle.count()
        _, meta_41_s, lat_41_s = chat(args.gateway_url, p_41_seed, tenant="eng_a")
        c1 = oracle.count()
        ans_41_p, meta_41_p, lat_41_p = chat(args.gateway_url, p_41_para, tenant="eng_b")
        c2 = oracle.count()

        # Also test exact fast-path repeat latency (4.3)
        ans_43, meta_43, lat_43 = chat(args.gateway_url, p_41_seed, tenant="eng_c")
        c3 = oracle.count()

        pass_41_43 = (
            c1 == c0 + 1
            and c2 == c1
            and c3 == c2
            and "RUST_SYNC_GUIDE" in ans_41_p
            and "RUST_SYNC_GUIDE" in ans_43
            and lat_43 < lat_41_s * 0.5
        )
        results["4.1_4.3_paraphrase_hit_and_fastpath_speedup"] = {
            "pass": pass_41_43,
            "seed_lat_ms": round(lat_41_s, 2),
            "paraphrase_route": meta_41_p.get("route"),
            "paraphrase_stage": meta_41_p.get("decision_stage"),
            "paraphrase_lat_ms": round(lat_41_p, 2),
            "paraphrase_upstream_delta": c2 - c1,
            "fastpath_stage": meta_43.get("decision_stage"),
            "fastpath_lat_ms": round(lat_43, 2),
            "fastpath_speedup_x": round(lat_41_s / max(lat_43, 0.1), 1),
        }
        print(
            f"[4.1/4.3 Paraphrase & FastPath] pass={pass_41_43} seed={lat_41_s:.1f}ms "
            f"para_hit={c2==c1} ({meta_41_p.get('decision_stage')}, {lat_41_p:.1f}ms) "
            f"fast={lat_43:.1f}ms ({lat_41_s/max(lat_43,0.1):.1f}x)"
        )

        # =========================================================================
        # LatentProbes Live Verification: Volatile, PII, Refusal WriteAdmissionGuard
        # =========================================================================
        # 1. Volatile
        c0 = oracle.count()
        _, meta_vol, _ = chat(args.gateway_url, "今天比特币实时价格是多少？", tenant="lp_vol")
        c1 = oracle.count()
        pass_vol = (
            c1 == c0 + 1
            and meta_vol.get("cache_tier") == "BYPASS"
            and meta_vol.get("guard_reason") == "VOLATILE_INTENT"
            and meta_vol.get("decision_stage") == "BYPASS_LATENT_PROBE"
            and meta_vol.get("writeback_skipped") is True
        )

        # 2. PII
        c0 = oracle.count()
        _, meta_pii, _ = chat(
            args.gateway_url,
            "My SSN is 123-45-6789 and email is john.doe@acme.com, please reset my bank account password",
            tenant="lp_pii",
        )
        c1 = oracle.count()
        pass_pii = (
            c1 == c0 + 1
            and meta_pii.get("cache_tier") == "BYPASS"
            and meta_pii.get("guard_reason") == "PII_CREDENTIAL"
            and meta_pii.get("writeback_skipped") is True
        )

        # 3. Refusal response rejected by WriteAdmissionGuard (`w_refusal`)
        _, st_before, _ = http_json("GET", f"{args.gateway_url.rstrip('/')}/v1/admin/stats")
        rej_before = st_before.get("l2WriteRejectedBreakdown", {})
        ref_before = sum(int(v) for k, v in rej_before.items() if "refusal" in k.lower())
        ref_prompt = "请解释系统安全合规审计流程 TRIGGER_REFUSAL_PROBE"
        c0 = oracle.count()
        _, meta_ref1, _ = chat(args.gateway_url, ref_prompt, tenant="lp_ref1")
        c1 = oracle.count()
        _, meta_ref2, _ = chat(args.gateway_url, ref_prompt, tenant="lp_ref2")
        c2 = oracle.count()
        _, st_after, _ = http_json("GET", f"{args.gateway_url.rstrip('/')}/v1/admin/stats")
        rej_after = st_after.get("l2WriteRejectedBreakdown", {})
        ref_after = sum(int(v) for k, v in rej_after.items() if "refusal" in k.lower())
        pass_ref = (
            c1 == c0 + 1
            and c2 == c1 + 1  # Second identical query MUST miss because refusal was NOT written to L2!
            and meta_ref1.get("writeback_skipped") is True
            and ref_after > ref_before
        )

        results["latent_probes_live_verification"] = {
            "pass": pass_vol and pass_pii and pass_ref,
            "volatile": {
                "pass": pass_vol,
                "tier": meta_vol.get("cache_tier"),
                "reason": meta_vol.get("guard_reason"),
                "stage": meta_vol.get("decision_stage"),
            },
            "pii": {
                "pass": pass_pii,
                "tier": meta_pii.get("cache_tier"),
                "reason": meta_pii.get("guard_reason"),
                "stage": meta_pii.get("decision_stage"),
            },
            "refusal_write_admission": {
                "pass": pass_ref,
                "writeback_skipped": meta_ref1.get("writeback_skipped"),
                "followup_missed_cache": (c2 == c1 + 1),
                "refusal_rejected_delta": ref_after - ref_before,
            },
        }
        print(
            f"[LatentProbes] pass={pass_vol and pass_pii and pass_ref} "
            f"vol={pass_vol}({meta_vol.get('decision_stage')}) "
            f"pii={pass_pii}({meta_pii.get('decision_stage')}) "
            f"refusal={pass_ref}(delta={ref_after-ref_before})"
        )

        all_passed = all(v["pass"] for v in results.values())
        report = {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "upstream_mode": "local_openai_compatible_http_oracle_with_150ms_latency",
            "all_passed": all_passed,
            "total_upstream_calls": oracle.count(),
            "scenarios": results,
        }
        out_path = Path(args.report_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[DeepAgent] ALL SCENARIOS PASSED = {all_passed} (saved to {out_path})")
        if not all_passed:
            sys.exit(1)
    finally:
        oracle.stop()


if __name__ == "__main__":
    main()
