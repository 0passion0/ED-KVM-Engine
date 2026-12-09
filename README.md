<div align="center">

# ED-KVM

**A fast, paranoid semantic & tool-level cache proxy for LLMs and Agents.**  
Drop it in front of any OpenAI-compatible API to cut token bills and latency — without serving wrong answers.

[**English**](./README.md) · [**简体中文**](./README.zh-CN.md)

![Rust](https://img.shields.io/badge/Rust-Axum%20%2B%20Tokio-0f766e?style=flat-square)
![Zero Lexicon](https://img.shields.io/badge/Zero--Lexicon-Pure%20Math%20%2B%20Neural-7c3aed?style=flat-square)
![Precision](https://img.shields.io/badge/Hit%20Precision-97.6%25%20EN%20%7C%20100%25%20ZH-15803d?style=flat-square)
![License](https://img.shields.io/badge/License-PolyForm%20Noncommercial%201.0.0-b45309?style=flat-square)

</div>

---

## Why ED-KVM?

Most semantic caches just compute cosine similarity on embeddings and call it a day. That breaks fast in real life:

- Change one number (`> 1000` vs `< 1000`, `137` vs `1`) or flip word order (`A causes B` vs `B causes A`), and naive vector caches happily return the **wrong answer**.
- Multi-part prompts miss completely even when 80% of the question was already answered.
- AI Agents burn huge token budgets re-running identical read-only tools and re-sending 10KB JSON tool outputs from 6 turns ago on every single turn.

**ED-KVM** is a standalone Rust proxy built to fix all three — with zero hardcoded keyword/stopword lists.

---

## What It Does for You

- **Drop-in OpenAI Proxy**: Point your SDK's `base_url` to `http://127.0.0.1:8080/v1`. Works with OpenAI, Gemini, Anthropic, Ollama, and vLLM — both JSON and SSE streaming (`stream: true`).
- **Millisecond Hits, High Precision**: Reuses cached answers for exact and paraphrased queries in **< 10 ms** on the fast path, while strictly rejecting numeric, polarity, and word-order mismatches (**97.6% EN / 100% ZH** hit-only precision on adversarial benchmarks).
- **Partial Reuse for Compound Prompts**: Splits multi-part questions and serves the cached parts locally, calling the upstream LLM only for the missing delta.
- **Deep Agent Cost Reduction**:
  - **Tool-Result Cache**: Passively harvests read-only `role: tool` outputs and exposes `/v1/edkvm/tools/lookup` & `/store` with JSON key-order invariance — skip redundant DB/API calls across sessions.
  - **Cross-Context Tool-Loop Reuse**: Reuses tool-synthesis answers even when earlier conversation history differs.
  - **Prefix-Safe Context Compaction**: On long multi-turn cache misses, keeps your `system` prompt and recent turns untouched (preserving upstream KV cache warmth) while deduplicating and compacting bloated old tool outputs.
- **Safe & Self-Healing by Default**: Never caches PII/secrets, blocks mutating/denied tools, isolates by tenant/system-prompt/schema/tools, refreshes or evicts drifted cache entries automatically, and fails open to the upstream LLM if anything breaks.

---

## Quick Start

**Requirements**: Rust (`1.80+`) and Node.js (`20+`, only if running local ONNX embedding/reranker sidecars).

```bash
# 1. Copy config template
cp .env.example .env

# 2. Install local ONNX model runtime (one-time)
npm --prefix benchmarks install

# 3. Build & run ED-KVM (listens on http://127.0.0.1:8080)
#    Auto-starts local embedding (:18090) & reranker (:18091) unless remote URLs are set in .env
cargo run --release --manifest-path backend/Cargo.toml
```

### Use with any OpenAI SDK or `curl`

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-4o",
    "messages": [{"role": "user", "content": "Explain how Raft leader election works."}]
  }'
```

Every response includes telemetry headers (`X-EDKVM-Route`, `X-EDKVM-Tokens-Saved`, `X-EDKVM-Middleware-Ms`, etc.) so you can see hits and savings in real time.

### Optional: Short-Circuit Agent Tool Calls

```bash
# Check cached read-only tool result before calling an external API/DB (JSON key order doesn't matter)
curl http://127.0.0.1:8080/v1/edkvm/tools/lookup \
  -H "Content-Type: application/json" \
  -d '{"toolName": "get_service_topology", "arguments": {"env": "prod", "region": "us-east-1"}}'
```

---

## Endpoints at a Glance

| Endpoint | Purpose |
| :--- | :--- |
| `POST /v1/chat/completions` | OpenAI-compatible chat & SSE streaming proxy |
| `POST /v1/edkvm/tools/lookup` & `/store` | Cross-context canonical tool-result cache for Agents |
| `GET /v1/admin/stats` | Live hit rates, token savings, tool hits, and compaction stats |
| `POST /v1/admin/invalidate` | Instant O(1) epoch or namespace/key cache invalidation |
| `GET /metrics` | Prometheus metrics endpoint |
| `GET /healthz` | Health check |

---

## Repo Layout

```text
backend/      # Rust core proxy (Axum + Tokio)
benchmarks/   # Local ONNX sidecars & public benchmark suites
models/       # Lightweight binary latent probes (12 KB)
scripts/      # Zero-lexicon static audit & probe training scripts
dashboard/    # Optional web visualizer
```

---

## Verify Locally

```bash
python3 scripts/audit_zero_lexicon.py
cargo clippy --manifest-path backend/Cargo.toml --all-targets -- -D warnings
cargo test --manifest-path backend/Cargo.toml
```

---

## License

**ED-KVM** is released under the **[PolyForm Noncommercial License 1.0.0](./LICENSE)**.

- **Allowed**: Personal use, hobby projects, research, academic study, reading, forking, and modifying for non-commercial purposes.
- **Not Allowed**: Commercial use (including paid hosting, commercial products, or revenue-generating production use) without prior written permission.

For commercial licensing, reach out at `t44589622@gmail.com`.
