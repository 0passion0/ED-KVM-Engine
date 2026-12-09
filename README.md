<div align="center">

```text
███████╗██████╗       ██╗  ██╗██╗   ██╗███╗   ███╗
██╔════╝██╔══██╗      ██║ ██╔╝██║   ██║████╗ ████║
█████╗  ██║  ██║█████╗█████╔╝ ██║   ██║██╔████╔██║
██╔══╝  ██║  ██║╚════╝██╔═██╗ ╚██╗ ██╔╝██║╚██╔╝██║
███████╗██████╔╝      ██║  ██╗ ╚████╔╝ ██║ ╚═╝ ██║
╚══════╝╚═════╝       ╚═╝  ╚═╝  ╚═══╝  ╚═╝     ╚═╝
```

**Fast, paranoid semantic & tool-level cache proxy for LLMs and Agents.**  
*Written in Rust. Zero hardcoded keyword lists. Drop-in OpenAI proxy.*

[**English**](./README.md) · [**简体中文**](./README.zh-CN.md)

[![Rust](https://img.shields.io/badge/rust-axum%20%2B%20tokio-0f766e?style=flat-square&logo=rust)](./backend)
[![Zero Lexicon](https://img.shields.io/badge/lexicons-0%20hardcoded%20words-7c3aed?style=flat-square)](./scripts/audit_zero_lexicon.py)
[![Tests](https://img.shields.io/badge/tests-103%20passing-15803d?style=flat-square)](./backend/tests)
[![License](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-b45309?style=flat-square)](./LICENSE)

</div>

---

## The Problem With Naive Semantic Caches

Computing `cosine(embed(q1), embed(q2)) > 0.95` looks great in a toy demo and **falls apart in production**:

- Flip one number (`amount > 1000` vs `amount < 1000`, `exit code 137` vs `exit code 1`) or swap subject/object (`PAWS` / `PAWS-X`), and pure cosine similarity still scores **> 0.95** — happily returning the **wrong answer** (`70%–100%` false-hit rate on adversarial benchmarks).
- Ask a two-part question where 1 part is already cached, and flat caches miss the whole thing.
- Run a multi-turn AI Agent, and you burn tokens re-executing identical read-only tools and re-sending 10KB JSON tool outputs from 6 turns ago on every single turn.

**ED-KVM** sits in front of your LLM API (`http://127.0.0.1:8080/v1`) and solves all three in Rust — without a single hardcoded stopword, antonym, or keyword list (`python3 scripts/audit_zero_lexicon.py` enforces 0 violations).

---

## Real Benchmarks (Untouched Blind Tests, CPU INT8)

All numbers below come straight from real public datasets (`PAWS`, `QQP`, `MuSiQue`, `GSM8K`, `NQ-Open`, `PAWS-X`, `BQ`, `LCQMC`, `GSM8K_zh`, `T2`) with strict `dev ∩ blind_test = ∅` isolation — raw logs live in [`benchmarks/reports/`](./benchmarks/reports/).

<p align="center">
  <img src="./docs/assets/precision_vs_fp.svg" alt="ED-KVM Hit-Only Precision vs Adversarial False-Hit Rate" width="100%"/>
</p>

### Head-to-Head vs. Naive Cosine Caches

| System | EN Hit-Only Precision | ZH Hit-Only Precision | PAWS / PAWS-X FP | GSM8K / GSM8K_zh FP | Output Token Savings | Latency P50 / P95 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive Cosine (`τ = 0.85`) | 34.74% | 37.11% | 100.0% / 95.1% | 100.0% / 100.0% | — *(corrupted)* | 25.9 / 51.8 ms |
| Naive Cosine (`τ = 0.90`) | 31.63% | 44.57% | 100.0% / 79.3% | 98.7% / 100.0% | — *(corrupted)* | 29.2 / 54.0 ms |
| Naive Cosine (`τ = 0.95`) | 21.09% | 54.75% | 70.6% / 32.9% | 78.2% / 98.4% | — *(corrupted)* | 28.2 / 55.0 ms |
| **ED-KVM (Cold Blind Stream)** | **97.58%** | **100.00%** | **1.96% / 0.00%** | **0.00% / 0.00%** | **21.96%** *(EN cold)* | **5.37 / 85.76 ms** *(EN)* · **6.36 / 34.58 ms** *(ZH)* |
| **ED-KVM (Zipf `α = 1.0`, 20% Hard Neg)** | **99.84%** | — | **0.96%** *(hard-neg)* | **0.00%** | **68.79%** *(63.6% fewer calls)* | **1.43 / 6.68 ms** |

<p align="center">
  <img src="./docs/assets/zipf_economics_latency.svg" alt="ED-KVM Latency Collapse and Net Dollar Savings per 1M Requests" width="100%"/>
</p>

### Agent E2E Reality Check (`benchmarks/reports/phase65_agent_deep_report.json`)

| Real Scenario | Result | Observed Latency / Cost |
| :--- | :--- | :--- |
| Exact fast-path repeat (`HIT_EXACT_ZERO_EMBED`) | Zero embed + zero LLM call | **1.31 ms** (**120x** vs 156.8 ms upstream) |
| Multi-part compound query (`DAG_FULL_ASSEMBLY`) | Assembled locally from cached sub-answers | **6.19 ms** (**0** upstream calls) |
| Partial compound query (`DAG_PARTIAL_DELTA`) | Sends *only* the missing sub-question to LLM | Follow-up single query hits in **1.47 ms** |
| 1,952-char prompt with 1 flipped tail constraint | Blocked (`risk = 1.0`, Diff-Window NLI) | **0** false hits |
| K8s exit code numeric flip (`137` vs `1`) | Hard-vetoed before reranker | **0** reranker calls, **0** false hits |
| Cross-context tool-result & suffix loop reuse | Reuses `role: tool` outputs & syntheses across threads | **0** duplicate DB/API & LLM calls |

---

## What It Gives You

- **Drop-in OpenAI Proxy**: Change one line (`base_url = "http://127.0.0.1:8080/v1"`). Works with OpenAI, Gemini, Anthropic, Ollama, and vLLM — both JSON and SSE streaming (`stream: true`).
- **Paranoid Precision**: Catches numeric flips, operator flips, word-order swaps, and tail edits before a cached answer ever touches your user.
- **Partial Reuse for Compound Prompts**: Splits multi-part prompts, serves cached chunks instantly, and pays the upstream LLM only for the missing delta.
- **Built for AI Agents**:
  - **Tool-Result Cache**: Passively harvests read-only `role: tool` outputs and exposes `/v1/edkvm/tools/lookup` & `/store` (invariant to JSON key order and whitespace).
  - **Cross-Context Tool-Loop Reuse**: Reuses tool-synthesis answers even when earlier conversation turns are completely different.
  - **Prefix-Safe Context Compaction**: On long multi-turn misses, keeps your `system` prompt and recent turns byte-identical (preserving upstream KV cache warmth) while deduplicating and digesting bloated historical tool outputs.
- **Zero-Drama Safety**: Never caches PII/secrets, blocks denylisted/mutating tools, isolates by tenant/system-prompt/schema/tools, auto-heals drifted entries via sampled shadow audits, and fails open to the upstream LLM on any local error.

---

## How a Request Flows

```text
Client / Agent SDK  ──▶  ED-KVM (:8080, Rust/Axum)
                           │
                           ├─ 0. Safety & Contract Gate (PII, schema/tools/tenant isolation, volatile bypass)
                           ├─ 1. Zero-Embed O(1) Exact + Tool-Loop Suffix Cache           ──▶ ~1.3 ms hit
                           ├─ 2. Hybrid Dense+Sparse Recall + Causal DAG Partial Split     ──▶ ~6.2 ms hit
                           ├─ 3. Math Hard-Vetoes (numbers/order) + Grey-Zone NLI + CRC    ──▶ >= 97.6% precision
                           └─ 4. Miss? Compact old agent turns + Singleflight coalescing  ──▶ Upstream LLM
```

---

## Quick Start

**Requirements**: Rust `1.80+` and Node.js `20+` (only if using local ONNX sidecars).

```bash
cp .env.example .env
npm --prefix benchmarks install
cargo run --release --manifest-path backend/Cargo.toml
```

ED-KVM listens on `http://127.0.0.1:8080` and automatically starts the local embedding (`:18090`) and reranker (`:18091`) sidecars unless remote URLs are configured in `.env`.

### 1. Proxy any LLM call

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-4o",
    "messages": [{"role": "user", "content": "Explain Raft leader election in 3 bullet points."}]
  }'
```

Inspect real-time decisions via response headers: `X-EDKVM-Route`, `X-EDKVM-Tokens-Saved`, `X-EDKVM-Middleware-Ms`.

### 2. Short-circuit Agent read-only tools

```bash
curl http://127.0.0.1:8080/v1/edkvm/tools/lookup \
  -H "Content-Type: application/json" \
  -d '{"toolName": "get_service_topology", "arguments": {"env": "prod", "region": "us-east-1"}}'
```

### Key Endpoints

| Endpoint | Purpose |
| :--- | :--- |
| `POST /v1/chat/completions` | OpenAI-compatible chat & SSE streaming proxy |
| `POST /v1/edkvm/tools/lookup` & `/store` | Cross-context canonical tool-result cache |
| `GET /v1/admin/stats` | Hit rates, token savings, tool hits, compaction & self-heal stats |
| `POST /v1/admin/invalidate` | Instant O(1) epoch or surgical namespace/key invalidation |
| `GET /metrics` | Prometheus OpenMetrics export |
| `GET /healthz` | Health probe |

### Hack & Verify

```bash
python3 scripts/audit_zero_lexicon.py
cargo clippy --manifest-path backend/Cargo.toml --all-targets -- -D warnings
cargo test --manifest-path backend/Cargo.toml
```

---

## References & Inspirations

### Papers
- **Conformal Risk Control** — Angelopoulos, Bates, Fisch, Lei, Schuster (*ICLR 2024*) · [arXiv:2208.02814](https://arxiv.org/abs/2208.02814)
- **Game-Theoretic Statistics and Safe Anytime-Valid Inference (E-Processes)** — Ramdas, Grünwald, Vovk, Shafer (*Statistical Science, 2023*) · [arXiv:2210.01948](https://arxiv.org/abs/2210.01948)
- **TinyLFU: A Highly Efficient Cache Admission Policy** — Einziger, Friedman, Manes (*ACM TOS, 2017*) · [arXiv:1512.00727](https://arxiv.org/abs/1512.00727)
- **Efficient and Robust Approximate Nearest Neighbor Search Using HNSW Graphs** — Malkov & Yashunin (*IEEE TPAMI, 2018*) · [arXiv:1603.09320](https://arxiv.org/abs/1603.09320)
- **BGE M3-Embedding: Multi-Lingual, Multi-Functionality, Multi-Granularity Text Embeddings** — Chen et al. (*BAAI, 2024*) · [arXiv:2402.03216](https://arxiv.org/abs/2402.03216)
- **Computing on Functions Using Randomized Vector Representations (FHRR / FPE)** — Frady et al. (*2021*) · [arXiv:2109.03429](https://arxiv.org/abs/2109.03429)
- **Toward a Spectral Theory of Cellular Sheaves** — Hansen & Ghrist (*2019*) · [arXiv:1808.01513](https://arxiv.org/abs/1808.01513)
- **Learning to (Learn at Test Time): RNNs with Expressive Hidden States (TTT)** — Sun et al. (*2024*) · [arXiv:2407.04620](https://arxiv.org/abs/2407.04620)
- **PAWS: Paraphrase Adversaries from Word Scrambling** — Zhang, Baldridge, He (*NAACL 2019*) · [arXiv:1904.01130](https://arxiv.org/abs/1904.01130)
- **Probabilistic Outputs for Support Vector Machines (Platt Scaling)** — Platt (*1999*) & **Information Value Theory (VoI)** — Howard (*1966*)

### Related Projects & Ecosystem
- [GPTCache](https://github.com/zilliztech/GPTCache) — Open-source semantic caching for LLMs
- [vLLM](https://github.com/vllm-project/vllm) & [SGLang](https://github.com/sgl-project/sglang) — Engine-level KV prefix caching (RadixAttention / APC) complemented at the HTTP gateway layer by ED-KVM
- [LiteLLM](https://github.com/BerriAI/litellm) & [Portkey AI Gateway](https://github.com/Portkey-AI/gateway) — Multi-provider OpenAI-compatible LLM gateways
- [FlagEmbedding (`bge-m3` / `bge-reranker-v2-m3`)](https://github.com/FlagOpen/FlagEmbedding) — Multilingual dense+sparse embeddings & rerankers
- [mDeBERTa-v3-base-xnli](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7) — Multilingual NLI verifier for Stage-2 entailment gating
- [Axum](https://github.com/tokio-rs/axum) & [Tokio](https://github.com/tokio-rs/tokio) — High-throughput async Rust runtime

---

## License

**ED-KVM** is open under the **[PolyForm Noncommercial License 1.0.0](./LICENSE)**.

- **Allowed**: Personal hacking, hobby projects, research, study, forking, and non-commercial use.
- **Not Allowed**: Commercial use (paid hosting, commercial products, or revenue-generating production deployments) without written permission.

Commercial licensing inquiries: `t44589622@gmail.com`.
