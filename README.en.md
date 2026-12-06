<div align="center">

# ED-KVM Manifold Engine (Enterprise Semantic KV Cache Gateway)

**Model-Agnostic Application-Layer Dynamical KV Manifold & Symbolic Risk Gateway · Enforcing $\ge 95\%$ Hit-Only Precision**

[**简体中文**](./README.md) · [**English**](./README.en.md)

![License](https://img.shields.io/badge/License-Proprietary%20%2F%20Closed%20Source-b91c1c)
![Rust Core](https://img.shields.io/badge/Core-Rust%20%2B%20Axum%20%2B%20Tokio-0f766e)
![Frontend](https://img.shields.io/badge/Frontend-React%2019%20%2B%20TypeScript%20%2B%20Tailwind%20v4-2563eb)
![Hit Precision](https://img.shields.io/badge/Hit--Only%20Precision-100.00%25%20Blind%20Verified-15803d)

</div>

> **Proprietary & Confidential Notice**  
> This repository is **closed-source proprietary software** (All Rights Reserved). Access is restricted solely to authorized engineering and research personnel under confidentiality obligations. Unauthorized copying, redistribution, modification, public hosting, or commercial usage is strictly prohibited. See [LICENSE](./LICENSE) for full terms.

---

## Table of Contents

- [1. Overview](#1-overview)
- [2. Production Architecture & Pipeline](#2-production-architecture--pipeline)
- [3. Repository Layout](#3-repository-layout)
- [4. Verified Benchmarks (Phase 5 Chinese & LODO)](#4-verified-benchmarks-phase-5-chinese--lodo)
- [5. Quick Start & Configuration](#5-quick-start--configuration)
- [6. OpenAI-Compatible API, Control Plane & Prometheus Metrics](#6-openai-compatible-api-control-plane--prometheus-metrics)
- [7. Engineering Standards & Quality Gates](#7-engineering-standards--quality-gates)

---

## 1. Overview

Conventional semantic caches built on flat vector cosine similarity break down in enterprise production workloads:
1. **High-Lexical-Overlap False Positives**: Cosine similarity (`>= 0.95`) fails on polarity flips, numeric boundary shifts, and syntactic role swaps—yielding **32.93%–98.39%** false-hit rates on Chinese `PAWS-X` and `GSM8K_zh`.
2. **Zero Partial Reuse for Compound Prompts**: Multi-question or coreference-linked queries cannot reuse already-cached sub-answers cleanly.
3. **Denominator Dilution & Dead-Recall Traps**: Averaging miss passthroughs into blended quality masks cache precision decay, whereas uniform global tightening stalls unseen domains.
4. **Protocol Contract & Streaming Hazards**: Missing isolation for `response_format` / `tools`, caching high-temperature outputs, storing truncated/refusal answers in L2, or killing coalesced followers when an SSE leader disconnects causes production incidents.

**ED-KVM** solves these as a vendor-agnostic Rust + Axum middleware combining **FP16 Ring-LSH + HNSW**, **Causal Semantic DAG partial-hit fusion**, **Bilingual Symbolic/Clifford hard vetoes + Grey-Zone INT8 Cross-Encoder + Per-Namespace Conditional-on-Hit CRC**, and **Detached `SemanticSingleflight` + `WriteAdmissionGuard`**.

---

## 2. Production Architecture & Pipeline

- **Stage 0 — P0 Protocol Contracts & Safety Gates (`guard.rs`, `epistemic.rs`)**: Bidirectional PII redaction/blocking, volatile intent bypass, automatic bypass for `temperature > 0.7` / `n > 1` / multimodal content, and canonical SHA-256 scope partitioning for `response_format` and `tools`/`tool_choice`.
- **Stage 1 — Causal Semantic DAG & Hybrid Retrieval (`dag.rs`, `fusion.rs`, `storage.rs`)**: Decomposes compound prompts along `Independent`, `CorefPremise`, and `Synthesis` edges with topological wavefront retrieval and read-only evidence anchor injection; queries L1/L2 caches via `bge-m3` Dense+Sparse or hybrid FHRR+Dense embeddings on FP16 HNSW + W-TinyLFU.
- **Stage 2 — Bilingual Hard Logical Vetoes (`zh_nlp.rs`, `guard.rs`)**: Uses a global `OnceLock<Jieba>` tokenizer alongside code-identifier preservation (`RwLock`, `Arc<Mutex<T>>`), Chinese/Arabic quantity normalization, double-negation resolution, exclusion clause checks, and nonlinear `I_swap` interaction. Only `NumericMismatch` and `PolarityFlip` hard-block; legitimate paraphrases flow into continuous risk scoring.
- **Stage 3 — Cost-Aware VoI Gate & Grey-Zone INT8 Reranker (`roi_gate.rs`, `reranker.rs`)**: Evaluates economic ROI before triggering bidirectional `bge-reranker-v2-m3` (INT8) with `dev`-fitted Platt calibration and strict Fail-Open timeout fallback.
- **Stage 4 — Conditional-on-Hit CRC & Counterfactual Auditing (`core/crc.rs`)**: Independently governs `(lambda_ce, lambda_fast)` per namespace with Hit-Only Ville E-Process drift detection and zero-extra-LLM-call counterfactual near-miss auditing + L2-regularized per-namespace Platt shift `(a_ns, b_ns)`.
- **Stage 5 — Detached `SemanticSingleflight`, `WriteAdmissionGuard` & Cluster Sync (`singleflight.rs`, `shared_cache.rs`, `storage.rs`)**: Keeps upstream leaders alive when a caller drops mid-stream and replays buffered chunks losslessly to mid-flight followers; blocks empty, non-`stop`, tool-call, refusal, invalid JSON, and PII responses from L2 writeback; syncs epochs across nodes via Redis Streams + PostgreSQL pgvector.

---

## 3. Repository Layout

```text
.
├── .github/                  # Closed-source governance (CI, CODEOWNERS, Security policies)
├── backend/                  # Standalone Rust engine & OpenAI-compatible HTTP/SSE server
│   ├── Cargo.toml            # publish = false, license-file = "../LICENSE"
│   ├── src/
│   │   ├── domain/           # Domain models, BypassReason, EdkvmConfig, Errors
│   │   ├── ports/            # Hexagonal ports (Oracle / Decoder / Checkpoint)
│   │   ├── core/             # crc, dense_embedder, fhrr, sheaf, torus_index, ttt_memory, wtinylfu
│   │   ├── pipeline/         # dag, fusion, guard, zh_nlp, epistemic, reranker, roi_gate, singleflight, shared_cache, etc.
│   │   ├── adapters/         # OpenAI/Gemini/Anthropic Oracles, Embedder, Storage (FP16 HNSW/PG), Checkpoint
│   │   ├── benchmarks/       # Built-in adversarial, F1 precision, concurrency, and V2/V4/V6 benchmark suites
│   │   └── api/              # Axum HTTP+SSE router, DTOs, AppState, and Prometheus metrics
│   └── tests/                # integration_tests (17) + production_gateway_test (4) + redis_streams_sync_test (2)
├── benchmarks/               # Public dataset runners (run_zh_lodo_eval.py, run_pareto_eval.py) & local model servers
├── frontend/                 # API-driven React 19 + TypeScript workspace
├── server.ts                 # Port 3000 supervisor & streaming proxy -> Rust backend
├── LICENSE                   # Proprietary / All Rights Reserved
├── README.md                 # Chinese documentation
├── README.en.md              # English documentation
├── .env.example              # Environment template (no secrets)
└── package.json              # private: true, license: "UNLICENSED"
```

---

## 4. Verified Benchmarks (Phase 5 Chinese & LODO)

Measured end-to-end against real `BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3 (INT8)` + compiled `edkvm-server` on leak-audited Chinese splits (`dev ∩ blind_test = ∅`, `AFQMC ∉ dev`; see [`benchmarks/reports/zh_lodo_report.md`](./benchmarks/reports/zh_lodo_report.md)):

| System | Hit Rate | Hit-Only Precision | Blended Quality | Valid Recall | PAWS-X FP | GSM8K_zh FP | All P50 / P95 | CE-Only P50 / P95 / P99 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline 1: Exact Hash | 4.60% | 100.00% | 100.00% | - | 0.00% | 0.00% | < 1 ms | N/A |
| Baseline 2: Pure bge-m3 Cosine (`tau=0.85`) | 39.88% | 37.11% | 74.92% | - | 95.12% | 100.00% | - | N/A |
| Baseline 2: Pure bge-m3 Cosine (`tau=0.90`) | 30.02% | 44.57% | 83.36% | - | 79.27% | 100.00% | - | N/A |
| Baseline 2: Pure bge-m3 Cosine (`tau=0.95`) | 18.48% | 54.75% | 91.64% | - | 32.93% | 98.39% | - | N/A |
| Baseline 3: Rust ED-KVM (No CE) | 6.52% | 96.15% | 99.75% | 10.67% | 2.44% | 0.00% | 4.61 / 8.62 ms | N/A |
| **Baseline 4: Full Phase 5 ED-KVM** | **5.27%** | **100.00%** (L2 100%) | **100.00%** | **5.93%** | **0.00%** | **0.00%** | **3.60 / 8.79 ms** | **66.28 / 154.03 / 206.87 ms** |

- **LODO `AFQMC` & Known Boundary**: Stage A zero-shot achieves **100.00%** precision (`0 TP / 0 FP`). Stage B logs `55` zero-extra-cost counterfactual near-miss audits and updates per-namespace Platt shift (`a_ns = 0.8500, b_ns = -0.4163`) with zero contamination of `general_zh` (`lambda_ce = 0.0503`). Because off-the-shelf `bge-reranker-v2-m3` mixes 5 hard negatives into the top 8 Wave 2 `AFQMC` candidates, Selective CRC strictly refuses unsafe expansion (`0 TP / 0 FP`); **11/12** Go/No-Go red lines pass, with `AFQMC` recall recovery requiring domain fine-tuning of the Cross-Encoder to preserve the $\ge 95\%$ precision SLA.
- **Rust Test Suite**: **78/78 passing** (`55` unit + `17` integration + `4` `production_gateway_test` + `2` `redis_streams_sync_test`).

---

## 5. Quick Start & Configuration

```bash
cp .env.example .env
npm install
npm run backend:build
npm run dev
```

Visit `http://localhost:3000`. Key configuration variables are documented in [`.env.example`](./.env.example), including `OPENAI_*`, `EMBEDDING_*`, `RERANKER_*`, `EDKVM_INPUT_PRICE_PER_1M` / `EDKVM_OUTPUT_PRICE_PER_1M` / `EDKVM_RERANK_COST_PER_1M`, `EDKVM_ENABLE_L2_SHARING`, `DATABASE_URL`, `REDIS_URL`, `EDKVM_API_KEYS`, `EDKVM_MAX_CACHE_TEMPERATURE`, `EDKVM_CACHE_TOOL_CALLS`, `EDKVM_NEAR_MISS_AUDIT_DELTA`, and `EDKVM_REFUSAL_TEMPLATES`.

---

## 6. OpenAI-Compatible API, Control Plane & Prometheus Metrics

Point any OpenAI SDK client to `http://localhost:3000/v1` (`/v1/chat/completions`, `/v1/models`, `/healthz`, `/metrics`, `/v1/admin/stats`, `/v1/admin/invalidate`, `/v1/admin/shadow-audit`, `/v1/admin/eval-oracle`, and `/v1/edkvm/*`).

Prometheus metrics at `GET /metrics` export `edkvm_requests_total`, `edkvm_cache_hits_total`, `edkvm_hard_veto_total`, `edkvm_crc_rejections_total`, `edkvm_bypass_reason_total`, `edkvm_l2_write_rejected_total`, `edkvm_rerank_duration_seconds_bucket`, `edkvm_near_miss_audits_total`, `edkvm_ocrc_lambda_expansions_total`, `edkvm_hit_only_precision`, `edkvm_namespace_*`, `edkvm_knowledge_epoch`, and `edkvm_fail_open_fallbacks_total`.

---

## 7. Engineering Standards & Quality Gates

```bash
cargo fmt --check --manifest-path backend/Cargo.toml
npm run backend:clippy
npm test
npm run lint
npm run build
```
