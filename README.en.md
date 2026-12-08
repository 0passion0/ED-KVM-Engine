<div align="center">

# ED-KVM Manifold Engine (Enterprise Semantic KV Cache Gateway)

**Zero-Lexicon Pure Math & Neural Kernel · Enforcing $\ge 95\%$ Hit-Only Precision**

[**简体中文**](./README.md) · [**English**](./README.en.md)

![License](https://img.shields.io/badge/License-Proprietary%20%2F%20Closed%20Source-b91c1c)
![Rust Core](https://img.shields.io/badge/Core-Rust%20%2B%20Axum%20%2B%20Tokio-0f766e)
![Zero Lexicon](https://img.shields.io/badge/Architecture-Zero--Lexicon%20Purified-7c3aed)
![Frontend](https://img.shields.io/badge/Frontend-React%2019%20%2B%20TypeScript%20%2B%20Tailwind%20v4-2563eb)
![Hit Precision](https://img.shields.io/badge/Hit--Only%20Precision-97.58%25%20EN%20%7C%20100.00%25%20ZH-15803d)

</div>

> **Proprietary & Confidential Notice**  
> This repository is **closed-source proprietary software** (All Rights Reserved). Access is restricted solely to authorized engineering and research personnel under confidentiality obligations. Unauthorized copying, redistribution, modification, public hosting, or commercial usage is strictly prohibited. See [LICENSE](./LICENSE) for full terms.

---

## Table of Contents

- [1. Overview](#1-overview)
- [2. Zero-Lexicon Architecture & Phase 6.5 Pipeline](#2-zero-lexicon-architecture--phase-65-pipeline)
- [3. Repository Layout](#3-repository-layout)
- [4. Verified Benchmarks (Phase 6.5 Ablation, EN/ZH Blind & Deep Agent E2E)](#4-verified-benchmarks-phase-65-ablation-enzh-blind--deep-agent-e2e)
- [5. Quick Start & Configuration](#5-quick-start--configuration)
- [6. OpenAI-Compatible API, Control Plane & Prometheus Metrics](#6-openai-compatible-api-control-plane--prometheus-metrics)
- [7. Engineering Standards & Quality Gates](#7-engineering-standards--quality-gates)

---

## 1. Overview

Conventional semantic caches built on flat vector cosine similarity break down in enterprise production workloads:
1. **High-Lexical-Overlap False Positives**: Cosine similarity (`>= 0.95`) fails on numeric boundary shifts (`137` vs `1`, `> 1000` vs `< 1000`), syntactic role swaps (`PAWS` / `PAWS-X`), and late constraint flips in long prompts—yielding **32.93%–98.39%** false-hit rates on Chinese `PAWS-X` and `GSM8K_zh`.
2. **Zero Partial Reuse for Compound Prompts**: Multi-question or coreference-linked queries cannot reuse already-cached sub-answers cleanly.
3. **Hardcoded Wordlist Brittleness & Denominator Dilution**: Maintaining natural-language synonym/antonym/stopword lists in code breaks cross-lingual generalization, while averaging miss passthroughs into blended accuracy masks cache precision decay.
4. **CPU INT8 Stage-2 Tail Latency & Protocol Hazards**: Running unpruned dual-model bidirectional rerankers on multi-candidate long pairs inflates CPU INT8 P95 latency to `633–777 ms`, while missing `response_format` / `tools` isolation or SSE keepalive causes cross-contract leaks.

**ED-KVM** solves these as a vendor-agnostic Rust + Axum middleware purified through **Phase 6 (Zero-Lexicon Pure Math & Neural Core)** and **Phase 6.5 (Stage-2 CPU Latency Slimming & Single-Model Ablation)**—eliminating 100% of natural-language wordlists and cutting CPU INT8 Stage-2 P95 latency by **5.1x–5.5x** while enforcing $\ge 95\%$ Hit-Only Precision.

---

## 2. Zero-Lexicon Architecture & Phase 6.5 Pipeline

- **Stage 0 — P0 Protocol Contracts & Zero-Lexicon Safety Gates (`guard.rs`, `subword_math.rs`, `latent_probes.rs`)**: Language-agnostic Luhn credit-card check, Shannon character entropy ($H(s) > 4.5$ bits/char), and Email/IP/JWT/PEM protocol regexes; 12 KB binary floating-point Latent Linear Probes (`models/latent_probes.bin`) for volatile intent bypass, PII gating, and refusal writeback rejection; SHA-256 scope isolation for `response_format`, `tools`/`tool_choice`, `temperature > 0.7`, `n > 1`, and multimodal requests.
- **Stage 1 — Causal Semantic DAG & Hybrid Retrieval (`dag.rs`, `fusion.rs`, `storage.rs`)**: Structural punctuation/numbered decomposition along `Independent`, `CorefPremise`, and `Synthesis` edges with wavefront partial-hit fusion; `bge-m3` Dense+Sparse + FHRR+Clifford hybrid retrieval on FP16 Ring-LSH + HNSW + W-TinyLFU.
- **Stage 2 — Pure Math Hard Vetoes & Continuous Risk Vector (`subword_math.rs`, `guard.rs`)**: Pure Unicode `\p{Nd}` numeric and mathematical operator (`<, <=, >, >=, !=, =`) mismatch veto plus continuous weighted Kendall Tau order inversion and sparse salience divergence.
- **Stage 3 — Forward NLI Early-Exit Cascade, Top-1 Priority & Tight Diff-Window (`reranker.rs`, `shared_cache.rs`)**:
  - **Single-Model `nli_only` (DEV-Selected Plan B)**: Replaces dual-model (`mDeBERTa` + 568M `bge-reranker-v2-m3`) with 278M INT8 `mDeBERTa-v3-base-xnli`, cutting `:18091` RSS by **64.5%** (`2,740 MB -> 971.5 MB`).
  - **Forward Early-Exit Cascade**: Runs `mDeBERTa(q_new -> q_cached)` first; immediately rejects when `P_contra_fwd > 0.35` or `P_entail_fwd < 0.40`, skipping reverse NLI (`36.49%` early-exit rate on ZH blind, `45.5%–51.5%` on AFQMC).
  - **Top-1 Priority + Cross-Namespace Dedup**: Ranks by Dense+Sparse, scores Top-1 first (marginally scoring Top-2 only if Top-1 misses and margin `< 0.04`), and deduplicates mirrored L1/L2 candidates (`1.00 pair/call`).
  - **Tight Diff-Window + ORT Tuning**: Compact Diff-Window (`head=20, ctx=36, max_diff=96, tail=16`), `max_length = 160`, `padding: false` for single pairs, and ORT CPU thread/semaphore tuning.
- **Stage 4 — Conditional-on-Hit CRC & Counterfactual Auditing (`core/crc.rs`)**: Independently governs `(lambda_ce, lambda_fast)` per namespace with Hit-Only Ville E-Process drift detection and zero-extra-LLM-call counterfactual near-miss auditing.
- **Stage 5 — Detached `SemanticSingleflight`, `WriteAdmissionGuard` & Cluster Sync (`singleflight.rs`, `shared_cache.rs`, `storage.rs`)**: Lossless leader keepalive for SSE followers, L2 writeback pollution filtering, and Redis Streams + PostgreSQL pgvector epoch sync.

---

## 3. Repository Layout

```text
.
├── .github/                  # Closed-source governance (CI, CODEOWNERS, Security policies)
├── backend/                  # Standalone Rust engine & OpenAI-compatible HTTP/SSE server
│   ├── Cargo.toml            # publish = false, license-file = "../LICENSE" (jieba-rs removed)
│   ├── src/
│   │   ├── domain/           # Domain models, BypassReason, EdkvmConfig, Errors
│   │   ├── ports/            # Hexagonal ports (Oracle / Decoder / Checkpoint)
│   │   ├── core/             # crc, dense_embedder, fhrr, sheaf, torus_index, ttt_memory, wtinylfu
│   │   ├── pipeline/         # subword_math, latent_probes, guard, dag, fusion, epistemic, reranker,
│   │   │                     # roi_gate, singleflight, shared_cache, resilience, neuro_symbolic, engine
│   │   ├── adapters/         # OpenAI/Gemini/Anthropic Oracles, Embedder, Storage (FP16 HNSW/PG), Checkpoint
│   │   ├── benchmarks/       # Built-in adversarial, F1 precision, concurrency, and V2/V4/V6 suites
│   │   └── api/              # Axum HTTP+SSE router, DTOs, AppState, and Prometheus metrics
│   └── tests/                # integration_tests (10) + production_gateway_test (4) + redis_streams_sync_test (2)
├── benchmarks/               # Public dataset runners (pareto, zh_lodo, phase65_ablation, test_agent_deep)
├── models/                   # 12 KB binary floating-point Latent Probes (`latent_probes.bin` + metadata)
├── scripts/                  # Zero-lexicon static audit (`audit_zero_lexicon.py`) & probe trainer
├── frontend/                 # API-driven React 19 + TypeScript workspace
├── server.ts                 # Port 3000 supervisor & streaming proxy -> Rust backend
├── LICENSE                   # Proprietary / All Rights Reserved
├── README.md                 # Chinese documentation
├── README.en.md              # English documentation
└── .env.example              # Environment template (no secrets)
```

---

## 4. Verified Benchmarks (Phase 6.5 Ablation, EN/ZH Blind & Deep Agent E2E)

Measured end-to-end on CPU INT8 (`Xenova/bge-m3` q8 + `mDeBERTa-v3-base-xnli-multilingual-nli-2mil7-ONNX` + compiled `edkvm-server`; see [`benchmarks/reports/pareto_report.md`](./benchmarks/reports/pareto_report.md) & [`benchmarks/reports/zh_lodo_report.md`](./benchmarks/reports/zh_lodo_report.md)):

### DEV-Only Stage-2 Single-Model Ablation (`AFQMC ∉ dev`)

| DEV Configuration | `:18091` RSS | EN DEV HitPrec | EN DEV Recall (PAWS) | EN DEV Stage-2 P95 | ZH DEV HitPrec | ZH DEV Stage-2 P95 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plan A: `cascade_dual` (`mDeBERTa` + `bge-reranker-v2-m3`) | 2,093.3 MB | 100.00% | 64.00% (11.1%) | 191.1 ms | 100.00% | 280.2 ms |
| **Plan B: `nli_only` (`mDeBERTa` Early-Exit, Locked)** | **985.1 MB** | **100.00%** | **68.00% (33.3%)** | **114.3 ms (-40.2%)** | **100.00%** | **151.3 ms (-46.0%)** |

### Untouched Blind Test & Deep Agent Comparison (Phase 6 vs. Phase 6.5)

| Benchmark Suite & Metric | Phase 6 (Dual-Model) | Phase 6.5 (Plan B Locked) | Improvement |
|---|---:|---:|---|
| **EN Blind (`745 reqs`) Hit-Only Precision (All / L2)** | 96.75% | **97.58% (121/124) / 96.43% (54/56)** | **+0.83 pp** |
| **EN Blind PAWS FP / GSM8K FP / PAWS Recall** | < 2% / 0.00% / 34.5% | **1.96% / 0.00% / 44.8%** | **+10.3 pp Recall** |
| **EN Blind Stage-2 P50 / P95 / P99 (CPU INT8)** | 433.17 / 777.10 / 828.52 ms | **84.61 / 142.05 / 153.20 ms** | **5.47x faster P95** (`0` timeouts) |
| **EN Blind Fast-Path P95 / All-Flow P95 / Zipf α=1.0 HitPrec** | — | **8.16 ms / 85.76 ms / 99.84%** | Out Savings **21.96%** (**68.79%** Zipf) |
| **ZH LODO Blind (`1,196 reqs`) Hit-Only Precision (All / L2)** | 98.44% | **100.00% / 100.00%** | **+1.56 pp** |
| **ZH LODO Blind PAWS-X FP / GSM8K_zh FP** | 1.22% / 0.00% | **0.00% / 0.00%** | Zero false positives |
| **ZH LODO Blind Stage-2 P50 / P95 / P99 (CPU INT8)** | 284.75 / 633.47 / 1394.00 ms | **62.39 / 124.51 / 169.27 ms** | **5.09x faster P95 / 8.24x P99** |
| **ZH LODO Fast-Path P95 / All-Flow P95 / Early-Exit Rate** | 17.23 / 306.98 ms / 0% | **11.00 / 34.58 ms / 36.49%** | **8.88x faster All-Flow P95** (`0` timeouts) |
| **`test_agent_deep.py` E2E & Zero-Lexicon Audit** | 7/7 & 0 violations | **7/7 PASS & 0 violations** | `2A vs 2B` (1,952 chars) vetoed; `120x` fast-path |

- **Rust Test Suite**: **66/66 passing** (`50` unit + `10` integration + `4` `production_gateway_test` + `2` `redis_streams_sync_test`).

---

## 5. Quick Start & Configuration

```bash
cp .env.example .env
npm install
npm run backend:build
npm run dev
```

Visit `http://localhost:3000`. Key configuration variables in [`.env.example`](./.env.example) include `OPENAI_*`, `EMBEDDING_*`, `RERANKER_*`, `EDKVM_RERANKER_MAX_LENGTH` (`160`), `EDKVM_STAGE2_EARLY_EXIT_CONTRA` (`0.35`), `EDKVM_STAGE2_EARLY_EXIT_ENTAIL` (`0.40`), `EDKVM_STAGE2_TOP2_MARGIN` (`0.04`), `EDKVM_LATENT_PROBES_PATH` (`./models/latent_probes.bin`), `EDKVM_INPUT_PRICE_PER_1M` / `EDKVM_OUTPUT_PRICE_PER_1M`, `EDKVM_ENABLE_L2_SHARING`, `DATABASE_URL`, `REDIS_URL`, `EDKVM_API_KEYS`, `EDKVM_MAX_CACHE_TEMPERATURE`, and `EDKVM_CACHE_TOOL_CALLS`.

---

## 6. OpenAI-Compatible API, Control Plane & Prometheus Metrics

Point any OpenAI SDK client to `http://localhost:3000/v1` (`/v1/chat/completions`, `/v1/models`, `/healthz`, `/metrics`, `/v1/admin/stats`, `/v1/admin/invalidate`, `/v1/admin/shadow-audit`, `/v1/admin/eval-oracle`, and `/v1/edkvm/*`).

Prometheus metrics at `GET /metrics` export `edkvm_requests_total`, `edkvm_cache_hits_total`, `edkvm_hard_veto_total`, `edkvm_crc_rejections_total`, `edkvm_bypass_reason_total`, `edkvm_l2_write_rejected_total`, `edkvm_rerank_duration_seconds_bucket`, `edkvm_stage2_early_exit_total`, `edkvm_stage2_reverse_pass_total`, `edkvm_near_miss_audits_total`, `edkvm_ocrc_lambda_expansions_total`, `edkvm_hit_only_precision`, `edkvm_namespace_*`, `edkvm_knowledge_epoch`, and `edkvm_fail_open_fallbacks_total`.

---

## 7. Engineering Standards & Quality Gates

```bash
python3 scripts/audit_zero_lexicon.py
cargo fmt --check --manifest-path backend/Cargo.toml
npm run backend:clippy
npm test
npm run lint
npm run build
```
