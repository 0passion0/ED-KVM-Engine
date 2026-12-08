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
- [2. Overall System Architecture & Pipeline](#2-overall-system-architecture--pipeline)
- [3. Theoretical Foundations & Cited Literature](#3-theoretical-foundations--cited-literature)
- [4. Repository Layout](#4-repository-layout)
- [5. Verified Benchmarks (Phase 6.5 Ablation, EN/ZH Blind & Deep Agent E2E)](#5-verified-benchmarks-phase-65-ablation-enzh-blind--deep-agent-e2e)
- [6. Quick Start & Configuration](#6-quick-start--configuration)
- [7. OpenAI-Compatible API, Control Plane & Prometheus Metrics](#7-openai-compatible-api-control-plane--prometheus-metrics)
- [8. Engineering Standards & Quality Gates](#8-engineering-standards--quality-gates)

---

## 1. Overview

Conventional semantic caches built on flat vector cosine similarity break down in enterprise production workloads:
1. **High-Lexical-Overlap False Positives**: Cosine similarity (`>= 0.95`) fails on numeric boundary shifts (`137` vs `1`, `> 1000` vs `< 1000`), syntactic role swaps (`PAWS` / `PAWS-X`), and late constraint flips in long prompts—yielding **32.93%–98.39%** false-hit rates on Chinese `PAWS-X` and `GSM8K_zh`.
2. **Zero Partial Reuse for Compound Prompts**: Multi-question or coreference-linked queries cannot reuse already-cached sub-answers cleanly.
3. **Hardcoded Wordlist Brittleness & Denominator Dilution**: Maintaining natural-language synonym/antonym/stopword lists in code breaks cross-lingual generalization, while averaging miss passthroughs into blended accuracy masks cache precision decay.
4. **CPU INT8 Stage-2 Tail Latency & Protocol Hazards**: Running unpruned dual-model bidirectional rerankers on multi-candidate long pairs inflates CPU INT8 P95 latency to `633–777 ms`, while missing `response_format` / `tools` isolation or SSE keepalive causes cross-contract leaks.

**ED-KVM** solves these as a vendor-agnostic Rust + Axum middleware purified through **Phase 6 (Zero-Lexicon Pure Math & Neural Core)** and **Phase 6.5 (Stage-2 CPU Latency Slimming & Single-Model Ablation)**—eliminating 100% of natural-language wordlists and cutting CPU INT8 Stage-2 P95 latency by **5.1x–5.5x** while enforcing $\ge 95\%$ Hit-Only Precision.

---

## 2. Overall System Architecture & Pipeline

```text
+======================================================================================+
|                        Clients / OpenAI SDK / React 19 Console                       |
+==========================================+===========================================+
                                           | HTTP / SSE (:3000)
                                           v
+======================================================================================+
|                    Port 3000 Thin Gateway Supervisor (server.ts)                     |
|         Transparent /v1/*, /metrics, /healthz proxy -> Rust (:8080 / :18080)         |
+==========================================+===========================================+
                                           |
                                           v
+======================================================================================+
|                    Rust ED-KVM Engine (backend/ Axum + Tokio Core)                   |
|                                                                                      |
|  [Stage 0] P0 Protocol Contracts & Zero-Lexicon Safety (guard.rs / latent_probes.rs) |
|    ├─ Scope Isolation: SHA-256(tenant, user, sys, response_format, tools, choice)    |
|    ├─ Auto Bypass: temperature > 0.7 / n > 1 / multimodal / tool calling             |
|    ├─ Math/Protocol Security: Luhn mod-10 + Shannon Entropy H(s)>4.5 + Regex syntax  |
|    └─ 12KB Binary Latent Probes: w_volatile / w_pii / w_refusal (<0.01ms dot-prod)   |
|                                          |                                           |
|                                          v                                           |
|  [Stage 1] Causal Semantic DAG & Manifold Retrieval (dag.rs / torus_index.rs / fhrr) |
|    ├─ Punctuation/Numbering Split + Geometric Coref -> Independent / Coref / Synth   |
|    ├─ Bochner RFF + JL Projection + FHRR Torus T^D + Clifford 16D Bivector Binding   |
|    └─ Circular Torus LSH + FP16 HNSW + W-TinyLFU (4-bit CMS) + Exp Half-Life Decay   |
|                                          |                                           |
|                                          v                                           |
|  [Stage 2] Pure-Math Hard Vetoes & Continuous Risk Vector (subword_math.rs / guard)  |
|    ├─ Zero-Tolerance Hard Veto: Unicode \p{Nd} numbers & math operators (<,<=,>,>=)  |
|    └─ Sparse Salience Diff (D_salient, rho_max) + Weighted Kendall-Tau Inversion     |
|                                          |                                           |
|            +-----------------------------+-----------------------------+             |
|            | Fast-Path (!needs_ce & cos>=grey_high & risk<=lam_fast) |             |
|            v                                                           v             |
|   [Hit LOCAL_DIRECT]                                [Stage 3] VoI + NLI Early-Exit   |
|                                                         ├─ Cost-Aware VoI Econ Gate  |
|                                                         ├─ Top-1 Priority + L1/L2 Dedup
|                                                         ├─ Tight Diff-Window (160)   |
|                                                         └─ Single-Model mDeBERTa Fwd |
|                                                                |                     |
|                                                                v                     |
|  [Stage 4] Per-Namespace Conditional-on-Hit CRC & Self-Healing (core/crc.rs)         |
|    ├─ Independent (lambda_ce, lambda_fast) + Hit-Only Ville Betting E-Process      |
|    ├─ Zero-Cost Counterfactual Near-Miss Audit + Platt Shift + Circuit Fail-Open     |
|    └─ Cellular Sheaf Cohomology Obstruction + TTT/HOPE/OGP Fast-Weight Patch (Path B)|
|                                          |                                           |
|                                          v                                           |
|  [Stage 5] Detached Singleflight + WriteAdmissionGuard + Cluster Sync                |
|    ├─ Leader Keepalive + SseStreamAccumulator + Lossless Follower Replay             |
|    └─ Blocks non-stop / invalid JSON / PII / w_refusal pollution from L2 writeback   |
+======+======================+==============================+=========================+
       |                      |                              |
       v                      v                              v
+---------------+   +--------------------+   +-----------------------------------------+
| Local ONNX    |   | Storage & Sync     |   | Upstream Oracle Adapters                |
| :18090 bge-m3 |   | FP16 HNSW / WAL    |   | OpenAI / Gemini / Anthropic /           |
| :18091 mDeBERTa   | PostgreSQL pgvector|   | Local Ollama / vLLM Decoder             |
| (nli_only CPU)|   | Redis Streams Sync |   |                                         |
+---------------+   +--------------------+   +-----------------------------------------+
```

---

## 3. Theoretical Foundations & Cited Literature

Every stage of ED-KVM is grounded in formal mathematical and systems-engineering primitives rather than heuristic phrase lists:

### 3.1 Hyperdimensional Algebra, Manifold Geometry & Sublinear Retrieval
| Theory / Algorithm | Mathematical Formulation & System Role | References | Source Module |
| :--- | :--- | :--- | :--- |
| **FHRR Complex Unit-Torus Algebra** | Phase vectors $z_j = e^{i\theta_j}, \theta_j \in [-\pi,\pi)$ on $T^D$ supporting isometric binding $(\theta_a+\theta_b)\bmod 2\pi$, noiseless unbinding, orthogonal polarity operators, and similarity $\frac{1}{D}\sum_j \cos(\theta_{1,j}-\theta_{2,j})$ | Plate (2003); Frady et al. (2021) | `core/fhrr.rs` |
| **Fractional Power Encoding (FPE)** | Continuous scalar encoding $z^x = e^{ix\theta_0}$ on $T^D$ preserving fine-grained sensitivity to numeric boundary shifts | Komer et al. (2019) | `core/fhrr.rs` |
| **Clifford Algebra Bivector Binding** | Antisymmetric wedge product $u \wedge v = -v \wedge u \in \bigwedge^2 \mathbb{R}^{16}$ (120 components) capturing directional subject–object role order | Hestenes (1984); Dorst et al. | `core/fhrr.rs` |
| **Bochner RFF & Johnson–Lindenstrauss Lemma** | Bochner Random Fourier Features lifting $S^{d-1} \to T^D$ to approximate RBF kernels; JL random projection preserving cosine geometry across external dimensions (384–1536d) | Bochner (1933); Rahimi & Recht (2007); Johnson & Lindenstrauss (1984) | `core/dense_embedder.rs`, `pipeline/neuro_symbolic.rs` |
| **Circular Torus LSH + FP16 HNSW** | Algebraic $(\cos\theta, \sin\theta) \in S^{2D-1}$ embedding with SimHash tables and FP16-quantized HNSW graph for $O(\log N)$ retrieval | Charikar (2002); Malkov & Yashunin (2018) | `core/torus_index.rs`, `adapters/storage.rs` |

### 3.2 Topology, Causal DAGs & Dual-Timescale Neural Memory
| Theory / Algorithm | Mathematical Formulation & System Role | References | Source Module |
| :--- | :--- | :--- | :--- |
| **Cellular Sheaf Cohomology & Hodge Diffusion** | Vertex/edge stalks $\mathcal{F}(u), \mathcal{F}(e)$, restriction maps $F_{u\le e}$, coboundary $(\delta s)_e$, obstruction energy $E_{\mathcal{F}}(s) = s^T L_{\mathcal{F}} s$, and pinned heat diffusion | Hansen & Ghrist (2019) | `core/sheaf.rs` |
| **Causal Semantic DAG & Wavefront Fusion** | Structural splitting + geometric coreference shifts wiring `Independent`, `CorefPremise`, and `Synthesis` edges for topological partial-hit assembly (Path B) | Pearl (2009) *Causality* | `pipeline/dag.rs`, `pipeline/fusion.rs` |
| **TTT Fast-Weight Memory, HOPE & OGP** | Surprise-driven two-head MLP with MIRAS Huber loss, HOPE slow-weight anchors, Modified Gram–Schmidt Orthogonal Gradient Projection $G_\perp = G(I - U^TU)$, and per-tenant LoRA | Sun et al. (2024); Farajtabar et al. (2020); Hu et al. (2021) | `core/ttt_memory.rs` |
| **Hebbian Co-occurrence Alignment** | Online co-occurrence plasticity aligning unseen domain jargon without static synonym tables | Hebb (1949) | `core/dense_embedder.rs` |

### 3.3 Distribution-Free Risk Control & Decision Economics
| Theory / Algorithm | Mathematical Formulation & System Role | References | Source Module |
| :--- | :--- | :--- | :--- |
| **Conditional-on-Hit Conformal Risk Control (CRC / OCRC)** | Finite-sample conformal upper bounds and online subgradient tracking conditioned strictly on **cache hits** to eliminate miss-passthrough denominator dilution | Angelopoulos et al. (2022/2024); Gibbs & Candès (2021) | `core/crc.rs` |
| **Anytime-Valid Ville Betting E-Process** | Wealth martingale $E_t = \prod(1 + \gamma(L_t - \alpha))$ triggering distribution-shift alarms under Ville's inequality $\mathbb{P}(\exists t: E_t \ge 1/\delta) \le \delta$ | Ville (1939); Ramdas et al. (2023) | `core/crc.rs` |
| **Value of Information (VoI) Dynamic Gate** | Enforces $P_{\text{hit}}(s_{\cos})(C_{\text{in}}L_{\text{in}} + C_{\text{out}}L_{\text{out}}) > \eta C_{\text{rerank}}$ before invoking Stage-2 inference | Howard (1966) | `pipeline/roi_gate.rs` |
| **Platt Scaling & Counterfactual Near-Miss Auditing** | L2-regularized sigmoid calibration paired with zero-extra-cost oracle feedback on near-miss candidates and UCB-bounded threshold recovery | Platt (1999); Auer et al. (2002) | `core/crc.rs`, `local_onnx_reranker_server.mjs` |

### 3.4 Zero-Lexicon Guards, Bidirectional NLI & Cache Systems
| Theory / Algorithm | Mathematical Formulation & System Role | References | Source Module |
| :--- | :--- | :--- | :--- |
| **Weighted Kendall-Tau Order Inversion** | Measures rank/position inversions across shared `bge-m3` salient subwords ($\mathcal{I}_{\text{order}}$) to catch syntactic swaps without wordlists | Kendall (1938); Shieh (1998) | `pipeline/subword_math.rs` |
| **Bidirectional NLI Equivalence & Early-Exit** | Logical equivalence $\min(P_{\text{entail}}(A\Rightarrow B), P_{\text{entail}}(B\Rightarrow A))$ with forward contradiction/low-entailment short-circuiting | Dagan et al. (2006); Conneau et al. (2018) | `pipeline/reranker.rs`, `local_onnx_reranker_server.mjs` |
| **Latent Linear Probing** | Three L2-regularized logistic hyperplanes (`w_volatile`, `w_pii`, `w_refusal`) in 1024-d `bge-m3` space scored via $\sigma(w\cdot e + b)$ | Alain & Bengio (2016) | `pipeline/latent_probes.rs`, `scripts/train_latent_probes.py` |
| **Shannon Entropy, Luhn Mod-10 & Exponential Decay** | $H(s) > 4.5$ bits/char secret detection, Luhn checksum validation, and drift-adaptive half-life decay $2^{-\Delta t/\tau_{1/2}}$ | Shannon (1948); Luhn (1960) | `pipeline/subword_math.rs`, `pipeline/epistemic.rs` |
| **W-TinyLFU, Count-Min Sketch & Detached Singleflight** | 4-bit periodic-halving Count-Min Sketch admission + Segmented LRU, decoupled SSE coalescing, and Circuit-Breaker Fail-Open | Einziger et al. (2017); Cormode & Muthukrishnan (2005); Nygard *Release It!* | `core/wtinylfu.rs`, `pipeline/singleflight.rs`, `pipeline/resilience.rs` |

---

## 4. Repository Layout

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

## 5. Verified Benchmarks (Phase 6.5 Ablation, EN/ZH Blind & Deep Agent E2E)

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

## 6. Quick Start & Configuration

```bash
cp .env.example .env
npm install
npm run backend:build
npm run dev
```

Visit `http://localhost:3000`. Key configuration variables in [`.env.example`](./.env.example) include `OPENAI_*`, `EMBEDDING_*`, `RERANKER_*`, `EDKVM_RERANKER_MAX_LENGTH` (`160`), `EDKVM_STAGE2_EARLY_EXIT_CONTRA` (`0.35`), `EDKVM_STAGE2_EARLY_EXIT_ENTAIL` (`0.40`), `EDKVM_STAGE2_TOP2_MARGIN` (`0.04`), `EDKVM_LATENT_PROBES_PATH` (`./models/latent_probes.bin`), `EDKVM_INPUT_PRICE_PER_1M` / `EDKVM_OUTPUT_PRICE_PER_1M`, `EDKVM_ENABLE_L2_SHARING`, `DATABASE_URL`, `REDIS_URL`, `EDKVM_API_KEYS`, `EDKVM_MAX_CACHE_TEMPERATURE`, and `EDKVM_CACHE_TOOL_CALLS`.

---

## 7. OpenAI-Compatible API, Control Plane & Prometheus Metrics

Point any OpenAI SDK client to `http://localhost:3000/v1` (`/v1/chat/completions`, `/v1/models`, `/healthz`, `/metrics`, `/v1/admin/stats`, `/v1/admin/invalidate`, `/v1/admin/shadow-audit`, `/v1/admin/eval-oracle`, and `/v1/edkvm/*`).

Prometheus metrics at `GET /metrics` export `edkvm_requests_total`, `edkvm_cache_hits_total`, `edkvm_hard_veto_total`, `edkvm_crc_rejections_total`, `edkvm_bypass_reason_total`, `edkvm_l2_write_rejected_total`, `edkvm_rerank_duration_seconds_bucket`, `edkvm_stage2_early_exit_total`, `edkvm_stage2_reverse_pass_total`, `edkvm_near_miss_audits_total`, `edkvm_ocrc_lambda_expansions_total`, `edkvm_hit_only_precision`, `edkvm_namespace_*`, `edkvm_knowledge_epoch`, and `edkvm_fail_open_fallbacks_total`.

---

## 8. Engineering Standards & Quality Gates

```bash
python3 scripts/audit_zero_lexicon.py
cargo fmt --check --manifest-path backend/Cargo.toml
npm run backend:clippy
npm test
npm run lint
npm run build
```
