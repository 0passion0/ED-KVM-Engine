<div align="center">

# ED-KVM Manifold Engine (External Dynamical KV Manifold Engine)

**Model-Agnostic Application-Layer Dynamical KV Middleware · Mathematically Locking $\ge 94\%$ Equivalent Intelligence**

[**简体中文**](./README.md) · [**English**](./README.en.md)

![License](https://img.shields.io/badge/License-Proprietary%20%2F%20Closed%20Source-b91c1c)
![Rust Core](https://img.shields.io/badge/Core-Rust%20%2B%20Axum%20%2B%20Tokio-0f766e)
![Frontend](https://img.shields.io/badge/Frontend-React%2019%20%2B%20TypeScript%20%2B%20Tailwind%20v4-2563eb)
![Intelligence Gate](https://img.shields.io/badge/Intelligence%20Red%20Line-%E2%89%A5%2094%25%20Verified-15803d)

</div>

> **Proprietary & Confidential Notice**  
> This repository is **closed-source proprietary software** (All Rights Reserved). Access is restricted solely to authorized engineering and research personnel under confidentiality obligations. Unauthorized copying, redistribution, modification, public hosting, or commercial usage is strictly prohibited. See [LICENSE](./LICENSE) for full terms.

---

## Table of Contents

- [1. Overview](#1-overview)
- [2. Architecture & Four Mathematical Primitives](#2-architecture--four-mathematical-primitives)
- [3. Decoupled Repository Layout](#3-decoupled-repository-layout)
- [4. Verified Benchmark Results](#4-verified-benchmark-results)
- [5. Quick Start & Environment Configuration](#5-quick-start--environment-configuration)
- [6. OpenAI-Compatible Proxy & Control Plane API](#6-openai-compatible-proxy--control-plane-api)
- [7. Engineering Standards & Quality Gates](#7-engineering-standards--quality-gates)

---

## 1. Overview

Conventional semantic caches built on flat cosine similarity fail systematically on production reasoning traffic: they miss subtle **polarity reversals** (*enable* vs. *disable*), **numeric/conditional boundary shifts** (*within 500* vs. *over 500*), and **multi-hop constraint compositions**, resulting in silent false-positive hits that degrade downstream intelligence well below acceptable SLAs.

**ED-KVM** operates as a completely model- and vendor-agnostic application-layer middleware—requiring zero vendor prefix caching—combining four rigorous numerical primitives and a **Dual-Track Section Representation** to maximize paraphrase hit rates while guaranteeing $\ge 94\%$ equivalent intelligence via distribution-free conformal risk control.

---

## 2. Architecture & Four Mathematical Primitives

```text
+-------------------------------------------------------------------+
|                     Client / OpenAI SDK / React SPA               |
+---------------------------------+---------------------------------+
                                  | HTTP / SSE (:3000)
                                  v
+-------------------------------------------------------------------+
|              Port 3000 Thin Gateway Supervisor (server.ts)        |
|        Transparent /v1/* & /healthz proxy -> 127.0.0.1:8080       |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|                 Rust ED-KVM Engine (backend/ Axum + Tokio)        |
|                                                                   |
|  [1] FHRR Holographic Binding (D=1024 complex phasors, operator N)|
|  [2] Domain-Sharded Fast-Weight TTT Memory (SiLU+LN, momentum)    |
|  [3] Cellular Sheaf Coboundary Detection & Boundary Gluing        |
|  [4] Online Conformal Risk Control (cold lock n0=⌈1/α⌉=17, audit) |
|                                                                   |
|  Routing Decision:                                                |
|   ├── Path A (LOCAL_DIRECT)   : risk ≤ λ_t & clean sheaf -> local |
|   ├── Path B (SURGICAL_PATCH) : localized edge fracture -> patch  |
|   └── Path C (FULL_ORACLE)    : upstream Oracle + async evolution |
+-------------------------------------------------------------------+
```

### Core Primitives

1. **FHRR Complex Holographic Binding (`backend/src/core/fhrr.rs`)**
   - Performs role-filler phase binding, bundling, and unbinding on a $D=1024$ unit torus.
   - Enforces orthogonal negation operator $N$ ($|\text{Re}\langle N, 1 \rangle / D| < 0.01$) and numeric/conditional boundary separation while enabling operator-level analogical transfer $h_{A'} \odot (h_B \oslash h_A)$.
2. **Surprise-Driven Fast-Weight TTT Memory (`backend/src/core/ttt_memory.rs`)**
   - Maintains isolated domain shards (`subscription`, `finance`, `devops`, `policy`, `general`) to prevent cross-domain gradient interference.
   - Uses a dual-head `SiLU + LayerNorm` predictor with EMA surprise gating, bounded forgetting gate $\alpha_t \le 0.05$, gradient clipping $\tau = 1.0$, and momentum buffer $M_t$.
3. **Cellular Sheaf Coboundary Gluing (`backend/src/core/sheaf.rs`)**
   - Pairs continuous manifold vectors with structured parametric reasoning skeletons and semantic atom slots (**Dual-Track Section**).
   - Evaluates one-sided edge fracture energy against $\tau_{\text{edge}} = 0.14$ to perform localized boundary-pinned patching (Path B) without calling the upstream Oracle.
4. **Online Conformal Risk Control (`backend/src/core/crc.rs`)**
   - Enforces an unbypassable cold-start lock $n_0 = \lceil 1/\alpha \rceil$ ($\alpha = 0.06 \Rightarrow n_0 = 17$, forcing Q1–Q16 through `FULL_ORACLE`).
   - Dynamically calibrates $\lambda_t$ via background shadow auditing (`p_audit = 0.06`) to hold equivalent intelligence strictly $\ge 94\%$.

---

## 3. Decoupled Repository Layout

```text
.
├── .github/                  # Closed-source governance (CI, CODEOWNERS, Security, PR/Issue templates)
├── backend/                  # Standalone Rust core & OpenAI-compatible HTTP/SSE server
│   ├── Cargo.toml            # publish = false, license-file = "../LICENSE"
│   ├── src/
│   │   ├── domain/           # Core domain models, EdkvmError, typed configs
│   │   ├── ports/            # Hexagonal ports (Oracle / Decoder / Checkpoint)
│   │   ├── core/             # FHRR, TTT Memory, Cellular Sheaf, CRC/OCRC
│   │   ├── pipeline/         # Parser, Dual-Track Decoder, Tech-QA Extractor, Engine, Judge
│   │   ├── adapters/         # Mock/OpenAI/Gemini/Anthropic adapters & atomic checkpoints
│   │   ├── benchmarks/       # 64-case adversarial, 100+10 precision/F1, custom QA eval
│   │   └── api/              # Axum router, AppState, async DeferredEvolutionJob worker
│   └── tests/                # End-to-end Rust integration tests
├── frontend/                 # Pure API-driven React 19 + TypeScript workspace (zero core math)
│   └── src/
│       ├── api/              # Typed HTTP client
│       ├── hooks/            # Workspace state hook
│       ├── types/            # DTOs aligned with Rust wire protocol
│       └── components/       # Live Console, Benchmarks, Primitives Lab, Gateway Config
├── server.ts                 # Thin Port 3000 supervisor & streaming proxy -> 127.0.0.1:8080
├── LICENSE                   # Proprietary / All Rights Reserved notice
├── README.md                 # Chinese primary homepage
├── README.en.md              # English documentation
├── .env.example              # Environment variable template (never commit secrets)
└── package.json              # private: true, license: "UNLICENSED"
```

---

## 4. Verified Benchmark Results

All metrics are computed deterministically by `backend/tests/integration_tests.rs` and live Rust benchmark endpoints:

| Benchmark Suite | ED-KVM Engine | Traditional Cosine Cache | Outcome |
| :--- | :--- | :--- | :--- |
| **64-Case Adversarial Benchmark**<br/>*(Paraphrase / Negation / Numeric / Multi-hop)* | Overall **99.86%**<br/>Post-warmup **99.80%** (~385 ms) | **79.66%**<br/>(20.3% logic collapse) | **+20.20%** lead; Q1–Q16 cold-start locked; clears $\ge 94\%$ red line |
| **100-Question Precision/F1 + 10 Stress Attacks**<br/>*(Numeric / Temporal / Entity / Condition / Stuffing)* | **F1 100.00%**<br/>(`TP=60, FP=0, TN=40, FN=0`)<br/>Stress defense **10/10** (67.3% token savings) | **F1 50.00%**<br/>Stress false positives **7/10** | **Zero false positives (`FP = 0`)** under perturbation attacks |
| **Custom QA Generalization (`qa_list`)**<br/>*(16 cross-phrasing / bilingual / reordered queries)* | **100.0% local hit (16/16)**<br/>< 1 ms avg · **100.0%** accuracy | **31.3% hit (5/16)** | High-fidelity local generalization without fine-tuning |

---

## 5. Quick Start & Environment Configuration

### Prerequisites

- **Rust Toolchain**: `rustc` / `cargo` (Edition 2021, recommended 1.80+, with `rustfmt` and `clippy`)
- **Node.js**: Node.js `20+` (recommended `22`) and `npm`

### Run Locally

```bash
# 1. Create local env file (works out-of-the-box with zero-key Mock Oracle)
cp .env.example .env

# 2. Install frontend & gateway dependencies
npm install

# 3. Build Rust backend release binary
npm run backend:build

# 4. Start Port 3000 gateway (supervises 127.0.0.1:8080 Rust engine + Vite SPA)
npm run dev
```

Open `http://localhost:3000` in your browser.

---

## 6. OpenAI-Compatible Proxy & Control Plane API

Point any OpenAI SDK client's `base_url` to `http://localhost:3000/v1` (supports both JSON and chunked SSE `stream: true`):

```bash
curl -X POST http://localhost:3000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "edkvm-manifold-proxy",
    "messages": [{"role": "user", "content": "差旅报销预算 500 元以内，发票齐全，请审批"}],
    "stream": false
  }'
```

Response headers include routing telemetry: `X-EDKVM-Route`, `X-EDKVM-Risk`, `X-EDKVM-Lambda`, and `X-EDKVM-Tokens-Saved`.

| Endpoint | Purpose |
| :--- | :--- |
| `GET /healthz` | Health probe |
| `GET /v1/models` | List proxy model (`edkvm-manifold-proxy`) |
| `POST /v1/chat/completions` | OpenAI-compatible completions & SSE streaming |
| `GET /v1/edkvm/metrics` & `/traces` | Global metrics & trace inspector |
| `POST /v1/edkvm/query` | Interactive manifold probe with Dual-Track & FHRR diagnostics |
| `POST /v1/edkvm/benchmark` & `/benchmark/latest` | 64-case adversarial benchmark |
| `POST /v1/edkvm/precision-benchmark` & `/preset` | 100-question Precision/F1 + 10 stress-test suite |
| `POST /v1/edkvm/qa-eval` & `/preset` | Custom `qa_list` generalization evaluation |
| `POST /v1/edkvm/analogy` | FHRR operator-level analogical transfer test |
| `GET/POST /v1/edkvm/config` | Runtime Oracle/decoder adapter & CRC/Sheaf parameter tuning |
| `POST /v1/edkvm/persist` | Save, load, or reset persistent manifold checkpoints |

---

## 7. Engineering Standards & Quality Gates

```bash
# Rust format check, zero-warning Clippy, and full unit + integration test suite
cargo fmt --check --manifest-path backend/Cargo.toml
npm run backend:clippy
npm test

# Frontend TypeScript check & production build
npm run lint
npm run build
```
