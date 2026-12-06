<div align="center">

# ED-KVM Manifold Engine（企业级跨用户高精度语义 KV 缓存网关）

**模型无关的应用层外部动力学 KV 流形与符号风控网关 · 以数学边界严格守住 $\ge 95\%$ 命中精度红线**

[**简体中文**](./README.md) · [**English**](./README.en.md)

![License](https://img.shields.io/badge/License-Proprietary%20%2F%20Closed%20Source-b91c1c)
![Rust Core](https://img.shields.io/badge/Core-Rust%20%2B%20Axum%20%2B%20Tokio-0f766e)
![Frontend](https://img.shields.io/badge/Frontend-React%2019%20%2B%20TypeScript%20%2B%20Tailwind%20v4-2563eb)
![Hit Precision](https://img.shields.io/badge/Hit--Only%20Precision-100.00%25%20Blind%20Verified-15803d)

</div>

> **专有闭源声明 / Proprietary Notice**  
> 本项目为**非开源专有软件**（All Rights Reserved），仅限授权内部工程与研究团队在保密范围内访问与使用，严禁未经授权的复制、分发、公开部署或商用。完整条款请参阅 [LICENSE](./LICENSE)。

---

## 目录

- [1. 项目简介与核心痛点](#1-项目简介与核心痛点)
- [2. 生产级架构与核心管道](#2-生产级架构与核心管道)
- [3. 仓库目录结构](#3-仓库目录结构)
- [4. 实测基准表现（Phase 5 中文 & LODO 盲测）](#4-实测基准表现phase-5-中文--lodo-盲测)
- [5. 快速开始与环境配置](#5-快速开始与环境配置)
- [6. OpenAI 兼容协议、控制面 API 与 Prometheus 指标](#6-openai-兼容协议控制面-api-与-prometheus-指标)
- [7. 工程规范与质量门禁](#7-工程规范与质量门禁)
- [8. English Overview](#8-english-overview)

---

## 1. 项目简介与核心痛点

传统基于扁平向量余弦相似度的语义缓存（Semantic Cache）在企业级生产场景中存在四大致命短板：
1. **高词面重合误命中**：对**否定/反义翻转**（开通 vs 取消）、**数值/边界变动**（`500 元以内` vs `500 元以上`、`18` vs `180`）、**词序主宾对调**（PAWS / PAWS-X）极度迟钝，纯向量相似度 `>= 0.95` 在中文 `PAWS-X` 与 `GSM8K_zh` 上仍会产生 **32.93%–98.39%** 的误命中崩盘。
2. **复合问题无法部分复用**：多子问题请求或含上下文指代的多跳请求在传统全句缓存下直接失效。
3. **分母稀释陷阱与 OCRC 召回死锁**：将直通上游 Oracle 的未命中样本计入混合准确率，会掩盖缓存真实命中精度（Hit-Only Precision）的下滑；而简单全局收紧阈值又会导致未见过域陷入零召回死锁。
4. **生产协议事故隐患**：缺少 `response_format` / `tools` 协议隔离、高 `temperature` 旁路、L2 污点输出拦截以及流式 Leader 断连保活，容易引发跨租户/跨契约串味与流中断。

**ED-KVM** 作为完全解耦底层模型厂商的应用层中间件运行，结合 **Ring-LSH + FP16 HNSW 检索引擎**、**因果语义 DAG 部分命中融合**、**双语符号/Clifford 守卫 + 灰区 ONNX 精排 + 条件保形风险控制（Conditional-on-Hit CRC）** 与 **生产级流式单飞（Detached Singleflight）**，在严格守住 $\ge 95\%$ Hit-Only Precision 红线的同时实现跨用户共享复用与成本压降。

---

## 2. 生产级架构与核心管道

```text
+-------------------------------------------------------------------------+
|                  Client / OpenAI SDK / React 19 Console                 |
+------------------------------------+------------------------------------+
                                     | HTTP / SSE (:3000)
                                     v
+-------------------------------------------------------------------------+
|               Port 3000 Thin Gateway Supervisor (server.ts)             |
|       Transparent /v1/*, /metrics, /healthz proxy -> 127.0.0.1:8080     |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
|                   Rust ED-KVM Engine (backend/ Axum + Tokio)            |
|                                                                         |
|  Stage 0: P0 协议契约与安全门控 (guard.rs / epistemic.rs)                 |
|    - 双向 PII 脱敏拦截 + 易变时效意图 Bypass + 多模态 / n>1 / 高温 Bypass |
|    - response_format / tools / tool_choice 规范化 SHA-256 隔离分区       |
|                                                                         |
|  Stage 1: 因果语义 DAG + L1/L2 混合检索 (dag.rs / fusion.rs / storage.rs)|
|    - bge-m3 Dense+Sparse / 混合编码 + Ring-LSH+HNSW (FP16) + W-TinyLFU  |
|    - 区分 Independent / CorefPremise / Synthesis 边并按拓扑波前部分复用  |
|                                                                         |
|  Stage 2: 仅两项零容忍硬逻辑否决 (zh_nlp.rs / guard.rs)                  |
|    - jieba-rs 单例 + 代码标识符 + 中英数词/量级/双否定/排他边界精确校验    |
|    - 仅 NumericMismatch 与 PolarityFlip 硬否决；其余进入连续软风险向量     |
|                                                                         |
|  Stage 3: Cost-Aware VoI 门控 + 灰区 ONNX 精排 (roi_gate.rs / reranker.rs)|
|    - bge-reranker-v2-m3 INT8 双向精排 + Dev 拟合 Platt 校准 + Fail-Open   |
|                                                                         |
|  Stage 4: Conditional-on-Hit CRC + 反事实自愈 (core/crc.rs)             |
|    - 独立管理 (lambda_ce, lambda_fast) 与 Per-Namespace 命名空间隔离     |
|    - Hit-Only Ville E-Process + 零额外 LLM 调用的反事实近失审计自愈      |
|                                                                         |
|  Stage 5: Detached Singleflight + WriteAdmissionGuard + 集群同步         |
|    - Leader 断连保活 + Follower 历史分片无损回放                         |
|    - 拦截空回复 / 非 stop / refusal / 非法 JSON / PII 写入 L2             |
|    - Redis Streams + Epoch Lease 跨节点增量同步 & PostgreSQL pgvector    |
+-------------------------------------------------------------------------+
```

### 核心技术亮点

- **中英双语与代码混杂原生底座（`zh_nlp.rs`、`guard.rs`）**：全局 `OnceLock<Jieba>` 单例分词 + 驼峰/蛇形/泛型代码标识符（如 `RwLock`、`Arc<Mutex<T>>`、`ERR_CONNECTION_REFUSED`）保留切分；支持中文大数/倍数/分数归一、双重否定抵消、排他限定条款抽取（`仅限`/`除了...以外`/`不含`）与 `PAWS-X` 词序反交换非线性风险 $I_{\text{swap}}$。
- **FHRR 超维与 Clifford 反对称角色绑定（`core/fhrr.rs`、`core/sheaf.rs`、`core/ttt_memory.rs`）**：提供 $D=1024$ 复数相位正交极性算子、16 维 Clifford 双向量（120 分量反对称角色顺序检测）、双轨截面层论修补（Path B）及惊奇度驱动的领域隔离 TTT 快权重记忆。
- **反事实近失审计与 per-namespace 隔离（`core/crc.rs`）**：零额外上游调用，利用正常 Miss 回源获得的 Oracle 结果对邻近候选做 `d_intel` 对比审计，结合 L2 正则 2 参数 Platt 偏移 `(a_ns, b_ns)` 与 Selective CRC UCB 在严格隔离命名空间的前提下尝试安全恢复召回。
- **P0 生产级 SSE 单飞与写回护栏（`singleflight.rs`、`shared_cache.rs`、`guard.rs`）**：支持 `SseStreamAccumulator` 全流式累积与 Trailing Usage 解析；Leader 客户端中途断开不中断上游与 Follower 流；`WriteAdmissionGuard` 在保留上游响应直出的同时阻止残缺或错误模板污染共享 L2 缓存。

---

## 3. 仓库目录结构

```text
.
├── .github/                  # 仓库工程治理配置（CI、CODEOWNERS、安全策略等）
├── backend/                  # 纯 Rust 引擎核心与 OpenAI 兼容服务端
│   ├── Cargo.toml            # publish = false，引用专有 LICENSE
│   ├── src/
│   │   ├── domain/           # 领域模型、BypassReason、EdkvmConfig、Error 定义
│   │   ├── ports/            # 六边形架构端口抽象（Oracle / Decoder / Checkpoint）
│   │   ├── core/             # crc / dense_embedder / fhrr / sheaf / torus_index / ttt_memory / wtinyLFU
│   │   ├── pipeline/         # dag / fusion / guard / zh_nlp / epistemic / reranker / roi_gate /
│   │   │                     # singleflight / shared_cache / resilience / neuro_symbolic / engine 等
│   │   ├── adapters/         # OpenAI / Gemini / Anthropic Oracle、Embedder、Storage (FP16 HNSW/PG)、Checkpoint
│   │   ├── benchmarks/       # 内置对抗、F1 精准率、并发、V2/V4/V6 等核心基准测试模块
│   │   └── api/              # Axum HTTP+SSE 路由、DTO、AppState 与指标控制面
│   └── tests/                # integration_tests (17) / production_gateway_test (4) / redis_streams_sync_test (2)
├── benchmarks/               # 公开数据集评测脚本与本地模型微服务（bge-m3 / ONNX reranker）
│   ├── download_datasets.py & download_zh_datasets.py
│   ├── local_bge_embed_server.mjs & local_bge_m3_server.mjs & local_onnx_reranker_server.mjs
│   ├── run_pareto_eval.py & run_zh_lodo_eval.py
│   └── reports/              # 实时生成的 JSON/Markdown 验收报表（zh_lodo_report.{json,md}）
├── frontend/                 # 纯 API 驱动的 React 19 + TypeScript 工作台（零引擎数学耦合）
│   └── src/components/       # 实时控制台、评测矩阵、原语诊断实验室、网关调参面板
├── server.ts                 # 端口 3000 轻量网关与 Rust 进程守护（透明代理 /v1/*、/metrics、/healthz）
├── LICENSE                   # 专有闭源版权声明（All Rights Reserved）
├── README.md                 # 中文首页文档
├── README.en.md              # English Documentation
├── .env.example              # 环境变量模板（严禁提交真实密钥）
└── package.json              # private: true, license: "UNLICENSED"
```

---

## 4. 实测基准表现（Phase 5 中文 & LODO 盲测）

所有数据均由真实公开数据集（`PAWS-X`、`BQ`、`LCQMC`、`GSM8K_zh`、`T2_en2zh`、`AFQMC`）与本地真实 `BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3 (INT8)` + 编译版 `edkvm-server` 端到端压测产出（详见 [`benchmarks/reports/zh_lodo_report.md`](./benchmarks/reports/zh_lodo_report.md)）。

### 4.1 中文全量防泄露盲测（`dev ∩ blind_test = ∅`，`AFQMC ∉ dev`）

| 系统方案 | 命中率 | Hit-Only Precision | Blended Quality | Valid Recall | PAWS-X FP | GSM8K_zh FP | All P50 / P95 | CE-Only P50 / P95 / P99 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline 1: Exact Hash | 4.60% | 100.00% | 100.00% | - | 0.00% | 0.00% | < 1 ms | N/A |
| Baseline 2: Pure bge-m3 Cosine (`tau=0.85`) | 39.88% | 37.11% | 74.92% | - | 95.12% | 100.00% | - | N/A |
| Baseline 2: Pure bge-m3 Cosine (`tau=0.90`) | 30.02% | 44.57% | 83.36% | - | 79.27% | 100.00% | - | N/A |
| Baseline 2: Pure bge-m3 Cosine (`tau=0.95`) | 18.48% | 54.75% | 91.64% | - | 32.93% | 98.39% | - | N/A |
| Baseline 3: Rust ED-KVM（无 CE） | 6.52% | 96.15% | 99.75% | 10.67% | 2.44% | 0.00% | 4.61 / 8.62 ms | N/A |
| **Baseline 4: Full Phase 5 ED-KVM** | **5.27%** | **100.00%** (L2 100%) | **100.00%** | **5.93%** | **0.00%** | **0.00%** | **3.60 / 8.79 ms** | **66.28 / 154.03 / 206.87 ms** |

- **统计口径一致性验证**：未命中透传上游 Oracle 按 `1.0` 满分计算，严格满足数学不等式 $Q_{\text{blended}} \ge Q_{\text{hit}}$（`100.00% >= 100.00%`）。
- **Live 容灾验证**：在人为制造 Reranker 超时（`40ms` 超时 vs `350ms` 慢响应）下，触发 `3` 次超时并全量 Fail-Open 透传 Oracle，实现 **0 HTTP 错误、0 误命中**。

### 4.2 留一域零样本盲测（`AFQMC` LODO）与已知边界

- **Stage A（纯零样本门控）**：`Hit-Only Precision = 100.00%`（`0 TP / 0 FP`），在未见金融领域下成功拦截高风险误命中。
- **Stage B（零额外成本反事实近失审计）**：在 Wave 1–2 期间共记录 `55` 次反事实近失审计与命名空间独立 Platt 拟合（`a_ns = 0.8500, b_ns = -0.4163`），且对 `general_zh` 命名空间零污染（`lambda_ce` 维持 `0.0503`）。由于通用零样本 `bge-reranker-v2-m3` 在 `AFQMC` Wave 2 前 8 高分样本中存在 5 条难负样本，Selective CRC 保守安全门控拒绝放宽阈值（`0 TP / 0 FP`，精度维持 `100.00%`）；因此 Go/No-Go 12 项红线通过 **11/12**，**AFQMC 召回破冰需配合领域精排微调**以在不突破 $\ge 95\%$ 精度红线的前提下提升召回。

### 4.3 Rust 核心测试覆盖（78/78 全部通过）

- **55 项单元测试**（`backend/src/*`）：覆盖 FHRR 相位正交、TTT 记忆与正交梯度投影、Sheaf 裂缝扩散、W-TinyLFU、HNSW + FP16 存储隔离、Conditional-CRC + 反事实近失审计、DAG 波前融合、中文 `jieba-rs` + 双否定/排他/数词守卫、P0 SHA-256 协议契约与 `WriteAdmissionGuard`、Detached Singleflight 等。
- **23 项端到端与基础设施集成测试**：
  - `tests/integration_tests.rs`：**17/17 通过**（含 64 条对抗基准、100+10 精准率与压力测试、自定义 QA 评测、PII 拦截、无头队阻塞并发压测、WAL 重放等）。
  - `tests/production_gateway_test.rs`：**4/4 通过**（含跨租户 L2/DAG/SSE 闭环、协议契约隔离与自动 Bypass、L2 `WriteAdmissionGuard` 污染拦截、Detached Singleflight Leader 中途断连 Follower 无损完成）。
  - `tests/redis_streams_sync_test.rs`：**2/2 通过**（Redis 断连后 Epoch 失效防丢失同步与断连 Fail-Open）。

---

## 5. 快速开始与环境配置

### 前置依赖

- **Rust Toolchain**: `rustc` / `cargo`（Edition 2021，推荐 1.80+，需安装 `rustfmt` 与 `clippy`）
- **Node.js**: Node.js `20+`（推荐 `22`）与 `npm`
- **Python 3**（可选）：仅在运行 `benchmarks/` 公开数据集压测脚本时需要

### 安装与启动

```bash
# 1. 复制环境变量模板（默认 Mock Oracle 零密钥即可运行）
cp .env.example .env

# 2. 安装前端与网关依赖
npm install

# 3. 编译 Rust 后端 Release 二进制
npm run backend:build

# 4. 启动端口 3000 统一网关（自动拉起 Rust 后端与 Vite SPA）
npm run dev
```

启动后访问：`http://localhost:3000`

### 关键环境变量（`.env.example`）

| 变量名 | 说明 | 默认值 |
| :--- | :--- | :--- |
| `OPENAI_API_KEY` / `OPENAI_BASE_URL` / `OPENAI_MODEL` | 上游 OpenAI-Compatible 模型配置 | 空（使用内建评估/Mock Oracle） |
| `GEMINI_API_KEY` / `ANTHROPIC_API_KEY` | 可选 Gemini / Anthropic 上游适配器密钥 | 空 / 占位符 |
| `LOCAL_DECODER_BASE_URL` / `LOCAL_DECODER_MODEL` | 本地 Ollama / vLLM 解码器地址 | 空 |
| `EMBEDDING_BASE_URL` / `EMBEDDING_MODEL` / `EDKVM_EMBED_MODEL_ID` | 向量服务（如 `BAAI/bge-m3` `/v1/embeddings/hybrid`）与维度隔离 ID | `BAAI/bge-m3` / `bge-m3-1024` |
| `EDKVM_HNSW_STORAGE_FP16` | L2 HNSW 向量 FP16 压缩存储开关 | `true` |
| `RERANKER_BASE_URL` / `RERANKER_MODEL` | 灰区 Cross-Encoder 服务地址与模型（如 `BAAI/bge-reranker-v2-m3`） | 空 / `BAAI/bge-reranker-v2-m3` |
| `EDKVM_RERANKER_TIMEOUT_MS` / `EDKVM_RERANKER_TOP_K` / `EDKVM_RERANKER_MAX_LENGTH` | 灰区精排超时 Fail-Open 阈值、Top-K 与最大长度 | `60` / `2` / `256` |
| `EDKVM_INPUT_PRICE_PER_1M` / `EDKVM_OUTPUT_PRICE_PER_1M` / `EDKVM_RERANK_COST_PER_1M` / `EDKVM_ROI_SAFETY_MULTIPLIER` | Cost-Aware VoI 动态精排经济学门控参数 | `2.50` / `10.00` / `45.0` / `1.5` |
| `EDKVM_ENABLE_L2_SHARING` | 是否开启跨用户 L2 共享与因果 DAG 部分命中 | `false` |
| `DATABASE_URL` / `REDIS_URL` | PostgreSQL（pgvector）持久化与 Redis Streams 跨实例同步 | 空（单机模式） |
| `EDKVM_API_KEYS` / `EDKVM_RATE_LIMIT_RPS` | 鉴权 API Keys（逗号分隔）与单调用方限流 RPS | 空 / `200` |
| `EDKVM_MAX_CACHE_TEMPERATURE` / `EDKVM_CACHE_TOOL_CALLS` | 最大可缓存温度上限与工具调用缓存开关 | `0.7` / `false` |
| `EDKVM_NEAR_MISS_AUDIT_DELTA` / `EDKVM_REFUSAL_TEMPLATES` | 反事实近失审计风险窗口增量与自定义拒答过滤模板 | `0.35` / 空 |

---

## 6. OpenAI 兼容协议、控制面 API 与 Prometheus 指标

### OpenAI 兼容接入

客户端只需将 `base_url` 指向 `http://localhost:3000/v1`，即可无感使用（支持非流式 JSON、流式 SSE `stream: true` 及 `stream_options.include_usage`）：

```bash
curl -X POST http://localhost:3000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-4o",
    "messages": [{"role": "user", "content": "差旅报销预算 500 元以内，发票齐全，请审批"}],
    "stream": false
  }'
```

响应头自动附带决策遥测：`X-EDKVM-Route`、`X-EDKVM-Risk`、`X-EDKVM-Lambda`、`X-EDKVM-Tokens-Saved`、`X-EDKVM-Output-Tokens-Saved`、`X-EDKVM-Namespace`、`X-EDKVM-Guard`、`X-EDKVM-Writeback`、`X-EDKVM-Cache-Tier`、`X-EDKVM-Partial-Hit`、`X-EDKVM-Coalesced`。

### 核心路由清单

| 方法与路径 | 用途 |
| :--- | :--- |
| `GET /healthz` | 服务探活（`{"ok":true}`） |
| `GET /metrics` | Prometheus OpenMetrics 实时监控指标端点 |
| `GET /v1/models` | 列出网关模型描述 |
| `POST /v1/chat/completions` | OpenAI 兼容对话推理与流式 SSE 代理 |
| `GET /v1/admin/stats` | 实时聚合统计（命中分层、Conditional-CRC 状态、Reranker 分位延迟、VoI Gate、Bypass 与 L2 拒写明细） |
| `POST /v1/admin/invalidate` | 推进全局/命名空间 `knowledge_epoch` 实现 O(1) 缓存失效并通过 Redis Streams 广播 |
| `POST /v1/admin/shadow-audit` | 写入影子审计或在线校准损失反馈（更新对应命名空间 OCRC 与 E-Process） |
| `POST /v1/admin/eval-oracle` | 注册离线评估或压测 Reference Oracle |
| `GET /v1/edkvm/metrics` & `/traces` & `/dag-preview` & `/config` & `/persist` | 流形面板指标、追踪、DAG 拆解预览、热更新配置与检查点管理 |
| `POST /v1/edkvm/query` & `*benchmark` | 交互式原语探针与各项内建基准测试入口 |

### 关键 Prometheus 指标

- 命中与流量：`edkvm_requests_total`、`edkvm_cache_hits_total{tier="l1_private|l2_global|dag_partial|singleflight_coalesced"}`、`edkvm_upstream_calls_total`、`edkvm_token_savings_ratio{kind="input|output|total"}`
- 守卫与协议防线：`edkvm_hard_veto_total{reason="numeric|polarity"}`、`edkvm_crc_rejections_total{stage="grey_zone_ce|crc_fusion"}`、`edkvm_bypass_reason_total{reason=...}`、`edkvm_l2_write_rejected_total{reason=...}`
- 精排延迟与自愈风控：`edkvm_rerank_duration_seconds_bucket`、`edkvm_reranker_calls_total`、`edkvm_reranker_timeouts_total`、`edkvm_rerank_bypassed_roi_total`、`edkvm_near_miss_audits_total`、`edkvm_ocrc_lambda_expansions_total`
- 命名空间隔离与集群同步：`edkvm_hit_only_precision`、`edkvm_namespace_hit_only_precision`、`edkvm_namespace_conditional_crc_lambda`、`edkvm_namespace_e_value`、`edkvm_knowledge_epoch`、`edkvm_epoch_resync_total`、`edkvm_fail_open_fallbacks_total`

---

## 7. 工程规范与质量门禁

```bash
# 1. Rust 代码格式化与零警告 Clippy 静态检查
cargo fmt --check --manifest-path backend/Cargo.toml
npm run backend:clippy

# 2. 运行全部 78 项 Rust 单元测试与集成测试
npm test

# 3. 前端 TypeScript 静态检查与生产构建
npm run lint
npm run build
```

---

## 8. English Overview

**ED-KVM Manifold Engine** is a **closed-source, model-agnostic enterprise KV cache & semantic safety gateway** implemented with a decoupled **Rust (`Axum` + `Tokio`) core backend**, a **React 19 + TypeScript SPA console**, and a **thin Port 3000 streaming proxy supervisor**.

By uniting **Causal Semantic DAG decomposition & wavefront partial-hit fusion**, **FP16 Ring-LSH + HNSW hybrid retrieval (`bge-m3` dense+sparse / FHRR + Clifford bivector guards)**, **bilingual Chinese/English + code-switching NLP (`jieba-rs` singleton)**, **Cost-Aware VoI gated INT8 Cross-Encoder verification (`bge-reranker-v2-m3`)**, **per-namespace Conditional-on-Hit CRC with counterfactual near-miss auditing**, and **P0 OpenAI protocol contracts + `WriteAdmissionGuard` + Detached `SemanticSingleflight`**, ED-KVM passes **78/78 Rust tests** and achieves **100.00% Hit-Only Precision (`0.00%` PAWS-X FP, `0.00%` GSM8K_zh FP, `3.60 / 8.79 ms` P50/P95 latency)** on leak-audited Chinese blind benchmarks.

👉 **Full English Documentation**: [README.en.md](./README.en.md)
