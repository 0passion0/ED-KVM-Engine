<div align="center">

# ED-KVM Manifold Engine（企业级跨用户高精度语义 KV 缓存网关）

**零自然语言词典 · 纯数学几何不变量 + 神经探针内核 · 严格守住 $\ge 95\%$ Hit-Only Precision 红线**

[**简体中文**](./README.md) · [**English**](./README.en.md)

![License](https://img.shields.io/badge/License-Proprietary%20%2F%20Closed%20Source-b91c1c)
![Rust Core](https://img.shields.io/badge/Core-Rust%20%2B%20Axum%20%2B%20Tokio-0f766e)
![Zero Lexicon](https://img.shields.io/badge/Architecture-Zero--Lexicon%20Purified-7c3aed)
![Frontend](https://img.shields.io/badge/Frontend-React%2019%20%2B%20TypeScript%20%2B%20Tailwind%20v4-2563eb)
![Hit Precision](https://img.shields.io/badge/Hit--Only%20Precision-97.58%25%20EN%20%7C%20100.00%25%20ZH-15803d)

</div>

> **专有闭源声明 / Proprietary Notice**  
> 本项目为**非开源专有软件**（All Rights Reserved），仅限授权内部工程与研究团队在保密范围内访问与使用，严禁未经授权的复制、分发、公开部署或商用。完整条款请参阅 [LICENSE](./LICENSE)。

---

## 目录

- [1. 项目简介与核心痛点](#1-项目简介与核心痛点)
- [2. 零词典纯数学与神经架构（Phase 6 & Phase 6.5）](#2-零词典纯数学与神经架构phase-6--phase-65)
- [3. 仓库目录结构](#3-仓库目录结构)
- [4. 实测基准表现（Phase 6.5 消融、英/中盲测与 Agent E2E）](#4-实测基准表现phase-65-消融英中盲测与-agent-e2e)
- [5. 快速开始与环境配置](#5-快速开始与环境配置)
- [6. OpenAI 兼容协议、控制面 API 与 Prometheus 指标](#6-openai-兼容协议控制面-api-与-prometheus-指标)
- [7. 工程规范与质量门禁](#7-工程规范与质量门禁)
- [8. English Overview](#8-english-overview)

---

## 1. 项目简介与核心痛点

传统基于扁平向量余弦相似度的语义缓存（Semantic Cache）在企业级生产场景中存在四大致命短板：
1. **高词面重合误命中**：对**数值/边界微调**（`137` vs `1`、`严格大于 1000` vs `严格小于 1000`）、**词序主宾对调**（PAWS / PAWS-X）以及**长文本尾部细微约束反转**极度迟钝；纯 `bge-m3` 余弦 `>= 0.95` 在中文 `PAWS-X` 与 `GSM8K_zh` 上仍产生 **32.93%–98.39%** 的误命中崩盘。
2. **复合问题无法部分复用**：多子问题请求或含上下文指代的多跳请求在传统全句缓存下直接失效。
3. **分母稀释陷阱与自然语言词典维护灾难**：把未命中透传混入准确率会掩盖缓存真实精准度下滑；而靠源码写死反义词、停用词、业务实体词典不仅泛化极差，还会随语种和业务演化迅速腐化。
4. **纯 CPU INT8 精排尾延迟与生产协议事故**：无早退的多候选双向精排容易将纯 CPU P95 拖至 `633–777 ms`；同时缺少 `response_format` / `tools` 隔离、高温旁路、L2 拒写护栏与断连保活会引发协议串味与流中断。

**ED-KVM** 作为完全解耦底层模型厂商的应用层 Rust + Axum 网关，已完成 **Phase 6（零词典纯数学与神经内核净化）** 与 **Phase 6.5（Stage-2 CPU 延迟瘦身与单模型消融）**：源码中彻底清除所有自然语言词表与 `jieba-rs`，仅以 **纯 Unicode 词法数学原语 + 加权 Kendall Tau 拓扑序 + 12 KB 二进制浮点 Latent Probes + `bge-m3` 稀疏/稠密信号 + 单模型 `mDeBERTa-v3-base-xnli` 前向早退级联 + Per-Namespace Conditional-on-Hit CRC** 守住 $\ge 95\%$ 命中精度红线，并将纯 CPU Stage-2 P95 压至 **124.51–142.05 ms**。

---

## 2. 零词典纯数学与神经架构（Phase 6 & Phase 6.5）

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
|  Stage 0: P0 协议契约与零词典安全门控 (guard.rs / latent_probes.rs)     |
|    - Luhn 信用卡校验 + 香农信息熵 H(s)>4.5 + Email/IP/JWT/PEM 结构正则  |
|    - 12 KB 浮点线性探针 (`models/latent_probes.bin`): PII/时效/拒答拦截 |
|    - response_format / tools / temperature / n>1 / 多模态 SHA-256 隔离  |
|                                                                         |
|  Stage 1: 因果语义 DAG + L1/L2 混合检索 (dag.rs / fusion.rs / storage.rs)|
|    - 纯标点/编号结构拆解 + bge-m3 Dense+Sparse 编码 + FP16 Ring-LSH/HNSW|
|    - 区分 Independent / CorefPremise / Synthesis 边并波前增量融合       |
|                                                                         |
|  Stage 2: 纯数学硬否决 + 连续软风险向量 (subword_math.rs / guard.rs)   |
|    - 纯 Unicode \p{Nd} 数值与数学符号 (<,<=,>,>=,!=,=) 硬核否决        |
|    - bge-m3 稀疏显著词差 + 加权 Kendall Tau 序反转 + 邻接断裂检测       |
|                                                                         |
|  Stage 3: 紧凑 Diff-Window + 前向 NLI 早退级联 (reranker.rs / shared_cache)
|    - 紧凑 Diff-Window (20/36/96/16, max_len=160) 锁定长文本尾部微调     |
|    - Top-1 优先 + 边际 Top-2 (margin=0.04) + L1/L2 跨命名空间去重       |
|    - 先跑前向 mDeBERTa (P_contra>0.35 或 P_entail<0.40 立即早退跳过反向)|
|                                                                         |
|  Stage 4: Conditional-on-Hit CRC + 反事实近失审计 (core/crc.rs)         |
|    - 独立管理 (lambda_ce, lambda_fast) 与 Per-Namespace 命名空间隔离     |
|    - Hit-Only Ville E-Process + 零额外成本近失审计自愈 & Fail-Open 熔断 |
|                                                                         |
|  Stage 5: Detached Singleflight + WriteAdmissionGuard + 集群同步        |
|    - Leader 断连保活 + Follower 无损回放 + Redis Streams + pgvector     |
+-------------------------------------------------------------------------+
```

### 核心技术亮点

- **零词典纯数学静态审计边界（`scripts/audit_zero_lexicon.py`）**：`backend/src/` 中 **0 条自然语言词典Violation**；彻底删除 `zh_nlp.rs`、`tech_qa.rs` 与 `jieba-rs`，仅保留阿拉伯数字（`\p{Nd}`）、数学比较符号、结构标点、Luhn 算法、香农信息熵（$H(s) > 4.5$ bits/char）与协议正则。
- **Phase 6.5 Stage-2 延迟瘦身四重优化**：
  1. **单模型 `nli_only` 替代双模型级联**：仅基于 DEV 集消融，使用 278M INT8 `mDeBERTa-v3-base-xnli` 替换双模型 `mDeBERTa + 568M bge-reranker-v2-m3`，常驻内存从 `2,740 MB` 降至 **`971.5 MB`（-64.5%）**，精度与召回反而更高。
  2. **前向 NLI 矛盾/低蕴含级联早退**：先行计算 `mDeBERTa(q_new -> q_cached)`，若 `P_contra_fwd > 0.35` 或 `P_entail_fwd < 0.40` 直接熔断拒绝，跳过反向推理；中文盲测早退拦截率达 **36.49%**，AFQMC 压测早退率达 **45.5%–51.5%**。
  3. **Top-1 优先审查 + 跨 L1/L2 候选去重**：按 Dense+Sparse 综合分排序后先仅送 Top-1，仅在 Top-1 未命中且分差 `< 0.04` 时边际补测 Top-2，并跨 `primary_ns` 与 `l2_global::shared` 去重，使每次触发平均评分降至 **1.00 pair/call**。
  4. **紧凑 Diff-Window + ORT CPU 调优**：`max_length = 160`（单对零 Padding，`padding: false`），Diff-Window 参数收缩为 `head=20, ctx=36, max_diff=96, tail=16`（阈值 `180` 字符），配合 `intraOpNumThreads = 3` 与并发信号量，确保 1,952 字符代码重构提示尾部约束反转 100% 落入 160-token 预算并被拦截。
- **12 KB 二进制潜空间线性探针（`latent_probes.rs`、`models/latent_probes.bin`）**：直接读取 `bge-m3` 等隐空间投影浮点向量 `w_volatile`、`w_pii`、`w_refusal` 与阈值，零关键词完成时效意图旁路、PII 风险门控与拒答写回阻断。

---

## 3. 仓库目录结构

```text
.
├── .github/                  # 仓库工程治理配置（CI、CODEOWNERS、安全策略等）
├── backend/                  # 纯 Rust 引擎核心与 OpenAI 兼容服务端
│   ├── Cargo.toml            # publish = false，引用专有 LICENSE（已移除 jieba-rs）
│   ├── src/
│   │   ├── domain/           # 领域模型、BypassReason、EdkvmConfig、Error 定义
│   │   ├── ports/            # 六边形架构端口抽象（Oracle / Decoder / Checkpoint）
│   │   ├── core/             # crc / dense_embedder / fhrr / sheaf / torus_index / ttt_memory / wtinylfu
│   │   ├── pipeline/         # subword_math / latent_probes / guard / dag / fusion / epistemic / reranker /
│   │   │                     # roi_gate / singleflight / shared_cache / resilience / neuro_symbolic / engine
│   │   ├── adapters/         # OpenAI / Gemini / Anthropic Oracle、Embedder、Storage (FP16 HNSW/PG)、Checkpoint
│   │   ├── benchmarks/       # 内置对抗、F1 精准率、并发、V2/V4/V6 等核心基准测试模块
│   │   └── api/              # Axum HTTP+SSE 路由、DTO、AppState 与 Prometheus 指标
│   └── tests/                # integration_tests (10) / production_gateway_test (4) / redis_streams_sync_test (2)
├── benchmarks/               # 公开数据集评测套件与本地 ONNX 微服务
│   ├── download_datasets.py & download_zh_datasets.py
│   ├── local_bge_m3_server.mjs & local_onnx_reranker_server.mjs (支持 nli_only / cascade_dual)
│   ├── run_pareto_eval.py & run_zh_lodo_eval.py & run_phase65_ablation.py & test_agent_deep.py
│   └── reports/              # JSON/Markdown 验收报表（pareto_report / zh_lodo_report / phase65_dev_ablation）
├── models/                   # 12 KB 二进制浮点 Latent Probes (`latent_probes.bin` + meta)
├── scripts/                  # 零词典静态审计 (`audit_zero_lexicon.py`) 与探针训练 (`train_latent_probes.py`)
├── frontend/                 # 纯 API 驱动的 React 19 + TypeScript 工作台（零引擎数学耦合）
├── server.ts                 # 端口 3000 轻量网关与 Rust 进程守护（透明代理 /v1/*、/metrics、/healthz）
├── LICENSE                   # 专有闭源版权声明（All Rights Reserved）
├── README.md                 # 中文首页文档
├── README.en.md              # English Documentation
└── .env.example              # 环境变量模板（严禁提交真实密钥）
```

---

## 4. 实测基准表现（Phase 6.5 消融、英/中盲测与 Agent E2E）

所有结果均在纯 CPU INT8 环境下由真实 `BAAI/bge-m3`（`Xenova/bge-m3` q8）+ `mDeBERTa-v3-base-xnli-multilingual-nli-2mil7-ONNX` + 编译版 `edkvm-server` 端到端产出（详见 [`benchmarks/reports/pareto_report.md`](./benchmarks/reports/pareto_report.md) 与 [`benchmarks/reports/zh_lodo_report.md`](./benchmarks/reports/zh_lodo_report.md)）。

### 4.1 DEV 集单模型消融（仅用 DEV 集决策，零盲测泄露）

| DEV 消融方案 | `:18091` RSS 内存 | EN DEV HitPrec | EN DEV Recall (PAWS) | EN DEV Stage-2 P95 | ZH DEV HitPrec | ZH DEV Stage-2 P95 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 方案 A：`cascade_dual` (`mDeBERTa` + `bge-reranker-v2-m3`) | 2,093.3 MB | 100.00% | 64.00% (11.1%) | 191.1 ms | 100.00% | 280.2 ms |
| **方案 B：`nli_only`（`mDeBERTa` 前向早退，锁定）** | **985.1 MB** | **100.00%** | **68.00% (33.3%)** | **114.3 ms (-40.2%)** | **100.00%** | **151.3 ms (-46.0%)** |

### 4.2 英文 5 数据集盲测（`PAWS` / `QQP` / `MuSiQue` / `GSM8K` / `NQ-Open`，745 请求）

| 指标 | Phase 6（双模型） | Phase 6.5（锁定方案 B） | 提升 / 目标对比 |
|---|---:|---:|---|
| **Hit-Only Precision (All / L2)** | 96.75% | **97.58% (121/124) / 96.43% (54/56)** | **+0.83 pp**（红线 `>= 95%`） |
| **Blended Quality** | 99.40% | **99.53%** | **+0.13 pp** |
| **PAWS FP / GSM8K FP** | < 2% / 0.00% | **1.96% (1/51) / 0.00% (0/78)** | 严格满足 `< 2%` / `0.00%` |
| **PAWS Valid Recall / 输出 Token 节省** | 34.5% / 16.03% | **44.8% (13/29) / 21.96%** | **+10.3 pp / +5.93 pp** |
| **Stage-2 NLI/CE-Only P50 / P95 / P99** | 433.17 / 777.10 / 828.52 ms | **84.61 / 142.05 / 153.20 ms** | **P95 提速 5.47x**（超时 `0`） |
| **Fast-Path P50 / P95 & 全流 P50 / P95** | — | **5.01 / 8.16 ms** · **5.37 / 85.76 ms** | Fast `< 15 ms` / 全流 `< 90 ms` |
| **对抗 Zipf 生产回放 (`alpha=1.0`, 1000 reqs)** | — | HitPrec **99.84%**, 输出节省 **68.79%** | Hard-Neg FP **0.96%**, P50/P95 **1.43 / 6.68 ms** |

### 4.3 中文 5 数据集 LODO 盲测（`dev ∩ blind_test = ∅`，`AFQMC ∉ dev`，1,196 请求）

| 指标 | Phase 6（双模型） | Phase 6.5（锁定方案 B） | 提升 / 目标对比 |
|---|---:|---:|---|
| **Hit-Only Precision (All / L2)** | 98.44% | **100.00% / 100.00%** | **+1.56 pp**（红线 `>= 95%`） |
| **Blended Quality** | 99.92% | **100.00%** | 满足数学不等式 $Q_{\text{blended}} \ge Q_{\text{hit}}$ |
| **PAWS-X FP / GSM8K_zh FP** | 1.22% / 0.00% | **0.00% / 0.00%** | 零误命中 |
| **Stage-2 NLI/CE-Only P50 / P95 / P99** | 284.75 / 633.47 / 1394.00 ms | **62.39 / 124.51 / 169.27 ms** | **P95 提速 5.09x / P99 提速 8.24x** |
| **Fast-Path P50 / P95 & 全流 P50 / P95** | 6.49 / 17.23 ms · 7.74 / 306.98 ms | **6.06 / 11.00 ms · 6.36 / 34.58 ms** | **全流 P95 提速 8.88x**（超时 `0`） |
| **前向早退率 (`Early-Exit Rate`)** | 0% | **36.49%**（`AFQMC` 达 **45.5%–51.5%**） | 有效跳过冗余反向 NLI |

- **Live 容灾与 `AFQMC` 零样本 LODO**：Live Reranker 超时压测 5/5 Fail-Open 透传 Oracle，**0 HTTP 错误、0 误命中**；零样本 `AFQMC` Stage A 与 Stage B 均保持 **100.00% Hit-Only Precision（0 FP）**，Go/No-Go 红线通过 **11/12**（与 Phase 6 一致，零样本域召回破冰需配合领域微调精排以守住 $\ge 95\%$ 精度红线）。
- **深度 Agent E2E 验证（`benchmarks/test_agent_deep.py`）**：**7/7 场景全绿**（1,952 字符长提示 `2A vs 2B` Diff-Window NLI 拦截、`2C vs 2D` 边界反转拦截、`2E vs 2F` K8s 退出码数字硬否决、`3.3` DAG 全组装 6.19 ms、`3.4` DAG 增量 + 双向写放大、`4.1/4.3` 同义缓存命中与 120.0x Fast-Path 加速、`w_volatile` / `w_pii` / `w_refusal` 实时 Latent Probes）。
- **Rust 全套测试与静态审计**：`audit_zero_lexicon.py` **0 违规**；**66/66 Rust 测试全部通过**（`50` 单元测试 + `10` 集成测试 + `4` `production_gateway_test` + `2` `redis_streams_sync_test`）。

---

## 5. 快速开始与环境配置

### 前置依赖

- **Rust Toolchain**: `rustc` / `cargo`（Edition 2021，推荐 1.80+，需安装 `rustfmt` 与 `clippy`）
- **Node.js**: Node.js `20+`（推荐 `22`）与 `npm`
- **Python 3**（可选）：运行 `benchmarks/` 公开数据集压测与 `scripts/audit_zero_lexicon.py` 审计时需要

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
| `RERANKER_BASE_URL` / `RERANKER_MODEL` | Stage-2 灰区 ONNX 推理服务地址与模型（推荐 `nli_only` 模式 `mDeBERTa`） | 空 / `BAAI/bge-reranker-v2-m3` |
| `EDKVM_RERANKER_TIMEOUT_MS` / `EDKVM_RERANKER_TOP_K` / `EDKVM_RERANKER_MAX_LENGTH` | 灰区超时 Fail-Open 阈值、Top-K 与最大 pair token 长度 | `150` / `2` / `160` |
| `EDKVM_STAGE2_EARLY_EXIT_CONTRA` / `EDKVM_STAGE2_EARLY_EXIT_ENTAIL` / `EDKVM_STAGE2_TOP2_MARGIN` | 前向 NLI 早退阈值（高矛盾 / 低蕴含）与边际 Top-2 触发分差 | `0.35` / `0.40` / `0.04` |
| `EDKVM_LATENT_PROBES_PATH` / `EDKVM_NLI_CONTRA_THRESHOLD` | 12 KB 二进制潜空间探针权重文件与 NLI 矛盾阈值 | `./models/latent_probes.bin` / `0.48` |
| `EDKVM_INPUT_PRICE_PER_1M` / `EDKVM_OUTPUT_PRICE_PER_1M` / `EDKVM_RERANK_COST_PER_1M` / `EDKVM_ROI_SAFETY_MULTIPLIER` | Cost-Aware VoI 动态门控经济学参数 | `2.50` / `10.00` / `45.0` / `1.5` |
| `EDKVM_ENABLE_L2_SHARING` | 是否开启跨用户 L2 共享与因果 DAG 部分命中 | `false` |
| `DATABASE_URL` / `REDIS_URL` | PostgreSQL（pgvector）持久化与 Redis Streams 跨实例同步 | 空（单机模式） |
| `EDKVM_API_KEYS` / `EDKVM_RATE_LIMIT_RPS` | 鉴权 API Keys（逗号分隔）与单调用方限流 RPS | 空 / `200` |
| `EDKVM_MAX_CACHE_TEMPERATURE` / `EDKVM_CACHE_TOOL_CALLS` / `EDKVM_NEAR_MISS_AUDIT_DELTA` | 最大可缓存温度、工具调用缓存开关与反事实近失审计窗口增量 | `0.7` / `false` / `0.35` |

---

## 6. OpenAI 兼容协议、控制面 API 与 Prometheus 指标

### OpenAI 兼容接入

客户端只需将 `base_url` 指向 `http://localhost:3000/v1`，即可无感使用（支持非流式 JSON、流式 SSE `stream: true` 及 `stream_options.include_usage`）：

```bash
curl -X POST http://localhost:3000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-4o",
    "messages": [{"role": "user", "content": "企业报销审批规则中，单笔金额严格大于 1000 元需要哪些审批节点？"}],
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
| `GET /v1/admin/stats` | 实时聚合统计（命中分层、Conditional-CRC 状态、Stage-2 分位延迟与早退率、VoI Gate、Bypass 与拒写明细） |
| `POST /v1/admin/invalidate` | 推进全局/命名空间 `knowledge_epoch` 实现 O(1) 缓存失效并通过 Redis Streams 广播 |
| `POST /v1/admin/shadow-audit` | 写入影子审计或在线校准损失反馈（更新对应命名空间 OCRC 与 E-Process） |
| `POST /v1/admin/eval-oracle` | 注册离线评估或压测 Reference Oracle |
| `GET /v1/edkvm/metrics` & `/traces` & `/dag-preview` & `/config` & `/persist` | 流形面板指标、追踪、DAG 拆解预览、热更新配置与检查点管理 |
| `POST /v1/edkvm/query` & `*benchmark` | 交互式原语探针与各项内建基准测试入口 |

### 关键 Prometheus 指标

- 命中与流量：`edkvm_requests_total`、`edkvm_cache_hits_total{tier="l1_private|l2_global|dag_partial|singleflight_coalesced"}`、`edkvm_upstream_calls_total`、`edkvm_token_savings_ratio{kind="input|output|total"}`
- 守卫与协议防线：`edkvm_hard_veto_total{reason="numeric|polarity"}`、`edkvm_crc_rejections_total{stage="grey_zone_ce|crc_fusion"}`、`edkvm_bypass_reason_total{reason=...}`、`edkvm_l2_write_rejected_total{reason=...}`
- Stage-2 早退与风控自愈：`edkvm_rerank_duration_seconds_bucket`、`edkvm_reranker_calls_total`、`edkvm_reranker_timeouts_total`、`edkvm_stage2_early_exit_total{reason="contra_fwd|low_entail_fwd"}`、`edkvm_stage2_reverse_pass_total`、`edkvm_rerank_bypassed_roi_total`、`edkvm_near_miss_audits_total`、`edkvm_ocrc_lambda_expansions_total`
- 命名空间隔离与集群同步：`edkvm_hit_only_precision`、`edkvm_namespace_hit_only_precision`、`edkvm_namespace_conditional_crc_lambda`、`edkvm_namespace_e_value`、`edkvm_knowledge_epoch`、`edkvm_epoch_resync_total`、`edkvm_fail_open_fallbacks_total`

---

## 7. 工程规范与质量门禁

```bash
# 1. 零自然语言词典静态审计（必须 0 违规）
python3 scripts/audit_zero_lexicon.py

# 2. Rust 代码格式化与零警告 Clippy 静态检查
cargo fmt --check --manifest-path backend/Cargo.toml
npm run backend:clippy

# 3. 运行全部 66 项 Rust 单元测试与集成测试
npm test

# 4. 前端 TypeScript 静态检查与生产构建
npm run lint
npm run build
```

---

## 8. English Overview

**ED-KVM Manifold Engine** is a **closed-source, model-agnostic, zero-lexicon enterprise KV cache & semantic safety gateway** implemented with a decoupled **Rust (`Axum` + `Tokio`) core backend**, a **React 19 + TypeScript SPA console**, and a **thin Port 3000 streaming proxy supervisor**.

Following **Phase 6 (Zero-Lexicon Purification)** and **Phase 6.5 (Stage-2 CPU Latency Slimming & Single-Model Ablation)**, all hardcoded natural-language wordlists and `jieba-rs` were completely removed (`scripts/audit_zero_lexicon.py`: **0 violations**). By uniting **pure Unicode math/lexer primitives**, **12 KB binary floating-point Latent Probes (`models/latent_probes.bin`)**, **Causal Semantic DAG decomposition**, **FP16 Ring-LSH + HNSW (`bge-m3` dense+sparse)**, **single-model INT8 `mDeBERTa-v3-base-xnli` with Forward NLI Early-Exit Cascade, Top-1 priority + L1/L2 dedup & compact Diff-Window (`max_length=160`)**, **per-namespace Conditional-on-Hit CRC**, and **Detached `SemanticSingleflight` + `WriteAdmissionGuard`**, ED-KVM passes **66/66 Rust tests** and **7/7 `test_agent_deep.py` E2E scenarios**, cutting Stage-2 CPU INT8 P95 latency by **5.1x–5.5x** (`142.05 ms` EN / `124.51 ms` ZH) and Stage-2 RSS by **64.5%** (`971.5 MB`) while achieving **97.58% EN** and **100.00% ZH Hit-Only Precision**.

👉 **Full English Documentation**: [README.en.md](./README.en.md)
