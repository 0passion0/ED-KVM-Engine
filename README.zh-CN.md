<div align="center">

```text
███████╗██████╗       ██╗  ██╗██╗   ██╗███╗   ███╗
██╔════╝██╔══██╗      ██║ ██╔╝██║   ██║████╗ ████║
█████╗  ██║  ██║█████╗█████╔╝ ██║   ██║██╔████╔██║
██╔══╝  ██║  ██║╚════╝██╔═██╗ ╚██╗ ██╔╝██║╚██╔╝██║
███████╗██████╔╝      ██║  ██╗ ╚████╔╝ ██║ ╚═╝ ██║
╚══════╝╚═════╝       ╚═╝  ╚═╝  ╚═══╝  ╚═╝     ╚═╝
```

**极速、偏执的 LLM & Agent 语义与工具级缓存代理。**  
*纯 Rust 打造 · 零硬编码词表 · 无感 OpenAI 协议代理*

[**English**](./README.md) · [**简体中文**](./README.zh-CN.md)

[![Rust](https://img.shields.io/badge/rust-axum%20%2B%20tokio-0f766e?style=flat-square&logo=rust)](./backend)
[![Zero Lexicon](https://img.shields.io/badge/lexicons-0%20hardcoded%20words-7c3aed?style=flat-square)](./scripts/audit_zero_lexicon.py)
[![Tests](https://img.shields.io/badge/tests-103%20passing-15803d?style=flat-square)](./backend/tests)
[![License](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-b45309?style=flat-square)](./LICENSE)

</div>

---

## 为什么传统语义缓存在真实场景里会崩？

只算 `cosine(embed(q1), embed(q2)) > 0.95` 在 Demo 里很美好，一上真实流量就翻车：

- 改一个数字（`> 1000` vs `< 1000`、退出码 `137` vs `1`）或者主宾对调（`PAWS` / `PAWS-X`），纯余弦依然高达 **> 0.95**，直接返回**错误答案**（对抗集误命中率高达 **70%–100%**）。
- 复合问题里就算 80% 已经问过，扁平缓存整句直接失效。
- 多轮 Agent 反复调同一个只读工具，而且每轮都把 6 轮前 10KB 的工具 JSON 再发给大模型烧一遍 Token。

**ED-KVM** 直接挂在任意 OpenAI 兼容 API 前面（`http://127.0.0.1:8080/v1`），纯 Rust 解决以上三个痛点——源码里**零硬编码停用词/反义词/关键词表**（`python3 scripts/audit_zero_lexicon.py` 强制 0 违规）。

---

## 真实盲测统计对比（纯 CPU INT8，零数据泄露）

以下全部数据来自未触碰的公开盲测集（`PAWS`、`QQP`、`MuSiQue`、`GSM8K`、`NQ-Open`、`PAWS-X`、`BQ`、`LCQMC`、`GSM8K_zh`、`T2`），完整原始报表见 [`benchmarks/reports/`](./benchmarks/reports/)。

<p align="center">
  <img src="./docs/assets/precision_vs_fp.svg" alt="ED-KVM 命中精度 vs 对抗误命中率对比图" width="100%"/>
</p>

### 与传统余弦缓存正面对比

| 方案 | 英文 Hit-Only 精度 | 中文 Hit-Only 精度 | PAWS / PAWS-X 误命中 | GSM8K / GSM8K_zh 误命中 | 输出 Token 节省 | 延迟 P50 / P95 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 纯余弦缓存 (`τ = 0.85`) | 34.74% | 37.11% | 100.0% / 95.1% | 100.0% / 100.0% | — *(大量误答)* | 25.9 / 51.8 ms |
| 纯余弦缓存 (`τ = 0.90`) | 31.63% | 44.57% | 100.0% / 79.3% | 98.7% / 100.0% | — *(大量误答)* | 29.2 / 54.0 ms |
| 纯余弦缓存 (`τ = 0.95`) | 21.09% | 54.75% | 70.6% / 32.9% | 78.2% / 98.4% | — *(大量误答)* | 28.2 / 55.0 ms |
| **ED-KVM（冷启动盲测流）** | **97.58%** | **100.00%** | **1.96% / 0.00%** | **0.00% / 0.00%** | **21.96%** *(EN 冷流)* | **5.37 / 85.76 ms** *(EN)* · **6.36 / 34.58 ms** *(ZH)* |
| **ED-KVM（Zipf `α = 1.0`，含 20% 强对抗）** | **99.84%** | — | **0.96%** *(硬负例)* | **0.00%** | **68.79%** *(少调 63.6%)* | **1.43 / 6.68 ms** |

<p align="center">
  <img src="./docs/assets/zipf_economics_latency.svg" alt="ED-KVM 延迟坍缩与每百万请求净节省美元对比图" width="100%"/>
</p>

### Agent 端到端实测（`benchmarks/reports/phase65_agent_deep_report.json`）

| 真实场景 | 表现 | 实测耗时 / 成本 |
| :--- | :--- | :--- |
| 精确快路径重复命中 (`HIT_EXACT_ZERO_EMBED`) | 零向量化 + 零上游调用 | **1.31 ms**（较 156.8 ms 上游提速 **120x**） |
| 复合问题全组装 (`DAG_FULL_ASSEMBLY`) | 本地拼装已缓存子答案 | **6.19 ms**（**0** 次上游调用） |
| 复合问题局部增量 (`DAG_PARTIAL_DELTA`) | 仅把缺失子句发给上游模型 | 后续单问 **1.47 ms** 直接命中 |
| 1,952 字符长提示尾部约束反转 | Diff-Window NLI 直接拦截 (`risk = 1.0`) | **0** 误命中 |
| K8s 退出码数字微调 (`137` vs `1`) | 硬数学直接否决，不触发重排 | **0** 次重排、**0** 误命中 |
| 跨上下文工具结果与后缀合成复用 | 跨会话复用只读工具输出与合成结果 | **0** 重复外部 API / LLM 调用 |

---

## 核心能力一览

- **无感代理**：改一行 `base_url = "http://127.0.0.1:8080/v1"`，支持 OpenAI / Gemini / Anthropic / Ollama / vLLM 及 SSE 流式。
- **偏执级精度守门**：对数字微调、比较符反转、语序对调和长提示尾部反转零容忍。
- **复合问题局部命中**：自动拆分多子问题，命中部分本地复用，只为缺失增量付费。
- **专为 Agent 省钱**：
  - **工具结果缓存**：自动被动收割只读 `role: tool` 返回，并通过 `/v1/edkvm/tools/lookup` & `/store` 跨会话复用（JSON 参数键序无关）。
  - **跨对话工具循环复用**：即使前面历史对话完全不同，只要当前问题与工具调用/返回一致即零上游命中。
  - **前缀安全的长对话压缩**：长对话未命中回源时，保持 `system` 前缀与最近几轮原封不动（保住上游 KV Cache），自动对旧的重复工具输出去重、对超大历史 JSON 生成结构化摘要。
- **默认安全自愈**：自动拦截 PII/密钥、黑/白名单屏蔽写操作工具、漂移自动刷新或淘汰、异常自动 Fail-Open 透传上游。

---

## 请求流转路径

```text
Client / Agent SDK  ──▶  ED-KVM (:8080, Rust/Axum)
                           │
                           ├─ 0. 安全与契约门控（PII / 租户 / Schema / 工具策略隔离）
                           ├─ 1. Zero-Embed O(1) 精确命中 + 工具循环后缀缓存         ──▶ ~1.3 ms 命中
                           ├─ 2. 混合稠密+稀疏召回 + 因果 DAG 局部拆分               ──▶ ~6.2 ms 命中
                           ├─ 3. 数学硬否决（数字/语序）+ 灰区 NLI + 条件 CRC        ──▶ >= 97.6% 精度
                           └─ 4. Miss 回源：长对话前缀安全压缩 + Singleflight 合并   ──▶ Upstream LLM
```

---

## 3 步快速跑起来

**前置依赖**：Rust `1.80+` 与 Node.js `20+`（仅本地跑 ONNX 模型服务时需要）。

```bash
cp .env.example .env
npm --prefix benchmarks install
cargo run --release --manifest-path backend/Cargo.toml
```

默认监听 `http://127.0.0.1:8080`，启动时自动拉起本地向量 (`:18090`) 与重排 (`:18091`) 服务（若在 `.env` 配置了远程地址则直接使用远程）。

```bash
# 1. 代理任意大模型对话
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"gpt-4o","messages":[{"role":"user","content":"用 3 点概括 Raft 选主流程"}]}'

# 2. Agent 只读工具结果短路查询（JSON 键序无关）
curl http://127.0.0.1:8080/v1/edkvm/tools/lookup \
  -H "Content-Type: application/json" \
  -d '{"toolName":"get_service_topology","arguments":{"env":"prod","region":"us-east-1"}}'
```

### 常用接口

| 接口 | 用途 |
| :--- | :--- |
| `POST /v1/chat/completions` | OpenAI 兼容对话与 SSE 流式代理 |
| `POST /v1/edkvm/tools/lookup` & `/store` | Agent 跨上下文规范化工具结果缓存 |
| `GET /v1/admin/stats` | 实时命中率、Token 节省、工具命中、上下文压缩与自愈统计 |
| `POST /v1/admin/invalidate` | O(1) 全局 Epoch 或指定命名空间/Key 精准失效 |
| `GET /metrics` | Prometheus OpenMetrics 指标 |
| `GET /healthz` | 健康检查 |

---

## 参考论文与相关项目

### 相关论文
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

### 相关项目与生态
- [GPTCache](https://github.com/zilliztech/GPTCache) — 开源 LLM 语义缓存先驱项目
- [vLLM](https://github.com/vllm-project/vllm) & [SGLang](https://github.com/sgl-project/sglang) — 推理引擎层 KV 前缀复用（RadixAttention / APC），与 ED-KVM 在网关层互补
- [LiteLLM](https://github.com/BerriAI/litellm) & [Portkey AI Gateway](https://github.com/Portkey-AI/gateway) — 多模型 OpenAI 兼容网关生态
- [FlagEmbedding (`bge-m3` / `bge-reranker-v2-m3`)](https://github.com/FlagOpen/FlagEmbedding) — 多语言稠密+稀疏向量与重排模型
- [mDeBERTa-v3-base-xnli](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7) — Stage-2 多语言 NLI 蕴含验证模型
- [Axum](https://github.com/tokio-rs/axum) & [Tokio](https://github.com/tokio-rs/tokio) — 高并发 Rust 异步基础设施

---

## 开源协议

**ED-KVM** 采用 **[PolyForm Noncommercial License 1.0.0](./LICENSE)** 开源（非商用）：

- **允许**：个人折腾、业余项目、学术研究、学习、Fork 与非商业用途修改分发。
- **禁止**：未经书面授权的任何商业用途（含付费托管、商业产品集成或盈利性生产部署）。

商业授权联系：`t44589622@gmail.com`。
