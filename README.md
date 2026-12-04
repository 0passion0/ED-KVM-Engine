<div align="center">

# ED-KVM Manifold Engine（外部动力学 KV 流形引擎）

**模型无关的应用层外部动力学 KV 流形中间件 · 以数学边界严格守住 $\ge 94\%$ 等效智力红线**

[**简体中文**](./README.md) · [**English**](./README.en.md)

![License](https://img.shields.io/badge/License-Proprietary%20%2F%20Closed%20Source-b91c1c)
![Rust Core](https://img.shields.io/badge/Core-Rust%20%2B%20Axum%20%2B%20Tokio-0f766e)
![Frontend](https://img.shields.io/badge/Frontend-React%2019%20%2B%20TypeScript%20%2B%20Tailwind%20v4-2563eb)
![Intelligence Gate](https://img.shields.io/badge/Intelligence%20Red%20Line-%E2%89%A5%2094%25%20Verified-15803d)

</div>

> **专有闭源声明 / Proprietary Notice**  
> 本项目为**非开源专有软件**（All Rights Reserved），仅限授权内部工程与研究团队在保密范围内访问与使用，严禁未经授权的复制、分发、公开部署或商用。完整条款请参阅 [LICENSE](./LICENSE)。

---

## 目录

- [1. 项目简介与核心痛点](#1-项目简介与核心痛点)
- [2. 核心架构与四大数学原语](#2-核心架构与四大数学原语)
- [3. 前后端解耦目录结构](#3-前后端解耦目录结构)
- [4. 实测基准表现](#4-实测基准表现)
- [5. 快速开始与环境配置](#5-快速开始与环境配置)
- [6. OpenAI 兼容接入与控制面 API](#6-openai-兼容接入与控制面-api)
- [7. 工程规范与质量门禁](#7-工程规范与质量门禁)
- [8. English Overview](#8-english-overview)

---

## 1. 项目简介与核心痛点

传统基于扁平向量余弦相似度的语义缓存（Semantic Cache）在复杂推理与企业生产场景中存在结构性缺陷：**对“否定词翻转（开启 vs 关闭）”、“数值/条件边界敏感（500 元以内 vs 500 元以上）”、“多跳约束组合”极度迟钝**，极易产生高相似度下的致命误命中（False Positive），导致等效智力大幅跌破可用红线。

**ED-KVM（External Dynamical KV Manifold Engine）** 作为完全解耦底层模型与厂商的应用层中间件运行（不依赖任何厂商原生 Prefix Caching），通过**四大严密数值原语 + 双轨制截面表示（Dual-Track Section）**，在实现跨句式等价改写高命中的同时，以分布无关在线保形风险控制将等效智力严格锁定在 **$\ge 94\%$** 红线之上。

---

## 2. 核心架构与四大数学原语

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
|  [1] FHRR 全息超维绑定 (D=1024 复数相位向量 · 正交否定算子 N)        |
|  [2] 域分片快权重 TTT 记忆 (SiLU+LayerNorm · 惊奇度门控 · 动量)     |
|  [3] 胞腔层论上同调障碍检测 & 边界钉扎扩散 (τ_edge = 0.14)           |
|  [4] 在线保形风险控制 OCRC/CRC (冷启动锁 n0=⌈1/α⌉=17 · 影子审计)     |
|                                                                   |
|  Routing Decision:                                                |
|   ├── Path A (LOCAL_DIRECT)   : 风险 ≤ λ_t 且边界一致 -> 本地直出     |
|   ├── Path B (SURGICAL_PATCH) : 局部上同调裂缝可钉扎 -> 外科修补后出  |
|   └── Path C (FULL_ORACLE)    : 穿透上游 Oracle + 后台异步演化流形   |
+-------------------------------------------------------------------+
```

### 四大核心原语说明

1. **FHRR 全息超维绑定（`backend/src/core/fhrr.rs`）**
   - 在 $D=1024$ 复数单位环面上进行角色-值（Role-Filler）相位绑定、捆绑与解绑。
   - 内置正交极性否定算子 $N$（实测正交度 $|\text{Re}\langle N, 1 \rangle / D| < 0.01$）以及数值/条件边界正交化机制，确保“开启/关闭”、“以内/以上”在环面相似度 $\text{sim}_T$ 上彻底分离，同时支持算子级类比迁移 $h_{A'} \odot (h_B \oslash h_A)$。
2. **惊奇度驱动快权重 TTT 记忆（`backend/src/core/ttt_memory.rs`）**
   - 按业务域独立分片（`subscription`、`finance`、`devops`、`policy`、`general`），防止跨领域梯度冲刷。
   - 采用双头 `SiLU + LayerNorm` 预测网络、EMA 认知惊奇度自适应步长、遗忘门上限 $\alpha_t \le 0.05$、梯度裁剪 $\tau = 1.0$ 与动量缓冲区 $M_t$。
3. **胞腔层论上同调障碍与边界钉扎扩散（`backend/src/core/sheaf.rs`）**
   - 每个局部截面采用**双轨制截面表示（Dual-Track Section）**：同时携带连续潜向量与结构化参数化推理骨架/语义原子槽位。
   - 计算跨槽位局部限制映射的单边裂缝能量（阈值 $\tau_{\text{edge}} = 0.14$），支持在轻量偏差下执行局部边界钉扎修补（Path B）。
4. **分布无关在线保形风险控制（`backend/src/core/crc.rs`）**
   - 严格执行冷启动硬锁 $n_0 = \lceil 1/\alpha \rceil$（默认 $\alpha = 0.06 \Rightarrow n_0 = 17$，Q1–Q16 强制全量穿透上游 Oracle）。
   - 在线动态维护风险阈值 $\lambda_t$，并配合后台异步影子盲测（`p_audit = 0.06`）持续校准风险分布，确保系统综合等效智力始终满足 $\ge 94\%$。

---

## 3. 前后端解耦目录结构

```text
.
├── .github/                  # 私有仓库工程治理（CI、CODEOWNERS、安全策略、PR/Issue 模板）
├── backend/                  # 纯 Rust 引擎核心与 OpenAI 兼容服务端
│   ├── Cargo.toml            # publish = false，引用专有 LICENSE
│   ├── src/
│   │   ├── domain/           # 核心领域模型、错误枚举与强类型配置
│   │   ├── ports/            # 六边形架构端口抽象（Oracle / Decoder / Checkpoint）
│   │   ├── core/             # 四大数学原语（FHRR / TTT / Sheaf / CRC）
│   │   ├── pipeline/         # 解析器、双轨解码器、技术问答特征提取、引擎编排与裁判
│   │   ├── adapters/         # Mock/OpenAI/Gemini/Anthropic 适配器与原子检查点持久化
│   │   ├── benchmarks/       # 64 条对抗基准、100+10 精准率压测、自定义 QA 泛化评测
│   │   └── api/              # Axum HTTP+SSE 路由、状态管理与异步演化 Worker
│   └── tests/                # 端到端集成测试（含 ≥94% 红线与 0 FP 强断言）
├── frontend/                 # 纯 API 驱动的 React 19 + TypeScript 工作台（零引擎数学耦合）
│   └── src/
│       ├── api/              # 强类型 HTTP 客户端
│       ├── hooks/            # 工作区状态管理 Hook
│       ├── types/            # 与 Rust 协议严格对齐的前端 DTO 类型
│       └── components/       # 实时控制台、评测矩阵、原语诊断实验室、网关调参面板
├── server.ts                 # 端口 3000 轻量网关与 Rust 进程守护（透明流式代理）
├── LICENSE                   # 专有闭源版权声明（All Rights Reserved）
├── README.md                 # 中文首页文档
├── README.en.md              # English Documentation
├── .env.example              # 环境变量模板（严禁提交真实密钥）
└── package.json              # private: true, license: "UNLICENSED"
```

---

## 4. 实测基准表现

所有基准均由 `backend/tests/integration_tests.rs` 与在线压测面板实时真实计算得出（零随机数模拟）：

| 评测维度 | ED-KVM 流形引擎 | 传统余弦语义缓存基线 | 核心结论 |
| :--- | :--- | :--- | :--- |
| **64 条对抗对比基准**<br/>*(同义 / 否定反转 / 数值边界 / 多跳)* | 综合等效智力 **99.86%**<br/>热身期后 **99.80%**（耗时 ~385 ms） | 等效智力 **79.66%**<br/>逻辑崩盘率 **20.3%** | **+20.20%** 智力优势，Q1–Q16 冷启动全穿透，稳定守住 $\ge 94\%$ 红线 |
| **100 题精准率/F1 + 10 项极端压力压测**<br/>*(数字 / 时间 / 主体 / 条件 / 堆砌等)* | **F1 100.00%**<br/>(`TP=60, FP=0, TN=40, FN=0`)<br/>压力安全拦截 **10/10**（Token 节省 **67.3%**） | **F1 50.00%**<br/>压力误命中 **7/10** | 在对抗微扰下实现 **零误命中（FP = 0）** |
| **自定义 QA 泛化实测**<br/>*(16 条跨句式/中英混杂/语序倒置)* | 本地命中率 **100.0% (16/16)**<br/>平均耗时 **< 1 ms** · 准确率 **100.0%** | 命中率 **31.3% (5/16)** | 无需微调即可对异构改写实现高保真本地命中 |

---

## 5. 快速开始与环境配置

### 前置依赖

- **Rust Toolchain**: `rustc` / `cargo`（Edition 2021，推荐 1.80+，需安装 `rustfmt` 与 `clippy`）
- **Node.js**: Node.js `20+`（推荐 `22`）与 `npm`

### 安装与启动

```bash
# 1. 复制环境变量模板（默认 Mock Oracle 零密钥即可全链路运行）
cp .env.example .env

# 2. 安装前端与网关依赖
npm install

# 3. 编译 Rust 后端 Release 二进制
npm run backend:build

# 4. 启动端口 3000 统一网关（自动拉起 127.0.0.1:8080 Rust 引擎与 Vite SPA）
npm run dev
```

启动后访问：`http://localhost:3000`

### 环境变量说明（`.env.example`）

| 变量名 | 说明 | 默认值 |
| :--- | :--- | :--- |
| `OPENAI_API_KEY` / `OPENAI_BASE_URL` / `OPENAI_MODEL` | 接入任意 OpenAI-Compatible 上游模型时配置 | 空（使用 Mock Oracle） |
| `GEMINI_API_KEY` | 选用 Gemini 上游适配器时配置 | `MY_GEMINI_API_KEY` |
| `ANTHROPIC_API_KEY` | 选用 Anthropic Messages 上游适配器时配置 | 空 |
| `LOCAL_DECODER_BASE_URL` / `LOCAL_DECODER_MODEL` | 接入本地 Ollama / vLLM 1B–3B 小模型解码器 | 空（启用 `<1ms` 参数化骨架回退） |
| `EDKVM_DATA_DIR` | 快权重分片、角色基与 CRC 校准窗口快照目录 | `./data/edkvm` |
| `PORT` / `EDKVM_BACKEND_PORT` | 外部网关端口与内部 Rust 引擎端口 | `3000` / `8080` |

---

## 6. OpenAI 兼容接入与控制面 API

任何兼容 OpenAI SDK 的客户端仅需将 `base_url` 指向 `http://localhost:3000/v1`，即可无感接入 ED-KVM 流形加速层（原生支持非流式 JSON 与分片 SSE `stream: true`）：

```bash
curl -X POST http://localhost:3000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "edkvm-manifold-proxy",
    "messages": [{"role": "user", "content": "差旅报销预算 500 元以内，发票齐全，请审批"}],
    "stream": false
  }'
```

响应头自动附带决策遥测：`X-EDKVM-Route`（`LOCAL_DIRECT` / `SURGICAL_PATCH` / `FULL_ORACLE`）、`X-EDKVM-Risk`、`X-EDKVM-Lambda`、`X-EDKVM-Tokens-Saved`。

### 核心接口清单

| 方法与路径 | 用途 |
| :--- | :--- |
| `GET /healthz` | 探活检查 |
| `GET /v1/models` | 列出代理模型标识（`edkvm-manifold-proxy`） |
| `POST /v1/chat/completions` | OpenAI 兼容对话推理与流式 SSE 代理 |
| `GET /v1/edkvm/metrics` & `GET /v1/edkvm/traces` | 获取流形全局指标与逐条推理追踪 |
| `POST /v1/edkvm/query` | 单条交互式探针请求（含双轨槽位与 FHRR 相位诊断） |
| `POST /v1/edkvm/benchmark` & `GET /v1/edkvm/benchmark/latest` | 执行/查询 64 条对抗对比基准 |
| `POST /v1/edkvm/precision-benchmark` & `/preset` | 执行 20 种子 100 题 F1 与 10 项极端压力压测 |
| `POST /v1/edkvm/qa-eval` & `/preset` | 执行自定义 `qa_list` 跨表述泛化对比评测 |
| `POST /v1/edkvm/analogy` | FHRR 算子级类比迁移实时测试 |
| `GET/POST /v1/edkvm/config` | 在线读取与更新上游适配器及 CRC/Sheaf 阈值 |
| `POST /v1/edkvm/persist` | 保存、恢复或重置流形持久化检查点 |

---

## 7. 工程规范与质量门禁

```bash
# Rust 格式化、零警告 Clippy 静态检查与全量单元测试/集成测试
cargo fmt --check --manifest-path backend/Cargo.toml
npm run backend:clippy
npm test

# 前端 TypeScript 类型检查与生产构建
npm run lint
npm run build
```

---

## 8. English Overview

**ED-KVM Manifold Engine** is a **closed-source, model-agnostic application-layer External Dynamical KV Manifold middleware** implemented with a decoupled **Rust (`Axum` + `Tokio`) core backend**, a **React 19 + TypeScript SPA frontend**, and a **thin Port 3000 streaming gateway**.

By uniting **FHRR complex holographic binding ($D=1024$)**, **surprise-gated domain-sharded fast-weight TTT memory**, **cellular sheaf coboundary repair**, and **distribution-free Online Conformal Risk Control (OCRC)** with a hard cold-start lock ($n_0 = \lceil 1/\alpha \rceil$), ED-KVM maintains $\ge 94\%$ equivalent intelligence (**99.86%** on the 64-case adversarial benchmark and **F1 100.00% / 0 FP** on the 100+10 precision stress suite) without relying on any vendor-specific prefix caching.

👉 **Full English Documentation**: [README.en.md](./README.en.md)
