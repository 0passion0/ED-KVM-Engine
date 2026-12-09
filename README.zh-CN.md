<div align="center">

# ED-KVM

**一个轻量、偏执的 LLM & Agent 语义与工具级缓存代理。**  
直接挂在任意 OpenAI 兼容 API 前面，省 Token、降延迟，同时死守不乱答底线。

[**English**](./README.md) · [**简体中文**](./README.zh-CN.md)

![Rust](https://img.shields.io/badge/Rust-Axum%20%2B%20Tokio-0f766e?style=flat-square)
![Zero Lexicon](https://img.shields.io/badge/Zero--Lexicon-Pure%20Math%20%2B%20Neural-7c3aed?style=flat-square)
![Precision](https://img.shields.io/badge/Hit%20Precision-97.6%25%20EN%20%7C%20100%25%20ZH-15803d?style=flat-square)
![License](https://img.shields.io/badge/License-PolyForm%20Noncommercial%201.0.0-b45309?style=flat-square)

</div>

---

## 为什么做 ED-KVM？

传统语义缓存只看向量余弦相似度，在真实场景里很容易翻车：

- 改一个数字（`> 1000` vs `< 1000`、`137` vs `1`）或者主宾语对调，传统缓存照样直接误命中返回**错误答案**。
- 一个复杂问题里就算 80% 的子问题都问过，整句缓存也直接失效。
- Agent 多轮调用里反复查同一个只读工具，而且每一轮都要把 6 轮前 10KB 的工具 JSON 再发给大模型一遍，Token 烧得飞快。

**ED-KVM** 是一个纯 Rust 写的独立网关，不靠任何写死的关键词/停用词表，专注解决这三件事。

---

## 它能给你带来什么

- **无感接入**：把客户端 `base_url` 指向 `http://127.0.0.1:8080/v1` 即可，支持 OpenAI / Gemini / Anthropic / Ollama / vLLM，完整支持非流式与 SSE 流式（`stream: true`）。
- **毫秒级命中 + 高精度守门**：完全重复或同义改写走快路径 **< 10 ms** 返回，同时严格拦截数值微调、极性反转与语序对调（对抗盲测命中精度 **97.6% EN / 100% ZH**）。
- **复合问题局部复用**：拆解多子问题，命中的部分直接复用，只把没命中的增量发给上游模型。
- **Agent 深度降本**：
  - **跨上下文工具结果缓存**：自动被动收割 `role: tool` 只读工具结果，并提供 `/v1/edkvm/tools/lookup` & `/store`（对 JSON 参数键序无关），直接省掉重复的外部 API / 数据库调用。
  - **跨对话工具循环复用**：即使前面聊的内容完全不一样，只要当前问题与工具调用/返回一致，照样 0 上游调用直接命中。
  - **前缀安全的长对话压缩**：长对话未命中回源时，完整保留 `system` 前缀和最近几轮（不破坏上游 KV Cache 与 `tool_call_id` 配对），自动对历史重复工具输出去重、对超大旧工具结果生成结构化摘要。
- **默认安全且自愈**：自动拦截 PII/密钥不落盘、黑/白名单禁止缓存写操作工具、按租户/系统提示词/Schema 严格隔离、支持漂移自动刷新或淘汰，异常时自动 Fail-Open 透传上游。

---

## 快速启动

**依赖**：Rust（`1.80+`）与 Node.js（`20+`，仅本地运行 ONNX 向量/重排服务时需要）。

```bash
# 1. 复制配置模板
cp .env.example .env

# 2. 安装本地 ONNX 推理依赖（仅需一次）
npm --prefix benchmarks install

# 3. 编译并启动 ED-KVM（默认监听 http://127.0.0.1:8080）
#    会自动拉起本地向量 (:18090) 与重排 (:18091) 服务；若在 .env 填了远程地址则直接使用远程
cargo run --release --manifest-path backend/Cargo.toml
```

### 接入示例

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-4o",
    "messages": [{"role": "user", "content": "简单解释一下 Raft 选主流程。"}]
  }'
```

响应头会自带 `X-EDKVM-Route`、`X-EDKVM-Tokens-Saved`、`X-EDKVM-Middleware-Ms` 等实时统计。

### 可选：Agent 工具结果短路查询

```bash
curl http://127.0.0.1:8080/v1/edkvm/tools/lookup \
  -H "Content-Type: application/json" \
  -d '{"toolName": "get_service_topology", "arguments": {"env": "prod", "region": "us-east-1"}}'
```

---

## 常用接口

| 接口 | 用途 |
| :--- | :--- |
| `POST /v1/chat/completions` | OpenAI 兼容对话与 SSE 流式代理 |
| `POST /v1/edkvm/tools/lookup` & `/store` | Agent 跨上下文规范化工具结果缓存 |
| `GET /v1/admin/stats` | 实时命中率、Token 节省、工具命中与上下文压缩统计 |
| `POST /v1/admin/invalidate` | O(1) 全局 Epoch 或指定命名空间/Key 精准失效 |
| `GET /metrics` | Prometheus 监控指标 |
| `GET /healthz` | 健康检查 |

---

## 开源协议

**ED-KVM** 采用 **[PolyForm Noncommercial License 1.0.0](./LICENSE)** 开源（非商用）：

- **允许**：个人学习、极客折腾、学术研究、非商业用途的阅读、Fork、修改与分发。
- **禁止**：未经书面授权的任何商业用途（包括付费托管、嵌入商业产品或盈利性生产业务）。

商业授权请联系：`t44589622@gmail.com`。
