# 安全策略 / Security Policy

> **闭源专有项目声明 / Proprietary Notice**  
> 本仓库为**闭源专有项目**，所有源码与算法原语受专有许可保护，严禁外部公开披露漏洞细节或未授权分发。

## 漏洞与安全问题上报 / Reporting a Vulnerability

如在授权开发或内部部署过程中发现安全漏洞、密钥泄露风险或越权访问隐患，请**勿**在公开渠道讨论，请立即通过以下私密渠道联系维护团队：

- **联系邮箱 / Contact**: `t44589622@gmail.com`
- **提交信息建议包含 / Please Include**:
  1. 受影响模块（`backend/` Rust 引擎、`server.ts` 代理网关或 `frontend/` 工作台）
  2. 复现步骤与最小触发载荷（请脱敏所有 API Key）
  3. 潜在影响范围评估（如路由穿透、保形风险门控绕过、SSE 缓冲泄漏等）

## 安全工程基线 / Security Baseline

- **密钥隔离**：所有上游 LLM 与本地解码器凭据（`OPENAI_API_KEY`、`GEMINI_API_KEY`、`ANTHROPIC_API_KEY`）仅通过服务端环境变量注入，严禁硬编码或暴露至前端包内。
- **冷启动安全锁**：分布无关在线保形控制强制执行 $n_0 = \lceil 1/\alpha \rceil$ 冷启动全穿透锁，防止未校准阶段发生误命中。
