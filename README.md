<div align="center">

# ED-KVM Manifold Engine（企业级跨用户高精度语义 KV 缓存网关）

**零自然语言词典 · 纯数学几何不变量 + 神经探针内核 · 严格守住 $\ge 95\%$ Hit-Only Precision 红线**

[**简体中文**](./README.md) · [**English**](./README.en.md)

![License](https://img.shields.io/badge/License-Proprietary%20%2F%20Closed%20Source-b91c1c)
![Rust Core](https://img.shields.io/badge/Core-Rust%20%2B%20Axum%20%2B%20Tokio-0f766e)
![Zero Lexicon](https://img.shields.io/badge/Architecture-Zero--Lexicon%20Purified-7c3aed)
![Headless Backend](https://img.shields.io/badge/Mode-Pure%20Rust%20Backend-2563eb)
![Hit Precision](https://img.shields.io/badge/Hit--Only%20Precision-97.58%25%20EN%20%7C%20100.00%25%20ZH-15803d)

</div>

> **专有闭源声明 / Proprietary Notice**  
> 本项目为**非开源专有软件**（All Rights Reserved），仅限授权内部工程与研究团队在保密范围内访问与使用，严禁未经授权的复制、分发、公开部署或商用。完整条款请参阅 [LICENSE](./LICENSE)。

---

## 目录

- [1. 项目简介与核心痛点](#1-项目简介与核心痛点)
- [2. 整体系统框架图（End-to-End Architecture）](#2-整体系统框架图end-to-end-architecture)
- [3. 引用的核心理论与数学基础（Theoretical Foundations）](#3-引用的核心理论与数学基础theoretical-foundations)
- [4. 仓库目录结构](#4-仓库目录结构)
- [5. 实测基准表现（Phase 6.5 消融、英/中盲测与 Agent E2E）](#5-实测基准表现phase-65-消融英中盲测与-agent-e2e)
- [6. 快速开始与环境配置](#6-快速开始与环境配置)
- [7. OpenAI 兼容协议、控制面 API 与 Prometheus 指标](#7-openai-兼容协议控制面-api-与-prometheus-指标)
- [8. 工程规范与质量门禁](#8-工程规范与质量门禁)
- [9. English Overview](#9-english-overview)

---

## 1. 项目简介与核心痛点

传统基于扁平向量余弦相似度的语义缓存（Semantic Cache）在企业级生产场景中存在四大致命短板：
1. **高词面重合误命中**：对**数值/边界微调**（`137` vs `1`、`严格大于 1000` vs `严格小于 1000`）、**词序主宾对调**（PAWS / PAWS-X）以及**长文本尾部细微约束反转**极度迟钝；纯 `bge-m3` 余弦 `>= 0.95` 在中文 `PAWS-X` 与 `GSM8K_zh` 上仍产生 **32.93%–98.39%** 的误命中崩盘。
2. **复合问题无法部分复用**：多子问题请求或含上下文指代的多跳请求在传统全句缓存下直接失效。
3. **分母稀释陷阱与自然语言词典维护灾难**：把未命中透传混入准确率会掩盖缓存真实精准度下滑；而靠源码写死反义词、停用词、业务实体词典不仅泛化极差，还会随语种和业务演化迅速腐化。
4. **纯 CPU INT8 精排尾延迟与生产协议事故**：无早退的多候选双向精排容易将纯 CPU P95 拖至 `633–777 ms`；同时缺少 `response_format` / `tools` 隔离、高温旁路、L2 拒写护栏与断连保活会引发协议串味与流中断。

**ED-KVM** 作为完全解耦底层模型厂商的应用层 Rust + Axum 网关，已完成 **Phase 6（零词典纯数学与神经内核净化）** 与 **Phase 6.5（Stage-2 CPU 延迟瘦身与单模型消融）**：源码中彻底清除所有自然语言词表与 `jieba-rs`，仅以 **纯 Unicode 词法数学原语 + 加权 Kendall Tau 拓扑序 + 12 KB 二进制浮点 Latent Probes + `bge-m3` 稀疏/稠密信号 + 单模型 `mDeBERTa-v3-base-xnli` 前向早退级联 + Per-Namespace Conditional-on-Hit CRC** 守住 $\ge 95\%$ 命中精度红线，并将纯 CPU Stage-2 P95 压至 **124.51–142.05 ms**。

---

## 2. 整体系统框架图（End-to-End Architecture）

```text
+======================================================================================+
|                        Clients / OpenAI SDK / API Consumers                          |
+==========================================+===========================================+
                                           | HTTP / SSE (:8080)
                                           v
+======================================================================================+
|                    Rust ED-KVM Engine (backend/ Axum + Tokio Core)                   |
|    启动时先行校验/拉起 BGE-M3 (:18090) & BGE-Reranker-v2-m3 (:18091) -> 最强模式服务    |
|                                                                                      |
|  [Stage 0] P0 协议契约与零词典安全门控 (guard.rs / latent_probes.rs / epistemic.rs)   |
|    ├─ 协议分区: SHA-256(tenant, user, sys, response_format, tools, tool_choice)      |
|    ├─ 自动旁路: temperature > 0.7 / n > 1 / 多模态 / 工具调用                        |
|    ├─ 纯数学安全: Luhn 模 10 校验 + 香农熵 H(s)>4.5 + Email/IP/JWT/PEM 正则          |
|    └─ 12KB 二进制潜空间探针: w_volatile / w_pii / w_refusal (<0.01ms 内积打分)       |
|                                          |                                           |
|                                          v                                           |
|  [Stage 1] 因果语义 DAG + 混合流形检索 (dag.rs / fusion.rs / torus_index.rs / fhrr)  |
|    ├─ 纯结构标点编号切分 + 几何共指识别 -> Independent / CorefPremise / Synthesis    |
|    ├─ Bochner RFF + JL 投影 + FHRR 单位环面 T^D + Clifford 16D 反对称角色绑定        |
|    └─ Circular Torus LSH + FP16 HNSW + W-TinyLFU (4-bit CMS) + 指数半衰期衰减        |
|                                          |                                           |
|                                          v                                           |
|  [Stage 2] 纯数学硬否决与几何连续风险向量 (subword_math.rs / guard.rs)               |
|    ├─ 零容忍硬否决: 纯 Unicode \p{Nd} 数值 / 数学比较符 (<,<=,>,>=,!=,=) 失配       |
|    └─ 连续几何特征: bge-m3 稀疏显著词差 (D_salient, rho_max) + 加权 Kendall Tau 逆序 |
|                                          |                                           |
|            +-----------------------------+-----------------------------+             |
|            | Fast-Path (!needs_ce & cos>=grey_high & risk<=lam_fast) |             |
|            v                                                           v             |
|   [直接命中 LOCAL_DIRECT]                             [Stage 3] VoI + 灰区 NLI 级联  |
|                                                         ├─ Cost-Aware VoI 经济学门控 |
|                                                         ├─ Top-1 优先 + L1/L2 去重   |
|                                                         ├─ 紧凑 Diff-Window (160 tok)|
|                                                         └─ 单模型 mDeBERTa 前向早退  |
|                                                                |                     |
|                                                                v                     |
|  [Stage 4] Per-Namespace Conditional-on-Hit CRC + 自愈审计 (core/crc.rs)            |
|    ├─ 独立双轨阈值 (lambda_ce, lambda_fast) + Hit-Only Ville Betting E-Process       |
|    ├─ 零额外成本反事实近失审计 + L2 正则 Platt 校准 + Circuit Breaker Fail-Open      |
|    └─ Sheaf 细胞层上同调障碍检测 + TTT 快权重/HOPE/OGP 局部修补 (Path B)             |
|                                          |                                           |
|                                          v                                           |
|  [Stage 5] Detached Singleflight + WriteAdmissionGuard + 集群同步                    |
|    ├─ Leader 断连保活 + SseStreamAccumulator + Follower 分片无损回放                 |
|    └─ 阻断非 stop / 残缺 JSON / PII / w_refusal 污染 L2                              |
+======+======================+==============================+=========================+
       |                      |                              |
       v                      v                              v
+---------------+   +--------------------+   +-----------------------------------------+
| 本地模型微服务 |   | 持久化与集群同步层 |   | 上游模型适配器 (Ports & Adapters)       |
| :18090 bge-m3 |   | FP16 HNSW / WAL    |   | OpenAI / Gemini / Anthropic /           |
| :18091 mDeBERTa   | PostgreSQL pgvector|   | Local Ollama / vLLM Decoder             |
| (nli_only CPU)|   | Redis Streams 同步 |   |                                         |
+---------------+   +--------------------+   +-----------------------------------------+
```

### 核心技术亮点

- **零词典纯数学静态审计边界（`scripts/audit_zero_lexicon.py`）**：`backend/src/` 中 **0 条自然语言词典违规**；彻底删除 `zh_nlp.rs`、`tech_qa.rs` 与 `jieba-rs`，仅保留阿拉伯数字（`\p{Nd}`）、数学比较符号、结构标点、Luhn 算法、香农信息熵（$H(s) > 4.5$ bits/char）与协议正则。
- **Phase 6.5 Stage-2 延迟瘦身四重优化**：
  1. **单模型 `nli_only` 替代双模型级联**：仅基于 DEV 集消融，使用 278M INT8 `mDeBERTa-v3-base-xnli` 替换双模型 `mDeBERTa + 568M bge-reranker-v2-m3`，常驻内存从 `2,740 MB` 降至 **`971.5 MB`（-64.5%）**，精度与召回反而更高。
  2. **前向 NLI 矛盾/低蕴含级联早退**：先行计算 `mDeBERTa(q_new -> q_cached)`，若 `P_contra_fwd > 0.35` 或 `P_entail_fwd < 0.40` 直接熔断拒绝，跳过反向推理；中文盲测早退拦截率达 **36.49%**，AFQMC 压测早退率达 **45.5%–51.5%**。
  3. **Top-1 优先审查 + 跨 L1/L2 候选去重**：按 Dense+Sparse 综合分排序后先仅送 Top-1，仅在 Top-1 未命中且分差 `< 0.04` 时边际补测 Top-2，并跨 `primary_ns` 与 `l2_global::shared` 去重，使每次触发平均评分降至 **1.00 pair/call**。
  4. **紧凑 Diff-Window + ORT CPU 调优**：`max_length = 160`（单对零 Padding，`padding: false`），Diff-Window 参数收缩为 `head=20, ctx=36, max_diff=96, tail=16`（阈值 `180` 字符），配合 `intraOpNumThreads = 3` 与并发信号量，确保 1,952 字符代码重构提示尾部约束反转 100% 落入 160-token 预算并被拦截。
- **12 KB 二进制潜空间线性探针（`latent_probes.rs`、`models/latent_probes.bin`）**：直接读取 `bge-m3` 隐空间投影浮点向量 `w_volatile`、`w_pii`、`w_refusal` 与阈值，零关键词完成时效意图旁路、PII 风险门控与拒答写回阻断。

---

## 3. 引用的核心理论与数学基础（Theoretical Foundations）

ED-KVM 的各个阶段均建立在可证明的数学理论与系统工程原语之上，而非启发式词表规则：

### 3.1 超维代数、流形几何与亚线性检索
| 理论 / 算法 | 核心数学表述与工程作用 | 参考文献 / 来源 | 对应源码模块 |
| :--- | :--- | :--- | :--- |
| **FHRR 复数单位环面代数**<br>*(Fourier Holographic Reduced Representations)* | 在复数单位环面 $T^D$ 上以相位表示 $z_j = e^{i\theta_j}, \theta_j \in [-\pi, \pi)$ 实现等距相位绑定 $(\theta_a + \theta_b) \bmod 2\pi$、零噪声共轭解绑与正交极性反转，相似性由 $\frac{1}{D}\sum_j \cos(\theta_{1,j} - \theta_{2,j})$ 给出 | Plate (2003) *Holographic Reduced Representations*; Frady et al. (2021) | `core/fhrr.rs` |
| **分数幂编码 (FPE)**<br>*(Fractional Power Encoding)* | 将连续数值标量 $x \in \mathbb{R}$ 通过分数次幂 $z^x = e^{ix\theta_0}$ 映射为环面上的平滑连续核，对微小数字边界变动保持高敏感度 | Komer et al. (2019) *A Neural Representation of Continuous Space* | `core/fhrr.rs` |
| **Clifford 外代数双向量绑定**<br>*(Geometric Algebra Bivector)* | 利用反对称楔积（Wedge Product）$u \wedge v = -v \wedge u \in \bigwedge^2 \mathbb{R}^{16}$（120 个独立分量）编码有向因果/主宾关系，严格区分词序对调 | Hestenes (1984); Dorst et al. *Geometric Algebra for Computer Science* | `core/fhrr.rs` |
| **Bochner 随机傅里叶特征 (RFF) 与 JL 引理** | 基于 Bochner 定理利用高斯频谱采样 $\cos(\omega^T x + b)$ 将单位超球面 $S^{d-1}$ 向量提升至环面 $T^D$ 逼近 RBF 核；结合 Johnson–Lindenstrauss 随机投影保持任意外接嵌入维度（384–1536d）的余弦几何 | Bochner (1933); Rahimi & Recht (2007); Johnson & Lindenstrauss (1984) | `core/dense_embedder.rs`<br>`pipeline/neuro_symbolic.rs` |
| **Circular Torus LSH + FP16 HNSW** | 将相位映射至 $(\cos\theta, \sin\theta) \in S^{2D-1}$ 消除周期边界撕裂，结合多表 SimHash 超平面与分层小世界图 HNSW（FP16 量化存储）实现亚线性 $O(\log N)$ 检索 | Charikar (2002); Malkov & Yashunin (2018) *Efficient and robust approximate nearest neighbor search using HNSW* | `core/torus_index.rs`<br>`adapters/storage.rs` |

### 3.2 拓扑层论、因果图与慢/快双时标神经记忆
| 理论 / 算法 | 核心数学表述与工程作用 | 参考文献 / 来源 | 对应源码模块 |
| :--- | :--- | :--- | :--- |
| **细胞层上同调与 Hodge 拉普拉斯扩散**<br>*(Cellular Sheaf Cohomology)* | 在图 $G=(V,E)$ 上定义顶点茎 $\mathcal{F}(u)$、边茎 $\mathcal{F}(e)$ 与限制映射 $F_{u \le e}$；通过上边界算子 $(\delta s)_e = F_{u \le e}s_u - F_{v \le e}s_v$ 度量跨节点逻辑冲突能量 $E_{\mathcal{F}}(s) = s^T L_{\mathcal{F}} s$，并以热扩散修补局部分歧 | Hansen & Ghrist (2019) *Toward a Spectral Theory of Cellular Sheaves* | `core/sheaf.rs` |
| **因果语义 DAG 与波前增量融合**<br>*(Causal DAG & Wavefront Fusion)* | 仅依靠结构标点切分原子子问题并利用几何共指位移构建 `Independent` / `CorefPremise` / `Synthesis` 有向无环图，按拓扑波前局部拼装与增量回源（Path B） | Pearl (2009) *Causality* (DAG 依赖分解思想) | `pipeline/dag.rs`<br>`pipeline/fusion.rs` |
| **TTT 快权重记忆、HOPE 与 OGP**<br>*(Test-Time Training, MIRAS & Orthogonal Gradient Projection)* | 实时惊奇度驱动的双头神经记忆（`SiLU + LayerNorm`），采用 Huber 鲁棒注意力偏差（MIRAS）抗投毒、HOPE 慢锚点防止遗忘门坍缩，并用改进 Gram-Schmidt 正交梯度投影 $G_\perp = G(I - U^T U)$ 隔离跨任务灾难性遗忘 + Per-Tenant LoRA | Sun et al. (2024) *Learning to (Learn at Test Time)*; Farajtabar et al. (2020) *Orthogonal Gradient Descent*; Hu et al. (2021) *LoRA* | `core/ttt_memory.rs` |
| **Hebbian 共现可塑性**<br>*(Hebbian Learning)* | 在线动态统计共现子词并调整表示对齐，摆脱静态同义词典对未登录术语的依赖 | Hebb (1949) *The Organization of Behavior* | `core/dense_embedder.rs` |

### 3.3 无分布统计学风险控制与经济学门控
| 理论 / 算法 | 核心数学表述与工程作用 | 参考文献 / 来源 | 对应源码模块 |
| :--- | :--- | :--- | :--- |
| **保形风险控制 (CRC / OCRC) & 选择性条件 CRC** | 通过有限样本保形上界与在线投影次梯度步长控制期待损失 $\le \alpha$；独创**条件命中 Conditional-on-Hit CRC** 仅以实际命中事件作为分母，彻底消除大量 Miss 透传导致的分母稀释假安全 | Angelopoulos et al. (2022/2024) *Conformal Risk Control*; Gibbs & Candès (2021) *Adaptive Conformal Inference* | `core/crc.rs` |
| **随时有效博弈 E-Process**<br>*(Anytime-Valid Ville Betting E-Process)* | 构建非负鞅财富过程 $E_t = \prod (1 + \gamma (L_t - \alpha))$，利用 Ville 不等式 $\mathbb{P}(\exists t: E_t \ge 1/\delta) \le \delta$ 实现任意停止时刻下的分布漂移实时熔断与阈值自收紧 | Ville (1939); Ramdas et al. (2023) *Game-Theoretic Statistics and Safe Anytime-Valid Inference* | `core/crc.rs` |
| **信息价值动态门控 (VoI Gate)**<br>*(Value of Information Economics)* | 执行经济学不等式 $P_{\text{hit}}(s_{\cos})(C_{\text{in}}L_{\text{in}} + C_{\text{out}}L_{\text{out}}) > \eta C_{\text{rerank}}$，防止在廉价模型短回复场景下精排算力反超上游 LLM 节省成本 | Howard (1966) *Information Value Theory* | `pipeline/roi_gate.rs` |
| **Platt Scaling 与反事实近失审计**<br>*(Platt Calibration & Counterfactual Auditing)* | 对 NLI/CE 对数几率做 L2 正则双参数 Sigmoid 校准，并利用正常 Miss 回源产出的 Oracle 响应零成本回溯近失候选，配合 UCB 安全探索打破冷启动召回死锁 | Platt (1999) *Probabilistic Outputs for Support Vector Machines*; Auer et al. (2002) UCB | `core/crc.rs`<br>`benchmarks/local_onnx_reranker_server.mjs` |

### 3.4 零词典数学防线、双向 NLI 与系统工程理论
| 理论 / 算法 | 核心数学表述与工程作用 | 参考文献 / 来源 | 对应源码模块 |
| :--- | :--- | :--- | :--- |
| **加权 Kendall Tau 秩相关逆序测度**<br>*(Weighted Kendall's $\tau$)* | 对跨查询共享的 `bge-m3` 稀疏显著词位置置换计算加权逆序惩罚 $\mathcal{I}_{\text{order}}$，无需语序词典即可捕获 `PAWS / PAWS-X` 句法角色反转 | Kendall (1938); Shieh (1998) *A Weighted Kendall's Tau Statistic* | `pipeline/subword_math.rs` |
| **双向 NLI 语义等价与级联早退**<br>*(Bidirectional NLI Entailment)* | 基于逻辑双向等价 $A \equiv B \iff (A \Rightarrow B) \land (B \Rightarrow A)$ 计算 $\min(P_{\text{entail}})$；在单向高矛盾或低蕴含时提前早退以节省 CPU 推理算力 | Dagan et al. (2006) *RTE*; Conneau et al. (2018) *XNLI* | `pipeline/reranker.rs`<br>`benchmarks/local_onnx_reranker_server.mjs` |
| **潜空间线性探针**<br>*(Latent Linear Probing)* | 在 1024 维 `bge-m3` 表示空间内训练 3 个 L2 正则逻辑回归超平面（时效/PII/拒答），以单次向量内积 $\sigma(w \cdot e + b)$ 取代全部自然语言关键词表 | Alain & Bengio (2016) *Understanding intermediate layers using linear classifier probes* | `pipeline/latent_probes.rs`<br>`scripts/train_latent_probes.py` |
| **香农信息熵 & Luhn 校验 & 指数半衰期** | 计算高熵串 $H(s) = -\sum p_i \log_2 p_i > 4.5$ bits/char 识别随机 API 密钥/Token；Luhn 模 10 校验信用卡号；指数衰减 $2^{-\Delta t / \tau_{1/2}}$ 配合漂移追踪动态调控知识有效期 | Shannon (1948) *A Mathematical Theory of Communication*; Luhn (1960) | `pipeline/subword_math.rs`<br>`pipeline/epistemic.rs` |
| **W-TinyLFU、Count-Min Sketch 与 Singleflight** | 4-bit 周期半衰 Count-Min Sketch 频率准入过滤器 + 分段 Window/Main LRU；Detached 语义单飞与断路器 Fail-Open 降级保障生产高可用 | Einziger et al. (2017) *TinyLFU*; Cormode & Muthukrishnan (2005); Nygard *Release It!* | `core/wtinylfu.rs`<br>`pipeline/singleflight.rs`<br>`pipeline/resilience.rs` |

---

## 4. 仓库目录结构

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
│   ├── local_bge_m3_server.mjs & local_onnx_reranker_server.mjs (默认 ce_only: bge-reranker-v2-m3，支持 nli_only / cascade_dual)
│   ├── run_pareto_eval.py & run_zh_lodo_eval.py & run_phase65_ablation.py & test_agent_deep.py
│   └── reports/              # JSON/Markdown 验收报表（pareto_report / zh_lodo_report / phase65_dev_ablation）
├── models/                   # 12 KB 二进制浮点 Latent Probes (`latent_probes.bin` + meta)
├── scripts/                  # 零词典静态审计 (`audit_zero_lexicon.py`) 与探针训练 (`train_latent_probes.py`)
├── LICENSE                   # 专有闭源版权声明（All Rights Reserved）
├── README.md                 # 中文首页文档
├── README.en.md              # English Documentation
└── .env.example              # 环境变量模板（严禁提交真实密钥）
```

---

## 5. 实测基准表现（Phase 6.5 消融、英/中盲测与 Agent E2E）

所有结果均在纯 CPU INT8 环境下由真实 `BAAI/bge-m3`（`Xenova/bge-m3` q8）+ `mDeBERTa-v3-base-xnli-multilingual-nli-2mil7-ONNX` + 编译版 `edkvm-server` 端到端产出（详见 [`benchmarks/reports/pareto_report.md`](./benchmarks/reports/pareto_report.md) 与 [`benchmarks/reports/zh_lodo_report.md`](./benchmarks/reports/zh_lodo_report.md)）。

### 5.1 DEV 集单模型消融（仅用 DEV 集决策，零盲测泄露）

| DEV 消融方案 | `:18091` RSS 内存 | EN DEV HitPrec | EN DEV Recall (PAWS) | EN DEV Stage-2 P95 | ZH DEV HitPrec | ZH DEV Stage-2 P95 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 方案 A：`cascade_dual` (`mDeBERTa` + `bge-reranker-v2-m3`) | 2,093.3 MB | 100.00% | 64.00% (11.1%) | 191.1 ms | 100.00% | 280.2 ms |
| **方案 B：`nli_only`（`mDeBERTa` 前向早退，锁定）** | **985.1 MB** | **100.00%** | **68.00% (33.3%)** | **114.3 ms (-40.2%)** | **100.00%** | **151.3 ms (-46.0%)** |

### 5.2 英文 5 数据集盲测（`PAWS` / `QQP` / `MuSiQue` / `GSM8K` / `NQ-Open`，745 请求）

| 指标 | Phase 6（双模型） | Phase 6.5（锁定方案 B） | 提升 / 目标对比 |
|---|---:|---:|---|
| **Hit-Only Precision (All / L2)** | 96.75% | **97.58% (121/124) / 96.43% (54/56)** | **+0.83 pp**（红线 `>= 95%`） |
| **Blended Quality** | 99.40% | **99.53%** | **+0.13 pp** |
| **PAWS FP / GSM8K FP** | < 2% / 0.00% | **1.96% (1/51) / 0.00% (0/78)** | 严格满足 `< 2%` / `0.00%` |
| **PAWS Valid Recall / 输出 Token 节省** | 34.5% / 16.03% | **44.8% (13/29) / 21.96%** | **+10.3 pp / +5.93 pp** |
| **Stage-2 NLI/CE-Only P50 / P95 / P99** | 433.17 / 777.10 / 828.52 ms | **84.61 / 142.05 / 153.20 ms** | **P95 提速 5.47x**（超时 `0`） |
| **Fast-Path P50 / P95 & 全流 P50 / P95** | — | **5.01 / 8.16 ms** · **5.37 / 85.76 ms** | Fast `< 15 ms` / 全流 `< 90 ms` |
| **对抗 Zipf 生产回放 (`alpha=1.0`, 1000 reqs)** | — | HitPrec **99.84%**, 输出节省 **68.79%** | Hard-Neg FP **0.96%**, P50/P95 **1.43 / 6.68 ms** |

### 5.3 中文 5 数据集 LODO 盲测（`dev ∩ blind_test = ∅`，`AFQMC ∉ dev`，1,196 请求）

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

## 6. 快速开始与环境配置

### 前置依赖

- **Rust Toolchain**: `rustc` / `cargo`（Edition 2021，推荐 1.80+，需安装 `rustfmt` 与 `clippy`）
- **Node.js**: Node.js `20+`（仅用于运行 `benchmarks/` 下的本地 `BAAI/bge-m3` 与 `BAAI/bge-reranker-v2-m3` ONNX 服务；若使用远程模型服务则无需本地运行）
- **Python 3**（可选）：运行 `benchmarks/` 公开数据集压测与 `scripts/audit_zero_lexicon.py` 审计时需要

### 安装与启动

```bash
# 1. 复制环境变量模板（默认 Mock Oracle + 本地 BAAI/bge-m3 + BAAI/bge-reranker-v2-m3）
cp .env.example .env

# 2. 若尚未安装 benchmarks/ 下的 ONNX 运行时依赖，安装一次即可
npm --prefix benchmarks install

# 3. 直接编译并启动纯 Rust 后端（默认监听 127.0.0.1:8080）
#    后端启动时会自动先拉起并等待 BAAI/bge-m3 (:18090) 与 BAAI/bge-reranker-v2-m3 (:18091) 就绪，
#    若 .env 中已替换为远程 URL，则跳过本地拉起并直接校验远程连通性，随后以最强模式提供服务。
cargo run --release --manifest-path backend/Cargo.toml
```

如需手动先启动两个本地模型服务（例如调试或 `EDKVM_AUTO_START_MODELS=false`），可分别执行：

```bash
node benchmarks/local_bge_m3_server.mjs
node benchmarks/local_onnx_reranker_server.mjs
```

启动后服务入口：`http://127.0.0.1:8080`（纯后端 API 网关；`EMBEDDING_BASE_URL` / `RERANKER_BASE_URL` 可随时替换为远程服务地址）。

### 关键环境变量（`.env.example`）

| 变量名 | 说明 | 默认值 |
| :--- | :--- | :--- |
| `OPENAI_API_KEY` / `OPENAI_BASE_URL` / `OPENAI_MODEL` | 上游 OpenAI-Compatible 模型配置 | 空（使用内建评估/Mock Oracle） |
| `GEMINI_API_KEY` / `ANTHROPIC_API_KEY` | 可选 Gemini / Anthropic 上游适配器密钥 | 空 / 占位符 |
| `LOCAL_DECODER_BASE_URL` / `LOCAL_DECODER_MODEL` | 本地 Ollama / vLLM 解码器地址 | 空 |
| `EMBEDDING_BASE_URL` / `EMBEDDING_MODEL` / `EDKVM_EMBED_MODEL_ID` | 默认本地 `BAAI/bge-m3`（可改为远程端点） | `http://127.0.0.1:18090/v1` / `BAAI/bge-m3` / `bge-m3-1024` |
| `EDKVM_HNSW_STORAGE_FP16` | L2 HNSW 向量 FP16 压缩存储开关 | `true` |
| `RERANKER_BASE_URL` / `RERANKER_MODEL` / `RERANKER_MODE` | 默认本地 `BAAI/bge-reranker-v2-m3`（可改为远程端点） | `http://127.0.0.1:18091` / `BAAI/bge-reranker-v2-m3` / `ce_only` |
| `EDKVM_RERANKER_TIMEOUT_MS` / `EDKVM_RERANKER_TOP_K` / `EDKVM_RERANKER_MAX_LENGTH` | 灰区超时 Fail-Open 阈值、Top-K 与最大 pair token 长度 | `500` / `2` / `160` |
| `EDKVM_STAGE2_EARLY_EXIT_CONTRA` / `EDKVM_STAGE2_EARLY_EXIT_ENTAIL` / `EDKVM_STAGE2_TOP2_MARGIN` | 前向早退阈值与边际 Top-2 触发分差 | `0.35` / `0.40` / `0.04` |
| `EDKVM_LATENT_PROBES_PATH` / `EDKVM_NLI_CONTRA_THRESHOLD` | 12 KB 二进制潜空间探针权重文件与 NLI 矛盾阈值 | `./models/latent_probes.bin` / `0.48` |
| `EDKVM_INPUT_PRICE_PER_1M` / `EDKVM_OUTPUT_PRICE_PER_1M` / `EDKVM_RERANK_COST_PER_1M` / `EDKVM_ROI_SAFETY_MULTIPLIER` | Cost-Aware VoI 动态门控经济学参数 | `2.50` / `10.00` / `45.0` / `1.5` |
| `EDKVM_ENABLE_L2_SHARING` | 是否开启跨用户 L2 共享与因果 DAG 部分命中 | `true` |
| `EDKVM_SQLITE_PATH` | SQLite 原始请求与遥测审计库路径（`api_request_logs` 表，WAL 模式） | `./data/edkvm/edkvm_audit.db` |
| `DATABASE_URL` / `REDIS_URL` | PostgreSQL（pgvector）持久化与 Redis Streams 跨实例同步 | 空（单机模式） |
| `EDKVM_API_KEYS` / `EDKVM_RATE_LIMIT_RPS` | 鉴权 API Keys（逗号分隔）与单调用方限流 RPS | 空 / `200` |
| `EDKVM_MAX_CACHE_TEMPERATURE` / `EDKVM_CACHE_TOOL_CALLS` / `EDKVM_NEAR_MISS_AUDIT_DELTA` | 最大可缓存温度、工具调用缓存开关与反事实近失审计窗口增量 | `0.7` / `false` / `0.35` |

---

## 7. OpenAI 兼容协议、控制面 API 与 Prometheus 指标

### OpenAI 兼容接入

客户端只需将 `base_url` 指向 `http://127.0.0.1:8080/v1`，即可无感使用（支持非流式 JSON、流式 SSE `stream: true` 及 `stream_options.include_usage`）：

```bash
curl -X POST http://127.0.0.1:8080/v1/chat/completions \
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
| `GET /v1/admin/request-logs` | 查询 SQLite（`api_request_logs`）持久化的逐条 API 请求明细与全量遥测参数 |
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

## 8. 工程规范与质量门禁

```bash
# 1. 零自然语言词典静态审计（必须 0 违规）
python3 scripts/audit_zero_lexicon.py

# 2. Rust 代码格式化与零警告 Clippy 静态检查
cargo fmt --check --manifest-path backend/Cargo.toml
cargo clippy --manifest-path backend/Cargo.toml --all-targets -- -D warnings

# 3. 运行全部 66 项 Rust 单元测试与集成测试
cargo test --manifest-path backend/Cargo.toml
```

---

## 9. English Overview

**ED-KVM Manifold Engine** is a **closed-source, model-agnostic, zero-lexicon, pure-Rust enterprise KV cache & semantic safety gateway** (`Axum` + `Tokio`), defaulting to local `BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3` ONNX services (started & verified prior to serving, or overridable via remote URLs) and running in strongest mode out of the box.

Following **Phase 6 (Zero-Lexicon Purification)** and **Phase 6.5 (Stage-2 CPU Latency Slimming & Single-Model Ablation)**, all hardcoded natural-language wordlists and `jieba-rs` were completely removed (`scripts/audit_zero_lexicon.py`: **0 violations**). By uniting **pure Unicode math/lexer primitives**, **12 KB binary floating-point Latent Probes (`models/latent_probes.bin`)**, **Causal Semantic DAG decomposition**, **FP16 Ring-LSH + HNSW (`bge-m3` dense+sparse)**, **single-model INT8 `mDeBERTa-v3-base-xnli` with Forward NLI Early-Exit Cascade, Top-1 priority + L1/L2 dedup & compact Diff-Window (`max_length=160`)**, **per-namespace Conditional-on-Hit CRC**, and **Detached `SemanticSingleflight` + `WriteAdmissionGuard`**, ED-KVM passes **66/66 Rust tests** and **7/7 `test_agent_deep.py` E2E scenarios**, cutting Stage-2 CPU INT8 P95 latency by **5.1x–5.5x** (`142.05 ms` EN / `124.51 ms` ZH) and Stage-2 RSS by **64.5%** (`971.5 MB`) while achieving **97.58% EN** and **100.00% ZH Hit-Only Precision**.

👉 **Full English Documentation**: [README.en.md](./README.en.md)
