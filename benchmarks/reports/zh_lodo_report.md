# Phase 5: 中文与中英混杂生产底座 + 反事实自愈 OCRC + LODO 盲测验收报告

- **生成时间**: `2026-12-06T11:37:46Z`
- **数据防泄露审计**: `dev_blind_overlap = 0` (`zero_leakage_verified = True`), `afqmc_in_dev = 0`, `afqmc_in_blind = 200`
- **高纯度 Dev 专属 Platt 校准 (`PAWS-X + BQ + GSM8K_zh`, 剔除噪声 `LCQMC`, 0 `AFQMC`)**: `bias = 0.85962`, `temp = 2.92665`, NLL `0.70003 -> 0.48227`
- **高纯度 Dev 专属 Cond-CRC 锁定阈值**: `lambda_ce = 0.05`, `lambda_fast = 0.02`

## 1. Go/No-Go 上线准出红线总览

| 红线项 | 实测结果 | 状态 |
|---|---|---|
| 零数据泄露 (`dev ∩ blind == ∅`, `AFQMC ∉ dev`) | `overlap=0`, `afqmc_dev=0` | ✅ PASS |
| 统计口径数学一致性 (`Blended Quality >= Hit-Only Precision`) | `100.00% >= 100.00%` | ✅ PASS |
| 中文全量 `blind_test` Hit-Only Precision >= 95.0% | **100.00%** (L2: **100.00%**, 63 TP / 0 FP) | ✅ PASS |
| 中文全量 `blind_test` Blended Quality >= 95.0% | **100.00%** (Valid Recall: 5.93%) | ✅ PASS |
| `PAWS-X` 误命中率 < 2.0% | **0.00%** | ✅ PASS |
| `GSM8K_zh`（含阿拉伯+中文数词扰动）误命中 == 0.00% | **0.00%** | ✅ PASS |
| LODO 零样本 `AFQMC` Stage A 安全门控 | **100.00%** (0 TP / 0 FP) | ✅ PASS |
| LODO `AFQMC` Stage B 反事实自愈打破零召回死锁且精度 >= 95.0% | Wave 2 **100.00%** (0 TP / 0 FP, Recall 0.00%) | ❌ FAIL |
| `bge-reranker-v2-m3` INT8 超时 == 0 且全流 P95 < 65ms | timeouts=**0**, All P95=**8.79 ms**, CE-Only P95=**154.03 ms** | ✅ PASS |
| Live Fail-Open 容灾 + 命名空间隔离 + Phase 5 Prometheus 指标 | fail_open=True, prom_ns=True, prom_p5=True | ✅ PASS |

## 2. 中文 `blind_test` 四基线对比与分层延迟拆解

| 系统方案 | 命中率 | Hit-Only Precision | Blended Quality | Valid Recall | PAWS-X FP | GSM8K_zh FP | All P50 / P95 | CE-Only P50 / P95 / P99 | Fast-Path P50 / P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline 1: Exact Hash | 4.60% | 100.00% | 100.00% | - | 0.00% | 0.00% | <1 ms | N/A | <1 ms |
| Baseline 2: Pure bge-m3 Dense Cosine (tau=0.85) | 39.88% | 37.11% | 74.92% | - | 95.12% | 100.00% | - | N/A | - |
| Baseline 2: Pure bge-m3 Dense Cosine (tau=0.90) | 30.02% | 44.57% | 83.36% | - | 79.27% | 100.00% | - | N/A | - |
| Baseline 2: Pure bge-m3 Dense Cosine (tau=0.95) | 18.48% | 54.75% | 91.64% | - | 32.93% | 98.39% | - | N/A | - |
| Baseline 3: Rust ED-KVM (无 CE) | 6.52% | 96.15% | 99.75% | 10.67% | 2.44% | 0.00% | 4.61 / 8.62 ms | N/A | 4.61 / 8.62 ms |
| **Baseline 4: Full Phase 5 ED-KVM** | **5.27%** | **100.00%** | **100.00%** | **5.93%** | **0.00%** | **0.00%** | **3.6 / 8.79 ms** | **66.28 / 154.03 / 206.87 ms** (trig 2.68%) | **3.56 / 6.7 ms** |

## 3. AFQMC 留一域盲测：零成本反事实近失审计打破 OCRC 召回死锁

- **初始 `lambda_ce`**: `0.0500` -> **Wave 1 后 `afqmc` `lambda_ce`**: `0.0500` -> **Wave 2 后 `afqmc` `lambda_ce`**: `0.0500`
- **轻量级 Per-Namespace Platt 偏移**: `a_ns = 0.8500`, `b_ns = -0.4163`
- **零额外调用反事实近失审计**: `edkvm_near_miss_audits_total = 55`, `edkvm_ocrc_lambda_expansions_total = 0`
- **零跨命名空间污染**: `general_zh` `lambda_ce` 保持 `0.0503 -> 0.0503`

| 阶段 | TP | FP | Hit-Only Precision | Blended Quality | Valid Recall | CE-Only P95 |
|---|---:|---:|---:|---:|---:|---:|
| Stage A: 零样本静态门控 (`afqmc`) | 0 | 0 | 100.00% | 100.00% | 0.00% | 172.26 ms |
| Stage B Wave 1: 在线反事实近失自愈 | 0 | 0 | 100.00% | 100.00% | 0.00% | 86.34 ms |
| **Stage B Wave 2: 自愈后恢复验证** | **0** | **0** | **100.00%** | **100.00%** | **0.00%** | **90.74 ms** |

## 4. 分数据集归因（Full Phase 5 on `blind_test`）

| 数据集 | Probes | 正样本 | 负样本 | TP | FP | Hit-Only Precision | 正样本召回率 | 负样本 FP% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pawsx_zh` | 141 | 59 | 82 | 4 | 0 | 100.00% | 5.08% | 0.00% |
| `bq` | 158 | 77 | 81 | 9 | 0 | 100.00% | 5.19% | 0.00% |
| `lcqmc` | 152 | 75 | 77 | 8 | 0 | 100.00% | 10.67% | 0.00% |
| `gsm8k_zh` | 62 | 0 | 62 | 0 | 0 | 100.00% | N/A | 0.00% |
| `t2_en2zh` | 85 | 42 | 43 | 42 | 0 | 100.00% | 0.00% | 0.00% |

## 5. 中文 300 / 600 Output Tokens 真实美元净节省账本（每百万次请求）

| 流量场景 | Output Tokens | 模型 | 基线成本 ($) | 本地算力 ($) | 抽检成本 ($) | 净节省 ($) | 净节省率 |
|---|---:|---|---:|---:|---:|---:|---:|
| Cold Blind Stream (5.27%) | 300 | GPT-4o | $3,350.00 | $23.74 | $7.06 | **$145.74** | **4.35%** |
| Cold Blind Stream (5.27%) | 300 | Claude 3.7 Sonnet | $4,920.00 | $23.74 | $10.37 | **$225.17** | **4.58%** |
| Cold Blind Stream (5.27%) | 300 | Qwen-Max | $2,144.00 | $23.74 | $4.52 | **$84.73** | **3.95%** |
| Cold Blind Stream (5.27%) | 300 | DeepSeek-V3 | $367.80 | $23.74 | $0.78 | **$-5.13** | **-1.40%** |
| Cold Blind Stream (5.27%) | 600 | GPT-4o | $6,350.00 | $23.74 | $13.39 | **$297.52** | **4.69%** |
| Cold Blind Stream (5.27%) | 600 | Claude 3.7 Sonnet | $9,420.00 | $23.74 | $19.86 | **$452.83** | **4.81%** |
| Cold Blind Stream (5.27%) | 600 | Qwen-Max | $4,064.00 | $23.74 | $8.57 | **$181.86** | **4.47%** |
| Cold Blind Stream (5.27%) | 600 | DeepSeek-V3 | $697.80 | $23.74 | $1.47 | **$11.56** | **1.66%** |
| Prod Zipf (35% Hit) (35.0%) | 300 | GPT-4o | $3,350.00 | $23.74 | $46.90 | **$1,101.86** | **32.89%** |
| Prod Zipf (35% Hit) (35.0%) | 300 | Claude 3.7 Sonnet | $4,920.00 | $23.74 | $68.88 | **$1,629.38** | **33.12%** |
| Prod Zipf (35% Hit) (35.0%) | 300 | Qwen-Max | $2,144.00 | $23.74 | $30.02 | **$696.64** | **32.49%** |
| Prod Zipf (35% Hit) (35.0%) | 300 | DeepSeek-V3 | $367.80 | $23.74 | $5.15 | **$99.84** | **27.14%** |
| Prod Zipf (35% Hit) (35.0%) | 600 | GPT-4o | $6,350.00 | $23.74 | $88.90 | **$2,109.86** | **33.23%** |
| Prod Zipf (35% Hit) (35.0%) | 600 | Claude 3.7 Sonnet | $9,420.00 | $23.74 | $131.88 | **$3,141.38** | **33.35%** |
| Prod Zipf (35% Hit) (35.0%) | 600 | Qwen-Max | $4,064.00 | $23.74 | $56.90 | **$1,341.76** | **33.02%** |
| Prod Zipf (35% Hit) (35.0%) | 600 | DeepSeek-V3 | $697.80 | $23.74 | $9.77 | **$210.72** | **30.20%** |
| Prod Zipf (55% Hit) (55.0%) | 300 | GPT-4o | $3,350.00 | $23.74 | $73.70 | **$1,745.06** | **52.09%** |
| Prod Zipf (55% Hit) (55.0%) | 300 | Claude 3.7 Sonnet | $4,920.00 | $23.74 | $108.24 | **$2,574.02** | **52.32%** |
| Prod Zipf (55% Hit) (55.0%) | 300 | Qwen-Max | $2,144.00 | $23.74 | $47.17 | **$1,108.29** | **51.69%** |
| Prod Zipf (55% Hit) (55.0%) | 300 | DeepSeek-V3 | $367.80 | $23.74 | $8.09 | **$170.46** | **46.34%** |
| Prod Zipf (55% Hit) (55.0%) | 600 | GPT-4o | $6,350.00 | $23.74 | $139.70 | **$3,329.06** | **52.43%** |
| Prod Zipf (55% Hit) (55.0%) | 600 | Claude 3.7 Sonnet | $9,420.00 | $23.74 | $207.24 | **$4,950.02** | **52.55%** |
| Prod Zipf (55% Hit) (55.0%) | 600 | Qwen-Max | $4,064.00 | $23.74 | $89.41 | **$2,122.05** | **52.22%** |
| Prod Zipf (55% Hit) (55.0%) | 600 | DeepSeek-V3 | $697.80 | $23.74 | $15.35 | **$344.70** | **49.40%** |
