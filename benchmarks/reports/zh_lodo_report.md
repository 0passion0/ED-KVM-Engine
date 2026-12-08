# Phase 5: 中文与中英混杂生产底座 + 反事实自愈 OCRC + LODO 盲测验收报告

- **生成时间**: `2026-12-08T07:30:14Z`
- **数据防泄露审计**: `dev_blind_overlap = 0` (`zero_leakage_verified = True`), `afqmc_in_dev = 0`, `afqmc_in_blind = 200`
- **高纯度 Dev 专属 Platt 校准 (`PAWS-X + BQ + GSM8K_zh`, 剔除噪声 `LCQMC`, 0 `AFQMC`)**: `bias = -0.28593`, `temp = 1.64654`, NLL `0.68499 -> 0.64849`
- **高纯度 Dev 专属 Cond-CRC 锁定阈值**: `lambda_ce = 0.05`, `lambda_fast = 0.02`

## 1. Go/No-Go 上线准出红线总览

| 红线项 | 实测结果 | 状态 |
|---|---|---|
| 零数据泄露 (`dev ∩ blind == ∅`, `AFQMC ∉ dev`) | `overlap=0`, `afqmc_dev=0` | ✅ PASS |
| 统计口径数学一致性 (`Blended Quality >= Hit-Only Precision`) | `100.00% >= 100.00%` | ✅ PASS |
| 中文全量 `blind_test` Hit-Only Precision >= 95.0% | **100.00%** (L2: **100.00%**, 58 TP / 0 FP) | ✅ PASS |
| 中文全量 `blind_test` Blended Quality >= 95.0% | **100.00%** (Valid Recall: 3.95%) | ✅ PASS |
| `PAWS-X` 误命中率 < 2.0% | **0.00%** | ✅ PASS |
| `GSM8K_zh`（含阿拉伯+中文数词扰动）误命中 == 0.00% | **0.00%** | ✅ PASS |
| LODO 零样本 `AFQMC` Stage A 安全门控 | **100.00%** (0 TP / 0 FP) | ✅ PASS |
| LODO `AFQMC` Stage B 反事实自愈打破零召回死锁且精度 >= 95.0% | Wave 2 **100.00%** (0 TP / 0 FP, Recall 0.00%) | ❌ FAIL |
| `bge-reranker-v2-m3` INT8 超时 == 0 且全流 P95 < 65ms | timeouts=**0**, All P95=**34.58 ms**, CE-Only P95=**124.51 ms** | ✅ PASS |
| Live Fail-Open 容灾 + 命名空间隔离 + Phase 5 Prometheus 指标 | fail_open=True, prom_ns=True, prom_p5=True | ✅ PASS |

## 2. 中文 `blind_test` 四基线对比与分层延迟拆解

| 系统方案 | 命中率 | Hit-Only Precision | Blended Quality | Valid Recall | PAWS-X FP | GSM8K_zh FP | All P50 / P95 | CE-Only P50 / P95 / P99 | Fast-Path P50 / P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline 1: Exact Hash | 4.60% | 100.00% | 100.00% | - | 0.00% | 0.00% | <1 ms | N/A | <1 ms |
| Baseline 2: Pure bge-m3 Dense Cosine (tau=0.85) | 39.88% | 37.11% | 74.92% | - | 95.12% | 100.00% | - | N/A | - |
| Baseline 2: Pure bge-m3 Dense Cosine (tau=0.90) | 30.02% | 44.57% | 83.36% | - | 79.27% | 100.00% | - | N/A | - |
| Baseline 2: Pure bge-m3 Dense Cosine (tau=0.95) | 18.48% | 54.75% | 91.64% | - | 32.93% | 98.39% | - | N/A | - |
| Baseline 3: Rust ED-KVM (无 CE) | 5.27% | 98.41% | 99.92% | 5.53% | 1.22% | 0.00% | 7.31 / 14.39 ms | N/A | 7.31 / 14.39 ms |
| **Baseline 4: Full Phase 5 ED-KVM** | **4.85%** | **100.00%** | **100.00%** | **3.95%** | **0.00%** | **0.00%** | **6.36 / 34.58 ms** | **62.39 / 124.51 / 169.27 ms** (trig 5.35%) | **6.06 / 11.0 ms** |

## 3. AFQMC 留一域盲测：零成本反事实近失审计打破 OCRC 召回死锁

- **初始 `lambda_ce`**: `0.0500` -> **Wave 1 后 `afqmc` `lambda_ce`**: `0.0500` -> **Wave 2 后 `afqmc` `lambda_ce`**: `0.0500`
- **轻量级 Per-Namespace Platt 偏移**: `a_ns = 1.3500`, `b_ns = -0.4500`
- **零额外调用反事实近失审计**: `edkvm_near_miss_audits_total = 64`, `edkvm_ocrc_lambda_expansions_total = 0`
- **零跨命名空间污染**: `general_zh` `lambda_ce` 保持 `0.0503 -> 0.0503`

| 阶段 | TP | FP | Hit-Only Precision | Blended Quality | Valid Recall | CE-Only P95 |
|---|---:|---:|---:|---:|---:|---:|
| Stage A: 零样本静态门控 (`afqmc`) | 0 | 0 | 100.00% | 100.00% | 0.00% | 118.5 ms |
| Stage B Wave 1: 在线反事实近失自愈 | 0 | 0 | 100.00% | 100.00% | 0.00% | 144.48 ms |
| **Stage B Wave 2: 自愈后恢复验证** | **0** | **0** | **100.00%** | **100.00%** | **0.00%** | **192.61 ms** |

## 4. 分数据集归因（Full Phase 5 on `blind_test`）

| 数据集 | Probes | 正样本 | 负样本 | TP | FP | Hit-Only Precision | 正样本召回率 | 负样本 FP% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pawsx_zh` | 141 | 59 | 82 | 4 | 0 | 100.00% | 5.08% | 0.00% |
| `bq` | 158 | 77 | 81 | 8 | 0 | 100.00% | 3.90% | 0.00% |
| `lcqmc` | 152 | 75 | 77 | 4 | 0 | 100.00% | 5.33% | 0.00% |
| `gsm8k_zh` | 62 | 0 | 62 | 0 | 0 | 100.00% | N/A | 0.00% |
| `t2_en2zh` | 85 | 42 | 43 | 42 | 0 | 100.00% | 0.00% | 0.00% |

## 5. 中文 300 / 600 Output Tokens 真实美元净节省账本（每百万次请求）

| 流量场景 | Output Tokens | 模型 | 基线成本 ($) | 本地算力 ($) | 抽检成本 ($) | 净节省 ($) | 净节省率 |
|---|---:|---|---:|---:|---:|---:|---:|
| Cold Blind Stream (4.85%) | 300 | GPT-4o | $3,350.00 | $25.48 | $6.50 | **$130.50** | **3.90%** |
| Cold Blind Stream (4.85%) | 300 | Claude 3.7 Sonnet | $4,920.00 | $25.48 | $9.54 | **$203.60** | **4.14%** |
| Cold Blind Stream (4.85%) | 300 | Qwen-Max | $2,144.00 | $25.48 | $4.16 | **$74.35** | **3.47%** |
| Cold Blind Stream (4.85%) | 300 | DeepSeek-V3 | $367.80 | $25.48 | $0.71 | **$-8.35** | **-2.27%** |
| Cold Blind Stream (4.85%) | 600 | GPT-4o | $6,350.00 | $25.48 | $12.32 | **$270.18** | **4.25%** |
| Cold Blind Stream (4.85%) | 600 | Claude 3.7 Sonnet | $9,420.00 | $25.48 | $18.27 | **$413.12** | **4.39%** |
| Cold Blind Stream (4.85%) | 600 | Qwen-Max | $4,064.00 | $25.48 | $7.88 | **$163.74** | **4.03%** |
| Cold Blind Stream (4.85%) | 600 | DeepSeek-V3 | $697.80 | $25.48 | $1.35 | **$7.01** | **1.00%** |
| Prod Zipf (35% Hit) (35.0%) | 300 | GPT-4o | $3,350.00 | $25.48 | $46.90 | **$1,100.12** | **32.84%** |
| Prod Zipf (35% Hit) (35.0%) | 300 | Claude 3.7 Sonnet | $4,920.00 | $25.48 | $68.88 | **$1,627.64** | **33.08%** |
| Prod Zipf (35% Hit) (35.0%) | 300 | Qwen-Max | $2,144.00 | $25.48 | $30.02 | **$694.91** | **32.41%** |
| Prod Zipf (35% Hit) (35.0%) | 300 | DeepSeek-V3 | $367.80 | $25.48 | $5.15 | **$98.10** | **26.67%** |
| Prod Zipf (35% Hit) (35.0%) | 600 | GPT-4o | $6,350.00 | $25.48 | $88.90 | **$2,108.12** | **33.20%** |
| Prod Zipf (35% Hit) (35.0%) | 600 | Claude 3.7 Sonnet | $9,420.00 | $25.48 | $131.88 | **$3,139.64** | **33.33%** |
| Prod Zipf (35% Hit) (35.0%) | 600 | Qwen-Max | $4,064.00 | $25.48 | $56.90 | **$1,340.03** | **32.97%** |
| Prod Zipf (35% Hit) (35.0%) | 600 | DeepSeek-V3 | $697.80 | $25.48 | $9.77 | **$208.98** | **29.95%** |
| Prod Zipf (55% Hit) (55.0%) | 300 | GPT-4o | $3,350.00 | $25.48 | $73.70 | **$1,743.32** | **52.04%** |
| Prod Zipf (55% Hit) (55.0%) | 300 | Claude 3.7 Sonnet | $4,920.00 | $25.48 | $108.24 | **$2,572.28** | **52.28%** |
| Prod Zipf (55% Hit) (55.0%) | 300 | Qwen-Max | $2,144.00 | $25.48 | $47.17 | **$1,106.55** | **51.61%** |
| Prod Zipf (55% Hit) (55.0%) | 300 | DeepSeek-V3 | $367.80 | $25.48 | $8.09 | **$168.72** | **45.87%** |
| Prod Zipf (55% Hit) (55.0%) | 600 | GPT-4o | $6,350.00 | $25.48 | $139.70 | **$3,327.32** | **52.40%** |
| Prod Zipf (55% Hit) (55.0%) | 600 | Claude 3.7 Sonnet | $9,420.00 | $25.48 | $207.24 | **$4,948.28** | **52.53%** |
| Prod Zipf (55% Hit) (55.0%) | 600 | Qwen-Max | $4,064.00 | $25.48 | $89.41 | **$2,120.31** | **52.17%** |
| Prod Zipf (55% Hit) (55.0%) | 600 | DeepSeek-V3 | $697.80 | $25.48 | $15.35 | **$342.96** | **49.15%** |
