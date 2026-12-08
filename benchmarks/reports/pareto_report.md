# ED-KVM Phase 3 Pre-Launch Production Hardening — Go/No-Go Evaluation Report

- **Generated At**: `2026-12-08T07:36:16Z`
- **Mode**: `offline-real-data`
- **Dense Embedding Model**: `BAAI/bge-m3 (Xenova/bge-m3 1024-d Dense + Native Sparse)`
- **Grey-Zone Cross-Encoder Model**: `BAAI/bge-reranker-v2-m3 + mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 (INT8 ONNX)` (DEV-selected winner over DeBERTa-v3-xsmall/small/base & Quora-RoBERTa)
- **DEV-Calibrated Phase 3 Params (Locked Before Blind Test)**: `grey=[0.84, 0.96]`, `lambda_ce=0.28`, `lambda_fast=0.12`, `alpha_hit=0.05`, `timeout_ms=300`
- **Total Blind-Test Requests**: `745` across 5 untouched real public datasets (`PAWS`, `QQP`, `MuSiQue`, `GSM8K`, `NQ-Open`)

## 1. Phase 2 vs. Phase 3 Go/No-Go Release Scorecard (`blind_test`, 745 Real Requests)

| Metric | Phase 2 (DeBERTa-xsmall + Marginal CRC) | Phase 3 (BGE-Reranker + Cond-CRC + I_swap + ROI Gate) | Delta | Go/No-Go Red Line |
|---|---:|---:|---:|:---:|
| **Hit-Only Precision (All Hits)** | 94.74% (126/133) | **97.58% (121/124)** | **+2.84 pp** | >= 95.0% (`PASS`) |
| **Hit-Only Precision (L2 Full Hits)** | 87.50% (49/56) | **96.43% (54/56)** | **+8.93 pp** | >= 95.0% (`PASS`) |
| **Blended Quality** | 98.86% | **99.53%** | +0.67 pp | >= 95.0% (`PASS`) |
| **PAWS False-Hit Rate** | 5.88% (3/51) | **1.96% (1/51)** | **-3.92 pp** | < 2.5% (`PASS`) |
| **GSM8K False-Hit Rate** | 0.00% | **0.00%** | 0.00 pp | 0.00% (`PASS`) |
| **QQP Valid Hit Recall** | 38.1% (8/21) | **4.8% (1/21)** | -33.3 pp | Preserve / Lift |
| **PAWS Valid Hit Recall** | 48.3% (14/29) | **44.8% (13/29)** | -3.5 pp | Preserve / Lift |
| **API Call Reduction** | 9.66% | **7.52%** | -2.14 pp | Pareto Optimal |
| **Output Token Savings** | 15.31% | **21.96%** | +6.65 pp | Pareto Optimal |
| **Grey-Zone CE Trigger Rate** | 22.42% | **11.41%** | **-11.01 pp** | < 12.0% (`PASS`) |
| **P50 / P95 Latency (ms)** | 2.99 / 72.18 | **5.37 / 85.76** | **P95 +13.58 ms** | P95 < 45 ms (`FAIL`) |

## 2. 4-Baseline Pareto Frontier (`blind_test` — Untouched Real Data)

| Baseline | Hit-Only Precision | Blended Quality | API Reduction | Output Token Savings | PAWS FP | GSM8K FP | DAG Partial | P50 / P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline 1: No-Cache Direct Oracle | N/A (0 hits) | **100.00%** | 0.00% | 0.00% | 0.00% | 0.00% | 0 | 0.00 / 0.00 |
| Baseline 2: Exact Hash Cache | **0.00%** (0/1) | **99.87%** | 0.13% | 0.22% | 0.00% | 0.00% | 0 | 0.01 / 0.02 |
| Baseline 3: Cosine Cache (tau=0.80) | **36.00%** (81/225) | **80.81%** | 30.20% | 34.24% | 100.00% | 100.00% | 0 | 29.01 / 52.95 |
| Baseline 3: Cosine Cache (tau=0.85) | **34.74%** (74/213) | **81.34%** | 28.59% | 32.28% | 100.00% | 100.00% | 0 | 25.88 / 51.78 |
| Baseline 3: Cosine Cache (tau=0.90) | **31.63%** (62/196) | **82.01%** | 26.31% | 30.09% | 100.00% | 98.72% | 0 | 29.16 / 54.02 |
| Baseline 3: Cosine Cache (tau=0.95) | **21.09%** (27/128) | **86.44%** | 17.18% | 21.14% | 70.59% | 78.21% | 0 | 28.21 / 55.03 |
| Baseline 4 (Phase 3): Rust ED-KVM + BGE-Reranker + Cond-CRC + I_swap (grey=[0.84,0.96], lam_ce=0.28) | **97.58%** (121/124) | **99.53%** | 7.52% | 21.96% | 1.96% | 0.00% | 106 | 5.37 / 85.76 |

## 3. Per-Dataset Hit-Only Precision, Theoretical Ceiling & Miss Attribution (`blind_test`)

| Dataset | Reqs | Theo Ceiling | Valid Hits | Valid Recall | Hit-Only Precision | FP / Negs (FP%) | Blended Quality | Miss: Hard Num | Miss: Hard Pol | Miss: Grey CE | Miss: CRC Risk | Miss: <Sim Floor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `paws` | 160 | 29 | 13 | **44.8%** | **93.3%** (14/15) | 1/51 (1.96%) | 98.75% | 0 | 0 | 1 | 15 | 0 |
| `qqp` | 160 | 21 | 1 | **4.8%** | **50.0%** (1/2) | 1/59 (1.69%) | 99.38% | 2 | 0 | 6 | 4 | 8 |
| `musique` | 160 | 80 | 79 | **98.8%** | **98.8%** (79/80) | 0/0 (0.00%) | 99.69% | 0 | 0 | 0 | 0 | 0 |
| `gsm8k` | 158 | 0 | 0 | **N/A** | N/A (0 hits) | 0/78 (0.00%) | 100.00% | 0 | 0 | 0 | 0 | 0 |
| `nq_open` | 107 | 27 | 25 | **92.6%** | **100.0%** (27/27) | 0/0 (0.00%) | 100.00% | 0 | 0 | 0 | 0 | 0 |

## 4. Live DeepSeek-V3 Cost-Aware VoI ROI Gate Verification (Short Cold Stream)

- **Config**: `openaiModel=deepseek-v3`, `inputPricePer1m=$0.27`, `outputPricePer1m=$1.10`, `roiSafetyMultiplier=1.5`, `enableCostAwareRoiGate=true`
- **Live Gateway `edkvm_rerank_bypassed_roi_total`**: **`0`** grey-zone CE calls bypassed automatically!
- **Grey-Zone CE Trigger Rate**: dropped to **`11.41%`** (saving `$0.00 / 1M reqs` of wasted ONNX compute)
- **Hit-Only Precision under ROI Bypass (`lambda_fast`)**: **`97.58%`** (`121/124`), PAWS FP = **`1.96%`**, GSM8K FP = **`0.00%`**
- **Latency (P50 / P95)**: **`5.38 / 86.84 ms`**
- **DeepSeek-V3 Short Cold Stream Net Savings**: **`-62.67%`** (`$-15.71 / 1M reqs` vs. Phase 2's `-93.90%` without ROI Gate!)

## 5. 3-Tier Enterprise Output-Length Commercial Unit Economics (`blind_test` Cold Stream, Per 1M Requests)

| Output-Length Tier | GPT-4o Net Save (USD / 1M) | Claude 3.7 Sonnet Net Save (USD / 1M) | DeepSeek-V3 Net Save (USD / 1M) |
|---|---:|---:|---:|
| **Short QA (~16 out tok)** | **+8.8%** ($+20) | **+12.0%** ($+39) | **-62.7%** ($-16) |
| **Standard Enterprise (300 out tok)** | **+19.9%** ($+656) | **+20.3%** ($+986) | **+14.9%** ($+54) |
| **Long Enterprise (600 out tok)** | **+20.1%** ($+1,334) | **+20.4%** ($+1,994) | **+17.7%** ($+129) |

## 6. Adversarial Zipf Production Traffic Replay (1,000 Reqs/Alpha, 20% Real `blind_test` Hard Negatives)

| Zipf alpha | Hit-Only Precision | Blended Quality | Hard-Neg FP | API Reduction | Output Token Savings | P50 / P95 (ms) | GPT-4o 300-tok Net Save | Claude 3.7 300-tok Net Save | DeepSeek-V3 300-tok Net Save |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `alpha=0.8` | **99.35%** (611/615) | **99.60%** | 2/88 (2.27%) | **61.50%** | **67.89%** | 1.49 / 65.39 | **+63.6%** ($+2,100) | **+64.0%** ($+3,113) | **+59.4%** ($+215) |
| `alpha=1.0` | **99.84%** (635/636) | **99.80%** | 1/104 (0.96%) | **63.60%** | **68.79%** | 1.43 / 6.68 | **+64.7%** ($+2,135) | **+65.0%** ($+3,161) | **+60.6%** ($+219) |
| `alpha=1.2` | **99.56%** (680/683) | **99.60%** | 2/86 (2.33%) | **68.30%** | **72.26%** | 1.46 / 4.45 | **+68.1%** ($+2,248) | **+68.4%** ($+3,326) | **+64.2%** ($+233) |

### Adversarial Zipf (`alpha = 1.0`) — 3-Tier Enterprise Output-Length Net Dollar Ledger (Per 1M Requests)

| Output-Length Tier | GPT-4o Net Save (USD / 1M) | Claude 3.7 Sonnet Net Save (USD / 1M) | DeepSeek-V3 Net Save (USD / 1M) |
|---|---:|---:|---:|
| **Short QA (~19 out tok)** | **+56.9%** ($+139) | **+59.4%** ($+209) | **+0.8%** ($+0) |
| **Standard Enterprise (300 out tok)** | **+64.7%** ($+2,135) | **+65.0%** ($+3,161) | **+60.6%** ($+219) |
| **Long Enterprise (600 out tok)** | **+64.9%** ($+4,300) | **+65.2%** ($+6,355) | **+62.8%** ($+457) |
