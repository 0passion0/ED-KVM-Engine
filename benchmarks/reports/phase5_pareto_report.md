# ED-KVM Phase 3 Pre-Launch Production Hardening — Go/No-Go Evaluation Report

- **Generated At**: `2026-12-06T00:42:19Z`
- **Mode**: `offline-real-data`
- **Dense Embedding Model**: `BAAI/bge-small-en-v1.5 (Xenova/bge-small-en-v1.5)`
- **Grey-Zone Cross-Encoder Model**: `Xenova/bge-reranker-base (INT8 ONNX, Platt bias=6.0, T=1.5)` (DEV-selected winner over DeBERTa-v3-xsmall/small/base & Quora-RoBERTa)
- **DEV-Calibrated Phase 3 Params (Locked Before Blind Test)**: `grey=[0.84, 0.95]`, `lambda_ce=0.14`, `lambda_fast=0.10`, `alpha_hit=0.05`, `timeout_ms=150`
- **Total Blind-Test Requests**: `745` across 5 untouched real public datasets (`PAWS`, `QQP`, `MuSiQue`, `GSM8K`, `NQ-Open`)

## 1. Phase 2 vs. Phase 3 Go/No-Go Release Scorecard (`blind_test`, 745 Real Requests)

| Metric | Phase 2 (DeBERTa-xsmall + Marginal CRC) | Phase 3 (BGE-Reranker + Cond-CRC + I_swap + ROI Gate) | Delta | Go/No-Go Red Line |
|---|---:|---:|---:|:---:|
| **Hit-Only Precision (All Hits)** | 94.74% (126/133) | **96.88% (124/128)** | **+2.14 pp** | >= 95.0% (`PASS`) |
| **Hit-Only Precision (L2 Full Hits)** | 87.50% (49/56) | **96.67% (58/60)** | **+9.17 pp** | >= 95.0% (`PASS`) |
| **Blended Quality** | 98.86% | **99.40%** | +0.54 pp | >= 95.0% (`PASS`) |
| **PAWS False-Hit Rate** | 5.88% (3/51) | **0.00% (0/51)** | **-5.88 pp** | < 2.5% (`PASS`) |
| **GSM8K False-Hit Rate** | 0.00% | **0.00%** | 0.00 pp | 0.00% (`PASS`) |
| **QQP Valid Hit Recall** | 38.1% (8/21) | **23.8% (5/21)** | -14.3 pp | Preserve / Lift |
| **PAWS Valid Hit Recall** | 48.3% (14/29) | **37.9% (11/29)** | -10.3 pp | Preserve / Lift |
| **API Call Reduction** | 9.66% | **8.05%** | -1.61 pp | Pareto Optimal |
| **Output Token Savings** | 15.31% | **12.96%** | -2.35 pp | Pareto Optimal |
| **Grey-Zone CE Trigger Rate** | 22.42% | **12.75%** | **-9.67 pp** | < 12.0% (`WARN`) |
| **P50 / P95 Latency (ms)** | 2.99 / 72.18 | **2.67 / 39.88** | **P95 -32.30 ms** | P95 < 45 ms (`PASS`) |

## 2. 4-Baseline Pareto Frontier (`blind_test` — Untouched Real Data)

| Baseline | Hit-Only Precision | Blended Quality | API Reduction | Output Token Savings | PAWS FP | GSM8K FP | DAG Partial | P50 / P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline 1: No-Cache Direct Oracle | N/A (0 hits) | **100.00%** | 0.00% | 0.00% | 0.00% | 0.00% | 0 | 0.00 / 0.00 |
| Baseline 2: Exact Hash Cache | **0.00%** (0/1) | **99.87%** | 0.13% | 0.22% | 0.00% | 0.00% | 0 | 0.01 / 0.02 |
| Baseline 3: Cosine Cache (tau=0.80) | **26.96%** (79/293) | **75.64%** | 39.33% | 39.33% | 100.00% | 100.00% | 0 | 19.06 / 35.80 |
| Baseline 3: Cosine Cache (tau=0.85) | **30.68%** (77/251) | **78.59%** | 33.69% | 35.75% | 100.00% | 100.00% | 0 | 9.03 / 17.48 |
| Baseline 3: Cosine Cache (tau=0.90) | **31.73%** (66/208) | **81.34%** | 27.92% | 31.26% | 100.00% | 100.00% | 0 | 10.35 / 19.02 |
| Baseline 3: Cosine Cache (tau=0.95) | **23.93%** (39/163) | **83.36%** | 21.88% | 26.13% | 92.16% | 93.59% | 0 | 10.83 / 20.95 |
| Baseline 4 (Phase 3): Rust ED-KVM + BGE-Reranker + Cond-CRC + I_swap (grey=[0.84,0.95], lam_ce=0.14) | **96.88%** (124/128) | **99.40%** | 8.05% | 12.96% | 0.00% | 0.00% | 81 | 2.67 / 39.88 |

## 3. Per-Dataset Hit-Only Precision, Theoretical Ceiling & Miss Attribution (`blind_test`)

| Dataset | Reqs | Theo Ceiling | Valid Hits | Valid Recall | Hit-Only Precision | FP / Negs (FP%) | Blended Quality | Miss: Hard Num | Miss: Hard Pol | Miss: Grey CE | Miss: CRC Risk | Miss: <Sim Floor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `paws` | 160 | 29 | 11 | **37.9%** | **100.0%** (12/12) | 0/51 (0.00%) | 99.38% | 1 | 0 | 6 | 11 | 0 |
| `qqp` | 160 | 21 | 5 | **23.8%** | **62.5%** (5/8) | 3/59 (5.08%) | 98.12% | 4 | 0 | 4 | 1 | 5 |
| `musique` | 160 | 80 | 79 | **98.8%** | **98.8%** (80/81) | 0/0 (0.00%) | 99.69% | 0 | 0 | 0 | 0 | 0 |
| `gsm8k` | 158 | 0 | 0 | **N/A** | N/A (0 hits) | 0/78 (0.00%) | 100.00% | 0 | 0 | 0 | 0 | 0 |
| `nq_open` | 107 | 27 | 27 | **100.0%** | **100.0%** (27/27) | 0/0 (0.00%) | 100.00% | 0 | 0 | 0 | 0 | 0 |

## 4. Live DeepSeek-V3 Cost-Aware VoI ROI Gate Verification (Short Cold Stream)

- **Config**: `openaiModel=deepseek-v3`, `inputPricePer1m=$0.27`, `outputPricePer1m=$1.10`, `roiSafetyMultiplier=1.5`, `enableCostAwareRoiGate=true`
- **Live Gateway `edkvm_rerank_bypassed_roi_total`**: **`111`** grey-zone CE calls bypassed automatically!
- **Grey-Zone CE Trigger Rate**: dropped to **`0.00%`** (saving `$5.74 / 1M reqs` of wasted ONNX compute)
- **Hit-Only Precision under ROI Bypass (`lambda_fast`)**: **`97.44%`** (`114/117`), PAWS FP = **`0.00%`**, GSM8K FP = **`0.00%`**
- **Latency (P50 / P95)**: **`1.51 / 2.08 ms`**
- **DeepSeek-V3 Short Cold Stream Net Savings**: **`-54.65%`** (`$-12.68 / 1M reqs` vs. Phase 2's `-93.90%` without ROI Gate!)

## 5. 3-Tier Enterprise Output-Length Commercial Unit Economics (`blind_test` Cold Stream, Per 1M Requests)

| Output-Length Tier | GPT-4o Net Save (USD / 1M) | Claude 3.7 Sonnet Net Save (USD / 1M) | DeepSeek-V3 Net Save (USD / 1M) |
|---|---:|---:|---:|
| **Short QA (~14 out tok)** | **+1.7%** ($+4) | **+4.7%** ($+14) | **-53.2%** ($-12) |
| **Standard Enterprise (300 out tok)** | **+11.7%** ($+386) | **+12.0%** ($+581) | **+6.6%** ($+24) |
| **Long Enterprise (600 out tok)** | **+12.0%** ($+795) | **+12.2%** ($+1,186) | **+9.5%** ($+69) |

## 6. Adversarial Zipf Production Traffic Replay (1,000 Reqs/Alpha, 20% Real `blind_test` Hard Negatives)

| Zipf alpha | Hit-Only Precision | Blended Quality | Hard-Neg FP | API Reduction | Output Token Savings | P50 / P95 (ms) | GPT-4o 300-tok Net Save | Claude 3.7 300-tok Net Save | DeepSeek-V3 300-tok Net Save |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `alpha=0.8` | **99.35%** (616/620) | **99.50%** | 3/88 (3.41%) | **62.00%** | **66.10%** | 1.22 / 23.43 | **+62.0%** ($+2,046) | **+62.4%** ($+3,031) | **+57.5%** ($+208) |
| `alpha=1.0` | **99.53%** (640/643) | **99.50%** | 4/104 (3.85%) | **64.30%** | **68.76%** | 1.17 / 17.83 | **+64.6%** ($+2,133) | **+65.0%** ($+3,159) | **+60.2%** ($+218) |
| `alpha=1.2` | **99.56%** (685/688) | **99.50%** | 3/86 (3.49%) | **68.80%** | **72.56%** | 1.12 / 17.17 | **+68.3%** ($+2,255) | **+68.7%** ($+3,338) | **+64.0%** ($+232) |

### Adversarial Zipf (`alpha = 1.0`) — 3-Tier Enterprise Output-Length Net Dollar Ledger (Per 1M Requests)

| Output-Length Tier | GPT-4o Net Save (USD / 1M) | Claude 3.7 Sonnet Net Save (USD / 1M) | DeepSeek-V3 Net Save (USD / 1M) |
|---|---:|---:|---:|
| **Short QA (~19 out tok)** | **+56.3%** ($+135) | **+59.0%** ($+204) | **-5.0%** ($-1) |
| **Standard Enterprise (300 out tok)** | **+64.6%** ($+2,133) | **+65.0%** ($+3,159) | **+60.2%** ($+218) |
| **Long Enterprise (600 out tok)** | **+64.9%** ($+4,298) | **+65.2%** ($+6,353) | **+62.7%** ($+456) |
