# ED-KVM Production Gateway — Real Public-Dataset Anti-Overfitting Pareto Benchmark Report

- **Generated At**: `2026-12-05T05:04:48Z`
- **Mode**: `offline-real-data`
- **Embedding Model**: `BAAI/bge-small-en-v1.5 (Xenova/bge-small-en-v1.5)` (real 384-d Transformer via `/v1/embeddings`)
- **DEV-Calibrated ED-KVM Threshold**: `0.9` (strictly locked before `blind_test`)
- **Total Blind-Test Requests**: `745` across 5 real public datasets (`PAWS`, `QQP`, `MuSiQue`, `GSM8K`, `NQ-Open`)

## 4-Baseline Pareto Comparison (`blind_test` — Untouched Real Data)

| Baseline | Blind Quality | >=94.5% Red Line | API Call Reduction | Output Token Savings | PAWS False-Hit | GSM8K False-Hit | DAG Partial Hits | P50 / P95 (ms) |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|
| Baseline 1: No-Cache Direct Oracle | **100.00%** | PASS | 0.00% | 0.00% | 0.00% | 0.00% | 0 | 0.00 / 0.00 |
| Baseline 2: Exact Hash Cache | **99.87%** | PASS | 0.13% | 0.22% | 0.00% | 0.00% | 0 | 0.01 / 0.02 |
| Baseline 3: Cosine Cache (tau=0.80) | **75.64%** | FAIL | 39.33% | 39.33% | 100.00% | 100.00% | 0 | 18.06 / 35.06 |
| Baseline 3: Cosine Cache (tau=0.85) | **78.59%** | FAIL | 33.69% | 35.75% | 100.00% | 100.00% | 0 | 9.14 / 16.70 |
| Baseline 3: Cosine Cache (tau=0.90) | **81.34%** | FAIL | 27.92% | 31.26% | 100.00% | 100.00% | 0 | 10.06 / 18.56 |
| Baseline 3: Cosine Cache (tau=0.95) | **83.36%** | FAIL | 21.88% | 26.13% | 92.16% | 93.59% | 0 | 11.03 / 19.78 |
| Baseline 4: Rust ED-KVM Engine (tau=0.90) | **99.13%** | PASS | 8.99% | 14.88% | 1.96% | 0.00% | 80 | 2.46 / 13.11 |

## Rust ED-KVM Per-Dataset Breakdown (`blind_test`)

| Dataset | Requests | Blind Quality | Full L2 Hits | DAG Partial Hits | Adversarial False-Hit Rate |
|---|---:|---:|---:|---:|---:|
| `paws` | 160 | 98.75% | 17 | 0 | 1.96% |
| `qqp` | 160 | 97.50% | 8 | 1 | 6.78% |
| `musique` | 160 | 99.69% | 15 | 79 | 0.00% |
| `gsm8k` | 158 | 100.00% | 0 | 0 | 0.00% |
| `nq_open` | 107 | 100.00% | 27 | 0 | 0.00% |

## Production Mechanisms Verified Live Over HTTP
- **Complex-Symbolic Guard Rejections** (PAWS role swaps / GSM8K numeric shifts / entity & interrogative clashes blocked): `165`
- **Semantic Singleflight 10-Way Concurrent Burst**: `10` concurrent uncached HTTP requests coalesced into `1` upstream call(s) (`9` Followers served with zero duplicate billing).
- **Causal Semantic DAG Partial Hits** (real MuSiQue multi-hop compound traffic): `80` compound queries partially satisfied from L2 shared pool.
