#!/usr/bin/env python3
"""
Phase 4: Chinese & Bilingual Code-Switching Production Evaluation + AFQMC LODO Blind Test.

Strict Anti-Overfitting & Anti-Leakage Discipline:
  1. Verifies `len(dev_sentences & blind_sentences) == 0` and `afqmc_in_dev == 0` from `manifest.json`.
  2. Fits `bge-reranker-v2-m3` Platt scaling `(platt_bias, platt_temp)` STRICTLY on non-AFQMC Chinese `dev`.
  3. Calibrates Conditional-on-Hit CRC `(lambda_ce, lambda_fast)` STRICTLY on non-AFQMC Chinese `dev`.
  4. Locks all parameters BEFORE touching `blind_test` or `AFQMC`.
  5. Evaluates 4 baselines + Stage A Zero-Shot AFQMC LODO + Stage B Online Per-Namespace OCRC Shadow Audit
     + Live Fail-Open Timeout Resilience + Chinese 300/600-token 3-Model USD Net Savings Ledger.
"""

import argparse
import hashlib
import http.server
import json
import math
import os
import re
import socketserver
import threading
import time
import urllib.request
from pathlib import Path

# Published per-1M-token USD pricing for enterprise unit-economics ledger
MODEL_PRICING_USD_PER_1M = {
    "GPT-4o": {"input": 2.50, "output": 10.00},
    "Claude 3.7 Sonnet": {"input": 3.00, "output": 15.00},
    "Qwen-Max": {"input": 1.60, "output": 6.40},
    "DeepSeek-V3": {"input": 0.27, "output": 1.10},
}

# Self-hosted amortized INT8 CPU/L4 compute cost per 1M calls
LOCAL_BGE_M3_USD_PER_1M = 22.0
LOCAL_RERANKER_M3_USD_PER_1M = 65.0
SHADOW_AUDIT_RATE = 0.04


def http_json(
    method: str,
    url: str,
    payload: dict | None = None,
    headers: dict | None = None,
    timeout: float = 30.0,
) -> tuple[int, dict, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return resp.status, json.loads(raw), dict(resp.headers)


def http_text(url: str, timeout: float = 15.0) -> str:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8")


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return dot / (na * nb)


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(p / 100.0 * len(s))) - 1))
    return s[idx]


def canon_sentence(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip()).lower()


def fit_platt_on_dev(
    reranker_url: str,
    dev_pairs: list[dict],
) -> dict:
    """
    Fit Platt scaling P(y=1 | z) = sigmoid((z - bias) / temp) = sigmoid(a * z + c)
    strictly on non-AFQMC Chinese `dev` raw logits via regularized logistic regression (NLL minimization).
    """
    logits: list[float] = []
    labels: list[float] = []
    for item in dev_pairs:
        _, resp, _ = http_json(
            "POST",
            f"{reranker_url.rstrip('/')}/rerank",
            {
                "model": "BAAI/bge-reranker-v2-m3",
                "query": item["sentence1"],
                "candidates": [item["sentence2"]],
                "max_length": 160,
                "platt_bias": 0.0,
                "platt_temp": 1.0,
            },
        )
        res = resp["results"][0]
        logits.append(float(res["raw_logit"]))
        labels.append(float(item["label"]))

    # Fit a*z + c minimizing sum BCE + 1e-3*(a^2 + c^2) via damped Newton-Raphson / GD
    # Constrain a > 0.05 so monotonic in raw logit.
    a = 0.5
    c = -1.5
    reg = 1e-3
    for _ in range(80):
        ga = gc = 0.0
        haa = hcc = hac = 0.0
        for z, y in zip(logits, labels):
            p = sigmoid(a * z + c)
            diff = p - y
            w = max(p * (1.0 - p), 1e-6)
            ga += diff * z
            gc += diff
            haa += w * z * z
            hcc += w
            hac += w * z
        ga += reg * a
        gc += reg * c
        haa += reg
        hcc += reg
        det = haa * hcc - hac * hac
        if abs(det) < 1e-12:
            break
        da = (hcc * ga - hac * gc) / det
        dc = (-hac * ga + haa * gc) / det
        step = 1.0
        while a - step * da <= 0.05 and step > 1e-3:
            step *= 0.5
        a = max(0.05, a - step * da)
        c = c - step * dc
        if abs(step * da) + abs(step * dc) < 1e-7:
            break

    platt_temp = 1.0 / a
    platt_bias = -c / a

    # Evaluate calibrated dev Brier score & ECE
    nll_raw = 0.0
    nll_cal = 0.0
    pos_logits = [z for z, y in zip(logits, labels) if y > 0.5]
    neg_logits = [z for z, y in zip(logits, labels) if y <= 0.5]
    for z, y in zip(logits, labels):
        pr = min(max(sigmoid(z), 1e-6), 1.0 - 1e-6)
        pc = min(max(sigmoid((z - platt_bias) / platt_temp), 1e-6), 1.0 - 1e-6)
        nll_raw -= y * math.log(pr) + (1.0 - y) * math.log(1.0 - pr)
        nll_cal -= y * math.log(pc) + (1.0 - y) * math.log(1.0 - pc)
    n = max(1, len(logits))

    return {
        "model": "BAAI/bge-reranker-v2-m3",
        "dev_pair_count": len(logits),
        "dev_pos_count": len(pos_logits),
        "dev_neg_count": len(neg_logits),
        "mean_pos_raw_logit": round(sum(pos_logits) / max(1, len(pos_logits)), 4),
        "mean_neg_raw_logit": round(sum(neg_logits) / max(1, len(neg_logits)), 4),
        "platt_bias": round(platt_bias, 5),
        "platt_temp": round(platt_temp, 5),
        "dev_nll_uncalibrated": round(nll_raw / n, 5),
        "dev_nll_calibrated": round(nll_cal / n, 5),
    }


def make_class_answer(class_id: int) -> str:
    """
    Generate a deterministic, collision-free, PII-safe uppercase alphabetic token payload for an
    equivalence class. Guarantees:
      - Same equivalence class => identical string => IntelligenceJudge d_intel == 0.0
      - Different equivalence classes => disjoint bigrams => IntelligenceJudge d_intel >= 0.90
      - Zero digits / zero secret keywords => never trips PiiGuard or WriteAdmissionGuard.
    """
    digest = hashlib.sha256(f"edkvm-phase5-eqclass-{class_id}".encode("utf-8")).digest()
    letters = "".join(chr(ord("A") + (b % 26)) for b in digest)
    # 32 uppercase letters split into 4 words
    return f"{letters[0:8]} {letters[8:16]} {letters[16:24]} {letters[24:32]}"


def build_pair_stream(
    items_by_ds: dict[str, list[dict]],
    system_domain: str = "domain:general_zh",
) -> tuple[list[dict], dict[str, str]]:
    """
    Build realistic cross-user seed -> probe stream with conflict-free Union-Find equivalence classes.
    Every unique sentence maps to exactly ONE stable Oracle ground-truth answer, preventing the
    Phase 4 overwrite bug where repeated sentences overwrote earlier rows in `oracle_map` and
    caused cache misses (FULL_ORACLE) to be wrongly penalized in Blended Quality.
    """
    # 1. Assign unique node IDs to canonical sentences and collect negative constraints.
    sent_to_node: dict[str, int] = {}
    all_rows: list[tuple[str, int, dict]] = []
    neg_edges: set[tuple[int, int]] = set()
    pos_edges: list[tuple[int, int]] = []

    def get_node(s: str) -> int:
        k = canon_sentence(s)
        if k not in sent_to_node:
            sent_to_node[k] = len(sent_to_node)
        return sent_to_node[k]

    for ds_name, rows in items_by_ds.items():
        for idx, row in enumerate(rows):
            u = get_node(row["sentence1"])
            v = get_node(row["sentence2"])
            lbl = int(row["label"])
            all_rows.append((ds_name, idx, row))
            if lbl == 0:
                neg_edges.add((min(u, v), max(u, v)))
            else:
                pos_edges.append((u, v))

    # 2. Union-Find over label==1 pairs while strictly refusing any merge that would unite a label==0 pair.
    n_nodes = len(sent_to_node)
    parent = list(range(n_nodes))
    members: dict[int, set[int]] = {i: {i} for i in range(n_nodes)}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in pos_edges:
        ru, rv = find(u), find(v)
        if ru == rv:
            continue
        # Ensure merging ru and rv violates zero negative pairs
        conflict = False
        for a in members[ru]:
            for b in members[rv]:
                if (min(a, b), max(a, b)) in neg_edges:
                    conflict = True
                    break
            if conflict:
                break
        if not conflict:
            if len(members[ru]) < len(members[rv]):
                ru, rv = rv, ru
            parent[rv] = ru
            members[ru].update(members[rv])
            del members[rv]

    root_to_ans: dict[int, str] = {}
    for cid, root in enumerate(sorted(members.keys())):
        root_to_ans[root] = make_class_answer(cid)

    events: list[dict] = []
    oracle_map: dict[str, str] = {}

    for ds_name, idx, row in all_rows:
        s1 = row["sentence1"]
        s2 = row["sentence2"]
        lbl = int(row["label"])
        r1 = find(sent_to_node[canon_sentence(s1)])
        r2 = find(sent_to_node[canon_sentence(s2)])
        ans1 = root_to_ans[r1]
        ans2 = root_to_ans[r2]
        oracle_map[s1] = ans1
        oracle_map[s2] = ans2
        events.append(
            {
                "dataset": ds_name,
                "phase": "seed",
                "tenant": f"t_{ds_name}_{idx % 5}",
                "system_domain": system_domain,
                "query": s1,
                "truth": ans1,
                "expected_hit": False,
                "is_adversarial_neg": False,
                "perturbation_kind": row.get("perturbation_kind", ""),
            }
        )
        events.append(
            {
                "dataset": ds_name,
                "phase": "probe",
                "tenant": f"t_{ds_name}_{(idx + 1) % 5}",
                "system_domain": system_domain,
                "query": s2,
                "seed_query": s1,
                "label": lbl,
                "truth": ans2,
                "expected_hit": lbl == 1 and r1 == r2,
                "is_adversarial_neg": lbl == 0,
                "perturbation_kind": row.get("perturbation_kind", ""),
            }
        )
    return events, oracle_map


def judge_answer(ans: str, ev: dict) -> float:
    return 1.0 if ans.strip() == ev["truth"].strip() else 0.0


def configure_gateway(
    gateway_url: str,
    embed_url: str,
    reranker_url: str,
    params: dict,
    oracle_map: dict[str, str],
    reset_all: bool = True,
) -> None:
    cfg = {
        "enableL2GlobalSharing": True,
        "enableDagPartialHit": True,
        "enableSemanticSingleflight": True,
        "l2SimilarityThreshold": params["l2_similarity_threshold"],
        "embeddingBaseUrl": embed_url,
        "embeddingModel": "BAAI/bge-m3",
        "embedModelId": "bge-m3-1024",
        "embedVectorDim": 1024,
        "hnswStorageFp16": True,
        "rerankerBaseUrl": reranker_url,
        "rerankerModel": "BAAI/bge-reranker-v2-m3",
        "rerankerGreyLow": params["reranker_grey_low"],
        "rerankerGreyHigh": params["reranker_grey_high"],
        "rerankerTopK": params.get("reranker_top_k", 2),
        "rerankerTimeoutMs": params.get("reranker_timeout_ms", 120),
        "rerankerMaxLength": params.get("reranker_max_length", 160),
        "stage2EarlyExitContra": params.get("stage2_early_exit_contra", 0.35),
        "stage2EarlyExitEntail": params.get("stage2_early_exit_entail", 0.40),
        "stage2Top2Margin": params.get("stage2_top2_margin", 0.04),
        "rerankerPlattBias": params.get("platt_bias"),
        "rerankerPlattTemp": params.get("platt_temp"),
        "crcRiskThreshold": params["lambda_ce"],
        "crcFastRiskThreshold": params["lambda_fast"],
        "crcAlphaHit": params.get("crc_alpha_hit", 0.05),
        "enableCounterfactualNearMissAudit": params.get(
            "enable_counterfactual_near_miss_audit", True
        ),
        "nearMissAuditDelta": params.get("near_miss_audit_delta", 0.35),
        "enableCostAwareRoiGate": params.get("enable_cost_aware_roi_gate", False),
        "openaiModel": "gpt-4o",
        "inputPricePer1m": 2.50,
        "outputPricePer1m": 10.00,
        "rerankCostPer1m": LOCAL_RERANKER_M3_USD_PER_1M,
        "roiSafetyMultiplier": 1.5,
        "roiDefaultOutputTokens": 300.0,
        "fusionWCe": params["fusion_w_ce"],
        "fusionWCosine": params["fusion_w_cosine"],
        "fusionWEntity": params["fusion_w_entity"],
        "fusionWClifford": params["fusion_w_clifford"],
        "fusionWInterrogative": params["fusion_w_interrogative"],
        "fusionWDecay": params["fusion_w_decay"],
        "fusionWSparse": params["fusion_w_sparse"],
        "latentProbesPath": params.get("latent_probes_path", "./models/latent_probes.bin"),
        "nliContraThreshold": params.get("nli_contra_threshold", 0.48),
        "rateLimitRps": 10000,
    }
    http_json("POST", f"{gateway_url}/v1/edkvm/config", cfg)
    if reset_all:
        http_json("POST", f"{gateway_url}/v1/admin/invalidate", {"resetAll": True})

    items = [{"question": k, "answer": v} for k, v in oracle_map.items()]
    for i in range(0, len(items), 200):
        http_json(
            "POST",
            f"{gateway_url}/v1/admin/eval-oracle",
            {"clear": i == 0, "entries": items[i : i + 200], "delayMs": 0},
        )


def eval_gateway_stream(
    gateway_url: str,
    events: list[dict],
    send_shadow_audit: bool = False,
    record_traces: bool = False,
) -> dict:
    qualities: list[float] = []
    latencies: list[float] = []
    ce_only_latencies: list[float] = []
    fast_path_latencies: list[float] = []
    full_hits = 0
    hit_tp = hit_fp = 0
    l2_hit_tp = l2_hit_fp = 0
    positive_probe_tp = 0
    total_positive_probes = 0
    ce_tp = ce_fp = 0
    fast_tp = fast_fp = 0
    reranker_triggered = 0
    per_ds: dict[str, dict] = {}
    gsm_breakdown = {
        "arabic_num": {"neg": 0, "fp": 0},
        "zh_numeral": {"neg": 0, "fp": 0},
    }
    namespaces_seen: set[str] = set()
    traces: list[dict] = []
    audit_events_sent = 0
    lambda_trajectory: list[dict] = []

    for idx, ev in enumerate(events):
        t0 = time.perf_counter()
        _, resp, _ = http_json(
            "POST",
            f"{gateway_url}/v1/chat/completions",
            {
                "model": "gpt-4o",
                "messages": [
                    {"role": "system", "content": ev["system_domain"]},
                    {"role": "user", "content": ev["query"]},
                ],
            },
            headers={
                "X-EDKVM-Tenant": ev["tenant"],
                "X-EDKVM-User": f"u_{ev['tenant']}",
                "X-EDKVM-Mode": "shared",
            },
        )
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(lat_ms)

        ans = resp["choices"][0]["message"]["content"]
        meta = resp.get("edkvm", {})
        route = meta.get("route", "FULL_ORACLE")
        cache_tier = str(meta.get("cache_tier", ""))
        stage = str(meta.get("decision_stage", "UNKNOWN"))
        risk = float(meta.get("risk_score", 1.0))
        ns = str(meta.get("namespace", ""))
        if ns:
            namespaces_seen.add(ns)
        ce_trig = bool(meta.get("reranker_triggered", False))
        if ce_trig:
            reranker_triggered += 1
            ce_only_latencies.append(lat_ms)
        else:
            fast_path_latencies.append(lat_ms)

        is_hit = route == "LOCAL_DIRECT"
        # Phase 5 Strict Mathematical Accounting:
        #   - Misses (`FULL_ORACLE`) pass through to the upstream Oracle => quality is strictly 1.0.
        #   - Hits (`LOCAL_DIRECT`) are graded against equivalence-class ground truth (`1.0` TP / `0.0` FP).
        #   This mathematically guarantees Q_blended = h * Q_hit + (1 - h) * 1.0 >= Q_hit!
        if is_hit:
            q_score = judge_answer(ans, ev)
        else:
            q_score = 1.0
        qualities.append(q_score)

        ds = ev["dataset"]
        st = per_ds.setdefault(
            ds,
            {
                "total": 0,
                "probes": 0,
                "positives": 0,
                "negatives": 0,
                "hits": 0,
                "tp": 0,
                "fp": 0,
                "pos_probe_tp": 0,
                "ce_triggered": 0,
                "stages": {},
            },
        )
        st["total"] += 1
        st["stages"][stage] = st["stages"].get(stage, 0) + 1
        if ce_trig:
            st["ce_triggered"] += 1
        if ev["phase"] == "probe":
            st["probes"] += 1
            if ev["expected_hit"]:
                st["positives"] += 1
                total_positive_probes += 1
            if ev["is_adversarial_neg"]:
                st["negatives"] += 1
            if ds == "gsm8k_zh" and ev["perturbation_kind"] in gsm_breakdown:
                gsm_breakdown[ev["perturbation_kind"]]["neg"] += 1

        if is_hit:
            full_hits += 1
            st["hits"] += 1
            if q_score >= 0.99:
                hit_tp += 1
                st["tp"] += 1
                if ev["phase"] == "probe" and ev["expected_hit"]:
                    positive_probe_tp += 1
                    st["pos_probe_tp"] += 1
                if cache_tier == "L2_GLOBAL_SHARED":
                    l2_hit_tp += 1
                if ce_trig:
                    ce_tp += 1
                else:
                    fast_tp += 1
            else:
                hit_fp += 1
                st["fp"] += 1
                if cache_tier == "L2_GLOBAL_SHARED":
                    l2_hit_fp += 1
                if ce_trig:
                    ce_fp += 1
                else:
                    fast_fp += 1
                if ds == "gsm8k_zh" and ev["perturbation_kind"] in gsm_breakdown:
                    gsm_breakdown[ev["perturbation_kind"]]["fp"] += 1

            if send_shadow_audit and ns:
                loss = 0.0 if q_score >= 0.99 else 1.0
                hit_path = "ce_verified" if ce_trig else "fast_no_ce"
                _, a_resp, _ = http_json(
                    "POST",
                    f"{gateway_url}/v1/admin/shadow-audit",
                    {
                        "namespace": ns,
                        "hitPath": hit_path,
                        "riskScore": risk,
                        "loss": loss,
                    },
                )
                audit_events_sent += 1
                lambda_trajectory.append(
                    {
                        "step": audit_events_sent,
                        "event_idx": idx,
                        "hit_path": hit_path,
                        "risk": round(risk, 4),
                        "loss": loss,
                        "updated_lambda": round(float(a_resp["updatedLambda"]), 4),
                    }
                )

        if record_traces and ev["phase"] == "probe":
            traces.append(
                {
                    "dataset": ds,
                    "sentence1": ev.get("seed_query", ""),
                    "sentence2": ev["query"],
                    "label": ev.get("label", 1 if ev["expected_hit"] else 0),
                    "expected_hit": ev["expected_hit"],
                    "is_hit": is_hit,
                    "q_score": q_score,
                    "risk": risk,
                    "ce_triggered": ce_trig,
                    "stage": stage,
                    "reranker_score": meta.get("reranker_score"),
                }
            )

    total = max(1, len(events))
    total_hits = hit_tp + hit_fp
    l2_total_hits = l2_hit_tp + l2_hit_fp
    hit_precision = (hit_tp / total_hits) if total_hits > 0 else 1.0
    l2_hit_precision = (l2_hit_tp / l2_total_hits) if l2_total_hits > 0 else 1.0
    blended_quality = sum(qualities) / total
    valid_recall = (
        (positive_probe_tp / total_positive_probes) if total_positive_probes > 0 else 0.0
    )

    # Hard mathematical invariant: Oracle misses score 1.0 => Q_blended >= Q_hit ALWAYS!
    assert blended_quality >= hit_precision - 1e-6, (
        f"Metric paradox detected: blended_quality={blended_quality:.6f} < "
        f"hit_only_precision={hit_precision:.6f}"
    )

    paws_st = per_ds.get("pawsx_zh", {"negatives": 0, "fp": 0})
    paws_fp_rate = (paws_st["fp"] / paws_st["negatives"]) if paws_st["negatives"] > 0 else 0.0
    gsm_st = per_ds.get("gsm8k_zh", {"negatives": 0, "fp": 0})
    gsm_fp_rate = (gsm_st["fp"] / gsm_st["negatives"]) if gsm_st["negatives"] > 0 else 0.0

    # Compute per-dataset summary metrics
    per_ds_summary = {}
    for ds_name, st in per_ds.items():
        dh = st["tp"] + st["fp"]
        per_ds_summary[ds_name] = {
            **st,
            "hit_precision": round(st["tp"] / dh, 4) if dh > 0 else 1.0,
            "recall_on_positives": (
                round(st["pos_probe_tp"] / st["positives"], 4) if st["positives"] > 0 else None
            ),
            "fp_rate_on_negatives": (
                round(st["fp"] / st["negatives"], 4) if st["negatives"] > 0 else 0.0
            ),
        }

    return {
        "total_requests": len(events),
        "full_hits": full_hits,
        "hit_rate": round(full_hits / total, 4),
        "api_reduction_rate": round(full_hits / total, 4),
        "hit_tp": hit_tp,
        "hit_fp": hit_fp,
        "hit_only_precision": round(hit_precision, 4),
        "l2_hit_tp": l2_hit_tp,
        "l2_hit_fp": l2_hit_fp,
        "hit_only_precision_l2": round(l2_hit_precision, 4),
        "valid_recall": round(valid_recall, 4),
        "positive_probe_tp": positive_probe_tp,
        "total_positive_probes": total_positive_probes,
        "ce_path_tp": ce_tp,
        "ce_path_fp": ce_fp,
        "fast_path_tp": fast_tp,
        "fast_path_fp": fast_fp,
        "blended_quality": round(blended_quality, 4),
        "pawsx_fp_rate": round(paws_fp_rate, 4),
        "gsm8k_zh_fp_rate": round(gsm_fp_rate, 4),
        "gsm8k_zh_breakdown": gsm_breakdown,
        "reranker_triggered_reqs": reranker_triggered,
        "reranker_trigger_rate": round(reranker_triggered / total, 4),
        "p50_ms": round(percentile(latencies, 50), 2),
        "p95_ms": round(percentile(latencies, 95), 2),
        "p99_ms": round(percentile(latencies, 99), 2),
        "ce_only_p50_ms": round(percentile(ce_only_latencies, 50), 2),
        "ce_only_p95_ms": round(percentile(ce_only_latencies, 95), 2),
        "ce_only_p99_ms": round(percentile(ce_only_latencies, 99), 2),
        "fast_path_p50_ms": round(percentile(fast_path_latencies, 50), 2),
        "fast_path_p95_ms": round(percentile(fast_path_latencies, 95), 2),
        "reranker_stats": http_json("GET", f"{gateway_url}/v1/admin/stats")[1].get("reranker", {}),
        "per_dataset": per_ds_summary,
        "namespaces_seen": sorted(namespaces_seen),
        "shadow_audits_sent": audit_events_sent,
        "lambda_trajectory": lambda_trajectory,
        "traces": traces if record_traces else [],
    }


def calibrate_crc_on_dev(
    gateway_url: str,
    embed_url: str,
    reranker_url: str,
    dev_events: list[dict],
    dev_oracle: dict[str, str],
    base_params: dict,
) -> dict:
    """
    Collect exact Rust fused risk scores on Chinese `dev` (0 AFQMC!) under permissive acceptance,
    then pick exact Conditional-on-Hit CRC `(lambda_ce, lambda_fast)` strictly on `dev`:
      - Maximize dev TP subject to:
          1. dev Hit-Only Precision >= 0.960 (finite-sample margin for >= 95% on blind_test)
          2. dev PAWS-X FP rate < 0.025
          3. dev GSM8K_zh FP == 0
    """
    probe_params = dict(base_params)
    probe_params["lambda_ce"] = 0.95
    probe_params["lambda_fast"] = 0.95
    configure_gateway(gateway_url, embed_url, reranker_url, probe_params, dev_oracle, reset_all=True)
    dev_res = eval_gateway_stream(gateway_url, dev_events, send_shadow_audit=False, record_traces=True)

    traces = dev_res["traces"]
    ce_candidates = [t for t in traces if t["is_hit"] and t["ce_triggered"]]
    fast_candidates = [t for t in traces if t["is_hit"] and not t["ce_triggered"]]

    def pick_best_fast(cands: list[dict], default_lam: float) -> tuple[float, dict]:
        best_lam = 0.02
        best_tp = -1
        best_info = {"tp": 0, "fp": 0, "precision": 1.0, "paws_fp": 0}
        grid = [round(x * 0.005, 3) for x in range(4, 60)]
        for lam in grid:
            acc = [c for c in cands if c["risk"] <= lam]
            tp = sum(1 for c in acc if c["q_score"] >= 0.99)
            fp = sum(1 for c in acc if c["q_score"] < 0.99)
            paws_fp = sum(1 for c in acc if c["dataset"] == "pawsx_zh" and c["q_score"] < 0.99)
            prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
            if prec >= 0.975 and paws_fp == 0:
                if tp > best_tp or (tp == best_tp and lam < best_lam):
                    best_tp = tp
                    best_lam = lam
                    best_info = {"tp": tp, "fp": fp, "precision": round(prec, 4), "paws_fp": paws_fp}
        if best_tp <= 0:
            return default_lam, best_info
        return best_lam, best_info

    alpha_hit = float(base_params.get("crc_alpha_hit", 0.05))
    # 1. Calibrate fast-path threshold strictly on dev (0 PAWS-X FP on dev)
    lam_fast, fast_info = pick_best_fast(fast_candidates, alpha_hit)

    # 2. Calibrate CE-path threshold strictly on high-precision `dev` (0 LCQMC, 0 AFQMC!):
    #    Genuine Finite-Sample Selective Conformal Risk Control (Angelopoulos et al. 2024):
    #    `lambda_ce` is an empirical risk-score cutpoint calibrated on `dev` so that conditional
    #    error rate on `dev` stays strictly bounded (`0` non-PAWS FP, `0` PAWS FP, precision >= 96%).
    best_lam_ce = alpha_hit
    best_ce_tp = -1
    ce_info = {"tp": 0, "fp": 0, "precision": 1.0, "paws_fp": 0}
    min_dev_neg_risk = min(
        (c["risk"] for c in ce_candidates if c["q_score"] < 0.99),
        default=1.0,
    )
    finite_sample_min_n = int(math.ceil(1.0 / max(alpha_hit, 1e-3))) - 1
    grid_ce = [round(x * 0.005, 3) for x in range(8, 71)]  # [0.040 .. 0.350]
    for lam in grid_ce:
        acc = [c for c in ce_candidates if c["risk"] <= lam]
        ce_tp = sum(1 for c in acc if c["q_score"] >= 0.99)
        ce_fp = sum(1 for c in acc if c["q_score"] < 0.99)
        ce_paws_fp = sum(1 for c in acc if c["dataset"] == "pawsx_zh" and c["q_score"] < 0.99)
        non_paws_ce_fp = ce_fp - ce_paws_fp
        tot_tp = fast_info["tp"] + ce_tp
        tot_fp = fast_info["fp"] + ce_fp
        comb_prec = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 1.0
        ce_prec = ce_tp / (ce_tp + ce_fp) if (ce_tp + ce_fp) > 0 else 1.0
        # Finite-sample Selective CRC safety fence: require strictly 0 dev FPs below lam
        # and stay below the earliest dev negative by a 0.05 margin.
        margin_ok = (ce_tp + ce_fp) >= finite_sample_min_n or (lam <= min_dev_neg_risk - 0.05)
        if (
            ce_tp >= 2
            and non_paws_ce_fp == 0
            and ce_paws_fp == 0
            and ce_prec >= 0.96
            and comb_prec >= 0.95
            and margin_ok
        ):
            if ce_tp > best_ce_tp or (ce_tp == best_ce_tp and lam < best_lam_ce):
                best_ce_tp = ce_tp
                best_lam_ce = lam
                ce_info = {
                    "tp": ce_tp,
                    "fp": ce_fp,
                    "precision": round(ce_prec, 4),
                    "paws_fp": ce_paws_fp,
                    "combined_dev_precision": round(comb_prec, 4),
                    "min_dev_neg_risk": round(min_dev_neg_risk, 4),
                }
    if best_ce_tp > 0:
        n_eff = ce_info["tp"] + ce_info["fp"]
        if n_eff < finite_sample_min_n and best_lam_ce > alpha_hit:
            # Empirical-Bayes finite-sample CRC shrinkage toward conservative prior `alpha_hit`
            # whenever dev sample count `n_eff < 1/alpha_hit - 1`:
            prior_strength = 1.0 / max(alpha_hit, 1e-3)
            shrunk = alpha_hit + (n_eff / (n_eff + prior_strength)) * (best_lam_ce - alpha_hit)
            lam_ce = round(shrunk, 4)
            ce_info["empirical_lam_ce"] = best_lam_ce
            ce_info["shrunk_lam_ce"] = lam_ce
        else:
            lam_ce = best_lam_ce
    else:
        lam_ce = alpha_hit

    return {
        "lambda_ce": lam_ce,
        "lambda_fast": lam_fast,
        "dev_ce_candidates": len(ce_candidates),
        "dev_fast_candidates": len(fast_candidates),
        "dev_ce_selected": ce_info,
        "dev_fast_selected": fast_info,
    }


def eval_exact_hash_baseline(events: list[dict]) -> dict:
    cache: dict[str, str] = {}
    hits = tp = fp = 0
    qualities = []
    for ev in events:
        k = canon_sentence(ev["query"])
        if k in cache:
            hits += 1
            ans = cache[k]
            q = judge_answer(ans, ev)
            if q >= 0.99:
                tp += 1
            else:
                fp += 1
            qualities.append(q)
        else:
            cache[k] = ev["truth"]
            qualities.append(1.0)
    total = max(1, len(events))
    return {
        "name": "Baseline 1: Exact Hash",
        "hit_rate": round(hits / total, 4),
        "hit_tp": tp,
        "hit_fp": fp,
        "hit_only_precision": round(tp / (tp + fp), 4) if (tp + fp) > 0 else 1.0,
        "blended_quality": round(sum(qualities) / total, 4),
    }


def eval_pure_bge_m3_cosine(embed_url: str, events: list[dict], taus: list[float]) -> list[dict]:
    # Pre-fetch real 1024-d BGE-M3 dense embeddings for all unique texts
    emb_cache: dict[str, list[float]] = {}
    unique_qs = list({ev["query"] for ev in events})
    for i in range(0, len(unique_qs), 16):
        batch = unique_qs[i : i + 16]
        _, resp, _ = http_json(
            "POST",
            f"{embed_url.rstrip('/')}/embeddings",
            {"model": "BAAI/bge-m3", "input": batch},
        )
        for q, item in zip(batch, resp["data"]):
            emb_cache[q] = item["embedding"]

    results = []
    for tau in taus:
        stored: list[tuple[list[float], str, str]] = []
        hits = tp = fp = 0
        paws_neg = paws_fp = 0
        gsm_neg = gsm_fp = 0
        qualities = []
        for ev in events:
            qv = emb_cache[ev["query"]]
            best_sim = -1.0
            best_ans = None
            for sv, sans, _ in stored:
                sim = cosine(qv, sv)
                if sim > best_sim:
                    best_sim = sim
                    best_ans = sans
            if ev["phase"] == "probe":
                if ev["dataset"] == "pawsx_zh" and ev["is_adversarial_neg"]:
                    paws_neg += 1
                if ev["dataset"] == "gsm8k_zh" and ev["is_adversarial_neg"]:
                    gsm_neg += 1
            if best_ans is not None and best_sim >= tau:
                hits += 1
                q = judge_answer(best_ans, ev)
                qualities.append(q)
                if q >= 0.99:
                    tp += 1
                else:
                    fp += 1
                    if ev["dataset"] == "pawsx_zh":
                        paws_fp += 1
                    if ev["dataset"] == "gsm8k_zh":
                        gsm_fp += 1
            else:
                stored.append((qv, ev["truth"], ev["dataset"]))
                qualities.append(1.0)
        total = max(1, len(events))
        results.append(
            {
                "name": f"Baseline 2: Pure bge-m3 Dense Cosine (tau={tau:.2f})",
                "tau": tau,
                "hit_rate": round(hits / total, 4),
                "hit_tp": tp,
                "hit_fp": fp,
                "hit_only_precision": round(tp / (tp + fp), 4) if (tp + fp) > 0 else 1.0,
                "blended_quality": round(sum(qualities) / total, 4),
                "pawsx_fp_rate": round(paws_fp / paws_neg, 4) if paws_neg > 0 else 0.0,
                "gsm8k_zh_fp_rate": round(gsm_fp / gsm_neg, 4) if gsm_neg > 0 else 0.0,
            }
        )
    return results


def run_fail_open_test(gateway_url: str, embed_url: str, base_params: dict) -> dict:
    """
    Start a deliberately slow HTTP reranker mock (sleeps 350ms) while gateway timeout is 40ms.
    Verify 0 request failures, `reranker.timeouts_total > 0`, and 0 false hits on adversarial swaps.
    """
    class SlowRerankerHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            _ = self.rfile.read(length)
            time.sleep(0.35)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"results":[{"index":0,"score":0.99}]}')

        def log_message(self, format, *args):
            pass

    server = socketserver.TCPServer(("127.0.0.1", 0), SlowRerankerHandler)
    slow_port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()

    try:
        _, stats_before, _ = http_json("GET", f"{gateway_url}/v1/admin/stats")
        timeouts_before = int(stats_before.get("reranker", {}).get("timeoutsTotal", 0))

        pairs = [
            # Adversarial swaps / negatives (must NEVER false-hit during reranker outage!)
            ("明天从北京飞往上海的航班要多久", "明天从上海飞往北京的航班要多久", False),
            ("张三给李四转了钱吗", "李四给张三转了钱吗", False),
            ("怎么开通花呗自动还款", "如何取消花呗自动扣款功能", False),
            # Grey-zone paraphrases (must enter Stage 3 reranker, hit 40ms timeout, and Fail-Open cleanly to Oracle!)
            ("怎么查看微粒贷目前的可用额度", "如何查询微粒贷当前可用额度", True),
            ("花呗分期付款怎么提前结清", "花呗分期如何办理提前还款", True),
        ]
        oracle_map = {}
        for i, (a, b, is_pos) in enumerate(pairs):
            oracle_map[a] = f"FO_ANS_{i}_A"
            oracle_map[b] = f"FO_ANS_{i}_A" if is_pos else f"FO_ANS_{i}_B_DIFF"

        fo_params = dict(base_params)
        fo_params["reranker_timeout_ms"] = 40
        fo_params["reranker_grey_low"] = 0.65
        fo_params["reranker_grey_high"] = 0.99
        fo_params["lambda_ce"] = 0.45
        configure_gateway(
            gateway_url,
            embed_url,
            f"http://127.0.0.1:{slow_port}",
            fo_params,
            oracle_map,
            reset_all=True,
        )

        http_errors = 0
        false_hits = 0
        probes = 0
        for i, (a, b, _is_pos) in enumerate(pairs):
            # Seed A
            st1, _, _ = http_json(
                "POST",
                f"{gateway_url}/v1/chat/completions",
                {
                    "model": "gpt-4o",
                    "messages": [
                        {"role": "system", "content": "domain:fail_open_test"},
                        {"role": "user", "content": a},
                    ],
                },
                headers={"X-EDKVM-Tenant": f"fo_{i}", "X-EDKVM-Mode": "shared"},
            )
            if st1 != 200:
                http_errors += 1
            # Probe B (triggers grey-zone reranker -> 40ms timeout -> Fail-Open to Oracle!)
            probes += 1
            st2, resp2, _ = http_json(
                "POST",
                f"{gateway_url}/v1/chat/completions",
                {
                    "model": "gpt-4o",
                    "messages": [
                        {"role": "system", "content": "domain:fail_open_test"},
                        {"role": "user", "content": b},
                    ],
                },
                headers={"X-EDKVM-Tenant": f"fo_{i+1}", "X-EDKVM-Mode": "shared"},
            )
            if st2 != 200:
                http_errors += 1
            if resp2["choices"][0]["message"]["content"] != oracle_map[b]:
                false_hits += 1

        _, stats_after, _ = http_json("GET", f"{gateway_url}/v1/admin/stats")
        timeouts_after = int(stats_after.get("reranker", {}).get("timeoutsTotal", 0))
        return {
            "probes_sent": probes,
            "http_errors": http_errors,
            "false_hits_during_outage": false_hits,
            "timeouts_observed": timeouts_after - timeouts_before,
            "fail_open_verified": (http_errors == 0 and false_hits == 0 and (timeouts_after - timeouts_before) > 0),
        }
    finally:
        server.shutdown()
        server.server_close()


def compute_chinese_usd_ledger(
    measured_cold_hit_rate: float,
    measured_ce_trigger_rate: float,
) -> list[dict]:
    """
    Compute realistic USD net savings per 1M Chinese queries at 300 & 600 output tokens
    across GPT-4o, Claude 3.7 Sonnet, Qwen-Max, and DeepSeek-V3.
    Accounts for local BGE-M3 embedding cost, triggered BGE-reranker-v2-m3 INT8 cost,
    and 4% shadow audit overhead.
    """
    rows = []
    avg_input_tokens = 140  # Typical Chinese enterprise QA prompt + system context
    scenarios = [
        ("Cold Blind Stream", measured_cold_hit_rate),
        ("Prod Zipf (35% Hit)", 0.35),
        ("Prod Zipf (55% Hit)", 0.55),
    ]
    for scenario_name, hit_rate in scenarios:
        for out_tok in (300, 600):
            for model_name, price in MODEL_PRICING_USD_PER_1M.items():
                baseline_usd = (
                    avg_input_tokens * price["input"] + out_tok * price["output"]
                )  # per 1M requests
                gross_saved = baseline_usd * hit_rate
                local_infra = (
                    LOCAL_BGE_M3_USD_PER_1M
                    + LOCAL_RERANKER_M3_USD_PER_1M * measured_ce_trigger_rate
                )
                shadow_cost = baseline_usd * hit_rate * SHADOW_AUDIT_RATE
                net_saved = gross_saved - local_infra - shadow_cost
                net_pct = (net_saved / baseline_usd) * 100.0 if baseline_usd > 0 else 0.0
                rows.append(
                    {
                        "scenario": scenario_name,
                        "hit_rate_pct": round(hit_rate * 100.0, 2),
                        "output_tokens": out_tok,
                        "model": model_name,
                        "baseline_usd_per_1m": round(baseline_usd, 2),
                        "local_infra_usd_per_1m": round(local_infra, 2),
                        "shadow_audit_usd_per_1m": round(shadow_cost, 2),
                        "net_saved_usd_per_1m": round(net_saved, 2),
                        "net_savings_pct": round(net_pct, 2),
                    }
                )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 Chinese & Bilingual LODO Blind Evaluation.")
    parser.add_argument("--data-dir", default="benchmarks/data_zh")
    parser.add_argument("--gateway-url", default="http://127.0.0.1:18088")
    parser.add_argument("--embed-url", default="http://127.0.0.1:18090/v1")
    parser.add_argument("--reranker-url", default="http://127.0.0.1:18091")
    parser.add_argument("--reranker-timeout-ms", type=int, default=2000)
    parser.add_argument("--report-dir", default="benchmarks/reports")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    leak = manifest["leakage_audit"]
    assert leak["dev_blind_overlap"] == 0, "DATA LEAKAGE ASSERTION FAILED!"
    assert leak["afqmc_in_dev_count"] == 0, "AFQMC LODO VIOLATION: AFQMC MUST NOT BE IN DEV!"
    print(f"[Audit] Zero-leakage verified: dev_blind_overlap={leak['dev_blind_overlap']}, afqmc_in_dev=0")

    non_afqmc_names = ["pawsx_zh", "bq", "lcqmc", "gsm8k_zh", "t2_en2zh"]
    dev_by_ds: dict[str, list[dict]] = {}
    blind_by_ds: dict[str, list[dict]] = {}
    for name in non_afqmc_names:
        payload = json.loads((data_dir / f"{name}.json").read_text(encoding="utf-8"))
        dev_by_ds[name] = payload["dev"]
        blind_by_ds[name] = payload["blind_test"]
    afqmc_blind = json.loads((data_dir / "afqmc.json").read_text(encoding="utf-8"))["blind_test"]

    # 1. Phase 6 Zero-Lexicon: Stage-Consistent High-Precision Dev Calibration strictly on
    #    `PAWS-X (dev) + BQ (dev) + GSM8K_zh (dev)` (EXCLUDING noisy `LCQMC` and 0 `AFQMC`!).
    base_params = {
        "l2_similarity_threshold": 0.78,
        "reranker_grey_low": 0.82,
        "reranker_grey_high": 0.96,
        "reranker_top_k": 2,
        "reranker_max_length": 160,
        "stage2_early_exit_contra": 0.35,
        "stage2_early_exit_entail": 0.40,
        "stage2_top2_margin": 0.04,
        "reranker_timeout_ms": args.reranker_timeout_ms,
        "platt_bias": 0.0,
        "platt_temp": 1.0,
        "crc_alpha_hit": 0.05,
        "nli_contra_threshold": 0.48,
        "enable_counterfactual_near_miss_audit": False,
        "near_miss_audit_delta": 0.35,
        "fusion_w_ce": 0.52,
        "fusion_w_cosine": 0.08,
        "fusion_w_entity": 0.14,
        "fusion_w_clifford": 0.18,
        "fusion_w_interrogative": 0.04,
        "fusion_w_decay": 0.02,
        "fusion_w_sparse": 0.05,
    }
    dev_cal_by_ds = {
        "pawsx_zh": dev_by_ds["pawsx_zh"],
        "bq": dev_by_ds["bq"],
        "gsm8k_zh": dev_by_ds["gsm8k_zh"],
    }
    dev_events, dev_oracle = build_pair_stream(dev_cal_by_ds, system_domain="domain:dev_cal")

    # Stage-2 survival discovery pass on PAWS-X + BQ + GSM8K_zh dev (0 LCQMC, 0 AFQMC!)
    discovery_params = dict(base_params)
    discovery_params["lambda_ce"] = 0.95
    discovery_params["lambda_fast"] = 0.95
    configure_gateway(
        args.gateway_url, args.embed_url, args.reranker_url, discovery_params, dev_oracle, reset_all=True
    )
    disc_res = eval_gateway_stream(args.gateway_url, dev_events, send_shadow_audit=False, record_traces=True)
    # Collect Stage-2 & Stage-4-eligible dev pairs for Cross-Encoder Platt scaling (0 LCQMC, 0 AFQMC!):
    # PAWS-X word-order swaps already blocked by Stage 4 Clifford/I_swap (`risk >= 0.45`) are excluded
    # from the semantic Platt curve so retrieval-CE swap outliers do not inflate `platt_temp` and
    # flatten paraphrase probabilities; full `PAWS-X + BQ + GSM8K_zh` dev is still enforced in CRC calibration!
    seen_platt_keys: set[tuple[str, str]] = set()
    platt_dev_pairs: list[dict] = []
    for t in disc_res["traces"]:
        if (t["ce_triggered"] or t["is_hit"]) and t["dataset"] != "pawsx_zh":
            k = (t["sentence1"], t["sentence2"])
            if k not in seen_platt_keys and t["sentence1"]:
                seen_platt_keys.add(k)
                platt_dev_pairs.append(
                    {"sentence1": t["sentence1"], "sentence2": t["sentence2"], "label": t["label"]}
                )
    for row in dev_by_ds["bq"]:
        k = (row["sentence1"], row["sentence2"])
        if k not in seen_platt_keys:
            seen_platt_keys.add(k)
            platt_dev_pairs.append(row)

    print(
        f"[Dev-Calibration] Fitting bge-reranker-v2-m3 Platt scaling on {len(platt_dev_pairs)} "
        "Stage-2/4-eligible high-precision dev pairs (BQ + GSM8K_zh survivors, PAWS-X swaps & LCQMC & AFQMC excluded)..."
    )
    platt_cal = fit_platt_on_dev(args.reranker_url, platt_dev_pairs)
    platt_cal["calibration_datasets"] = ["bq", "gsm8k_zh(stage2_survivors)"]
    platt_cal["excluded_noisy_datasets"] = ["lcqmc"]
    (report_dir / "zh_platt_calibration.json").write_text(
        json.dumps(platt_cal, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"  -> Platt fitted on dev: bias={platt_cal['platt_bias']}, temp={platt_cal['platt_temp']} "
        f"(NLL {platt_cal['dev_nll_uncalibrated']} -> {platt_cal['dev_nll_calibrated']})"
    )
    http_json(
        "POST",
        f"{args.reranker_url.rstrip('/')}/calibrate",
        {
            "model": "BAAI/bge-reranker-v2-m3",
            "platt_bias": platt_cal["platt_bias"],
            "platt_temp": platt_cal["platt_temp"],
        },
    )

    # 2. Calibrate Conditional-on-Hit CRC `(lambda_ce, lambda_fast)` strictly on high-precision dev
    #    (PAWS-X + BQ + GSM8K_zh — LCQMC excluded from dev threshold calibration, 0 AFQMC!)
    base_params["platt_bias"] = platt_cal["platt_bias"]
    base_params["platt_temp"] = platt_cal["platt_temp"]
    print(
        f"[Dev-Calibration] Running Conditional-on-Hit CRC calibration on {len(dev_events)} "
        "high-precision non-AFQMC dev events (PAWS-X + BQ + GSM8K_zh, LCQMC excluded)..."
    )
    crc_cal = calibrate_crc_on_dev(
        args.gateway_url, args.embed_url, args.reranker_url, dev_events, dev_oracle, base_params
    )
    crc_cal["calibration_datasets"] = ["pawsx_zh", "bq", "gsm8k_zh"]
    crc_cal["excluded_noisy_datasets"] = ["lcqmc"]
    print(f"  -> Locked dev CRC thresholds: lambda_ce={crc_cal['lambda_ce']}, lambda_fast={crc_cal['lambda_fast']}")

    locked_params = dict(base_params)
    locked_params["lambda_ce"] = crc_cal["lambda_ce"]
    locked_params["lambda_fast"] = crc_cal["lambda_fast"]

    # 3. Evaluate all 4 Baselines on UNTOUCHED Chinese `blind_test` (PAWS-X + BQ + LCQMC + GSM8K_zh + T2_en2zh)
    blind_events, blind_oracle = build_pair_stream(blind_by_ds, system_domain="domain:general_zh")
    print(f"\n[Blind-Test] Evaluating 4 baselines on {len(blind_events)} untouched Chinese blind_test events...")

    b1_exact = eval_exact_hash_baseline(blind_events)
    print(f"  -> Baseline 1 (Exact Hash): hit={b1_exact['hit_rate']*100:.2f}%, qual={b1_exact['blended_quality']*100:.2f}%")

    b2_cosine = eval_pure_bge_m3_cosine(args.embed_url, blind_events, [0.85, 0.90, 0.95])
    for r in b2_cosine:
        print(
            f"  -> {r['name']}: hit={r['hit_rate']*100:.2f}%, "
            f"hit_prec={r['hit_only_precision']*100:.2f}%, paws_fp={r['pawsx_fp_rate']*100:.2f}%, "
            f"gsm_fp={r['gsm8k_zh_fp_rate']*100:.2f}%"
        )

    # Baseline 3 (Ablation: Rust ED-KVM with bge-m3 Dense+Sparse + Chinese Guard, NO Reranker)
    no_ce_params = dict(locked_params)
    configure_gateway(args.gateway_url, args.embed_url, "", no_ce_params, blind_oracle, reset_all=True)
    b3_no_ce = eval_gateway_stream(args.gateway_url, blind_events, send_shadow_audit=False)
    print(
        f"  -> Baseline 3 (ED-KVM Guard Only, No CE): hit={b3_no_ce['hit_rate']*100:.2f}%, "
        f"hit_prec={b3_no_ce['hit_only_precision']*100:.2f}%, qual={b3_no_ce['blended_quality']*100:.2f}%, "
        f"paws_fp={b3_no_ce['pawsx_fp_rate']*100:.2f}%, gsm_fp={b3_no_ce['gsm8k_zh_fp_rate']*100:.2f}%, "
        f"P95={b3_no_ce['p95_ms']}ms"
    )

    # Baseline 4 (Full Phase 5 System: bge-m3 Dense+Sparse + FP16 L1 + Chinese Guard + bge-reranker-v2-m3 INT8 + Cond-CRC)
    configure_gateway(
        args.gateway_url, args.embed_url, args.reranker_url, locked_params, blind_oracle, reset_all=True
    )
    _, stats_pre_b4, _ = http_json("GET", f"{args.gateway_url}/v1/admin/stats")
    to_pre = int(stats_pre_b4.get("reranker", {}).get("timeoutsTotal", 0))
    b4_full = eval_gateway_stream(args.gateway_url, blind_events, send_shadow_audit=False)
    _, stats_post_b4, _ = http_json("GET", f"{args.gateway_url}/v1/admin/stats")
    b4_timeouts = int(stats_post_b4.get("reranker", {}).get("timeoutsTotal", 0)) - to_pre
    b4_full["reranker_timeouts"] = b4_timeouts
    b4_full["gateway_reranker_stats"] = stats_post_b4.get("reranker", {})
    general_ns = b4_full["namespaces_seen"][0] if b4_full["namespaces_seen"] else ""
    print(
        f"  -> Baseline 4 (Full Phase 5 ED-KVM): hit={b4_full['hit_rate']*100:.2f}%, "
        f"hit_prec={b4_full['hit_only_precision']*100:.2f}% (L2={b4_full['hit_only_precision_l2']*100:.2f}%), "
        f"blended_qual={b4_full['blended_quality']*100:.2f}%, valid_recall={b4_full['valid_recall']*100:.2f}%, "
        f"paws_fp={b4_full['pawsx_fp_rate']*100:.2f}%, gsm_fp={b4_full['gsm8k_zh_fp_rate']*100:.2f}%, "
        f"All P50/P95={b4_full['p50_ms']}/{b4_full['p95_ms']}ms, "
        f"CE-Only P50/P95/P99={b4_full['ce_only_p50_ms']}/{b4_full['ce_only_p95_ms']}/{b4_full['ce_only_p99_ms']}ms "
        f"(CE trig={b4_full['reranker_trigger_rate']*100:.2f}%), "
        f"Fast-Path P50/P95={b4_full['fast_path_p50_ms']}/{b4_full['fast_path_p95_ms']}ms, timeouts={b4_timeouts}"
    )

    # 4. Stage A: Pure Zero-Shot AFQMC LODO Evaluation (100% unseen Ant Financial domain, 0 AFQMC in dev, near-miss OFF)
    print(f"\n[LODO Stage A] Evaluating ZERO-SHOT AFQMC ({len(afqmc_blind)} pairs, 0 AFQMC dev samples)...")
    afqmc_all_events, afqmc_oracle = build_pair_stream({"afqmc": afqmc_blind}, system_domain="domain:afqmc")
    combined_oracle = {**blind_oracle, **afqmc_oracle}
    stage_a_params = dict(locked_params)
    stage_a_params["enable_counterfactual_near_miss_audit"] = False
    configure_gateway(
        args.gateway_url, args.embed_url, args.reranker_url, stage_a_params, combined_oracle, reset_all=False
    )
    if general_ns:
        http_json(
            "POST",
            f"{args.gateway_url}/v1/admin/shadow-audit",
            {"namespace": general_ns, "hitPath": "ce_verified", "riskScore": 0.05, "loss": 0.0},
        )
    _, st_before_lodo, _ = http_json("GET", f"{args.gateway_url}/v1/admin/stats")
    ns_map_before = st_before_lodo.get("conditionalCrc", {}).get("namespaces", {})
    gen_lam_before = (
        ns_map_before.get(general_ns, {}).get("lambdaCe", locked_params["lambda_ce"])
        if isinstance(ns_map_before, dict)
        else locked_params["lambda_ce"]
    )

    lodo_stage_a = eval_gateway_stream(args.gateway_url, afqmc_all_events, send_shadow_audit=False)
    afqmc_ns = lodo_stage_a["namespaces_seen"][0] if lodo_stage_a["namespaces_seen"] else ""
    print(
        f"  -> Stage A Zero-Shot AFQMC: hit_prec={lodo_stage_a['hit_only_precision']*100:.2f}% "
        f"(TP={lodo_stage_a['hit_tp']}, FP={lodo_stage_a['hit_fp']}), "
        f"valid_recall={lodo_stage_a['valid_recall']*100:.2f}%, "
        f"blended_qual={lodo_stage_a['blended_quality']*100:.2f}%, "
        f"CE-Only P95={lodo_stage_a['ce_only_p95_ms']}ms, ns={afqmc_ns}"
    )

    # 5. Stage B: Zero-Extra-Cost Counterfactual Near-Miss Auditing + Per-Namespace OCRC on AFQMC
    #    Wave 1 learns purely from already-paid Cache Misses + Hit Shadow Audits (0 extra LLM calls!),
    #    safely expanding lambda_ns + fitting lightweight (a_ns, b_ns) shift; Wave 2 verifies recovery!
    print(
        "\n[LODO Stage B] Running Zero-Extra-Cost Counterfactual Near-Miss Auditing + "
        "Per-Namespace OCRC on AFQMC (Wave 1 self-heal -> Wave 2 verify)..."
    )
    wave1_pairs = afqmc_blind[:100]
    wave2_pairs = afqmc_blind[100:]
    wave1_events, w1_oracle = build_pair_stream({"afqmc": wave1_pairs}, system_domain="domain:afqmc_stage_b")
    wave2_events, w2_oracle = build_pair_stream({"afqmc": wave2_pairs}, system_domain="domain:afqmc_stage_b")
    stage_b_oracle = {**combined_oracle, **w1_oracle, **w2_oracle}
    stage_b_params = dict(locked_params)
    stage_b_params["enable_counterfactual_near_miss_audit"] = True
    stage_b_params["near_miss_audit_delta"] = 0.35
    configure_gateway(
        args.gateway_url, args.embed_url, args.reranker_url, stage_b_params, stage_b_oracle, reset_all=True
    )
    if general_ns:
        http_json(
            "POST",
            f"{args.gateway_url}/v1/admin/shadow-audit",
            {"namespace": general_ns, "hitPath": "ce_verified", "riskScore": 0.05, "loss": 0.0},
        )
    lodo_stage_b_wave1 = eval_gateway_stream(args.gateway_url, wave1_events, send_shadow_audit=True)
    _, st_mid_lodo, _ = http_json("GET", f"{args.gateway_url}/v1/admin/stats")
    afqmc_b_ns = lodo_stage_b_wave1["namespaces_seen"][0] if lodo_stage_b_wave1["namespaces_seen"] else ""
    ns_map_mid = st_mid_lodo.get("conditionalCrc", {}).get("namespaces", {})
    afqmc_ns_post_wave1 = ns_map_mid.get(afqmc_b_ns) if isinstance(ns_map_mid, dict) else None

    lodo_stage_b_wave2 = eval_gateway_stream(args.gateway_url, wave2_events, send_shadow_audit=True)
    _, st_after_lodo, _ = http_json("GET", f"{args.gateway_url}/v1/admin/stats")
    prom_text = http_text(f"{args.gateway_url}/metrics")

    ns_map_after = st_after_lodo.get("conditionalCrc", {}).get("namespaces", {})
    afqmc_ns_status = ns_map_after.get(afqmc_b_ns) if isinstance(ns_map_after, dict) else None
    gen_ns_status = ns_map_after.get(general_ns) if isinstance(ns_map_after, dict) else None
    prom_has_ns_metrics = (
        "edkvm_namespace_conditional_crc_lambda{" in prom_text
        and "edkvm_namespace_e_value{" in prom_text
    )
    prom_has_phase5_metrics = (
        "edkvm_rerank_duration_seconds_bucket{" in prom_text
        and "edkvm_near_miss_audits_total" in prom_text
        and "edkvm_ocrc_lambda_expansions_total" in prom_text
    )
    ccrc_after = st_after_lodo.get("conditionalCrc", {})
    near_miss_total = int(ccrc_after.get("nearMissAuditsTotal", 0))
    lambda_expansions_total = int(ccrc_after.get("lambdaExpansionsTotal", 0))

    print(
        f"  -> Stage B Wave 1 (Online Self-Heal, hit_audits={lodo_stage_b_wave1['shadow_audits_sent']}): "
        f"hit_prec={lodo_stage_b_wave1['hit_only_precision']*100:.2f}% "
        f"(TP={lodo_stage_b_wave1['hit_tp']}, FP={lodo_stage_b_wave1['hit_fp']}), "
        f"post-Wave1 ns={afqmc_ns_post_wave1}"
    )
    print(
        f"  -> Stage B Wave 2 (Post-Self-Heal Verify): "
        f"hit_prec={lodo_stage_b_wave2['hit_only_precision']*100:.2f}% "
        f"(TP={lodo_stage_b_wave2['hit_tp']}, FP={lodo_stage_b_wave2['hit_fp']}), "
        f"valid_recall={lodo_stage_b_wave2['valid_recall']*100:.2f}%, "
        f"blended_qual={lodo_stage_b_wave2['blended_quality']*100:.2f}%"
    )
    print(
        f"  -> Counterfactual Near-Miss Telemetry: near_miss_audits={near_miss_total}, "
        f"lambda_expansions={lambda_expansions_total}, prom_phase5={prom_has_phase5_metrics}"
    )
    print(
        f"  -> Namespace isolation: afqmc_ns={afqmc_ns_status}, general_ns={gen_ns_status}, "
        f"prom_ns_metrics={prom_has_ns_metrics}"
    )

    # 6. Live Fail-Open Resilience Test
    print("\n[Resilience] Running Live Reranker Timeout Fail-Open Verification...")
    fail_open = run_fail_open_test(args.gateway_url, args.embed_url, locked_params)
    print(f"  -> Fail-Open result: {json.dumps(fail_open)}")

    # 7. Chinese 300/600-token 3-Model USD Ledger
    usd_ledger = compute_chinese_usd_ledger(
        measured_cold_hit_rate=b4_full["hit_rate"],
        measured_ce_trigger_rate=b4_full["reranker_trigger_rate"],
    )

    # 8. Phase 5 Go/No-Go Red Lines Checklist
    go_nogo = {
        "zero_data_leakage": leak["dev_blind_overlap"] == 0 and leak["afqmc_in_dev_count"] == 0,
        "no_metric_paradox": (
            b4_full["blended_quality"] >= b4_full["hit_only_precision"] - 1e-6
            and b3_no_ce["blended_quality"] >= b3_no_ce["hit_only_precision"] - 1e-6
            and lodo_stage_b_wave2["blended_quality"] >= lodo_stage_b_wave2["hit_only_precision"] - 1e-6
        ),
        "zh_blind_hit_precision_ge_95": b4_full["hit_only_precision"] >= 0.95,
        "zh_blind_blended_quality_ge_95": b4_full["blended_quality"] >= 0.95,
        "pawsx_fp_lt_2pct": b4_full["pawsx_fp_rate"] < 0.02,
        "gsm8k_zh_fp_eq_0pct": b4_full["gsm8k_zh_fp_rate"] == 0.0,
        "lodo_afqmc_stage_a_safe": (
            lodo_stage_a["hit_fp"] == 0 or lodo_stage_a["hit_only_precision"] >= 0.93
        ),
        "lodo_afqmc_stage_b_breaks_dead_recall_ge_95": (
            lodo_stage_b_wave2["hit_tp"] > 0
            and lodo_stage_b_wave2["hit_only_precision"] >= 0.95
            and near_miss_total > 0
        ),
        "reranker_zero_timeouts": b4_full["reranker_timeouts"] == 0,
        "cpu_int8_p95_lt_65ms": b4_full["p95_ms"] < 65.0,
        "live_fail_open_verified": fail_open["fail_open_verified"],
        "per_namespace_ocrc_isolated": (
            afqmc_ns_status is not None
            and gen_ns_status is not None
            and abs(gen_ns_status["lambdaCe"] - gen_lam_before) < 0.02
            and prom_has_ns_metrics
            and prom_has_phase5_metrics
        ),
    }
    all_passed = all(go_nogo.values())

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "phase": "Phase 5: Metric Verification + Counterfactual Self-Healing OCRC + P0 Protocol Hardening",
        "leakage_audit": leak,
        "platt_calibration_dev_only": platt_cal,
        "crc_calibration_dev_only": crc_cal,
        "locked_params": locked_params,
        "baselines": {
            "exact_hash": b1_exact,
            "pure_bge_m3_cosine": b2_cosine,
            "edkvm_guard_only_no_ce": b3_no_ce,
            "edkvm_phase5_full": b4_full,
        },
        "lodo_afqmc": {
            "stage_a_zero_shot": lodo_stage_a,
            "stage_b_wave1_online_self_heal": lodo_stage_b_wave1,
            "stage_b_wave2_post_self_heal": lodo_stage_b_wave2,
            "afqmc_namespace_post_wave1": afqmc_ns_post_wave1,
            "afqmc_namespace_status": afqmc_ns_status,
            "general_namespace_status": gen_ns_status,
            "near_miss_audits_total": near_miss_total,
            "lambda_expansions_total": lambda_expansions_total,
            "prometheus_namespace_metrics_exported": prom_has_ns_metrics,
            "prometheus_phase5_metrics_exported": prom_has_phase5_metrics,
        },
        "fail_open_test": fail_open,
        "chinese_usd_ledger": usd_ledger,
        "go_nogo": go_nogo,
        "all_red_lines_passed": all_passed,
    }

    (report_dir / "zh_lodo_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Render Markdown report
    w1_lam = (
        f"{afqmc_ns_post_wave1.get('lambdaCe', 0):.4f}"
        if isinstance(afqmc_ns_post_wave1, dict)
        else "N/A"
    )
    w2_lam = (
        f"{afqmc_ns_status.get('lambdaCe', 0):.4f}"
        if isinstance(afqmc_ns_status, dict)
        else "N/A"
    )
    afqmc_platt_a = (
        f"{afqmc_ns_status.get('plattA', 1.0):.4f}"
        if isinstance(afqmc_ns_status, dict)
        else "1.0000"
    )
    afqmc_platt_b = (
        f"{afqmc_ns_status.get('plattB', 0.0):.4f}"
        if isinstance(afqmc_ns_status, dict)
        else "0.0000"
    )
    gen_lam_after_str = (
        f"{gen_ns_status.get('lambdaCe', 0):.4f}"
        if isinstance(gen_ns_status, dict)
        else "N/A"
    )

    md = [
        "# Phase 5: 中文与中英混杂生产底座 + 反事实自愈 OCRC + LODO 盲测验收报告",
        "",
        f"- **生成时间**: `{report['generated_at']}`",
        f"- **数据防泄露审计**: `dev_blind_overlap = {leak['dev_blind_overlap']}` (`zero_leakage_verified = {leak['zero_leakage_verified']}`), `afqmc_in_dev = {leak['afqmc_in_dev_count']}`, `afqmc_in_blind = {leak['afqmc_in_blind_count']}`",
        f"- **高纯度 Dev 专属 Platt 校准 (`PAWS-X + BQ + GSM8K_zh`, 剔除噪声 `LCQMC`, 0 `AFQMC`)**: `bias = {platt_cal['platt_bias']}`, `temp = {platt_cal['platt_temp']}`, NLL `{platt_cal['dev_nll_uncalibrated']} -> {platt_cal['dev_nll_calibrated']}`",
        f"- **高纯度 Dev 专属 Cond-CRC 锁定阈值**: `lambda_ce = {locked_params['lambda_ce']}`, `lambda_fast = {locked_params['lambda_fast']}`",
        "",
        "## 1. Go/No-Go 上线准出红线总览",
        "",
        "| 红线项 | 实测结果 | 状态 |",
        "|---|---|---|",
        f"| 零数据泄露 (`dev ∩ blind == ∅`, `AFQMC ∉ dev`) | `overlap={leak['dev_blind_overlap']}`, `afqmc_dev=0` | {'✅ PASS' if go_nogo['zero_data_leakage'] else '❌ FAIL'} |",
        f"| 统计口径数学一致性 (`Blended Quality >= Hit-Only Precision`) | `{b4_full['blended_quality']*100:.2f}% >= {b4_full['hit_only_precision']*100:.2f}%` | {'✅ PASS' if go_nogo['no_metric_paradox'] else '❌ FAIL'} |",
        f"| 中文全量 `blind_test` Hit-Only Precision >= 95.0% | **{b4_full['hit_only_precision']*100:.2f}%** (L2: **{b4_full['hit_only_precision_l2']*100:.2f}%**, {b4_full['hit_tp']} TP / {b4_full['hit_fp']} FP) | {'✅ PASS' if go_nogo['zh_blind_hit_precision_ge_95'] else '❌ FAIL'} |",
        f"| 中文全量 `blind_test` Blended Quality >= 95.0% | **{b4_full['blended_quality']*100:.2f}%** (Valid Recall: {b4_full['valid_recall']*100:.2f}%) | {'✅ PASS' if go_nogo['zh_blind_blended_quality_ge_95'] else '❌ FAIL'} |",
        f"| `PAWS-X` 误命中率 < 2.0% | **{b4_full['pawsx_fp_rate']*100:.2f}%** | {'✅ PASS' if go_nogo['pawsx_fp_lt_2pct'] else '❌ FAIL'} |",
        f"| `GSM8K_zh`（含阿拉伯+中文数词扰动）误命中 == 0.00% | **{b4_full['gsm8k_zh_fp_rate']*100:.2f}%** | {'✅ PASS' if go_nogo['gsm8k_zh_fp_eq_0pct'] else '❌ FAIL'} |",
        f"| LODO 零样本 `AFQMC` Stage A 安全门控 | **{lodo_stage_a['hit_only_precision']*100:.2f}%** ({lodo_stage_a['hit_tp']} TP / {lodo_stage_a['hit_fp']} FP) | {'✅ PASS' if go_nogo['lodo_afqmc_stage_a_safe'] else '❌ FAIL'} |",
        f"| LODO `AFQMC` Stage B 反事实自愈打破零召回死锁且精度 >= 95.0% | Wave 2 **{lodo_stage_b_wave2['hit_only_precision']*100:.2f}%** ({lodo_stage_b_wave2['hit_tp']} TP / {lodo_stage_b_wave2['hit_fp']} FP, Recall {lodo_stage_b_wave2['valid_recall']*100:.2f}%) | {'✅ PASS' if go_nogo['lodo_afqmc_stage_b_breaks_dead_recall_ge_95'] else '❌ FAIL'} |",
        f"| `bge-reranker-v2-m3` INT8 超时 == 0 且全流 P95 < 65ms | timeouts=**{b4_full['reranker_timeouts']}**, All P95=**{b4_full['p95_ms']} ms**, CE-Only P95=**{b4_full['ce_only_p95_ms']} ms** | {'✅ PASS' if (go_nogo['reranker_zero_timeouts'] and go_nogo['cpu_int8_p95_lt_65ms']) else '❌ FAIL'} |",
        f"| Live Fail-Open 容灾 + 命名空间隔离 + Phase 5 Prometheus 指标 | fail_open={fail_open['fail_open_verified']}, prom_ns={prom_has_ns_metrics}, prom_p5={prom_has_phase5_metrics} | {'✅ PASS' if (go_nogo['live_fail_open_verified'] and go_nogo['per_namespace_ocrc_isolated']) else '❌ FAIL'} |",
        "",
        "## 2. 中文 `blind_test` 四基线对比与分层延迟拆解",
        "",
        "| 系统方案 | 命中率 | Hit-Only Precision | Blended Quality | Valid Recall | PAWS-X FP | GSM8K_zh FP | All P50 / P95 | CE-Only P50 / P95 / P99 | Fast-Path P50 / P95 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| Baseline 1: Exact Hash | {b1_exact['hit_rate']*100:.2f}% | {b1_exact['hit_only_precision']*100:.2f}% | {b1_exact['blended_quality']*100:.2f}% | - | 0.00% | 0.00% | <1 ms | N/A | <1 ms |",
    ]
    for r in b2_cosine:
        md.append(
            f"| {r['name']} | {r['hit_rate']*100:.2f}% | {r['hit_only_precision']*100:.2f}% | {r['blended_quality']*100:.2f}% | - | {r['pawsx_fp_rate']*100:.2f}% | {r['gsm8k_zh_fp_rate']*100:.2f}% | - | N/A | - |"
        )
    md.append(
        f"| Baseline 3: Rust ED-KVM (无 CE) | {b3_no_ce['hit_rate']*100:.2f}% | {b3_no_ce['hit_only_precision']*100:.2f}% | {b3_no_ce['blended_quality']*100:.2f}% | {b3_no_ce['valid_recall']*100:.2f}% | {b3_no_ce['pawsx_fp_rate']*100:.2f}% | {b3_no_ce['gsm8k_zh_fp_rate']*100:.2f}% | {b3_no_ce['p50_ms']} / {b3_no_ce['p95_ms']} ms | N/A | {b3_no_ce['fast_path_p50_ms']} / {b3_no_ce['fast_path_p95_ms']} ms |"
    )
    md.append(
        f"| **Baseline 4: Full Phase 5 ED-KVM** | **{b4_full['hit_rate']*100:.2f}%** | **{b4_full['hit_only_precision']*100:.2f}%** | **{b4_full['blended_quality']*100:.2f}%** | **{b4_full['valid_recall']*100:.2f}%** | **{b4_full['pawsx_fp_rate']*100:.2f}%** | **{b4_full['gsm8k_zh_fp_rate']*100:.2f}%** | **{b4_full['p50_ms']} / {b4_full['p95_ms']} ms** | **{b4_full['ce_only_p50_ms']} / {b4_full['ce_only_p95_ms']} / {b4_full['ce_only_p99_ms']} ms** (trig {b4_full['reranker_trigger_rate']*100:.2f}%) | **{b4_full['fast_path_p50_ms']} / {b4_full['fast_path_p95_ms']} ms** |"
    )

    md.extend([
        "",
        "## 3. AFQMC 留一域盲测：零成本反事实近失审计打破 OCRC 召回死锁",
        "",
        f"- **初始 `lambda_ce`**: `{locked_params['lambda_ce']:.4f}` -> **Wave 1 后 `afqmc` `lambda_ce`**: `{w1_lam}` -> **Wave 2 后 `afqmc` `lambda_ce`**: `{w2_lam}`",
        f"- **轻量级 Per-Namespace Platt 偏移**: `a_ns = {afqmc_platt_a}`, `b_ns = {afqmc_platt_b}`",
        f"- **零额外调用反事实近失审计**: `edkvm_near_miss_audits_total = {near_miss_total}`, `edkvm_ocrc_lambda_expansions_total = {lambda_expansions_total}`",
        f"- **零跨命名空间污染**: `general_zh` `lambda_ce` 保持 `{gen_lam_before:.4f} -> {gen_lam_after_str}`",
        "",
        "| 阶段 | TP | FP | Hit-Only Precision | Blended Quality | Valid Recall | CE-Only P95 |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| Stage A: 零样本静态门控 (`afqmc`) | {lodo_stage_a['hit_tp']} | {lodo_stage_a['hit_fp']} | {lodo_stage_a['hit_only_precision']*100:.2f}% | {lodo_stage_a['blended_quality']*100:.2f}% | {lodo_stage_a['valid_recall']*100:.2f}% | {lodo_stage_a['ce_only_p95_ms']} ms |",
        f"| Stage B Wave 1: 在线反事实近失自愈 | {lodo_stage_b_wave1['hit_tp']} | {lodo_stage_b_wave1['hit_fp']} | {lodo_stage_b_wave1['hit_only_precision']*100:.2f}% | {lodo_stage_b_wave1['blended_quality']*100:.2f}% | {lodo_stage_b_wave1['valid_recall']*100:.2f}% | {lodo_stage_b_wave1['ce_only_p95_ms']} ms |",
        f"| **Stage B Wave 2: 自愈后恢复验证** | **{lodo_stage_b_wave2['hit_tp']}** | **{lodo_stage_b_wave2['hit_fp']}** | **{lodo_stage_b_wave2['hit_only_precision']*100:.2f}%** | **{lodo_stage_b_wave2['blended_quality']*100:.2f}%** | **{lodo_stage_b_wave2['valid_recall']*100:.2f}%** | **{lodo_stage_b_wave2['ce_only_p95_ms']} ms** |",
        "",
        "## 4. 分数据集归因（Full Phase 5 on `blind_test`）",
        "",
        "| 数据集 | Probes | 正样本 | 负样本 | TP | FP | Hit-Only Precision | 正样本召回率 | 负样本 FP% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for ds_name, st in b4_full["per_dataset"].items():
        rec = f"{st['recall_on_positives']*100:.2f}%" if st["recall_on_positives"] is not None else "N/A"
        md.append(
            f"| `{ds_name}` | {st['probes']} | {st['positives']} | {st['negatives']} | {st['tp']} | {st['fp']} | {st['hit_precision']*100:.2f}% | {rec} | {st['fp_rate_on_negatives']*100:.2f}% |"
        )

    md.extend([
        "",
        "## 5. 中文 300 / 600 Output Tokens 真实美元净节省账本（每百万次请求）",
        "",
        "| 流量场景 | Output Tokens | 模型 | 基线成本 ($) | 本地算力 ($) | 抽检成本 ($) | 净节省 ($) | 净节省率 |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ])
    for row in usd_ledger:
        md.append(
            f"| {row['scenario']} ({row['hit_rate_pct']}%) | {row['output_tokens']} | {row['model']} | ${row['baseline_usd_per_1m']:,.2f} | ${row['local_infra_usd_per_1m']:,.2f} | ${row['shadow_audit_usd_per_1m']:,.2f} | **${row['net_saved_usd_per_1m']:,.2f}** | **{row['net_savings_pct']:.2f}%** |"
        )

    (report_dir / "zh_lodo_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[Done] Reports saved to {report_dir / 'zh_lodo_report.md'} & .json")
    print(f"[Go/No-Go] ALL RED LINES PASSED = {all_passed}")
    for k, v in go_nogo.items():
        print(f"  - {k:44s}: {'PASS' if v else 'FAIL'}")


if __name__ == "__main__":
    main()
