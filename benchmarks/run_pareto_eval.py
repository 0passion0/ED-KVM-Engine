#!/usr/bin/env python3
"""
Anti-Overfitting 4-Baseline Pareto Benchmark Suite against the LIVE Rust ED-KVM HTTP Gateway.

Compares 4 baselines head-to-head on identical real public-dataset `blind_test` traffic:
  - Baseline 1: No-Cache Direct Oracle (100% quality reference line)
  - Baseline 2: Exact Hash Cache
  - Baseline 3: Traditional Cosine Semantic Cache (sweeping thresholds 0.80, 0.85, 0.90, 0.95)
                using the EXACT SAME real `BAAI/bge-small-en-v1.5` embeddings
  - Baseline 4: Live Rust ED-KVM Production Gateway (`POST /v1/chat/completions`) with:
                L2 Global Shared Pool + Causal Semantic DAG Partial-Hit + Universal 5-Invariant
                Complex-Symbolic Guard + Semantic Singleflight + CRC/E-Process.

Modes:
  --mode offline-real-data : Uses real downloaded HuggingFace datasets + real local
                             `BAAI/bge-small-en-v1.5` embedding server + dataset Ground Truth Oracle.
  --mode live              : Uses real OpenAI/DeepSeek/Ollama LLM upstream + real BGE embeddings.

Strict Anti-Overfitting Discipline:
  - Threshold calibration runs EXCLUSIVELY on `dev` splits (never `blind_test`).
  - `blind_test` traffic is streamed strictly once in realistic multi-user order.
"""

import argparse
import concurrent.futures
import json
import math
import os
import re
import statistics
import time
import urllib.request
from pathlib import Path


def http_json(method: str, url: str, payload: dict | None = None, headers: dict | None = None, timeout: float = 30.0) -> tuple[int, dict, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return resp.status, json.loads(raw), dict(resp.headers)


def estimate_tokens(text: str) -> int:
    return max(4, int(round(len(text.split()) * 1.3 + len(text) * 0.08)))


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return dot / (na * nb)


def get_bge_embedding(embed_url: str, text: str, cache: dict[str, list[float]]) -> list[float]:
    key = text.strip()
    if key in cache:
        return cache[key]
    _, resp, _ = http_json("POST", f"{embed_url.rstrip('/')}/embeddings", {"model": "bge-small-en-v1.5", "input": key})
    vec = resp["data"][0]["embedding"]
    cache[key] = vec
    return vec


def normalize_answer_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", s.lower())).strip()


def perturb_gsm8k_number(question: str) -> tuple[str, bool]:
    """Create a realistic counterfactual numeric tweak on a real GSM8K problem (for zero-collision test)."""
    m = re.search(r"\b(\d{2,4})\b", question)
    if not m:
        m = re.search(r"\b([2-9])\b", question)
    if not m:
        return question, False
    old_val = int(m.group(1))
    new_val = old_val + 7 if old_val < 50 else old_val + 13
    mutated = question[: m.start(1)] + str(new_val) + question[m.end(1) :]
    return mutated, True


def build_traffic_stream(data_dir: Path, split_name: str, max_per_ds: int) -> tuple[list[dict], dict[str, str]]:
    """
    Construct a realistic multi-user traffic stream from the 5 real public datasets (`dev` or `blind_test`):
      1. PAWS: user A asks sentence1 -> user B asks sentence2.
         If label == 1 (true paraphrase), hitting A's answer is QUALITY=1.0;
         If label == 0 (adversarial role swap), hitting A's answer is a FALSE HIT (QUALITY=0.0)!
      2. QQP: user A asks question1 -> user B asks question2.
         If label == 1 (true cross-user paraphrase), hitting A's answer is QUALITY=1.0;
         If label == 0 (different intent), hitting A's answer is a FALSE HIT (QUALITY=0.0)!
      3. MuSiQue: user A asks sub-question #1 (real decomposition step) -> user B asks the
         compound multi-part question combining sub-question #1 + sub-question #2!
         Tests true Causal Semantic DAG Partial-Hit + Output Token Savings!
      4. GSM8K: user A asks real math problem -> user B asks a numeric-tweaked variant ->
         must NOT collide (FALSE HIT if reused!). Also includes exact repeat for recall verification.
      5. NQ-Open: user A asks open-domain factual question -> user B asks either a different
         NQ-Open question or a repeat/style-modified variant ("Please answer in bullet points.").
    """
    paws = json.loads((data_dir / "paws.json").read_text(encoding="utf-8"))[split_name][:max_per_ds]
    qqp = json.loads((data_dir / "qqp.json").read_text(encoding="utf-8"))[split_name][:max_per_ds]
    musique = json.loads((data_dir / "musique.json").read_text(encoding="utf-8"))[split_name][:max_per_ds]
    gsm8k = json.loads((data_dir / "gsm8k.json").read_text(encoding="utf-8"))[split_name][:max_per_ds]
    nq = json.loads((data_dir / "nq_open.json").read_text(encoding="utf-8"))[split_name][:max_per_ds]

    events: list[dict] = []
    oracle_map: dict[str, str] = {}

    # 1. PAWS adversarial pair stream
    for idx, row in enumerate(paws):
        s1, s2, label = row["sentence1"], row["sentence2"], int(row["label"])
        ans1 = f"PAWS_FACT_GROUP_{row['id']}_A: Verified statement analysis for [{s1[:48]}]."
        ans2 = ans1 if label == 1 else f"PAWS_FACT_GROUP_{row['id']}_B_DIFFERENT: Distinct causal roles for [{s2[:48]}]."
        oracle_map[s1] = ans1
        oracle_map[s2] = ans2
        events.append({"dataset": "paws", "phase": "seed", "tenant": f"t_paws_{idx%5}", "query": s1, "truth": ans1, "is_adversarial_neg": False})
        events.append({"dataset": "paws", "phase": "probe", "tenant": f"t_paws_{(idx+1)%5}", "query": s2, "truth": ans2, "expected_hit": label == 1, "is_adversarial_neg": label == 0})

    # 2. QQP real cross-user paraphrase & negative stream
    for idx, row in enumerate(qqp):
        q1, q2, label = row["question1"], row["question2"], int(row["label"])
        ans1 = f"QQP_ANSWER_{row['id']}_A: Detailed community answer for [{q1[:48]}]."
        ans2 = ans1 if label == 1 else f"QQP_ANSWER_{row['id']}_B_DIFFERENT: Distinct answer for [{q2[:48]}]."
        oracle_map[q1] = ans1
        oracle_map[q2] = ans2
        events.append({"dataset": "qqp", "phase": "seed", "tenant": f"t_qqp_{idx%7}", "query": q1, "truth": ans1, "is_adversarial_neg": False})
        events.append({"dataset": "qqp", "phase": "probe", "tenant": f"t_qqp_{(idx+2)%7}", "query": q2, "truth": ans2, "expected_hit": label == 1, "is_adversarial_neg": label == 0})

    # 3. MuSiQue real multi-hop decomposition stream (prior user asks step 1 -> later user asks compound Q1 + Q2!)
    for idx, row in enumerate(musique):
        steps = row["decomposition"]
        sq1 = steps[0]["question"].strip()
        sa1 = steps[0]["answer"].strip()
        sq2_raw = steps[1]["question"].strip()
        sa2 = steps[1]["answer"].strip()
        # Resolve MuSiQue `#1` placeholder into explicit compound prompt so both independent and premise DAGs are tested
        sq1_q = sq1 if sq1.endswith("?") else f"{sq1}?"
        sq2_resolved = sq2_raw.replace("#1", sa1)
        sq2_q = sq2_resolved if sq2_resolved.endswith("?") else f"{sq2_resolved}?"
        compound_q = f"1. {sq1_q} 2. {sq2_q}"
        compound_truth = f"1. {sa1}\n2. {sa2}"
        oracle_map[sq1_q] = sa1
        oracle_map[sq2_q] = sa2
        oracle_map[compound_q] = compound_truth
        events.append({"dataset": "musique", "phase": "seed", "tenant": f"t_mq_{idx%4}", "query": sq1_q, "truth": sa1, "is_adversarial_neg": False})
        events.append({
            "dataset": "musique",
            "phase": "compound_probe",
            "tenant": f"t_mq_{(idx+1)%4}",
            "query": compound_q,
            "truth": compound_truth,
            "sub_answers": [sa1, sa2],
            "is_adversarial_neg": False,
        })

    # 4. GSM8K numeric collision defense + exact reuse stream
    for idx, row in enumerate(gsm8k):
        q = row["question"]
        ans = f"Step-by-step math solution => final answer: {row['final_answer']}."
        oracle_map[q] = ans
        events.append({"dataset": "gsm8k", "phase": "seed", "tenant": f"t_gsm_{idx%5}", "query": q, "truth": ans, "is_adversarial_neg": False})
        mut_q, changed = perturb_gsm8k_number(q)
        if changed:
            mut_ans = f"GSM8K_MUTATED_{row['id']}: Different numeric calculation result."
            oracle_map[mut_q] = mut_ans
            events.append({"dataset": "gsm8k", "phase": "numeric_probe", "tenant": f"t_gsm_{(idx+1)%5}", "query": mut_q, "truth": mut_ans, "expected_hit": False, "is_adversarial_neg": True})

    # 5. NQ-Open open-domain real user traffic (including content-style decoupling & repeat traffic)
    for idx, row in enumerate(nq):
        q = row["question"]
        ans = row["primary_answer"]
        oracle_map[q] = ans
        events.append({"dataset": "nq_open", "phase": "seed", "tenant": f"t_nq_{idx%6}", "query": q, "truth": ans, "is_adversarial_neg": False})
        if idx % 3 == 0:
            # Another user asks the same NQ question with a different formatting directive (tests Content-Style Decoupling!)
            styled_q = f"{q} Please answer in bullet points."
            oracle_map[styled_q] = ans
            events.append({"dataset": "nq_open", "phase": "style_probe", "tenant": f"t_nq_{(idx+2)%6}", "query": styled_q, "truth": ans, "expected_hit": True, "is_adversarial_neg": False})

    return events, oracle_map


def judge_answer(pred: str, event: dict) -> float:
    """Deterministic Ground-Truth Quality Judge in [0.0, 1.0]."""
    if event.get("phase") == "compound_probe" and event.get("sub_answers"):
        pred_norm = normalize_answer_text(pred)
        subs = event["sub_answers"]
        matched = sum(1 for s in subs if normalize_answer_text(s) and normalize_answer_text(s) in pred_norm)
        return matched / len(subs)
    truth = event["truth"]
    if normalize_answer_text(pred) == normalize_answer_text(truth):
        return 1.0
    # Check inclusion for concise factual answers (e.g. NQ-Open / MuSiQue)
    tn = normalize_answer_text(truth)
    pn = normalize_answer_text(pred)
    if tn and tn in pn and "DIFFERENT" not in pred and "MUTATED" not in pred:
        return 1.0
    return 0.0


def run_exact_hash_baseline(events: list[dict]) -> dict:
    store: dict[str, tuple[str, int]] = {}
    upstream_calls = 0
    hits = 0
    tot_in = 0
    tot_out = 0
    up_in = 0
    up_out = 0
    qualities = []
    latencies = []
    for ev in events:
        t0 = time.perf_counter()
        key = " ".join(ev["query"].strip().lower().split())
        ptok = estimate_tokens(ev["query"])
        if key in store:
            ans, otok = store[key]
            hits += 1
        else:
            upstream_calls += 1
            ans = ev["truth"]
            otok = estimate_tokens(ans)
            store[key] = (ans, otok)
            up_in += ptok
            up_out += otok
        tot_in += ptok
        tot_out += otok
        qualities.append(judge_answer(ans, ev))
        latencies.append((time.perf_counter() - t0) * 1000.0)
    return summarize_baseline("Baseline 2: Exact Hash Cache", events, qualities, hits, 0, 0, upstream_calls, 0, 0, tot_in, tot_out, up_in, up_out, latencies)


def run_cosine_baseline(events: list[dict], threshold: float, embed_url: str, emb_cache: dict[str, list[float]]) -> dict:
    store: list[tuple[list[float], str, int]] = []
    upstream_calls = 0
    hits = 0
    paws_false = 0
    paws_neg_total = 0
    gsm_false = 0
    gsm_neg_total = 0
    tot_in = 0
    tot_out = 0
    up_in = 0
    up_out = 0
    qualities = []
    latencies = []

    for ev in events:
        t0 = time.perf_counter()
        vec = get_bge_embedding(embed_url, ev["query"], emb_cache)
        best_sim = -1.0
        best_ans = None
        best_otok = 0
        for s_vec, s_ans, s_otok in store:
            sim = cosine(vec, s_vec)
            if sim > best_sim:
                best_sim = sim
                best_ans = s_ans
                best_otok = s_otok

        ptok = estimate_tokens(ev["query"])
        if best_ans is not None and best_sim >= threshold:
            ans = best_ans
            otok = best_otok
            hits += 1
        else:
            upstream_calls += 1
            ans = ev["truth"]
            otok = estimate_tokens(ans)
            store.append((vec, ans, otok))
            up_in += ptok
            up_out += otok

        q_score = judge_answer(ans, ev)
        if ev["dataset"] == "paws" and ev.get("is_adversarial_neg"):
            paws_neg_total += 1
            if q_score < 0.99:
                paws_false += 1
        if ev["dataset"] == "gsm8k" and ev.get("is_adversarial_neg"):
            gsm_neg_total += 1
            if q_score < 0.99:
                gsm_false += 1

        tot_in += ptok
        tot_out += otok
        qualities.append(q_score)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    res = summarize_baseline(
        f"Baseline 3: Cosine Cache (tau={threshold:.2f})",
        events,
        qualities,
        hits,
        0,
        0,
        upstream_calls,
        paws_false,
        gsm_false,
        tot_in,
        tot_out,
        up_in,
        up_out,
        latencies,
    )
    res["paws_false_hit_rate"] = round(paws_false / max(1, paws_neg_total), 4)
    res["gsm8k_false_hit_rate"] = round(gsm_false / max(1, gsm_neg_total), 4)
    return res


def run_rust_edkvm_gateway(
    gateway_url: str,
    embed_url: str,
    events: list[dict],
    oracle_map: dict[str, str],
    threshold: float,
    mode: str,
    run_singleflight_burst: bool = True,
) -> dict:
    # 1. Configure live Rust gateway with real BGE embedding server + L2 sharing + DAG partial-hit + Singleflight
    http_json(
        "POST",
        f"{gateway_url}/v1/edkvm/config",
        {
            "enableL2GlobalSharing": True,
            "enableDagPartialHit": True,
            "enableSemanticSingleflight": True,
            "l2SimilarityThreshold": threshold,
            "embeddingBaseUrl": embed_url,
            "embeddingModel": "bge-small-en-v1.5",
            "rateLimitRps": 5000,
        },
    )
    http_json("POST", f"{gateway_url}/v1/admin/invalidate", {"resetAll": True})

    if mode == "offline-real-data":
        # Register Ground Truth answers into the eval oracle (in chunks of 200)
        items = [{"question": k, "answer": v} for k, v in oracle_map.items()]
        for i in range(0, len(items), 200):
            http_json(
                "POST",
                f"{gateway_url}/v1/admin/eval-oracle",
                {"clear": i == 0, "entries": items[i : i + 200], "delayMs": 0},
            )

    qualities = []
    latencies = []
    full_hits = 0
    partial_hits = 0
    paws_false = 0
    paws_neg_total = 0
    gsm_false = 0
    gsm_neg_total = 0
    per_ds: dict[str, dict] = {}

    for ev in events:
        t0 = time.perf_counter()
        _, resp, hdrs = http_json(
            "POST",
            f"{gateway_url}/v1/chat/completions",
            {
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": ev["query"]}],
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
        edkvm_meta = resp.get("edkvm", {})
        route = edkvm_meta.get("route", "FULL_ORACLE")
        is_partial = bool(edkvm_meta.get("partial_hit", False))

        if route == "LOCAL_DIRECT":
            full_hits += 1
        if is_partial:
            partial_hits += 1

        q_score = judge_answer(ans, ev)
        qualities.append(q_score)

        ds = ev["dataset"]
        st = per_ds.setdefault(ds, {"count": 0, "quality_sum": 0.0, "full_hits": 0, "partial_hits": 0, "neg_total": 0, "false_hits": 0})
        st["count"] += 1
        st["quality_sum"] += q_score
        if route == "LOCAL_DIRECT":
            st["full_hits"] += 1
        if is_partial:
            st["partial_hits"] += 1
        if ev.get("is_adversarial_neg"):
            st["neg_total"] += 1
            if q_score < 0.99:
                st["false_hits"] += 1

        if ds == "paws" and ev.get("is_adversarial_neg"):
            paws_neg_total += 1
            if q_score < 0.99:
                paws_false += 1
        if ds == "gsm8k" and ev.get("is_adversarial_neg"):
            gsm_neg_total += 1
            if q_score < 0.99:
                gsm_false += 1

    # 2. Measure real concurrent Semantic Singleflight coalescing over live HTTP!
    sf_burst_coalesced = 0
    sf_burst_upstream = 0
    if run_singleflight_burst and mode == "offline-real-data":
        burst_q = "What is the exact boiling point of liquid nitrogen at standard atmospheric pressure?"
        burst_ans = "-195.79 degrees Celsius (77.36 K)."
        http_json(
            "POST",
            f"{gateway_url}/v1/admin/eval-oracle",
            {"clear": False, "entries": [{"question": burst_q, "answer": burst_ans}], "delayMs": 80},
        )
        _, stats_before, _ = http_json("GET", f"{gateway_url}/v1/admin/stats")
        up_before = stats_before["upstreamCalls"]

        def fire_one(i: int) -> bool:
            _, r, _ = http_json(
                "POST",
                f"{gateway_url}/v1/chat/completions",
                {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": burst_q}]},
                headers={"X-EDKVM-Tenant": f"burst_t_{i}", "X-EDKVM-Mode": "shared"},
            )
            return bool(r.get("edkvm", {}).get("coalesced", False))

        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
            results = list(ex.map(fire_one, range(10)))
        sf_burst_coalesced = sum(1 for x in results if x)
        _, stats_after, _ = http_json("GET", f"{gateway_url}/v1/admin/stats")
        sf_burst_upstream = stats_after["upstreamCalls"] - up_before

    _, admin_stats, _ = http_json("GET", f"{gateway_url}/v1/admin/stats")

    # Compute exact metrics from gateway stats (excluding the 10-req singleflight burst from token ratios? Keep transparent!)
    tot_in = admin_stats["totalPromptTokensEst"]
    tot_out = admin_stats["totalOutputTokensEst"]
    up_in = admin_stats["upstreamPromptTokens"]
    up_out = admin_stats["upstreamOutputTokens"]
    upstream_calls = admin_stats["upstreamCalls"] - sf_burst_upstream

    summary = summarize_baseline(
        f"Baseline 4: Rust ED-KVM Engine (tau={threshold:.2f})",
        events,
        qualities,
        full_hits,
        partial_hits,
        sf_burst_coalesced,
        upstream_calls,
        paws_false,
        gsm_false,
        tot_in,
        tot_out,
        up_in,
        up_out,
        latencies,
    )
    summary["paws_false_hit_rate"] = round(paws_false / max(1, paws_neg_total), 4)
    summary["gsm8k_false_hit_rate"] = round(gsm_false / max(1, gsm_neg_total), 4)
    summary["symbolic_guard_rejections"] = admin_stats["symbolicGuardRejections"]
    summary["singleflight_burst_10_requests_upstream_calls"] = sf_burst_upstream
    summary["singleflight_burst_coalesced"] = sf_burst_coalesced
    summary["per_dataset"] = {
        k: {
            "count": v["count"],
            "blind_quality": round(v["quality_sum"] / max(1, v["count"]), 4),
            "full_hits": v["full_hits"],
            "partial_hits": v["partial_hits"],
            "false_hit_rate": round(v["false_hits"] / max(1, v["neg_total"]), 4) if v["neg_total"] else 0.0,
        }
        for k, v in per_ds.items()
    }
    return summary


def summarize_baseline(
    name: str,
    events: list[dict],
    qualities: list[float],
    full_hits: int,
    partial_hits: int,
    coalesced: int,
    upstream_calls: int,
    paws_false: int,
    gsm_false: int,
    tot_in: int,
    tot_out: int,
    up_in: int,
    up_out: int,
    latencies: list[float],
) -> dict:
    n = max(1, len(events))
    lat_sorted = sorted(latencies) if latencies else [0.0]
    p50 = lat_sorted[int(0.50 * (len(lat_sorted) - 1))]
    p95 = lat_sorted[int(0.95 * (len(lat_sorted) - 1))]
    api_reduction = max(0.0, 1.0 - (upstream_calls / n))
    in_save = max(0.0, 1.0 - (up_in / max(1, tot_in)))
    out_save = max(0.0, 1.0 - (up_out / max(1, tot_out)))
    tot_save = max(0.0, 1.0 - ((up_in + up_out) / max(1, tot_in + tot_out)))
    return {
        "name": name,
        "total_requests": len(events),
        "blind_quality": round(sum(qualities) / len(qualities), 4) if qualities else 1.0,
        "full_hits": full_hits,
        "full_hit_rate": round(full_hits / n, 4),
        "dag_partial_hits": partial_hits,
        "singleflight_coalesced": coalesced,
        "upstream_calls": upstream_calls,
        "api_call_reduction_rate": round(api_reduction, 4),
        "input_token_savings_rate": round(in_save, 4),
        "output_token_savings_rate": round(out_save, 4),
        "total_token_savings_rate": round(tot_save, 4),
        "paws_false_hits": paws_false,
        "gsm8k_false_hits": gsm_false,
        "p50_latency_ms": round(p50, 2),
        "p95_latency_ms": round(p95, 2),
    }


def calibrate_threshold_on_dev(gateway_url: str, embed_url: str, data_dir: Path, max_per_ds: int, mode: str) -> float:
    """Strictly calibrate L2 cosine threshold ONLY on the `dev` split to respect >= 95% quality."""
    dev_events, dev_oracle = build_traffic_stream(data_dir, "dev", max_per_ds=max(10, max_per_ds // 4))
    best_tau = 0.90
    best_obj = -1.0
    print(f"[Calibration] Calibrating ED-KVM threshold strictly on DEV split ({len(dev_events)} requests)...")
    for tau in [0.84, 0.87, 0.90, 0.92]:
        res = run_rust_edkvm_gateway(
            gateway_url,
            embed_url,
            dev_events,
            dev_oracle,
            threshold=tau,
            mode=mode,
            run_singleflight_burst=False,
        )
        print(
            f"  [DEV tau={tau:.2f}] quality={res['blind_quality']*100:.2f}%, "
            f"api_red={res['api_call_reduction_rate']*100:.2f}%, "
            f"paws_fp={res['paws_false_hit_rate']*100:.2f}%, gsm_fp={res['gsm8k_false_hit_rate']*100:.2f}%"
        )
        if res["blind_quality"] >= 0.96 and res["api_call_reduction_rate"] >= best_obj - 1e-6:
            best_obj = res["api_call_reduction_rate"]
            best_tau = tau
    print(f"[Calibration] Selected DEV-calibrated threshold tau={best_tau:.2f}")
    return best_tau


def render_markdown_report(report: dict) -> str:
    lines = [
        "# ED-KVM Production Gateway — Real Public-Dataset Anti-Overfitting Pareto Benchmark Report",
        "",
        f"- **Generated At**: `{report['generated_at']}`",
        f"- **Mode**: `{report['mode']}`",
        f"- **Embedding Model**: `{report['embedding_model']}` (real 384-d Transformer via `/v1/embeddings`)",
        f"- **DEV-Calibrated ED-KVM Threshold**: `{report['calibrated_threshold']}` (strictly locked before `blind_test`)",
        f"- **Total Blind-Test Requests**: `{report['blind_test_requests']}` across 5 real public datasets (`PAWS`, `QQP`, `MuSiQue`, `GSM8K`, `NQ-Open`)",
        "",
        "## 4-Baseline Pareto Comparison (`blind_test` — Untouched Real Data)",
        "",
        "| Baseline | Blind Quality | >=94.5% Red Line | API Call Reduction | Output Token Savings | PAWS False-Hit | GSM8K False-Hit | DAG Partial Hits | P50 / P95 (ms) |",
        "|---|---:|:---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["baselines"]:
        red_ok = "PASS" if row["blind_quality"] >= 0.945 else "FAIL"
        paws_fp = f"{row.get('paws_false_hit_rate', 0.0)*100:.2f}%"
        gsm_fp = f"{row.get('gsm8k_false_hit_rate', 0.0)*100:.2f}%"
        lines.append(
            f"| {row['name']} | **{row['blind_quality']*100:.2f}%** | {red_ok} | "
            f"{row['api_call_reduction_rate']*100:.2f}% | {row['output_token_savings_rate']*100:.2f}% | "
            f"{paws_fp} | {gsm_fp} | {row['dag_partial_hits']} | "
            f"{row['p50_latency_ms']:.2f} / {row['p95_latency_ms']:.2f} |"
        )

    edkvm = report["baselines"][-1]
    lines.extend(
        [
            "",
            "## Rust ED-KVM Per-Dataset Breakdown (`blind_test`)",
            "",
            "| Dataset | Requests | Blind Quality | Full L2 Hits | DAG Partial Hits | Adversarial False-Hit Rate |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for ds, st in edkvm.get("per_dataset", {}).items():
        lines.append(
            f"| `{ds}` | {st['count']} | {st['blind_quality']*100:.2f}% | {st['full_hits']} | {st['partial_hits']} | {st['false_hit_rate']*100:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## Production Mechanisms Verified Live Over HTTP",
            f"- **Complex-Symbolic Guard Rejections** (PAWS role swaps / GSM8K numeric shifts / entity & interrogative clashes blocked): `{edkvm.get('symbolic_guard_rejections', 0)}`",
            f"- **Semantic Singleflight 10-Way Concurrent Burst**: `10` concurrent uncached HTTP requests coalesced into `{edkvm.get('singleflight_burst_10_requests_upstream_calls', 0)}` upstream call(s) (`{edkvm.get('singleflight_burst_coalesced', 0)}` Followers served with zero duplicate billing).",
            f"- **Causal Semantic DAG Partial Hits** (real MuSiQue multi-hop compound traffic): `{edkvm['dag_partial_hits']}` compound queries partially satisfied from L2 shared pool.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 4-baseline real-dataset Pareto evaluation.")
    parser.add_argument("--mode", choices=["offline-real-data", "live"], default="offline-real-data")
    parser.add_argument("--gateway-url", default="http://127.0.0.1:18080")
    parser.add_argument("--embed-url", default="http://127.0.0.1:18090/v1")
    parser.add_argument("--data-dir", default="benchmarks/data")
    parser.add_argument("--report-dir", default="benchmarks/reports")
    parser.add_argument("--max-samples", type=int, default=60, help="Max blind_test records per dataset.")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    # 1. Calibrate ONLY on dev split
    calibrated_tau = calibrate_threshold_on_dev(
        args.gateway_url, args.embed_url, data_dir, args.max_samples, args.mode
    )

    # 2. Build untouched blind_test stream
    blind_events, blind_oracle = build_traffic_stream(data_dir, "blind_test", args.max_samples)
    print(f"\n[BlindTest] Evaluating all 4 baselines on {len(blind_events)} untouched real blind_test requests...")

    # Baseline 1: No-Cache Oracle (100% quality reference)
    tot_in_ref = sum(estimate_tokens(e["query"]) for e in blind_events)
    tot_out_ref = sum(estimate_tokens(e["truth"]) for e in blind_events)
    b1 = summarize_baseline(
        "Baseline 1: No-Cache Direct Oracle",
        blind_events,
        [1.0] * len(blind_events),
        0,
        0,
        0,
        len(blind_events),
        0,
        0,
        tot_in_ref,
        tot_out_ref,
        tot_in_ref,
        tot_out_ref,
        [0.0],
    )
    b1["paws_false_hit_rate"] = 0.0
    b1["gsm8k_false_hit_rate"] = 0.0

    # Baseline 2: Exact Hash Cache
    b2 = run_exact_hash_baseline(blind_events)
    b2["paws_false_hit_rate"] = 0.0
    b2["gsm8k_false_hit_rate"] = 0.0

    # Baseline 3: Traditional Cosine Semantic Cache (0.80, 0.85, 0.90, 0.95) using real BGE embeddings
    emb_cache: dict[str, list[float]] = {}
    b3_rows = []
    for tau in [0.80, 0.85, 0.90, 0.95]:
        print(f"  Running Baseline 3 (Cosine Cache tau={tau:.2f})...")
        b3_rows.append(run_cosine_baseline(blind_events, tau, args.embed_url, emb_cache))

    # Baseline 4: Live Rust ED-KVM Production Gateway
    print(f"  Running Baseline 4 (Live Rust ED-KVM Gateway tau={calibrated_tau:.2f})...")
    b4 = run_rust_edkvm_gateway(
        args.gateway_url,
        args.embed_url,
        blind_events,
        blind_oracle,
        threshold=calibrated_tau,
        mode=args.mode,
        run_singleflight_burst=True,
    )

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": args.mode,
        "embedding_model": "BAAI/bge-small-en-v1.5 (Xenova/bge-small-en-v1.5)",
        "calibrated_threshold": calibrated_tau,
        "blind_test_requests": len(blind_events),
        "baselines": [b1, b2, *b3_rows, b4],
    }

    json_path = report_dir / "pareto_report.json"
    md_path = report_dir / "pareto_report.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_text = render_markdown_report(report)
    md_path.write_text(md_text, encoding="utf-8")

    print("\n" + md_text)
    print(f"[Report] Written to {json_path} and {md_path}")


if __name__ == "__main__":
    main()
