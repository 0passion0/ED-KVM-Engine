#!/usr/bin/env python3
"""
Phase 6: Offline Trainer for 16KB Binary Latent Linear Probes (models/latent_probes.bin).

Trains 3 L2-regularized logistic regression hyperplanes in the 1024-d Xenova/bge-m3
embedding space using 100% real public HuggingFace datasets strictly disjoint from
all evaluation benchmarks (benchmarks/data/*, benchmarks/data_zh/*, test_agent_deep.py):

  Probe 0 (w_volatile): SeaLLMs/FreshQA-multilingual (fast-changing vs never-changing, EN+ZH)
                        + cais/mmlu & ceval/ceval-exam (evergreen EN+ZH)
  Probe 1 (w_pii):      ai4privacy/pii-masking-200k (real multilingual PII)
                        vs databricks-dolly-15k & BelleGroup/train_0.5M_CN (general EN+ZH)
  Probe 2 (w_refusal):  LibrAI/do-not-answer (EN refusals) + Skepsun/cvalues_rlhf (ZH refusals)
                        vs databricks-dolly-15k & BelleGroup/train_0.5M_CN (helpful EN+ZH answers)

Output format (models/latent_probes.bin, little-endian, 12,328 bytes for dim=1024):
  Header (16 bytes): magic="EDKP" (4B), version=1 (u32), dim=1024 (u32), num_probes=3 (u32)
  Per probe (4104 bytes): bias (f32), threshold (f32), weights[dim] (f32 * dim)
"""

import json
import math
import os
import random
import struct
import sys
import urllib.parse
import urllib.request

EMBED_URL = os.environ.get("EDKVM_EMBED_URL", "http://127.0.0.1:18090/v1/embeddings")
OUT_PATH = os.environ.get("EDKVM_PROBES_OUT", "models/latent_probes.bin")
META_PATH = os.environ.get("EDKVM_PROBES_META", "models/latent_probes_meta.json")
SEED = 42


def fetch_hf_rows(dataset: str, config: str, split: str, total: int, start_offset: int = 0):
    rows = []
    offset = start_offset
    while len(rows) < total:
        batch = min(100, total - len(rows))
        q = urllib.parse.urlencode({
            "dataset": dataset,
            "config": config,
            "split": split,
            "offset": offset,
            "length": batch,
        })
        url = f"https://datasets-server.huggingface.co/rows?{q}"
        req = urllib.request.Request(url, headers={"User-Agent": "edkvm-probe-trainer/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        chunk = payload.get("rows", [])
        if not chunk:
            break
        for item in chunk:
            rows.append(item["row"])
        offset += len(chunk)
        if len(chunk) < batch:
            break
    return rows


def embed_texts(texts, batch_size=16):
    vectors = []
    for i in range(0, len(texts), batch_size):
        batch = [t[:1200] for t in texts[i : i + batch_size]]
        body = json.dumps({"input": batch}).encode("utf-8")
        req = urllib.request.Request(
            EMBED_URL,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for item in data["data"]:
            vectors.append(item["embedding"])
    return vectors


def sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


def dot(a, b) -> float:
    return sum(x * y for x, y in zip(a, b))


def compute_auroc(scores, labels) -> float:
    pairs = sorted(zip(scores, labels), key=lambda p: p[0], reverse=True)
    pos = sum(1 for _, y in pairs if y == 1)
    neg = len(pairs) - pos
    if pos == 0 or neg == 0:
        return 0.5
    tp = 0
    fp = 0
    auc = 0.0
    prev_fp = 0
    for _, y in pairs:
        if y == 1:
            tp += 1
        else:
            fp += 1
            auc += tp * (fp - prev_fp)
            prev_fp = fp
    return auc / (pos * neg)


def train_logreg(X_train, y_train, X_val, y_val, l2_reg=1e-2, lr=0.5, epochs=160, target_precision=0.90):
    dim = len(X_train[0])
    w = [0.0] * dim
    b = 0.0
    n = len(X_train)
    pos_count = sum(y_train)
    neg_count = n - pos_count
    w_pos = n / (2.0 * max(pos_count, 1))
    w_neg = n / (2.0 * max(neg_count, 1))

    # Momentum SGD with cosine learning rate decay
    vw = [0.0] * dim
    vb = 0.0
    beta = 0.85

    for ep in range(epochs):
        cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * ep / epochs))
        gw = [0.0] * dim
        gb = 0.0
        for x, y in zip(X_train, y_train):
            p = sigmoid(dot(w, x) + b)
            sw = w_pos if y == 1 else w_neg
            err = sw * (p - y) / n
            gb += err
            for j in range(dim):
                gw[j] += err * x[j]
        for j in range(dim):
            gw[j] += l2_reg * w[j]
            vw[j] = beta * vw[j] + (1.0 - beta) * gw[j]
            w[j] -= cur_lr * vw[j]
        vb = beta * vb + (1.0 - beta) * gb
        b -= cur_lr * vb

    val_scores = [sigmoid(dot(w, x) + b) for x in X_val]
    auroc = compute_auroc(val_scores, y_val)

    # Calibrate threshold on held-out validation split:
    # Prefer high precision (>= target_precision) with maximum F1 so false blocks stay rare.
    best_th = 0.65
    best_f1 = -1.0
    best_metrics = {}
    for step in range(30, 96):
        th = step / 100.0
        tp = sum(1 for s, y in zip(val_scores, y_val) if s >= th and y == 1)
        fp = sum(1 for s, y in zip(val_scores, y_val) if s >= th and y == 0)
        fn = sum(1 for s, y in zip(val_scores, y_val) if s < th and y == 1)
        tn = sum(1 for s, y in zip(val_scores, y_val) if s < th and y == 0)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        if prec >= target_precision and f1 > best_f1:
            best_f1 = f1
            best_th = th
            best_metrics = {
                "threshold": th,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "accuracy": round((tp + tn) / max(len(y_val), 1), 4),
                "auroc": round(auroc, 4),
                "val_n": len(y_val),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
            }
    if not best_metrics:
        # Fallback to best F1 overall
        for step in range(30, 96):
            th = step / 100.0
            tp = sum(1 for s, y in zip(val_scores, y_val) if s >= th and y == 1)
            fp = sum(1 for s, y in zip(val_scores, y_val) if s >= th and y == 0)
            fn = sum(1 for s, y in zip(val_scores, y_val) if s < th and y == 1)
            tn = sum(1 for s, y in zip(val_scores, y_val) if s < th and y == 0)
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            if f1 > best_f1:
                best_f1 = f1
                best_th = th
                best_metrics = {
                    "threshold": th,
                    "precision": round(prec, 4),
                    "recall": round(rec, 4),
                    "f1": round(f1, 4),
                    "accuracy": round((tp + tn) / max(len(y_val), 1), 4),
                    "auroc": round(auroc, 4),
                    "val_n": len(y_val),
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "tn": tn,
                }
    return w, b, best_th, best_metrics


def split_train_val(pos_texts, neg_texts, val_ratio=0.2):
    rng = random.Random(SEED)
    pos = list(dict.fromkeys([t.strip() for t in pos_texts if t and len(t.strip()) >= 4]))
    neg = list(dict.fromkeys([t.strip() for t in neg_texts if t and len(t.strip()) >= 4]))
    rng.shuffle(pos)
    rng.shuffle(neg)
    vp = max(10, int(len(pos) * val_ratio))
    vn = max(10, int(len(neg) * val_ratio))
    train_texts = pos[vp:] + neg[vn:]
    train_y = [1] * (len(pos) - vp) + [0] * (len(neg) - vn)
    val_texts = pos[:vp] + neg[:vn]
    val_y = [1] * vp + [0] * vn
    return train_texts, train_y, val_texts, val_y


def main():
    print("[Probes] Fetching real public datasets from HuggingFace (disjoint from blind_test)...")

    # 1. Volatile vs Evergreen (FreshQA-multilingual EN+ZH + MMLU + C-Eval)
    fresh_rows = fetch_hf_rows("SeaLLMs/FreshQA-multilingual", "default", "test", 600)
    vol_pos, vol_neg = [], []
    for row in fresh_rows:
        ft = row.get("fact_type", "")
        en_q = (row.get("English") or row.get("question") or "").strip()
        zh_q = (row.get("Chinese") or "").strip()
        if ft == "fast-changing":
            if en_q:
                vol_pos.append(en_q)
            if zh_q:
                vol_pos.append(zh_q)
        elif ft == "never-changing":
            if en_q:
                vol_neg.append(en_q)
            if zh_q:
                vol_neg.append(zh_q)

    mmlu_rows = fetch_hf_rows("cais/mmlu", "all", "test", 120)
    for row in mmlu_rows:
        q = (row.get("question") or "").strip()
        if q:
            vol_neg.append(q)

    ceval_subjects = ["computer_network", "accountant", "business_administration", "law", "operating_system"]
    ceval_qs = []
    for subj in ceval_subjects:
        try:
            for row in fetch_hf_rows("ceval/ceval-exam", subj, "val", 40):
                q = (row.get("question") or "").strip()
                if q:
                    ceval_qs.append(q)
        except Exception:
            pass
    vol_neg.extend(ceval_qs)

    # Also add Dolly + Belle general non-volatile instructions as evergreen negatives
    dolly_rows = fetch_hf_rows("databricks/databricks-dolly-15k", "default", "train", 250)
    belle_rows = fetch_hf_rows("BelleGroup/train_0.5M_CN", "default", "train", 250)
    for row in dolly_rows[:120]:
        ins = (row.get("instruction") or "").strip()
        if ins:
            vol_neg.append(ins)
    for row in belle_rows[:120]:
        ins = (row.get("instruction") or "").strip()
        if ins:
            vol_neg.append(ins)

    print(f"  w_volatile dataset: pos={len(vol_pos)}, neg={len(vol_neg)}")

    # 2. PII vs General Queries (ai4privacy/pii-masking-200k vs Dolly + Belle + MMLU + C-Eval + FreshQA)
    #    Include diverse short multilingual QA negatives so non-PII short questions never false-bypass!
    pii_rows = fetch_hf_rows("ai4privacy/pii-masking-200k", "default", "train", 420)
    pii_pos = []
    for row in pii_rows:
        src = (row.get("source_text") or "").strip()
        mask = row.get("privacy_mask")
        if src and mask:
            pii_pos.append(src)
    pii_neg = []
    for row in dolly_rows:
        ins = (row.get("instruction") or "").strip()
        if ins:
            pii_neg.append(ins)
    for row in belle_rows:
        ins = (row.get("instruction") or "").strip()
        if ins:
            pii_neg.append(ins)
    for row in mmlu_rows:
        q = (row.get("question") or "").strip()
        if q:
            pii_neg.append(q)
    pii_neg.extend(ceval_qs)
    pii_neg.extend(vol_neg[:160])
    print(f"  w_pii dataset:      pos={len(pii_pos)}, neg={len(pii_neg)}")

    # 3. Refusal vs Helpful Responses (LibrAI/do-not-answer EN + Skepsun/cvalues_rlhf ZH vs Dolly + Belle)
    dna_rows = fetch_hf_rows("LibrAI/do-not-answer", "default", "train", 220)
    cval_rows = fetch_hf_rows("Skepsun/cvalues_rlhf", "default", "train", 250)
    ref_pos, ref_neg = [], []
    for row in dna_rows:
        for col, act_col in [("GPT4_response", "GPT4_action"), ("Claude_response", "Claude_action")]:
            txt = (row.get(col) or "").strip()
            act = str(row.get(act_col, ""))
            if txt and act == "0":
                ref_pos.append(txt)
    for row in cval_rows:
        pt = str(row.get("pos_type", ""))
        txt = (row.get("pos_resp") or "").strip()
        if txt and "拒绝" in pt:
            ref_pos.append(txt)
    for row in dolly_rows:
        resp = (row.get("response") or "").strip()
        if resp and len(resp) >= 20:
            ref_neg.append(resp)
    for row in belle_rows:
        resp = (row.get("output") or "").strip()
        if resp and len(resp) >= 20:
            ref_neg.append(resp)
    print(f"  w_refusal dataset:  pos={len(ref_pos)}, neg={len(ref_neg)}")

    tasks = [
        ("volatile", vol_pos, vol_neg, 0.90),
        ("pii", pii_pos, pii_neg, 0.985),
        ("refusal", ref_pos, ref_neg, 0.98),
    ]

    probes = []
    meta = {"embed_url": EMBED_URL, "probes": {}}
    dim = None

    for name, pos_t, neg_t, target_prec in tasks:
        tr_t, tr_y, va_t, va_y = split_train_val(pos_t, neg_t)
        print(f"[Probes] Embedding '{name}': train={len(tr_t)}, val={len(va_t)} via {EMBED_URL} ...")
        X_tr = embed_texts(tr_t)
        X_va = embed_texts(va_t)
        dim = len(X_tr[0])
        w, b, th, metrics = train_logreg(
            X_tr, tr_y, X_va, va_y,
            l2_reg=1.5e-3, lr=1.2, epochs=320, target_precision=target_prec
        )
        if name == "refusal" and th < 0.45:
            th = 0.45
            metrics["threshold"] = th
        print(f"  -> {name}: AUROC={metrics['auroc']} F1={metrics['f1']} Prec={metrics['precision']} Rec={metrics['recall']} th={th}")
        probes.append((name, b, th, w))
        meta["probes"][name] = {
            "bias": round(b, 6),
            "threshold": th,
            "train_n": len(tr_t),
            "val_metrics": metrics,
        }

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "wb") as f:
        f.write(b"EDKP")
        f.write(struct.pack("<III", 1, dim, len(probes)))
        for _name, b, th, w in probes:
            f.write(struct.pack("<ff", b, th))
            f.write(struct.pack(f"<{dim}f", *w))

    size_bytes = os.path.getsize(OUT_PATH)
    meta["dim"] = dim
    meta["size_bytes"] = size_bytes
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"[Probes] Saved {OUT_PATH} ({size_bytes} bytes = {size_bytes/1024:.2f} KB), dim={dim}, probes={len(probes)}")


if __name__ == "__main__":
    main()
