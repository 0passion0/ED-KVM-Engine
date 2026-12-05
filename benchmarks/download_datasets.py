#!/usr/bin/env python3
"""
Download & cache real public datasets from HuggingFace (`datasets-server.huggingface.co`)
with strict deterministic `dev` (20%) vs `blind_test` (80%) anti-overfitting splits.

Datasets fetched (zero toy/synthetic sentences):
  1. PAWS (`google-research-datasets/paws`, `labeled_final`, `test`)
  2. QQP (`nyu-mll/glue`, `qqp`, `validation`)
  3. MuSiQue (`dgslibisey/MuSiQue`, `default`, `validation`) — real multi-hop `question_decomposition`
  4. GSM8K (`openai/gsm8k`, `main`, `test`) — real math word problems with ground-truth numeric answers
  5. NQ-Open (`google-research-datasets/nq_open`, `nq_open`, `validation`) — real open-domain user queries
"""

import argparse
import hashlib
import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

HF_ROWS_API = "https://datasets-server.huggingface.co/rows"

DATASET_SPECS = {
    "paws": {
        "dataset": "google-research-datasets/paws",
        "config": "labeled_final",
        "split": "test",
    },
    "qqp": {
        "dataset": "nyu-mll/glue",
        "config": "qqp",
        "split": "validation",
    },
    "musique": {
        "dataset": "dgslibisey/MuSiQue",
        "config": "default",
        "split": "validation",
    },
    "gsm8k": {
        "dataset": "openai/gsm8k",
        "config": "main",
        "split": "test",
    },
    "nq_open": {
        "dataset": "google-research-datasets/nq_open",
        "config": "nq_open",
        "split": "validation",
    },
}


def fetch_hf_rows(dataset: str, config: str, split: str, max_samples: int) -> list[dict]:
    """Fetch real rows in batches of up to 100 from HuggingFace Datasets Server API."""
    rows: list[dict] = []
    offset = 0
    while len(rows) < max_samples:
        length = min(100, max_samples - len(rows))
        params = urllib.parse.urlencode(
            {
                "dataset": dataset,
                "config": config,
                "split": split,
                "offset": offset,
                "length": length,
            }
        )
        url = f"{HF_ROWS_API}?{params}"
        last_err = None
        for attempt in range(4):
            try:
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": "edkvm-real-benchmark/1.0"},
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                batch = [item["row"] for item in payload.get("rows", [])]
                if not batch:
                    return rows
                rows.extend(batch)
                offset += len(batch)
                break
            except Exception as exc:
                last_err = exc
                time.sleep(1.5 * (attempt + 1))
        else:
            raise RuntimeError(f"Failed fetching {dataset} at offset={offset}: {last_err}")
    return rows[:max_samples]


def split_dev_blind(items: list[dict], dev_ratio: float = 0.20) -> tuple[list[dict], list[dict]]:
    """Deterministic anti-overfitting split into `dev` (calibration only) and `blind_test`."""
    dev: list[dict] = []
    blind: list[dict] = []
    for idx, item in enumerate(items):
        digest = hashlib.sha256(f"{idx}:{json.dumps(item, sort_keys=True)[:120]}".encode("utf-8")).hexdigest()
        bucket = int(digest[:8], 16) / 0xFFFFFFFF
        if bucket < dev_ratio:
            dev.append(item)
        else:
            blind.append(item)
    # Guarantee non-empty dev and blind splits even for tiny --max-samples
    if not dev and len(blind) >= 2:
        dev.append(blind.pop(0))
    if not blind and len(dev) >= 2:
        blind.append(dev.pop())
    return dev, blind


def normalize_paws(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        s1 = str(r.get("sentence1", "")).strip()
        s2 = str(r.get("sentence2", "")).strip()
        if s1 and s2:
            out.append(
                {
                    "id": str(r.get("id", len(out))),
                    "sentence1": s1,
                    "sentence2": s2,
                    "label": int(r.get("label", 0)),
                }
            )
    return out


def normalize_qqp(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        q1 = str(r.get("question1", "")).strip()
        q2 = str(r.get("question2", "")).strip()
        if q1 and q2:
            out.append(
                {
                    "id": str(r.get("idx", len(out))),
                    "question1": q1,
                    "question2": q2,
                    "label": int(r.get("label", 0)),
                }
            )
    return out


def normalize_musique(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        q = str(r.get("question", "")).strip()
        ans = str(r.get("answer", "")).strip()
        decomp = r.get("question_decomposition", []) or []
        clean_steps = []
        for step in decomp:
            sq = str(step.get("question", "")).strip()
            sa = str(step.get("answer", "")).strip()
            if sq and sa:
                clean_steps.append(
                    {
                        "id": step.get("id"),
                        "question": sq,
                        "answer": sa,
                    }
                )
        if q and ans and len(clean_steps) >= 2:
            out.append(
                {
                    "id": str(r.get("id", len(out))),
                    "question": q,
                    "answer": ans,
                    "answer_aliases": r.get("answer_aliases", []) or [],
                    "decomposition": clean_steps,
                }
            )
    return out


def normalize_gsm8k(rows: list[dict]) -> list[dict]:
    out = []
    for idx, r in enumerate(rows):
        q = str(r.get("question", "")).strip()
        a = str(r.get("answer", "")).strip()
        final_num = a.split("####")[-1].strip() if "####" in a else a.strip()
        if q and a:
            out.append(
                {
                    "id": f"gsm8k_{idx}",
                    "question": q,
                    "answer": a,
                    "final_answer": final_num,
                }
            )
    return out


def normalize_nq_open(rows: list[dict]) -> list[dict]:
    out = []
    for idx, r in enumerate(rows):
        q = str(r.get("question", "")).strip()
        answers = r.get("answer", []) or []
        if isinstance(answers, str):
            answers = [answers]
        answers = [str(x).strip() for x in answers if str(x).strip()]
        if q and answers:
            out.append(
                {
                    "id": f"nq_{idx}",
                    "question": q if q.endswith("?") else f"{q}?",
                    "answers": answers,
                    "primary_answer": answers[0],
                }
            )
    return out


NORMALIZERS = {
    "paws": normalize_paws,
    "qqp": normalize_qqp,
    "musique": normalize_musique,
    "gsm8k": normalize_gsm8k,
    "nq_open": normalize_nq_open,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Download real public datasets from HuggingFace.")
    parser.add_argument("--data-dir", default="benchmarks/data", help="Local cache directory.")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=120,
        help="Max real records to fetch per dataset (default: 120).",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if cached.")
    args = parser.parse_args()

    out_dir = Path(args.data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "datasets": {}}

    for name, spec in DATASET_SPECS.items():
        target = out_dir / f"{name}.json"
        if target.exists() and not args.force:
            cached = json.loads(target.read_text(encoding="utf-8"))
            if cached.get("requested_max_samples", 0) >= args.max_samples:
                print(
                    f"[Dataset] Using cached {name}: dev={len(cached['dev'])}, blind_test={len(cached['blind_test'])}"
                )
                manifest["datasets"][name] = {
                    "source": f"{spec['dataset']} ({spec['config']}/{spec['split']})",
                    "dev_count": len(cached["dev"]),
                    "blind_test_count": len(cached["blind_test"]),
                }
                continue

        print(
            f"[Dataset] Downloading real public dataset '{name}' from HuggingFace "
            f"({spec['dataset']} / {spec['config']} / {spec['split']}, max={args.max_samples})..."
        )
        raw_rows = fetch_hf_rows(spec["dataset"], spec["config"], spec["split"], args.max_samples)
        normalized = NORMALIZERS[name](raw_rows)
        dev, blind_test = split_dev_blind(normalized, dev_ratio=0.20)
        payload = {
            "name": name,
            "source": spec,
            "requested_max_samples": args.max_samples,
            "total": len(normalized),
            "dev": dev,
            "blind_test": blind_test,
        }
        target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  -> saved {target} (total={len(normalized)}, dev={len(dev)}, blind_test={len(blind_test)})")
        manifest["datasets"][name] = {
            "source": f"{spec['dataset']} ({spec['config']}/{spec['split']})",
            "dev_count": len(dev),
            "blind_test_count": len(blind_test),
        }

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[Dataset] All 5 real public datasets ready.")


if __name__ == "__main__":
    main()
