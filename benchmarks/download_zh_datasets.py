#!/usr/bin/env python3
"""
Phase 4 Real Public Chinese & Bilingual Dataset Downloader with Strict
Zero-Leak Connected-Component Splitting & AFQMC LODO Lock.

Real Public HuggingFace Datasets (ZERO synthetic toy data):
  1. C-MTEB/PAWSX              (test)       — Chinese adversarial word-order swaps
  2. C-MTEB/AFQMC              (validation) — Ant Financial QA (100% LOCKED as LODO zero-shot blind test!)
  3. C-MTEB/BQ                 (test)       — Bank customer-service QA
  4. C-MTEB/LCQMC              (test)       — Large-scale Chinese Question Matching Corpus
  5. meta-math/GSM8K_zh        (train/test) — Chinese math word problems + Arabic & Chinese-numeral perturbations
  6. C-MTEB/T2Reranking_en2zh  (dev)        — Cross-lingual English-Chinese code-switching pairs

Anti-Leakage Guarantee:
  - Builds a global sentence graph over all non-AFQMC pairs, extracts Connected Components via Union-Find,
    and assigns whole components deterministically to `dev` vs `blind_test`.
  - Strips any sentence appearing in `AFQMC` out of `dev` across all other datasets.
  - Hard-asserts `len(dev_sentences & blind_sentences) == 0` before saving.
"""

import argparse
import hashlib
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

HF_ROWS_API = "https://datasets-server.huggingface.co/rows"

DATASET_SPECS = {
    "pawsx_zh": {
        "dataset": "C-MTEB/PAWSX",
        "config": "default",
        "split": "test",
        "lodo_blind_only": False,
    },
    "afqmc": {
        "dataset": "C-MTEB/AFQMC",
        "config": "default",
        "split": "validation",
        "lodo_blind_only": True,  # 100% locked as LODO zero-shot blind test!
    },
    "bq": {
        "dataset": "C-MTEB/BQ",
        "config": "default",
        "split": "test",
        "lodo_blind_only": False,
    },
    "lcqmc": {
        "dataset": "C-MTEB/LCQMC",
        "config": "default",
        "split": "test",
        "lodo_blind_only": False,
    },
    "gsm8k_zh": {
        "dataset": "meta-math/GSM8K_zh",
        "config": "default",
        "split": "train",
        "lodo_blind_only": False,
    },
    "t2_en2zh": {
        "dataset": "C-MTEB/T2Reranking_en2zh",
        "config": "default",
        "split": "dev",
        "lodo_blind_only": False,
    },
}


def canon_sentence(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip()).lower()


def fetch_hf_rows(dataset: str, config: str, split: str, max_samples: int, start_offset: int = 0) -> list[dict]:
    """Fetch real rows in batches of up to 100 from HuggingFace Datasets Server API."""
    rows: list[dict] = []
    offset = start_offset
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
                    headers={"User-Agent": "edkvm-zh-lodo-benchmark/1.0"},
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


def normalize_pair_dataset(name: str, rows: list[dict]) -> list[dict]:
    out = []
    seen_pairs: set[tuple[str, str]] = set()
    for idx, r in enumerate(rows):
        s1 = str(r.get("sentence1", "")).strip()
        s2 = str(r.get("sentence2", "")).strip()
        if not s1 or not s2:
            continue
        lbl = int(r.get("score", r.get("label", 0)))
        if lbl not in (0, 1):
            continue
        key = (canon_sentence(s1), canon_sentence(s2))
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        out.append(
            {
                "id": f"{name}_{r.get('idx', idx)}",
                "dataset": name,
                "sentence1": s1,
                "sentence2": s2,
                "label": lbl,
            }
        )
    return out


_ZH_DIGITS = ["零", "一", "二", "三", "四", "五", "六", "七", "八", "九"]


def int_to_zh_numeral(n: int) -> str:
    """Convert a positive integer (1..99999) to natural Chinese numeral string."""
    if n <= 0:
        return "零"
    if n < 10:
        return _ZH_DIGITS[n]
    if n < 20:
        return "十" + ("" if n == 10 else _ZH_DIGITS[n % 10])
    if n < 100:
        tens, ones = divmod(n, 10)
        return _ZH_DIGITS[tens] + "十" + ("" if ones == 0 else _ZH_DIGITS[ones])
    if n < 1000:
        h, rem = divmod(n, 100)
        if rem == 0:
            return f"{_ZH_DIGITS[h]}百"
        if rem < 10:
            return f"{_ZH_DIGITS[h]}百零{_ZH_DIGITS[rem]}"
        return f"{_ZH_DIGITS[h]}百{int_to_zh_numeral(rem)}"
    if n < 10000:
        th, rem = divmod(n, 1000)
        if rem == 0:
            return f"{_ZH_DIGITS[th]}千"
        if rem < 100:
            return f"{_ZH_DIGITS[th]}千零{int_to_zh_numeral(rem)}"
        return f"{_ZH_DIGITS[th]}千{int_to_zh_numeral(rem)}"
    w, rem = divmod(n, 10000)
    if rem == 0:
        return f"{int_to_zh_numeral(w)}万"
    return f"{int_to_zh_numeral(w)}万{int_to_zh_numeral(rem)}"


def normalize_gsm8k_zh(rows: list[dict]) -> list[dict]:
    """
    Create real math numeric-sensitivity adversarial pairs from `meta-math/GSM8K_zh`:
      - Half use Arabic numeric perturbations (e.g. `48` -> `49`)
      - Half use Chinese spoken/written numeral perturbations (e.g. `48` -> `四十九`,
        `30%` -> `七成`, `1000` -> `一万`) to test Chinese numeral normalization hard veto!
    All perturbed pairs have `label = 0` (must NEVER false-hit!).
    """
    out = []
    num_re = re.compile(r"(?<!\d)(\d{1,5})(?!\d)")
    for idx, r in enumerate(rows):
        q = str(r.get("question_zh", "")).strip()
        ans = str(r.get("answer_zh", r.get("answer", ""))).strip()
        ans_only = str(r.get("answer_only", "")).strip()
        if not q or not ans:
            continue
        matches = list(num_re.finditer(q))
        if not matches:
            continue
        m = matches[0]
        orig_val = int(m.group(1))
        perturbed_val = orig_val + 1 if orig_val != 9 else 11
        if idx % 2 == 0:
            # Arabic numeric perturbation
            q_pert = q[: m.start()] + str(perturbed_val) + q[m.end() :]
            pert_kind = "arabic_num"
        else:
            # Chinese numeral perturbation (e.g., 48 -> 四十九, or magnitude shift)
            if orig_val >= 100 and orig_val % 100 == 0 and orig_val < 10000:
                zh_pert = int_to_zh_numeral(orig_val * 10)
            else:
                zh_pert = int_to_zh_numeral(perturbed_val)
            q_pert = q[: m.start()] + zh_pert + q[m.end() :]
            pert_kind = "zh_numeral"
        if canon_sentence(q) == canon_sentence(q_pert):
            continue
        out.append(
            {
                "id": f"gsm8k_zh_{idx}",
                "dataset": "gsm8k_zh",
                "sentence1": q,
                "sentence2": q_pert,
                "label": 0,
                "perturbation_kind": pert_kind,
                "answer_zh": ans,
                "final_answer": ans_only,
            }
        )
    return out


def strip_html(text: str) -> str:
    cleaned = re.sub(r"<[^>]+>", " ", str(text or ""))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def normalize_t2_en2zh(rows: list[dict]) -> list[dict]:
    """Extract clean bilingual English-query <-> Chinese-passage pairs from C-MTEB/T2Reranking_en2zh."""
    out = []
    for idx, r in enumerate(rows):
        q_en = strip_html(r.get("query", ""))
        positives = r.get("positive", []) or []
        negatives = r.get("negative", []) or []
        if not q_en:
            continue
        if positives:
            pos_zh = strip_html(positives[0])[:160]
            if pos_zh:
                out.append(
                    {
                        "id": f"t2_en2zh_pos_{idx}",
                        "dataset": "t2_en2zh",
                        "sentence1": q_en,
                        "sentence2": pos_zh,
                        "label": 1,
                    }
                )
        if negatives:
            neg_zh = strip_html(negatives[0])[:160]
            if neg_zh:
                out.append(
                    {
                        "id": f"t2_en2zh_neg_{idx}",
                        "dataset": "t2_en2zh",
                        "sentence1": q_en,
                        "sentence2": neg_zh,
                        "label": 0,
                    }
                )
    return out


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
            return x
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            nxt = self.parent[x]
            self.parent[x] = root
            x = nxt
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def connected_component_split(
    datasets: dict[str, list[dict]],
    afqmc_items: list[dict],
    dev_ratio: float = 0.25,
) -> tuple[dict[str, list[dict]], dict[str, list[dict]], dict]:
    """
    Strictly split non-AFQMC pair datasets into `dev` and `blind_test` by Connected Components
    over canonical sentence nodes, ensuring:
      1. ZERO sentence overlap between `dev` and `blind_test` across ALL datasets.
      2. ZERO sentence overlap between any `dev` item and `AFQMC` (100% locked LODO blind test).
    """
    afqmc_sents = {
        canon_sentence(s)
        for item in afqmc_items
        for s in (item["sentence1"], item["sentence2"])
    }

    uf = UnionFind()
    for items in datasets.values():
        for item in items:
            c1 = canon_sentence(item["sentence1"])
            c2 = canon_sentence(item["sentence2"])
            uf.union(c1, c2)

    # Group all nodes by connected component root
    comp_members: dict[str, list[str]] = {}
    for node in list(uf.parent.keys()):
        root = uf.find(node)
        comp_members.setdefault(root, []).append(node)

    # Deterministically assign each component to dev or blind_test
    # Any component touching an AFQMC sentence is forced into blind_test!
    comp_is_dev: dict[str, bool] = {}
    for root, members in comp_members.items():
        if any(m in afqmc_sents for m in members):
            comp_is_dev[root] = False
            continue
        min_member = min(members)
        digest = hashlib.sha256(f"cc-split-v4:{min_member}".encode("utf-8")).hexdigest()
        bucket = int(digest[:8], 16) / 0xFFFFFFFF
        comp_is_dev[root] = bucket < dev_ratio

    dev_map: dict[str, list[dict]] = {}
    blind_map: dict[str, list[dict]] = {}
    for name, items in datasets.items():
        d_list, b_list = [], []
        for item in items:
            root = uf.find(canon_sentence(item["sentence1"]))
            if comp_is_dev[root]:
                d_list.append(item)
            else:
                b_list.append(item)
        dev_map[name] = d_list
        blind_map[name] = b_list

    # Lock AFQMC 100% into blind_test
    dev_map["afqmc"] = []
    blind_map["afqmc"] = afqmc_items

    # Hard Zero-Leakage Assertion across ALL datasets
    dev_sentences = {
        canon_sentence(s)
        for items in dev_map.values()
        for item in items
        for s in (item["sentence1"], item["sentence2"])
    }
    blind_sentences = {
        canon_sentence(s)
        for items in blind_map.values()
        for item in items
        for s in (item["sentence1"], item["sentence2"])
    }
    overlap = dev_sentences & blind_sentences
    assert len(overlap) == 0, f"CRITICAL DATA LEAKAGE: {len(overlap)} sentences shared between dev and blind_test!"

    audit = {
        "connected_components_total": len(comp_members),
        "dev_unique_sentences": len(dev_sentences),
        "blind_unique_sentences": len(blind_sentences),
        "dev_blind_overlap": len(overlap),
        "afqmc_in_dev_count": len(dev_map["afqmc"]),
        "afqmc_in_blind_count": len(blind_map["afqmc"]),
        "zero_leakage_verified": True,
    }
    return dev_map, blind_map, audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Download real Chinese datasets with zero-leak CC split.")
    parser.add_argument("--data-dir", default="benchmarks/data_zh", help="Output cache directory.")
    parser.add_argument("--pawsx-max", type=int, default=200)
    parser.add_argument("--afqmc-max", type=int, default=200)
    parser.add_argument("--bq-max", type=int, default=200)
    parser.add_argument("--lcqmc-max", type=int, default=200)
    parser.add_argument("--gsm8k-max", type=int, default=100)
    parser.add_argument("--t2-max", type=int, default=60)
    parser.add_argument("--dev-ratio", type=float, default=0.28)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"

    if manifest_path.exists() and not args.force:
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        if m.get("leakage_audit", {}).get("zero_leakage_verified"):
            print("[ZH-Datasets] Using verified zero-leak cached Chinese datasets:")
            print(json.dumps(m["leakage_audit"], indent=2))
            return

    limits = {
        "pawsx_zh": args.pawsx_max,
        "afqmc": args.afqmc_max,
        "bq": args.bq_max,
        "lcqmc": args.lcqmc_max,
        "gsm8k_zh": args.gsm8k_max,
        "t2_en2zh": args.t2_max,
    }

    raw_normalized: dict[str, list[dict]] = {}
    for name, spec in DATASET_SPECS.items():
        print(
            f"[ZH-Datasets] Downloading {name} from HuggingFace "
            f"({spec['dataset']} / {spec['config']} / {spec['split']}, max={limits[name]})..."
        )
        rows = fetch_hf_rows(spec["dataset"], spec["config"], spec["split"], limits[name])
        if name == "gsm8k_zh":
            norm = normalize_gsm8k_zh(rows)
        elif name == "t2_en2zh":
            norm = normalize_t2_en2zh(rows)
        else:
            norm = normalize_pair_dataset(name, rows)
        pos = sum(1 for x in norm if x["label"] == 1)
        neg = sum(1 for x in norm if x["label"] == 0)
        print(f"  -> {name}: total={len(norm)} (pos={pos}, neg={neg})")
        raw_normalized[name] = norm

    afqmc_items = raw_normalized.pop("afqmc")
    dev_map, blind_map, audit = connected_component_split(
        raw_normalized, afqmc_items, dev_ratio=args.dev_ratio
    )

    manifest = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "leakage_audit": audit,
        "datasets": {},
    }

    for name in DATASET_SPECS:
        dev_items = dev_map[name]
        blind_items = blind_map[name]
        payload = {
            "name": name,
            "source": DATASET_SPECS[name],
            "dev": dev_items,
            "blind_test": blind_items,
        }
        (out_dir / f"{name}.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        manifest["datasets"][name] = {
            "source": f"{DATASET_SPECS[name]['dataset']} ({DATASET_SPECS[name]['split']})",
            "lodo_blind_only": DATASET_SPECS[name]["lodo_blind_only"],
            "dev_count": len(dev_items),
            "dev_pos": sum(1 for x in dev_items if x["label"] == 1),
            "dev_neg": sum(1 for x in dev_items if x["label"] == 0),
            "blind_count": len(blind_items),
            "blind_pos": sum(1 for x in blind_items if x["label"] == 1),
            "blind_neg": sum(1 for x in blind_items if x["label"] == 0),
        }

    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[ZH-Datasets] Zero-leakage audit PASSED:")
    print(json.dumps(audit, indent=2))
    print("[ZH-Datasets] Split summary:")
    for name, info in manifest["datasets"].items():
        print(
            f"  - {name:10s}: dev={info['dev_count']:3d} (+{info['dev_pos']}/-{info['dev_neg']}), "
            f"blind={info['blind_count']:3d} (+{info['blind_pos']}/-{info['blind_neg']})"
            + (" [100% LODO ZERO-SHOT]" if info["lodo_blind_only"] else "")
        )


if __name__ == "__main__":
    main()
