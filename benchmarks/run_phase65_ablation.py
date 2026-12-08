#!/usr/bin/env python3
"""
Phase 6.5 Strict DEV-Only Single-Model Ablation Harness (`Plan A` vs. `Plan B`).

ANTI-OVERFITTING INVARIANT:
  - Evaluates STRICTLY on EN `dev` (225 reqs) and ZH `dev` (PAWS-X + BQ + GSM8K_zh; 0 AFQMC, 0 LCQMC).
  - NEVER touches `blind_test` splits!
  - Records RSS memory of `:18091`, DEV Hit-Only Precision, DEV Valid Recall,
    Stage-2 NLI/CE-Only P50/P95, Fast-Path P50/P95, All-Flow P50/P95, and Early-Exit Rate.
"""

import argparse
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_pareto_eval as en_eval
import run_zh_lodo_eval as zh_eval


def get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def post_json(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_dev_ablation_for_active_server(
    gateway_url: str,
    embed_url: str,
    reranker_url: str,
    en_data_dir: Path,
    zh_data_dir: Path,
    timeout_ms: int,
) -> dict:
    health = get_json(f"{reranker_url.rstrip('/')}/healthz")
    mode = health.get("mode", "unknown")
    rss_mb_before = float(health.get("rss_mb", 0.0))
    print(f"\n==================================================================")
    print(f"[Phase 6.5 DEV Ablation] Active Stage-2 Mode: {mode} | RSS={rss_mb_before:.1f} MB")
    print(f"==================================================================")

    # === 1. EN DEV-ONLY CALIBRATION & EVALUATION ===
    post_json(f"{reranker_url.rstrip('/')}/reset_stats", {})
    en_dev_events, en_dev_oracle = en_eval.build_traffic_stream(en_data_dir, "dev", max_per_ds=60)
    en_best_params, en_sweep = en_eval.calibrate_phase3_on_dev(
        gateway_url=gateway_url,
        embed_url=embed_url,
        reranker_url=reranker_url,
        data_dir=en_data_dir,
        max_per_ds=60,
        mode="offline-real-data",
        reranker_timeout_ms=timeout_ms,
    )
    # Re-run once cleanly with locked EN dev params for exact latency/early-exit snapshot
    post_json(f"{reranker_url.rstrip('/')}/reset_stats", {})
    en_dev_res = en_eval.run_rust_edkvm_gateway(
        gateway_url,
        embed_url,
        reranker_url,
        en_dev_events,
        en_dev_oracle,
        phase2_params=en_best_params,
        mode="offline-real-data",
        run_singleflight_burst=False,
    )
    en_rstat = en_dev_res.get("reranker_stats", {})
    en_paws_rec = en_dev_res["per_dataset"].get("paws", {}).get("valid_hit_recall") or 0.0
    en_qqp_rec = en_dev_res["per_dataset"].get("qqp", {}).get("valid_hit_recall") or 0.0
    en_theo = sum(
        (v.get("theoretical_hit_ceiling") or 0) for v in en_dev_res["per_dataset"].values()
    )
    en_valid = sum(
        (v.get("valid_full_hits") or 0) + (v.get("valid_partial_hits") or 0)
        for v in en_dev_res["per_dataset"].values()
    )
    en_valid_recall = round(en_valid / max(1, en_theo), 4)
    print(
        f"[EN DEV Locked ({mode})] HitPrec={en_dev_res['hit_only_precision']*100:.2f}% "
        f"ValidRec={en_valid_recall*100:.2f}% (PAWS={en_paws_rec*100:.1f}%, QQP={en_qqp_rec*100:.1f}%) "
        f"PAWS_FP={en_dev_res['paws_false_hit_rate']*100:.2f}% GSM_FP={en_dev_res['gsm8k_false_hit_rate']*100:.2f}% "
        f"Stage2 P50/P95={en_dev_res['ce_only_p50_ms']:.1f}/{en_dev_res['ce_only_p95_ms']:.1f}ms "
        f"Fast P95={en_dev_res['fast_path_p95_ms']:.1f}ms All P95={en_dev_res['p95_latency_ms']:.1f}ms "
        f"EarlyExit={en_rstat.get('earlyExitRate', 0.0)*100:.1f}% "
        f"(contra={en_rstat.get('earlyExitContraFwdTotal', 0)}, low={en_rstat.get('earlyExitLowEntailFwdTotal', 0)}, rev={en_rstat.get('reversePassTotal', 0)})"
    )

    # === 2. ZH DEV-ONLY CALIBRATION & EVALUATION (0 AFQMC, 0 LCQMC) ===
    post_json(f"{reranker_url.rstrip('/')}/reset_stats", {})
    zh_dev_by_ds = {}
    for name in ["pawsx_zh", "bq", "gsm8k_zh"]:
        zh_dev_by_ds[name] = json.loads((zh_data_dir / f"{name}.json").read_text(encoding="utf-8"))["dev"]
    zh_dev_events, zh_dev_oracle = zh_eval.build_pair_stream(zh_dev_by_ds, system_domain="domain:dev_cal")

    zh_base_params = {
        "l2_similarity_threshold": 0.78,
        "reranker_grey_low": 0.82,
        "reranker_grey_high": 0.96,
        "reranker_top_k": 2,
        "reranker_max_length": 160,
        "stage2_early_exit_contra": 0.35,
        "stage2_early_exit_entail": 0.40,
        "stage2_top2_margin": 0.04,
        "reranker_timeout_ms": timeout_ms,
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
    # Fit DEV-only Platt calibration on non-AFQMC BQ dev (same as run_zh_lodo_eval.py)
    platt_cal = zh_eval.fit_platt_on_dev(reranker_url, zh_dev_by_ds["bq"])
    zh_base_params["platt_bias"] = platt_cal["platt_bias"]
    zh_base_params["platt_temp"] = platt_cal["platt_temp"]
    zh_cal = zh_eval.calibrate_crc_on_dev(
        gateway_url, embed_url, reranker_url, zh_dev_events, zh_dev_oracle, zh_base_params
    )
    zh_locked = dict(zh_base_params)
    zh_locked["lambda_ce"] = zh_cal["lambda_ce"]
    zh_locked["lambda_fast"] = zh_cal["lambda_fast"]

    post_json(f"{reranker_url.rstrip('/')}/reset_stats", {})
    zh_eval.configure_gateway(gateway_url, embed_url, reranker_url, zh_locked, zh_dev_oracle, reset_all=True)
    zh_dev_res = zh_eval.eval_gateway_stream(gateway_url, zh_dev_events, send_shadow_audit=False, record_traces=False)
    zh_rstat = zh_dev_res.get("reranker_stats", {})
    print(
        f"[ZH DEV Locked ({mode})] HitPrec={zh_dev_res['hit_only_precision']*100:.2f}% "
        f"ValidRec={zh_dev_res['valid_recall']*100:.2f}% "
        f"PAWSX_FP={zh_dev_res['pawsx_fp_rate']*100:.2f}% GSM_FP={zh_dev_res['gsm8k_zh_fp_rate']*100:.2f}% "
        f"Stage2 P50/P95={zh_dev_res['ce_only_p50_ms']:.1f}/{zh_dev_res['ce_only_p95_ms']:.1f}ms "
        f"Fast P95={zh_dev_res['fast_path_p95_ms']:.1f}ms All P95={zh_dev_res['p95_ms']:.1f}ms "
        f"EarlyExit={zh_rstat.get('earlyExitRate', 0.0)*100:.1f}% "
        f"(contra={zh_rstat.get('earlyExitContraFwdTotal', 0)}, low={zh_rstat.get('earlyExitLowEntailFwdTotal', 0)}, rev={zh_rstat.get('reversePassTotal', 0)})"
    )

    health_after = get_json(f"{reranker_url.rstrip('/')}/healthz")
    rss_mb_after = float(health_after.get("rss_mb", rss_mb_before))

    out = {
        "mode": mode,
        "rss_mb_before": rss_mb_before,
        "rss_mb_after": rss_mb_after,
        "nli_model": health_after.get("nli_model"),
        "ce_model": health_after.get("ce_model"),
        "en_dev": {
            "requests": len(en_dev_events),
            "hit_only_precision": en_dev_res["hit_only_precision"],
            "l2_hit_only_precision": en_dev_res["l2_hit_only_precision"],
            "valid_recall": en_valid_recall,
            "paws_recall": en_paws_rec,
            "qqp_recall": en_qqp_rec,
            "paws_fp": en_dev_res["paws_false_hit_rate"],
            "gsm8k_fp": en_dev_res["gsm8k_false_hit_rate"],
            "ce_only_p50_ms": en_dev_res["ce_only_p50_ms"],
            "ce_only_p95_ms": en_dev_res["ce_only_p95_ms"],
            "fast_path_p50_ms": en_dev_res["fast_path_p50_ms"],
            "fast_path_p95_ms": en_dev_res["fast_path_p95_ms"],
            "all_p50_ms": en_dev_res["p50_latency_ms"],
            "all_p95_ms": en_dev_res["p95_latency_ms"],
            "reranker_trigger_rate": en_dev_res["reranker_trigger_rate"],
            "early_exit_rate": en_rstat.get("earlyExitRate", 0.0),
            "early_exit_contra_fwd": en_rstat.get("earlyExitContraFwdTotal", 0),
            "early_exit_low_entail_fwd": en_rstat.get("earlyExitLowEntailFwdTotal", 0),
            "reverse_pass": en_rstat.get("reversePassTotal", 0),
            "timeouts": en_rstat.get("timeoutsTotal", 0),
            "locked_params": {
                "grey_low": en_best_params["reranker_grey_low"],
                "grey_high": en_best_params["reranker_grey_high"],
                "lambda_ce": en_best_params["crc_risk_threshold"],
                "lambda_fast": en_best_params["crc_fast_risk_threshold"],
            },
        },
        "zh_dev": {
            "requests": len(zh_dev_events),
            "hit_only_precision": zh_dev_res["hit_only_precision"],
            "valid_recall": zh_dev_res["valid_recall"],
            "pawsx_fp": zh_dev_res["pawsx_fp_rate"],
            "gsm8k_zh_fp": zh_dev_res["gsm8k_zh_fp_rate"],
            "ce_only_p50_ms": zh_dev_res["ce_only_p50_ms"],
            "ce_only_p95_ms": zh_dev_res["ce_only_p95_ms"],
            "fast_path_p50_ms": zh_dev_res["fast_path_p50_ms"],
            "fast_path_p95_ms": zh_dev_res["fast_path_p95_ms"],
            "all_p50_ms": zh_dev_res["p50_ms"],
            "all_p95_ms": zh_dev_res["p95_ms"],
            "reranker_trigger_rate": zh_dev_res["reranker_trigger_rate"],
            "early_exit_rate": zh_rstat.get("earlyExitRate", 0.0),
            "early_exit_contra_fwd": zh_rstat.get("earlyExitContraFwdTotal", 0),
            "early_exit_low_entail_fwd": zh_rstat.get("earlyExitLowEntailFwdTotal", 0),
            "reverse_pass": zh_rstat.get("reversePassTotal", 0),
            "timeouts": zh_rstat.get("timeoutsTotal", 0),
            "locked_params": {
                "lambda_ce": zh_locked["lambda_ce"],
                "lambda_fast": zh_locked["lambda_fast"],
            },
        },
    }
    out_path = Path("benchmarks/reports") / f"phase65_dev_ablation_{mode}.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Saved] {out_path}")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gateway-url", default="http://127.0.0.1:18080")
    parser.add_argument("--embed-url", default="http://127.0.0.1:18090")
    parser.add_argument("--reranker-url", default="http://127.0.0.1:18091")
    parser.add_argument("--en-data-dir", default="benchmarks/data")
    parser.add_argument("--zh-data-dir", default="benchmarks/data_zh")
    parser.add_argument("--timeout-ms", type=int, default=2000)
    args = parser.parse_args()
    run_dev_ablation_for_active_server(
        args.gateway_url,
        args.embed_url,
        args.reranker_url,
        Path(args.en_data_dir),
        Path(args.zh_data_dir),
        args.timeout_ms,
    )


if __name__ == "__main__":
    main()
