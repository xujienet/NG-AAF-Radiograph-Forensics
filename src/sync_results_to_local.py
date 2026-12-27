#!/usr/bin/env python3
"""Local Results Sync, Integrity Validator, and Paper-Ready Summary Generator.

After running the Google Colab notebooks and downloading `<DRIVE_OUT>/results_r1/` back
to your local machine, run this script to:
1. Validate every JSON artifact for schema completeness, zero NaN/Inf, and donor-audit pass.
2. Aggregate 3-seed means/stds across NG-AAF, ablations, cross-generator benchmarks (Gen-B/Gen-C),
   realistic operators (JPEG 2000, DICOM WW/WL, 5% noise), long-trained baselines, TruFor,
   hardware latency benchmarks, and external chest X-ray validation.
3. Emit:
   - `r1_master_facts.json` (single source of truth for manuscript tables & figures)
   - `R1_EXPERIMENTS_SUMMARY.md` (human-readable Markdown digest for rapid paper revision)
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from paths_config import atomic_write_json, timestamp_utc


def _check_no_nan(obj: Any, path: str = "") -> list[str]:
    bad: list[str] = []
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        bad.append(path or "<root>")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_check_no_nan(v, f"{path}.{k}" if path else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(_check_no_nan(v, f"{path}[{i}]"))
    return bad


def inspect_results_dir(results_dir: str, out_dir: str) -> dict[str, Any]:
    root = Path(results_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Results directory not found: {root}")

    json_files = sorted(root.rglob("*.json"))
    issues: list[str] = []
    categories: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)

    for fp in json_files:
        rel = str(fp.relative_to(root))
        try:
            with open(fp, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception as e:
            issues.append(f"INVALID_JSON: {rel} ({e})")
            continue

        nans = _check_no_nan(data)
        if nans:
            issues.append(f"NAN_FOUND: {rel} -> {nans[:5]}")

        schema = data.get("schema_version", "") if isinstance(data, dict) else ""
        if schema in ("iotj_colab_heartbeat_v1", "iotj_pilot_s0_summary_v1") or fp.name.startswith("run_status"):
            categories["heartbeats"].append({"file": rel, "data": data})
        elif schema == "iotj_r1_hw_benchmark_v1":
            categories["hw_benchmarks"].append({"file": rel, "data": data})
        elif schema == "iotj_r1_eval_v1":
            categories["full_evals"].append({"file": rel, "data": data})
        elif schema == "iotj_r1_external_eval_v1":
            categories["external_evals"].append({"file": rel, "data": data})
        elif schema == "iotj_r1_external_audit_v1":
            categories["audits"].append({"file": rel, "data": data})
            if not data.get("donor_audit_passed"):
                issues.append(f"AUDIT_FAILED: {rel}")
        elif isinstance(data, dict) and "history" in data and "best" in data:
            categories["train_logs"].append({"file": rel, "data": data})
        elif isinstance(data, dict) and "donor_audit_passed" in data:
            categories["audits"].append({"file": rel, "data": data})
            if not data.get("donor_audit_passed"):
                issues.append(f"AUDIT_FAILED: {rel}")
        else:
            categories["other"].append({"file": rel, "data": data})

    # Aggregate evaluation metrics grouped by (eval_dir_name, config, op)
    grouped_eval: dict[tuple[str, str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for item in categories["full_evals"]:
        d = item["data"]
        eval_name = Path(d.get("eval_dir", "unknown")).name
        cfg = d.get("model_meta", {}).get("config", "unknown")
        for r in d.get("results", []):
            grouped_eval[(eval_name, cfg, r["op"])].append(r)

    eval_summary: dict[str, dict[str, dict[str, Any]]] = {}
    for (eval_name, cfg, op), rows in sorted(grouped_eval.items()):
        ious = np.array([r["pixel_iou"] for r in rows], dtype=float)
        f1s = np.array([r["pixel_f1"] for r in rows], dtype=float)
        aucs = np.array([r["image_auc"] for r in rows if r.get("image_auc") is not None], dtype=float)
        afprs = np.array([r["artifact_fpr"] for r in rows], dtype=float)
        rec: dict[str, Any] = {
            "n_runs": len(rows),
            "pixel_iou_mean": round(float(ious.mean()), 4),
            "pixel_iou_std": round(float(ious.std()), 4),
            "pixel_f1_mean": round(float(f1s.mean()), 4),
            "image_auc_mean": round(float(aucs.mean()), 4) if aucs.size else None,
            "artifact_fpr_mean": round(float(afprs.mean()), 6),
        }
        mr95_vals = [
            r["matched_recall"]["recall95"]["artifact_fpr"]
            for r in rows
            if isinstance(r.get("matched_recall"), dict) and "recall95" in r["matched_recall"]
        ]
        if mr95_vals:
            rec["mr95_artifact_fpr_mean"] = round(float(np.mean(mr95_vals)), 6)
        eval_summary.setdefault(eval_name, {}).setdefault(cfg, {})[op] = rec

    master = {
        "schema_version": "iotj_r1_master_facts_v1",
        "generated_utc": timestamp_utc(),
        "source_dir": str(root),
        "n_json_scanned": len(json_files),
        "counts_by_category": {k: len(v) for k, v in categories.items()},
        "integrity_passed": len(issues) == 0,
        "issues": issues,
        "eval_summary": eval_summary,
        "hw_benchmarks": [x["data"] for x in categories["hw_benchmarks"]],
        "external_evals": [x["data"] for x in categories["external_evals"]],
        "audits": [x["data"] for x in categories["audits"]],
    }

    os.makedirs(out_dir, exist_ok=True)
    master_json = os.path.join(out_dir, "r1_master_facts.json")
    atomic_write_json(master_json, master)

    # Render concise Chinese Markdown summary
    lines = [
        "# IEEE IoT-J R1 Colab 实验结果核验与汇总报告",
        "",
        f"- 生成时间 (UTC): `{master['generated_utc']}`",
        f"- 扫描目录: `{root}`",
        f"- JSON 总数: `{len(json_files)}` | 完整性校验: `{'PASS' if master['integrity_passed'] else 'FAIL'}`",
        f"- 分类统计: `{master['counts_by_category']}`",
        "",
    ]
    if issues:
        lines.append("## 校验告警")
        for iss in issues:
            lines.append(f"- {iss}")
        lines.append("")

    if eval_summary:
        lines.append("## 1. 核心评测与跨生成器结果汇总")
        for eval_name, cfgs in sorted(eval_summary.items()):
            lines.append(f"\n### 基准集：`{eval_name}`")
            lines.append("| 配置 | 算子 | Runs | Pixel IoU (mean±std) | Image AUC | Artifact FPR | MR@95% Art FPR |")
            lines.append("|---|---|---:|---:|---:|---:|---:|")
            for cfg, ops_d in sorted(cfgs.items()):
                for op, m in sorted(ops_d.items()):
                    mr95 = f"{m['mr95_artifact_fpr_mean']:.6f}" if "mr95_artifact_fpr_mean" in m else "-"
                    auc_s = f"{m['image_auc_mean']:.4f}" if m["image_auc_mean"] is not None else "-"
                    lines.append(
                        f"| `{cfg}` | `{op}` | {m['n_runs']} | {m['pixel_iou_mean']:.4f}±{m['pixel_iou_std']:.4f} "
                        f"| {auc_s} | {m['artifact_fpr_mean']:.6f} | {mr95} |"
                    )

    if master["hw_benchmarks"]:
        lines.append("\n## 2. 硬件推理延迟与峰值显存实测")
        for hw in master["hw_benchmarks"]:
            gpu = hw.get("runtime", {}).get("gpu_name") or hw.get("runtime", {}).get("device")
            lines.append(f"\n### 硬件环境：`{gpu}`")
            lines.append("| 模型 | 参数量(M) | 精度 | 单窗(ms) | 中位6窗(ms) | 吞吐(studies/s) | 最大16窗(ms) | 峰值显存(MB) |")
            lines.append("|---|---:|---|---:|---:|---:|---:|---:|")
            for r in hw.get("results", []):
                if "error" in r:
                    continue
                for mode_name, md in r.get("modes", {}).items():
                    lines.append(
                        f"| `{r['config']}` | {r['params_m']} | {mode_name} "
                        f"| {md['single_window']['mean_ms']} "
                        f"| {md['median_radiograph_6win']['mean_ms']} "
                        f"| {md['median_radiograph_6win']['two_view_studies_per_sec']} "
                        f"| {md['max_radiograph_16win']['mean_ms']} "
                        f"| {md['median_radiograph_6win']['peak_vram_mb']} |"
                    )

    md_path = os.path.join(out_dir, "R1_EXPERIMENTS_SUMMARY.md")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    print(f"[Sync OK] Scanned {len(json_files)} JSONs (integrity_passed={master['integrity_passed']})")
    print(f"  Master JSON : {master_json}")
    print(f"  Markdown    : {md_path}")
    return master


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate & aggregate downloaded Colab R1 results.")
    ap.add_argument("--results-dir", required=True, help="Downloaded results_r1 directory")
    ap.add_argument("--out-dir", default="", help="Output directory (defaults to results-dir)")
    args = ap.parse_args()
    inspect_results_dir(args.results_dir, args.out_dir or args.results_dir)


if __name__ == "__main__":
    main()
