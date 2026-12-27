#!/usr/bin/env python3
"""任务 2：Copy-move（1,961 例）与 Splicing（1,004 例）分开评估全部 6 个 512px 配置。

覆盖全部 18 个退化条件（含 Clean, scale80, blur7, jpeg50/30, noise20/50, pacs1, pacs2 等），
同时报告 matched-pair 全图池化口径与 tampered-only 仅篡改图池化口径的 IoU / F1 / Image AUC / Retention。

输出：analysis_out/by_family.json
"""
from __future__ import annotations

import time
import numpy as np

from common_loader import (
    ALL_OPS,
    CONFIGS_512,
    DISPLAY_NAMES,
    SEEDS,
    auc_score,
    load_sweep_rec,
    load_test_metadata,
    pooled_iou_f1,
    summarize_seeds,
    write_json,
)


def main() -> None:
    t0 = time.time()
    meta = load_test_metadata()
    label = meta["label"]
    pm_id = meta["pair_method_id"]  # 1=copy-move, 2=splicing（含其配对 authentic）

    families = {
        "copy_move": {
            "pair_mask": pm_id == 1,
            "tam_mask": (pm_id == 1) & (label == 1),
            "auth_mask": (pm_id == 1) & (label == 0),
        },
        "splicing": {
            "pair_mask": pm_id == 2,
            "tam_mask": (pm_id == 2) & (label == 1),
            "auth_mask": (pm_id == 2) & (label == 0),
        },
    }

    # 校验样本数与患者/检查覆盖数
    fam_meta = {}
    for fname, masks in families.items():
        n_tam = int(masks["tam_mask"].sum())
        n_auth = int(masks["auth_mask"].sum())
        n_pair = int(masks["pair_mask"].sum())
        assert n_tam == n_auth and n_pair == n_tam + n_auth
        pats = np.unique(meta["patient_id"][masks["tam_mask"]])
        studies = np.unique(meta["study_key"][masks["tam_mask"]])
        area_px = meta["area_px"][masks["tam_mask"]]
        area_frac = meta["area_frac"][masks["tam_mask"]]
        fam_meta[fname] = {
            "n_tampered": n_tam,
            "n_authentic_paired": n_auth,
            "n_total_paired": n_pair,
            "n_patients": int(len(pats)),
            "n_studies": int(len(studies)),
            "median_area_px": float(np.median(area_px)),
            "mean_area_px": float(np.mean(area_px)),
            "median_area_frac": float(np.median(area_frac)),
            "mean_area_frac": float(np.mean(area_frac)),
        }
    assert fam_meta["copy_move"]["n_tampered"] == 1961
    assert fam_meta["splicing"]["n_tampered"] == 1004
    print("Family 校验通过:", {k: (v["n_tampered"], v["n_patients"]) for k, v in fam_meta.items()})

    # 先收集 clean (none) 基准以便计算每种子保留率 retention = IoU(op) / IoU(none)
    clean_base = {}  # (cfg, seed, fname) -> (iou_m, iou_t)
    raw_store = {}   # (cfg, op, fname) -> list of per-seed dict

    for cfg in CONFIGS_512:
        for seed in SEEDS:
            rec_none, ci_none = load_sweep_rec(cfg, seed, "none")
            for fname, masks in families.items():
                iou_m0, _, _, _ = pooled_iou_f1(rec_none, ci_none, masks["pair_mask"])
                iou_t0, _, _, _ = pooled_iou_f1(rec_none, ci_none, masks["tam_mask"])
                clean_base[(cfg, seed, fname)] = (iou_m0, iou_t0)

        for op in ALL_OPS:
            for fname, masks in families.items():
                per_seed = []
                for seed in SEEDS:
                    rec, ci = load_sweep_rec(cfg, seed, op)
                    iou_m, f1_m, prec_m, rec_m = pooled_iou_f1(rec, ci, masks["pair_mask"])
                    iou_t, f1_t, prec_t, rec_t = pooled_iou_f1(rec, ci, masks["tam_mask"])
                    auc_v = auc_score(rec[masks["pair_mask"], ci["score"]], label[masks["pair_mask"]])

                    art_px = float(rec[masks["pair_mask"], ci["art_px"]].sum())
                    art_hit = float(rec[masks["pair_mask"], ci["art_hit"]].sum())
                    auth_px = float(rec[masks["pair_mask"], ci["auth_px"]].sum())
                    auth_hit = float(rec[masks["pair_mask"], ci["auth_hit"]].sum())

                    iou_m0, iou_t0 = clean_base[(cfg, seed, fname)]
                    per_seed.append({
                        "matched_pair_iou": iou_m,
                        "matched_pair_f1": f1_m,
                        "tampered_only_iou": iou_t,
                        "tampered_only_f1": f1_t,
                        "tampered_precision": prec_t,
                        "tampered_recall": rec_t,
                        "image_auc": auc_v,
                        "retention_matched_iou": iou_m / iou_m0 if iou_m0 > 0 else float("nan"),
                        "retention_tampered_iou": iou_t / iou_t0 if iou_t0 > 0 else float("nan"),
                        "artifact_fpr": art_hit / max(art_px, 1.0),
                        "authentic_fpr": auth_hit / max(auth_px, 1.0),
                    })
                raw_store[(cfg, op, fname)] = per_seed

    out_ops = {}
    metrics = [
        "matched_pair_iou", "matched_pair_f1",
        "tampered_only_iou", "tampered_only_f1",
        "tampered_precision", "tampered_recall",
        "image_auc",
        "retention_matched_iou", "retention_tampered_iou",
        "artifact_fpr", "authentic_fpr",
    ]
    for op in ALL_OPS:
        op_entry = {}
        for cfg in CONFIGS_512:
            cfg_entry = {"display_name": DISPLAY_NAMES[cfg]}
            for fname in ("copy_move", "splicing"):
                rows = raw_store[(cfg, op, fname)]
                cfg_entry[fname] = {m: summarize_seeds([r[m] for r in rows]) for m in metrics}
            # 计算 splicing - copy_move 差值（逐种子再平均）
            cm_rows = raw_store[(cfg, op, "copy_move")]
            sp_rows = raw_store[(cfg, op, "splicing")]
            cfg_entry["splicing_minus_copy_move"] = {
                m: summarize_seeds([sp_rows[i][m] - cm_rows[i][m] for i in range(len(SEEDS))])
                for m in ("matched_pair_iou", "matched_pair_f1", "tampered_only_iou", "image_auc", "retention_matched_iou")
            }
            op_entry[cfg] = cfg_entry
        out_ops[op] = op_entry

    # 打印重点条件摘要
    for op in ("none", "scale80", "blur7", "noise50", "pacs1", "pacs2"):
        print(f"\n=== {op} ===")
        for cfg in CONFIGS_512:
            cm = out_ops[op][cfg]["copy_move"]
            sp = out_ops[op][cfg]["splicing"]
            print(
                f"  {cfg:<13} CM: IoU={cm['matched_pair_iou']['mean']:.4f}(ret={cm['retention_matched_iou']['mean']:.4f}) "
                f"F1={cm['matched_pair_f1']['mean']:.4f} AUC={cm['image_auc']['mean']:.4f} | "
                f"SP: IoU={sp['matched_pair_iou']['mean']:.4f}(ret={sp['retention_matched_iou']['mean']:.4f}) "
                f"F1={sp['matched_pair_f1']['mean']:.4f} AUC={sp['image_auc']['mean']:.4f}"
            )

    payload = {
        "task": "Task 2: Copy-Move vs Splicing Stratified Evaluation",
        "source_script": "task2_by_family.py",
        "families": fam_meta,
        "definitions": {
            "matched_pair_iou": "Pooled tp/(tp+fp+fn) over the family's tampered images plus their matched pristine counterparts (conserves full test-set pooled counts).",
            "tampered_only_iou": "Pooled tp/(tp+fp+fn) over the family's tampered images only.",
            "image_auc": "Mann-Whitney ROC-AUC separating the family's tampered images from their matched pristine counterparts.",
            "retention": "Per-seed degraded IoU divided by the same family's clean (none) IoU, then averaged over 3 seeds.",
        },
        "operators": out_ops,
    }
    out_path = write_json("by_family.json", payload)
    print(f"\n完成任务 2 ({time.time()-t0:.1f}s)，已写入 {out_path}")


if __name__ == "__main__":
    main()
