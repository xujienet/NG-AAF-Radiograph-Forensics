#!/usr/bin/env python3
"""任务 4：Casts（石膏 26.7%）与 Metal / Text 伪影分层评估。

直接从 clearwrist 源元数据与 sweep 逐图记录量化：
1. has_cast=1 vs has_cast=0 的定位 IoU/F1 与未篡改片误报率（含非标注区即石膏/解剖区误报像素数！）
2. has_metal=1 vs has_metal=0、4 组互斥交叉层（cast_only / metal_only / cast_and_metal / neither）
3. has_text_box=1 vs has_text_box=0 及标注伪影面积三分位分组
4. 对含石膏 vs 不含石膏（及含金属 vs 不含金属）的逐图定位 IoU 与未篡改片误报像素数执行 Mann-Whitney U 显著性检验。

输出：analysis_out/cast_stratified.json
"""
from __future__ import annotations

import time
import numpy as np
from scipy import stats

from common_loader import (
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

STRAT_OPS = ["none", "scale80", "blur7", "pacs1", "pacs2", "noise50"]


def eval_stratum(rec: np.ndarray, ci: dict[str, int], label: np.ndarray, sel_all: np.ndarray) -> dict:
    """对给定分层掩码 sel_all（覆盖配对正负图）计算完整定位与未篡改误报指标。"""
    sel_tam = sel_all & (label == 1)
    sel_auth = sel_all & (label == 0)
    n_tam = int(sel_tam.sum())
    n_auth = int(sel_auth.sum())
    if n_tam == 0:
        return {}

    iou_m, f1_m, _, _ = pooled_iou_f1(rec, ci, sel_all)
    iou_t, f1_t, prec_t, rec_t = pooled_iou_f1(rec, ci, sel_tam)

    # 逐图 IoU（仅 tampered 图）
    tp_i = rec[sel_tam, ci["tp"]]
    fp_i = rec[sel_tam, ci["fp"]]
    fn_i = rec[sel_tam, ci["fn"]]
    per_img_iou = tp_i / np.maximum(tp_i + fp_i + fn_i, 1.0)

    auc_v = auc_score(rec[sel_all, ci["score"]], label[sel_all]) if (n_tam >= 2 and n_auth >= 2) else float("nan")

    # 像素级 FPR（全图以及仅未篡改图）
    art_px_all = float(rec[sel_all, ci["art_px"]].sum())
    art_hit_all = float(rec[sel_all, ci["art_hit"]].sum())
    auth_px_all = float(rec[sel_all, ci["auth_px"]].sum())
    auth_hit_all = float(rec[sel_all, ci["auth_hit"]].sum())

    # 未篡改片专项误报分析（石膏没有 bbox，若误报石膏会直接落入 clean_non_art_fp_px = fp - art_hit = auth_hit）
    c_fp = rec[sel_auth, ci["fp"]]
    c_art_hit = rec[sel_auth, ci["art_hit"]]
    c_auth_hit = rec[sel_auth, ci["auth_hit"]]
    c_auth_px = rec[sel_auth, ci["auth_px"]]
    c_art_px = rec[sel_auth, ci["art_px"]]
    c_score = rec[sel_auth, ci["score"]]
    c_non_art_fp = np.maximum(c_fp - c_art_hit, 0.0)  # 在未篡改图上等价于 auth_hit

    c_fp_tot = float(c_fp.sum())
    c_art_tot = float(c_art_hit.sum())

    return {
        "n_tampered": n_tam,
        "n_authentic": n_auth,
        "matched_pair_iou": iou_m,
        "matched_pair_f1": f1_m,
        "tampered_only_iou": iou_t,
        "tampered_only_f1": f1_t,
        "tampered_precision": prec_t,
        "tampered_recall": rec_t,
        "per_image_iou_mean": float(per_img_iou.mean()),
        "per_image_iou_median": float(np.median(per_img_iou)),
        "per_image_frac_lt_0_8": float((per_img_iou < 0.8).mean()),
        "image_auc": auc_v,
        "all_artifact_pixel_fpr": art_hit_all / max(art_px_all, 1.0) if art_px_all > 0 else None,
        "all_authentic_pixel_fpr": auth_hit_all / max(auth_px_all, 1.0),
        "clean_authentic_pixel_fpr": float(c_auth_hit.sum() / max(c_auth_px.sum(), 1.0)),
        "clean_artifact_pixel_fpr": float(c_art_hit.sum() / max(c_art_px.sum(), 1.0)) if c_art_px.sum() > 0 else None,
        "clean_any_fp_rate": float((c_fp >= 1).mean()),
        "clean_ge100_fp_rate": float((c_fp >= 100).mean()),
        "clean_ge1000_fp_rate": float((c_fp >= 1000).mean()),
        "clean_any_non_art_fp_rate": float((c_non_art_fp >= 1).mean()),
        "clean_ge100_non_art_fp_rate": float((c_non_art_fp >= 100).mean()),
        "clean_total_fp_px": float(c_fp_tot),
        "clean_mean_fp_px": float(c_fp.mean()),
        "clean_median_fp_px": float(np.median(c_fp)),
        "clean_mean_non_art_fp_px": float(c_non_art_fp.mean()),
        "clean_mean_art_fp_px": float(c_art_hit.mean()),
        "clean_share_fp_on_artifact": float(c_art_tot / c_fp_tot) if c_fp_tot > 0 else None,
        "clean_mean_q9995_score": float(c_score.mean()),
        "clean_p95_q9995_score": float(np.percentile(c_score, 95.0)),
    }


def mw_compare(a: np.ndarray, b: np.ndarray) -> dict:
    """双侧 Mann-Whitney U 检验（比较组 A vs 组 B 的逐图分布）。"""
    res = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {
        "n_a": int(len(a)),
        "n_b": int(len(b)),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "median_a": float(np.median(a)),
        "median_b": float(np.median(b)),
        "mean_diff_a_minus_b": float(a.mean() - b.mean()),
        "u_statistic": float(res.statistic),
        "p_value": float(res.pvalue),
    }


def main() -> None:
    t0 = time.time()
    meta = load_test_metadata()
    label = meta["label"]
    has_cast = meta["has_cast"] == 1
    has_metal = meta["has_metal"] == 1
    has_text = meta["has_text_box"] == 1

    # 获取标注伪影像素占比（来自 rec_none，按图像固定）
    rec0, ci0 = load_sweep_rec("aaf", 0, "none")
    art_frac = rec0[:, ci0["art_px"]] / np.maximum(rec0[:, ci0["h"]] * rec0[:, ci0["w"]], 1.0)
    q33, q67 = np.percentile(art_frac[label == 1], [33.3333, 66.6667])

    strata_masks = {
        "all": np.ones(len(label), dtype=bool),
        "cast": has_cast,
        "no_cast": ~has_cast,
        "metal": has_metal,
        "no_metal": ~has_metal,
        "cast_only": has_cast & (~has_metal),
        "metal_only": (~has_cast) & has_metal,
        "cast_and_metal": has_cast & has_metal,
        "neither_cast_nor_metal": (~has_cast) & (~has_metal),
        "has_text_box": has_text,
        "no_text_box": ~has_text,
        "artifact_area_low": art_frac <= q33,
        "artifact_area_mid": (art_frac > q33) & (art_frac <= q67),
        "artifact_area_high": art_frac > q67,
    }

    strata_counts = {}
    for sname, m in strata_masks.items():
        n_t = int((m & (label == 1)).sum())
        n_a = int((m & (label == 0)).sum())
        n_p = int(len(np.unique(meta["patient_id"][m & (label == 1)])))
        strata_counts[sname] = {
            "n_tampered": n_t,
            "n_authentic": n_a,
            "fraction_of_test": float(n_t / meta["n_tampered"]),
            "n_patients": n_p,
        }
    print("分层样本数:", {k: (v["n_tampered"], f"{v['fraction_of_test']:.2%}") for k, v in strata_counts.items()})

    out_ops = {}
    for op in STRAT_OPS:
        op_block = {}
        for cfg in CONFIGS_512:
            # 按种子收集分层结果与逐图向量（用于 3-seed 平均后的组间 Mann-Whitney 检验）
            per_stratum_seeds = {sn: [] for sn in strata_masks}
            per_img_iou_seeds = []
            clean_fp_seeds = []
            clean_non_art_fp_seeds = []

            for seed in SEEDS:
                rec, ci = load_sweep_rec(cfg, seed, op)
                for sname, m in strata_masks.items():
                    per_stratum_seeds[sname].append(eval_stratum(rec, ci, label, m))

                # 逐图 3-seed 向量（仅 tampered 图的 IoU，仅 authentic 图的 fp 与 non_art_fp）
                tam_m = label == 1
                auth_m = label == 0
                tp_i = rec[tam_m, ci["tp"]]
                fp_i = rec[tam_m, ci["fp"]]
                fn_i = rec[tam_m, ci["fn"]]
                per_img_iou_seeds.append(tp_i / np.maximum(tp_i + fp_i + fn_i, 1.0))
                clean_fp_seeds.append(rec[auth_m, ci["fp"]])
                clean_non_art_fp_seeds.append(
                    np.maximum(rec[auth_m, ci["fp"]] - rec[auth_m, ci["art_hit"]], 0.0)
                )

            mean_img_iou = np.mean(per_img_iou_seeds, axis=0)
            mean_clean_fp = np.mean(clean_fp_seeds, axis=0)
            mean_clean_non_art_fp = np.mean(clean_non_art_fp_seeds, axis=0)

            cast_tam = has_cast[label == 1]
            cast_auth = has_cast[label == 0]
            metal_tam = has_metal[label == 1]
            metal_auth = has_metal[label == 0]

            strata_summary = {}
            for sname, rows in per_stratum_seeds.items():
                if not rows or not rows[0]:
                    continue
                s_dict = {"n_tampered": rows[0]["n_tampered"], "n_authentic": rows[0]["n_authentic"]}
                for k in rows[0].keys():
                    if k in ("n_tampered", "n_authentic"):
                        continue
                    s_dict[k] = summarize_seeds([r[k] for r in rows])
                strata_summary[sname] = s_dict

            # 组间差异：cast - no_cast, metal - no_metal
            def _diff_seeds(s1: str, s2: str, metric: str) -> dict:
                r1, r2 = per_stratum_seeds[s1], per_stratum_seeds[s2]
                return summarize_seeds([r1[i][metric] - r2[i][metric] for i in range(len(SEEDS))])

            op_block[cfg] = {
                "display_name": DISPLAY_NAMES[cfg],
                "strata": strata_summary,
                "cast_vs_no_cast": {
                    "matched_pair_iou_diff": _diff_seeds("cast", "no_cast", "matched_pair_iou"),
                    "tampered_only_iou_diff": _diff_seeds("cast", "no_cast", "tampered_only_iou"),
                    "clean_ge100_fp_rate_diff": _diff_seeds("cast", "no_cast", "clean_ge100_fp_rate"),
                    "clean_mean_non_art_fp_px_diff": _diff_seeds("cast", "no_cast", "clean_mean_non_art_fp_px"),
                    "mw_per_image_iou": mw_compare(mean_img_iou[cast_tam], mean_img_iou[~cast_tam]),
                    "mw_clean_total_fp_px": mw_compare(mean_clean_fp[cast_auth], mean_clean_fp[~cast_auth]),
                    "mw_clean_non_art_fp_px": mw_compare(mean_clean_non_art_fp[cast_auth], mean_clean_non_art_fp[~cast_auth]),
                },
                "metal_vs_no_metal": {
                    "matched_pair_iou_diff": _diff_seeds("metal", "no_metal", "matched_pair_iou"),
                    "tampered_only_iou_diff": _diff_seeds("metal", "no_metal", "tampered_only_iou"),
                    "clean_ge100_fp_rate_diff": _diff_seeds("metal", "no_metal", "clean_ge100_fp_rate"),
                    "clean_mean_non_art_fp_px_diff": _diff_seeds("metal", "no_metal", "clean_mean_non_art_fp_px"),
                    "mw_per_image_iou": mw_compare(mean_img_iou[metal_tam], mean_img_iou[~metal_tam]),
                    "mw_clean_total_fp_px": mw_compare(mean_clean_fp[metal_auth], mean_clean_fp[~metal_auth]),
                },
            }
        out_ops[op] = op_block

        print(f"\n=== {op}: Cast (n=791) vs No-Cast (n=2174) ===")
        for cfg in CONFIGS_512:
            c = op_block[cfg]["strata"]["cast"]
            nc = op_block[cfg]["strata"]["no_cast"]
            m = op_block[cfg]["strata"]["metal"]
            print(
                f"  {cfg:<13} Cast IoU={c['matched_pair_iou']['mean']:.4f} vs NoCast={nc['matched_pair_iou']['mean']:.4f} "
                f"(Δ={op_block[cfg]['cast_vs_no_cast']['matched_pair_iou_diff']['mean']:+.4f}) | "
                f"Clean >=100px FA: Cast={c['clean_ge100_fp_rate']['mean']:.2%} vs NoCast={nc['clean_ge100_fp_rate']['mean']:.2%} | "
                f"Clean non-art px: Cast={c['clean_mean_non_art_fp_px']['mean']:.1f} vs NoCast={nc['clean_mean_non_art_fp_px']['mean']:.1f} | "
                f"Metal IoU={m['matched_pair_iou']['mean']:.4f}"
            )

    payload = {
        "task": "Task 4: Cast, Metal, and Text Artifact Stratified Evaluation",
        "source_script": "task4_cast_stratified.py",
        "strata_counts": strata_counts,
        "artifact_area_tertile_thresholds": {"q33_frac": float(q33), "q67_frac": float(q67)},
        "definitions": {
            "has_cast": "Source clinical metadata flag from GRAZPEDWRI-DX/clearwrist (unboxed structure; 791/2,965 = 26.68% of test pairs).",
            "has_metal": "Source clinical metadata flag & metal bounding box indicator (115/2,965 = 3.88% of test pairs).",
            "has_text_box": "Presence of burnt-in text annotation box in clearwrist bboxes (2,953/2,965 = 99.60% of test pairs).",
            "clean_mean_non_art_fp_px": "Mean false-positive pixels per untampered radiograph falling OUTSIDE annotated text/metal boxes (i.e., fp - art_hit = auth_hit), directly isolating cast/anatomy-driven false alarms.",
        },
        "operators": out_ops,
    }
    out_path = write_json("cast_stratified.json", payload)
    print(f"\n完成任务 4 ({time.time()-t0:.1f}s)，已写入 {out_path}")


if __name__ == "__main__":
    main()
