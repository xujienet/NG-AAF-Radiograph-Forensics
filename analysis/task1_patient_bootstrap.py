#!/usr/bin/env python3
"""任务 1：患者级（n=913）95% Cluster Bootstrap 置信区间与配对 Wilcoxon 显著性检验。

输出：analysis_out/patient_ci.json
"""
from __future__ import annotations

import time
import numpy as np
from scipy import stats

from common_loader import (
    CONFIGS_512,
    CORE_OPS,
    DISPLAY_NAMES,
    SEEDS,
    auc_score,
    load_sweep_rec,
    load_test_metadata,
    prepare_sorted_auc_struct,
    weighted_auc_presorted,
    write_json,
)

N_BOOT = 2000
BOOT_SEED = 20260914


def holm_bonferroni(pvals: list[float]) -> list[float]:
    """标准 Holm-Bonferroni 步降多重比较校正（保持原顺序返回）。"""
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return adj


def bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    return [min(1.0, p * m) for p in pvals]


def paired_wilcoxon_stats(x_aaf: np.ndarray, x_other: np.ndarray) -> dict:
    """对 913 位独立患者执行双侧配对 Wilcoxon 符号秩检验并计算精确效应量。"""
    diff = x_aaf - x_other
    nz = diff[diff != 0.0]
    n_pos = int((diff > 0).sum())
    n_neg = int((diff < 0).sum())
    n_tie = int((diff == 0).sum())
    if len(nz) == 0:
        return {
            "n_patients": int(len(diff)),
            "n_nonzero": 0,
            "aaf_wins": 0,
            "other_wins": 0,
            "ties": n_tie,
            "win_rate_nonzero": 0.5,
            "mean_diff": 0.0,
            "median_diff": 0.0,
            "iqr_diff": [0.0, 0.0],
            "statistic_W": 0.0,
            "p_raw": 1.0,
            "rank_biserial_r": 0.0,
        }
    res = stats.wilcoxon(x_aaf, x_other, alternative="two-sided", zero_method="wilcox")
    # 精确 rank-biserial correlation r = (W+ - W-) / (W+ + W-)
    abs_ranks = stats.rankdata(np.abs(nz))
    w_plus = float(abs_ranks[nz > 0].sum())
    w_minus = float(abs_ranks[nz < 0].sum())
    r_rb = (w_plus - w_minus) / (w_plus + w_minus)
    q25, q75 = np.percentile(diff, [25.0, 75.0])
    return {
        "n_patients": int(len(diff)),
        "n_nonzero": int(len(nz)),
        "aaf_wins": n_pos,
        "other_wins": n_neg,
        "ties": n_tie,
        "win_rate_nonzero": float(n_pos / len(nz)),
        "mean_diff": float(diff.mean()),
        "median_diff": float(np.median(diff)),
        "iqr_diff": [float(q25), float(q75)],
        "statistic_W": float(res.statistic),
        "p_raw": float(res.pvalue),
        "rank_biserial_r": float(r_rb),
    }


def main() -> None:
    t0 = time.time()
    meta = load_test_metadata()
    n_img = meta["n_images"]
    label = meta["label"]
    tam_mask = label == 1

    # 构建患者索引映射 (0..912)
    uniq_pats = meta["unique_patients"]
    n_pat = len(uniq_pats)
    pat_to_idx = {int(pid): i for i, pid in enumerate(uniq_pats)}
    img_pat_idx = np.array([pat_to_idx[int(pid)] for pid in meta["patient_id"]], dtype=np.int64)

    # 校验每位患者均有正负配对图
    pat_tam_cnt = np.bincount(img_pat_idx[tam_mask], minlength=n_pat)
    pat_auth_cnt = np.bincount(img_pat_idx[~tam_mask], minlength=n_pat)
    assert np.array_equal(pat_tam_cnt, pat_auth_cnt) and np.all(pat_tam_cnt >= 1)

    # 预先生成统一的 B x 913 患者簇有放回重采样权重矩阵，确保所有配置共享同一套 bootstrap 患者集
    rng = np.random.default_rng(BOOT_SEED)
    W_pat = rng.multinomial(n_pat, np.full(n_pat, 1.0 / n_pat), size=N_BOOT).astype(np.float64)  # (B, 913)

    # 构造稀疏归并辅助函数：按患者聚合图像级统计量
    def agg_by_patient(vals: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        if mask is None:
            return np.bincount(img_pat_idx, weights=vals, minlength=n_pat).astype(np.float64)
        return np.bincount(img_pat_idx[mask], weights=vals[mask], minlength=n_pat).astype(np.float64)

    # 校验向量化加权 AUC 与朴素展开 auc_score 数学等价（误差 < 1e-12）
    rec_check, ci_check = load_sweep_rec("aaf", 0, "noise50")
    s_check = rec_check[:, ci_check["score"]]
    st_check = prepare_sorted_auc_struct(s_check, label)
    max_auc_err = 0.0
    for b in range(5):
        w_img = W_pat[b, img_pat_idx]
        fast_v = weighted_auc_presorted(
            st_check["order"], st_check["tie_starts"], st_check["tie_ends"],
            st_check["labels_sorted"], w_img[st_check["order"]],
        )
        # 朴素展开
        reps = w_img.astype(np.int64)
        s_exp = np.repeat(s_check, reps)
        y_exp = np.repeat(label, reps)
        naive_v = auc_score(s_exp, y_exp)
        max_auc_err = max(max_auc_err, abs(fast_v - naive_v))
    assert max_auc_err < 1e-12, f"Weighted AUC verification failed: max_err={max_auc_err}"
    print(f"[验证通过] 向量化加权患者级 Bootstrap AUC 与朴素展开最大偏差 = {max_auc_err:.3e}")

    results_by_op: dict = {}
    # 用于全局跨条件多重比较校正的记录表
    global_wilcoxon_refs: list[tuple[str, str, str, dict]] = []

    for op in CORE_OPS:
        t_op = time.time()
        op_block = {
            "configs": {},
            "paired_aaf_vs_others": {},
        }
        # 暂存每个配置在每次 bootstrap 的 3-seed mean 轨迹，以及每个患者的 3-seed 指标向量
        boot_traces = {}
        patient_vectors = {}

        for cfg in CONFIGS_512:
            per_seed_info = {}
            boot_iou_m_seeds = np.zeros((len(SEEDS), N_BOOT), dtype=np.float64)
            boot_f1_m_seeds = np.zeros((len(SEEDS), N_BOOT), dtype=np.float64)
            boot_iou_t_seeds = np.zeros((len(SEEDS), N_BOOT), dtype=np.float64)
            boot_f1_t_seeds = np.zeros((len(SEEDS), N_BOOT), dtype=np.float64)
            boot_auc_seeds = np.zeros((len(SEEDS), N_BOOT), dtype=np.float64)

            pat_iou_m_seeds = np.zeros((len(SEEDS), n_pat), dtype=np.float64)
            pat_f1_m_seeds = np.zeros((len(SEEDS), n_pat), dtype=np.float64)
            pat_iou_t_seeds = np.zeros((len(SEEDS), n_pat), dtype=np.float64)
            pat_f1_t_seeds = np.zeros((len(SEEDS), n_pat), dtype=np.float64)

            pt_iou_m_list, pt_f1_m_list = [], []
            pt_iou_t_list, pt_f1_t_list = [], []
            pt_auc_list = []

            for si, seed in enumerate(SEEDS):
                rec, ci = load_sweep_rec(cfg, seed, op)
                tp = rec[:, ci["tp"]]
                fp = rec[:, ci["fp"]]
                fn = rec[:, ci["fn"]]
                scores = rec[:, ci["score"]]

                # 患者级汇聚（Matched-pair 全图池化）
                p_tp_m = agg_by_patient(tp)
                p_fp_m = agg_by_patient(fp)
                p_fn_m = agg_by_patient(fn)
                # 患者级汇聚（Tampered-only 仅篡改图池化）
                p_tp_t = agg_by_patient(tp, tam_mask)
                p_fp_t = agg_by_patient(fp, tam_mask)
                p_fn_t = agg_by_patient(fn, tam_mask)

                # 逐患者指标（用于配对 Wilcoxon）
                pat_iou_m_seeds[si] = p_tp_m / np.maximum(p_tp_m + p_fp_m + p_fn_m, 1.0)
                pat_f1_m_seeds[si] = 2.0 * p_tp_m / np.maximum(2.0 * p_tp_m + p_fp_m + p_fn_m, 1.0)
                pat_iou_t_seeds[si] = p_tp_t / np.maximum(p_tp_t + p_fp_t + p_fn_t, 1.0)
                pat_f1_t_seeds[si] = 2.0 * p_tp_t / np.maximum(2.0 * p_tp_t + p_fp_t + p_fn_t, 1.0)

                # 整体点估计
                tot_tp_m, tot_fp_m, tot_fn_m = p_tp_m.sum(), p_fp_m.sum(), p_fn_m.sum()
                pt_iou_m = float(tot_tp_m / max(tot_tp_m + tot_fp_m + tot_fn_m, 1.0))
                pt_f1_m = float(2.0 * tot_tp_m / max(2.0 * tot_tp_m + tot_fp_m + tot_fn_m, 1.0))
                tot_tp_t, tot_fp_t, tot_fn_t = p_tp_t.sum(), p_fp_t.sum(), p_fn_t.sum()
                pt_iou_t = float(tot_tp_t / max(tot_tp_t + tot_fp_t + tot_fn_t, 1.0))
                pt_f1_t = float(2.0 * tot_tp_t / max(2.0 * tot_tp_t + tot_fp_t + tot_fn_t, 1.0))
                pt_auc = auc_score(scores, label)

                pt_iou_m_list.append(pt_iou_m)
                pt_f1_m_list.append(pt_f1_m)
                pt_iou_t_list.append(pt_iou_t)
                pt_f1_t_list.append(pt_f1_t)
                pt_auc_list.append(pt_auc)

                # 向量化 B=2000 患者级 Cluster Bootstrap（IoU, F1）
                b_tp_m = W_pat @ p_tp_m
                b_fp_m = W_pat @ p_fp_m
                b_fn_m = W_pat @ p_fn_m
                boot_iou_m_seeds[si] = b_tp_m / np.maximum(b_tp_m + b_fp_m + b_fn_m, 1.0)
                boot_f1_m_seeds[si] = 2.0 * b_tp_m / np.maximum(2.0 * b_tp_m + b_fp_m + b_fn_m, 1.0)

                b_tp_t = W_pat @ p_tp_t
                b_fp_t = W_pat @ p_fp_t
                b_fn_t = W_pat @ p_fn_t
                boot_iou_t_seeds[si] = b_tp_t / np.maximum(b_tp_t + b_fp_t + b_fn_t, 1.0)
                boot_f1_t_seeds[si] = 2.0 * b_tp_t / np.maximum(2.0 * b_tp_t + b_fp_t + b_fn_t, 1.0)

                # 精确加权患者级 Cluster Bootstrap（Image-level AUC）
                st = prepare_sorted_auc_struct(scores, label)
                order = st["order"]
                img_pat_sorted = img_pat_idx[order]
                y_sorted = st["labels_sorted"]
                ts, te = st["tie_starts"], st["tie_ends"]
                for b in range(N_BOOT):
                    w_sorted = W_pat[b, img_pat_sorted]
                    boot_auc_seeds[si, b] = weighted_auc_presorted(order, ts, te, y_sorted, w_sorted)

                def _ci_dict(pt: float, arr: np.ndarray) -> dict:
                    lo, hi = np.percentile(arr, [2.5, 97.5])
                    return {
                        "point": float(pt),
                        "ci95_low": float(lo),
                        "ci95_high": float(hi),
                        "boot_se": float(arr.std(ddof=1)),
                    }

                per_seed_info[f"s{seed}"] = {
                    "matched_pair_iou": _ci_dict(pt_iou_m, boot_iou_m_seeds[si]),
                    "matched_pair_f1": _ci_dict(pt_f1_m, boot_f1_m_seeds[si]),
                    "tampered_only_iou": _ci_dict(pt_iou_t, boot_iou_t_seeds[si]),
                    "tampered_only_f1": _ci_dict(pt_f1_t, boot_f1_t_seeds[si]),
                    "image_auc": _ci_dict(pt_auc, boot_auc_seeds[si]),
                }

            # 3-seed mean 在每次患者簇重采样下的分布
            mean_boot_iou_m = boot_iou_m_seeds.mean(axis=0)
            mean_boot_f1_m = boot_f1_m_seeds.mean(axis=0)
            mean_boot_iou_t = boot_iou_t_seeds.mean(axis=0)
            mean_boot_f1_t = boot_f1_t_seeds.mean(axis=0)
            mean_boot_auc = boot_auc_seeds.mean(axis=0)

            boot_traces[cfg] = {
                "matched_pair_iou": mean_boot_iou_m,
                "matched_pair_f1": mean_boot_f1_m,
                "tampered_only_iou": mean_boot_iou_t,
                "tampered_only_f1": mean_boot_f1_t,
                "image_auc": mean_boot_auc,
            }
            patient_vectors[cfg] = {
                "matched_pair_iou_3seed_mean": pat_iou_m_seeds.mean(axis=0),
                "matched_pair_f1_3seed_mean": pat_f1_m_seeds.mean(axis=0),
                "tampered_only_iou_3seed_mean": pat_iou_t_seeds.mean(axis=0),
                "tampered_only_f1_3seed_mean": pat_f1_t_seeds.mean(axis=0),
                "matched_pair_iou_seeds": pat_iou_m_seeds,
                "tampered_only_iou_seeds": pat_iou_t_seeds,
            }

            def _agg_ci(pts: list[float], boot_mean_arr: np.ndarray) -> dict:
                pts_a = np.asarray(pts, dtype=np.float64)
                lo, hi = np.percentile(boot_mean_arr, [2.5, 97.5])
                return {
                    "mean_3seed": float(pts_a.mean()),
                    "seed_sd_sample": float(pts_a.std(ddof=1)),
                    "seed_sd_pop": float(pts_a.std(ddof=0)),
                    "ci95_low": float(lo),
                    "ci95_high": float(hi),
                    "boot_se": float(boot_mean_arr.std(ddof=1)),
                    "seeds": [float(x) for x in pts_a],
                }

            op_block["configs"][cfg] = {
                "display_name": DISPLAY_NAMES[cfg],
                "matched_pair_iou": _agg_ci(pt_iou_m_list, mean_boot_iou_m),
                "matched_pair_f1": _agg_ci(pt_f1_m_list, mean_boot_f1_m),
                "tampered_only_iou": _agg_ci(pt_iou_t_list, mean_boot_iou_t),
                "tampered_only_f1": _agg_ci(pt_f1_t_list, mean_boot_f1_t),
                "image_auc": _agg_ci(pt_auc_list, mean_boot_auc),
                "per_seed": per_seed_info,
            }

        # 配对显著性检验：AAF vs 其他 5 个配置
        others = [c for c in CONFIGS_512 if c != "aaf"]
        for metric_key in ["matched_pair_iou", "tampered_only_iou", "matched_pair_f1"]:
            p_raw_list = []
            entries = {}
            for other in others:
                wres = paired_wilcoxon_stats(
                    patient_vectors["aaf"][f"{metric_key}_3seed_mean"],
                    patient_vectors[other][f"{metric_key}_3seed_mean"],
                )
                # 附单 seed Wilcoxon p 值作为稳健性验证
                if metric_key in ("matched_pair_iou", "tampered_only_iou"):
                    seed_ps = []
                    for si in range(len(SEEDS)):
                        s_res = paired_wilcoxon_stats(
                            patient_vectors["aaf"][f"{metric_key}_seeds"][si],
                            patient_vectors[other][f"{metric_key}_seeds"][si],
                        )
                        seed_ps.append(s_res["p_raw"])
                    wres["per_seed_p_raw"] = seed_ps

                # 配对 Cluster Bootstrap 差值 95% CI（整体池化指标 AAF - other）
                diff_boot = boot_traces["aaf"][metric_key] - boot_traces[other][metric_key]
                pt_diff = (
                    op_block["configs"]["aaf"][metric_key]["mean_3seed"]
                    - op_block["configs"][other][metric_key]["mean_3seed"]
                )
                d_lo, d_hi = np.percentile(diff_boot, [2.5, 97.5])
                p_boot_two = float(2.0 * min(np.mean(diff_boot <= 0.0), np.mean(diff_boot >= 0.0)))
                wres["pooled_diff_boot"] = {
                    "point_diff": float(pt_diff),
                    "ci95_low": float(d_lo),
                    "ci95_high": float(d_hi),
                    "boot_p_two_sided": min(1.0, p_boot_two),
                    "ci_excludes_zero": bool(d_lo > 0.0 or d_hi < 0.0),
                }
                entries[other] = wres
                p_raw_list.append(wres["p_raw"])

            p_holm_op = holm_bonferroni(p_raw_list)
            p_bonf_op = bonferroni(p_raw_list)
            for idx_o, other in enumerate(others):
                entries[other]["p_holm_within_op"] = float(p_holm_op[idx_o])
                entries[other]["p_bonf_within_op"] = float(p_bonf_op[idx_o])
                global_wilcoxon_refs.append((op, metric_key, other, entries[other]))

            op_block["paired_aaf_vs_others"][metric_key] = entries

        # 同时为 image_auc 增加配对 Cluster Bootstrap 差值 95% CI
        auc_diffs = {}
        for other in others:
            diff_boot = boot_traces["aaf"]["image_auc"] - boot_traces[other]["image_auc"]
            pt_diff = (
                op_block["configs"]["aaf"]["image_auc"]["mean_3seed"]
                - op_block["configs"][other]["image_auc"]["mean_3seed"]
            )
            d_lo, d_hi = np.percentile(diff_boot, [2.5, 97.5])
            p_boot_two = float(2.0 * min(np.mean(diff_boot <= 0.0), np.mean(diff_boot >= 0.0)))
            auc_diffs[other] = {
                "point_diff": float(pt_diff),
                "ci95_low": float(d_lo),
                "ci95_high": float(d_hi),
                "boot_p_two_sided": min(1.0, p_boot_two),
                "ci_excludes_zero": bool(d_lo > 0.0 or d_hi < 0.0),
            }
        op_block["paired_aaf_vs_others"]["image_auc_boot_diff"] = auc_diffs

        results_by_op[op] = op_block
        aaf_iou = op_block["configs"]["aaf"]["matched_pair_iou"]
        bin_iou = op_block["configs"]["binary_plain"]["matched_pair_iou"]
        mv_iou = op_block["configs"]["mvssnet"]["matched_pair_iou"]
        print(
            f"  [{op:<8}] ({time.time()-t_op:.1f}s) "
            f"AAF={aaf_iou['mean_3seed']:.4f} [{aaf_iou['ci95_low']:.4f},{aaf_iou['ci95_high']:.4f}] | "
            f"Bin={bin_iou['mean_3seed']:.4f} [{bin_iou['ci95_low']:.4f},{bin_iou['ci95_high']:.4f}] | "
            f"MVSS={mv_iou['mean_3seed']:.4f} [{mv_iou['ci95_low']:.4f},{mv_iou['ci95_high']:.4f}]"
        )

    # 按每个 metric_key 跨全部 8 个条件 × 5 个对比 = 40 组做全局 Holm / Bonferroni 校正
    for metric_key in ["matched_pair_iou", "tampered_only_iou", "matched_pair_f1"]:
        subset = [x for x in global_wilcoxon_refs if x[1] == metric_key]
        raws = [x[3]["p_raw"] for x in subset]
        holms = holm_bonferroni(raws)
        bonfs = bonferroni(raws)
        for idx_g, item in enumerate(subset):
            item[3]["p_holm_global_40"] = float(holms[idx_g])
            item[3]["p_bonf_global_40"] = float(bonfs[idx_g])

    payload = {
        "task": "Task 1: Patient-level 95% Cluster Bootstrap CI & Paired Wilcoxon Tests",
        "source_script": "task1_patient_bootstrap.py",
        "dataset_summary": {
            "split": "held-out test",
            "n_images": meta["n_images"],
            "n_tampered": meta["n_tampered"],
            "n_authentic": meta["n_authentic"],
            "n_patients": n_pat,
            "n_studies": meta["n_studies"],
            "n_seeds": len(SEEDS),
            "n_bootstrap": N_BOOT,
            "bootstrap_seed": BOOT_SEED,
            "weighted_auc_max_verification_error": float(max_auc_err),
        },
        "definitions": {
            "cluster_bootstrap": "Resampling n=913 independent patients with replacement (B=2000); all tampered+authentic radiographs of each drawn patient enter together.",
            "matched_pair_iou": "Pooled tp/(tp+fp+fn) over all 5,930 images (tampered + matched authentic), matching manuscript Table IX.",
            "tampered_only_iou": "Pooled tp/(tp+fp+fn) restricted to the 2,965 tampered images only.",
            "paired_wilcoxon": "Two-sided Wilcoxon signed-rank test on n=913 patient-level 3-seed-averaged metrics (AAF vs competitor), with Holm-Bonferroni & Bonferroni corrections within each operator (m=5) and globally across 8 operators (m=40).",
        },
        "operators": results_by_op,
    }
    out_path = write_json("patient_ci.json", payload)
    print(f"完成任务 1 ({time.time()-t0:.1f}s)，已写入 {out_path}")


if __name__ == "__main__":
    main()
