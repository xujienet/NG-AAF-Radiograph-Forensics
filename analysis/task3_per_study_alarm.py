#!/usr/bin/env python3
"""任务 3：图像级 / 检查级（Per-Study）/ 患者级误报率与医院归档复核工作量分析。

覆盖全部 6 个 512px 配置 × 3 seeds，在 Clean (none), scale80, blur7, pacs1, pacs2, noise50 下：
1. 检验多种图像级分数聚合方式：默认 q9995 (rec["score"])，以及从 512-bin 直方图精确重建的
   q9990, q9950, area_p50 (pred_px), area_frac_p50, area_p90。
2. 计算多粒度（Image-level n=2,965 vs 2,965；Per-Study matched n=1,549 vs 1,549；
   Per-Study single-tampered-view n=2,965 vs 1,549；Per-Patient n=913 vs 913）在固定
   TPR = 90%, 95%, 99% 时的 FPR（同时报告精确离散工作点与 tie-interpolated ROC 点）。
3. 换算真实临床篡改先验率 0.1%, 1%, 5% 下的每日每千例假警报数（FP/1000）、总复核工作量与 PPV。
4. 附带报告固定 p=0.5 下按像素面积门限（>=1, >=100, >=500, >=1000 px）的自然检出率与病例误报率。

输出：analysis_out/per_study_alarm.json
"""
from __future__ import annotations

import time
import numpy as np

from common_loader import (
    CONFIGS_512,
    DISPLAY_NAMES,
    SEEDS,
    auc_score,
    load_sweep_hist,
    load_sweep_rec,
    load_test_metadata,
    summarize_seeds,
    write_json,
)

ALARM_OPS = ["none", "scale80", "blur7", "pacs1", "pacs2", "noise50"]
TARGET_TPRS = [0.90, 0.95, 0.99]
PREVALENCES = [0.001, 0.01, 0.05]
AREA_THRESHOLDS = [1, 100, 500, 1000]


def hist_quantile(hist_3cls: np.ndarray, edges: np.ndarray, q: float) -> np.ndarray:
    """从 (N, 3, 513) 逐图直方图精确恢复每张图的 q 分位数概率值。

    torch.bucketize(flat, edges) 规则（默认 right=False）：
      bin 0: x <= edges[0] (=0.0)
      bin b (1..511): edges[b-1] < x <= edges[b]
      bin 512: x > edges[511] (=1.0)
    因此 bin b 的上界代表值为 edges[min(b, len(edges)-1)]。
    """
    h = hist_3cls.sum(axis=1, dtype=np.int64)  # (N, 513)
    cdf = np.cumsum(h, axis=1)
    tot = cdf[:, -1]
    # 第 k 个像素（1-indexed）满足 cdf >= q * tot
    targets = np.ceil(q * tot).astype(np.int64)
    targets = np.clip(targets, 1, tot)
    # 向量化查找首个 cdf >= target 的 bin
    mask = cdf >= targets[:, None]
    bin_idx = np.argmax(mask, axis=1)
    # bin 0 对应 0.0，bin b (1..511) 对应区间 (edges[b-1], edges[b]] 取中点或上界；对高尾 bin (0.999+) 区间极窄
    # 取 bin 上界 edges[min(b, 511)] 与 torch.quantile 在尾部的差异极小
    e_hi = np.append(edges, 1.0)
    return e_hi[bin_idx].astype(np.float64)


def hist_count_above(hist_3cls: np.ndarray, edges: np.ndarray, thr: float) -> np.ndarray:
    """统计每张图概率 > thr 的像素数（取最接近 thr 的边作为切分点）。"""
    h = hist_3cls.sum(axis=1, dtype=np.int64)  # (N, 513)
    k = int(np.argmin(np.abs(edges - thr)))
    # bins > k 对应严格大于 edges[k]
    return h[:, k + 1 :].sum(axis=1).astype(np.float64)


def operating_point_at_tpr(pos_scores: np.ndarray, neg_scores: np.ndarray, target_tpr: float) -> dict:
    """计算在检出率 >= target_tpr 时的精确阈值与假警报率（含 tie-aware 处理）。

    返回：
      - threshold: 使 (pos >= thr).mean() >= target_tpr 的最高阈值
      - achieved_tpr: 离散规则 pos >= thr 实际达到的 TPR
      - fpr_discrete: 离散规则 neg >= thr 实际产生的 FPR（保守/无随机化）
      - fpr_roc_interp: 若正样本在阈值处有并列（ties），按标准 ROC 线性插值到精确 target_tpr 时的 FPR
      - pos_tied_at_thr / neg_tied_at_thr: 在阈值处恰好相等的样本数（检验饱和并列）
    """
    pos = np.sort(np.asarray(pos_scores, dtype=np.float64))
    neg = np.asarray(neg_scores, dtype=np.float64)
    n_pos = len(pos)
    n_neg = len(neg)

    # 我们需要至少 ceil(target_tpr * n_pos) 个正样本 >= thr
    need_pos = int(np.ceil(target_tpr * n_pos - 1e-12))
    need_pos = min(max(need_pos, 1), n_pos)
    # 升序数组 pos 中，从倒数第 need_pos 个元素开始均 >= thr
    thr = float(pos[n_pos - need_pos])

    pos_gt = int(np.sum(pos > thr))
    pos_eq = int(np.sum(pos == thr))
    neg_gt = int(np.sum(neg > thr))
    neg_eq = int(np.sum(neg == thr))

    achieved_tpr = (pos_gt + pos_eq) / n_pos
    fpr_discrete = (neg_gt + neg_eq) / n_neg

    # 标准 ROC 线性插值（当在 thr 处有 tie 时，随机取 fraction 达到精确 target_tpr）
    if pos_eq > 0:
        frac = (target_tpr * n_pos - pos_gt) / pos_eq
        frac = float(np.clip(frac, 0.0, 1.0))
        fpr_interp = (neg_gt + frac * neg_eq) / n_neg
    else:
        fpr_interp = fpr_discrete

    return {
        "threshold": thr,
        "achieved_tpr": float(achieved_tpr),
        "fpr_discrete": float(fpr_discrete),
        "fpr_roc_interp": float(fpr_interp),
        "pos_tied_at_thr": pos_eq,
        "neg_tied_at_thr": neg_eq,
    }


def clinical_workload(tpr: float, fpr: float, prevalence: float) -> dict:
    """换算每 1,000 例归档检查/图像的预期真警报、假警报、总复核工作量与 PPV。"""
    tp_1000 = 1000.0 * prevalence * tpr
    fp_1000 = 1000.0 * (1.0 - prevalence) * fpr
    tot_1000 = tp_1000 + fp_1000
    ppv = tp_1000 / tot_1000 if tot_1000 > 0 else 0.0
    fp_per_tp = fp_1000 / tp_1000 if tp_1000 > 0 else float("inf")
    return {
        "prevalence": prevalence,
        "tp_per_1000": float(tp_1000),
        "fp_per_1000": float(fp_1000),
        "total_reviews_per_1000": float(tot_1000),
        "ppv": float(ppv),
        "fp_per_tp": float(fp_per_tp),
    }


def evaluate_score_pair(pos_scores: np.ndarray, neg_scores: np.ndarray) -> dict:
    """对一组正负分数计算 AUC 及 TPR=90%/95%/99% 下的操作点与临床工作量。"""
    scores_all = np.concatenate([pos_scores, neg_scores])
    labels_all = np.concatenate([np.ones(len(pos_scores), dtype=np.int64), np.zeros(len(neg_scores), dtype=np.int64)])
    res = {
        "n_pos": int(len(pos_scores)),
        "n_neg": int(len(neg_scores)),
        "auc": auc_score(scores_all, labels_all),
        "by_tpr": {},
    }
    for tgt in TARGET_TPRS:
        key = f"tpr{int(round(tgt * 100))}"
        op_pt = operating_point_at_tpr(pos_scores, neg_scores, tgt)
        wl_disc = {}
        wl_interp = {}
        for prev in PREVALENCES:
            pkey = f"prev_{prev*100:.1f}pct".replace(".0pct", "pct")
            wl_disc[pkey] = clinical_workload(op_pt["achieved_tpr"], op_pt["fpr_discrete"], prev)
            wl_interp[pkey] = clinical_workload(tgt, op_pt["fpr_roc_interp"], prev)
        op_pt["workload_discrete"] = wl_disc
        op_pt["workload_roc_interp"] = wl_interp
        res["by_tpr"][key] = op_pt
    return res


def aggregate_by_group(scores: np.ndarray, mask: np.ndarray, grp_idx: np.ndarray, n_grp: int) -> np.ndarray:
    """按组取最大值（临床检查/患者内只要有一张可疑即触发警报）。"""
    out = np.full(n_grp, -np.inf, dtype=np.float64)
    np.maximum.at(out, grp_idx[mask], scores[mask])
    assert np.all(np.isfinite(out))
    return out


def single_tampered_view_study_scores(
    scores: np.ndarray,
    tam_mask: np.ndarray,
    auth_mask: np.ndarray,
    study_idx: np.ndarray,
    pair_key_idx: np.ndarray,
    n_studies: int,
) -> tuple[np.ndarray, np.ndarray]:
    """构建临床更严苛的单视图篡改检查（Single-Tampered-View Study）分数：
    - 负例（1,549 个完全未篡改检查）：每个检查取其全部未篡改体位片的最大值。
    - 正例（2,965 个单视图被篡改的检查实例）：把第 i 张被篡改片放回它所属检查中，
      与同检查内其余未篡改体位片取最大值，即 max(score_tam_i, max_{j in study(i), j != i} score_auth_j)。
    """
    # 先整理每个 study 下的所有 authentic (pair_key_idx, score)
    study_auth_items: list[list[tuple[int, float]]] = [[] for _ in range(n_studies)]
    auth_indices = np.nonzero(auth_mask)[0]
    for idx in auth_indices:
        study_auth_items[int(study_idx[idx])].append((int(pair_key_idx[idx]), float(scores[idx])))

    neg_study_scores = np.array(
        [max(sc for _, sc in items) for items in study_auth_items], dtype=np.float64
    )

    tam_indices = np.nonzero(tam_mask)[0]
    pos_single_view = np.empty(len(tam_indices), dtype=np.float64)
    for k, idx in enumerate(tam_indices):
        st = int(study_idx[idx])
        pk = int(pair_key_idx[idx])
        sc = float(scores[idx])
        # 与同检查其他未篡改体位片取最大
        other_auth = [asc for apk, asc in study_auth_items[st] if apk != pk]
        if other_auth:
            sc = max(sc, max(other_auth))
        pos_single_view[k] = sc

    return pos_single_view, neg_study_scores


def summarize_eval_list(eval_list: list[dict]) -> dict:
    """将 3-seed 的 evaluate_score_pair 结果聚合成 mean ± sd + 原始种子。"""
    out = {
        "n_pos": eval_list[0]["n_pos"],
        "n_neg": eval_list[0]["n_neg"],
        "auc": summarize_seeds([e["auc"] for e in eval_list]),
        "by_tpr": {},
    }
    for tgt in TARGET_TPRS:
        key = f"tpr{int(round(tgt * 100))}"
        sub = [e["by_tpr"][key] for e in eval_list]
        tblock = {
            "threshold": summarize_seeds([x["threshold"] for x in sub]),
            "achieved_tpr": summarize_seeds([x["achieved_tpr"] for x in sub]),
            "fpr_discrete": summarize_seeds([x["fpr_discrete"] for x in sub]),
            "fpr_roc_interp": summarize_seeds([x["fpr_roc_interp"] for x in sub]),
            "pos_tied_at_thr_mean": float(np.mean([x["pos_tied_at_thr"] for x in sub])),
            "neg_tied_at_thr_mean": float(np.mean([x["neg_tied_at_thr"] for x in sub])),
            "workload_discrete": {},
            "workload_roc_interp": {},
        }
        for prev in PREVALENCES:
            pkey = f"prev_{prev*100:.1f}pct".replace(".0pct", "pct")
            for mode in ("workload_discrete", "workload_roc_interp"):
                wsub = [x[mode][pkey] for x in sub]
                tblock[mode][pkey] = {
                    "prevalence": prev,
                    "tp_per_1000": summarize_seeds([w["tp_per_1000"] for w in wsub]),
                    "fp_per_1000": summarize_seeds([w["fp_per_1000"] for w in wsub]),
                    "total_reviews_per_1000": summarize_seeds([w["total_reviews_per_1000"] for w in wsub]),
                    "ppv": summarize_seeds([w["ppv"] for w in wsub]),
                }
        out["by_tpr"][key] = tblock
    return out


def main() -> None:
    t0 = time.time()
    meta = load_test_metadata()
    label = meta["label"]
    tam_mask = label == 1
    auth_mask = label == 0

    # 构建 study_idx (0..1548), patient_idx (0..912), pair_key_idx (0..2964)
    uniq_studies = meta["unique_studies"]
    study_to_idx = {str(s): i for i, s in enumerate(uniq_studies)}
    study_idx = np.array([study_to_idx[str(s)] for s in meta["study_key"]], dtype=np.int64)
    n_studies = len(uniq_studies)

    uniq_pats = meta["unique_patients"]
    pat_to_idx = {int(p): i for i, p in enumerate(uniq_pats)}
    pat_idx = np.array([pat_to_idx[int(p)] for p in meta["patient_id"]], dtype=np.int64)
    n_pats = len(uniq_pats)

    pair_keys = [(str(sh), int(rw)) for sh, rw in zip(meta["shards"], meta["rows"])]
    uniq_pairs = sorted(set(pair_keys))
    pair_to_idx = {k: i for i, k in enumerate(uniq_pairs)}
    pair_key_idx = np.array([pair_to_idx[k] for k in pair_keys], dtype=np.int64)

    # 统计每个 study 包含的视图数分布
    views_per_study = np.bincount(study_idx[tam_mask], minlength=n_studies)
    studies_per_patient = np.array([
        len(set(study_idx[tam_mask & (pat_idx == p)].tolist())) for p in range(n_pats)
    ])
    print(
        f"临床层级结构: {int(tam_mask.sum())} 张图 -> {n_studies} 项检查 "
        f"(每检查视图数: mean={views_per_study.mean():.2f}, median={np.median(views_per_study):.1f}, max={views_per_study.max()}) "
        f"-> {n_pats} 名患者 (每患者检查数: mean={studies_per_patient.mean():.2f}, max={studies_per_patient.max()})"
    )

    # 校验 hist_quantile 重建 q9995 与 rec["score"] 的一致性
    rec0, ci0 = load_sweep_rec("aaf", 0, "none")
    hist0, edges0 = load_sweep_hist("aaf", 0, "none")
    q9995_recon = hist_quantile(hist0, edges0, 0.9995)
    q9995_exact = rec0[:, ci0["score"]]
    corr = float(np.corrcoef(q9995_recon, q9995_exact)[0, 1])
    mae = float(np.mean(np.abs(q9995_recon - q9995_exact)))
    auc_exact = auc_score(q9995_exact, label)
    auc_recon = auc_score(q9995_recon, label)
    print(
        f"[直方图重建验证] q9995 Pearson r={corr:.6f}, MAE={mae:.3e}, "
        f"AUC exact={auc_exact:.6f} vs recon={auc_recon:.6f}"
    )

    out_ops = {}
    for op in ALARM_OPS:
        t_op = time.time()
        op_block = {}
        for cfg in CONFIGS_512:
            # 1) 默认分数 q9995 在全部 4 个临床粒度下的详细评估
            gran_lists = {
                "image_level": [],
                "study_level_matched": [],
                "study_level_single_tampered_view": [],
                "patient_level": [],
            }
            # 2) 多种分数聚合方式在 image_level 与 study_level_matched 下的对比
            alt_score_names = ["q9995_exact", "q9990_hist", "q9950_hist", "area_p50_px", "area_frac_p50", "area_p90_px"]
            alt_img_lists = {name: [] for name in alt_score_names}
            alt_study_lists = {name: [] for name in alt_score_names}

            # 3) 固定 p=0.5 像素阈值下的自然面积门限工作点（>=1, >=100, >=500, >=1000 px）
            area_gate_seeds = {str(th): [] for th in AREA_THRESHOLDS}

            for seed in SEEDS:
                rec, ci = load_sweep_rec(cfg, seed, op)
                hist, edges = load_sweep_hist(cfg, seed, op)

                sc_q9995 = rec[:, ci["score"]]
                pred_px = rec[:, ci["pred_px"]]
                img_area = rec[:, ci["h"]] * rec[:, ci["w"]]
                score_map = {
                    "q9995_exact": sc_q9995,
                    "q9990_hist": hist_quantile(hist, edges, 0.9990),
                    "q9950_hist": hist_quantile(hist, edges, 0.9950),
                    "area_p50_px": pred_px,
                    "area_frac_p50": pred_px / np.maximum(img_area, 1.0),
                    "area_p90_px": hist_count_above(hist, edges, 0.90),
                }

                # 默认 q9995 四粒度
                gran_lists["image_level"].append(
                    evaluate_score_pair(sc_q9995[tam_mask], sc_q9995[auth_mask])
                )
                pos_st = aggregate_by_group(sc_q9995, tam_mask, study_idx, n_studies)
                neg_st = aggregate_by_group(sc_q9995, auth_mask, study_idx, n_studies)
                gran_lists["study_level_matched"].append(evaluate_score_pair(pos_st, neg_st))

                pos_sv, neg_sv = single_tampered_view_study_scores(
                    sc_q9995, tam_mask, auth_mask, study_idx, pair_key_idx, n_studies
                )
                gran_lists["study_level_single_tampered_view"].append(evaluate_score_pair(pos_sv, neg_sv))

                pos_pt = aggregate_by_group(sc_q9995, tam_mask, pat_idx, n_pats)
                neg_pt = aggregate_by_group(sc_q9995, auth_mask, pat_idx, n_pats)
                gran_lists["patient_level"].append(evaluate_score_pair(pos_pt, neg_pt))

                # 多聚合分数对比（Image & Study）
                for sname, sc_vec in score_map.items():
                    alt_img_lists[sname].append(
                        evaluate_score_pair(sc_vec[tam_mask], sc_vec[auth_mask])
                    )
                    pst = aggregate_by_group(sc_vec, tam_mask, study_idx, n_studies)
                    nst = aggregate_by_group(sc_vec, auth_mask, study_idx, n_studies)
                    alt_study_lists[sname].append(evaluate_score_pair(pst, nst))

                # 固定 p=0.5 面积门限自然误报率（Image / Study / Patient）
                pos_st_area = aggregate_by_group(pred_px, tam_mask, study_idx, n_studies)
                neg_st_area = aggregate_by_group(pred_px, auth_mask, study_idx, n_studies)
                pos_pt_area = aggregate_by_group(pred_px, tam_mask, pat_idx, n_pats)
                neg_pt_area = aggregate_by_group(pred_px, auth_mask, pat_idx, n_pats)
                for th in AREA_THRESHOLDS:
                    img_tpr = float((pred_px[tam_mask] >= th).mean())
                    img_fpr = float((pred_px[auth_mask] >= th).mean())
                    st_tpr = float((pos_st_area >= th).mean())
                    st_fpr = float((neg_st_area >= th).mean())
                    pt_tpr = float((pos_pt_area >= th).mean())
                    pt_fpr = float((neg_pt_area >= th).mean())
                    area_gate_seeds[str(th)].append({
                        "image_tpr": img_tpr, "image_fpr": img_fpr,
                        "study_tpr": st_tpr, "study_fpr": st_fpr,
                        "patient_tpr": pt_tpr, "patient_fpr": pt_fpr,
                        "study_fp_per_1000_at_1pct": 1000.0 * 0.99 * st_fpr,
                        "study_ppv_at_1pct": (0.01 * st_tpr) / max(0.01 * st_tpr + 0.99 * st_fpr, 1e-12),
                    })

            area_gate_summary = {}
            for th in AREA_THRESHOLDS:
                rows = area_gate_seeds[str(th)]
                area_gate_summary[f"ge_{th}px"] = {
                    k: summarize_seeds([r[k] for r in rows]) for k in rows[0].keys()
                }

            op_block[cfg] = {
                "display_name": DISPLAY_NAMES[cfg],
                "q9995_granularities": {g: summarize_eval_list(lst) for g, lst in gran_lists.items()},
                "score_aggregation_comparison": {
                    "image_level": {sn: summarize_eval_list(lst) for sn, lst in alt_img_lists.items()},
                    "study_level_matched": {sn: summarize_eval_list(lst) for sn, lst in alt_study_lists.items()},
                },
                "fixed_p50_area_gates": area_gate_summary,
            }
        out_ops[op] = op_block
        print(f"=== {op} ({time.time()-t_op:.1f}s) [Study-level matched, q9995, TPR=95% & 99%] ===")
        for cfg in CONFIGS_512:
            st = op_block[cfg]["q9995_granularities"]["study_level_matched"]
            t95 = st["by_tpr"]["tpr95"]
            t99 = st["by_tpr"]["tpr99"]
            print(
                f"  {cfg:<13} AUC={st['auc']['mean']:.4f} | "
                f"TPR95: FPR={t95['fpr_discrete']['mean']:.4f} (FP/1k@1%={t95['workload_discrete']['prev_1pct']['fp_per_1000']['mean']:.2f}, PPV@1%={t95['workload_discrete']['prev_1pct']['ppv']['mean']:.4f}) | "
                f"TPR99: FPR={t99['fpr_discrete']['mean']:.4f} (FP/1k@1%={t99['workload_discrete']['prev_1pct']['fp_per_1000']['mean']:.2f}, PPV@1%={t99['workload_discrete']['prev_1pct']['ppv']['mean']:.4f})"
            )

    payload = {
        "task": "Task 3: Image-level / Per-Study / Per-Patient False Alarm & Clinical Archive Workload Analysis",
        "source_script": "task3_per_study_alarm.py",
        "clinical_hierarchy": {
            "n_images_per_class": int(tam_mask.sum()),
            "n_studies_per_class": int(n_studies),
            "n_patients_per_class": int(n_pats),
            "views_per_study_mean": float(views_per_study.mean()),
            "views_per_study_median": float(np.median(views_per_study)),
            "views_per_study_max": int(views_per_study.max()),
            "studies_per_patient_mean": float(studies_per_patient.mean()),
        },
        "hist_reconstruction_check": {
            "q9995_pearson_r": corr,
            "q9995_mae": mae,
            "q9995_auc_exact_aaf_s0": auc_exact,
            "q9995_auc_recon_aaf_s0": auc_recon,
        },
        "definitions": {
            "image_level": "2,965 tampered vs 2,965 matched authentic radiographs.",
            "study_level_matched": "1,549 independent studies (patient_id, study_number); study score = max image score over all views in the study.",
            "study_level_single_tampered_view": "Conservative clinical scenario: each of 2,965 tampered images embedded among the remaining untampered views of its own study vs 1,549 completely untampered studies.",
            "patient_level": "913 independent patients; patient score = max image score across all studies/views of that patient.",
            "fpr_discrete": "Strict non-randomized operating point (score >= threshold) achieving >= target TPR.",
            "fpr_roc_interp": "Tie-interpolated ROC operating point at exact target TPR (resolves saturation ties at score=1.0).",
            "workload_formula": "TP/1000 = 1000*pi*TPR; FP/1000 = 1000*(1-pi)*FPR; PPV = TP/(TP+FP).",
        },
        "operators": out_ops,
    }
    out_path = write_json("per_study_alarm.json", payload)
    print(f"\n完成任务 3 ({time.time()-t0:.1f}s)，已写入 {out_path}")


if __name__ == "__main__":
    main()
