#!/usr/bin/env python3
"""任务 6 补充项：完整 Held-out Test Set（5,930 张图，46.07M 合法伪影像素）上的
Matched-Recall Artifact FPR 全景评估（直接从本地 sweep/*.npz 512-bin 细粒度直方图零近似计算）。

覆盖：
1. 全部 6 个 512px 配置 × 3 seeds × 8 个核心条件（none, scale80, blur7, jpeg50, noise20, noise50, pacs1, pacs2）
   在 Recall = 80%, 90%, 95% 下的 artifact_fpr, authentic_fpr, threshold, selectivity, artifact_fp_px。
2. 在 Clean (none), pacs2, noise50 下按 has_cast / has_metal 分层的 matched-recall artifact FPR。

输出：analysis_out/matched_recall_full_test.json
"""
from __future__ import annotations

import time
import numpy as np

from common_loader import (
    CONFIGS_512,
    CORE_OPS,
    DISPLAY_NAMES,
    SEEDS,
    load_sweep_hist,
    load_test_metadata,
    summarize_seeds,
    write_json,
)

RECALLS = (0.80, 0.90, 0.95)
CLS_AUTH, CLS_ART, CLS_TAM = 0, 1, 2


def matched_recall_from_hist(hist: np.ndarray, edges: np.ndarray, row_mask: np.ndarray | None = None) -> dict:
    """精确复现 analyze_sweep.py / postproc_eval2.py 口径：后缀和计数，无插值、零近似。"""
    sub = hist if row_mask is None else hist[row_mask]
    pooled = sub.sum(axis=0, dtype=np.int64)  # (3, 513)
    # bin b 存 (edges[b-1], edges[b]]，大于 edges[k] 的像素恰好是 bin k+1 .. 512 的后缀和
    above = np.cumsum(pooled[:, ::-1], axis=-1)[:, ::-1][:, 1:]  # (3, 512)
    n_tam = int(pooled[CLS_TAM].sum())
    n_art = int(pooled[CLS_ART].sum())
    n_auth = int(pooled[CLS_AUTH].sum())
    if n_tam == 0 or n_art == 0 or n_auth == 0:
        return {}
    rec = above[CLS_TAM] / float(n_tam)
    out = {
        "n_tampered_px": n_tam,
        "n_artifact_px": n_art,
        "n_authentic_px": n_auth,
        "by_recall": {},
    }
    for tgt in RECALLS:
        ok = np.nonzero(rec >= tgt)[0]
        rk = f"recall{int(round(tgt * 100))}"
        if not len(ok):
            continue
        k = int(ok[-1])
        art_hit = int(above[CLS_ART][k])
        auth_hit = int(above[CLS_AUTH][k])
        a_fpr = art_hit / float(n_art)
        u_fpr = auth_hit / float(n_auth)
        out["by_recall"][rk] = {
            "threshold": float(edges[k]),
            "achieved_recall": float(rec[k]),
            "artifact_fpr": float(a_fpr),
            "artifact_fp_px": art_hit,
            "authentic_fpr": float(u_fpr),
            "authentic_fp_px": auth_hit,
            "selectivity": float(a_fpr / u_fpr) if u_fpr > 0 else None,
        }
    return out


def summarize_mr_seeds(mr_list: list[dict]) -> dict:
    out = {
        "n_tampered_px": mr_list[0]["n_tampered_px"],
        "n_artifact_px": mr_list[0]["n_artifact_px"],
        "n_authentic_px": mr_list[0]["n_authentic_px"],
        "by_recall": {},
    }
    for tgt in RECALLS:
        rk = f"recall{int(round(tgt * 100))}"
        sub = [m["by_recall"][rk] for m in mr_list if rk in m["by_recall"]]
        if not sub:
            continue
        out["by_recall"][rk] = {
            field: summarize_seeds([None if x[field] is None else float(x[field]) for x in sub])
            for field in ("threshold", "achieved_recall", "artifact_fpr", "artifact_fp_px", "authentic_fpr", "authentic_fp_px", "selectivity")
        }
    return out


def main() -> None:
    t0 = time.time()
    meta = load_test_metadata()
    has_cast = meta["has_cast"] == 1
    has_metal = meta["has_metal"] == 1

    strata_masks = {
        "all": None,
        "cast": has_cast,
        "no_cast": ~has_cast,
        "metal": has_metal,
        "no_metal": ~has_metal,
    }

    out_ops = {}
    for op in CORE_OPS:
        op_block = {}
        do_strata = op in ("none", "pacs2", "noise50")
        for cfg in CONFIGS_512:
            mr_all_seeds = []
            mr_strata_seeds = {s: [] for s in strata_masks if s != "all"} if do_strata else {}
            for seed in SEEDS:
                hist, edges = load_sweep_hist(cfg, seed, op)
                mr_all_seeds.append(matched_recall_from_hist(hist, edges, None))
                if do_strata:
                    for sn, mask in strata_masks.items():
                        if sn == "all":
                            continue
                        mr_strata_seeds[sn].append(matched_recall_from_hist(hist, edges, mask))
            entry = {
                "display_name": DISPLAY_NAMES[cfg],
                "full_test": summarize_mr_seeds(mr_all_seeds),
            }
            if do_strata:
                entry["strata"] = {sn: summarize_mr_seeds(lst) for sn, lst in mr_strata_seeds.items()}
            op_block[cfg] = entry
        out_ops[op] = op_block

    print("=== 完整 Held-out Test (5,930 图, 46,066,559 artifact px) Matched-Recall Artifact FPR ===")
    for op in ("none", "scale80", "blur7", "pacs1", "pacs2", "noise50"):
        print(f"\n--- {op} ---")
        for cfg in CONFIGS_512:
            br = out_ops[op][cfg]["full_test"]["by_recall"]
            parts = []
            for rk in ("recall80", "recall90", "recall95"):
                if rk in br:
                    b = br[rk]
                    parts.append(f"{rk}: {b['artifact_fpr']['mean']:.2e} ({b['artifact_fp_px']['mean']:.0f} px, thr={b['threshold']['mean']:.5f})")
            print(f"  {cfg:<13} " + " | ".join(parts))

    payload = {
        "task": "Task 6b: Full Held-out Test Set Matched-Recall Artifact FPR (from local 512-bin histograms)",
        "source_script": "task6b_matched_recall_full_test.py",
        "data_availability_note": (
            "All 6 existing 512px models (3 seeds each, 18 operators) ALREADY have complete per-image 3-class "
            "512-bin log-tail probability histograms over all 5,930 held-out test images (46,066,559 artifact pixels, "
            "33,611,441 tampered pixels, 3,399,884,520 authentic pixels) stored in eval_assets/sweep/*.npz. "
            "Therefore, full-test matched-recall artifact FPR for all existing 512px models is computed EXACTLY locally "
            "without re-running GPU inference; Colab 01 only needs to dump the same score_edges() 512-bin histogram "
            "for NEW models (e.g., NG-AAF/AAF-v2, TruFor, long-trained baselines) for direct apples-to-apples comparison."
        ),
        "operators": out_ops,
    }
    out_path = write_json("matched_recall_full_test.json", payload)
    print(f"\n完成全测试集 Matched-Recall 分析 ({time.time()-t0:.1f}s)，已写入 {out_path}")


if __name__ == "__main__":
    main()
