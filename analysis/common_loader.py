#!/usr/bin/env python3
"""公共数据加载与口径校验模块（只读评估资产目录）。

确保全部 6 项本地分析脚本共享同一套严格对齐的元数据、sweep 读入接口与核心指标定义。
"""
from __future__ import annotations

import glob
import json
import os
from typing import Any

import numpy as np
import pyarrow.parquet as pq

_DEFAULT_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROJECT_ROOT = os.environ.get("XRAY_PROJECT_ROOT", _DEFAULT_PROJECT_ROOT)
BACKUP_DIR = os.environ.get("XRAY_EVAL_DIR", os.environ.get("XRAY_BACKUP_DIR", os.path.join(PROJECT_ROOT, "eval_assets")))
SWEEP_DIR = os.path.join(BACKUP_DIR, "sweep")
RUNS_DIR = os.path.join(BACKUP_DIR, "runs")
TAMPER_TEST_DIR = os.path.join(BACKUP_DIR, "tamper_test")
CLEARWRIST_DATA_DIR = os.path.join(BACKUP_DIR, "data", "clearwrist", "data")
OUTPUT_DIR = os.environ.get("XRAY_ANALYSIS_OUT", os.path.dirname(os.path.abspath(__file__)))

CONFIGS_512 = ["aaf", "binary_plain", "no_artifact", "no_residual", "mvssnet", "imlvit"]
DISPLAY_NAMES = {
    "aaf": "AAF (ours)",
    "binary_plain": "Plain Binary",
    "no_artifact": "w/o Artifact Class",
    "no_residual": "w/o Residual Stream",
    "mvssnet": "MVSS-Net",
    "imlvit": "IML-ViT",
    "psccnet": "PSCC-Net (256px)",
    "aaf_256": "AAF (256px)",
}
SEEDS = [0, 1, 2]
ALL_OPS = [
    "none", "jpeg85", "jpeg50", "jpeg30",
    "scale80", "scale50",
    "blur7", "blur15", "blur20",
    "bits8", "gamma12", "gamma20",
    "noise20", "noise50",
    "sharp10", "sharp30",
    "pacs1", "pacs2",
]
CORE_OPS = ["none", "scale80", "blur7", "jpeg50", "noise20", "noise50", "pacs1", "pacs2"]

# 缓存，避免重复解析 parquet 与 npz 索引
_CACHE_META: dict[str, Any] | None = None
_CACHE_SWEEP_FILES: dict[tuple[str, int, str], str] | None = None
_CACHE_NPZ: dict[str, Any] = {}


def rankdata_average(a: np.ndarray) -> np.ndarray:
    """1-based ranks，同分取平均秩（与 eval_assets/evaluate.py 严格一致）。"""
    order = a.argsort(kind="mergesort")
    ranks = np.empty(len(a), dtype=np.float64)
    sorted_a = a[order]
    n = len(a)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def auc_score(scores: np.ndarray, labels: np.ndarray) -> float:
    """与 evaluate.py 完全一致的 Mann-Whitney U ROC-AUC（平均秩处理 ties）。"""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    pos = s[y == 1]
    neg = s[y == 0]
    if pos.size < 2 or neg.size < 2:
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = rankdata_average(allv)
    r = ranks[: len(pos)].sum()
    return float((r - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def weighted_auc_presorted(
    order: np.ndarray,
    tie_starts: np.ndarray,
    tie_ends: np.ndarray,
    labels_sorted: np.ndarray,
    weights_sorted: np.ndarray,
) -> float:
    """在已按分数升序排好序的数据上，按样本非负权重精确计算带 tie 平均秩的 Mann-Whitney AUC。

    当样本权重为整数重复次数（如 cluster bootstrap）时，结果与展开样本后调用 auc_score 数学上完全一致。
    """
    w = weights_sorted.astype(np.float64)
    w_pos = w * (labels_sorted == 1)
    w_neg = w * (labels_sorted == 0)
    tot_pos = float(w_pos.sum())
    tot_neg = float(w_neg.sum())
    if tot_pos <= 0.0 or tot_neg <= 0.0:
        return float("nan")

    # 前缀和：严格小于当前分数段的负样本总权重，以及当前同分段内正/负样本总权重
    cs_pos = np.concatenate(([0.0], np.cumsum(w_pos)))
    cs_neg = np.concatenate(([0.0], np.cumsum(w_neg)))

    grp_pos = cs_pos[tie_ends] - cs_pos[tie_starts]
    grp_neg = cs_neg[tie_ends] - cs_neg[tie_starts]
    neg_strictly_below = cs_neg[tie_starts]

    # 对每个同分段，正样本战胜所有严格更小的负样本，与同分负样本各得 0.5
    concordant = float(np.sum(grp_pos * (neg_strictly_below + 0.5 * grp_neg)))
    return concordant / (tot_pos * tot_neg)


def prepare_sorted_auc_struct(scores: np.ndarray, labels: np.ndarray) -> dict[str, np.ndarray]:
    """预计算排序索引与同分区间，加速大批量加权 bootstrap AUC 计算。"""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    # 找出相邻元素值变化的位置作为 tie group 边界
    change = np.nonzero(np.diff(s_sorted) != 0)[0] + 1
    tie_starts = np.concatenate(([0], change))
    tie_ends = np.concatenate((change, [len(s_sorted)]))
    return {
        "order": order,
        "labels_sorted": y_sorted,
        "tie_starts": tie_starts,
        "tie_ends": tie_ends,
    }


def _build_sweep_index() -> dict[tuple[str, int, str], str]:
    global _CACHE_SWEEP_FILES
    if _CACHE_SWEEP_FILES is not None:
        return _CACHE_SWEEP_FILES
    mapping: dict[tuple[str, int, str], str] = {}
    for fn in sorted(glob.glob(os.path.join(SWEEP_DIR, "test512_*.npz"))):
        base = os.path.basename(fn)
        # 文件名格式: test512_<cfg>_s<seed>[_<part>].npz
        z = np.load(fn, allow_pickle=True)
        cfg = str(z["config"])
        # 从文件名提取 seed
        stem = base[len("test512_") : -len(".npz")]
        rest = stem[len(cfg) + 1 :]  # e.g. s0, s0_p, s0_a
        seed = int(rest.split("_")[0][1:])
        ops = [str(o) for o in z["ops"]]
        for op in ops:
            mapping[(cfg, seed, op)] = fn
    _CACHE_SWEEP_FILES = mapping
    return mapping


def _get_npz(path: str):
    if path not in _CACHE_NPZ:
        _CACHE_NPZ[path] = np.load(path, allow_pickle=True)
    return _CACHE_NPZ[path]


def load_test_metadata() -> dict[str, Any]:
    """加载并交叉校验全部 5,930 条 held-out test set 的临床、伪影与篡改元数据。"""
    global _CACHE_META
    if _CACHE_META is not None:
        return _CACHE_META

    ref_npz = _get_npz(os.path.join(SWEEP_DIR, "test512_aaf_s0.npz"))
    shards = np.array([str(x) for x in ref_npz["shard"]])
    rows = ref_npz["row"].astype(np.int64)
    kinds = np.array([str(x) for x in ref_npz["kind"]])
    cols = [str(c) for c in ref_npz["rec_cols"]]
    ci = {c: i for i, c in enumerate(cols)}
    rec0 = ref_npz["rec_none"]

    # 1. 读取 provenance.json
    with open(os.path.join(TAMPER_TEST_DIR, "provenance.json")) as fh:
        prov_list = json.load(fh)
    prov_map: dict[tuple[str, int], dict[str, Any]] = {}
    for r in prov_list:
        sh = r["out_name"].split("_")[1]
        prov_map[(sh, int(r["src_index"]))] = r

    # 2. 读取 clearwrist test parquet 元数据
    pq_files = sorted(glob.glob(os.path.join(CLEARWRIST_DATA_DIR, "test-*.parquet")))
    pq_cols = [
        "patient_id", "study_number", "exam_timehash",
        "has_cast", "has_metal", "has_confound",
        "laterality", "projection", "device_manufacturer",
        "pixel_spacing_mm", "bboxes",
    ]
    pq_meta: dict[tuple[str, int], dict[str, Any]] = {}
    for p in pq_files:
        sh = os.path.basename(p).replace(".parquet", "")
        tbl = pq.read_table(p, columns=pq_cols)
        d = tbl.to_pydict()
        n = len(d["patient_id"])
        for idx in range(n):
            bxs = d["bboxes"][idx] or []
            cats = {b["category"] for b in bxs}
            pq_meta[(sh, idx)] = {
                "patient_id": int(d["patient_id"][idx]),
                "study_number": int(d["study_number"][idx]),
                "exam_timehash": int(d["exam_timehash"][idx]) if d["exam_timehash"][idx] is not None else -1,
                "has_cast": int(d["has_cast"][idx]) if d["has_cast"][idx] is not None else -1,
                "has_metal": int(d["has_metal"][idx]) if d["has_metal"][idx] is not None else -1,
                "has_confound": int(d["has_confound"][idx]) if d["has_confound"][idx] is not None else -1,
                "has_text_box": int("text" in cats),
                "has_metal_box": int("metal" in cats),
                "n_text_boxes": sum(1 for b in bxs if b.get("category") == "text"),
                "n_metal_boxes": sum(1 for b in bxs if b.get("category") == "metal"),
                "laterality": str(d["laterality"][idx]),
                "projection": int(d["projection"][idx]) if d["projection"][idx] is not None else -1,
                "device_manufacturer": str(d["device_manufacturer"][idx]),
            }

    n = len(shards)
    patient_id = np.empty(n, dtype=np.int64)
    study_number = np.empty(n, dtype=np.int64)
    study_key = np.empty(n, dtype=object)
    has_cast = np.empty(n, dtype=np.int64)
    has_metal = np.empty(n, dtype=np.int64)
    has_text_box = np.empty(n, dtype=np.int64)
    has_metal_box = np.empty(n, dtype=np.int64)
    has_confound = np.empty(n, dtype=np.int64)
    pair_method = np.empty(n, dtype=object)  # 配对对应的篡改类型（不论该行是 tampered 还是其配对 authentic）
    pair_method_id = np.empty(n, dtype=np.int64)  # 1=copy-move, 2=splicing
    label = (kinds == "tampered").astype(np.int64)
    area_px = np.empty(n, dtype=np.float64)
    area_frac = np.empty(n, dtype=np.float64)
    area_mm2 = np.empty(n, dtype=np.float64)
    h = rec0[:, ci["h"]].astype(np.int64)
    w = rec0[:, ci["w"]].astype(np.int64)
    ref_keys = []

    for i in range(n):
        key = (str(shards[i]), int(rows[i]))
        ref_keys.append((str(shards[i]), int(rows[i]), str(kinds[i])))
        pr = prov_map[key]
        pm = pq_meta[key]
        assert pm["patient_id"] == int(pr["patient_id"]), f"patient_id mismatch at {key}"
        assert pm["has_cast"] == int(rec0[i, ci["has_cast"]]), f"has_cast mismatch at {key}"
        assert pm["has_metal"] == int(rec0[i, ci["has_metal"]]), f"has_metal mismatch at {key}"
        assert int(label[i]) == int(rec0[i, ci["label"]]), f"label mismatch at {key}"

        patient_id[i] = pm["patient_id"]
        study_number[i] = pm["study_number"]
        study_key[i] = f"{pm['patient_id']}_{pm['study_number']}"
        has_cast[i] = pm["has_cast"]
        has_metal[i] = pm["has_metal"]
        has_text_box[i] = pm["has_text_box"]
        has_metal_box[i] = pm["has_metal_box"]
        has_confound[i] = pm["has_confound"]
        pair_method[i] = pr["method"]
        pair_method_id[i] = 1 if pr["method"] == "copy-move" else 2
        area_px[i] = float(pr["area_px"])
        area_frac[i] = float(pr["area_frac"])
        area_mm2[i] = float(pr["area_mm2"]) if pr["area_mm2"] is not None else float("nan")

    # 校验唯一计数
    uniq_patients = np.unique(patient_id)
    uniq_studies = np.unique(study_key)
    assert len(uniq_patients) == 913, f"Expected 913 patients, got {len(uniq_patients)}"
    assert int(label.sum()) == 2965 and int((label == 0).sum()) == 2965

    _CACHE_META = {
        "n_images": n,
        "n_tampered": int(label.sum()),
        "n_authentic": int((label == 0).sum()),
        "n_patients": int(len(uniq_patients)),
        "n_studies": int(len(uniq_studies)),
        "shards": shards,
        "rows": rows,
        "kinds": kinds,
        "ref_keys": ref_keys,
        "label": label,
        "patient_id": patient_id,
        "unique_patients": uniq_patients,
        "study_number": study_number,
        "study_key": study_key,
        "unique_studies": uniq_studies,
        "has_cast": has_cast,
        "has_metal": has_metal,
        "has_text_box": has_text_box,
        "has_metal_box": has_metal_box,
        "has_confound": has_confound,
        "pair_method": pair_method,
        "pair_method_id": pair_method_id,
        "h": h,
        "w": w,
        "area_px": area_px,
        "area_frac": area_frac,
        "area_mm2": area_mm2,
    }
    return _CACHE_META


def load_sweep_rec(cfg: str, seed: int, op: str) -> tuple[np.ndarray, dict[str, int]]:
    """读取指定 (cfg, seed, op) 的逐图统计表 rec (5930, C)，并校验行顺序完全一致。"""
    meta = load_test_metadata()
    idx_map = _build_sweep_index()
    fn = idx_map[(cfg, seed, op)]
    z = _get_npz(fn)
    # 校验行对齐（首次缓存校验）
    check_key = f"__checked_{fn}"
    if check_key not in _CACHE_NPZ:
        keys = [(str(s), int(r), str(k)) for s, r, k in zip(z["shard"], z["row"], z["kind"])]
        assert keys == meta["ref_keys"], f"Row order mismatch in {fn}"
        _CACHE_NPZ[check_key] = True
    cols = [str(c) for c in z["rec_cols"]]
    ci = {c: i for i, c in enumerate(cols)}
    return z[f"rec_{op}"], ci


def load_sweep_hist(cfg: str, seed: int, op: str) -> tuple[np.ndarray, np.ndarray]:
    """读取指定 (cfg, seed, op) 的逐图三类概率直方图 hist (5930, 3, 513) 与 edges (512,)。"""
    meta = load_test_metadata()
    idx_map = _build_sweep_index()
    fn = idx_map[(cfg, seed, op)]
    z = _get_npz(fn)
    check_key = f"__checked_{fn}"
    if check_key not in _CACHE_NPZ:
        keys = [(str(s), int(r), str(k)) for s, r, k in zip(z["shard"], z["row"], z["kind"])]
        assert keys == meta["ref_keys"], f"Row order mismatch in {fn}"
        _CACHE_NPZ[check_key] = True
    return z[f"hist_{op}"], z["edges"]


def pooled_iou_f1(rec: np.ndarray, ci: dict[str, int], mask: np.ndarray) -> tuple[float, float, float, float]:
    """返回 (iou, f1, precision, recall)。"""
    tp = float(rec[mask, ci["tp"]].sum())
    fp = float(rec[mask, ci["fp"]].sum())
    fn = float(rec[mask, ci["fn"]].sum())
    iou = tp / max(tp + fp + fn, 1.0)
    f1 = 2.0 * tp / max(2.0 * tp + fp + fn, 1.0)
    prec = tp / max(tp + fp, 1.0)
    rec_v = tp / max(tp + fn, 1.0)
    return iou, f1, prec, rec_v


def summarize_seeds(vals: list[float | None]) -> dict[str, Any]:
    cleaned = [None if (v is None or not np.isfinite(float(v))) else float(v) for v in vals]
    finite = np.asarray([v for v in cleaned if v is not None], dtype=np.float64)
    if finite.size == 0:
        return {"mean": None, "sd_sample": None, "sd_pop": None, "n_valid_seeds": 0, "seeds": cleaned}
    return {
        "mean": float(finite.mean()),
        "sd_sample": float(finite.std(ddof=1)) if finite.size > 1 else 0.0,
        "sd_pop": float(finite.std(ddof=0)),
        "n_valid_seeds": int(finite.size),
        "seeds": cleaned,
    }


def write_json(filename: str, payload: dict[str, Any]) -> str:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, filename)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False, allow_nan=False)
    return path


if __name__ == "__main__":
    m = load_test_metadata()
    print(f"Metadata OK: n={m['n_images']} ({m['n_tampered']} tam + {m['n_authentic']} auth), "
          f"patients={m['n_patients']}, studies={m['n_studies']}")
    idx = _build_sweep_index()
    print(f"Sweep index OK: {len(idx)} (cfg, seed, op) entries (expected {6*3*18}={6*3*18})")
    assert len(idx) == 6 * 3 * 18
