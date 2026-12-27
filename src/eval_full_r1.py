#!/usr/bin/env python3
"""Full Held-Out Test Evaluation Suite for IEEE IoT-J R1 (5,930 images, 913 patients).

Consolidates quantitative localization, false-alarm, and statistical analyses into a single, resumable,
memory-safe streaming engine:
1. Full held-out test set Matched-Recall (80% / 90% / 95%) Artifact FPR & Selectivity
   via high-resolution streaming histograms (20,000 bins -> O(1) RAM across all 5,930 images,
   avoiding validation-subset approximations over the full held-out test split).
2. Patient-level 95% Bootstrap Confidence Intervals (clustered by patient_id, B=1,000 resamples)
   for pixel IoU, F1, and artifact FPR (patient-level inference).
3. Copy-Move vs. Splicing separated reporting.
4. Cast / Metal / Text stratified false-alarm analysis (casts appear in ~28% of radiographs).
5. Image-level & Study-level (per-patient) False Alarm Rate & Clinical Review Workload
   under realistic tampering prevalence (0.1%, 1%, 5%, 10%) (clinical alarm workload).
6. Cross-Generator (Gen-A / Gen-B / Gen-C / Compress-then-Edit) & Realistic Post-Processing
   sweep (including JPEG 2000, DICOM WW/WL, 5% noise, edit-then-noise/blur) + NG-RM gate
   telemetry (sigma_hat vs alpha4/alpha8).
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import hashlib
import multiprocessing as mp
import os
import shutil
import time
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from baselines_v2 import build_any_model, load_checkpoint_any
from data_io import (
    CLS_ARTIFACT,
    CLS_AUTHENTIC,
    CLS_TAMPERED,
    WholeImageEvalSetV2,
    normalize_radiograph,
    sliding_logits_v2,
)
from hard_tamper_gen import apply_operator
from paths_config import (
    atomic_write_json,
    configure_cuda_perf,
    detect_runtime_info,
    load_json_if_valid,
    select_amp_policy,
    timestamp_utc,
)

RECALL_TARGETS = (0.80, 0.90, 0.95)
PREVALENCES = (0.001, 0.01, 0.05, 0.10)

# Exact per-image scalar column schema matching local sweep/*.npz (`postproc_eval2.py`)
REC_COLS = [
    "tp", "fp", "fn",
    "auth_px", "auth_hit",
    "art_px", "art_hit",
    "gt_px", "pred_px",
    "score", "label",
    "h", "w",
    "has_cast", "has_metal",
    "spacing_mm",
    "method_id",
    "t_tp", "t_fp", "t_fn", "t_gt_px",
]
METHOD_ID = {"copy-move": 1, "splicing": 2, "inpainting": 3, "diffusion": 4}


def score_edges(n_tail: int = 200, n_mid: int = 112) -> np.ndarray:
    """512-bin dual-tail log-spaced edges identical to `postproc_eval2.py` (resolves 1 - 1e-9)."""
    lo = np.logspace(-9, -1, n_tail)
    mid = np.linspace(0.1, 0.9, n_mid)
    hi = 1.0 - np.logspace(-1, -9, n_tail)
    return np.unique(np.concatenate([[0.0], lo, mid, hi, [1.0]])).astype(np.float64)


def _flag_num(v: Any) -> float:
    if v is None:
        return -1.0
    if isinstance(v, str):
        return {"true": 1.0, "false": 0.0, "1": 1.0, "0": 0.0}.get(v.strip().lower(), -1.0)
    try:
        return float(bool(v))
    except (TypeError, ValueError):
        return -1.0


def _spacing_num(v: Any) -> float:
    if v is None:
        return -1.0
    if isinstance(v, (list, tuple)):
        v = v[0] if v else None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return -1.0
    return f if np.isfinite(f) and f > 0 else -1.0


def _rankdata_average(a: np.ndarray) -> np.ndarray:
    order = a.argsort(kind="mergesort")
    ranks = np.empty(len(a), dtype=np.float64)
    sorted_a = a[order]
    i = 0
    n = len(a)
    while i < n:
        j = i
        while j + 1 < n and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def auc_score(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Exact tie-aware Mann-Whitney U ROC-AUC matching original paper implementation."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    pos = s[y == 1]
    neg = s[y == 0]
    if pos.size < 1 or neg.size < 1:
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = _rankdata_average(allv)
    r = ranks[: pos.size].sum()
    return float((r - pos.size * (pos.size + 1) / 2.0) / (pos.size * neg.size))


class StreamingMatchedRecallTracker:
    """Exact O(1)-memory dual-tail log-spaced 512-bin histogram tracker (`postproc_eval2.py` schema).

    Matches the local `sweep/*.npz` histogram edges verbatim (resolving thresholds up to
    `1 - 1e-9` at both tails) so new models (NG-AAF, TruFor, long-trained baselines,
    512px PSCC-Net) compare 100% apples-to-apples with legacy full-test records.
    """

    def __init__(self, edges: np.ndarray | None = None) -> None:
        self.edges = score_edges() if edges is None else np.asarray(edges, dtype=np.float64)
        self.n_bins = int(self.edges.size + 1)
        self.tam_hist = np.zeros(self.n_bins, dtype=np.int64)
        self.art_hist = np.zeros(self.n_bins, dtype=np.int64)
        self.auth_hist = np.zeros(self.n_bins, dtype=np.int64)

    def update_from_counts(self, img_hist: np.ndarray) -> np.ndarray:
        """Accumulate a precomputed (3, n_bins) histogram (e.g. from GPU bincount)."""
        self.auth_hist += img_hist[0].astype(np.int64)
        self.art_hist += img_hist[1].astype(np.int64)
        self.tam_hist += img_hist[2].astype(np.int64)
        return img_hist

    def update_torch(
        self,
        prob_flat_f64: torch.Tensor,
        lab_flat: torch.Tensor,
        edges_dev: torch.Tensor,
    ) -> torch.Tensor:
        """Exact GPU/CPU PyTorch histogram via `torch.bucketize(..., right=True)` + `bincount`.

        Bit-exact equivalent to `np.searchsorted(edges, prob.astype(float64), side="right")`
        running ~100x faster on CUDA by eliminating 4B+ single-core CPU binary searches.
        """
        idx = torch.bucketize(prob_flat_f64, edges_dev, right=True)
        return torch.stack(
            [
                torch.bincount(idx[lab_flat == CLS_AUTHENTIC], minlength=self.n_bins),
                torch.bincount(idx[lab_flat == CLS_ARTIFACT], minlength=self.n_bins),
                torch.bincount(idx[lab_flat == CLS_TAMPERED], minlength=self.n_bins),
            ]
        )

    def update(self, prob: np.ndarray, lab: np.ndarray) -> np.ndarray:
        """Update running histograms and return per-image (3, n_bins) uint32 histogram."""
        idx = np.searchsorted(self.edges, prob.astype(np.float64), side="right")
        img_hist = np.zeros((3, self.n_bins), dtype=np.uint32)
        for cls_idx, cls_val, target_acc in (
            (0, CLS_AUTHENTIC, self.auth_hist),
            (1, CLS_ARTIFACT, self.art_hist),
            (2, CLS_TAMPERED, self.tam_hist),
        ):
            m = lab == cls_val
            if m.any():
                c = np.bincount(idx[m], minlength=self.n_bins)
                target_acc += c
                img_hist[cls_idx] = c.astype(np.uint32)
        return img_hist

    def compute(self, targets: Sequence[float] = RECALL_TARGETS) -> dict[str, Any]:
        tam_tot = int(self.tam_hist.sum())
        art_tot = int(self.art_hist.sum())
        auth_tot = int(self.auth_hist.sum())
        if tam_tot == 0:
            return {"tampered_pixels": 0, "artifact_pixels": art_tot, "authentic_pixels": auth_tot}

        tam_rev = np.cumsum(self.tam_hist[::-1])[::-1]
        art_rev = np.cumsum(self.art_hist[::-1])[::-1]
        auth_rev = np.cumsum(self.auth_hist[::-1])[::-1]

        out: dict[str, Any] = {
            "tampered_pixels": tam_tot,
            "artifact_pixels": art_tot,
            "authentic_pixels": auth_tot,
            "min_resolvable_art_fpr": (1.0 / art_tot) if art_tot > 0 else None,
        }
        for r in targets:
            need = int(np.ceil(r * tam_tot))
            valid_bins = np.nonzero(tam_rev >= need)[0]
            b_idx = int(valid_bins[-1]) if valid_bins.size > 0 else 0
            thr = float(self.edges[min(max(b_idx - 1, 0), self.edges.size - 1)]) if b_idx > 0 else 0.0
            achieved_r = float(tam_rev[b_idx] / max(tam_tot, 1))
            art_hits = int(art_rev[b_idx])
            auth_hits = int(auth_rev[b_idx])
            a_fpr = art_hits / max(art_tot, 1)
            u_fpr = auth_hits / max(auth_tot, 1)
            out[f"recall{int(round(r * 100))}"] = {
                "target_recall": r,
                "achieved_recall": round(achieved_r, 6),
                "threshold": round(thr, 9),
                "artifact_hits": art_hits,
                "artifact_fpr": a_fpr,
                "authentic_hits": auth_hits,
                "authentic_fpr": u_fpr,
                "selectivity": (a_fpr / u_fpr) if u_fpr > 0 else None,
            }
        return out


def patient_bootstrap_ci(
    per_patient_counts: dict[Any, dict[str, int]],
    n_boot: int = 1000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Cluster-bootstrap 95% confidence intervals resampled at the patient level (patient-level inference)."""
    pids = sorted(per_patient_counts.keys(), key=lambda x: str(x))
    n_p = len(pids)
    if n_p < 2:
        return {"n_patients": n_p, "n_boot": 0}

    arr = np.zeros((n_p, 7), dtype=np.int64)
    for idx, pid in enumerate(pids):
        c = per_patient_counts[pid]
        arr[idx] = [
            c["tp"], c["fp"], c["fn"],
            c["art_hit"], c["art_tot"],
            c["auth_hit"], c["auth_tot"],
        ]

    rng = np.random.default_rng(seed)
    ious = np.empty(n_boot, dtype=np.float64)
    f1s = np.empty(n_boot, dtype=np.float64)
    afprs = np.empty(n_boot, dtype=np.float64)
    ufprs = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        pick = rng.integers(0, n_p, size=n_p)
        s = arr[pick].sum(axis=0)
        tp, fp, fn, ah, at, uh, ut = s
        ious[b] = tp / max(tp + fp + fn, 1)
        f1s[b] = 2 * tp / max(2 * tp + fp + fn, 1)
        afprs[b] = ah / max(at, 1)
        ufprs[b] = uh / max(ut, 1)

    def _ci(v: np.ndarray) -> dict[str, float]:
        lo, hi = np.percentile(v, [2.5, 97.5])
        return {"mean": float(v.mean()), "ci95_lo": float(lo), "ci95_hi": float(hi)}

    return {
        "n_patients": n_p,
        "n_boot": n_boot,
        "pixel_iou": _ci(ious),
        "pixel_f1": _ci(f1s),
        "artifact_fpr": _ci(afprs),
        "authentic_fpr": _ci(ufprs),
    }


def compute_study_alarm_analysis(
    img_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute image-level and patient/study-level alarm rates and clinical review workload.

    Evaluates both default threshold (t=0.5 on q99.95 image score) and calibrated operating
    points achieving 95% and 99% tampered-image sensitivity, then projects false-alarm workload
    per 1,000 incoming clinical studies under tampering prevalence pi in {0.1%, 1%, 5%, 10%}.
    """
    pos_scores = np.array([r["img_score"] for r in img_records if r["is_tampered"] == 1], dtype=np.float64)
    neg_scores = np.array([r["img_score"] for r in img_records if r["is_tampered"] == 0], dtype=np.float64)

    # Group untouched images by patient_id to simulate multi-view radiographic study ingestion
    neg_by_patient: dict[Any, list[float]] = collections.defaultdict(list)
    pos_by_patient: dict[Any, list[float]] = collections.defaultdict(list)
    for r in img_records:
        if r["is_tampered"] == 0:
            neg_by_patient[r["patient_id"]].append(r["img_score"])
        else:
            pos_by_patient[r["patient_id"]].append(r["img_score"])

    neg_study_max = np.array([max(v) for v in neg_by_patient.values()], dtype=np.float64) if neg_by_patient else np.zeros(0)
    pos_study_max = np.array([max(v) for v in pos_by_patient.values()], dtype=np.float64) if pos_by_patient else np.zeros(0)

    ops: dict[str, float] = {"t050": 0.50}
    if pos_scores.size > 0:
        ops["tpr95"] = float(np.quantile(pos_scores, 0.05))
        ops["tpr99"] = float(np.quantile(pos_scores, 0.01))

    out: dict[str, Any] = {
        "n_tampered_images": int(pos_scores.size),
        "n_authentic_images": int(neg_scores.size),
        "n_authentic_studies": int(neg_study_max.size),
        "mean_views_per_study": round(float(neg_scores.size / max(neg_study_max.size, 1)), 2),
        "operating_points": {},
    }

    for name, thr in ops.items():
        img_tpr = float((pos_scores >= thr).mean()) if pos_scores.size else float("nan")
        img_fpr = float((neg_scores >= thr).mean()) if neg_scores.size else float("nan")
        study_tpr = float((pos_study_max >= thr).mean()) if pos_study_max.size else float("nan")
        study_fpr = float((neg_study_max >= thr).mean()) if neg_study_max.size else float("nan")

        workload = {}
        for pi in PREVALENCES:
            # Expected flagged studies per 1,000 studies under prevalence pi
            tp_1k = 1000.0 * pi * (study_tpr if not np.isnan(study_tpr) else img_tpr)
            fp_1k = 1000.0 * (1.0 - pi) * (study_fpr if not np.isnan(study_fpr) else img_fpr)
            ppv = tp_1k / max(tp_1k + fp_1k, 1e-12)
            workload[f"prev_{pi * 100:g}pct"] = {
                "expected_tp_per_1000": round(tp_1k, 2),
                "expected_fp_per_1000": round(fp_1k, 2),
                "total_alerts_per_1000": round(tp_1k + fp_1k, 2),
                "ppv": round(ppv, 4),
            }

        out["operating_points"][name] = {
            "threshold": round(thr, 6),
            "image_tpr": img_tpr,
            "image_fpr": img_fpr,
            "study_tpr": study_tpr,
            "study_fpr": study_fpr,
            "clinical_workload": workload,
        }
    return out


def _fast_upper_quantile_torch(flat_f32: torch.Tensor, q: float = 0.9995) -> torch.Tensor:
    """Exact linear-interpolation upper quantile via `torch.topk` (no 2^24 size cap, 5-10x faster).

    Matches `torch.quantile(flat_f32, q)` and `np.percentile(flat_f32, q * 100)` to < 1e-7.
    """
    n = int(flat_f32.numel())
    if n <= 1:
        return flat_f32.reshape(-1)[0].float() if n == 1 else torch.tensor(0.0, device=flat_f32.device)
    pos = q * float(n - 1)
    k0 = int(pos)
    k1 = min(n - 1, k0 + 1)
    w = pos - float(k0)
    k_top = n - k0  # For q=0.9995 on 1M pixels, k_top is only ~501!
    if k_top <= max(2048, n // 16):
        top_vals = torch.topk(flat_f32, k=k_top, largest=True, sorted=True).values
        v0 = top_vals[k_top - 1]
        v1 = top_vals[k_top - 2] if k1 > k0 else v0
        return (v0 + w * (v1 - v0)).float()
    return torch.quantile(flat_f32, q).float()


# Deterministic CPU-heavy operators eligible for cross-model raw uint16 NVMe caching
_CACHEABLE_OP_PREFIXES = (
    "jp2_", "pacs", "dicom_", "jpeg", "blur", "scale", "gamma", "sharp",
    "bits8", "et_blur", "et_median", "et_bilateral",
)


def _is_cacheable_op(op: str) -> bool:
    return any(op.startswith(p) for p in _CACHEABLE_OP_PREFIXES)


def _op_cache_key(eval_dir: str, split: str, op: str, ds: WholeImageEvalSetV2) -> str:
    first_n = ds.items[0]["out_name"] if ds.items else ""
    last_n = ds.items[-1]["out_name"] if ds.items else ""
    sig = f"{os.path.abspath(eval_dir)}|{split}|{op}|{len(ds)}|{first_n}|{last_n}"
    h = hashlib.sha1(sig.encode("utf-8")).hexdigest()[:12]
    return f"{op}_{h}"


def _enforce_op_cache_budget(cache_root: Path, max_gb: float, protect_dir: Path | None = None) -> None:
    """Evict oldest cached operator directories (LRU by mtime) when total exceeds max_gb."""
    if not cache_root.is_dir():
        return
    entries = []
    total_bytes = 0
    for d in cache_root.iterdir():
        if not d.is_dir() or (protect_dir is not None and d.resolve() == protect_dir.resolve()):
            continue
        sz = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
        total_bytes += sz
        entries.append((d.stat().st_mtime, sz, d))
    limit_bytes = int(max_gb * (1024 ** 3))
    if total_bytes <= limit_bytes:
        return
    entries.sort(key=lambda x: x[0])  # oldest first
    for _mt, sz, d in entries:
        if total_bytes <= limit_bytes:
            break
        try:
            shutil.rmtree(d, ignore_errors=True)
            total_bytes -= sz
            print(f"    [OpCache] Evicted LRU cache dir {d.name} ({sz / 1048576:.1f} MB)", flush=True)
        except Exception:
            pass


class _PrefetchOpDataset(Dataset):
    """Process-safe map-style dataset for GIL-free multi-process image loading & operator transforms."""

    def __init__(
        self,
        ds: WholeImageEvalSetV2,
        op: str,
        norm_mode: str,
        seed: int,
        cache_read_dir: str = "",
        return_img16: bool = False,
    ) -> None:
        self.ds = ds
        self.op = op
        self.norm_mode = norm_mode
        self.seed = seed
        self.cache_read_dir = cache_read_dir
        self.return_img16 = return_img16
        self._cache_mm: np.memmap | None = None
        self._cache_off: np.ndarray | None = None

    def _read_cached_img(self, idx: int) -> np.ndarray:
        if self._cache_off is None:
            self._cache_off = np.load(os.path.join(self.cache_read_dir, "offsets.npy"))
            self._cache_mm = np.memmap(
                os.path.join(self.cache_read_dir, "imgs.bin"), dtype=np.uint16, mode="r"
            )
        off, h, w = self._cache_off[idx]
        return np.asarray(self._cache_mm[off // 2 : off // 2 + h * w]).reshape(h, w).copy()

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int):
        it = self.ds.items[idx]
        meta = self.ds.pool.meta(it["shard"], it["row"])
        if self.cache_read_dir:
            img = self._read_cached_img(idx)
            tam = cv2.imread(it["msk"], cv2.IMREAD_UNCHANGED) if it["kind"] == "tampered" else None
        else:
            img, tam, meta, it = self.ds.load_raw(idx)
            if self.op != "none":
                img = apply_operator(img, self.op, seed=self.seed * 100000 + idx)
        lab = self.ds.build_label(img.shape, meta, tam)
        x_np = normalize_radiograph(img, mode=self.norm_mode)[None].copy()
        raw_bytes = img.tobytes() if self.return_img16 else None
        return idx, img.shape, meta, it, torch.from_numpy(x_np), torch.from_numpy(lab), raw_bytes


def _mp_worker_init(_worker_id: int) -> None:
    """Prevent thread oversubscription & reset parent mmap/parquet handles inside forked workers."""
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    info = torch.utils.data.get_worker_info()
    if info is not None and isinstance(info.dataset, _PrefetchOpDataset):
        pool = info.dataset.ds.pool
        pool._blobs = {}
        pool._parquet_cache = collections.OrderedDict()
        info.dataset._cache_mm = None
        info.dataset._cache_off = None


def _identity_collate(batch):
    return batch


@torch.no_grad()
def evaluate_single_op(
    model: torch.nn.Module,
    ds: WholeImageEvalSetV2,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    op: str,
    win: int = 512,
    stride: int = 384,
    window_batch: int = 8,
    norm_mode: str = "anscombe",
    n_boot: int = 1000,
    seed: int = 0,
    collect_matched_recall: bool = True,
    return_npz_arrays: bool = False,
    prefetch_workers: int = 8,
    prefetch_backend: str = "process",
    op_cache_dir: str = "",
    op_cache_max_gb: float = 60.0,
    eval_dir_key: str = "",
    split_key: str = "test",
) -> tuple[dict[str, Any], np.ndarray | None, np.ndarray | None]:
    """Run one complete evaluation pass for a single post-processing operator.

    Accelerates full-dataset scoring >10x on GPU while maintaining 0-diff numerical exactness:
      - GIL-free multi-process prefetching (`fork` DataLoader, `cv2.setNumThreads(1)`) so
        OpenJPEG (`jp2_*`), Pillow, and OpenCV saturate all CPU cores cleanly.
      - Optional cross-model raw uint16 NVMe operator cache (`--op-cache-dir`) so deterministic
        heavy transforms (`jp2_*`, `pacs*`, `dicom_*`, `jpeg*`, `blur*`, `scale*`) are encoded
        once across all models (~25s/op on cache hit).
      - On-device `torch.bucketize(..., right=True)` + `torch.bincount` 512-bin histograms.
      - Batched scalar reduction (single D2H sync per image instead of 10+ sync stalls).
    """
    model.eval()
    n_cls = getattr(model, "n_cls", 2)
    tcls = 1 if n_cls == 2 else CLS_TAMPERED
    is_ng = getattr(model, "is_ng_aaf", False)

    tp = fp = fn = 0
    t_tp_all = t_fp_all = t_fn_all = 0
    auth_px = auth_hit = art_px = art_hit = 0
    by_method: dict[str, dict[str, int]] = collections.defaultdict(
        lambda: dict(tp=0, fp=0, fn=0, n=0)
    )
    by_confound: dict[str, dict[str, int]] = collections.defaultdict(
        lambda: dict(tp=0, fp=0, fn=0, art_hit=0, art_tot=0, auth_hit=0, auth_tot=0, n=0)
    )
    per_patient: dict[Any, dict[str, int]] = collections.defaultdict(
        lambda: dict(tp=0, fp=0, fn=0, art_hit=0, art_tot=0, auth_hit=0, auth_tot=0)
    )

    edges = score_edges()
    need_hist = collect_matched_recall or return_npz_arrays
    mr_tracker = StreamingMatchedRecallTracker(edges=edges) if need_hist else None
    edges_dev = torch.as_tensor(edges, dtype=torch.float64, device=device) if need_hist else None
    recs_arr = np.zeros((len(ds), len(REC_COLS)), dtype=np.float64) if return_npz_arrays else None
    hist_arr = np.zeros((len(ds), 3, edges.size + 1), dtype=np.uint32) if return_npz_arrays else None
    img_records: list[dict[str, Any]] = []
    telem_lists: dict[str, list[float]] = collections.defaultdict(list)

    # Cross-model deterministic operator NVMe cache resolution
    cache_read_dir = ""
    cache_write_dir: Path | None = None
    if op_cache_dir and _is_cacheable_op(op) and len(ds) > 0:
        c_root = Path(op_cache_dir).expanduser().resolve()
        c_root.mkdir(parents=True, exist_ok=True)
        c_dir = c_root / _op_cache_key(eval_dir_key, split_key, op, ds)
        done_flag = c_dir / "DONE.json"
        if done_flag.is_file() and (c_dir / "imgs.bin").is_file() and (c_dir / "offsets.npy").is_file():
            meta_c = load_json_if_valid(done_flag)
            if isinstance(meta_c, dict) and int(meta_c.get("n_images", -1)) == len(ds):
                cache_read_dir = str(c_dir)
                try:
                    os.utime(c_dir, None)  # Refresh LRU timestamp
                except Exception:
                    pass
                print(f"    [OpCache HIT] {op} -> {c_dir.name} ({len(ds)} raw uint16 imgs)", flush=True)
        if not cache_read_dir:
            _enforce_op_cache_budget(c_root, op_cache_max_gb, protect_dir=c_dir)
            free_gb = shutil.disk_usage(str(c_root)).free / (1024 ** 3)
            need_free = 25.0 if len(ds) >= 500 else 0.5
            if free_gb >= need_free:
                cache_write_dir = c_dir
                cache_write_dir.mkdir(parents=True, exist_ok=True)
                print(f"    [OpCache WRITE] {op} -> {c_dir.name} (free={free_gb:.1f} GB)", flush=True)

    prefetch_ds = _PrefetchOpDataset(
        ds=ds,
        op=op,
        norm_mode=norm_mode,
        seed=seed,
        cache_read_dir=cache_read_dir,
        return_img16=(cache_write_dir is not None),
    )

    def _iter_prepared():
        n_total = len(ds)
        n_w = min(max(0, int(prefetch_workers)), max(1, n_total))
        if n_w <= 1 or n_total <= 1:
            for idx in range(n_total):
                yield prefetch_ds[idx]
            return

        use_fork_proc = (
            prefetch_backend == "process"
            and "fork" in mp.get_all_start_methods()
        )
        if use_fork_proc:
            # Close parent memmaps/parquet caches before fork so forked workers open cleanly
            ds.pool._blobs = {}
            ds.pool._parquet_cache = collections.OrderedDict()
            loader = DataLoader(
                prefetch_ds,
                batch_size=None,
                shuffle=False,
                num_workers=n_w,
                collate_fn=_identity_collate,
                prefetch_factor=2,
                persistent_workers=False,
                multiprocessing_context=mp.get_context("fork"),
                worker_init_fn=_mp_worker_init,
            )
            for sample in loader:
                yield sample
            return

        inflight = min(n_total, max(4, n_w * 2))
        with ThreadPoolExecutor(max_workers=n_w) as ex:
            queue = collections.deque(ex.submit(prefetch_ds.__getitem__, k) for k in range(inflight))
            next_idx = inflight
            while queue:
                fut = queue.popleft()
                if next_idx < n_total:
                    queue.append(ex.submit(prefetch_ds.__getitem__, next_idx))
                    next_idx += 1
                yield fut.result()

    # Optional sequential cache writer (zero compression -> raw NVMe speed)
    cache_fh = None
    cache_offsets: np.ndarray | None = None
    cache_byte_off = 0
    cache_tmp_bin: Path | None = None
    if cache_write_dir is not None:
        cache_tmp_bin = cache_write_dir / f"imgs.bin.tmp.{os.getpid()}"
        cache_fh = open(cache_tmp_bin, "wb", buffering=8 * 1024 * 1024)
        cache_offsets = np.zeros((len(ds), 3), dtype=np.int64)

    t0 = time.time()
    n_total = len(ds)
    try:
        for i, img_shape, meta, it, x, lab_u8, raw_bytes in _iter_prepared():
            if cache_fh is not None and cache_offsets is not None and raw_bytes is not None:
                cache_fh.write(raw_bytes)
                cache_offsets[i] = (cache_byte_off, int(img_shape[0]), int(img_shape[1]))
                cache_byte_off += len(raw_bytes)

            logits, telem = sliding_logits_v2(
                model,
                x,
                device=device,
                win=win,
                stride=stride,
                amp_dtype=amp_dtype,
                n_cls=n_cls,
                window_batch=window_batch,
                collect_telemetry=is_ng,
                return_on_device=True,
            )
            prob_t = torch.softmax(logits, dim=0)[tcls]
            pred_t = prob_t > 0.5
            y_t = lab_u8.to(device=device, non_blocking=(device.type == "cuda"))

            gt = y_t == CLS_TAMPERED
            auth = y_t == CLS_AUTHENTIC
            art = y_t == CLS_ARTIFACT

            flat_f32 = prob_t.reshape(-1).float()
            stats_t = torch.stack(
                [
                    (pred_t & gt).sum(),
                    (pred_t & ~gt).sum(),
                    (~pred_t & gt).sum(),
                    gt.sum(),
                    pred_t.sum(),
                    auth.sum(),
                    (pred_t & auth).sum(),
                    art.sum(),
                    (pred_t & art).sum(),
                ]
            ).to(torch.int64)
            q_t = _fast_upper_quantile_torch(flat_f32, 0.9995)

            if mr_tracker is not None and edges_dev is not None:
                hist_t = mr_tracker.update_torch(
                    flat_f32.to(torch.float64), y_t.reshape(-1), edges_dev
                )
                ih = hist_t.cpu().numpy().astype(np.uint32)
                mr_tracker.update_from_counts(ih)
                if hist_arr is not None:
                    hist_arr[i] = ih

            st_vals = stats_t.cpu().tolist()
            img_score = float(q_t.item())
            c_tp, c_fp, c_fn, c_gt_px, c_pred_px, c_auth_tot, c_auth_hit, c_art_tot, c_art_hit = st_vals

            tp += c_tp
            fp += c_fp
            fn += c_fn
            auth_px += c_auth_tot
            auth_hit += c_auth_hit
            art_px += c_art_tot
            art_hit += c_art_hit

            is_tam_img = 1 if it["kind"] == "tampered" else 0
            if is_tam_img:
                t_tp_all += c_tp
                t_fp_all += c_fp
                t_fn_all += c_fn

            pid = it.get("patient_id")
            if pid is None:
                pid = meta.get("patient_id", f"row_{i}")
            pp = per_patient[pid]
            pp["tp"] += c_tp
            pp["fp"] += c_fp
            pp["fn"] += c_fn
            pp["art_hit"] += c_art_hit
            pp["art_tot"] += c_art_tot
            pp["auth_hit"] += c_auth_hit
            pp["auth_tot"] += c_auth_tot

            meth = it.get("method", "unknown")
            if is_tam_img:
                bm = by_method[meth]
                bm["tp"] += c_tp
                bm["fp"] += c_fp
                bm["fn"] += c_fn
                bm["n"] += 1

            has_cast = bool(meta.get("has_cast"))
            has_metal = bool(meta.get("has_metal"))
            for ckey in (f"has_cast={has_cast}", f"has_metal={has_metal}"):
                bc = by_confound[ckey]
                bc["tp"] += c_tp
                bc["fp"] += c_fp
                bc["fn"] += c_fn
                bc["art_hit"] += c_art_hit
                bc["art_tot"] += c_art_tot
                bc["auth_hit"] += c_auth_hit
                bc["auth_tot"] += c_auth_tot
                bc["n"] += 1

            img_records.append(
                {
                    "patient_id": pid,
                    "is_tampered": is_tam_img,
                    "method": meth,
                    "img_score": img_score,
                }
            )

            if recs_arr is not None:
                recs_arr[i] = [
                    c_tp, c_fp, c_fn, c_auth_tot, c_auth_hit, c_art_tot, c_art_hit,
                    c_gt_px, c_pred_px, img_score, is_tam_img,
                    img_shape[0], img_shape[1],
                    _flag_num(meta.get("has_cast")), _flag_num(meta.get("has_metal")),
                    _spacing_num(meta.get("pixel_spacing_mm")),
                    METHOD_ID.get(meth, 0) if is_tam_img else 0,
                    c_tp if is_tam_img else 0,
                    c_fp if is_tam_img else 0,
                    c_fn if is_tam_img else 0,
                    c_gt_px if is_tam_img else 0,
                ]

            if telem:
                for tk, tv in telem.items():
                    telem_lists[tk].append(tv)

            if n_total >= 1000 and ((i + 1) % 1000 == 0 or (i + 1) == n_total):
                dt = max(time.time() - t0, 1e-6)
                print(f"    [{op}] {i + 1}/{n_total} ({(i + 1) / dt:.1f} img/s, {dt:.1f}s)", flush=True)

        # Atomically finalize NVMe operator cache after full pass completes cleanly
        if cache_fh is not None and cache_write_dir is not None and cache_offsets is not None and cache_tmp_bin is not None:
            cache_fh.flush()
            cache_fh.close()
            cache_fh = None
            os.replace(cache_tmp_bin, cache_write_dir / "imgs.bin")
            np.save(cache_write_dir / "offsets.npy", cache_offsets)
            atomic_write_json(
                cache_write_dir / "DONE.json",
                {
                    "op": op,
                    "n_images": n_total,
                    "bytes": cache_byte_off,
                    "created_utc": timestamp_utc(),
                },
            )
            print(f"    [OpCache SAVED] {op} ({cache_byte_off / 1048576:.1f} MB)", flush=True)
    except Exception:
        if cache_fh is not None:
            cache_fh.close()
        if cache_tmp_bin is not None and cache_tmp_bin.exists():
            cache_tmp_bin.unlink(missing_ok=True)
        raise

    # Summarize per-method breakdown
    method_summary = {}
    for meth, c in sorted(by_method.items()):
        m_tp, m_fp, m_fn = c["tp"], c["fp"], c["fn"]
        m_scores = [r["img_score"] for r in img_records if r["method"] == meth or r["is_tampered"] == 0]
        m_labels = [r["is_tampered"] for r in img_records if r["method"] == meth or r["is_tampered"] == 0]
        method_summary[meth] = {
            "n_tampered": c["n"],
            "pixel_iou": m_tp / max(m_tp + m_fp + m_fn, 1),
            "pixel_f1": 2 * m_tp / max(2 * m_tp + m_fp + m_fn, 1),
            "pixel_precision": m_tp / max(m_tp + m_fp, 1),
            "pixel_recall": m_tp / max(m_tp + m_fn, 1),
            "image_auc_vs_all_auth": auc_score(m_scores, m_labels),
        }

    # Summarize cast / metal stratification
    confound_summary = {}
    for ck, c in sorted(by_confound.items()):
        confound_summary[ck] = {
            "n_images": c["n"],
            "pixel_iou": c["tp"] / max(c["tp"] + c["fp"] + c["fn"], 1),
            "artifact_fpr": c["art_hit"] / max(c["art_tot"], 1),
            "authentic_fpr": c["auth_hit"] / max(c["auth_tot"], 1),
        }

    all_scores = [r["img_score"] for r in img_records]
    all_labels = [r["is_tampered"] for r in img_records]
    res: dict[str, Any] = {
        "op": op,
        "n_images": len(ds),
        "n_tampered": sum(all_labels),
        "elapsed_sec": round(time.time() - t0, 2),
        "pixel_iou": tp / max(tp + fp + fn, 1),
        "pixel_f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "pixel_precision": tp / max(tp + fp, 1),
        "pixel_recall": tp / max(tp + fn, 1),
        "tampered_iou": t_tp_all / max(t_tp_all + t_fp_all + t_fn_all, 1),
        "tampered_f1": 2 * t_tp_all / max(2 * t_tp_all + t_fp_all + t_fn_all, 1),
        "image_auc": auc_score(all_scores, all_labels),
        "authentic_fpr": auth_hit / max(auth_px, 1),
        "artifact_fpr": art_hit / max(art_px, 1),
        "by_method": method_summary,
        "by_confounder": confound_summary,
        "patient_bootstrap_ci95": patient_bootstrap_ci(per_patient, n_boot=n_boot),
        "study_alarm_analysis": compute_study_alarm_analysis(img_records),
    }
    if mr_tracker is not None:
        res["matched_recall"] = mr_tracker.compute(RECALL_TARGETS)
    if telem_lists:
        res["ng_rm_telemetry"] = {k: round(float(np.mean(v)), 6) for k, v in telem_lists.items()}
    return res, recs_arr, hist_arr


def run_synthetic_smoke(out_json: str, device_str: str = "cpu") -> dict[str, Any]:
    """Fast deterministic end-to-end smoke check verifying the full R1 evaluation pipeline."""
    device = torch.device(device_str)
    model = build_any_model("ng_aaf", pretrained=False).to(device).eval()

    rng = np.random.default_rng(1234)
    mr = StreamingMatchedRecallTracker()
    per_patient: dict[int, dict[str, int]] = collections.defaultdict(
        lambda: dict(tp=0, fp=0, fn=0, art_hit=0, art_tot=0, auth_hit=0, auth_tot=0)
    )
    img_records = []
    telem_all: dict[str, list[float]] = collections.defaultdict(list)

    for i in range(4):
        img = rng.integers(4000, 50000, size=(160, 160), dtype=np.uint16)
        if i % 2 == 1:
            img = apply_operator(img, "noise50", seed=i)
        lab = np.zeros((160, 160), dtype=np.uint8)
        lab[10:30, 10:30] = CLS_ARTIFACT
        is_tam = 1 if i < 2 else 0
        if is_tam:
            lab[60:95, 60:95] = CLS_TAMPERED

        x = torch.from_numpy(normalize_radiograph(img, "anscombe")[None].copy())
        logits, telem = sliding_logits_v2(
            model, x, device=device, win=128, stride=96, amp_dtype=None, n_cls=2,
            window_batch=2, collect_telemetry=True,
        )
        prob = torch.softmax(logits, dim=0)[1].cpu().numpy()
        pred = prob > 0.5
        gt = lab == CLS_TAMPERED
        art = lab == CLS_ARTIFACT
        auth = lab == CLS_AUTHENTIC
        pp = per_patient[i % 2]
        pp["tp"] += int((pred & gt).sum())
        pp["fp"] += int((pred & ~gt).sum())
        pp["fn"] += int((~pred & gt).sum())
        pp["art_hit"] += int((pred & art).sum())
        pp["art_tot"] += int(art.sum())
        pp["auth_hit"] += int((pred & auth).sum())
        pp["auth_tot"] += int(auth.sum())
        mr.update(prob, lab)
        img_records.append(
            {
                "patient_id": i % 2,
                "is_tampered": is_tam,
                "method": "copy-move" if is_tam else "authentic",
                "img_score": float(np.quantile(prob.ravel(), 0.9995)),
            }
        )
        for tk, tv in telem.items():
            telem_all[tk].append(tv)

    payload = {
        "mode": "synthetic_smoke",
        "updated_utc": timestamp_utc(),
        "matched_recall": mr.compute(),
        "patient_bootstrap_ci95": patient_bootstrap_ci(per_patient, n_boot=50),
        "study_alarm_analysis": compute_study_alarm_analysis(img_records),
        "ng_rm_telemetry": {k: float(np.mean(v)) for k, v in telem_all.items()},
    }
    atomic_write_json(out_json, payload)
    print(f"[Smoke OK] eval_full_r1 wrote valid schema to {out_json}")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="IEEE IoT-J R1 Full Held-Out Evaluation Suite")
    ap.add_argument("--ckpt", default="", help="Checkpoint path (.pt)")
    ap.add_argument("--config", default="", help="Override config (required for trufor_zs with no ckpt)")
    ap.add_argument("--data-root", default="", help="Memmap or ClearWrist parquet root")
    ap.add_argument("--eval-dir", default="", help="Tampered benchmark dir with provenance.json")
    ap.add_argument("--baselines-root", default="", help="Path to baselines/ folder")
    ap.add_argument("--split", default="test")
    ap.add_argument("--ops", default="none,scale80,blur7,noise20,noise50,jp2_r10,dicom_bone,pacs1,pacs2")
    ap.add_argument("--limit", type=int, default=0, help="0 = FULL dataset (5,930 test images)")
    ap.add_argument("--win", type=int, default=512)
    ap.add_argument("--stride", type=int, default=384)
    ap.add_argument("--window-batch", type=int, default=8)
    ap.add_argument("--prefetch-workers", type=int, default=8, help="Concurrent CPU prefetch workers (0=sync)")
    ap.add_argument("--prefetch-backend", default="process", choices=["process", "thread"], help="process bypasses Python GIL for OpenJPEG/Pillow")
    ap.add_argument("--op-cache-dir", default="", help="Optional local SSD cache dir for deterministic heavy operators (jp2, pacs, dicom, etc.)")
    ap.add_argument("--op-cache-max-gb", type=float, default=60.0, help="LRU cap in GB for --op-cache-dir")
    ap.add_argument("--norm-mode", default="", help="Override norm_mode (defaults to ckpt metadata or anscombe)")
    ap.add_argument("--n-boot", type=int, default=1000, help="Patient-level bootstrap replicates")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--out", required=True, help="Output JSON path (resumable per-op)")
    ap.add_argument(
        "--export-npz",
        default="",
        help="Optional path to export postproc_eval2.py-compatible 512-bin per-image .npz",
    )
    ap.add_argument("--synthetic-smoke", action="store_true")
    args = ap.parse_args()

    if args.synthetic_smoke:
        run_synthetic_smoke(args.out, device_str="cpu" if args.device == "auto" else args.device)
        return

    rt = detect_runtime_info(args.device)
    device = torch.device(rt["device"])
    configure_cuda_perf(device)
    amp_dtype, _ = select_amp_policy(device, args.precision)

    if args.ckpt:
        model, ckpt_meta = load_checkpoint_any(
            args.ckpt,
            device=device,
            baselines_root=args.baselines_root or None,
            crop_size=args.win,
            override_config=args.config or None,
        )
    else:
        if not args.config:
            raise ValueError("Must provide --ckpt or --config (e.g. --config trufor_zs)")
        model = build_any_model(
            args.config, pretrained=True, crop_size=args.win, baselines_root=args.baselines_root or None
        ).to(device).eval()
        ckpt_meta = {
            "config": args.config,
            "norm_mode": "anscombe",
            "n_cls": getattr(model, "n_cls", 2),
            "ckpt_path": "pretrained_zeroshot",
        }

    norm_mode = args.norm_mode or ckpt_meta.get("norm_mode", "anscombe")
    ds = WholeImageEvalSetV2(
        data_root=args.data_root,
        eval_dir=args.eval_dir,
        splits=(args.split,),
        limit=args.limit,
        seed=args.seed,
        norm_mode=norm_mode,
    )
    print(f"[Eval] config={ckpt_meta['config']} split={args.split} images={len(ds)} norm={norm_mode} device={rt['device']}")

    # Resume per-operator from existing JSON if present
    existing = load_json_if_valid(args.out)
    done_by_op: dict[str, dict[str, Any]] = {}
    if isinstance(existing, dict) and isinstance(existing.get("results"), list):
        for r in existing["results"]:
            if isinstance(r, dict) and "op" in r:
                done_by_op[r["op"]] = r

    ops = [o.strip() for o in args.ops.split(",") if o.strip()]
    ordered_results: list[dict[str, Any]] = []
    npz_store: dict[str, Any] = {}
    if args.export_npz and os.path.isfile(args.export_npz):
        try:
            with np.load(args.export_npz, allow_pickle=False) as prev:
                for k in prev.files:
                    npz_store[k] = prev[k]
        except Exception:
            npz_store = {}

    for op in ops:
        # Smooth resume: skip any op already finalized in JSON (and NPZ if requested & already saved)
        has_npz_op = (not args.export_npz) or (not os.path.isfile(args.export_npz)) or (
            f"rec_{op}" in npz_store and f"hist_{op}" in npz_store
        )
        if op in done_by_op and has_npz_op:
            print(f"  [Skip] op={op} already in {args.out}")
            ordered_results.append(done_by_op[op])
            continue
        r, recs_arr, hist_arr = evaluate_single_op(
            model=model,
            ds=ds,
            device=device,
            amp_dtype=amp_dtype,
            op=op,
            win=args.win,
            stride=args.stride,
            window_batch=args.window_batch,
            norm_mode=norm_mode,
            n_boot=args.n_boot,
            seed=args.seed,
            collect_matched_recall=(op in ("none", "scale80", "blur7", "noise20", "noise50", "jp2_r10", "pacs1", "pacs2")),
            return_npz_arrays=bool(args.export_npz),
            prefetch_workers=args.prefetch_workers,
            prefetch_backend=args.prefetch_backend,
            op_cache_dir=args.op_cache_dir,
            op_cache_max_gb=args.op_cache_max_gb,
            eval_dir_key=args.eval_dir,
            split_key=args.split,
        )
        done_by_op[op] = r
        ordered_results.append(r)
        if args.export_npz and recs_arr is not None and hist_arr is not None:
            npz_store[f"rec_{op}"] = recs_arr
            npz_store[f"hist_{op}"] = hist_arr

        mr_note = ""
        if "matched_recall" in r and "recall95" in r["matched_recall"]:
            mr95 = r["matched_recall"]["recall95"]
            mr_note = f" | MR95 artFPR={mr95['artifact_fpr']:.5f}"
        print(
            f"  [Op {op:<14}] IoU={r['pixel_iou']:.4f} tamIoU={r['tampered_iou']:.4f} "
            f"AUC={r['image_auc']:.4f} artFPR={r['artifact_fpr']:.5f}{mr_note} ({r['elapsed_sec']}s)",
            flush=True,
        )

        # Atomic checkpoint write after EVERY operator so Colab disconnects lose zero work
        payload = {
            "schema_version": "iotj_r1_eval_v1",
            "updated_utc": timestamp_utc(),
            "runtime": rt,
            "model_meta": ckpt_meta,
            "eval_dir": args.eval_dir,
            "split": args.split,
            "win": args.win,
            "stride": args.stride,
            "limit": args.limit,
            "norm_mode": norm_mode,
            "n_images": len(ds),
            "results": [done_by_op[o] for o in ops if o in done_by_op],
        }
        atomic_write_json(args.out, payload)

    if args.export_npz and npz_store:
        os.makedirs(os.path.dirname(os.path.abspath(args.export_npz)), exist_ok=True)
        npz_store["edges"] = score_edges()
        npz_store["rec_cols"] = np.array(REC_COLS)
        npz_store["ops"] = np.array([o for o in ops if f"rec_{o}" in npz_store])
        npz_store["shard"] = np.array([it["shard"] for it in ds.items])
        npz_store["row"] = np.array([it["row"] for it in ds.items], dtype=np.int64)
        npz_store["kind"] = np.array([it["kind"] for it in ds.items])
        npz_store["config"] = np.array(ckpt_meta["config"])
        npz_store["ckpt"] = np.array(ckpt_meta["ckpt_path"])
        np.savez_compressed(args.export_npz, **npz_store)
        print(f"[Done] Exported compatible 512-bin per-image NPZ to {args.export_npz}")

    print(f"[Done] Saved full evaluation to {args.out}")


if __name__ == "__main__":
    main()
