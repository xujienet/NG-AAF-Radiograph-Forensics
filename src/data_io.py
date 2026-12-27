#!/usr/bin/env python3
"""Dual-backend (Memmap + Direct Parquet) 16-bit radiograph I/O and whole-image sliding inference.

Why dual-backend matters for Google Colab:
- Previous server scripts assumed a pre-unpacked uint16 memmap cache in RAM disk.
- On Colab (12-50 GB RAM), users may either:
    (a) read directly from ClearWrist `.parquet` shards with an LRU shard cache (zero extra disk), OR
    (b) decode only needed shards into fast local SSD `/content/memmap_xray` via `build_memmap_from_parquet`.
- Both backends expose the exact same `RadiographPool` interface!

Also provides:
- Preprocessing ablations: Anscombe variance-stabilizing norm vs z-score vs min-max.
- `sliding_logits_v2`: universal whole-image sliding-window inference supporting NG-AAF,
  legacy AAF, MVSS-Net, IML-ViT, PSCC-Net, TruFor, and ConvNeXt forensic controls,
  with optional NG-RM gate telemetry aggregation.
"""
from __future__ import annotations

import io
import json
import os
import pickle
import random
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from paths_config import autocast_ctx

CLS_AUTHENTIC = 0
CLS_ARTIFACT = 1
CLS_TAMPERED = 2
ARTIFACT_CATS_DEFAULT = ("text", "metal")
ARTIFACT_CATS_WITH_CAST = ("text", "metal", "cast")

META_COLS = [
    "patient_id",
    "bboxes",
    "pixel_spacing_mm",
    "fracture_visible",
    "ao_bone",
    "has_cast",
    "has_metal",
    "age_years",
    "projection",
    "laterality",
]


def normalize_radiograph(img16: np.ndarray, mode: str = "anscombe") -> np.ndarray:
    """Normalize a 16-bit (or float) radiograph according to preprocessing ablation mode.

    Modes (preprocessing sensitivity ablation):
      - "anscombe": variance-stabilizing Anscombe transform + per-image z-score (default).
      - "zscore":   raw linear intensity per-image z-score (no Anscombe).
      - "minmax":   robust [0.5%, 99.5%] percentile scaling to [-1, 1].
    """
    arr = np.maximum(img16.astype(np.float32), 0.0)
    if mode == "anscombe":
        a = 2.0 * np.sqrt(arr + 0.375)
        return ((a - a.mean()) / (a.std() + 1e-6)).astype(np.float32)
    if mode == "zscore":
        return ((arr - arr.mean()) / (arr.std() + 1e-6)).astype(np.float32)
    if mode == "minmax":
        lo, hi = np.percentile(arr, [0.5, 99.5])
        if hi <= lo:
            hi = lo + 1.0
        scaled = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
        return (scaled * 2.0 - 1.0).astype(np.float32)
    raise ValueError(f"Unknown norm_mode '{mode}'; expected anscombe|zscore|minmax")


def decode16(cell: Any) -> np.ndarray:
    """Decode parquet image cell to uint16 without silent bit-depth truncation."""
    raw = cell["bytes"] if isinstance(cell, dict) else cell
    im = Image.open(io.BytesIO(raw))
    arr = np.array(im)
    if arr.dtype != np.uint16:
        if arr.dtype == np.uint8:
            arr = arr.astype(np.uint16) * 257
        else:
            arr = np.clip(arr, 0, 65535).astype(np.uint16)
    return arr


def artifact_mask(
    shape: tuple[int, int],
    bboxes: Sequence[dict] | None,
    cats: Sequence[str] = ARTIFACT_CATS_DEFAULT,
) -> np.ndarray:
    """Rasterize legitimate artifact boxes (text, metal, optionally cast) into binary mask."""
    h, w = shape
    m = np.zeros((h, w), np.uint8)
    for b in bboxes or []:
        if b.get("category") not in cats:
            continue
        cx, cy, bw, bh = b["x_center"], b["y_center"], b["width"], b["height"]
        x1 = max(0, int((cx - bw / 2.0) * w))
        y1 = max(0, int((cy - bh / 2.0) * h))
        x2 = min(w, int((cx + bw / 2.0) * w))
        y2 = min(h, int((cy + bh / 2.0) * h))
        if x2 > x1 and y2 > y1:
            m[y1:y2, x1:x2] = 1
    return m


def _find_parquet_dir(root: str) -> str | None:
    p = Path(root)
    if not p.exists():
        return None
    if any(p.glob("*.parquet")):
        return str(p)
    sub = p / "data"
    if sub.is_dir() and any(sub.glob("*.parquet")):
        return str(sub)
    sub2 = p / "clearwrist" / "data"
    if sub2.is_dir() and any(sub2.glob("*.parquet")):
        return str(sub2)
    return None


class RadiographPool:
    """Unified lazy pool reading either unpacked memmaps OR ClearWrist parquet shards.

    Automatically detects which layout is present at `root`:
      - If `<root>/global_index.pkl` exists -> fast uint16 memmap backend.
      - Else if `.parquet` shards exist under `<root>` (or `<root>/data`) -> LRU parquet backend.
    """

    def __init__(self, root: str, splits: tuple[str, ...] = ("train",), max_cached_shards: int = 2):
        self.root = str(Path(root).expanduser())
        self.splits = tuple(splits)
        self.max_cached_shards = max(1, int(max_cached_shards))

        self.rows: list[tuple[str, int]] = []
        self._meta: dict[str, dict[str, list]] = {}
        self._idx: dict[str, np.ndarray] = {}
        self._blobs: dict[str, np.memmap] = {}
        self._parquet_paths: dict[str, str] = {}
        self._parquet_cache: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.RLock()

        gidx_path = os.path.join(self.root, "global_index.pkl")
        if os.path.isfile(gidx_path):
            self.backend = "memmap"
            with open(gidx_path, "rb") as fh:
                index = pickle.load(fh)
            self.shards = [g for g in index if g["split"] in self.splits]
            for g in self.shards:
                sh = g["shard"]
                idx = np.load(os.path.join(self.root, sh + ".idx.npy"))
                self._idx[sh] = idx
                with open(os.path.join(self.root, sh + ".meta.pkl"), "rb") as mfh:
                    self._meta[sh] = pickle.load(mfh)
                self.rows.extend((sh, i) for i in range(len(idx)))
        else:
            pq_dir = _find_parquet_dir(self.root)
            if pq_dir is None:
                raise FileNotFoundError(
                    f"Neither global_index.pkl nor *.parquet found under '{self.root}'. "
                    "Pass --data-root pointing to unpacked memmap or ClearWrist parquet folder."
                )
            self.backend = "parquet"
            self.pq_dir = pq_dir
            all_pq = sorted(Path(pq_dir).glob("*.parquet"))
            self.shards = []
            for fp in all_pq:
                sh = fp.stem
                sp = sh.split("-")[0]
                if sp not in self.splits:
                    continue
                pf = pq.ParquetFile(fp)
                available_cols = [c for c in META_COLS if c in pf.schema_arrow.names]
                tbl = pf.read(columns=available_cols)
                meta = {c: tbl.column(c).to_pylist() for c in available_cols}
                for c in META_COLS:
                    if c not in meta:
                        meta[c] = [None] * tbl.num_rows
                self._meta[sh] = meta
                self._parquet_paths[sh] = str(fp)
                self.shards.append({"shard": sh, "rows": tbl.num_rows, "split": sp})
                self.rows.extend((sh, i) for i in range(tbl.num_rows))

    def _get_blob(self, shard: str) -> np.memmap:
        with self._lock:
            if shard not in self._blobs:
                self._blobs[shard] = np.memmap(
                    os.path.join(self.root, shard + ".dat"), dtype=np.uint16, mode="r"
                )
            return self._blobs[shard]

    def _get_pq_images(self, shard: str):
        with self._lock:
            if shard in self._parquet_cache:
                self._parquet_cache.move_to_end(shard)
                return self._parquet_cache[shard]
            col = pq.ParquetFile(self._parquet_paths[shard]).read(columns=["image"]).column("image")
            self._parquet_cache[shard] = col
            while len(self._parquet_cache) > self.max_cached_shards:
                self._parquet_cache.popitem(last=False)
            return col

    def image(self, shard: str, i: int) -> np.ndarray:
        if self.backend == "memmap":
            off, h, w = self._idx[shard][i]
            blob = self._get_blob(shard)
            return np.asarray(blob[off // 2 : off // 2 + h * w]).reshape(h, w).copy()
        with self._lock:
            cell = self._get_pq_images(shard)[i].as_py()
        return decode16(cell)

    def meta(self, shard: str, i: int) -> dict[str, Any]:
        m = self._meta[shard]
        return {k: v[i] for k, v in m.items()}

    def shard_names(self) -> list[str]:
        return [g["shard"] for g in self.shards]


def build_memmap_from_parquet(
    parquet_dir: str,
    out_dir: str,
    splits: Sequence[str] = ("train", "validation", "test"),
    max_shards_per_split: int = 0,
) -> str:
    """Decode ClearWrist parquet shards into fast local SSD uint16 memmaps (resumable)."""
    pq_dir = _find_parquet_dir(parquet_dir)
    if pq_dir is None:
        raise FileNotFoundError(f"No parquet files found under {parquet_dir}")
    os.makedirs(out_dir, exist_ok=True)
    all_pq = sorted(Path(pq_dir).glob("*.parquet"))
    selected: list[Path] = []
    counts: dict[str, int] = {}
    for fp in all_pq:
        sp = fp.stem.split("-")[0]
        if sp not in splits:
            continue
        if max_shards_per_split > 0 and counts.get(sp, 0) >= max_shards_per_split:
            continue
        selected.append(fp)
        counts[sp] = counts.get(sp, 0) + 1

    global_index = []
    for k, fp in enumerate(selected, 1):
        name = fp.stem
        sp = name.split("-")[0]
        dat_path = os.path.join(out_dir, name + ".dat")
        idx_path = os.path.join(out_dir, name + ".idx.npy")
        meta_path = os.path.join(out_dir, name + ".meta.pkl")

        if os.path.isfile(dat_path) and os.path.isfile(idx_path) and os.path.isfile(meta_path):
            idx = np.load(idx_path)
            if idx.shape[0] > 0 and os.path.getsize(dat_path) == int(
                idx[-1, 0] + idx[-1, 1] * idx[-1, 2] * 2
            ):
                global_index.append(
                    {"shard": name, "rows": int(idx.shape[0]), "bytes": os.path.getsize(dat_path), "split": sp}
                )
                print(f"[{k}/{len(selected)}] {name} skip (already decoded)")
                continue

        pf = pq.ParquetFile(fp)
        avail = [c for c in META_COLS if c in pf.schema_arrow.names]
        tbl = pf.read(columns=["image"] + avail)
        n = tbl.num_rows
        imgs = tbl.column("image")
        index = np.zeros((n, 3), dtype=np.int64)
        offset = 0
        with open(dat_path, "wb") as fh:
            for i in range(n):
                arr = decode16(imgs[i].as_py())
                fh.write(arr.tobytes())
                index[i] = (offset, arr.shape[0], arr.shape[1])
                offset += arr.nbytes
        np.save(idx_path, index)
        meta = {c: tbl.column(c).to_pylist() for c in avail}
        for c in META_COLS:
            if c not in meta:
                meta[c] = [None] * n
        with open(meta_path, "wb") as mfh:
            pickle.dump(meta, mfh, protocol=pickle.HIGHEST_PROTOCOL)
        global_index.append({"shard": name, "rows": n, "bytes": offset, "split": sp})
        print(f"[{k}/{len(selected)}] {name} decoded ({n} imgs, {offset / 1048576:.1f} MB)")

    with open(os.path.join(out_dir, "global_index.pkl"), "wb") as fh:
        pickle.dump(global_index, fh)
    return out_dir


class WholeImageEvalSetV2(Dataset):
    """Whole-image paired evaluation set (tampered + pristine counterpart) with full metadata.

    Preserves patient_id, manipulation method, has_cast, has_metal, and artifact boxes so
    all R1 evaluations (patient-level bootstrap CI, copy-move vs splicing, cast stratification,
    per-study alarm rate, matched-recall FPR) run from one unified immutable dataset.
    """

    def __init__(
        self,
        data_root: str,
        eval_dir: str,
        splits: tuple[str, ...] = ("test",),
        neg_ratio: float = 1.0,
        methods: tuple[str, ...] | None = None,
        limit: int = 0,
        seed: int = 0,
        norm_mode: str = "anscombe",
        artifact_cats: Sequence[str] = ARTIFACT_CATS_DEFAULT,
    ) -> None:
        self.pool = RadiographPool(data_root, splits)
        self.norm_mode = norm_mode
        self.artifact_cats = tuple(artifact_cats)
        self.items: list[dict[str, Any]] = []

        prov_path = os.path.join(eval_dir, "provenance.json")
        if not os.path.isfile(prov_path):
            raise FileNotFoundError(f"Missing provenance.json in eval_dir: {eval_dir}")
        with open(prov_path, "r", encoding="utf-8") as fh:
            prov = json.load(fh)

        available_shards = set(self.pool.shard_names())
        for r in prov:
            shard = r.get("src_shard", "").replace(".parquet", "")
            if not shard:
                parts = r["out_name"].split("_")
                shard = parts[1] if len(parts) > 1 else ""
            if shard not in available_shards:
                continue
            if not any(shard.startswith(s) for s in splits):
                continue
            if methods and r.get("method") not in methods:
                continue
            img_p = os.path.join(eval_dir, "images", r["out_name"] + ".png")
            msk_p = os.path.join(eval_dir, "masks", r["out_name"] + ".png")
            if not (os.path.isfile(img_p) and os.path.isfile(msk_p)):
                continue
            self.items.append(
                {
                    "kind": "tampered",
                    "out_name": r["out_name"],
                    "img": img_p,
                    "msk": msk_p,
                    "shard": shard,
                    "row": int(r["src_index"]),
                    "method": r.get("method", "unknown"),
                    "patient_id": r.get("patient_id"),
                }
            )

        rng = random.Random(seed)
        positives = list(self.items)
        rng.shuffle(positives)
        n_neg = int(round(len(positives) * neg_ratio))
        for p in positives[:n_neg]:
            self.items.append(
                {
                    "kind": "authentic",
                    "out_name": f"auth_{p['shard']}_{p['row']:05d}",
                    "shard": p["shard"],
                    "row": p["row"],
                    "method": "authentic",
                    "patient_id": p["patient_id"],
                }
            )

        rng.shuffle(self.items)
        if limit and limit > 0:
            self.items = self.items[:limit]

    def __len__(self) -> int:
        return len(self.items)

    def load_raw(self, i: int) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any], dict[str, Any]]:
        """Load raw uint16 image, optional uint8 tamper mask, source metadata, and item info."""
        it = self.items[i]
        meta = self.pool.meta(it["shard"], it["row"])
        if it["kind"] == "tampered":
            img = cv2.imread(it["img"], cv2.IMREAD_UNCHANGED)
            tam = cv2.imread(it["msk"], cv2.IMREAD_UNCHANGED)
            if img is None or tam is None:
                raise IOError(f"Failed to read {it['img']} or {it['msk']}")
        else:
            img = self.pool.image(it["shard"], it["row"])
            tam = None
        return img, tam, meta, it

    def build_label(self, shape: tuple[int, int], meta: dict[str, Any], tam: np.ndarray | None) -> np.ndarray:
        lab = np.zeros(shape, np.uint8)
        lab[artifact_mask(shape, meta.get("bboxes") or [], cats=self.artifact_cats) > 0] = CLS_ARTIFACT
        if tam is not None:
            lab[tam > 0] = CLS_TAMPERED
        return lab

    def __getitem__(self, i: int):
        img, tam, meta, it = self.load_raw(i)
        lab = self.build_label(img.shape, meta, tam)
        x = normalize_radiograph(img, mode=self.norm_mode)[None]
        return (
            torch.from_numpy(x.copy()),
            torch.from_numpy(lab.astype(np.int64)),
            1 if it["kind"] == "tampered" else 0,
        )


def _pad_axis(t: torch.Tensor, axis: int, target: int) -> torch.Tensor:
    """Piecewise reflect-padding along one axis until length >= target."""
    axis %= t.dim()
    n = t.shape[axis]
    if n >= target:
        return t
    if n == 1:
        reps = [1] * t.dim()
        reps[axis] = target
        return t.repeat(*reps)
    slot = t.dim() - 1 - axis
    while t.shape[axis] < target:
        n = t.shape[axis]
        add = min(target - n, n - 1)
        pad = [0, 0, 0, 0]
        pad[2 * slot + 1] = add
        t = F.pad(t, pad, mode="reflect")
    return t


def _unwrap_logits(out: Any) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Unwrap plain tensor, tuple/list, or NG-AAF aux dict into (logits, telemetry)."""
    if isinstance(out, dict):
        return out["tamper_logits"], out.get("telemetry", {})
    while isinstance(out, (tuple, list)):
        out = out[0]
    return out, {}


@torch.no_grad()
def sliding_logits_v2(
    model: torch.nn.Module,
    x: torch.Tensor,
    device: torch.device,
    win: int = 512,
    stride: int = 384,
    amp_dtype: torch.dtype | None = None,
    n_cls: int = 2,
    window_batch: int = 8,
    collect_telemetry: bool = False,
    return_on_device: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Whole-image sliding-window inference with bucketed batch geometry and optional telemetry.

    Args:
        return_on_device: If True (default), returns `(n_cls, H, W)` float32 logits on `device`
            so downstream GPU histogram/confusion/quantile kernels avoid unnecessary H2D copies.
            If False, moves logits to CPU before returning.
    """
    if x.dim() == 3:
        x = x[None]
    _, _, h, w = x.shape
    x = _pad_axis(x, -2, win)
    x = _pad_axis(x, -1, win)
    _, _, H, W = x.shape

    acc = torch.zeros(n_cls, H, W, device=device, dtype=torch.float32)
    cnt = torch.zeros(1, H, W, device=device, dtype=torch.float32)

    ys = list(range(0, max(H - win, 0) + 1, stride)) or [0]
    xs = list(range(0, max(W - win, 0) + 1, stride)) or [0]
    if ys[-1] + win < H:
        ys.append(H - win)
    if xs[-1] + win < W:
        xs.append(W - win)
    coords = [(yy, xx) for yy in ys for xx in xs]
    n_coord = len(coords)

    # Smart fixed bucket sizing on GPU: preserves cuDNN autotuned kernel caching while avoiding
    # computing 26 dummy padded windows when a median 6-window radiograph runs under window_batch=32.
    if device.type == "cuda":
        buckets = [b for b in (4, 8, 12, 16, 24, 32) if b <= window_batch]
        if not buckets or buckets[-1] < window_batch:
            buckets.append(window_batch)
        eff_batch = next((b for b in buckets if b >= n_coord), window_batch)
        if n_coord % eff_batch:
            coords = coords + [coords[-1]] * (eff_batch - n_coord % eff_batch)
    else:
        eff_batch = max(1, min(window_batch, n_coord))

    x = x.to(device, non_blocking=(device.type == "cuda"))
    is_ng = getattr(model, "is_ng_aaf", False)
    telem_accum: dict[str, list[float]] = {}

    for i in range(0, len(coords), eff_batch):
        chunk = coords[i : i + eff_batch]
        patch = torch.cat([x[:, :, yy : yy + win, xx : xx + win] for yy, xx in chunk], dim=0)
        with autocast_ctx(device, amp_dtype):
            if collect_telemetry and is_ng:
                raw_out = model(patch, return_aux=True)
            else:
                raw_out = model(patch)
        out, telem = _unwrap_logits(raw_out)
        out = out.float()
        real_n = min(len(chunk), max(0, n_coord - i))
        for k in range(real_n):
            yy, xx = chunk[k]
            acc[:, yy : yy + win, xx : xx + win] += out[k]
            cnt[:, yy : yy + win, xx : xx + win] += 1.0
        if collect_telemetry and telem and real_n > 0:
            for tk, tv in telem.items():
                vals = tv[:real_n].float().cpu().tolist()
                telem_accum.setdefault(tk, []).extend(vals)

    telem_mean = {k: float(np.mean(v)) for k, v in telem_accum.items() if v}
    logits_out = (acc / cnt.clamp(min=1.0))[:, :h, :w]
    if not return_on_device:
        logits_out = logits_out.cpu()
    return logits_out, telem_mean
