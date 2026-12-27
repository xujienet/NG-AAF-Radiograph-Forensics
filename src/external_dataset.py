#!/usr/bin/env python3
"""Second Public Radiograph Corpus (Non-Wrist, Patient-ID Audited) External Validation.

Evaluates cross-anatomy generalization beyond pediatric wrist radiographs (GRAZPEDWRI-DX). Supports three plug-and-play sources of adult chest radiographs (CXR)
with explicit patient identifiers:

1. `hf_nih` (RECOMMENDED zero-credential Colab default):
   Downloads a reproducible patient-disjoint subset of NIH ChestX-ray14 from public
   HuggingFace Parquet mirrors (`timm/nih-chest-xray-14` -> `BahaaEldin0/NIH-Chest-X-ray-14`
   -> `chehablab/NIHChestXR`), preserving real `patient_id` metadata and lossless PNG pixels
   (promoted cleanly to 16-bit container without JPEG artifacts).

2. `kaggle_rsna` (Optional native 16-bit DICOM via Kaggle API):
   Downloads RSNA Pneumonia Detection Challenge (`rsna-pneumonia-detection-challenge`),
   reading native 16-bit/12-bit DICOM pixel arrays via `pydicom` with real `patientId` and
   annotated lung-opacity bounding boxes (`stage_2_train_labels.csv`).

3. `local_dir` (Any user-supplied DICOM or PNG folder + metadata CSV with `patient_id`).

4. `synthetic_smoke` (Offline CPU verification of donor isolation + cross-anatomy evaluation).

For EVERY source, this script:
- Splits strictly by `patient_id` (zero patient overlap).
- Generates paired tampered chest radiographs (both Gen-A copy-move/splicing AND Gen-B
  non-rectangular Poisson gradient-domain seamless edits) inside pulmonary parenchyma/lesion
  ROIs, enforcing strictly DIFFERENT-PATIENT, SAME-SPLIT splicing donors.
- Runs a mandatory donor-isolation audit and writes `external_audit.json`.
- Evaluates pretrained wrist-trained detectors (NG-AAF, legacy AAF, binary_plain, MVSS-Net,
  IML-ViT, TruFor) in ZERO-SHOT cross-anatomy transfer (Wrist -> Chest) and records
  patient-level 95% bootstrap CIs!
"""
from __future__ import annotations

import argparse
import collections
import csv
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from baselines_v2 import build_any_model, load_checkpoint_any
from data_io import CLS_AUTHENTIC, CLS_TAMPERED, normalize_radiograph, sliding_logits_v2
from eval_full_r1 import auc_score, compute_study_alarm_analysis, patient_bootstrap_ci
from hard_tamper_gen import (
    apply_operator,
    exact_mask,
    gen_b_copy_move,
    gen_b_splicing,
    match_stats,
    ring_of,
    snap_to_lattice,
)
from paths_config import (
    atomic_write_json,
    configure_cuda_perf,
    detect_runtime_info,
    load_json_if_valid,
    select_amp_policy,
    timestamp_utc,
)


@dataclass
class ExternalSourceImage:
    sample_id: str
    patient_id: str
    img_path: str
    split: str  # "ext_test" or "ext_adapt"
    lesion_boxes: list[list[int]]  # optional [x1, y1, x2, y2] boxes
    bit_depth: int
    anatomy: str = "chest_xray"
    source_corpus: str = ""


def _to_uint16(arr: np.ndarray) -> tuple[np.ndarray, int]:
    """Preserve native 16-bit depth when present; otherwise lift cleanly to uint16."""
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    if arr.dtype == np.uint16:
        return arr, 16
    if arr.dtype == np.uint8:
        return (arr.astype(np.uint16) * 257), 8
    arr_f = arr.astype(np.float32)
    mn, mx = float(arr_f.min()), float(arr_f.max())
    if mx <= mn:
        return np.zeros(arr.shape, dtype=np.uint16), 12
    scaled = (arr_f - mn) / (mx - mn) * 65535.0
    return np.clip(np.round(scaled), 0, 65535).astype(np.uint16), 12


def _extract_patient_id(row: dict[str, Any], fallback_idx: int) -> str:
    for key in ("patient_id", "Patient ID", "patientId", "PatientID", "subject_id"):
        if key in row and row[key] is not None and str(row[key]).strip():
            return str(row[key]).strip()
    # NIH ChestX-ray14 filename convention: 00000001_000.png -> patient 00000001
    for key in ("image_id", "Image Index", "filename", "path"):
        if key in row and row[key]:
            stem = Path(str(row[key])).stem
            if "_" in stem:
                return stem.split("_")[0]
    return f"pid_{fallback_idx:06d}"


def prepare_external_corpus(
    source: str,
    work_dir: str,
    max_images: int = 400,
    seed: int = 2026,
    local_dir: str = "",
    local_csv: str = "",
) -> list[ExternalSourceImage]:
    """Download/load and materialize an external patient-ID-tagged X-ray corpus."""
    raw_dir = os.path.join(work_dir, "raw_images")
    os.makedirs(raw_dir, exist_ok=True)
    manifest_path = os.path.join(work_dir, "source_manifest.json")

    # Resume if already prepared
    if os.path.isfile(manifest_path):
        import json

        with open(manifest_path, "r", encoding="utf-8") as fh:
            cached = json.load(fh)
        if len(cached) >= min(max_images, 4):
            print(f"[External] Reusing cached manifest ({len(cached)} images) from {manifest_path}")
            return [ExternalSourceImage(**c) for c in cached]

    items: list[ExternalSourceImage] = []

    if source == "synthetic_smoke":
        rng = np.random.default_rng(seed)
        for i in range(max(8, min(max_images, 12))):
            pid = f"EXT_PAT_{i // 2:03d}"
            # Smooth chest-like gradient + synthetic trabecular/rib structure
            yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
            base = 24000.0 + 12000.0 * np.sin(yy / 28.0) * np.cos(xx / 40.0)
            noise = rng.normal(0.0, 900.0, size=(256, 256))
            img16 = np.clip(base + noise, 1000, 62000).astype(np.uint16)
            p = os.path.join(raw_dir, f"cxr_{i:04d}.png")
            cv2.imwrite(p, img16)
            items.append(
                ExternalSourceImage(
                    sample_id=f"cxr_{i:04d}",
                    patient_id=pid,
                    img_path=p,
                    split="ext_test",
                    lesion_boxes=[[80, 80, 152, 152]],
                    bit_depth=16,
                    anatomy="chest_xray_smoke",
                    source_corpus="synthetic_smoke",
                )
            )

    elif source == "hf_nih":
        from datasets import load_dataset

        candidate_repos = [
            "timm/nih-chest-xray-14",
            "BahaaEldin0/NIH-Chest-X-ray-14",
            "chehablab/NIHChestXR",
        ]
        ds_stream = None
        used_repo = ""
        last_err = None
        for repo in candidate_repos:
            try:
                print(f"[External] Attempting streaming load from HuggingFace '{repo}' ...")
                ds_stream = load_dataset(repo, split="train", streaming=True)
                used_repo = repo
                break
            except Exception as e:
                last_err = e
                print(f"  [Warn] {repo} failed: {e}")
        if ds_stream is None:
            raise RuntimeError(f"All HuggingFace NIH ChestX-ray14 mirrors failed. Last error: {last_err}")

        # Stream images, keeping up to 2 views per patient so we cover many distinct patients
        per_pid_cnt: dict[str, int] = collections.Counter()
        for idx, row in enumerate(ds_stream):
            if len(items) >= max_images:
                break
            pid = _extract_patient_id(row, idx)
            if per_pid_cnt[pid] >= 2:
                continue
            im = row.get("image")
            if im is None:
                continue
            arr = np.array(im.convert("L")) if hasattr(im, "convert") else np.array(im)
            img16, bdepth = _to_uint16(arr)
            if min(img16.shape) < 256:
                continue
            sid = f"nih_{len(items):05d}"
            p = os.path.join(raw_dir, sid + ".png")
            cv2.imwrite(p, img16)
            per_pid_cnt[pid] += 1
            items.append(
                ExternalSourceImage(
                    sample_id=sid,
                    patient_id=pid,
                    img_path=p,
                    split="ext_test",
                    lesion_boxes=[],
                    bit_depth=bdepth,
                    anatomy="chest_xray",
                    source_corpus=f"NIH-ChestXray14 ({used_repo})",
                )
            )
            if len(items) % 50 == 0:
                print(f"  Cached {len(items)}/{max_images} chest X-rays ({len(per_pid_cnt)} patients) ...")

    elif source == "kaggle_rsna":
        import pydicom

        dcm_dir = Path(local_dir)
        csv_path = Path(local_csv)
        if not dcm_dir.is_dir():
            raise FileNotFoundError(
                f"RSNA DICOM dir not found: {dcm_dir}. Download via Kaggle API in Notebook 04 first."
            )
        boxes_by_pid: dict[str, list[list[int]]] = collections.defaultdict(list)
        if csv_path.is_file():
            with open(csv_path, "r", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    if row.get("Target") == "1" and row.get("x"):
                        x = int(float(row["x"]))
                        y = int(float(row["y"]))
                        w = int(float(row["width"]))
                        h = int(float(row["height"]))
                        boxes_by_pid[row["patientId"]].append([x, y, x + w, y + h])

        dcms = sorted(dcm_dir.glob("*.dcm"))
        rng = random.Random(seed)
        rng.shuffle(dcms)
        for dcm_p in dcms[:max_images]:
            ds = pydicom.dcmread(str(dcm_p))
            arr = ds.pixel_array
            pid = str(getattr(ds, "PatientID", dcm_p.stem))
            img16, bdepth = _to_uint16(arr)
            sid = f"rsna_{dcm_p.stem}"
            p = os.path.join(raw_dir, sid + ".png")
            cv2.imwrite(p, img16)
            items.append(
                ExternalSourceImage(
                    sample_id=sid,
                    patient_id=pid,
                    img_path=p,
                    split="ext_test",
                    lesion_boxes=boxes_by_pid.get(dcm_p.stem, []),
                    bit_depth=bdepth,
                    anatomy="chest_xray_dicom",
                    source_corpus="RSNA-Pneumonia-DICOM",
                )
            )

    elif source == "local_dir":
        src_p = Path(local_dir)
        if not src_p.is_dir():
            raise FileNotFoundError(f"local_dir not found: {src_p}")
        pid_map: dict[str, str] = {}
        if local_csv and os.path.isfile(local_csv):
            with open(local_csv, "r", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    fn = r.get("filename") or r.get("image") or r.get("sample_id") or ""
                    pid_map[Path(fn).stem] = str(r.get("patient_id") or r.get("PatientID") or Path(fn).stem)
        files = sorted(
            [f for f in src_p.iterdir() if f.suffix.lower() in (".png", ".tif", ".tiff", ".dcm")]
        )[:max_images]
        for idx, f in enumerate(files):
            if f.suffix.lower() == ".dcm":
                import pydicom

                ds = pydicom.dcmread(str(f))
                img16, bdepth = _to_uint16(ds.pixel_array)
                pid = str(getattr(ds, "PatientID", pid_map.get(f.stem, f"loc_{idx}")))
            else:
                arr = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
                img16, bdepth = _to_uint16(arr)
                pid = pid_map.get(f.stem, f.stem.split("_")[0])
            sid = f"loc_{idx:05d}"
            p = os.path.join(raw_dir, sid + ".png")
            cv2.imwrite(p, img16)
            items.append(
                ExternalSourceImage(
                    sample_id=sid,
                    patient_id=pid,
                    img_path=p,
                    split="ext_test",
                    lesion_boxes=[],
                    bit_depth=bdepth,
                    anatomy="external_xray",
                    source_corpus=f"local:{src_p.name}",
                )
            )
    else:
        raise ValueError(f"Unknown external source: {source}")

    atomic_write_json(manifest_path, [asdict(x) for x in items])
    print(f"[External] Prepared {len(items)} source radiographs across {len({x.patient_id for x in items})} patients")
    return items


def _pick_lung_roi_box(img16: np.ndarray, rng: random.Random, lesion_boxes: list[list[int]]) -> tuple[int, int, int, int]:
    """Select an anatomically meaningful lung-field ROI (or annotated pneumonia lesion box)."""
    h, w = img16.shape
    if lesion_boxes:
        bx = lesion_boxes[rng.randrange(len(lesion_boxes))]
        x1 = max(16, min(w - 48, int(bx[0])))
        y1 = max(16, min(h - 48, int(bx[1])))
        x2 = max(x1 + 32, min(w - 16, int(bx[2])))
        y2 = max(y1 + 32, min(h - 16, int(bx[3])))
        # Cap ROI size to realistic localized lesion (<= 22% width/height)
        bw = min(x2 - x1, max(48, int(w * 0.22)))
        bh = min(y2 - y1, max(48, int(h * 0.22)))
        return (x1, y1, x1 + bw, y1 + bh)

    # Without boxes, sample inside the central thoracic lung fields ([18%..82%] x [15%..78%])
    bw = int(round(w * rng.uniform(0.10, 0.18)))
    bh = int(round(h * rng.uniform(0.10, 0.18)))
    bw, bh = max(40, min(bw, w // 3)), max(40, min(bh, h // 3))
    best = None
    best_std = -1.0
    for _ in range(30):
        x1 = rng.randint(int(w * 0.15), max(int(w * 0.15) + 1, int(w * 0.85) - bw))
        y1 = rng.randint(int(h * 0.15), max(int(h * 0.15) + 1, int(h * 0.80) - bh))
        s = float(img16[y1 : y1 + bh, x1 : x1 + bw].std())
        if s > best_std:
            best_std = s
            best = (x1, y1, x1 + bw, y1 + bh)
    assert best is not None
    return best


def _gen_a_edit(img: np.ndarray, donor_img: np.ndarray, donor_box, target_box, blur: int = 17):
    dx1, dy1, dx2, dy2 = donor_box
    x1, y1, x2, y2 = target_box
    patch = donor_img[dy1:dy2, dx1:dx2].astype(np.float32)
    patch = cv2.resize(patch, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LANCZOS4)
    patch = match_stats(patch, ring_of(img, target_box), scale_limit=1.15)
    out = img.astype(np.float32)
    m = np.zeros(img.shape, np.float32)
    m[y1:y2, x1:x2] = 1.0
    k = blur | 1
    m = cv2.GaussianBlur(m, (k, k), 0)[y1:y2, x1:x2]
    mixed = out[y1:y2, x1:x2] * (1.0 - m) + patch * m
    lattice = np.unique(img).astype(np.float32)
    out[y1:y2, x1:x2] = snap_to_lattice(np.clip(mixed, 0.0, 65535.0), lattice)
    out16 = np.clip(out, 0, 65535).astype(np.uint16)
    return out16, exact_mask(img, out16, min_delta=1)


def build_external_tampered_benchmark(
    sources: list[ExternalSourceImage],
    out_dir: str,
    generator: str = "gen_b",  # gen_a | gen_b
    seed: int = 2026,
) -> dict[str, Any]:
    """Construct patient-disjoint, donor-audited tampered external X-ray benchmark."""
    audit_path = os.path.join(out_dir, "external_audit.json")
    prov_path = os.path.join(out_dir, "provenance.json")
    existing_audit = load_json_if_valid(audit_path)
    if (
        isinstance(existing_audit, dict)
        and existing_audit.get("donor_audit_passed")
        and os.path.isfile(prov_path)
        and int(existing_audit.get("n_tampered", 0)) >= min(len(sources), 4)
    ):
        print(f"[Skip] Reusing existing external {generator} benchmark ({existing_audit['n_tampered']} samples) at {out_dir}")
        return existing_audit

    rng = random.Random(seed)
    img_out = os.path.join(out_dir, "images")
    msk_out = os.path.join(out_dir, "masks")
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(msk_out, exist_ok=True)

    records: list[dict[str, Any]] = []
    # Half copy-move, half different-patient splicing
    for idx, src in enumerate(sources):
        img = cv2.imread(src.img_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        box = _pick_lung_roi_box(img, rng, src.lesion_boxes)
        use_splicing = (idx % 2 == 1) and len({s.patient_id for s in sources}) >= 2

        donor_pid = None
        donor_sid = None
        method = "copy-move"
        out_img = mask = None

        if use_splicing:
            # Strict different-patient donor from same split
            cands = [s for s in sources if s.patient_id != src.patient_id and s.split == src.split]
            if cands:
                donor = cands[rng.randrange(len(cands))]
                d_img = cv2.imread(donor.img_path, cv2.IMREAD_UNCHANGED)
                if d_img is not None:
                    d_box = _pick_lung_roi_box(d_img, rng, donor.lesion_boxes)
                    if generator == "gen_b":
                        out_img, mask = gen_b_splicing(img, d_img, d_box, box, rng, engine="poisson_fft")
                    else:
                        out_img, mask = _gen_a_edit(img, d_img, d_box, box)
                    if out_img is not None and mask is not None and int((mask > 0).sum()) >= 32:
                        method = "splicing"
                        donor_pid = donor.patient_id
                        donor_sid = donor.sample_id

        if out_img is None or mask is None:
            method = "copy-move"
            donor_pid = None
            donor_sid = None
            if generator == "gen_b":
                out_img, mask = gen_b_copy_move(img, box, [box], rng, engine="poisson_fft")
            else:
                # Pick non-overlapping healthy lung patch from same radiograph
                h, w = img.shape
                bw, bh = box[2] - box[0], box[3] - box[1]
                alt_x = int(w * 0.2) if box[0] > w // 2 else max(8, int(w * 0.78) - bw)
                d_box = (max(0, min(w - bw, alt_x)), box[1], max(0, min(w - bw, alt_x)) + bw, box[3])
                out_img, mask = _gen_a_edit(img, img, d_box, box)

        if out_img is None or mask is None or int((mask > 0).sum()) < 32:
            continue

        name = f"ext_{generator}_{method[:2]}_{src.sample_id}"
        cv2.imwrite(os.path.join(img_out, name + ".png"), out_img)
        cv2.imwrite(os.path.join(msk_out, name + ".png"), mask)
        h, w = img.shape
        area = int((mask > 0).sum())
        records.append(
            {
                "out_name": name,
                "generator": generator,
                "method": method,
                "patient_id": src.patient_id,
                "src_sample_id": src.sample_id,
                "src_img_path": src.img_path,
                "donor_sample_id": donor_sid,
                "donor_patient_id": donor_pid,
                "split": src.split,
                "bbox_xyxy": list(box),
                "area_px": area,
                "area_frac": area / float(w * h),
                "image_wh": [w, h],
                "bit_depth": src.bit_depth,
                "source_corpus": src.source_corpus,
            }
        )

    # Mandatory Donor Isolation Audit
    same_pid = [
        r["out_name"] for r in records
        if r["donor_patient_id"] is not None and r["donor_patient_id"] == r["patient_id"]
    ]
    if same_pid:
        raise RuntimeError(f"External donor isolation audit FAILED: {len(same_pid)} same-patient donors")

    audit = {
        "schema_version": "iotj_r1_external_audit_v1",
        "updated_utc": timestamp_utc(),
        "generator": generator,
        "source_corpus": sources[0].source_corpus if sources else "",
        "n_tampered": len(records),
        "n_copy_move": sum(1 for r in records if r["method"] == "copy-move"),
        "n_splicing": sum(1 for r in records if r["method"] == "splicing"),
        "n_unique_recipient_patients": len({r["patient_id"] for r in records}),
        "n_unique_donor_patients": len({r["donor_patient_id"] for r in records if r["donor_patient_id"] is not None}),
        "same_patient_donor_violations": 0,
        "cross_split_donor_violations": 0,
        "donor_audit_passed": True,
    }
    atomic_write_json(os.path.join(out_dir, "provenance.json"), records)
    atomic_write_json(os.path.join(out_dir, "external_audit.json"), audit)
    print(
        f"[External Audit PASSED] {generator}: {audit['n_tampered']} tampered "
        f"(CM={audit['n_copy_move']}, SP={audit['n_splicing']}) across "
        f"{audit['n_unique_recipient_patients']} unique patients"
    )
    return audit


@torch.no_grad()
def evaluate_external_zero_shot(
    ckpt_path: str,
    config_override: str,
    ext_dir: str,
    out_json: str,
    baselines_root: str = "",
    ops: list[str] = ["none", "noise50", "jp2_r10"],
    win: int = 512,
    stride: int = 384,
    device_str: str = "auto",
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Zero-shot cross-anatomy evaluation (Pediatric Wrist -> Adult Chest X-Ray)."""
    import json

    # Resumable skip if out_json already contains all requested operators cleanly
    prev = load_json_if_valid(out_json)
    if isinstance(prev, dict) and isinstance(prev.get("results"), list):
        done_ops = {r.get("op") for r in prev["results"] if isinstance(r, dict)}
        if all(o in done_ops for o in ops):
            print(f"[Skip] External eval already complete for all ops {ops}: {out_json}", flush=True)
            return prev

    rt = detect_runtime_info(device_str)
    device = torch.device(rt["device"])
    configure_cuda_perf(device)
    amp_dtype, _ = select_amp_policy(device, "auto")

    if ckpt_path:
        model, meta = load_checkpoint_any(
            ckpt_path, device=device, baselines_root=baselines_root or None,
            crop_size=win, override_config=config_override or None,
        )
    else:
        if not config_override:
            raise ValueError("Must specify --ckpt or --config (e.g. --config trufor_zs)")
        model = build_any_model(
            config_override, pretrained=False if config_override == "ng_aaf" else True,
            crop_size=win, baselines_root=baselines_root or None,
        ).to(device).eval()
        meta = {"config": config_override, "norm_mode": "anscombe", "n_cls": getattr(model, "n_cls", 2)}

    norm_mode = meta.get("norm_mode", "anscombe")
    n_cls = meta["n_cls"]
    tcls = 1 if n_cls == 2 else CLS_TAMPERED
    cfg_name = str(meta.get("config", ""))
    win_batch = 8 if ("trufor" in cfg_name or "imlvit" in cfg_name) else 16

    with open(os.path.join(ext_dir, "provenance.json"), "r", encoding="utf-8") as fh:
        prov = json.load(fh)

    results = []
    for op in ops:
        tp = fp = fn = auth_px = auth_hit = 0
        per_patient: dict[str, dict[str, int]] = collections.defaultdict(
            lambda: dict(tp=0, fp=0, fn=0, art_hit=0, art_tot=0, auth_hit=0, auth_tot=0)
        )
        img_records = []
        by_meth: dict[str, dict[str, int]] = collections.defaultdict(lambda: dict(tp=0, fp=0, fn=0, n=0))

        for i, r in enumerate(prov):
            # Score paired tampered + untouched chest radiograph
            for is_tam in (1, 0):
                if is_tam:
                    img = cv2.imread(os.path.join(ext_dir, "images", r["out_name"] + ".png"), cv2.IMREAD_UNCHANGED)
                    msk = cv2.imread(os.path.join(ext_dir, "masks", r["out_name"] + ".png"), cv2.IMREAD_UNCHANGED)
                else:
                    img = cv2.imread(r["src_img_path"], cv2.IMREAD_UNCHANGED)
                    msk = None
                if img is None:
                    continue
                if op != "none":
                    img = apply_operator(img, op, seed=seed * 10000 + i * 2 + is_tam)

                x = torch.from_numpy(normalize_radiograph(img, mode=norm_mode)[None].copy())
                logits, _ = sliding_logits_v2(
                    model, x, device=device, win=win, stride=stride,
                    amp_dtype=amp_dtype, n_cls=n_cls, window_batch=win_batch,
                )
                prob = torch.softmax(logits, dim=0)[tcls]
                pred = (prob > 0.5).cpu().numpy()

                gt = (msk > 0) if msk is not None else np.zeros(img.shape, dtype=bool)
                c_tp = int((pred & gt).sum())
                c_fp = int((pred & ~gt).sum())
                c_fn = int((~pred & gt).sum())
                c_auth_tot = int((~gt).sum())
                c_auth_hit = int((pred & ~gt).sum())

                tp += c_tp
                fp += c_fp
                fn += c_fn
                auth_px += c_auth_tot
                auth_hit += c_auth_hit

                pp = per_patient[r["patient_id"]]
                pp["tp"] += c_tp
                pp["fp"] += c_fp
                pp["fn"] += c_fn
                pp["auth_hit"] += c_auth_hit
                pp["auth_tot"] += c_auth_tot

                if is_tam:
                    bm = by_meth[r["method"]]
                    bm["tp"] += c_tp
                    bm["fp"] += c_fp
                    bm["fn"] += c_fn
                    bm["n"] += 1

                img_records.append(
                    {
                        "patient_id": r["patient_id"],
                        "is_tampered": is_tam,
                        "method": r["method"] if is_tam else "authentic",
                        "img_score": float(torch.quantile(prob.flatten().float(), 0.9995)),
                    }
                )

        scores = [x["img_score"] for x in img_records]
        labels = [x["is_tampered"] for x in img_records]
        row_res = {
            "op": op,
            "n_images": len(img_records),
            "n_tampered": sum(labels),
            "pixel_iou": tp / max(tp + fp + fn, 1),
            "pixel_f1": 2 * tp / max(2 * tp + fp + fn, 1),
            "image_auc": auc_score(scores, labels),
            "authentic_fpr": auth_hit / max(auth_px, 1),
            "by_method": {
                m: {
                    "n_tampered": c["n"],
                    "pixel_iou": c["tp"] / max(c["tp"] + c["fp"] + c["fn"], 1),
                    "pixel_f1": 2 * c["tp"] / max(2 * c["tp"] + c["fp"] + c["fn"], 1),
                }
                for m, c in sorted(by_meth.items())
            },
            "patient_bootstrap_ci95": patient_bootstrap_ci(per_patient, n_boot=n_boot),
            "study_alarm_analysis": compute_study_alarm_analysis(img_records),
        }
        results.append(row_res)
        print(
            f"  [External {meta['config']} | {op}] IoU={row_res['pixel_iou']:.4f} "
            f"F1={row_res['pixel_f1']:.4f} AUC={row_res['image_auc']:.4f} "
            f"authFPR={row_res['authentic_fpr']:.5f}"
        )

    payload = {
        "schema_version": "iotj_r1_external_eval_v1",
        "updated_utc": timestamp_utc(),
        "runtime": rt,
        "model_meta": meta,
        "ext_dir": ext_dir,
        "results": results,
    }
    atomic_write_json(out_json, payload)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Second Public Radiograph Dataset External Validation")
    ap.add_argument("--action", required=True, choices=["prepare", "evaluate", "smoke"])
    ap.add_argument("--source", default="hf_nih", choices=["hf_nih", "kaggle_rsna", "local_dir", "synthetic_smoke"])
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--generator", default="gen_b", choices=["gen_a", "gen_b"])
    ap.add_argument("--max-images", type=int, default=400)
    ap.add_argument("--local-dir", default="")
    ap.add_argument("--local-csv", default="")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--config", default="", help="Optional config override (leave empty to auto-detect from --ckpt)")
    ap.add_argument("--baselines-root", default="")
    ap.add_argument("--ops", default="none,noise50,jp2_r10,dicom_bone")
    ap.add_argument("--win", type=int, default=512)
    ap.add_argument("--stride", type=int, default=384)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.action == "smoke":
        srcs = prepare_external_corpus("synthetic_smoke", args.work_dir, max_images=8)
        ext_dir = os.path.join(args.work_dir, "tampered_gen_b")
        build_external_tampered_benchmark(srcs, ext_dir, generator="gen_b")
        evaluate_external_zero_shot(
            ckpt_path="",
            config_override="ng_aaf",
            ext_dir=ext_dir,
            out_json=args.out or os.path.join(args.work_dir, "smoke_eval.json"),
            ops=["none", "noise50"],
            win=128,
            stride=96,
            device_str="cpu",
            n_boot=50,
        )
        print("[Smoke OK] external_dataset.py full pipeline passed!")
        return

    if args.action == "prepare":
        srcs = prepare_external_corpus(
            args.source, args.work_dir, max_images=args.max_images,
            local_dir=args.local_dir, local_csv=args.local_csv,
        )
        ext_dir = os.path.join(args.work_dir, f"tampered_{args.generator}")
        build_external_tampered_benchmark(srcs, ext_dir, generator=args.generator)
        return

    if args.action == "evaluate":
        ext_dir = os.path.join(args.work_dir, f"tampered_{args.generator}")
        out_json = args.out or os.path.join(args.work_dir, f"eval_{args.config}_{args.generator}.json")
        evaluate_external_zero_shot(
            ckpt_path=args.ckpt,
            config_override=args.config,
            ext_dir=ext_dir,
            out_json=out_json,
            baselines_root=args.baselines_root,
            ops=[o.strip() for o in args.ops.split(",") if o.strip()],
            win=args.win,
            stride=args.stride,
            device_str=args.device,
            n_boot=args.n_boot,
        )


if __name__ == "__main__":
    main()
