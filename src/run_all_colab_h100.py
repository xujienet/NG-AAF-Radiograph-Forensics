#!/usr/bin/env python3
"""End-to-End Automated Staged Experiment Orchestrator for Colab H100/A100/L4/T4 GPUs.

Stages:
  setup    : Inspect hardware (TF32+BF16, 80 GB unlocks 512px PSCC-Net), resolve baseline
             repos & optional legacy checkpoints from Google Drive / local workspace (or
             auto-clone official upstream baseline repos when absent), download 16-bit
             ClearWrist shards from HuggingFace (hf_transfer), unpack fast local SSD
             memmaps, build Gen-A/Gen-B/Gen-C/Gen-D test benchmarks, and run GPU
             latency/VRAM/throughput benchmarking.
  pilot_s0 : Train seed-0 NG-AAF 2x2 factorial suite (ng_aaf, ng_binary_plain,
             ng_no_artifact, ng_no_residual) under geometry-debiased noise-aware recipe,
             immediately evaluate alongside legacy aaf/binary_plain on Clean, 5% Noise,
             PACS-2, JPEG 2000, DICOM VOI LUT, Gen-B (16-bit Poisson), Gen-C (LaMa), and
             full-test 512-bin matched-recall, print a comparison table, and write
             `pilot_s0_summary.json`.
  full_r1_wave_a : Wave A (~3h on 80 GB GPU) — External NIH ChestX-ray14 validation,
                   Gen-C SD + extended anti-forensic/cross-generator suite, seed-0
                   same-backbone controls (Bayar/SRM) + 18-epoch long-schedule baselines
                   (MVSS-Net, IML-ViT, PSCC-Net 256px/512px) + TruFor (zero-shot & FT),
                   plus `results_r1_wave_a.tar.gz` mirror archive.
  full_r1_wave_b : Wave B (~3.5h on 80 GB GPU) — Seeds 1-2 for NG-AAF 2x2 factorial
                   suite (8 models + core/cross-generator evals), 7 preprocessing/sigma/
                   cast/geometry ablations + evals, final `sync_results_to_local.py` &
                   `results_r1_complete.tar.gz` mirror archive.
  full_r1  : Sequentially run full_r1_wave_a -> full_r1_wave_b.
  all      : Execute setup -> pilot_s0 -> full_r1_wave_a -> full_r1_wave_b sequentially.

Resilience & Telemetry:
- Every completed step atomically updates `run_status.json` (phase, step, elapsed minutes,
  latest metrics snapshot, completed artifact count).
- If `/content/drive/MyDrive` is mounted (or `--mirror-dir` is given), checkpoints,
  results JSONs, NPZs, and `run_status.json` are continuously mirrored to Drive after
  every step so disconnects lose zero progress.
- Supports `--dry-run` for fast CPU verification of command graphs and heartbeat logic.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_io import RadiographPool, build_memmap_from_parquet  # noqa: E402
from hard_tamper_gen import (  # noqa: E402
    FRACTURE,
    all_boxes_px,
    boxes_of,
    exact_mask,
    find_target_site,
    match_stats,
    pick_donor_patch,
    ring_of,
    snap_to_lattice,
)
from paths_config import (  # noqa: E402
    atomic_write_json,
    auto_hw_profile,
    configure_cuda_perf,
    detect_runtime_info,
    load_json_if_valid,
    timestamp_utc,
)

DEFAULT_RELEASE_BASE = ""  # Optional user-supplied release URL; left empty by default (Drive/local/upstream first)
OFFICIAL_BASELINE_UPSTREAMS = {
    "MVSS-Net": "https://github.com/dong03/MVSS-Net.git",
    "IML-ViT": "https://github.com/SunnyHaze/IML-ViT.git",
    "PSCC-Net": "https://github.com/proteus1991/PSCC-Net.git",
    "TruFor": "https://github.com/grip-unina/TruFor.git",
}


class HeartbeatManager:
    """Writes atomic `run_status.json` locally and mirrors key results to Drive if mounted."""

    def __init__(self, work_dir: Path, results_dir: Path, mirror_dir: Path | None) -> None:
        self.work_dir = work_dir
        self.results_dir = results_dir
        self.mirror_dir = mirror_dir
        self.t0 = time.time()
        self.status_path = results_dir / "run_status.json"
        self.completed_steps: list[str] = []
        self.latest_metrics: dict[str, Any] = {}
        existing = load_json_if_valid(self.status_path)
        if isinstance(existing, dict):
            self.completed_steps = list(existing.get("completed_steps", []))
            self.latest_metrics = dict(existing.get("latest_metrics", {}))

    def mirror_file(self, src_path: Path, rel_root: Path) -> None:
        if self.mirror_dir is None or not src_path.exists():
            return
        try:
            rel = src_path.relative_to(rel_root)
            dst = self.mirror_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_path, dst)
        except Exception as e:
            print(f"[Warn] Mirror failed for {src_path}: {e}", flush=True)

    def mirror_tree(self, src_dir: Path, sub_name: str) -> None:
        if self.mirror_dir is None or not src_dir.is_dir():
            return
        dst_root = self.mirror_dir / sub_name
        dst_root.mkdir(parents=True, exist_ok=True)
        for p in src_dir.rglob("*"):
            if p.is_file():
                rel = p.relative_to(src_dir)
                dst = dst_root / rel
                if dst.is_file() and dst.stat().st_size == p.stat().st_size:
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                try:
                    shutil.copy2(p, dst)
                except Exception as e:
                    print(f"[Warn] Mirror copy skipped for {p.name}: {e}", flush=True)

    def update(
        self,
        stage: str,
        step: str,
        state: str = "running",
        metrics: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        if state == "done" and step not in self.completed_steps:
            self.completed_steps.append(step)
        if metrics:
            self.latest_metrics.update(metrics)
        json_files = sorted(
            str(p.relative_to(self.results_dir))
            for p in self.results_dir.rglob("*.json")
            if p.name != "run_status.json"
        )
        payload: dict[str, Any] = {
            "schema_version": "iotj_colab_heartbeat_v1",
            "updated_utc": timestamp_utc(),
            "stage": stage,
            "current_step": step,
            "state": state,
            "elapsed_minutes": round((time.time() - self.t0) / 60.0, 2),
            "completed_steps": self.completed_steps,
            "n_result_jsons": len(json_files),
            "result_jsons_tail": json_files[-20:],
            "latest_metrics": self.latest_metrics,
        }
        if extra:
            payload.update(extra)
        atomic_write_json(self.status_path, payload)
        self.mirror_file(self.status_path, self.results_dir)


def _run_cmd(cmd: list[str], env: dict[str, str], dry_run: bool, label: str) -> None:
    cmd_str = " ".join(str(c) for c in cmd)
    print(f"\n>>> [{label}] {cmd_str}", flush=True)
    if dry_run:
        return
    subprocess.run(cmd, env=env, check=True)


def _download_with_resume(url: str, dst: Path, dry_run: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["curl", "-fSL", "-C", "-", "--retry", "4", "--retry-delay", "5", "-o", str(dst), url]
    print(f"[Fetch] {url} -> {dst}", flush=True)
    if dry_run:
        return
    subprocess.run(cmd, check=True)


def _sync_or_fetch_baselines_and_ckpts(
    drive_ws: Path | None,
    release_base: str,
    work_dir: Path,
    baselines_dir: Path,
    legacy_ckpts_dir: Path,
    seeds_needed: Sequence[int],
    dry_run: bool,
) -> None:
    """Resolve baselines & optional legacy checkpoints without requiring a private GitHub repo.

    Priority order:
      1. Google Drive / local workspace (`<drive_ws>/baselines`, `<drive_ws>/legacy_ckpts`).
      2. Pre-uploaded local archives inside `<work_dir>/release_cache/` or `<drive_ws>/`.
      3. Optional user-specified `--release-base` URL (if explicitly passed).
      4. Official public upstream repositories for missing baseline code (`dong03/MVSS-Net`,
         `SunnyHaze/IML-ViT`, `proteus1991/PSCC-Net`, `grip-unina/TruFor`).
    """
    cache_dir = work_dir / "release_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    baselines_dir.mkdir(parents=True, exist_ok=True)
    legacy_ckpts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Check Google Drive / mounted workspace first (copy to fast local SSD if present)
    if drive_ws is not None and drive_ws.is_dir():
        d_base = drive_ws / "baselines"
        if d_base.is_dir():
            for name in OFFICIAL_BASELINE_UPSTREAMS:
                src_b = d_base / name
                dst_b = baselines_dir / name
                if src_b.is_dir() and not dst_b.is_dir():
                    print(f"[Drive->Local] Copying baseline {name} from {src_b}", flush=True)
                    if not dry_run:
                        shutil.copytree(src_b, dst_b)
        d_ck = drive_ws / "legacy_ckpts"
        if d_ck.is_dir():
            for pt in sorted(d_ck.glob("*.pt")):
                dst_pt = legacy_ckpts_dir / pt.name
                if not dst_pt.is_file():
                    print(f"[Drive->Local] Linking/copying {pt.name}", flush=True)
                    if not dry_run:
                        shutil.copy2(pt, dst_pt)

    # 2. Check optional release archives (local cache OR explicitly supplied --release-base)
    if not (baselines_dir / "TruFor").is_dir() or not (baselines_dir / "IML-ViT").is_dir():
        arc = cache_dir / "baselines.tar.gz"
        if not arc.is_file() and drive_ws is not None and (drive_ws / "baselines.tar.gz").is_file():
            arc = drive_ws / "baselines.tar.gz"
        if not arc.is_file() and release_base:
            _download_with_resume(f"{release_base}/baselines.tar.gz", arc, dry_run)
        if arc.is_file() and not dry_run:
            print(f"[Extract] {arc} -> {work_dir}", flush=True)
            with tarfile.open(arc, "r:gz") as tf:
                tf.extractall(path=work_dir)

    for s in seeds_needed:
        sentinel = legacy_ckpts_dir / f"aaf_convnext_tiny_d60_s{s}.pt"
        if sentinel.is_file():
            continue
        arc = cache_dir / f"legacy_ckpts_s{s}.tar"
        if not arc.is_file() and drive_ws is not None and (drive_ws / f"legacy_ckpts_s{s}.tar").is_file():
            arc = drive_ws / f"legacy_ckpts_s{s}.tar"
        if not arc.is_file() and release_base:
            _download_with_resume(f"{release_base}/legacy_ckpts_s{s}.tar", arc, dry_run)
        if arc.is_file() and not dry_run:
            print(f"[Extract] {arc} -> {legacy_ckpts_dir}", flush=True)
            with tarfile.open(arc, "r:") as tf:
                tf.extractall(path=legacy_ckpts_dir)

    # 3. Fallback: auto-clone official upstream open-source baseline repos if still absent
    for name, repo_url in OFFICIAL_BASELINE_UPSTREAMS.items():
        dst_b = baselines_dir / name
        if dst_b.is_dir():
            continue
        print(f"[Upstream] Cloning official {name} from {repo_url} ...", flush=True)
        if not dry_run:
            subprocess.run(["git", "clone", "--depth", "1", repo_url, str(dst_b)], check=True)


def _fetch_clearwrist(work_dir: Path, full_train: bool, dry_run: bool) -> Path:
    """Download 16-bit ClearWrist Parquet shards via HuggingFace (with hf_transfer)."""
    cw_root = work_dir / "clearwrist"
    pq_dir = cw_root / "data"
    expected_min = 43 if full_train else 8
    if pq_dir.is_dir() and len(list(pq_dir.glob("*.parquet"))) >= expected_min:
        print(f"[Skip] ClearWrist parquet already present ({len(list(pq_dir.glob('*.parquet')))} shards)")
        return pq_dir

    patterns = (
        ["data/*.parquet"]
        if full_train
        else ["data/test-*.parquet", "data/validation-01000.parquet", "data/train-01000.parquet", "data/train-01001.parquet"]
    )
    print(f"[HF] Downloading Layered-Labs/clearwrist-pediatric-wrist-xray ({patterns}) ...", flush=True)
    if dry_run:
        return pq_dir
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    from huggingface_hub import snapshot_download

    pq_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id="Layered-Labs/clearwrist-pediatric-wrist-xray",
        repo_type="dataset",
        local_dir=str(cw_root),
        allow_patterns=patterns,
    )
    return pq_dir


def _reconstruct_gen_a_from_provenance(
    data_root: str,
    prov_src: Path,
    out_dir: Path,
    limit: int = 0,
    dry_run: bool = False,
) -> Path:
    """Build deterministic Gen-A held-out test composites matching `provenance_test.json`.

    Allows Colab to reconstruct the exact Gen-A held-out test images locally from HuggingFace
    ClearWrist test shards in ~30 seconds without uploading 2.2 GB of PNGs.
    """
    prov_dst = out_dir / "provenance.json"
    img_dir = out_dir / "images"
    msk_dir = out_dir / "masks"
    if prov_dst.is_file() and img_dir.is_dir():
        existing_n = len(list(img_dir.glob("*.png")))
        target_n = limit if limit > 0 else 2965
        if existing_n >= min(target_n, 2900):
            print(f"[Skip] Gen-A test set already materialized ({existing_n} images) at {out_dir}")
            return out_dir

    print(f"[Gen-A] Materializing Gen-A test composites into {out_dir} (limit={limit or 'ALL'}) ...", flush=True)
    if dry_run:
        return out_dir

    img_dir.mkdir(parents=True, exist_ok=True)
    msk_dir.mkdir(parents=True, exist_ok=True)

    pool = RadiographPool(data_root, splits=("test",))
    with open(prov_src, "r", encoding="utf-8") as fh:
        prov_all = json.load(fh)
    records = prov_all[:limit] if limit > 0 else prov_all

    def _alpha_blend_gen_a(dst: np.ndarray, patch: np.ndarray, box, blur: int = 17) -> np.ndarray:
        out = dst.astype(np.float32)
        x1, y1, x2, y2 = box
        m = np.zeros(dst.shape, np.float32)
        m[y1:y2, x1:x2] = 1.0
        m = cv2.GaussianBlur(m, (blur | 1, blur | 1), 0)[y1:y2, x1:x2]
        mixed = out[y1:y2, x1:x2] * (1.0 - m) + patch.astype(np.float32) * m
        lattice = np.unique(dst).astype(np.float32)
        out[y1:y2, x1:x2] = snap_to_lattice(np.clip(mixed, 0.0, 65535.0), lattice)
        return np.clip(out, 0, 65535).astype(np.uint16)

    kept: list[dict[str, Any]] = []
    for k, r in enumerate(records):
        name = r["out_name"]
        ip = img_dir / f"{name}.png"
        mp = msk_dir / f"{name}.png"
        if ip.is_file() and mp.is_file():
            kept.append(r)
            continue
        sh = r["src_shard"].replace(".parquet", "")
        idx = int(r["src_index"])
        img = pool.image(sh, idx)
        meta = pool.meta(sh, idx)
        h, w = img.shape
        box = tuple(int(v) for v in r["bbox_xyxy"])
        rng = random.Random(idx * 1315423911 + k)
        out_img = None
        if r["method"] == "copy-move":
            avoid = all_boxes_px(meta.get("bboxes") or [], w, h)
            donor = pick_donor_patch(img, box, avoid, rng)
            if donor is not None:
                patch = img[donor[1] : donor[3], donor[0] : donor[2]]
                patch = match_stats(patch, ring_of(img, box))
                out_img = _alpha_blend_gen_a(img, patch, box, blur=17)
        elif r["method"] == "splicing" and r.get("donor_shard") and r.get("donor_index") is not None:
            dsh = r["donor_shard"].replace(".parquet", "")
            didx = int(r["donor_index"])
            d_img = pool.image(dsh, didx)
            d_meta = pool.meta(dsh, didx)
            dh, dw = d_img.shape
            d_boxes = boxes_of(d_meta.get("bboxes") or [], FRACTURE, dw, dh)
            if d_boxes:
                d_box = d_boxes[0]
                patch = d_img[d_box[1] : d_box[3], d_box[0] : d_box[2]].astype(np.float32)
                patch = cv2.resize(patch, (box[2] - box[0], box[3] - box[1]), interpolation=cv2.INTER_LANCZOS4)
                patch = match_stats(patch, ring_of(img, box), scale_limit=1.15)
                out_img = _alpha_blend_gen_a(img, patch, box, blur=17)
        if out_img is None:
            continue
        msk = exact_mask(img, out_img, min_delta=1)
        cv2.imwrite(str(ip), out_img)
        cv2.imwrite(str(mp), msk)
        kept.append(r)

    atomic_write_json(prov_dst, kept)
    print(f"[Gen-A] Ready: {len(kept)} composites in {out_dir}", flush=True)
    return out_dir


def _extract_metric_row(eval_json_path: Path) -> dict[str, dict[str, Any]]:
    data = load_json_if_valid(eval_json_path)
    if not isinstance(data, dict):
        return {}
    out = {}
    for r in data.get("results", []):
        row = {
            "iou": round(float(r["pixel_iou"]), 4),
            "f1": round(float(r["pixel_f1"]), 4),
            "auc": round(float(r["image_auc"]), 4) if r.get("image_auc") is not None else None,
            "art_fpr": round(float(r["artifact_fpr"]), 6),
        }
        mr = r.get("matched_recall", {})
        if isinstance(mr, dict) and "recall95" in mr:
            row["mr95_art_fpr"] = round(float(mr["recall95"]["artifact_fpr"]), 6)
        if "ng_rm_telemetry" in r:
            row["ng_rm_telemetry"] = r["ng_rm_telemetry"]
        out[r["op"]] = row
    return out


def _print_pilot_table(summary: dict[str, Any]) -> None:
    print("\n" + "=" * 96)
    print(" PILOT SEED-0 COMPARISON SUMMARY (NG-AAF 2x2 vs Legacy AAF / Plain Binary)")
    print("=" * 96)
    hdr = f"{'Model':<26} {'GenA-Clean':>10} {'GenA-N50':>10} {'GenA-PACS2':>11} {'MR95-ArtFPR':>12} {'GenB-Pois':>10} {'GenC-LaMa':>10}"
    print(hdr)
    print("-" * len(hdr))
    for name, d in summary.get("models", {}).items():
        ga = d.get("gen_a", {})
        gb = d.get("gen_b", {})
        gc = d.get("gen_c_lama", {})
        c_iou = ga.get("none", {}).get("iou", float("nan"))
        n50 = ga.get("noise50", {}).get("iou", float("nan"))
        p2 = ga.get("pacs2", {}).get("iou", float("nan"))
        mr95 = ga.get("none", {}).get("mr95_art_fpr", float("nan"))
        gb_iou = gb.get("none", {}).get("iou", float("nan"))
        gc_iou = gc.get("none", {}).get("iou", float("nan"))
        print(
            f"{name:<26} {c_iou:>10.4f} {n50:>10.4f} {p2:>11.4f} {mr95:>12.6f} {gb_iou:>10.4f} {gc_iou:>10.4f}"
        )
    print("=" * 96 + "\n", flush=True)


def run_orchestrator(args: argparse.Namespace) -> None:
    work_dir = Path(args.work_dir).expanduser().resolve()
    results_dir = Path(args.results_dir).expanduser().resolve() if args.results_dir else (work_dir / "results_r1")
    ckpts_dir = work_dir / "ckpts_r1"
    baselines_dir = work_dir / "baselines"
    legacy_ckpts_dir = work_dir / "legacy_ckpts"
    bench_dir = work_dir / "hard_benchmarks"
    memmap_dir = work_dir / "memmap_xray"

    # Auto-detect Google Drive workspace & mirror mount
    drive_ws: Path | None = None
    if args.drive_workspace:
        drive_ws = Path(args.drive_workspace).expanduser().resolve()
    elif Path("/content/drive/MyDrive/IoTJ_R1_Workspace").is_dir():
        drive_ws = Path("/content/drive/MyDrive/IoTJ_R1_Workspace")

    mirror_dir: Path | None = None
    if args.mirror_dir:
        mirror_dir = Path(args.mirror_dir).expanduser().resolve()
    elif drive_ws is not None and drive_ws.is_dir():
        mirror_dir = drive_ws / "results_r1"
    elif Path("/content/drive/MyDrive").is_dir():
        mirror_dir = Path("/content/drive/MyDrive/IoTJ_R1_Results")

    for d in (work_dir, results_dir, results_dir / "evals", results_dir / "npz", results_dir / "external", ckpts_dir, bench_dir):
        d.mkdir(parents=True, exist_ok=True)
    if mirror_dir is not None:
        mirror_dir.mkdir(parents=True, exist_ok=True)

    rt = detect_runtime_info(args.device)
    device = torch.device(rt["device"])
    configure_cuda_perf(device)
    hw = auto_hw_profile(device)

    hb = HeartbeatManager(work_dir, results_dir, mirror_dir)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC_DIR)
    env["IOTJ_R1_BASELINES_ROOT"] = str(baselines_dir)
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    print(
        f"[Init] stage={args.stage} dry_run={args.dry_run} device={rt['device']} "
        f"gpu={rt['gpu_name']} vram={hw['vram_gb']}GB tier={hw['tier']} mirror={mirror_dir}",
        flush=True,
    )

    if args.stage == "all":
        stages = ["setup", "pilot_s0", "full_r1_wave_a", "full_r1_wave_b"]
    elif args.stage == "full_r1":
        stages = ["full_r1_wave_a", "full_r1_wave_b"]
    else:
        stages = [args.stage]

    # Shared paths
    gen_a_dir = bench_dir / "gen_a_test"
    gen_b_dir = bench_dir / "gen_b_poisson_test"
    gen_c_lama_dir = bench_dir / "gen_c_lama_test"
    gen_c_sd_dir = bench_dir / "gen_c_sd_test"
    gen_d_cte_dir = bench_dir / "gen_d_cte_jpeg85_test"
    op_cache_dir = work_dir / "op_cache"
    prefetch_w = "10" if hw["vram_gb"] >= 60 else "8"
    is_big = hw["vram_gb"] >= 60

    def _eval_helper(
        stage_name: str,
        bname: str,
        bdir: Path,
        tag: str,
        ckpt_p: str,
        cfg_ov: str,
        ops: str,
        win: int = 512,
        limit_override: int | None = None,
        export_npz: bool = False,
        out_prefix: str = "",
    ) -> None:
        if not args.dry_run and not (bdir / "provenance.json").is_file():
            print(f"[Skip] Missing benchmark provenance: {bdir}")
            return
        if not args.dry_run and ckpt_p and not Path(ckpt_p).is_file():
            print(f"[Skip] Missing checkpoint: {ckpt_p}")
            return
        pref = out_prefix or bname
        out_j = results_dir / "evals" / f"{pref}__{tag}.json"
        step_k = f"eval_{pref}_{tag}"
        hb.update(stage_name, step_k, "running")
        wb = (8 if is_big else 4) if ("trufor" in tag or "imlvit" in tag or (win == 512 and "psccnet" in tag)) else hw["window_batch"]
        eff_lim = (80 if args.fast else 0) if limit_override is None else (80 if args.fast else limit_override)
        n_boot = 200 if args.fast else 1000
        cmd = [
            sys.executable, str(SRC_DIR / "eval_full_r1.py"),
            "--data-root", _resolve_data_root(), "--eval-dir", str(bdir),
            "--baselines-root", str(baselines_dir),
            "--split", "test", "--ops", ops,
            "--limit", str(eff_lim),
            "--win", str(win), "--stride", str(int(win * 3 // 4)),
            "--window-batch", str(wb),
            "--prefetch-workers", prefetch_w,
            "--prefetch-backend", "process",
            "--op-cache-dir", str(op_cache_dir),
            "--n-boot", str(n_boot),
            "--out", str(out_j),
        ]
        if ckpt_p:
            cmd += ["--ckpt", ckpt_p]
        if cfg_ov:
            cmd += ["--config", cfg_ov]
        if export_npz:
            npz_p = results_dir / "npz" / f"{pref}__{tag}.npz"
            cmd += ["--export-npz", str(npz_p)]
        _run_cmd(cmd, env, args.dry_run, step_k)
        hb.mirror_file(out_j, results_dir)
        if export_npz:
            hb.mirror_file(results_dir / "npz" / f"{pref}__{tag}.npz", results_dir)
        hb.update(stage_name, step_k, "done")

    def _resolve_data_root() -> str:
        if (memmap_dir / "global_index.pkl").is_file():
            return str(memmap_dir)
        pq = work_dir / "clearwrist" / "data"
        return str(pq)

    # =========================================================================
    # STAGE 1: setup
    # =========================================================================
    if "setup" in stages:
        hb.update("setup", "resolve_baselines_and_ckpts", "running", extra={"runtime": rt, "hw_profile": hw})
        seeds_to_pull = [0, 1, 2] if not args.fast else [0]
        _sync_or_fetch_baselines_and_ckpts(
            drive_ws, args.release_base, work_dir, baselines_dir, legacy_ckpts_dir, seeds_to_pull, args.dry_run
        )
        hb.update("setup", "resolve_baselines_and_ckpts", "done")

        hb.update("setup", "fetch_clearwrist", "running")
        pq_dir = _fetch_clearwrist(work_dir, full_train=(not args.fast), dry_run=args.dry_run)
        hb.update("setup", "fetch_clearwrist", "done")

        # Decode fast local NVMe memmap if free disk >= 55 GB (or >= 12 GB in fast mode)
        hb.update("setup", "build_memmap", "running")
        free_gb = shutil.disk_usage(str(work_dir)).free / (1024 ** 3)
        if not args.dry_run and free_gb >= (12.0 if args.fast else 55.0):
            build_memmap_from_parquet(str(pq_dir), str(memmap_dir), splits=("train", "validation", "test"))
        hb.update("setup", "build_memmap", "done")

        # GPU Hardware Benchmark (H100 80 GB automatically includes 512px PSCC-Net)
        hb.update("setup", "gpu_hw_benchmark", "running")
        hw_out = results_dir / "hw_benchmark_gpu.json"
        if not hw_out.is_file():
            cfgs = "ng_aaf,aaf,binary_plain,convnext_bayar,mvssnet,imlvit,psccnet,trufor_ft"
            if hw["pscc_512_ok"]:
                cfgs += ",psccnet_512"
            _run_cmd(
                [
                    sys.executable, str(SRC_DIR / "benchmark_hw.py"),
                    "--configs", cfgs,
                    "--baselines-root", str(baselines_dir),
                    "--precisions", "fp32,auto",
                    "--window-batch", str(hw["window_batch"]),
                    "--warmup", "10",
                    "--repeats", "15" if args.fast else "60",
                    "--out", str(hw_out),
                ],
                env, args.dry_run, "gpu_hw_benchmark",
            )
            hb.mirror_file(hw_out, results_dir)
        hb.update("setup", "gpu_hw_benchmark", "done")

        # Materialize test benchmarks (Gen-A, Gen-B, Gen-C LaMa, Gen-D CTE)
        data_root = _resolve_data_root()
        hb.update("setup", "build_benchmarks", "running")
        prov_repo = REPO_ROOT / "data" / "provenance_test.json"
        if prov_repo.is_file():
            _reconstruct_gen_a_from_provenance(
                data_root, prov_repo, gen_a_dir, limit=120 if args.fast else 0, dry_run=args.dry_run
            )

        lim_b = 100 if args.fast else 600
        lim_lama = 60 if args.fast else 300
        lim_cte = 60 if args.fast else 300
        for label, g_type, out_d, lim, extra in [
            ("gen_b", "gen_b", gen_b_dir, lim_b, ["--poisson-engine", "poisson_fft", "--seed", "42"]),
            ("gen_c_lama", "gen_c", gen_c_lama_dir, lim_lama, ["--gen-c-backend", "lama", "--seed", "43"]),
            ("gen_d_cte", "gen_d_cte", gen_d_cte_dir, lim_cte, ["--pre-compress", "jpeg85", "--seed", "44"]),
        ]:
            _run_cmd(
                [
                    sys.executable, str(SRC_DIR / "hard_tamper_gen.py"),
                    "--data-root", data_root, "--out-dir", str(out_d),
                    "--generator", g_type, "--split", "test", "--limit", str(lim),
                ] + extra,
                env, args.dry_run, f"build_{label}",
            )
        hb.update("setup", "build_benchmarks", "done")

    # =========================================================================
    # STAGE 2: pilot_s0 (Seed-0 Verification Gate before full 3-seed expansion)
    # =========================================================================
    if "pilot_s0" in stages:
        data_root = _resolve_data_root()
        epochs = 2 if args.fast else 8
        steps = 80 if args.fast else 400
        workers = 6 if hw["vram_gb"] >= 60 else 2
        ep_tag = "" if epochs == 6 else f"_ep{epochs}"

        pilot_cfgs = ["ng_aaf", "ng_binary_plain", "ng_no_artifact", "ng_no_residual"]
        for cfg in pilot_cfgs:
            step_name = f"train_pilot_{cfg}_s0"
            hb.update("pilot_s0", step_name, "running")
            _run_cmd(
                [
                    sys.executable, str(SRC_DIR / "train_v2.py"),
                    "--config", cfg, "--backbone", "convnext_tiny",
                    "--data-root", data_root, "--out-dir", str(ckpts_dir),
                    "--crop", "512", "--batch", str(hw["train_batch"]), "--accum", str(hw["train_accum"]),
                    "--epochs", str(epochs), "--steps-per-epoch", str(steps),
                    "--lr", "3e-4", "--sched", "onecycle", "--aug-mode", "r1_robust",
                    "--train-gen", "freeform_alpha", "--seed", "0", "--workers", str(workers), "--resume",
                ],
                env, args.dry_run, step_name,
            )
            hb.mirror_tree(ckpts_dir, "ckpts_r1")
            hb.update("pilot_s0", step_name, "done")

        # Evaluate 4 new pilot models + 2 legacy controls (aaf_s0, binary_plain_s0)
        pilot_models: list[tuple[str, Path, bool]] = [
            (f"{cfg}_s0", ckpts_dir / f"{cfg}_convnext_tiny_r1_robust{ep_tag}_s0.pt", False)
            for cfg in pilot_cfgs
        ] + [
            ("legacy_aaf_s0", legacy_ckpts_dir / "aaf_convnext_tiny_d60_s0.pt", True),
            ("legacy_binary_plain_s0", legacy_ckpts_dir / "binary_plain_convnext_tiny_d60_s0.pt", True),
        ]

        pilot_eval_ops_a = "none,scale80,blur7,noise20,noise50,jp2_r10,dicom_bone,pacs1,pacs2"
        eval_limit = 80 if args.fast else 0
        n_boot = 200 if args.fast else 1000

        pilot_summary: dict[str, Any] = {
            "schema_version": "iotj_pilot_s0_summary_v1",
            "updated_utc": timestamp_utc(),
            "runtime": rt,
            "models": {},
        }

        for mname, ckpt_p, is_legacy in pilot_models:
            if not args.dry_run and not ckpt_p.is_file():
                print(f"[Warn] Skipping missing ckpt: {ckpt_p}")
                continue
            pilot_summary["models"][mname] = {}
            for bname, bdir, ops in [
                ("gen_a", gen_a_dir, pilot_eval_ops_a),
                ("gen_b", gen_b_dir, "none,noise50,jp2_r10,dicom_bone"),
                ("gen_c_lama", gen_c_lama_dir, "none,noise50"),
            ]:
                if not args.dry_run and not (bdir / "provenance.json").is_file():
                    continue
                step_name = f"eval_pilot_{bname}_{mname}"
                hb.update("pilot_s0", step_name, "running")
                out_j = results_dir / "evals" / f"{bname}__{mname}.json"
                cmd = [
                    sys.executable, str(SRC_DIR / "eval_full_r1.py"),
                    "--ckpt", str(ckpt_p), "--data-root", data_root, "--eval-dir", str(bdir),
                    "--baselines-root", str(baselines_dir),
                    "--split", "test", "--ops", ops,
                    "--limit", str(eval_limit),
                    "--win", "512", "--stride", "384",
                    "--window-batch", str(hw["window_batch"]),
                    "--prefetch-workers", "10" if hw["vram_gb"] >= 60 else "8",
                    "--prefetch-backend", "process",
                    "--op-cache-dir", str(work_dir / "op_cache"),
                    "--n-boot", str(n_boot),
                    "--out", str(out_j),
                ]
                if bname == "gen_a" and not is_legacy:
                    cmd += ["--export-npz", str(results_dir / "npz" / f"{bname}__{mname}.npz")]
                _run_cmd(cmd, env, args.dry_run, step_name)
                hb.mirror_file(out_j, results_dir)
                if not args.dry_run:
                    pilot_summary["models"][mname][bname] = _extract_metric_row(out_j)
                hb.update("pilot_s0", step_name, "done")

        pilot_sum_path = results_dir / "pilot_s0_summary.json"
        atomic_write_json(pilot_sum_path, pilot_summary)
        hb.mirror_file(pilot_sum_path, results_dir)
        if not args.dry_run:
            _print_pilot_table(pilot_summary)
        hb.update("pilot_s0", "pilot_s0_complete", "done", metrics={"pilot_summary": str(pilot_sum_path)})

    # =========================================================================
    # STAGE 3A: full_r1_wave_a (~3h: External CXR + Gen-C SD & Ext Ops + Seed-0 Controls/Long/TruFor)
    # =========================================================================
    if "full_r1_wave_a" in stages:
        data_root = _resolve_data_root()
        epochs = 2 if args.fast else 8
        steps = 80 if args.fast else 400
        long_ep = 3 if args.fast else 18
        long_steps = 60 if args.fast else 400
        workers = 6 if is_big else 2
        ep_tag = "" if epochs == 6 else f"_ep{epochs}"
        n_boot = 200 if args.fast else 1000
        long_dir = ckpts_dir / "baselines_long"
        ext_work = work_dir / "external_chest_xray"
        max_ext = 60 if args.fast else 400

        # A1. External Adult Chest X-Ray Validation (NIH ChestX-ray14, patient-disjoint donor audit)
        hb.update("full_r1_wave_a", "a1_ext_prepare", "running")
        for gen in ("gen_a", "gen_b"):
            _run_cmd(
                [
                    sys.executable, str(SRC_DIR / "external_dataset.py"),
                    "--action", "prepare", "--source", "hf_nih",
                    "--work-dir", str(ext_work), "--generator", gen,
                    "--max-images", str(max_ext),
                ],
                env, args.dry_run, f"a1_ext_prepare_{gen}",
            )
            audit_p = ext_work / f"tampered_{gen}" / "external_audit.json"
            if audit_p.is_file():
                dst_aud = results_dir / "external" / f"external_audit_{gen}.json"
                shutil.copy2(audit_p, dst_aud)
                hb.mirror_file(dst_aud, results_dir)
        hb.update("full_r1_wave_a", "a1_ext_prepare", "done")

        a1_ext_models = [
            ("ng_aaf_s0", str(ckpts_dir / f"ng_aaf_convnext_tiny_r1_robust{ep_tag}_s0.pt"), ""),
            ("ng_binary_plain_s0", str(ckpts_dir / f"ng_binary_plain_convnext_tiny_r1_robust{ep_tag}_s0.pt"), ""),
            ("legacy_aaf_s0", str(legacy_ckpts_dir / "aaf_convnext_tiny_d60_s0.pt"), ""),
            ("legacy_mvssnet_s0", str(legacy_ckpts_dir / "mvssnet_convnext_tiny_d60_s0.pt"), ""),
            ("legacy_imlvit_s0", str(legacy_ckpts_dir / "imlvit_convnext_tiny_d60_s0.pt"), ""),
            ("trufor_zeroshot", "", "trufor_zs"),
        ]
        for gen in ("gen_a", "gen_b"):
            for tag, ckpt_p, cfg_ov in a1_ext_models:
                if not args.dry_run and ckpt_p and not Path(ckpt_p).is_file():
                    continue
                step_k = f"a1_ext_{gen}_{tag}"
                hb.update("full_r1_wave_a", step_k, "running")
                out_j = results_dir / "external" / f"ext_{gen}__{tag}.json"
                cmd = [
                    sys.executable, str(SRC_DIR / "external_dataset.py"),
                    "--action", "evaluate", "--work-dir", str(ext_work), "--generator", gen,
                    "--baselines-root", str(baselines_dir),
                    "--ops", "none,noise50,jp2_r10,dicom_bone",
                    "--win", "512", "--stride", "384",
                    "--n-boot", str(n_boot), "--out", str(out_j),
                ]
                if ckpt_p:
                    cmd += ["--ckpt", ckpt_p]
                if cfg_ov:
                    cmd += ["--config", cfg_ov]
                _run_cmd(cmd, env, args.dry_run, step_k)
                hb.mirror_file(out_j, results_dir)
                hb.update("full_r1_wave_a", step_k, "done")

        # A2. Build Gen-C SD (150 pairs) + Extended Anti-Forensic & Cross-Generator Evals
        if not args.skip_sd:
            hb.update("full_r1_wave_a", "a2_build_gen_c_sd", "running")
            _run_cmd(
                [
                    sys.executable, str(SRC_DIR / "hard_tamper_gen.py"),
                    "--data-root", data_root, "--out-dir", str(gen_c_sd_dir),
                    "--generator", "gen_c", "--gen-c-backend", "sd_inpaint",
                    "--split", "test", "--limit", "30" if args.fast else "150", "--seed", "45",
                ],
                env, args.dry_run, "a2_build_gen_c_sd",
            )
            hb.update("full_r1_wave_a", "a2_build_gen_c_sd", "done")

        ext_ops_1200 = "jp2_r20,dicom_narrow,et_pgnoise,et_median3,dicom_pacs_jp2"
        for tag, ckpt_p in [
            ("ng_aaf_s0", str(ckpts_dir / f"ng_aaf_convnext_tiny_r1_robust{ep_tag}_s0.pt")),
            ("ng_binary_plain_s0", str(ckpts_dir / f"ng_binary_plain_convnext_tiny_r1_robust{ep_tag}_s0.pt")),
            ("legacy_aaf_s0", str(legacy_ckpts_dir / "aaf_convnext_tiny_d60_s0.pt")),
        ]:
            _eval_helper(
                "full_r1_wave_a", "gen_a", gen_a_dir, tag, ckpt_p, "",
                ext_ops_1200, win=512, limit_override=1200, out_prefix="gen_a_ext1200",
            )
            _eval_helper("full_r1_wave_a", "gen_d_cte", gen_d_cte_dir, tag, ckpt_p, "", "none,jpeg85,noise50")
            if not args.skip_sd:
                _eval_helper("full_r1_wave_a", "gen_c_sd", gen_c_sd_dir, tag, ckpt_p, "", "none,noise50")

        for tag, ckpt_p, cfg_ov, is_legacy_base in [
            ("legacy_mvssnet_s0", str(legacy_ckpts_dir / "mvssnet_convnext_tiny_d60_s0.pt"), "", True),
            ("legacy_imlvit_s0", str(legacy_ckpts_dir / "imlvit_convnext_tiny_d60_s0.pt"), "", True),
            ("trufor_zeroshot", "", "trufor_zs", False),
        ]:
            if is_legacy_base:
                _eval_helper("full_r1_wave_a", "gen_a", gen_a_dir, tag, ckpt_p, "", "jp2_r10,dicom_bone", out_prefix="gen_a_newops")
            else:
                _eval_helper("full_r1_wave_a", "gen_a", gen_a_dir, tag, "", cfg_ov, "none,scale80,blur7,noise50,pacs2", export_npz=True)
            _eval_helper("full_r1_wave_a", "gen_b", gen_b_dir, tag, ckpt_p, cfg_ov, "none,noise50")
            _eval_helper("full_r1_wave_a", "gen_c_lama", gen_c_lama_dir, tag, ckpt_p, cfg_ov, "none,noise50")
            if not args.skip_sd:
                _eval_helper("full_r1_wave_a", "gen_c_sd", gen_c_sd_dir, tag, ckpt_p, cfg_ov, "none,noise50")
            _eval_helper("full_r1_wave_a", "gen_d_cte", gen_d_cte_dir, tag, ckpt_p, cfg_ov, "none,noise50")

        # A3. Seed-0 Same-Backbone Controls (8ep) + 18-Epoch Long Baselines & TruFor-FT
        a3_trained: list[tuple[str, Path, int]] = []
        for cfg in ("convnext_bayar", "convnext_srm"):
            step_k = f"a3_train_{cfg}_s0"
            hb.update("full_r1_wave_a", step_k, "running")
            _run_cmd(
                [
                    sys.executable, str(SRC_DIR / "train_v2.py"),
                    "--config", cfg, "--backbone", "convnext_tiny",
                    "--data-root", data_root, "--out-dir", str(ckpts_dir),
                    "--crop", "512", "--batch", str(hw["train_batch"]), "--accum", str(hw["train_accum"]),
                    "--epochs", str(epochs), "--steps-per-epoch", str(steps),
                    "--lr", "3e-4", "--sched", "onecycle", "--aug-mode", "r1_robust",
                    "--train-gen", "freeform_alpha", "--seed", "0", "--workers", str(workers), "--resume",
                ],
                env, args.dry_run, step_k,
            )
            hb.mirror_tree(ckpts_dir, "ckpts_r1")
            hb.update("full_r1_wave_a", step_k, "done")
            a3_trained.append((f"{cfg}_s0", ckpts_dir / f"{cfg}_convnext_tiny_r1_robust{ep_tag}_s0.pt", 512))

        long_specs = [
            ("trufor_ft", 512, "1.5e-4", "cosine", 16 if is_big else 8, 1 if is_big else 2, ""),
            ("mvssnet", 512, "1e-4", "cosine", 16 if hw["vram_gb"] >= 20 else 8, 1 if hw["vram_gb"] >= 20 else 2, ""),
            ("imlvit", 512, "1e-4", "cosine", 16 if is_big else 8, 1 if is_big else 2, ""),
            ("psccnet", 256, "2e-4", "cosine", 16 if is_big else 8, 1 if is_big else 2, "_c256"),
        ]
        if hw["pscc_512_ok"]:
            long_specs.append(("psccnet", 512, "2e-4", "cosine", 8, 2, "_c512"))

        for cfg, crop, lr, sched, bs, acc, suf in long_specs:
            tag = f"{cfg}{suf}_long_ep{long_ep}_r1_s0"
            step_k = f"a3_train_{tag}"
            hb.update("full_r1_wave_a", step_k, "running")
            _run_cmd(
                [
                    sys.executable, str(SRC_DIR / "train_v2.py"),
                    "--config", cfg, "--data-root", data_root,
                    "--baselines-root", str(baselines_dir),
                    "--out-dir", str(long_dir), "--tag", tag,
                    "--crop", str(crop), "--batch", str(bs), "--accum", str(acc),
                    "--epochs", str(long_ep), "--steps-per-epoch", str(long_steps),
                    "--lr", lr, "--sched", sched, "--aug-mode", "r1_robust",
                    "--train-gen", "freeform_alpha",
                    "--seed", "0", "--workers", str(workers), "--resume",
                ],
                env, args.dry_run, step_k,
            )
            hb.mirror_tree(long_dir, "ckpts_r1/baselines_long")
            hb.update("full_r1_wave_a", step_k, "done")
            a3_trained.append((tag, long_dir / f"{tag}.pt", crop))

        core6_ops = "none,scale80,blur7,noise50,jp2_r10,pacs2"
        for tag, ckpt_p, win in a3_trained:
            _eval_helper("full_r1_wave_a", "gen_a", gen_a_dir, tag, str(ckpt_p), "", core6_ops, win=win, export_npz=True)
            _eval_helper("full_r1_wave_a", "gen_b", gen_b_dir, tag, str(ckpt_p), "", "none,noise50", win=win)
            _eval_helper("full_r1_wave_a", "gen_c_lama", gen_c_lama_dir, tag, str(ckpt_p), "", "none,noise50", win=win)
            if not args.skip_sd:
                _eval_helper("full_r1_wave_a", "gen_c_sd", gen_c_sd_dir, tag, str(ckpt_p), "", "none,noise50", win=win)
            _eval_helper("full_r1_wave_a", "gen_d_cte", gen_d_cte_dir, tag, str(ckpt_p), "", "none,noise50", win=win)

        # Follow-up NIH ChestX-ray14 external evaluation for newly trained trufor_ft_s0
        tf_ckpt = long_dir / f"trufor_ft_long_ep{long_ep}_r1_s0.pt"
        if args.dry_run or tf_ckpt.is_file():
            for gen in ("gen_a", "gen_b"):
                step_k = f"a3_ext_{gen}_trufor_ft_s0"
                hb.update("full_r1_wave_a", step_k, "running")
                out_j = results_dir / "external" / f"ext_{gen}__trufor_ft_s0.json"
                _run_cmd(
                    [
                        sys.executable, str(SRC_DIR / "external_dataset.py"),
                        "--action", "evaluate", "--work-dir", str(ext_work), "--generator", gen,
                        "--baselines-root", str(baselines_dir),
                        "--ckpt", str(tf_ckpt),
                        "--ops", "none,noise50,jp2_r10,dicom_bone",
                        "--win", "512", "--stride", "384",
                        "--n-boot", str(n_boot), "--out", str(out_j),
                    ],
                    env, args.dry_run, step_k,
                )
                hb.mirror_file(out_j, results_dir)
                hb.update("full_r1_wave_a", step_k, "done")

        # Sync & archive Wave A snapshot to Drive
        hb.update("full_r1_wave_a", "a4_sync_and_archive", "running")
        _run_cmd(
            [
                sys.executable, str(SRC_DIR / "sync_results_to_local.py"),
                "--results-dir", str(results_dir), "--out-dir", str(results_dir),
            ],
            env, args.dry_run, "a4_sync_results",
        )
        wave_a_tar = work_dir / "results_r1_wave_a.tar.gz"
        if not args.dry_run:
            with tarfile.open(wave_a_tar, "w:gz") as tf:
                tf.add(results_dir, arcname="results_r1")
            if mirror_dir is not None:
                hb.mirror_tree(results_dir, "")
                shutil.copy2(wave_a_tar, mirror_dir / wave_a_tar.name)
            print(f"[Wave A Done] Archive saved to {wave_a_tar} ({wave_a_tar.stat().st_size / 1048576:.1f} MB)")
        hb.update("full_r1_wave_a", "a4_sync_and_archive", "done", extra={"wave_a_archive": str(wave_a_tar)})

    # =========================================================================
    # STAGE 3B: full_r1_wave_b (~3.5h: Seeds 1-2 NG-AAF 2x2 + 7 Preprocessing/Geometry Ablations)
    # =========================================================================
    if "full_r1_wave_b" in stages:
        data_root = _resolve_data_root()
        epochs = 2 if args.fast else 8
        steps = 80 if args.fast else 400
        workers = 6 if is_big else 2
        ep_tag = "" if epochs == 6 else f"_ep{epochs}"
        core6_ops = "none,scale80,blur7,noise50,jp2_r10,pacs2"

        # B1. NG-AAF 2x2 Seeds 1 & 2 (8 models) + immediate evaluation
        b1_seeds = [1] if args.fast else [1, 2]
        for s in b1_seeds:
            for cfg in ("ng_aaf", "ng_binary_plain", "ng_no_artifact", "ng_no_residual"):
                step_k = f"b1_train_{cfg}_s{s}"
                hb.update("full_r1_wave_b", step_k, "running")
                _run_cmd(
                    [
                        sys.executable, str(SRC_DIR / "train_v2.py"),
                        "--config", cfg, "--backbone", "convnext_tiny",
                        "--data-root", data_root, "--out-dir", str(ckpts_dir),
                        "--crop", "512", "--batch", str(hw["train_batch"]), "--accum", str(hw["train_accum"]),
                        "--epochs", str(epochs), "--steps-per-epoch", str(steps),
                        "--lr", "3e-4", "--sched", "onecycle", "--aug-mode", "r1_robust",
                        "--train-gen", "freeform_alpha", "--seed", str(s), "--workers", str(workers), "--resume",
                    ],
                    env, args.dry_run, step_k,
                )
                hb.mirror_tree(ckpts_dir, "ckpts_r1")
                hb.update("full_r1_wave_b", step_k, "done")

                ckpt_p = ckpts_dir / f"{cfg}_convnext_tiny_r1_robust{ep_tag}_s{s}.pt"
                tag = f"{cfg}_s{s}"
                _eval_helper("full_r1_wave_b", "gen_a", gen_a_dir, tag, str(ckpt_p), "", core6_ops, export_npz=True)
                _eval_helper("full_r1_wave_b", "gen_b", gen_b_dir, tag, str(ckpt_p), "", "none,noise50")
                _eval_helper("full_r1_wave_b", "gen_c_lama", gen_c_lama_dir, tag, str(ckpt_p), "", "none,noise50")

        # B2. 7 Preprocessing / Sigma / Cast / Geometry Ablations (seed 0) + immediate evaluation
        preproc_dir = ckpts_dir / "preproc_ablations"
        preproc_jobs = [
            ("norm_zscore", ["--norm-mode", "zscore", "--hp-sigmas", "0.8,1.5", "--train-gen", "freeform_alpha"]),
            ("norm_minmax", ["--norm-mode", "minmax", "--hp-sigmas", "0.8,1.5", "--train-gen", "freeform_alpha"]),
            ("sigma_0.8", ["--norm-mode", "anscombe", "--hp-sigmas", "0.8", "--train-gen", "freeform_alpha"]),
            ("sigma_1.5", ["--norm-mode", "anscombe", "--hp-sigmas", "1.5", "--train-gen", "freeform_alpha"]),
            ("sigma_2.5", ["--norm-mode", "anscombe", "--hp-sigmas", "2.5", "--train-gen", "freeform_alpha"]),
            ("with_cast", ["--norm-mode", "anscombe", "--hp-sigmas", "0.8,1.5", "--include-cast", "--train-gen", "freeform_alpha"]),
            ("gen_a_only", ["--norm-mode", "anscombe", "--hp-sigmas", "0.8,1.5", "--train-gen", "gen_a"]),
        ]
        for ab_name, extra_args in preproc_jobs:
            ab_tag = f"ng_aaf_ab_{ab_name}_s0"
            step_k = f"b2_train_{ab_name}"
            hb.update("full_r1_wave_b", step_k, "running")
            _run_cmd(
                [
                    sys.executable, str(SRC_DIR / "train_v2.py"),
                    "--config", "ng_aaf", "--backbone", "convnext_tiny",
                    "--data-root", data_root, "--out-dir", str(preproc_dir),
                    "--tag", ab_tag,
                    "--crop", "512", "--batch", str(hw["train_batch"]), "--accum", str(hw["train_accum"]),
                    "--epochs", str(epochs), "--steps-per-epoch", str(steps),
                    "--lr", "3e-4", "--sched", "onecycle", "--aug-mode", "r1_robust",
                    "--seed", "0", "--workers", str(workers), "--resume",
                ] + extra_args,
                env, args.dry_run, step_k,
            )
            hb.mirror_tree(preproc_dir, "ckpts_r1/preproc_ablations")
            hb.update("full_r1_wave_b", step_k, "done")

            ckpt_p = preproc_dir / f"{ab_tag}.pt"
            _eval_helper("full_r1_wave_b", "gen_a", gen_a_dir, ab_tag, str(ckpt_p), "", "none,noise50,dicom_bone,pacs2")
            _eval_helper("full_r1_wave_b", "gen_b", gen_b_dir, ab_tag, str(ckpt_p), "", "none")
            _eval_helper("full_r1_wave_b", "gen_c_lama", gen_c_lama_dir, ab_tag, str(ckpt_p), "", "none,noise50")

        # B3. Final Sync & Complete Archive to Drive
        hb.update("full_r1_wave_b", "b3_sync_and_archive", "running")
        _run_cmd(
            [
                sys.executable, str(SRC_DIR / "sync_results_to_local.py"),
                "--results-dir", str(results_dir), "--out-dir", str(results_dir),
            ],
            env, args.dry_run, "b3_sync_results",
        )
        archive_path = work_dir / "results_r1_complete.tar.gz"
        if not args.dry_run:
            with tarfile.open(archive_path, "w:gz") as tf:
                tf.add(results_dir, arcname="results_r1")
            if mirror_dir is not None:
                hb.mirror_tree(results_dir, "")
                shutil.copy2(archive_path, mirror_dir / archive_path.name)
            print(f"[Wave B Done] Complete archive saved to {archive_path} ({archive_path.stat().st_size / 1048576:.1f} MB)")
        hb.update("full_r1_wave_b", "b3_sync_and_archive", "done", extra={"archive": str(archive_path)})

    print(f"\n[ALL REQUESTED STAGES FINISHED] stage={args.stage} | heartbeat={hb.status_path}", flush=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Automated Staged Colab H100/A100 Experiment Orchestrator")
    ap.add_argument(
        "--stage",
        default="setup",
        choices=["setup", "pilot_s0", "full_r1_wave_a", "full_r1_wave_b", "full_r1", "all"],
    )
    ap.add_argument("--work-dir", default="/content/work_r1", help="Fast local SSD working directory")
    ap.add_argument("--results-dir", default="", help="Output results dir (defaults to <work-dir>/results_r1)")
    ap.add_argument("--drive-workspace", default="", help="Optional Google Drive workspace dir (e.g. /content/drive/MyDrive/IoTJ_R1_Workspace)")
    ap.add_argument("--mirror-dir", default="", help="Optional Google Drive mirror directory")
    ap.add_argument("--release-base", default=DEFAULT_RELEASE_BASE, help="Optional release archive base URL")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--fast", action="store_true", help="Fast verification mode (reduced steps & sample caps)")
    ap.add_argument("--skip-sd", action="store_true", help="Skip Stable Diffusion Gen-C generation")
    ap.add_argument("--dry-run", action="store_true", help="Print planned commands & verify heartbeat without execution")
    return ap.parse_args(argv)


if __name__ == "__main__":
    run_orchestrator(parse_args())
