#!/usr/bin/env python3
"""Zero-Conflict Multi-GPU Parallel Shard Orchestrator (Worker-2 & Worker-3).

Enables 3-way parallel execution across independent Google Colab GPUs sharing one Drive
results root (`MyDrive/IoTJ_R1_Workspace/results_r1/`) with ZERO file collisions:

- Worker-1 (`run_all_colab_h100.py`):
    GPU hardware benchmark + NG-AAF 2x2 3-seed + ConvNeXt-Bayar/SRM + preprocessing ablations.
    Writes to `results_r1/evals/`, `results_r1/run_status.json`.

- Worker-2 (`--worker w2`):
    18-epoch long-schedule convergence baselines (MVSS-Net, IML-ViT, PSCC-Net 256px +
    512px on >=60 GB VRAM) + TruFor (zero-shot & fine-tuned), 3 seeds (seed 0 first,
    then seeds 1-2), evaluated on Clean/Noise50/PACS-2/JP2/DICOM/Gen-B/Gen-C + 512-bin NPZ.
    Writes exclusively to `results_r1/w2_baselines/` & `results_r1/run_status_w2.json`.

- Worker-3 (`--worker w3`):
    Test-only fast fetch (6 shards) + Hard benchmarks Gen-B (16-bit Poisson), Gen-C
    (LaMa + Stable Diffusion Inpainting), Gen-D (Compress-then-Edit JPEG85 & JP2) +
    all available legacy checkpoints (up to 24 .pt, progressive seed pickup if still uploading)
    + External adult chest X-ray validation (NIH ChestX-ray14, patient-disjoint donor audit).
    Writes exclusively to `results_r1/w3_hardbench_ext/` & `results_r1/run_status_w3.json`.

All three workers emit standard `iotj_r1_*` JSON schemas recursively aggregated by
`sync_results_to_local.py`.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Sequence

import torch

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_io import build_memmap_from_parquet  # noqa: E402
from paths_config import (  # noqa: E402
    atomic_write_json,
    auto_hw_profile,
    configure_cuda_perf,
    detect_runtime_info,
    load_json_if_valid,
    timestamp_utc,
)
from run_all_colab_h100 import (  # noqa: E402
    OFFICIAL_BASELINE_UPSTREAMS,
    _reconstruct_gen_a_from_provenance,
    _run_cmd,
)


class WorkerHeartbeat:
    """Independent per-worker atomic heartbeat & Drive mirror."""

    def __init__(self, worker_id: str, results_root: Path, sub_dir: Path, mirror_root: Path | None) -> None:
        self.worker_id = worker_id
        self.results_root = results_root
        self.sub_dir = sub_dir
        self.mirror_root = mirror_root
        self.t0 = time.time()
        self.status_path = results_root / f"run_status_{worker_id}.json"
        self.completed_steps: list[str] = []
        self.notes: dict[str, Any] = {}
        prev = load_json_if_valid(self.status_path)
        if isinstance(prev, dict):
            self.completed_steps = list(prev.get("completed_steps", []))
            self.notes = dict(prev.get("notes", {}))

    def mirror_file(self, src: Path) -> None:
        if self.mirror_root is None or not src.is_file():
            return
        try:
            rel = src.relative_to(self.results_root)
            dst = self.mirror_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        except Exception as e:
            print(f"[Warn] Mirror failed for {src}: {e}", flush=True)

    def mirror_subdir(self) -> None:
        if self.mirror_root is None or not self.sub_dir.is_dir():
            return
        for p in self.sub_dir.rglob("*"):
            if not p.is_file():
                continue
            rel = p.relative_to(self.results_root)
            dst = self.mirror_root / rel
            if dst.is_file() and dst.stat().st_size == p.stat().st_size:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                shutil.copy2(p, dst)
            except Exception as e:
                print(f"[Warn] Mirror skip {p.name}: {e}", flush=True)

    def update(self, step: str, state: str = "running", extra: dict[str, Any] | None = None) -> None:
        if state == "done" and step not in self.completed_steps:
            self.completed_steps.append(step)
        if extra:
            self.notes.update(extra)
        jsons = sorted(str(p.relative_to(self.results_root)) for p in self.sub_dir.rglob("*.json"))
        payload = {
            "schema_version": "iotj_colab_heartbeat_v1",
            "worker": self.worker_id,
            "updated_utc": timestamp_utc(),
            "current_step": step,
            "state": state,
            "elapsed_minutes": round((time.time() - self.t0) / 60.0, 2),
            "completed_steps": self.completed_steps,
            "n_result_jsons": len(jsons),
            "result_jsons_tail": jsons[-20:],
            "notes": self.notes,
        }
        atomic_write_json(self.status_path, payload)
        self.mirror_file(self.status_path)


def _locate_and_extract_baselines(drive_ws: Path | None, work_dir: Path, baselines_dir: Path, dry_run: bool) -> None:
    """Resolve baselines from Drive folder / Drive tar.gz / local cache / official upstream."""
    baselines_dir.mkdir(parents=True, exist_ok=True)
    if (baselines_dir / "TruFor").is_dir() and (baselines_dir / "IML-ViT").is_dir():
        print(f"[Skip] baselines ready at {baselines_dir}")
        return

    # 1. Search Drive workspace for unpacked folder or baselines.tar.gz
    if drive_ws is not None and drive_ws.is_dir():
        d_base = drive_ws / "baselines"
        if d_base.is_dir():
            for name in OFFICIAL_BASELINE_UPSTREAMS:
                src_b = d_base / name
                dst_b = baselines_dir / name
                if src_b.is_dir() and not dst_b.is_dir():
                    print(f"[Drive->Local] Copying baseline {name}")
                    if not dry_run:
                        shutil.copytree(src_b, dst_b)
        for cand_tar in (
            drive_ws / "baselines.tar.gz",
            drive_ws / "release_assets" / "baselines.tar.gz",
            drive_ws.parent / "release_assets" / "baselines.tar.gz",
        ):
            if cand_tar.is_file() and not (baselines_dir / "TruFor").is_dir():
                print(f"[Extract] {cand_tar} -> {work_dir}")
                if not dry_run:
                    with tarfile.open(cand_tar, "r:gz") as tf:
                        tf.extractall(path=work_dir)
                break

    # 2. Upstream official fallback for any still-missing repo
    for name, url in OFFICIAL_BASELINE_UPSTREAMS.items():
        dst_b = baselines_dir / name
        if not dst_b.is_dir():
            print(f"[Upstream] Cloning official {name} from {url}")
            if not dry_run:
                subprocess.run(["git", "clone", "--depth", "1", url, str(dst_b)], check=True)


def _sync_available_legacy_ckpts(
    drive_ws: Path | None, legacy_dir: Path, dry_run: bool
) -> list[int]:
    """Copy or extract any currently available legacy seed checkpoints (progressive pickup).

    Supports both unpacked `legacy_ckpts/*.pt` and tar archives `legacy_ckpts_s{0,1,2}.tar`.
    Never blocks if a later seed archive is still uploading to Drive.
    """
    legacy_dir.mkdir(parents=True, exist_ok=True)
    if drive_ws is not None and drive_ws.is_dir():
        d_ck = drive_ws / "legacy_ckpts"
        if d_ck.is_dir():
            for pt in sorted(d_ck.glob("*.pt")):
                dst = legacy_dir / pt.name
                if not dst.is_file() or dst.stat().st_size != pt.stat().st_size:
                    print(f"[Drive->Local] Copying {pt.name}")
                    if not dry_run:
                        shutil.copy2(pt, dst)
        for s in (0, 1, 2):
            if (legacy_dir / f"aaf_convnext_tiny_d60_s{s}.pt").is_file():
                continue
            for cand_tar in (
                drive_ws / f"legacy_ckpts_s{s}.tar",
                drive_ws / "release_assets" / f"legacy_ckpts_s{s}.tar",
                drive_ws.parent / "release_assets" / f"legacy_ckpts_s{s}.tar",
            ):
                if cand_tar.is_file() and cand_tar.stat().st_size > 100 * 1024 * 1024:
                    print(f"[Extract] {cand_tar} -> {legacy_dir}")
                    if not dry_run:
                        try:
                            with tarfile.open(cand_tar, "r:") as tf:
                                tf.extractall(path=legacy_dir)
                        except Exception as e:
                            print(f"[Warn] Tar {cand_tar.name} incomplete/still uploading ({e}); skipping for now")
                    break

    found_seeds = [
        s for s in (0, 1, 2)
        if any(legacy_dir.glob(f"*_s{s}.pt"))
    ]
    return found_seeds


def _fetch_clearwrist_shards(work_dir: Path, test_only: bool, fast: bool, dry_run: bool) -> Path:
    cw_root = work_dir / "clearwrist"
    pq_dir = cw_root / "data"
    if test_only:
        patterns = ["data/test-*.parquet"]
        min_cnt = 6
    elif fast:
        patterns = ["data/test-*.parquet", "data/validation-01000.parquet", "data/train-01000.parquet", "data/train-01001.parquet"]
        min_cnt = 9
    else:
        patterns = ["data/*.parquet"]
        min_cnt = 43

    if pq_dir.is_dir() and len(list(pq_dir.glob("*.parquet"))) >= min_cnt:
        print(f"[Skip] ClearWrist shards ready ({len(list(pq_dir.glob('*.parquet')))} files)")
        return pq_dir

    print(f"[HF] Fetching Layered-Labs/clearwrist-pediatric-wrist-xray ({patterns}) ...", flush=True)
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


# ---------------------------------------------------------------------------
# WORKER 2: Long-Schedule Baselines (18ep) + TruFor (Zero-Shot & Fine-Tuned)
# ---------------------------------------------------------------------------


def run_worker_2(
    work_dir: Path,
    results_root: Path,
    mirror_root: Path | None,
    drive_ws: Path | None,
    hw: dict[str, Any],
    rt: dict[str, Any],
    env: dict[str, str],
    fast: bool,
    dry_run: bool,
) -> None:
    sub = results_root / "w2_baselines"
    ckpts_out = sub / "ckpts"
    evals_out = sub / "evals"
    npz_out = sub / "npz"
    for d in (sub, ckpts_out, evals_out, npz_out):
        d.mkdir(parents=True, exist_ok=True)

    hb = WorkerHeartbeat("w2", results_root, sub, mirror_root)
    baselines_dir = work_dir / "baselines"
    bench_dir = work_dir / "hard_benchmarks"
    memmap_dir = work_dir / "memmap_xray"

    hb.update("setup_baselines_and_data", "running", extra={"runtime": rt, "hw_profile": hw})
    _locate_and_extract_baselines(drive_ws, work_dir, baselines_dir, dry_run)
    pq_dir = _fetch_clearwrist_shards(work_dir, test_only=False, fast=fast, dry_run=dry_run)

    free_gb = shutil.disk_usage(str(work_dir)).free / (1024 ** 3)
    if not dry_run and free_gb >= (12.0 if fast else 55.0):
        data_root = build_memmap_from_parquet(str(pq_dir), str(memmap_dir), splits=("train", "validation", "test"))
    else:
        data_root = str(pq_dir)
    hb.update("setup_baselines_and_data", "done")

    # Local evaluation benchmarks (Gen-A, Gen-B, Gen-C LaMa) on Worker-2's own NVMe
    gen_a_dir = bench_dir / "gen_a_test"
    gen_b_dir = bench_dir / "gen_b_poisson_test"
    gen_c_lama_dir = bench_dir / "gen_c_lama_test"
    hb.update("build_local_eval_benches", "running")
    prov_repo = REPO_ROOT / "data" / "provenance_test.json"
    if prov_repo.is_file():
        _reconstruct_gen_a_from_provenance(data_root, prov_repo, gen_a_dir, limit=120 if fast else 0, dry_run=dry_run)
    _run_cmd(
        [
            sys.executable, str(SRC_DIR / "hard_tamper_gen.py"),
            "--data-root", data_root, "--out-dir", str(gen_b_dir),
            "--generator", "gen_b", "--split", "test", "--limit", "100" if fast else "600",
            "--poisson-engine", "poisson_fft", "--seed", "42",
        ],
        env, dry_run, "w2_build_gen_b",
    )
    _run_cmd(
        [
            sys.executable, str(SRC_DIR / "hard_tamper_gen.py"),
            "--data-root", data_root, "--out-dir", str(gen_c_lama_dir),
            "--generator", "gen_c", "--gen-c-backend", "lama",
            "--split", "test", "--limit", "60" if fast else "300", "--seed", "43",
        ],
        env, dry_run, "w2_build_gen_c_lama",
    )
    hb.update("build_local_eval_benches", "done")

    eval_limit = 80 if fast else 0
    n_boot = 200 if fast else 1000
    full_ops_a = "none,scale80,blur7,jpeg50,noise20,noise50,jp2_r10,dicom_bone,pacs1,pacs2"
    ops_b = "none,noise50,jp2_r10,dicom_bone"
    ops_c = "none,noise50"

    def _eval_model(tag: str, ckpt_p: str, cfg_ov: str, win: int) -> None:
        stride = int(win * 3 // 4)
        wb = (8 if hw["vram_gb"] >= 60 else 4) if ("trufor" in tag or "imlvit" in tag or (win == 512 and "psccnet" in tag)) else hw["window_batch"]
        for bname, bdir, ops in [
            ("gen_a", gen_a_dir, full_ops_a),
            ("gen_b", gen_b_dir, ops_b),
            ("gen_c_lama", gen_c_lama_dir, ops_c),
        ]:
            if not dry_run and not (bdir / "provenance.json").is_file():
                continue
            out_j = evals_out / f"{bname}__{tag}.json"
            cmd = [
                sys.executable, str(SRC_DIR / "eval_full_r1.py"),
                "--data-root", data_root, "--eval-dir", str(bdir),
                "--baselines-root", str(baselines_dir),
                "--split", "test", "--ops", ops,
                "--limit", str(eval_limit),
                "--win", str(win), "--stride", str(stride),
                "--window-batch", str(wb), "--prefetch-workers", "10" if hw["vram_gb"] >= 60 else "8", "--prefetch-backend", "process", "--op-cache-dir", str(work_dir / "op_cache"), "--n-boot", str(n_boot),
                "--out", str(out_j),
            ]
            if ckpt_p:
                cmd += ["--ckpt", ckpt_p]
            if cfg_ov:
                cmd += ["--config", cfg_ov]
            if bname == "gen_a":
                cmd += ["--export-npz", str(npz_out / f"{bname}__{tag}.npz")]
            _run_cmd(cmd, env, dry_run, f"w2_eval_{bname}_{tag}")
            hb.mirror_file(out_j)
            if bname == "gen_a":
                hb.mirror_file(npz_out / f"{bname}__{tag}.npz")

    # 1. TruFor Zero-Shot immediately first (fast high-value baseline)
    hb.update("eval_trufor_zeroshot", "running")
    _eval_model("trufor_zeroshot", "", "trufor_zs", 512)
    hb.update("eval_trufor_zeroshot", "done")

    # 2. Long-schedule 18-epoch baselines + TruFor Fine-Tune (seed 0 FIRST, then seeds 1-2!)
    long_ep = 3 if fast else 18
    long_steps = 60 if fast else 400
    workers = 6 if hw["vram_gb"] >= 60 else 2
    is_big = hw["vram_gb"] >= 60

    baseline_specs = [
        ("trufor_ft", 512, "1.5e-4", "cosine", 16 if is_big else 8, 1 if is_big else 2, ""),
        ("mvssnet", 512, "1e-4", "cosine", 16 if hw["vram_gb"] >= 20 else 8, 1 if hw["vram_gb"] >= 20 else 2, ""),
        ("imlvit", 512, "1e-4", "cosine", 16 if is_big else 8, 1 if is_big else 2, ""),
        ("psccnet", 256, "2e-4", "cosine", 16 if is_big else 8, 1 if is_big else 2, "_c256"),
    ]
    if hw["pscc_512_ok"]:
        baseline_specs.append(("psccnet", 512, "2e-4", "cosine", 8, 2, "_c512"))

    seed_order = [0] if fast else [0, 1, 2]
    for s in seed_order:
        for cfg, crop, lr, sched, bs, acc, suf in baseline_specs:
            tag = f"{cfg}{suf}_long_ep{long_ep}_r1_s{s}"
            step_t = f"train_{tag}"
            hb.update(step_t, "running")
            _run_cmd(
                [
                    sys.executable, str(SRC_DIR / "train_v2.py"),
                    "--config", cfg, "--data-root", data_root,
                    "--baselines-root", str(baselines_dir),
                    "--out-dir", str(ckpts_out), "--tag", tag,
                    "--crop", str(crop), "--batch", str(bs), "--accum", str(acc),
                    "--epochs", str(long_ep), "--steps-per-epoch", str(long_steps),
                    "--lr", lr, "--sched", sched, "--aug-mode", "r1_robust",
                    "--train-gen", "freeform_alpha",
                    "--seed", str(s), "--workers", str(workers), "--resume",
                ],
                env, dry_run, f"w2_{step_t}",
            )
            hb.mirror_subdir()
            hb.update(step_t, "done")

            step_e = f"eval_{tag}"
            hb.update(step_e, "running")
            _eval_model(tag, str(ckpts_out / f"{tag}.pt"), "", crop)
            hb.update(step_e, "done")

    hb.mirror_subdir()
    hb.update("worker2_all_done", "done")
    print("[Worker-2 DONE] All long-schedule baselines & TruFor evaluations mirrored to Drive.", flush=True)


# ---------------------------------------------------------------------------
# WORKER 3: Hard Cross-Generator Benchmarks + Legacy 24 Ckpts + External Chest X-Ray
# ---------------------------------------------------------------------------


def run_worker_3(
    work_dir: Path,
    results_root: Path,
    mirror_root: Path | None,
    drive_ws: Path | None,
    hw: dict[str, Any],
    rt: dict[str, Any],
    env: dict[str, str],
    fast: bool,
    skip_sd: bool,
    dry_run: bool,
) -> None:
    sub = results_root / "w3_hardbench_ext"
    evals_out = sub / "evals"
    ext_out = sub / "external"
    meta_out = sub / "benchmarks_meta"
    for d in (sub, evals_out, ext_out, meta_out):
        d.mkdir(parents=True, exist_ok=True)

    hb = WorkerHeartbeat("w3", results_root, sub, mirror_root)
    baselines_dir = work_dir / "baselines"
    legacy_dir = work_dir / "legacy_ckpts"
    bench_dir = work_dir / "hard_benchmarks"

    hb.update("setup_test_shards_and_baselines", "running", extra={"runtime": rt, "hw_profile": hw})
    _locate_and_extract_baselines(drive_ws, work_dir, baselines_dir, dry_run)
    # Test-only fast fetch: only 6 test shards (~3.1 GB, downloads in seconds!)
    pq_dir = _fetch_clearwrist_shards(work_dir, test_only=True, fast=fast, dry_run=dry_run)
    data_root = str(pq_dir)
    found_seeds = _sync_available_legacy_ckpts(drive_ws, legacy_dir, dry_run)
    hb.update("setup_test_shards_and_baselines", "done", extra={"initial_legacy_seeds": found_seeds})

    # 1. Build ALL hard cross-generator benchmarks (Gen-A, Gen-B, Gen-C LaMa, Gen-C SD, Gen-D CTE JPEG85 & JP2)
    gen_a_dir = bench_dir / "gen_a_test"
    gen_b_dir = bench_dir / "gen_b_poisson_test"
    gen_c_lama_dir = bench_dir / "gen_c_lama_test"
    gen_c_sd_dir = bench_dir / "gen_c_sd_test"
    gen_d_cte_jpg_dir = bench_dir / "gen_d_cte_jpeg85_test"
    gen_d_cte_jp2_dir = bench_dir / "gen_d_cte_jp2_test"

    hb.update("build_hard_benchmarks", "running")
    prov_repo = REPO_ROOT / "data" / "provenance_test.json"
    if prov_repo.is_file():
        _reconstruct_gen_a_from_provenance(data_root, prov_repo, gen_a_dir, limit=120 if fast else 0, dry_run=dry_run)

    gen_jobs = [
        ("gen_b", "gen_b", gen_b_dir, 100 if fast else 600, ["--poisson-engine", "poisson_fft", "--seed", "42"]),
        ("gen_c_lama", "gen_c", gen_c_lama_dir, 60 if fast else 300, ["--gen-c-backend", "lama", "--seed", "43"]),
        ("gen_d_cte_jpeg85", "gen_d_cte", gen_d_cte_jpg_dir, 60 if fast else 300, ["--pre-compress", "jpeg85", "--seed", "44"]),
        ("gen_d_cte_jp2", "gen_d_cte", gen_d_cte_jp2_dir, 60 if fast else 300, ["--pre-compress", "jp2_r10", "--seed", "46"]),
    ]
    if not skip_sd:
        gen_jobs.append(("gen_c_sd", "gen_c", gen_c_sd_dir, 30 if fast else 150, ["--gen-c-backend", "sd_inpaint", "--seed", "45"]))

    for label, g_type, out_d, lim, extra in gen_jobs:
        _run_cmd(
            [
                sys.executable, str(SRC_DIR / "hard_tamper_gen.py"),
                "--data-root", data_root, "--out-dir", str(out_d),
                "--generator", g_type, "--split", "test", "--limit", str(lim),
            ] + extra,
            env, dry_run, f"w3_build_{label}",
        )
        # Archive lightweight provenance & audit summaries to Drive
        for mfile in ("audit_summary.json", "provenance.json"):
            src_m = out_d / mfile
            if src_m.is_file():
                shutil.copy2(src_m, meta_out / f"{label}_{mfile}")
    hb.mirror_subdir()
    hb.update("build_hard_benchmarks", "done")

    # 2. Evaluate all arrived legacy checkpoints (progressive pickup across 2 passes)
    eval_limit = 80 if fast else 0
    n_boot = 200 if fast else 1000
    # Legacy 6 models already have 18 original ops in local sweep/*.npz -> run ONLY new medical/anti-forensic ops on Gen-A!
    new_med_ops = "jp2_r10,jp2_r20,dicom_bone,dicom_narrow,et_pgnoise,et_median3,et_bilateral,dicom_pacs_jp2"
    bench_list = [
        ("gen_a_newops", gen_a_dir, new_med_ops),
        ("gen_b", gen_b_dir, "none,noise20,noise50,jp2_r10,dicom_bone,et_blur15,dicom_pacs_jp2"),
        ("gen_c_lama", gen_c_lama_dir, "none,noise50,jp2_r10,dicom_bone"),
        ("gen_d_cte_jpeg85", gen_d_cte_jpg_dir, "none,jpeg85,noise50"),
        ("gen_d_cte_jp2", gen_d_cte_jp2_dir, "none,jp2_r10,noise50"),
    ]
    if not skip_sd:
        bench_list.append(("gen_c_sd", gen_c_sd_dir, "none,noise50,jp2_r10"))

    legacy_specs = [
        ("aaf_convnext_tiny_d60", 512),
        ("binary_plain_convnext_tiny_d60", 512),
        ("no_artifact_convnext_tiny_d60", 512),
        ("no_residual_convnext_tiny_d60", 512),
        ("mvssnet_convnext_tiny_d60", 512),
        ("imlvit_convnext_tiny_d60", 512),
        ("psccnet_convnext_tiny_c256_d60", 256),
        ("aaf_convnext_tiny_c256_d60", 256),
    ]

    evaluated_seeds: set[int] = set()

    def _run_legacy_for_seeds(seeds_to_run: list[int]) -> None:
        for s in seeds_to_run:
            if s in evaluated_seeds:
                continue
            for pat, win in legacy_specs:
                ckpt_p = legacy_dir / f"{pat}_s{s}.pt"
                if not dry_run and not ckpt_p.is_file():
                    continue
                tag = f"legacy_{pat}_s{s}"
                wb = (8 if hw["vram_gb"] >= 60 else 4) if "imlvit" in pat else hw["window_batch"]
                for bname, bdir, ops in bench_list:
                    if not dry_run and not (bdir / "provenance.json").is_file():
                        continue
                    out_j = evals_out / f"{bname}__{tag}.json"
                    step_k = f"eval_{bname}_{tag}"
                    hb.update(step_k, "running")
                    _run_cmd(
                        [
                            sys.executable, str(SRC_DIR / "eval_full_r1.py"),
                            "--ckpt", str(ckpt_p), "--data-root", data_root, "--eval-dir", str(bdir),
                            "--baselines-root", str(baselines_dir),
                            "--split", "test", "--ops", ops,
                            "--limit", str(eval_limit),
                            "--win", str(win), "--stride", str(int(win * 3 // 4)),
                            "--window-batch", str(wb), "--prefetch-workers", "10" if hw["vram_gb"] >= 60 else "8", "--prefetch-backend", "process", "--op-cache-dir", str(work_dir / "op_cache"), "--n-boot", str(n_boot),
                            "--out", str(out_j),
                        ],
                        env, dry_run, f"w3_{step_k}",
                    )
                    hb.mirror_file(out_j)
                    hb.update(step_k, "done")
            evaluated_seeds.add(s)

    seeds_pass1 = [0] if (dry_run and not found_seeds) else found_seeds
    _run_legacy_for_seeds(seeds_pass1)

    # 3. External Adult Chest X-Ray Validation (NIH ChestX-ray14, patient-disjoint donor audit)
    hb.update("external_chest_xray", "running")
    ext_work = work_dir / "external_chest_xray"
    max_ext = 60 if fast else 400
    for gen in ("gen_a", "gen_b"):
        _run_cmd(
            [
                sys.executable, str(SRC_DIR / "external_dataset.py"),
                "--action", "prepare", "--source", "hf_nih",
                "--work-dir", str(ext_work), "--generator", gen,
                "--max-images", str(max_ext),
            ],
            env, dry_run, f"w3_ext_prepare_{gen}",
        )
        aud = ext_work / f"tampered_{gen}" / "external_audit.json"
        if aud.is_file():
            shutil.copy2(aud, ext_out / f"external_audit_{gen}.json")
            hb.mirror_file(ext_out / f"external_audit_{gen}.json")

    # Collect available models for external zero-shot eval (legacy + TruFor ZS + any new NG-AAF on Drive!)
    ext_models: list[tuple[str, str, str, int]] = [
        ("trufor_zeroshot", "", "trufor_zs", 512),
    ]
    for pat, win in [
        ("aaf_convnext_tiny_d60_s0", 512),
        ("binary_plain_convnext_tiny_d60_s0", 512),
        ("mvssnet_convnext_tiny_d60_s0", 512),
        ("imlvit_convnext_tiny_d60_s0", 512),
        ("psccnet_convnext_tiny_c256_d60_s0", 256),
    ]:
        p = legacy_dir / f"{pat}.pt"
        if dry_run or p.is_file():
            ext_models.append((f"legacy_{pat}", str(p), "", win))

    # Opportunistically include new NG-AAF / TruFor-FT checkpoints if Worker-1/2 already mirrored them to Drive
    if mirror_root is not None:
        for cand_glob in (
            mirror_root.parent / "ckpts_r1" / "ng_aaf_*_s0.pt",
            mirror_root / "ckpts_r1" / "ng_aaf_*_s0.pt",
            mirror_root / "w2_baselines" / "ckpts" / "trufor_ft_*_s0.pt",
        ):
            for p in sorted(cand_glob.parent.glob(cand_glob.name)) if cand_glob.parent.is_dir() else []:
                ext_models.append((p.stem, str(p), "", 512))

    for gen in ("gen_a", "gen_b"):
        for tag, ckpt_p, cfg_ov, win in ext_models:
            out_j = ext_out / f"ext_{gen}__{tag}.json"
            cmd = [
                sys.executable, str(SRC_DIR / "external_dataset.py"),
                "--action", "evaluate", "--work-dir", str(ext_work), "--generator", gen,
                "--baselines-root", str(baselines_dir),
                "--ops", "none,noise50,jp2_r10,dicom_bone",
                "--win", str(win), "--stride", str(int(win * 3 // 4)),
                "--n-boot", str(n_boot), "--out", str(out_j),
            ]
            if ckpt_p:
                cmd += ["--ckpt", ckpt_p]
            if cfg_ov:
                cmd += ["--config", cfg_ov]
            _run_cmd(cmd, env, dry_run, f"w3_ext_{gen}_{tag}")
            hb.mirror_file(out_j)
    hb.update("external_chest_xray", "done")

    # 4. Second progressive check for any newly arrived legacy seed tars (e.g., s1/s2 finished uploading!)
    if not fast:
        new_seeds = [s for s in _sync_available_legacy_ckpts(drive_ws, legacy_dir, dry_run) if s not in evaluated_seeds]
        if new_seeds:
            print(f"[Progressive Pickup] Newly arrived legacy seeds detected: {new_seeds}", flush=True)
            _run_legacy_for_seeds(new_seeds)

    hb.mirror_subdir()
    hb.update("worker3_all_done", "done", extra={"evaluated_legacy_seeds": sorted(evaluated_seeds)})
    print("[Worker-3 DONE] Hard benchmarks, legacy evaluations & external CXR validation mirrored to Drive.", flush=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Parallel Colab GPU Worker Shards (Worker-2 & Worker-3)")
    ap.add_argument("--worker", required=True, choices=["w2", "w3"])
    ap.add_argument("--work-dir", default="", help="Fast local SSD working dir (defaults to /content/work_<worker>)")
    ap.add_argument("--drive-workspace", default="", help="Google Drive workspace dir (default auto-detect MyDrive/IoTJ_R1_Workspace)")
    ap.add_argument("--results-root", default="", help="Local results root (defaults to <work-dir>/results_r1)")
    ap.add_argument("--mirror-root", default="", help="Drive mirror results root (defaults to <drive-workspace>/results_r1)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--skip-sd", action="store_true", help="Worker-3: skip Stable Diffusion Gen-C")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args(argv)


def main() -> None:
    args = parse_args()
    work_dir = Path(args.work_dir or f"/content/work_{args.worker}").expanduser().resolve()
    results_root = Path(args.results_root).expanduser().resolve() if args.results_root else (work_dir / "results_r1")

    drive_ws: Path | None = None
    if args.drive_workspace:
        drive_ws = Path(args.drive_workspace).expanduser().resolve()
    elif Path("/content/drive/MyDrive/IoTJ_R1_Workspace").is_dir():
        drive_ws = Path("/content/drive/MyDrive/IoTJ_R1_Workspace")

    mirror_root: Path | None = None
    if args.mirror_root:
        mirror_root = Path(args.mirror_root).expanduser().resolve()
    elif drive_ws is not None and drive_ws.is_dir():
        mirror_root = drive_ws / "results_r1"
    elif Path("/content/drive/MyDrive").is_dir():
        mirror_root = Path("/content/drive/MyDrive/IoTJ_R1_Results")

    work_dir.mkdir(parents=True, exist_ok=True)
    results_root.mkdir(parents=True, exist_ok=True)
    if mirror_root is not None:
        mirror_root.mkdir(parents=True, exist_ok=True)

    rt = detect_runtime_info(args.device)
    device = torch.device(rt["device"])
    configure_cuda_perf(device)
    hw = auto_hw_profile(device)

    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC_DIR)
    env["IOTJ_R1_BASELINES_ROOT"] = str(work_dir / "baselines")
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    print(
        f"[Worker-{args.worker.upper()}] device={rt['device']} gpu={rt['gpu_name']} "
        f"vram={hw['vram_gb']}GB drive_ws={drive_ws} mirror={mirror_root}",
        flush=True,
    )

    if args.worker == "w2":
        run_worker_2(work_dir, results_root, mirror_root, drive_ws, hw, rt, env, args.fast, args.dry_run)
    else:
        run_worker_3(work_dir, results_root, mirror_root, drive_ws, hw, rt, env, args.fast, args.skip_sd, args.dry_run)


if __name__ == "__main__":
    main()
