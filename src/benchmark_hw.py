#!/usr/bin/env python3
"""Representative Hardware Latency, Peak Memory, and Study-Throughput Benchmark.

Measures practical IoMT gateway and archive-ingestion operational footprint:
- Measures real wall-clock / CUDA-Event latency (ms), peak GPU memory (MB), and end-to-end
  radiograph study throughput (studies/s) across:
    * Single sliding window (512x512, or 256x256 for PSCC-Net)
    * Median test radiograph (550x1006 px -> 6 overlapping 512x512 windows @ stride 384)
    * Maximum test radiograph (16 overlapping 512x512 windows @ stride 384)
- Compares FP32 vs. mixed precision (FP16 on T4, BF16 on L4/A100) across NG-AAF, legacy AAF,
  binary_plain, ConvNeXt-Bayar/SRM, MVSS-Net, IML-ViT, PSCC-Net, and TruFor.
"""
from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np
import torch

from baselines_v2 import build_any_model
from data_io import sliding_logits_v2
from model_v2 import count_params_m
from paths_config import (
    atomic_write_json,
    autocast_ctx,
    configure_cuda_perf,
    detect_runtime_info,
    select_amp_policy,
    timestamp_utc,
)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def _time_single_window(
    model: torch.nn.Module,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    win: int,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    x = torch.randn(1, 1, win, win, device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for _ in range(warmup):
        with autocast_ctx(device, amp_dtype):
            _ = model(x)
    _sync(device)

    times_ms: list[float] = []
    if device.type == "cuda":
        for _ in range(repeats):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            with autocast_ctx(device, amp_dtype):
                _ = model(x)
            end.record()
            torch.cuda.synchronize(device)
            times_ms.append(float(start.elapsed_time(end)))
        peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
    else:
        for _ in range(repeats):
            t0 = time.perf_counter()
            _ = model(x)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        peak_mb = None

    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "win": win,
        "mean_ms": round(float(arr.mean()), 3),
        "std_ms": round(float(arr.std()), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "peak_vram_mb": peak_mb,
    }


@torch.no_grad()
def _time_whole_radiograph(
    model: torch.nn.Module,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    img_hw: tuple[int, int],
    win: int,
    stride: int,
    window_batch: int,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    h, w = img_hw
    x = torch.randn(1, 1, h, w, device=device)
    n_cls = getattr(model, "n_cls", 2)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for _ in range(warmup):
        _ = sliding_logits_v2(
            model, x, device=device, win=win, stride=stride,
            amp_dtype=amp_dtype, n_cls=n_cls, window_batch=window_batch,
        )
    _sync(device)

    times_ms: list[float] = []
    for _ in range(repeats):
        if device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            _ = sliding_logits_v2(
                model, x, device=device, win=win, stride=stride,
                amp_dtype=amp_dtype, n_cls=n_cls, window_batch=window_batch,
            )
            end.record()
            torch.cuda.synchronize(device)
            times_ms.append(float(start.elapsed_time(end)))
        else:
            t0 = time.perf_counter()
            _ = sliding_logits_v2(
                model, x, device=device, win=win, stride=stride,
                amp_dtype=amp_dtype, n_cls=n_cls, window_batch=window_batch,
            )
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2) if device.type == "cuda" else None
    arr = np.asarray(times_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    # Estimate throughput for both single radiograph and 2-view wrist study (PA + lateral)
    imgs_per_sec = 1000.0 / max(mean_ms, 1e-6)
    studies_per_sec = imgs_per_sec / 2.0
    return {
        "img_hw": [h, w],
        "win": win,
        "stride": stride,
        "window_batch": window_batch,
        "mean_ms": round(mean_ms, 3),
        "std_ms": round(float(arr.std()), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "images_per_sec": round(imgs_per_sec, 2),
        "two_view_studies_per_sec": round(studies_per_sec, 2),
        "peak_vram_mb": peak_mb,
    }


def benchmark_models(
    configs: list[str],
    out_json: str,
    baselines_root: str = "",
    device_str: str = "auto",
    precisions: list[str] = ["fp32", "auto"],
    warmup: int = 10,
    repeats: int = 40,
    window_batch: int = 8,
) -> dict[str, Any]:
    rt = detect_runtime_info(device_str)
    device = torch.device(rt["device"])
    configure_cuda_perf(device)
    results: list[dict[str, Any]] = []

    # Deduplicate precision list on CPU
    eff_precs: list[tuple[str, torch.dtype | None]] = []
    seen_dtypes = set()
    for p in precisions:
        dt, _ = select_amp_policy(device, p)
        key = str(dt)
        if key in seen_dtypes:
            continue
        seen_dtypes.add(key)
        label = "fp32" if dt is None else ("bf16" if dt == torch.bfloat16 else "fp16")
        eff_precs.append((label, dt))

    for cfg in configs:
        # Support explicit "psccnet_512" on H100/A100 80GB alongside legacy "psccnet" (256px)
        real_cfg = "psccnet" if cfg == "psccnet_512" else cfg
        win = 256 if cfg == "psccnet" else 512
        stride = 192 if cfg == "psccnet" else 384
        wb = 4 if real_cfg in ("imlvit", "trufor_ft", "trufor_zs", "psccnet") and win == 512 else window_batch
        print(f"[Bench] Building {cfg} (win={win}) ...", flush=True)
        try:
            model = build_any_model(
                real_cfg,
                pretrained=False,
                crop_size=win,
                baselines_root=baselines_root or None,
            ).to(device).eval()
        except Exception as e:
            print(f"  [Skip] {cfg}: {e}")
            results.append({"config": cfg, "error": str(e)})
            continue

        params_m = round(count_params_m(model), 3)
        entry: dict[str, Any] = {
            "config": cfg,
            "params_m": params_m,
            "win": win,
            "stride": stride,
            "modes": {},
        }
        for plabel, amp_dt in eff_precs:
            w1 = _time_single_window(model, device, amp_dt, win=win, warmup=warmup, repeats=repeats)
            # Median GRAZPEDWRI-DX test radiograph: 1006 x 550 (6 windows @ 512/384)
            med = _time_whole_radiograph(
                model, device, amp_dt, img_hw=(1006, 550), win=win, stride=stride,
                window_batch=wb, warmup=max(2, warmup // 3), repeats=max(5, repeats // 3),
            )
            # Max GRAZPEDWRI-DX test radiograph: 1600 x 1400 (~16 windows @ 512/384)
            large = _time_whole_radiograph(
                model, device, amp_dt, img_hw=(1600, 1400), win=win, stride=stride,
                window_batch=wb, warmup=max(1, warmup // 5), repeats=max(3, repeats // 5),
            )
            entry["modes"][plabel] = {
                "single_window": w1,
                "median_radiograph_6win": med,
                "max_radiograph_16win": large,
            }
            print(
                f"  {cfg:<16} [{plabel}] params={params_m:.2f}M | "
                f"1win={w1['mean_ms']:.1f}ms | med(6w)={med['mean_ms']:.1f}ms "
                f"({med['two_view_studies_per_sec']:.1f} studies/s) | "
                f"max(16w)={large['mean_ms']:.1f}ms | VRAM={med['peak_vram_mb']}MB",
                flush=True,
            )

        results.append(entry)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    payload = {
        "schema_version": "iotj_r1_hw_benchmark_v1",
        "updated_utc": timestamp_utc(),
        "runtime": rt,
        "results": results,
    }
    atomic_write_json(out_json, payload)
    print(f"[Done] Hardware benchmark saved to {out_json}")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="IEEE IoT-J R1 Hardware Latency & VRAM Benchmark")
    ap.add_argument(
        "--configs",
        default="ng_aaf,aaf,binary_plain,convnext_bayar,mvssnet,imlvit,psccnet,trufor_ft",
    )
    ap.add_argument("--baselines-root", default="")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--precisions", default="fp32,auto")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=40)
    ap.add_argument("--window-batch", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    benchmark_models(
        configs=[c.strip() for c in args.configs.split(",") if c.strip()],
        out_json=args.out,
        baselines_root=args.baselines_root,
        device_str=args.device,
        precisions=[p.strip() for p in args.precisions.split(",") if p.strip()],
        warmup=args.warmup,
        repeats=args.repeats,
        window_batch=args.window_batch,
    )


if __name__ == "__main__":
    main()
