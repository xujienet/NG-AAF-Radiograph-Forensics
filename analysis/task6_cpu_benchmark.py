#!/usr/bin/env python3
"""任务 6：无 GPU 医院边缘网关级 CPU 实测延迟、吞吐、峰值内存与计算量（Parameters / GMACs）。

采用独立子进程隔离测量每个 (模型, 线程数) 组合，消除 PyTorch 内存池与缓存交叉污染，
使用真实 seed 0 checkpoint (strict=True) 与真实 16-bit 测试集腕部 X 光片执行推理。

支持两种运行模式：
  - 主控模式（默认）：协调全部模型 × 线程数子进程并汇总写入 cpu_benchmark.json
  - 工作子进程模式（--worker ...）：单模型单线程配置精确测速与内存/FLOPs 测量

输出：analysis_out/cpu_benchmark.json
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import platform
import resource
import subprocess
import sys
import time
import types

import cv2
import numpy as np

from common_loader import BACKUP_DIR, DISPLAY_NAMES, OUTPUT_DIR, TAMPER_TEST_DIR, load_test_metadata, write_json

MODELS_SPEC = [
    {"name": "aaf", "cfg": "aaf", "is_baseline": False, "win": 512, "stride": 384, "ckpt": "runs/aaf_convnext_tiny_d60_s0.pt"},
    {"name": "binary_plain", "cfg": "binary_plain", "is_baseline": False, "win": 512, "stride": 384, "ckpt": "runs/binary_plain_convnext_tiny_d60_s0.pt"},
    {"name": "mvssnet", "cfg": "mvssnet", "is_baseline": True, "win": 512, "stride": 384, "ckpt": "runs/mvssnet_convnext_tiny_d60_s0.pt"},
    {"name": "imlvit", "cfg": "imlvit", "is_baseline": True, "win": 512, "stride": 384, "ckpt": "runs/imlvit_convnext_tiny_d60_s0.pt"},
    {"name": "psccnet", "cfg": "psccnet", "is_baseline": True, "win": 256, "stride": 192, "ckpt": "runs/psccnet_convnext_tiny_c256_d60_s0.pt"},
    {"name": "aaf_256", "cfg": "aaf", "is_baseline": False, "win": 256, "stride": 192, "ckpt": "runs/aaf_convnext_tiny_c256_d60_s0.pt"},
]
THREAD_COUNTS = [1, 4, 8, 16]


def install_inference_shims() -> None:
    """在当前子进程内存中提供 fvcore 与 yacs.config.CfgNode 的轻量兼容接口。

    严禁修改 eval_assets 原文件；所有权重均通过 strict=True 从真实 checkpoint 载入，
    且不涉及任何分布式通信，因此推理计算图与数学输出 100% 等价。
    """
    import torch.nn as nn

    if "fvcore" not in sys.modules:
        fv = types.ModuleType("fvcore")
        fv_nn = types.ModuleType("fvcore.nn")
        fv_dist = types.ModuleType("fvcore.nn.distributed")
        fv_wi = types.ModuleType("fvcore.nn.weight_init")
        fv_dist.differentiable_all_reduce = lambda x: x

        def c2_xavier_fill(module: nn.Module) -> None:
            nn.init.kaiming_uniform_(module.weight, a=1)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

        def c2_msra_fill(module: nn.Module) -> None:
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

        fv_wi.c2_xavier_fill = c2_xavier_fill
        fv_wi.c2_msra_fill = c2_msra_fill
        fv.nn = fv_nn
        fv_nn.distributed = fv_dist
        fv_nn.weight_init = fv_wi
        sys.modules["fvcore"] = fv
        sys.modules["fvcore.nn"] = fv_nn
        sys.modules["fvcore.nn.distributed"] = fv_dist
        sys.modules["fvcore.nn.weight_init"] = fv_wi

    if "yacs" not in sys.modules:
        class CfgNode(dict):
            def __getattr__(self, name):
                try:
                    return self[name]
                except KeyError as exc:
                    raise AttributeError(name) from exc

            def __setattr__(self, name, value):
                self[name] = value

            def clone(self):
                return copy.deepcopy(self)

        yacs = types.ModuleType("yacs")
        yacs_cfg = types.ModuleType("yacs.config")
        yacs_cfg.CfgNode = CfgNode
        yacs.config = yacs_cfg
        sys.modules["yacs"] = yacs
        sys.modules["yacs.config"] = yacs_cfg


def read_proc_memory_mb() -> dict[str, float]:
    """从 /proc/self/status 与 getrusage 读取精确峰值常驻内存（MB）。"""
    vm_hwm_kb = None
    vm_rss_kb = None
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    vm_hwm_kb = float(line.split()[1])
                elif line.startswith("VmRSS:"):
                    vm_rss_kb = float(line.split()[1])
    except OSError:
        pass
    ru_kb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return {
        "vm_hwm_mb": (vm_hwm_kb / 1024.0) if vm_hwm_kb is not None else (ru_kb / 1024.0),
        "vm_rss_mb": (vm_rss_kb / 1024.0) if vm_rss_kb is not None else (ru_kb / 1024.0),
        "ru_maxrss_mb": ru_kb / 1024.0,
    }


def _pad_axis_cpu(t, axis: int, target: int):
    import torch.nn.functional as F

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


def sliding_window_cpu(model, x_chw, win: int, stride: int, n_cls: int) -> tuple[int, float]:
    """与 eval_dataset.sliding_logits 等价的纯 CPU 逐窗滑窗推理（含反射填充与重叠平均）。"""
    import torch

    t0 = time.perf_counter()
    with torch.no_grad():
        x = x_chw[None] if x_chw.dim() == 3 else x_chw
        _, _, h, w = x.shape
        x = _pad_axis_cpu(x, -2, win)
        x = _pad_axis_cpu(x, -1, win)
        _, _, H, W = x.shape
        acc = torch.zeros(n_cls, H, W, dtype=torch.float32)
        cnt = torch.zeros(1, H, W, dtype=torch.float32)
        ys = list(range(0, max(H - win, 0) + 1, stride)) or [0]
        xs = list(range(0, max(W - win, 0) + 1, stride)) or [0]
        if ys[-1] + win < H:
            ys.append(H - win)
        if xs[-1] + win < W:
            xs.append(W - win)
        coords = [(yy, xx) for yy in ys for xx in xs]
        for yy, xx in coords:
            patch = x[:, :, yy : yy + win, xx : xx + win]
            out = model(patch)
            while isinstance(out, (tuple, list)):
                out = out[0]
            acc[:, yy : yy + win, xx : xx + win] += out[0].float()
            cnt[:, yy : yy + win, xx : xx + win] += 1.0
        _ = (acc / cnt.clamp(min=1.0))[:, :h, :w]
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return len(coords), dt_ms


def worker_baseline_mem() -> None:
    import torch  # noqa: F401
    mem = read_proc_memory_mb()
    print("__JSON__" + json.dumps({"baseline_pytorch_memory": mem}))


def worker_flops(spec_json: str) -> None:
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    spec = json.loads(spec_json)
    install_inference_shims()
    _broot = os.environ.get("IOTJ_R1_BASELINES_ROOT", os.path.join(BACKUP_DIR, "baselines"))
    os.environ["BASELINE_ROOT"] = _broot
    os.environ["IOTJ_R1_BASELINES_ROOT"] = _broot
    _repo_src = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
    if os.path.isdir(_repo_src) and _repo_src not in sys.path:
        sys.path.insert(0, _repo_src)
    if os.path.isdir(BACKUP_DIR) and BACKUP_DIR not in sys.path:
        sys.path.insert(0, BACKUP_DIR)
    try:
        from baseline_adapter import build_baseline
        from model import build
    except ImportError:
        from baselines_v2 import build_any_model as _build_any

        def build(cfg, pretrained=False, backbone="convnext_tiny"):
            return _build_any(cfg, backbone=backbone, pretrained=pretrained, baselines_root=_broot)

        def build_baseline(cfg, pretrained=False, crop_size=512):
            return _build_any(cfg, pretrained=pretrained, crop_size=crop_size, baselines_root=_broot)

    win = int(spec["win"])
    model = (
        build_baseline(spec["cfg"], pretrained=False, crop_size=win)
        if spec["is_baseline"]
        else build(spec["cfg"], pretrained=False)
    )
    ckpt_path = os.path.join(BACKUP_DIR, spec["ckpt"])
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(blob["model"], strict=True)
    model.eval()

    x = torch.randn(1, 1, win, win, dtype=torch.float32)
    fc = FlopCounterMode(display=False)
    with torch.no_grad(), fc:
        y = model(x)
    total_flops = int(fc.get_total_flops())
    total_params = int(sum(p.numel() for p in model.parameters()))
    trainable_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    ckpt_mb = os.path.getsize(ckpt_path) / (1024.0 * 1024.0)

    out = {
        "name": spec["name"],
        "window_size": win,
        "output_shape": list(y.shape),
        "n_cls": int(model.n_cls),
        "params_total": total_params,
        "params_millions": total_params / 1e6,
        "params_trainable": trainable_params,
        "ckpt_file_size_mb": ckpt_mb,
        "flops_single_window": total_flops,
        "gflops_single_window": total_flops / 1e9,
        "gmacs_single_window": total_flops / 2e9,
    }
    print("__JSON__" + json.dumps(out))


def worker_bench(spec_json: str, threads: int, img_median_path: str, img_max_path: str, img_med256_path: str, run_whole: bool) -> None:
    import torch

    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    spec = json.loads(spec_json)
    install_inference_shims()
    _broot = os.environ.get("IOTJ_R1_BASELINES_ROOT", os.path.join(BACKUP_DIR, "baselines"))
    os.environ["BASELINE_ROOT"] = _broot
    os.environ["IOTJ_R1_BASELINES_ROOT"] = _broot
    _repo_src = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
    if os.path.isdir(_repo_src) and _repo_src not in sys.path:
        sys.path.insert(0, _repo_src)
    if os.path.isdir(BACKUP_DIR) and BACKUP_DIR not in sys.path:
        sys.path.insert(0, BACKUP_DIR)
    try:
        from baseline_adapter import build_baseline
        from dataset import anscombe_norm
        from model import build
    except ImportError:
        from baselines_v2 import build_any_model as _build_any
        from data_io import normalize_radiograph as _norm_rad

        def anscombe_norm(img16):
            return _norm_rad(img16, mode="anscombe")

        def build(cfg, pretrained=False, backbone="convnext_tiny"):
            return _build_any(cfg, backbone=backbone, pretrained=pretrained, baselines_root=_broot)

        def build_baseline(cfg, pretrained=False, crop_size=512):
            return _build_any(cfg, pretrained=pretrained, crop_size=crop_size, baselines_root=_broot)

    win = int(spec["win"])
    stride = int(spec["stride"])

    t_load0 = time.perf_counter()
    model = (
        build_baseline(spec["cfg"], pretrained=False, crop_size=win)
        if spec["is_baseline"]
        else build(spec["cfg"], pretrained=False)
    )
    ckpt_path = os.path.join(BACKUP_DIR, spec["ckpt"])
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(blob["model"], strict=True)
    model.eval()
    load_ms = (time.perf_counter() - t_load0) * 1000.0
    mem_after_load = read_proc_memory_mb()

    # 读取真实 16-bit 临床腕部片并做 Anscombe 归一化
    img_med = cv2.imread(img_median_path, cv2.IMREAD_UNCHANGED)
    img_max = cv2.imread(img_max_path, cv2.IMREAD_UNCHANGED)
    x_med = torch.from_numpy(anscombe_norm(img_med)[None].copy()).float()
    x_max = torch.from_numpy(anscombe_norm(img_max)[None].copy()).float()

    # 从真实片截取真实单窗口作为单窗输入
    x_win = _pad_axis_cpu(_pad_axis_cpu(x_med[None], -2, win), -1, win)[:, :, :win, :win].contiguous()

    # Warmup 3 次（探测耗时决定正式重复次数）
    warm_times = []
    with torch.no_grad():
        for _ in range(3):
            tw0 = time.perf_counter()
            _ = model(x_win)
            warm_times.append((time.perf_counter() - tw0) * 1000.0)
    est_ms = warm_times[-1]
    if est_ms < 200.0:
        n_runs = 15
    elif est_ms < 600.0:
        n_runs = 10
    elif est_ms < 2000.0:
        n_runs = 6
    else:
        n_runs = 4

    times_ms = []
    with torch.no_grad():
        for _ in range(n_runs):
            ts0 = time.perf_counter()
            _ = model(x_win)
            times_ms.append((time.perf_counter() - ts0) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    std_ms = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    med_ms = float(np.median(arr))
    p95_ms = float(np.percentile(arr, 95.0))
    mem_after_win = read_proc_memory_mb()

    # 基于单窗口精确推算整图耗时（512px: 中位 6 窗、均值 4.75 窗、最大 16 窗；256px: 中位 15 窗、均值 17.27 窗、最大 64 窗）
    if win == 512:
        est_median_win = 6
        est_mean_win = 4.754131534569983
        est_max_win = 16
    else:
        est_median_win = 15
        est_mean_win = 17.271838111298483
        est_max_win = 64

    whole_measured = {}
    if run_whole:
        # 实测真实中位片（512px=6窗）与最大片（512px=16窗）的端到端滑窗耗时（含反射填充+拼接）
        # 对 256px 模型额外实测 256px 中位片（15 窗）
        if win == 512:
            n_w_med, t_med_ms = sliding_window_cpu(model, x_med, win, stride, model.n_cls)
            n_w_max, t_max_ms = sliding_window_cpu(model, x_max, win, stride, model.n_cls)
            whole_measured = {
                "median_radiograph": {
                    "image_file": os.path.basename(img_median_path),
                    "shape_hw": [int(img_med.shape[0]), int(img_med.shape[1])],
                    "n_windows": int(n_w_med),
                    "latency_ms": float(t_med_ms),
                    "throughput_img_per_min": float(60000.0 / t_med_ms),
                    "overhead_vs_linear_ratio": float(t_med_ms / (n_w_med * mean_ms)),
                },
                "max_radiograph": {
                    "image_file": os.path.basename(img_max_path),
                    "shape_hw": [int(img_max.shape[0]), int(img_max.shape[1])],
                    "n_windows": int(n_w_max),
                    "latency_ms": float(t_max_ms),
                    "throughput_img_per_min": float(60000.0 / t_max_ms),
                    "overhead_vs_linear_ratio": float(t_max_ms / (n_w_max * mean_ms)),
                },
            }
        else:
            img_m256 = cv2.imread(img_med256_path, cv2.IMREAD_UNCHANGED)
            x_m256 = torch.from_numpy(anscombe_norm(img_m256)[None].copy()).float()
            n_w_m256, t_m256_ms = sliding_window_cpu(model, x_m256, win, stride, model.n_cls)
            n_w_med512, t_med512_ms = sliding_window_cpu(model, x_med, win, stride, model.n_cls)
            n_w_max, t_max_ms = sliding_window_cpu(model, x_max, win, stride, model.n_cls)
            whole_measured = {
                "median_256win_radiograph": {
                    "image_file": os.path.basename(img_med256_path),
                    "shape_hw": [int(img_m256.shape[0]), int(img_m256.shape[1])],
                    "n_windows": int(n_w_m256),
                    "latency_ms": float(t_m256_ms),
                    "throughput_img_per_min": float(60000.0 / t_m256_ms),
                    "overhead_vs_linear_ratio": float(t_m256_ms / (n_w_m256 * mean_ms)),
                },
                "shared_physical_median_radiograph": {
                    "image_file": os.path.basename(img_median_path),
                    "shape_hw": [int(img_med.shape[0]), int(img_med.shape[1])],
                    "n_windows": int(n_w_med512),
                    "latency_ms": float(t_med512_ms),
                    "throughput_img_per_min": float(60000.0 / t_med512_ms),
                    "overhead_vs_linear_ratio": float(t_med512_ms / (n_w_med512 * mean_ms)),
                },
                "max_radiograph": {
                    "image_file": os.path.basename(img_max_path),
                    "shape_hw": [int(img_max.shape[0]), int(img_max.shape[1])],
                    "n_windows": int(n_w_max),
                    "latency_ms": float(t_max_ms),
                    "throughput_img_per_min": float(60000.0 / t_max_ms),
                    "overhead_vs_linear_ratio": float(t_max_ms / (n_w_max * mean_ms)),
                },
            }

    mem_peak = read_proc_memory_mb()
    res = {
        "threads_requested": threads,
        "torch_num_threads_actual": int(torch.get_num_threads()),
        "load_time_ms": float(load_ms),
        "single_window": {
            "n_warmup": 3,
            "n_runs": n_runs,
            "mean_ms": mean_ms,
            "std_ms": std_ms,
            "median_ms": med_ms,
            "p95_ms": p95_ms,
            "min_ms": float(arr.min()),
            "max_ms": float(arr.max()),
            "runs_ms": [float(v) for v in arr],
        },
        "linear_scaled_whole_image": {
            "n_win_median": est_median_win,
            "median_latency_ms": float(est_median_win * mean_ms),
            "median_throughput_img_per_min": float(60000.0 / (est_median_win * mean_ms)),
            "n_win_mean": est_mean_win,
            "mean_latency_ms": float(est_mean_win * mean_ms),
            "mean_throughput_img_per_min": float(60000.0 / (est_mean_win * mean_ms)),
            "n_win_max": est_max_win,
            "max_latency_ms": float(est_max_win * mean_ms),
            "max_throughput_img_per_min": float(60000.0 / (est_max_win * mean_ms)),
            # 同时给 6 窗与 16 窗统一参考（方便 256px 模型对比单窗效率）
            "ref_6win_latency_ms": float(6.0 * mean_ms),
            "ref_16win_latency_ms": float(16.0 * mean_ms),
        },
        "measured_whole_image": whole_measured,
        "memory_mb": {
            "after_load_rss_mb": mem_after_load["vm_rss_mb"],
            "after_single_window_peak_rss_mb": mem_after_win["vm_hwm_mb"],
            "overall_peak_rss_mb": mem_peak["vm_hwm_mb"],
            "ru_maxrss_mb": mem_peak["ru_maxrss_mb"],
        },
    }
    print("__JSON__" + json.dumps(res))


def run_subproc(cmd: list[str], threads: int | None = None) -> dict:
    env = os.environ.copy()
    if threads is not None:
        t = str(threads)
        env["OMP_NUM_THREADS"] = t
        env["MKL_NUM_THREADS"] = t
        env["OPENBLAS_NUM_THREADS"] = t
        env["NUMEXPR_NUM_THREADS"] = t
        env["VECLIB_MAXIMUM_THREADS"] = t
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("__JSON__"):
            return json.loads(line[len("__JSON__") :])
    raise RuntimeError(f"Worker produced no JSON.\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")


def collect_hardware_info() -> dict:
    info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "logical_cpus": os.cpu_count(),
    }
    try:
        env = os.environ.copy()
        env["LC_ALL"] = "C"
        out = subprocess.check_output(["lscpu"], text=True, env=env)
        for line in out.splitlines():
            for key, field in [
                ("Model name", "cpu_model"),
                ("Core(s) per socket", "cores_per_socket"),
                ("Thread(s) per core", "threads_per_core"),
                ("Socket(s)", "sockets"),
                ("CPU max MHz", "cpu_max_mhz"),
                ("L3 cache", "l3_cache"),
            ]:
                if line.startswith(key + ":"):
                    info[field] = line.split(":", 1)[1].strip()
    except Exception:
        pass
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    info["ram_total_gb"] = round(float(line.split()[1]) / (1024.0 * 1024.0), 2)
    except OSError:
        pass
    import torch
    info["torch_version"] = torch.__version__
    info["cuda_available"] = bool(torch.cuda.is_available())
    info["mkldnn_enabled"] = bool(torch.backends.mkldnn.is_available())
    return info


def select_real_test_images() -> dict:
    """从 tamper_test/images 中按真实像素尺寸挑选严格满足中位窗数(6 / 15)与最大窗数(16 / 64)的测试片。"""
    with open(os.path.join(TAMPER_TEST_DIR, "provenance.json")) as fh:
        prov = json.load(fh)

    def n_wins(h, w, win, stride):
        H, W = max(h, win), max(w, win)
        ys = list(range(0, max(H - win, 0) + 1, stride)) or [0]
        xs = list(range(0, max(W - win, 0) + 1, stride)) or [0]
        if ys[-1] + win < H:
            ys.append(H - win)
        if xs[-1] + win < W:
            xs.append(W - win)
        return len(ys) * len(xs)

    med512 = max512 = med256 = None
    w512_all, w256_all = [], []
    for r in prov:
        w, h = int(r["image_wh"][0]), int(r["image_wh"][1])
        c512 = n_wins(h, w, 512, 384)
        c256 = n_wins(h, w, 256, 192)
        w512_all.append(c512)
        w256_all.append(c256)
        p = os.path.join(TAMPER_TEST_DIR, "images", r["out_name"] + ".png")
        if med512 is None and c512 == 6 and 950 <= h <= 1150 and 550 <= w <= 700 and os.path.exists(p):
            med512 = (p, h, w, c512, c256)
        if max512 is None and c512 == 16 and h == 1568 and w == 1568 and os.path.exists(p):
            max512 = (p, h, w, c512, c256)
        if med256 is None and c256 == 15 and os.path.exists(p):
            med256 = (p, h, w, c512, c256)

    assert med512 and max512 and med256
    w512_a = np.asarray(w512_all)
    w256_a = np.asarray(w256_all)
    return {
        "median_512": {"path": med512[0], "h": med512[1], "w": med512[2], "win512": med512[3], "win256": med512[4]},
        "max_512": {"path": max512[0], "h": max512[1], "w": max512[2], "win512": max512[3], "win256": max512[4]},
        "median_256": {"path": med256[0], "h": med256[1], "w": med256[2], "win512": med256[3], "win256": med256[4]},
        "test_set_window_distribution": {
            "n_images": int(len(prov)),
            "win512_stride384": {
                "min": int(w512_a.min()),
                "p25": float(np.percentile(w512_a, 25)),
                "median": float(np.median(w512_a)),
                "mean": float(w512_a.mean()),
                "p95": float(np.percentile(w512_a, 95)),
                "max": int(w512_a.max()),
            },
            "win256_stride192": {
                "min": int(w256_a.min()),
                "p25": float(np.percentile(w256_a, 25)),
                "median": float(np.median(w256_a)),
                "mean": float(w256_a.mean()),
                "p95": float(np.percentile(w256_a, 95)),
                "max": int(w256_a.max()),
            },
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=["baseline_mem", "flops", "bench"], default=None)
    ap.add_argument("--spec", default="")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--img-median", default="")
    ap.add_argument("--img-max", default="")
    ap.add_argument("--img-med256", default="")
    ap.add_argument("--run-whole", action="store_true")
    args = ap.parse_args()

    if args.worker == "baseline_mem":
        worker_baseline_mem()
        return
    if args.worker == "flops":
        worker_flops(args.spec)
        return
    if args.worker == "bench":
        worker_bench(args.spec, args.threads, args.img_median, args.img_max, args.img_med256, args.run_whole)
        return

    # 主控模式
    t0 = time.time()
    script_path = os.path.abspath(__file__)
    hw = collect_hardware_info()
    imgs = select_real_test_images()
    print("=== 硬件信息 ===", json.dumps(hw, ensure_ascii=False))
    print("=== 真实测试样片 ===", json.dumps(imgs, ensure_ascii=False))

    base_mem = run_subproc([sys.executable, script_path, "--worker", "baseline_mem"])["baseline_pytorch_memory"]
    print(f"空 PyTorch 进程基线 RSS: {base_mem['vm_hwm_mb']:.1f} MB")

    models_out = {}
    for spec in MODELS_SPEC:
        name = spec["name"]
        spec_json = json.dumps(spec)
        print(f"\n>>> 模型: {name} ({spec['win']}px, {spec['ckpt']})", flush=True)

        # 1) 独立进程测精确参数量与 FLOPs/GMACs
        fl = run_subproc([sys.executable, script_path, "--worker", "flops", "--spec", spec_json], threads=8)
        print(
            f"  [复杂度] params={fl['params_total']:,} ({fl['params_millions']:.2f}M) | "
            f"GFLOPs={fl['gflops_single_window']:.3f} | GMACs={fl['gmacs_single_window']:.3f} | "
            f"ckpt={fl['ckpt_file_size_mb']:.1f} MB",
            flush=True,
        )

        # 2) 按线程数分别启动独立子进程测速与峰值内存
        by_threads = {}
        for th in THREAD_COUNTS:
            # 在 4 线程（典型网关）与 8 线程（全物理核）下执行真实整图端到端滑窗实测
            do_whole = th in (4, 8)
            cmd = [
                sys.executable, script_path,
                "--worker", "bench",
                "--spec", spec_json,
                "--threads", str(th),
                "--img-median", imgs["median_512"]["path"],
                "--img-max", imgs["max_512"]["path"],
                "--img-med256", imgs["median_256"]["path"],
            ]
            if do_whole:
                cmd.append("--run-whole")
            b = run_subproc(cmd, threads=th)
            b["memory_mb"]["delta_over_empty_pytorch_mb"] = (
                b["memory_mb"]["overall_peak_rss_mb"] - base_mem["vm_hwm_mb"]
            )
            by_threads[f"t{th}"] = b
            sw = b["single_window"]
            ls = b["linear_scaled_whole_image"]
            whole_str = ""
            if b["measured_whole_image"]:
                if "median_radiograph" in b["measured_whole_image"]:
                    mr = b["measured_whole_image"]["median_radiograph"]
                    mx = b["measured_whole_image"]["max_radiograph"]
                    whole_str = f" | 实测整图: med({mr['n_windows']}w)={mr['latency_ms']:.1f}ms ({mr['throughput_img_per_min']:.1f} img/m), max({mx['n_windows']}w)={mx['latency_ms']:.1f}ms"
                else:
                    mr = b["measured_whole_image"]["median_256win_radiograph"]
                    sp = b["measured_whole_image"]["shared_physical_median_radiograph"]
                    mx = b["measured_whole_image"]["max_radiograph"]
                    whole_str = f" | 实测整图: med256({mr['n_windows']}w)={mr['latency_ms']:.1f}ms, phys_med({sp['n_windows']}w)={sp['latency_ms']:.1f}ms, max({mx['n_windows']}w)={mx['latency_ms']:.1f}ms"
            print(
                f"  [t={th:>2}] 单窗={sw['mean_ms']:.1f}±{sw['std_ms']:.1f} ms (n={sw['n_runs']}) | "
                f"推算中位({ls['n_win_median']}w)={ls['median_latency_ms']:.1f} ms ({ls['median_throughput_img_per_min']:.1f} img/m) | "
                f"峰值RSS={b['memory_mb']['overall_peak_rss_mb']:.1f} MB{whole_str}",
                flush=True,
            )

        models_out[name] = {
            "display_name": DISPLAY_NAMES.get(name, name),
            "spec": spec,
            "complexity": fl,
            "threads": by_threads,
        }

    # 脱敏：JSON 中仅记录相对路径，避免写入本机私有绝对路径
    imgs_sanitized = copy.deepcopy(imgs)
    for k in ("median_512", "max_512", "median_256"):
        imgs_sanitized[k]["path"] = os.path.relpath(imgs_sanitized[k]["path"], BACKUP_DIR)

    payload = {
        "task": "Task 6: GPU-free Hospital Gateway CPU Inference Latency, Throughput, Peak Memory & Complexity Benchmark",
        "source_script": "task6_cpu_benchmark.py",
        "hardware": hw,
        "empty_pytorch_baseline_memory_mb": base_mem,
        "real_test_images_used": imgs_sanitized,
        "methodology": {
            "isolation": "Each (model, thread_count) runs in a fresh Python subprocess with OMP/MKL/OPENBLAS/torch threads pinned, ensuring uncontaminated VmHWM peak RSS.",
            "checkpoints": "Authentic trained seed-0 checkpoints loaded with strict=True.",
            "precision": "CPU float32 (no CUDA autocast).",
            "flops_definition": "Exact ATen FLOPs via torch.utils.flop_counter.FlopCounterMode; GMACs = GFLOPs / 2.",
            "real_whole_image_eval": "End-to-end CPU sliding_window inference (reflect pad + window forward + overlap averaging) measured directly on real 16-bit test radiographs at 4 threads and 8 threads.",
        },
        "models": models_out,
        "total_benchmark_wall_seconds": float(time.time() - t0),
    }
    out_path = write_json("cpu_benchmark.json", payload)
    print(f"\n完成任务 6 ({time.time()-t0:.1f}s)，已写入 {out_path}")


if __name__ == "__main__":
    main()
