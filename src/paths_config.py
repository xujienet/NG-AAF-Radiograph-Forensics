#!/usr/bin/env python3
"""Centralized path, device, precision, and atomic checkpoint/JSON utilities for IEEE IoT-J R1.

Design goals:
- Zero hardcoded host-specific paths (all data/checkpoint/output paths are CLI or env driven).
- Automatic compatibility across Colab A100/L4 (bf16), T4 (fp16 + GradScaler), and CPU (fp32).
- Atomic JSON writes and resumable marker helpers so Colab disconnects never lose progress.
"""
from __future__ import annotations

import json
import os
import platform
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch


def resolve_path(cli_value: str | None, env_key: str, default: str = "") -> str:
    """Resolve a path from CLI arg -> environment variable -> fallback default."""
    val = cli_value if cli_value else os.environ.get(env_key, default)
    if not val:
        return ""
    return str(Path(val).expanduser())


def detect_runtime_info(device_str: str = "auto") -> dict[str, Any]:
    """Select compute device and inspect hardware/software metadata."""
    if device_str == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda:0")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(device_str)
        if device.type == "cuda" and not torch.cuda.is_available():
            device = torch.device("cpu")

    info: dict[str, Any] = {
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count() or 1,
        "processor": platform.processor() or platform.machine(),
        "gpu_name": None,
        "gpu_total_mem_mb": None,
        "gpu_capability": None,
        "bf16_supported": False,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
    }
    if device.type == "cuda":
        idx = device.index or 0
        props = torch.cuda.get_device_properties(idx)
        info["gpu_name"] = props.name
        info["gpu_total_mem_mb"] = round(props.total_memory / (1024 ** 2), 1)
        info["gpu_capability"] = f"{props.major}.{props.minor}"
        try:
            info["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
        except Exception:
            info["bf16_supported"] = props.major >= 8
    return info


def select_amp_policy(device: torch.device, precision: str = "auto") -> tuple[torch.dtype | None, bool]:
    """Return (amp_dtype, use_grad_scaler) safe for A100/L4, T4, and CPU.

    - A100/L4 (sm_80+/sm_89): bfloat16, no GradScaler needed.
    - T4 / V100 (sm_75/sm_70): float16 + GradScaler (bf16 is unsupported or emulated).
    - CPU / fp32: None (fp32), no GradScaler.
    """
    if device.type != "cuda" or precision == "fp32":
        return None, False
    if precision == "bf16":
        return torch.bfloat16, False
    if precision == "fp16":
        return torch.float16, True
    # auto
    try:
        bf16_ok = bool(torch.cuda.is_bf16_supported())
    except Exception:
        props = torch.cuda.get_device_properties(device.index or 0)
        bf16_ok = props.major >= 8
    if bf16_ok:
        return torch.bfloat16, False
    return torch.float16, True


def autocast_ctx(device: torch.device, amp_dtype: torch.dtype | None):
    """Unified autocast context manager supporting CUDA and CPU cleanly."""
    if device.type == "cuda" and amp_dtype is not None:
        return torch.autocast(device_type="cuda", dtype=amp_dtype)
    return nullcontext()


def make_grad_scaler(enabled: bool):
    """Create GradScaler across PyTorch 2.x API versions cleanly."""
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if (np.isnan(v) or np.isinf(v)) else v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def sanitize_floats(obj: Any) -> Any:
    """Recursively replace NaN/Inf floats with None for strict RFC-8259 JSON compliance."""
    if isinstance(obj, float):
        if np.isnan(obj) or np.isinf(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {k: sanitize_floats(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_floats(v) for v in obj]
    return obj


def atomic_write_json(path: str | Path, payload: dict[str, Any] | list[Any], indent: int = 2) -> None:
    """Write JSON atomically via temp file + rename to protect Google Drive against partial writes."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    clean = sanitize_floats(payload)
    fd, tmp_name = tempfile.mkstemp(prefix=p.name + ".", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(clean, fh, indent=indent, ensure_ascii=False, default=_json_default)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, p)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def load_json_if_valid(path: str | Path) -> Any | None:
    """Load an existing JSON file if complete and valid; return None otherwise."""
    p = Path(path)
    if not p.is_file() or p.stat().st_size == 0:
        return None
    try:
        with open(p, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def configure_cuda_perf(device: torch.device) -> None:
    """Enable TF32 and cuDNN autotuning on Ampere/Hopper GPUs (A100/L4/H100)."""
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True


def auto_hw_profile(device: torch.device) -> dict[str, Any]:
    """Return optimal batch/window/resolution settings for H100 80GB, L4 24GB, T4 16GB, or CPU."""
    if device.type != "cuda":
        return {
            "tier": "cpu",
            "vram_gb": 0.0,
            "train_batch": 4,
            "train_accum": 4,
            "window_batch": 2,
            "pscc_512_ok": False,
        }
    vram_gb = torch.cuda.get_device_properties(device.index or 0).total_memory / (1024 ** 3)
    if vram_gb >= 60.0:
        return {
            "tier": "h100_or_a100_80gb",
            "vram_gb": round(vram_gb, 1),
            "train_batch": 16,
            "train_accum": 1,
            "window_batch": 32,
            "pscc_512_ok": True,
        }
    if vram_gb >= 20.0:
        return {
            "tier": "l4_or_a100_40gb",
            "vram_gb": round(vram_gb, 1),
            "train_batch": 16,
            "train_accum": 1,
            "window_batch": 12,
            "pscc_512_ok": False,
        }
    return {
        "tier": "t4_16gb",
        "vram_gb": round(vram_gb, 1),
        "train_batch": 8,
        "train_accum": 2,
        "window_batch": 8,
        "pscc_512_ok": False,
    }


def timestamp_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
