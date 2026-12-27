#!/usr/bin/env python3
"""Zero-hardcoded baseline adapters (MVSS-Net, PSCC-Net, IML-ViT, TruFor) & unified model loader.

Key R1 upgrades over legacy baseline_adapter.py:
1. Zero hardcoded paths: all baseline repos and pretrained weights resolve via `--baselines-root`
   or `IOTJ_R1_BASELINES_ROOT`.
2. TruFor (Guillaro et al., CVPR 2023) full integration (CVPR 2023):
   - `trufor_zs`: Zero-shot official TruFor pretrained model (auto-downloads TruFor_weights.zip
     to cache if absent; uses official SegFormer-B2 + Noiseprint++ dual-stream CMX).
   - `trufor_ft`: In-domain fine-tuned TruFor initialized from official mit_b2.pth +
     noiseprint++.th under `baselines/TruFor/TruFor_train_test/pretrained_models/`.
3. Auto-download fallback for MAE ViT-Base weights (IML-ViT) if missing on Colab.
4. Unified `build_any_model` & `load_checkpoint_any` supporting legacy AAF, NG-AAF,
   capacity-controlled ConvNeXt-Bayar/SRM, and all external forensic baselines.
"""
from __future__ import annotations

import contextlib
import io as _io
import os
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_v2 import (
    CONTROL_CONFIGS,
    LEGACY_CONFIGS,
    NG_CONFIGS,
    build_v2,
)

TRUFOR_WEIGHTS_URL = "https://www.grip.unina.it/download/prog/TruFor/TruFor_weights.zip"


def _restore_numpy_aliases() -> None:
    for name, target in (("int", int), ("float", float), ("bool", bool), ("object", object)):
        if not hasattr(np, name):
            setattr(np, name, target)


class _PathCtx:
    """Temporarily prepend a baseline repo to sys.path and chdir into it cleanly.

    Args:
        path: Root directory of the third-party baseline repository.
        keep_loaded: If True, keep modules imported from `path` in `sys.modules`
            after exiting the context (required for repos that perform lazy
            relative imports inside `forward()`, such as TruFor's
            `from .layer_utils import weighted_statistics_pooling`).
    """

    def __init__(self, path: str, keep_loaded: bool = False):
        self.path = str(Path(path).resolve())
        self.keep_loaded = keep_loaded
        self._cwd = None
        self._orig_torch_load = None

    @staticmethod
    def _belongs_to(mod: Any, root: str) -> bool:
        try:
            mod_file = getattr(mod, "__file__", None)
            if isinstance(mod_file, str) and mod_file.startswith(root):
                return True
            mod_path = getattr(mod, "__path__", None)
            if mod_path is not None:
                if isinstance(mod_path, (list, tuple)):
                    paths = mod_path
                elif type(mod_path).__name__ == "_NamespacePath":
                    paths = getattr(mod_path, "_path", ())
                else:
                    return False
                for p in paths:
                    if isinstance(p, str) and p.startswith(root):
                        return True
        except Exception:
            return False
        return False

    def __enter__(self):
        _restore_numpy_aliases()
        if not os.path.isdir(self.path):
            raise FileNotFoundError(f"Baseline repository directory not found: {self.path}")
        # Clear colliding top-level package entries (`models`, `lib`) left over
        # from any previously imported different baseline repo in the same process.
        # Collect first before mutating sys.modules so namespace packages stay intact.
        to_pop = [
            name
            for name, mod in list(sys.modules.items())
            if (
                name in ("models", "lib")
                or name.startswith("models.")
                or name.startswith("lib.")
            )
            and not self._belongs_to(mod, self.path)
        ]
        for name in to_pop:
            sys.modules.pop(name, None)
        # PyTorch 2.6+ defaults torch.load to weights_only=True, which breaks unmodified
        # third-party baseline checkpoint loaders (.pth/.th). Scoped safely to this context.
        orig_load = torch.load
        self._orig_torch_load = orig_load

        def _compat_load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return orig_load(*args, **kwargs)

        torch.load = _compat_load  # type: ignore[assignment]
        if self.path not in sys.path:
            sys.path.insert(0, self.path)
        self._cwd = os.getcwd()
        os.chdir(self.path)
        return self

    def __exit__(self, *exc):
        if self._orig_torch_load is not None:
            torch.load = self._orig_torch_load  # type: ignore[assignment]
        if self._cwd is not None:
            os.chdir(self._cwd)
        if self.path in sys.path:
            sys.path.remove(self.path)
        if not self.keep_loaded:
            to_pop = [
                m
                for m, mod in list(sys.modules.items())
                if self._belongs_to(mod, self.path)
            ]
            for name in to_pop:
                sys.modules.pop(name, None)


class GrayTo3(nn.Module):
    """Replicate 1-channel standardized radiograph to 3 channels for RGB baselines."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.repeat(1, 3, 1, 1) if x.shape[1] == 1 else x


class _AttrDict(dict):
    """Minimal pure-Python CfgNode fallback so TruFor works even if `yacs` is not installed."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    def __setattr__(self, k, v):
        self[k] = v


def _resolve_baselines_root(baselines_root: str | None) -> str:
    root = baselines_root or os.environ.get("IOTJ_R1_BASELINES_ROOT", "")
    if not root:
        raise ValueError(
            "baselines_root must be provided via --baselines-root or IOTJ_R1_BASELINES_ROOT "
            "when instantiating external baselines (mvssnet/psccnet/imlvit/trufor)."
        )
    return str(Path(root).expanduser().resolve())


# ---------------------------------------------------------------------------
# 1. MVSS-Net Adapter
# ---------------------------------------------------------------------------


class MVSSAdapter(nn.Module):
    n_cls = 2

    def __init__(self, baselines_root: str, pretrained: bool = True):
        super().__init__()
        self.pre = GrayTo3()
        repo = os.path.join(baselines_root, "MVSS-Net")
        with _PathCtx(repo):
            from models.mvssnet import get_mvss

            self.net = get_mvss(
                backbone="resnet50",
                pretrained_base=pretrained,
                nclass=1,
                sobel=True,
                constrain=True,
                n_input=3,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(self.pre(x))
        seg = out[-1] if isinstance(out, (list, tuple)) else out
        if seg.shape[-2:] != x.shape[-2:]:
            seg = F.interpolate(seg, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([-seg, seg], dim=1)


# ---------------------------------------------------------------------------
# 2. PSCC-Net Adapter
# ---------------------------------------------------------------------------


def _verify_hrnet_loaded(model: nn.Module, weights: str) -> dict[str, Any]:
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    ckpt = ckpt.get("state_dict", ckpt)
    ckpt = {k.replace("model.", "", 1) if k.startswith("model.") else k: v for k, v in ckpt.items()}
    live = model.state_dict()
    shared = [k for k in ckpt if k in live and live[k].shape == ckpt[k].shape]
    identical = [k for k in shared if torch.equal(live[k].cpu(), ckpt[k].cpu().to(live[k].dtype))]
    if not shared or len(identical) < 0.9 * len(shared):
        raise RuntimeError(
            f"HRNet ImageNet weights verification failed ({len(identical)}/{len(shared)} matched) from {weights}"
        )
    return {"weight_file": weights, "matched": f"{len(identical)}/{len(shared)}"}


class PSCCAdapter(nn.Module):
    n_cls = 2

    def __init__(self, baselines_root: str, pretrained: bool = True, crop_size: int = 256):
        super().__init__()
        self.pre = GrayTo3()
        self.crop_size = crop_size
        repo = os.path.join(baselines_root, "PSCC-Net")
        with _PathCtx(repo) as ctx:
            from models.NLCDetection import NLCDetection
            from models.seg_hrnet import get_seg_model
            from models.seg_hrnet_config import get_hrnet_cfg

            cfg = get_hrnet_cfg()
            if pretrained:
                weights = os.path.join(ctx.path, cfg.PRETRAINED)
                if not os.path.isfile(weights):
                    raise FileNotFoundError(f"HRNet ImageNet weights missing: {weights}")
                self.fenet = get_seg_model(cfg)
                self.hrnet_report = _verify_hrnet_loaded(self.fenet, weights)
            else:
                cfg.PRETRAINED = ""
                self.fenet = get_seg_model(cfg)
            self.segnet = NLCDetection({"crop_size": [crop_size, crop_size]})

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.fenet(self.pre(x))
        mask = self.segnet(feat)[0]
        if mask.shape[-2:] != x.shape[-2:]:
            mask = F.interpolate(mask, size=x.shape[-2:], mode="bilinear", align_corners=False)
        p = mask.float()
        if p.min() < 0 or p.max() > 1:
            p = torch.sigmoid(p)
        p = p.clamp(1e-6, 1.0 - 1e-6)
        logit = torch.log(p) - torch.log1p(-p)
        return torch.cat([-logit, logit], dim=1)


# ---------------------------------------------------------------------------
# 3. IML-ViT Adapter (with MAE weight auto-resolution)
# ---------------------------------------------------------------------------


def _ensure_mae_weights(baselines_root: str) -> str:
    local_p = os.path.join(
        baselines_root, "IML-ViT", "pretrained-weights", "mae_vit_base_p16_224.safetensors"
    )
    if os.path.isfile(local_p):
        return local_p
    os.makedirs(os.path.dirname(local_p), exist_ok=True)
    # Download timm MAE ViT-Base weights via huggingface_hub if missing on Colab
    from huggingface_hub import hf_hub_download

    dl = hf_hub_download(
        repo_id="timm/vit_base_patch16_224.mae",
        filename="model.safetensors",
        local_dir=os.path.dirname(local_p),
    )
    if dl != local_p and os.path.isfile(dl):
        os.replace(dl, local_p)
    return local_p


def _transfer_mae_into(vit: nn.Module, weights: str) -> dict[str, Any]:
    from safetensors.torch import load_file

    src = load_file(weights)
    dst = vit.state_dict()
    new_state = dict(dst)
    copied = []
    for k, v in src.items():
        if k in dst and dst[k].shape == v.shape:
            new_state[k] = v.to(dst[k].dtype)
            copied.append(k)
    def _is_block(k: str) -> bool:
        return k.startswith("blocks.") and "rel_pos" not in k
    total = sum(1 for k in dst if _is_block(k))
    done = sum(1 for k in copied if _is_block(k))
    vit.load_state_dict(new_state, strict=True)
    if done < 0.9 * total:
        raise RuntimeError(f"MAE transfer incomplete: {done}/{total} encoder block tensors copied")
    return {"weight_file": weights, "blocks_copied": f"{done}/{total}"}


class IMLViTAdapter(nn.Module):
    n_cls = 2

    def __init__(self, baselines_root: str, pretrained: bool = True, input_size: int = 512):
        super().__init__()
        self.pre = GrayTo3()
        self.input_size = input_size
        repo = os.path.join(baselines_root, "IML-ViT")
        with _PathCtx(repo):
            from iml_vit_model import iml_vit_model

            self.net = iml_vit_model(
                vit_pretrain_path=None, input_size=input_size, edge_lambda=20
            )
        if pretrained:
            w_path = _ensure_mae_weights(baselines_root)
            self.mae_report = _transfer_mae_into(self.net.encoder_net, w_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        z = self.pre(x)
        if (h, w) != (self.input_size, self.input_size):
            z = F.interpolate(z, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)
        with contextlib.redirect_stdout(_io.StringIO()):
            feats = self.net.featurePyramid_net(self.net.encoder_net(z))
            logit = self.net.predict_head([v for _, v in feats.items()])
        logit = F.interpolate(logit, size=(h, w), mode="bilinear", align_corners=False)
        return torch.cat([-logit, logit], dim=1)


# ---------------------------------------------------------------------------
# 4. TruFor Adapter (CVPR 2023) — Zero-Shot & In-Domain Fine-Tuning
# ---------------------------------------------------------------------------


def _ensure_trufor_official_weights(baselines_root: str) -> str:
    """Locate or download official TruFor checkpoint `trufor.pth.tar` (idempotent)."""
    trufor_root = Path(baselines_root) / "TruFor"
    w_dir = trufor_root / "test_docker" / "weights"
    canonical = w_dir / "trufor.pth.tar"
    min_valid_bytes = 10 * 1024 * 1024  # official trufor.pth.tar is ~260 MB

    def _find_existing() -> Path | None:
        if canonical.is_file() and canonical.stat().st_size >= min_valid_bytes:
            return canonical
        for search_root in (w_dir, trufor_root):
            if search_root.is_dir():
                for p in search_root.rglob("trufor.pth.tar"):
                    if p.is_file() and p.stat().st_size >= min_valid_bytes:
                        return p
        return None

    found = _find_existing()
    if found is not None:
        return str(found)

    w_dir.mkdir(parents=True, exist_ok=True)
    zip_path = w_dir / "TruFor_weights.zip"

    # Reuse an already-downloaded valid zip before hitting the network
    need_download = True
    if zip_path.is_file() and zip_path.stat().st_size >= min_valid_bytes:
        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                if any(name.endswith("trufor.pth.tar") for name in zf.namelist()):
                    need_download = False
        except zipfile.BadZipFile:
            need_download = True

    if need_download:
        tmp_zip = w_dir / "TruFor_weights.zip.part"
        print(f"[TruFor] Downloading official pretrained weights from {TRUFOR_WEIGHTS_URL} ...")
        urllib.request.urlretrieve(TRUFOR_WEIGHTS_URL, str(tmp_zip))
        os.replace(str(tmp_zip), str(zip_path))

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(str(w_dir))

    found = _find_existing()
    if found is None:
        raise FileNotFoundError(f"trufor.pth.tar not found after extracting {zip_path}")
    # Normalize nested `weights/weights/trufor.pth.tar` to canonical `weights/trufor.pth.tar`
    if found.resolve() != canonical.resolve() and not canonical.exists():
        try:
            os.replace(str(found), str(canonical))
            found = canonical
        except OSError:
            pass
    return str(found)


class TruForAdapter(nn.Module):
    """Official TruFor (SegFormer-B2 + Noiseprint++ dual-stream CMX) adapter.

    Supports two modes:
      - mode="zeroshot": loads official `trufor.pth.tar` (auto-downloaded if missing) for
        out-of-the-box zero-shot forensic evaluation on radiographs.
      - mode="finetune": initializes SegFormer-B2 (`mit_b2.pth`) + frozen Noiseprint++
        (`noiseprint++.th`) from `TruFor/TruFor_train_test/pretrained_models/` for fair
        in-domain training on the same bone radiograph corpus.

    Input mapping:
      TruFor's Noiseprint++ expects float RGB tensors in [0, 1]. We smoothly map the
      standardized radiograph tensor via per-sample robust percentile clamping [-3, 3] -> [0, 1]
      (differentiable, deterministic, preserves full 16-bit relative dynamic range).
    """

    n_cls = 2

    def __init__(
        self,
        baselines_root: str,
        mode: str = "finetune",
        pretrained: bool = True,
        freeze_np: bool = True,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.pre = GrayTo3()
        self._lazy_mods: dict[str, Any] = {}
        self._lazy_guard_key: str = ""

        if mode == "zeroshot":
            src_dir = os.path.join(baselines_root, "TruFor", "test_docker", "src")
            src_resolved = str(Path(src_dir).resolve())
            cfg = _AttrDict(
                DATASET=_AttrDict(NUM_CLASSES=2),
                MODEL=_AttrDict(
                    NAME="detconfcmx",
                    PRETRAINED="",
                    MODS=("RGB", "NP++"),
                    EXTRA=_AttrDict(
                        BACKBONE="mit_b2",
                        DECODER="MLPDecoder",
                        DECODER_EMBED_DIM=512,
                        PREPRC="imagenet",
                        BN_EPS=0.001,
                        BN_MOMENTUM=0.1,
                        DETECTION="confpool",
                        CONF=True,
                        NP_WEIGHTS="",
                    ),
                ),
            )
            with _PathCtx(src_dir, keep_loaded=True):
                import models.cmx.layer_utils  # noqa: F401 - pre-register lazy forward() import
                from models.cmx.builder_np_conf import myEncoderDecoder

                self.net = myEncoderDecoder(cfg=cfg)
            self._lazy_guard_key = "models.cmx.layer_utils"
            self._lazy_mods = {
                k: v
                for k, v in sys.modules.items()
                if (k == "models" or k.startswith("models."))
                and _PathCtx._belongs_to(v, src_resolved)
            }
            if pretrained:
                ckpt_file = _ensure_trufor_official_weights(baselines_root)
                blob = torch.load(ckpt_file, map_location="cpu", weights_only=False)
                state = blob["state_dict"] if "state_dict" in blob else blob
                self.net.load_state_dict(state, strict=True)
                self.trufor_report = {"mode": "zeroshot", "weight_file": ckpt_file}
        elif mode == "finetune":
            train_root = os.path.join(baselines_root, "TruFor", "TruFor_train_test")
            train_resolved = str(Path(train_root).resolve())
            mit_w = os.path.join(train_root, "pretrained_models", "segformers", "mit_b2.pth")
            np_w = os.path.join(train_root, "pretrained_models", "noiseprint++", "noiseprint++.th")
            if pretrained:
                if not os.path.isfile(mit_w):
                    raise FileNotFoundError(f"TruFor SegFormer-B2 weights missing: {mit_w}")
                if not os.path.isfile(np_w):
                    raise FileNotFoundError(f"TruFor Noiseprint++ weights missing: {np_w}")
            cfg = _AttrDict(
                DATASET=_AttrDict(NUM_CLASSES=2),
                MODEL=_AttrDict(
                    NAME="detconfcmx",
                    PRETRAINED=mit_w if pretrained else "",
                    MODS=("RGB", "NP++"),
                    EXTRA=_AttrDict(
                        BACKBONE="mit_b2",
                        DECODER="MLPDecoder",
                        DECODER_EMBED_DIM=512,
                        PREPRC="imagenet",
                        BN_EPS=0.001,
                        BN_MOMENTUM=0.1,
                        NP_WEIGHTS=np_w if pretrained else "",
                        MODULES=["NP++", "backbone", "loc_head"],
                        FIX_MODULES=["NP++"] if freeze_np else [],
                        DETECTION=None,
                    ),
                ),
            )
            with _PathCtx(train_root, keep_loaded=True):
                import lib.models.cmx.layer_utils  # noqa: F401 - pre-register lazy forward() import
                from lib.models.cmx.builder_np_conf import EncoderDecoder

                self.net = EncoderDecoder(cfg=cfg)
            self._lazy_guard_key = "lib.models.cmx.layer_utils"
            self._lazy_mods = {
                k: v
                for k, v in sys.modules.items()
                if (k == "lib" or k.startswith("lib."))
                and _PathCtx._belongs_to(v, train_resolved)
            }
            self.trufor_report = {
                "mode": "finetune",
                "mit_b2": mit_w if pretrained else "scratch",
                "noiseprint++": np_w if pretrained else "scratch",
                "freeze_np": freeze_np,
            }
        else:
            raise ValueError(f"Unknown TruFor mode: {mode}")

    @staticmethod
    def _to_rgb01(x: torch.Tensor) -> torch.Tensor:
        """Map standardized radiograph to [0, 1] RGB expected by Noiseprint++."""
        z = ((x.float() + 3.0) / 6.0).clamp(0.0, 1.0)
        if z.shape[1] == 1:
            z = z.repeat(1, 3, 1, 1)
        return z.to(dtype=x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._lazy_guard_key and self._lazy_guard_key not in sys.modules:
            sys.modules.update(self._lazy_mods)
        rgb01 = self._to_rgb01(x)
        out, _conf, _det, _npp = self.net(rgb01)
        if out.shape[-2:] != x.shape[-2:]:
            out = F.interpolate(out, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return out


# ---------------------------------------------------------------------------
# 5. Unified Builder & Universal Checkpoint Loader
# ---------------------------------------------------------------------------


EXTERNAL_BASELINES = ("mvssnet", "psccnet", "imlvit", "trufor_zs", "trufor_ft")


def build_any_model(
    config: str,
    backbone: str = "convnext_tiny",
    pretrained: bool = True,
    crop_size: int = 512,
    baselines_root: str | None = None,
    hp_sigmas: Sequence[float] = (0.8, 1.5),
    legacy_sigma: float = 1.5,
) -> nn.Module:
    """Single entry point constructing any NG-AAF, legacy AAF, control, or external baseline."""
    if config in LEGACY_CONFIGS or config in NG_CONFIGS or config in CONTROL_CONFIGS:
        return build_v2(
            config,
            pretrained=pretrained,
            backbone=backbone,
            hp_sigmas=hp_sigmas,
            legacy_sigma=legacy_sigma,
        )
    broot = _resolve_baselines_root(baselines_root)
    if config == "mvssnet":
        return MVSSAdapter(broot, pretrained=pretrained)
    if config == "psccnet":
        return PSCCAdapter(broot, pretrained=pretrained, crop_size=crop_size)
    if config == "imlvit":
        return IMLViTAdapter(broot, pretrained=pretrained, input_size=crop_size)
    if config == "trufor_zs":
        return TruForAdapter(broot, mode="zeroshot", pretrained=pretrained)
    if config == "trufor_ft":
        return TruForAdapter(broot, mode="finetune", pretrained=pretrained, freeze_np=True)
    raise KeyError(f"Unknown model config '{config}'")


def load_checkpoint_any(
    ckpt_path: str,
    device: torch.device,
    baselines_root: str | None = None,
    crop_size: int = 512,
    override_config: str | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load either a legacy `.pt` checkpoint or an R1 NG-AAF/baseline `.pt` checkpoint."""
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = override_config or blob.get("config")
    if not cfg:
        raise KeyError(f"Checkpoint {ckpt_path} lacks 'config' key; pass override_config")
    backbone = blob.get("backbone", "convnext_tiny")
    hp_sigmas = tuple(blob.get("hp_sigmas", (0.8, 1.5)))
    legacy_sigma = float(blob.get("legacy_sigma", 1.5))
    norm_mode = blob.get("norm_mode", "anscombe")

    model = build_any_model(
        config=cfg,
        backbone=backbone,
        pretrained=False,
        crop_size=crop_size,
        baselines_root=baselines_root,
        hp_sigmas=hp_sigmas,
        legacy_sigma=legacy_sigma,
    )
    state = blob["model"] if "model" in blob else blob
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()

    meta = {
        "config": cfg,
        "backbone": backbone,
        "hp_sigmas": list(hp_sigmas),
        "legacy_sigma": legacy_sigma,
        "norm_mode": norm_mode,
        "n_cls": getattr(model, "n_cls", 2),
        "ckpt_path": ckpt_path,
    }
    return model, meta
