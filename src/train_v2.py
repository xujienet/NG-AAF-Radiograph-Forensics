#!/usr/bin/env python3
"""Unified R1 Trainer: NG-AAF 2x2 Ablations, Noise-Robust Augmentation, Preprocessing Sensitivity,
and Long-Schedule Baseline Convergence (MVSS-Net / IML-ViT / PSCC-Net / TruFor / Controls).

Key R1 features:
1. Noise-aware multi-degradation recipe (`--aug-mode r1_robust`):
   Combines rescaling, Gaussian blur, JPEG, JPEG 2000, DICOM WW/WL windowing, AND
   1%-6% physical additive Gaussian / Poisson-Gaussian noise, while keeping online
   tampering strictly Gen-A copy-move by default so Gen-B (free-form Poisson) and Gen-C
   (LaMa / SD-Inpainting) remain 100% ZERO-SHOT unseen cross-generator benchmarks!
2. Long-schedule convergence (`--epochs 18 --steps-per-epoch 400 --sched cosine|onecycle|poly`)
   to rigorously verify whether MVSS-Net, IML-ViT, PSCC-Net, and TruFor catch up when
   trained 3x longer with tailored learning-rate schedules (convergence verification).
3. Preprocessing ablations (`--norm-mode anscombe|zscore|minmax`, `--hp-sigmas 0.8|1.5|2.5|0.8,1.5`,
   `--include-cast`) for preprocessing sensitivity analysis.
4. Full Colab resilience:
   - Automatic AMP policy (A100/L4 bf16, T4 fp16 + GradScaler, CPU fp32).
   - Epoch-level resume (`<tag>_last.pt` + `<tag>_history.json`) so disconnects never waste GPU time.
   - `--smoke-steps N` flag for instant CPU end-to-end forward/backward verification.
"""
from __future__ import annotations

import argparse
import os
import random
import time
from typing import Any, Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from baselines_v2 import build_any_model
from data_io import (
    ARTIFACT_CATS_DEFAULT,
    ARTIFACT_CATS_WITH_CAST,
    CLS_ARTIFACT,
    CLS_AUTHENTIC,
    CLS_TAMPERED,
    RadiographPool,
    artifact_mask,
    normalize_radiograph,
)
from hard_tamper_gen import (
    FRACTURE,
    all_boxes_px,
    apply_dicom_voi_lut,
    apply_jpeg2000,
    apply_operator,
    boxes_of,
    exact_mask,
    freeform_alpha_copy_move,
    gen_b_copy_move,
    match_stats,
    pick_donor_patch,
    ring_of,
    snap_to_lattice,
)
from model_v2 import NGAafLoss, count_params_m, focal_loss, soft_dice_loss
from paths_config import (
    atomic_write_json,
    autocast_ctx,
    configure_cuda_perf,
    detect_runtime_info,
    make_grad_scaler,
    select_amp_policy,
    timestamp_utc,
)


# ---------------------------------------------------------------------------
# Online Gen-A Copy-Move (exact match to original tamper_gen.py)
# ---------------------------------------------------------------------------


def _gen_a_copy_move(img: np.ndarray, box, avoid, rng: random.Random, blur: int = 17):
    donor = pick_donor_patch(img, box, avoid, rng)
    if donor is None:
        return None, None
    patch = img[donor[1] : donor[3], donor[0] : donor[2]]
    patch = match_stats(patch, ring_of(img, box))
    out = img.astype(np.float32)
    x1, y1, x2, y2 = box
    m = np.zeros(img.shape, np.float32)
    m[y1:y2, x1:x2] = 1.0
    k = blur | 1
    m = cv2.GaussianBlur(m, (k, k), 0)[y1:y2, x1:x2]
    mixed = out[y1:y2, x1:x2] * (1.0 - m) + patch.astype(np.float32) * m
    lattice = np.unique(img).astype(np.float32)
    out[y1:y2, x1:x2] = snap_to_lattice(np.clip(mixed, 0.0, 65535.0), lattice)
    out16 = np.clip(out, 0, 65535).astype(np.uint16)
    return out16, exact_mask(img, out16, min_delta=1)


def _random_crop(img: np.ndarray, lab: np.ndarray, size: int, rng: random.Random, fg_bias: float = 0.92):
    h, w = img.shape
    ch = cw = size
    if h < ch or w < cw:
        ph, pw = max(0, ch - h), max(0, cw - w)
        img = np.pad(img, ((0, ph), (0, pw)), mode="reflect")
        lab = np.pad(lab, ((0, ph), (0, pw)), mode="constant")
        h, w = img.shape
    ys, xs = np.nonzero(lab == CLS_TAMPERED)
    if len(ys) == 0:
        ys, xs = np.nonzero(lab == CLS_ARTIFACT)
    if len(ys) > 0 and rng.random() < fg_bias:
        k = rng.randrange(len(ys))
        cy = int(np.clip(ys[k] - ch // 2, 0, h - ch))
        cx = int(np.clip(xs[k] - cw // 2, 0, w - cw))
    else:
        cy, cx = rng.randint(0, h - ch), rng.randint(0, w - cw)
    return img[cy : cy + ch, cx : cx + cw], lab[cy : cy + ch, cx : cx + cw]


def apply_training_degradation(img: np.ndarray, rng: random.Random, aug_mode: str, sample_seed: int) -> np.ndarray:
    """Apply training-time post-tampering degradations according to `aug_mode`.

    - "clean":     no degradation.
    - "d60_orig":  reproduces legacy 60% degradation (rescale / blur / JPEG 70-98).
    - "r1_robust": noise-aware medical IoMT degradation suite (total trigger prob 0.75):
                   * 22% additive Gaussian noise (1.0% - 6.0% of dynamic range) or Poisson-Gaussian
                   * 18% rescaling (0.55x - 0.92x)
                   * 16% Gaussian blur (sigma 0.4 - 1.6)
                   * 16% 8-bit JPEG (quality 50 - 98)
                   * 10% JPEG 2000 (rate 10:1 or 20:1)
                   * 10% DICOM WW/WL windowing (bone / soft) or gamma (0.8 - 1.5)
                   *  8% composite chain (JPEG/scale + mild noise)
    """
    if aug_mode == "clean":
        return img

    if aug_mode == "d60_orig":
        if rng.random() >= 0.60:
            return img
        op = rng.random()
        if op < 0.30:
            s = rng.uniform(0.6, 0.9)
            h, w = img.shape
            sm = cv2.resize(img, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA)
            return cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.uint16)
        if op < 0.55:
            return cv2.GaussianBlur(img, (0, 0), rng.uniform(0.4, 1.0)).astype(np.uint16)
        if op < 0.80:
            return apply_operator(img, f"jpeg{rng.randint(70, 98)}", seed=sample_seed)
        return img

    if aug_mode == "r1_robust":
        if rng.random() >= 0.75:
            return img
        op = rng.random()
        if op < 0.22:
            if rng.random() < 0.75:
                pct10 = int(round(rng.uniform(10.0, 60.0)))  # 1.0% to 6.0%
                return apply_operator(img, f"noise{pct10}", seed=sample_seed)
            return apply_operator(img, "et_pgnoise", seed=sample_seed)
        if op < 0.40:
            s = rng.uniform(0.55, 0.92)
            h, w = img.shape
            sm = cv2.resize(img, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA)
            return cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.uint16)
        if op < 0.56:
            return cv2.GaussianBlur(img, (0, 0), rng.uniform(0.4, 1.6)).astype(np.uint16)
        if op < 0.72:
            return apply_operator(img, f"jpeg{rng.randint(50, 98)}", seed=sample_seed)
        if op < 0.82:
            return apply_jpeg2000(img, ratio=rng.choice([10, 15, 20]))
        if op < 0.92:
            if rng.random() < 0.5:
                return apply_dicom_voi_lut(img, preset=rng.choice(["bone", "soft"]))
            g10 = int(round(rng.uniform(8.0, 16.0)))
            return apply_operator(img, f"gamma{g10}", seed=sample_seed)
        # Composite chain: PACS resize/JPEG + 1.5-3.5% noise
        z = apply_operator(img, f"jpeg{rng.randint(70, 92)}", seed=sample_seed)
        return apply_operator(z, f"noise{int(round(rng.uniform(15.0, 35.0)))}", seed=sample_seed + 7)

    raise ValueError(f"Unknown aug_mode: {aug_mode}")


class ForensicTrainDatasetV2(Dataset):
    """Online training & crop-validation dataset supporting dual backends and R1 ablations."""

    def __init__(
        self,
        data_root: str,
        splits: tuple[str, ...] = ("train",),
        crop: int = 512,
        aug_mode: str = "r1_robust",
        norm_mode: str = "anscombe",
        tamper_ratio: float = 0.65,
        train_gen: str = "gen_a",  # "gen_a" (strict zero-shot to Gen-B/C) or "mixed"
        include_cast: bool = False,
        seed: int = 0,
        epoch: int = 0,
    ) -> None:
        self.pool = RadiographPool(data_root, splits)
        self.crop = crop
        self.aug_mode = aug_mode
        self.norm_mode = norm_mode
        self.tamper_ratio = tamper_ratio
        self.train_gen = train_gen
        self.artifact_cats = ARTIFACT_CATS_WITH_CAST if include_cast else ARTIFACT_CATS_DEFAULT
        self.seed = seed
        self.epoch = epoch

    def set_epoch(self, ep: int) -> None:
        self.epoch = int(ep)

    def __len__(self) -> int:
        return len(self.pool.rows)

    def __getitem__(self, i: int):
        sample_seed = ((self.seed * 1000003) ^ (self.epoch * 97331) ^ (i * 2654435761)) & 0xFFFFFFFF
        rng = random.Random(sample_seed)
        sh, row = self.pool.rows[i]
        img = self.pool.image(sh, row)
        meta = self.pool.meta(sh, row)
        bxs = meta.get("bboxes") or []
        h, w = img.shape
        tam = None

        if rng.random() < self.tamper_ratio:
            fboxes = boxes_of(bxs, FRACTURE, w, h)
            if fboxes:
                box = fboxes[rng.randrange(len(fboxes))]
                avoid = all_boxes_px(bxs, w, h)
                if self.train_gen == "mixed" and rng.random() < 0.35:
                    out, msk = gen_b_copy_move(img, box, avoid, rng, engine="poisson_fft")
                elif self.train_gen == "freeform_alpha" and rng.random() < 0.60:
                    out, msk = freeform_alpha_copy_move(img, box, avoid, rng, snap_lattice=rng.random() < 0.5)
                else:
                    out, msk = _gen_a_copy_move(img, box, avoid, rng)
                if out is not None and msk is not None:
                    img, tam = out, msk

        img = apply_training_degradation(img, rng, self.aug_mode, sample_seed)

        lab = np.zeros((h, w), dtype=np.uint8)
        lab[artifact_mask((h, w), bxs, cats=self.artifact_cats) > 0] = CLS_ARTIFACT
        if tam is not None:
            lab[tam > 0] = CLS_TAMPERED

        img, lab = _random_crop(img, lab, self.crop, rng, fg_bias=0.92)
        # Random horizontal/vertical flip augmentation (preserves forensic statistics)
        if rng.random() < 0.5:
            img = np.ascontiguousarray(np.fliplr(img))
            lab = np.ascontiguousarray(np.fliplr(lab))
        if rng.random() < 0.5:
            img = np.ascontiguousarray(np.flipud(img))
            lab = np.ascontiguousarray(np.flipud(lab))

        x = normalize_radiograph(img, mode=self.norm_mode)[None]
        return torch.from_numpy(x.copy()), torch.from_numpy(lab.astype(np.int64))


class SyntheticSmokeDataset(Dataset):
    """Lightweight synthetic 16-bit dataset used exclusively for CPU smoke testing."""

    def __init__(self, n: int = 8, crop: int = 128, norm_mode: str = "anscombe") -> None:
        self.n = n
        self.crop = crop
        self.norm_mode = norm_mode

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int):
        rng = np.random.default_rng(1000 + i)
        img = rng.integers(5000, 45000, size=(self.crop, self.crop), dtype=np.uint16)
        lab = np.zeros((self.crop, self.crop), dtype=np.int64)
        lab[8:28, 8:28] = CLS_ARTIFACT
        if i % 2 == 0:
            lab[40:72, 40:72] = CLS_TAMPERED
        x = normalize_radiograph(img, mode=self.norm_mode)[None]
        return torch.from_numpy(x.copy()), torch.from_numpy(lab)


def _collapse_binary(y: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(y)
    out[y == CLS_TAMPERED] = 1
    return out


@torch.no_grad()
def eval_val_crops(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    max_batches: int = 40,
) -> dict[str, float]:
    """Fast crop-level validation monitoring tampered IoU/F1, artifact FPR, and NG-RM gates."""
    model.eval()
    n_cls = getattr(model, "n_cls", 2)
    tcls = 1 if n_cls == 2 else CLS_TAMPERED
    is_ng = getattr(model, "is_ng_aaf", False)

    tp = fp = fn = 0
    art_tot = art_hit = auth_tot = auth_hit = 0
    alpha4_vals: list[float] = []
    sigma_vals: list[float] = []

    for bi, (x, y) in enumerate(loader):
        if max_batches > 0 and bi >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with autocast_ctx(device, amp_dtype):
            if is_ng:
                out = model(x, return_aux=True)
                logits = out["tamper_logits"]
                telem = out.get("telemetry", {})
                if "alpha4_mean" in telem:
                    alpha4_vals.extend(telem["alpha4_mean"].cpu().tolist())
                if "sigma_hat" in telem:
                    sigma_vals.extend(telem["sigma_hat"].cpu().tolist())
            else:
                logits = model(x)
        pred = logits.float().argmax(dim=1)
        gt = y == CLS_TAMPERED
        pt = pred == tcls
        tp += int((pt & gt).sum())
        fp += int((pt & ~gt).sum())
        fn += int((~pt & gt).sum())

        art = y == CLS_ARTIFACT
        art_tot += int(art.sum())
        art_hit += int((pt & art).sum())
        auth = y == CLS_AUTHENTIC
        auth_tot += int(auth.sum())
        auth_hit += int((pt & auth).sum())

    res = {
        "iou": tp / max(tp + fp + fn, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "artifact_fpr": art_hit / max(art_tot, 1),
        "authentic_fpr": auth_hit / max(auth_tot, 1),
    }
    if alpha4_vals:
        res["ng_alpha4_mean"] = float(np.mean(alpha4_vals))
    if sigma_vals:
        res["ng_sigma_hat_mean"] = float(np.mean(sigma_vals))
    return res


def _build_scheduler(opt, sched_name: str, lr: float, total_steps: int):
    if sched_name == "onecycle":
        return torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(total_steps, 2))
    if sched_name == "cosine":
        warmup = max(1, int(0.05 * total_steps))
        def _lr_lambda(step: int):
            if step < warmup:
                return float(step + 1) / float(warmup)
            prog = float(step - warmup) / float(max(1, total_steps - warmup))
            return 0.01 + 0.99 * 0.5 * (1.0 + np.cos(np.pi * prog))
        return torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    if sched_name == "poly":
        return torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: max(0.01, (1.0 - s / max(1, total_steps)) ** 0.9)
        )
    raise ValueError(f"Unknown scheduler: {sched_name}")


def train_run(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    rt = detect_runtime_info(args.device)
    device = torch.device(rt["device"])
    configure_cuda_perf(device)
    amp_dtype, use_scaler = select_amp_policy(device, args.precision)
    scaler = make_grad_scaler(use_scaler)

    hp_sigmas = tuple(float(s) for s in args.hp_sigmas.split(",") if s.strip())
    os.makedirs(args.out_dir, exist_ok=True)

    # Construct descriptive, collision-free checkpoint tag
    sigma_tag = "" if hp_sigmas == (0.8, 1.5) else "_sig" + "-".join(f"{s:g}" for s in hp_sigmas)
    norm_tag = "" if args.norm_mode == "anscombe" else f"_{args.norm_mode}"
    cast_tag = "_cast" if args.include_cast else ""
    crop_tag = "" if args.crop == 512 else f"_c{args.crop}"
    ep_tag = "" if args.epochs == 6 else f"_ep{args.epochs}"
    tag = args.tag or f"{args.config}_{args.backbone}{crop_tag}_{args.aug_mode}{norm_tag}{sigma_tag}{cast_tag}{ep_tag}_s{args.seed}"

    best_pt = os.path.join(args.out_dir, tag + ".pt")
    last_pt = os.path.join(args.out_dir, tag + "_last.pt")
    hist_json = os.path.join(args.out_dir, tag + ".json")

    if args.smoke_steps > 0:
        train_ds = SyntheticSmokeDataset(n=max(8, args.batch * 2), crop=args.crop, norm_mode=args.norm_mode)
        val_ds = SyntheticSmokeDataset(n=4, crop=args.crop, norm_mode=args.norm_mode)
    else:
        train_ds = ForensicTrainDatasetV2(
            data_root=args.data_root,
            splits=("train",),
            crop=args.crop,
            aug_mode=args.aug_mode,
            norm_mode=args.norm_mode,
            train_gen=args.train_gen,
            include_cast=args.include_cast,
            seed=args.seed,
        )
        val_ds = ForensicTrainDatasetV2(
            data_root=args.data_root,
            splits=("validation",),
            crop=args.crop,
            aug_mode="r1_robust" if args.aug_mode == "r1_robust" else "clean",
            norm_mode=args.norm_mode,
            train_gen="gen_a",
            include_cast=args.include_cast,
            seed=args.seed + 777,
        )

    train_ld = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        drop_last=(len(train_ds) >= args.batch),
        persistent_workers=(args.workers > 0),
    )
    val_ld = DataLoader(
        val_ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=max(0, args.workers // 2),
        pin_memory=(device.type == "cuda"),
    )

    model = build_any_model(
        config=args.config,
        backbone=args.backbone,
        pretrained=(not args.no_pretrained),
        crop_size=args.crop,
        baselines_root=args.baselines_root or None,
        hp_sigmas=hp_sigmas,
        legacy_sigma=hp_sigmas[0] if hp_sigmas else 1.5,
    ).to(device)

    is_ng = getattr(model, "is_ng_aaf", False)
    n_cls = getattr(model, "n_cls", 2)
    params_m = count_params_m(model)

    # Loss setup
    ng_loss_fn = NGAafLoss(
        tamper_weight=12.0,
        artifact_weight=4.0,
        lambda_art=args.lambda_art,
        lambda_sup=args.lambda_sup,
    ).to(device)
    legacy_w = torch.tensor([1.0, 6.0, 12.0] if n_cls == 3 else [1.0, 12.0], device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_ep = args.smoke_steps if args.smoke_steps > 0 else args.steps_per_epoch
    total_steps = args.epochs * steps_per_ep
    sched = _build_scheduler(opt, args.sched, args.lr, total_steps)

    # Resume support (safe even if user extends --epochs or changes steps_per_epoch)
    start_ep = 0
    best = {"iou": -1.0}
    history: list[dict[str, Any]] = []
    if args.resume and os.path.isfile(last_pt):
        ck = torch.load(last_pt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start_ep = int(ck.get("epoch", -1)) + 1
        best = ck.get("best", best)
        history = ck.get("history", [])
        if ck.get("total_steps") == total_steps and ck.get("sched_name") == args.sched:
            sched.load_state_dict(ck["scheduler"])
        else:
            rem_steps = max(2, (args.epochs - start_ep) * steps_per_ep)
            sched = _build_scheduler(opt, args.sched, args.lr, rem_steps)
        print(f"[Resume] {tag}: resuming from epoch {start_ep}/{args.epochs} (best IoU={best.get('iou', -1):.4f})")

    if start_ep >= args.epochs:
        print(f"[Skip] {tag} already completed ({start_ep}/{args.epochs} epochs).")
        return {"tag": tag, "best": best, "history": history, "resumed_complete": True}

    print(
        f"[{tag}] device={rt['device']} gpu={rt['gpu_name']} amp={amp_dtype} "
        f"params={params_m:.2f}M epochs={args.epochs} steps/ep={steps_per_ep} sched={args.sched}"
    )

    t0 = time.time()
    for ep in range(start_ep, args.epochs):
        if hasattr(train_ds, "set_epoch"):
            train_ds.set_epoch(ep)
        model.train()
        run_loss = 0.0
        run_asup = 0.0
        it = iter(train_ld)

        for _ in range(steps_per_ep):
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            step_asup = 0.0
            for _micro in range(args.accum):
                try:
                    x, y = next(it)
                except StopIteration:
                    it = iter(train_ld)
                    x, y = next(it)
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                with autocast_ctx(device, amp_dtype):
                    if is_ng:
                        out = model(x, return_aux=True)
                        loss, parts = ng_loss_fn(out, y, cls_artifact=CLS_ARTIFACT, cls_tampered=CLS_TAMPERED)
                        step_asup += parts["loss_asup"] / args.accum
                    else:
                        logits = model(x)
                        y_t = _collapse_binary(y) if n_cls == 2 else y
                        tcls = 1 if n_cls == 2 else CLS_TAMPERED
                        loss = focal_loss(logits, y_t, weight=legacy_w) + soft_dice_loss(logits, y_t, tcls)
                        if n_cls == 3:
                            loss = loss + 0.5 * soft_dice_loss(logits, y_t, CLS_ARTIFACT)
                    loss = loss / args.accum

                if use_scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                step_loss += float(loss.detach())

            if use_scaler:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            if isinstance(sched, torch.optim.lr_scheduler.OneCycleLR):
                if sched.last_epoch + 1 < sched.total_steps:
                    sched.step()
            else:
                sched.step()
            run_loss += step_loss
            run_asup += step_asup

        m = eval_val_crops(model, val_ld, device, amp_dtype, max_batches=4 if args.smoke_steps > 0 else 40)
        m["epoch"] = ep
        m["train_loss"] = run_loss / max(steps_per_ep, 1)
        m["train_asup"] = run_asup / max(steps_per_ep, 1)
        m["lr"] = float(opt.param_groups[0]["lr"])
        m["minutes"] = round((time.time() - t0) / 60.0, 2)
        history.append(m)

        print(
            f"[{tag}] ep {ep:02d}/{args.epochs - 1:02d} | loss {m['train_loss']:.4f} "
            f"| val IoU {m['iou']:.4f} F1 {m['f1']:.4f} artFPR {m['artifact_fpr']:.5f} "
            f"| {m['minutes']:.1f}m",
            flush=True,
        )

        # Save best checkpoint
        if m["iou"] >= best["iou"]:
            best = dict(m)
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": args.config,
                    "backbone": args.backbone,
                    "hp_sigmas": list(hp_sigmas),
                    "legacy_sigma": hp_sigmas[0] if hp_sigmas else 1.5,
                    "norm_mode": args.norm_mode,
                    "aug_mode": args.aug_mode,
                    "include_cast": args.include_cast,
                    "metrics": m,
                    "params_m": params_m,
                },
                best_pt,
            )

        # Save resumable state checkpoint + atomic JSON log every epoch
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "sched_name": args.sched,
                "total_steps": total_steps,
                "epoch": ep,
                "best": best,
                "history": history,
                "config": args.config,
            },
            last_pt,
        )
        atomic_write_json(
            hist_json,
            {
                "tag": tag,
                "updated_utc": timestamp_utc(),
                "runtime": rt,
                "params_m": params_m,
                "args": vars(args),
                "best": best,
                "history": history,
            },
        )

    return {"tag": tag, "best": best, "history": history, "best_ckpt": best_pt}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="IEEE IoT-J R1 NG-AAF & Baselines Trainer")
    ap.add_argument("--config", default="ng_aaf")
    ap.add_argument("--backbone", default="convnext_tiny")
    ap.add_argument("--data-root", default="", help="Memmap or ClearWrist parquet root")
    ap.add_argument("--baselines-root", default="", help="Path to baselines/ folder")
    ap.add_argument("--out-dir", required=True, help="Output directory for checkpoints & JSON logs")
    ap.add_argument("--tag", default="", help="Optional custom run tag")
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--steps-per-epoch", type=int, default=400)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--sched", default="onecycle", choices=["onecycle", "cosine", "poly"])
    ap.add_argument("--aug-mode", default="r1_robust", choices=["clean", "d60_orig", "r1_robust"])
    ap.add_argument("--train-gen", default="freeform_alpha", choices=["gen_a", "freeform_alpha", "mixed"])
    ap.add_argument("--norm-mode", default="anscombe", choices=["anscombe", "zscore", "minmax"])
    ap.add_argument("--hp-sigmas", default="0.8,1.5", help="Comma-separated Gaussian sigmas for NG-RM")
    ap.add_argument("--include-cast", action="store_true", help="Include cast in auxiliary artifact supervision")
    ap.add_argument("--lambda-art", type=float, default=0.35)
    ap.add_argument("--lambda-sup", type=float, default=0.50)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--smoke-steps", type=int, default=0, help=">0 runs synthetic CPU/GPU smoke test")
    return ap.parse_args(argv)


if __name__ == "__main__":
    train_run(parse_args())
