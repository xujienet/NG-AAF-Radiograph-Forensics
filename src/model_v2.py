#!/usr/bin/env python3
"""NG-AAF (Noise-Gated Artifact-Aware Forensics) & backward-compatible AAF architectures.

This module addresses two structural challenges in radiographic passive tamper localization:

1. Noise Collapse under Unseen 5% Additive Noise (IoU 0.9785 -> 0.5985 in legacy AAF):
   - Legacy AAF concatenated an un-gated fixed Gaussian high-pass residual directly into
     the ConvNeXt stem. Under strong additive noise, that channel amplifies white noise
     and corrupts early pretrained backbone filters.
   - NG-AAF introduces the Noise-Gated Multi-Scale Residual Module (NG-RM):
     (a) Differentiable 2D HH-wavelet MAD estimator produces a per-image noise floor
         estimate sigma_hat = median(|d(x)|) / 0.6745.
     (b) Multi-scale fixed Gaussian high-pass residuals r_s = x - G_{sigma_s} * x undergo
         noise-adaptive soft-threshold shrinkage:
             r_tilde_s = sign(r_s) * relu(|r_s| - tau_s * sigma_hat).
     (c) A lightweight parallel Residual Stem encodes shrunk residuals at 1/4 and 1/8
         scales and fuses them into the untouched pretrained ConvNeXt image stream via
         dual noise-and-spatial gates alpha_i in (0, 1):
             F_i^fused = F_i^img + alpha_i * F_i^res.
         Under low noise, gates open to expose fine manipulation traces; under strong
         noise, gates smoothly close to protect early semantic representations.

2. Elevated Artifact FPR vs. Plain Binary Control in Legacy 3-Class Softmax:
   - Legacy AAF forced coarse text/metal boxes to compete in a zero-sum 3-class softmax
     with tampered pixels, hurting probability calibration on artifact boundaries.
   - NG-AAF introduces the Decoupled Artifact-Aware Auxiliary Supervision & Suppression
     Head (D-AASH):
     (a) The primary localization head remains a clean binary head (authentic vs tampered).
     (b) A decoupled auxiliary head predicts legitimate imaging artifacts (text/metal/cast)
         and modulates the tamper branch features via a gated suppression factor
         (1 - gamma * sigmoid(W_sup F_art)).
     (c) Training adds an Artifact False-Positive Suppression regularizer L_ASup strictly
         on non-tampered artifact pixels Omega_{art \\ tam}, driving artifact FPR below
         plain binary without hurting tampered sensitivity.

Backward Compatibility:
- Legacy configs ("aaf", "no_artifact", "no_residual", "binary_plain") build the exact
  original ArtifactAwareNet state_dict schema so existing seed 0-2 checkpoints load 100%.
- Same-backbone forensic controls ("convnext_bayar", "convnext_srm") enable fair capacity-
  controlled comparisons against classic forensic extractors (capacity-controlled).
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Legacy AAF Components (100% state_dict backward compatible)
# ---------------------------------------------------------------------------


class FixedHighPass(nn.Module):
    """Non-learned separable Gaussian high-pass filter (legacy AAF & NG-RM primitive)."""

    def __init__(self, sigma: float = 1.5):
        super().__init__()
        self.sigma = float(sigma)
        k = max(3, int(round(self.sigma * 6)) | 1)
        ax = torch.arange(k, dtype=torch.float32) - k // 2
        g = torch.exp(-(ax ** 2) / (2.0 * (self.sigma ** 2)))
        g = (g / g.sum()).view(1, 1, 1, -1)
        self.register_buffer("gx", g)
        self.register_buffer("gy", g.transpose(-1, -2))
        self.pad = k // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = F.conv2d(F.pad(x, (self.pad, self.pad, 0, 0), mode="reflect"), self.gx)
        b = F.conv2d(F.pad(b, (0, 0, self.pad, self.pad), mode="reflect"), self.gy)
        return x - b


class FPNDecoder(nn.Module):
    """Original lightweight top-down FPN decoder producing logits at 1/4 resolution."""

    def __init__(self, chs: list[int], mid: int = 128, n_cls: int = 3):
        super().__init__()
        self.lat = nn.ModuleList([nn.Conv2d(c, mid, 1) for c in chs])
        self.smooth = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(mid, mid, 3, padding=1),
                    nn.GroupNorm(16, mid),
                    nn.GELU(),
                )
                for _ in chs
            ]
        )
        self.head = nn.Sequential(
            nn.Conv2d(mid, mid, 3, padding=1),
            nn.GroupNorm(16, mid),
            nn.GELU(),
            nn.Conv2d(mid, n_cls, 1),
        )

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        tgt = feats[0].shape[-2:]
        out = None
        for f, lat, sm in zip(feats, self.lat, self.smooth):
            y = lat(f)
            if y.shape[-2:] != tgt:
                y = F.interpolate(y, size=tgt, mode="bilinear", align_corners=False)
            out = sm(y) if out is None else out + sm(y)
        return self.head(out)


class ArtifactAwareNet(nn.Module):
    """Exact legacy AAF architecture for 100% compatibility with original .pt checkpoints."""

    def __init__(
        self,
        backbone: str = "convnext_tiny",
        pretrained: bool = True,
        artifact_head: bool = True,
        residual_stream: bool = True,
        hp_sigma: float = 1.5,
    ):
        super().__init__()
        self.artifact_head = artifact_head
        self.residual_stream = residual_stream
        self.n_cls = 3 if artifact_head else 2

        in_ch = 2 if residual_stream else 1
        self.hp = FixedHighPass(sigma=hp_sigma) if residual_stream else None
        self.encoder = timm.create_model(
            backbone, pretrained=pretrained, features_only=True, in_chans=in_ch
        )
        self.decoder = FPNDecoder(self.encoder.feature_info.channels(), n_cls=self.n_cls)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.residual_stream:
            x = torch.cat([x, self.hp(x)], dim=1)
        feats = self.encoder(x)
        logits = self.decoder(feats)
        return F.interpolate(logits, scale_factor=4, mode="bilinear", align_corners=False)


# ---------------------------------------------------------------------------
# 2. NG-AAF (AAF-v2) Core Components
# ---------------------------------------------------------------------------


class NoiseLevelEstimator(nn.Module):
    """Differentiable robust noise-floor estimator via 2D diagonal HH filter + MAD.

    Inspired by Donoho-Johnstone wavelet MAD estimation:
        sigma_hat = median(|x * K_HH|) / 0.6745
    Normalized so unit-variance i.i.d. Gaussian noise yields E[sigma_hat] ~= 1.0.
    """

    def __init__(self) -> None:
        super().__init__()
        # 3x3 Immerkaer-style fast noise estimation kernel (zero DC, zero linear ramp, L2 = 1)
        k = torch.tensor(
            [[1.0, -2.0, 1.0],
             [-2.0, 4.0, -2.0],
             [1.0, -2.0, 1.0]],
            dtype=torch.float32,
        )
        k = k / torch.linalg.norm(k)
        self.register_buffer("kernel", k.view(1, 1, 3, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Estimate per-sample noise std sigma_hat with shape (B, 1, 1, 1)."""
        # Run in float32 for numerical stability under fp16/bf16 AMP.
        xf = x.float()
        resp = F.conv2d(F.pad(xf, (1, 1, 1, 1), mode="reflect"), self.kernel)
        b = resp.shape[0]
        abs_flat = resp.abs().reshape(b, -1)
        # torch.median returns exact median along dim=1 (robust to bone edges & metal).
        med = abs_flat.median(dim=1).values
        sigma_hat = (med / 0.6745).clamp(min=0.0, max=10.0)
        return sigma_hat.view(b, 1, 1, 1).to(dtype=x.dtype)


class NoiseGatedMultiScaleResidual(nn.Module):
    """Noise-Gated Multi-Scale Residual Stream (NG-RM).

    Extracts multi-scale fixed Gaussian high-pass residuals, performs learnable
    noise-adaptive soft-threshold shrinkage driven by MAD sigma_hat, encodes residual
    evidence via a lightweight parallel stem (1/4 and 1/8 scales), and gates fusion
    into the image backbone with noise-conditioned channel + spatial gates alpha in (0, 1).
    """

    def __init__(
        self,
        enc_channels: Sequence[int],
        sigmas: Sequence[float] = (0.8, 1.5),
        mid_ch: int = 48,
    ) -> None:
        super().__init__()
        self.sigmas = tuple(float(s) for s in sigmas)
        self.n_scales = len(self.sigmas)
        self.noise_est = NoiseLevelEstimator()
        self.filters = nn.ModuleList([FixedHighPass(sigma=s) for s in self.sigmas])

        # Learnable soft-threshold scale tau_s = softplus(beta_s), initialized near ~0.7
        self.tau_raw = nn.Parameter(torch.full((self.n_scales,), 0.35))

        # Lightweight residual stem producing 1/4 and 1/8 scale forensic features
        c0, c1 = int(enc_channels[0]), int(enc_channels[1])
        self.stem_s4 = nn.Sequential(
            nn.Conv2d(self.n_scales, mid_ch, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, mid_ch),
            nn.GELU(),
            nn.Conv2d(mid_ch, c0, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(16, c0),
            nn.GELU(),
        )
        self.stem_s8 = nn.Sequential(
            nn.Conv2d(c0, c1, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(16, c1),
            nn.GELU(),
        )

        # Global noise-conditioned gate MLP: [sigma_hat, log1p(sigma_hat), std(r_s)...]
        stat_dim = 2 + self.n_scales * 2
        self.gate_mlp_s4 = nn.Sequential(
            nn.Linear(stat_dim, 32),
            nn.GELU(),
            nn.Linear(32, c0),
        )
        self.gate_mlp_s8 = nn.Sequential(
            nn.Linear(stat_dim, 32),
            nn.GELU(),
            nn.Linear(32, c1),
        )
        # Initialize gate bias slightly negative so pretrained image backbone starts stable
        nn.init.constant_(self.gate_mlp_s4[-1].bias, -0.5)
        nn.init.constant_(self.gate_mlp_s8[-1].bias, -0.5)

        # Lightweight spatial attention gate over image + shrunk residuals (1/4 & 1/8)
        self.spatial_gate_s4 = nn.Sequential(
            nn.Conv2d(c0 * 2, 32, kernel_size=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 1, kernel_size=3, padding=1),
        )
        self.spatial_gate_s8 = nn.Sequential(
            nn.Conv2d(c1 * 2, 32, kernel_size=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 1, kernel_size=3, padding=1),
        )

        # Monotonic noise-damping factor: exp(-kappa * relu(sigma_hat - sigma_0))
        # Ensures strong unseen additive noise provably attenuates residual injection.
        self.damp_kappa_raw = nn.Parameter(torch.tensor(0.8))
        self.damp_knee_raw = nn.Parameter(torch.tensor(0.25))

    def compute_residuals(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute raw residuals, estimated sigma_hat, and noise-shrunk residuals."""
        sigma_hat = self.noise_est(x)  # (B, 1, 1, 1)
        taus = F.softplus(self.tau_raw).to(dtype=x.dtype)
        raw_list = []
        shrunk_list = []
        for idx, hp in enumerate(self.filters):
            r = hp(x)
            raw_list.append(r)
            thr = taus[idx] * sigma_hat
            r_shrunk = torch.sign(r) * F.relu(r.abs() - thr)
            shrunk_list.append(r_shrunk)
        raw_cat = torch.cat(raw_list, dim=1)
        shrunk_cat = torch.cat(shrunk_list, dim=1)
        return raw_cat, shrunk_cat, sigma_hat

    def forward(
        self, x: torch.Tensor, enc_feats: list[torch.Tensor]
    ) -> tuple[list[torch.Tensor], dict[str, torch.Tensor]]:
        """Fuse noise-gated residual evidence into the first two backbone scales."""
        raw_r, shrunk_r, sigma_hat = self.compute_residuals(x)
        b = x.shape[0]

        # Build compact scale-invariant noise/residual descriptor (B, stat_dim)
        sf = sigma_hat.float().view(b, 1)
        raw_std = raw_r.float().std(dim=(2, 3), unbiased=False)
        shr_std = shrunk_r.float().std(dim=(2, 3), unbiased=False)
        stats = torch.cat([sf, torch.log1p(sf), raw_std, shr_std], dim=1).to(dtype=x.dtype)

        # Smooth physical noise-attenuation envelope in (0, 1]
        kappa = F.softplus(self.damp_kappa_raw).to(dtype=x.dtype)
        knee = F.softplus(self.damp_knee_raw).to(dtype=x.dtype)
        noise_env = torch.exp(-kappa * F.relu(sigma_hat - knee))  # (B, 1, 1, 1)

        # Residual feature extraction
        r4 = self.stem_s4(shrunk_r)
        if r4.shape[-2:] != enc_feats[0].shape[-2:]:
            r4 = F.interpolate(r4, size=enc_feats[0].shape[-2:], mode="bilinear", align_corners=False)
        r8 = self.stem_s8(r4)
        if r8.shape[-2:] != enc_feats[1].shape[-2:]:
            r8 = F.interpolate(r8, size=enc_feats[1].shape[-2:], mode="bilinear", align_corners=False)

        # Dual channel + spatial gates scaled by physical noise envelope
        gc4 = torch.sigmoid(self.gate_mlp_s4(stats)).view(b, -1, 1, 1)
        gs4 = torch.sigmoid(self.spatial_gate_s4(torch.cat([enc_feats[0], r4], dim=1)))
        alpha4 = noise_env * gc4 * gs4

        gc8 = torch.sigmoid(self.gate_mlp_s8(stats)).view(b, -1, 1, 1)
        gs8 = torch.sigmoid(self.spatial_gate_s8(torch.cat([enc_feats[1], r8], dim=1)))
        alpha8 = noise_env * gc8 * gs8

        fused = list(enc_feats)
        fused[0] = enc_feats[0] + alpha4 * r4
        fused[1] = enc_feats[1] + alpha8 * r8

        telemetry = {
            "sigma_hat": sigma_hat.detach().float().view(b),
            "noise_env": noise_env.detach().float().view(b),
            "alpha4_mean": alpha4.detach().float().mean(dim=(1, 2, 3)),
            "alpha8_mean": alpha8.detach().float().mean(dim=(1, 2, 3)),
        }
        return fused, telemetry


class DecoupledArtifactSuppressionDecoder(nn.Module):
    """FPN decoder with decoupled binary tamper head + auxiliary artifact suppression head.

    When artifact_head=True:
      - Predicts auxiliary artifact logits L_art (2 classes: non-artifact vs legitimate artifact)
        from dedicated artifact features F_art.
      - Computes a bounded suppression map s_art = sigmoid(W_sup(F_art)) modulated by a
        learnable scalar gamma_sup in (0, 0.85) so legitimate text/metal activations are
        attenuated in the tamper branch without erasing genuine edits placed near artifacts.
      - Predicts clean binary tamper logits L_tam (2 classes: authentic vs tampered).
    When artifact_head=False:
      - Collapses cleanly to the plain binary FPN head for exact 2x2 factorial ablation.
    """

    def __init__(self, chs: Sequence[int], mid: int = 128, artifact_head: bool = True) -> None:
        super().__init__()
        self.artifact_head = artifact_head
        self.lat = nn.ModuleList([nn.Conv2d(int(c), mid, 1) for c in chs])
        self.smooth = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(mid, mid, 3, padding=1),
                    nn.GroupNorm(16, mid),
                    nn.GELU(),
                )
                for _ in chs
            ]
        )

        # Shared tamper refinement trunk
        self.tam_trunk = nn.Sequential(
            nn.Conv2d(mid, mid, 3, padding=1),
            nn.GroupNorm(16, mid),
            nn.GELU(),
        )
        self.tam_cls = nn.Conv2d(mid, 2, 1)

        if artifact_head:
            self.art_trunk = nn.Sequential(
                nn.Conv2d(mid, mid // 2, 3, padding=1),
                nn.GroupNorm(8, mid // 2),
                nn.GELU(),
            )
            self.art_cls = nn.Conv2d(mid // 2, 2, 1)
            self.art_suppress = nn.Conv2d(mid // 2, mid, 1)
            # Bounded learnable suppression strength gamma = 0.85 * sigmoid(gamma_raw)
            self.gamma_raw = nn.Parameter(torch.tensor(-1.0))
        else:
            self.art_trunk = None
            self.art_cls = None
            self.art_suppress = None
            self.gamma_raw = None

    def forward(self, feats: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor | None]:
        tgt = feats[0].shape[-2:]
        out = None
        for f, lat, sm in zip(feats, self.lat, self.smooth):
            y = lat(f)
            if y.shape[-2:] != tgt:
                y = F.interpolate(y, size=tgt, mode="bilinear", align_corners=False)
            out = sm(y) if out is None else out + sm(y)

        f_tam = self.tam_trunk(out)
        art_logits = None
        if self.artifact_head:
            f_art = self.art_trunk(out)
            art_logits = self.art_cls(f_art)
            # Detach spatial artifact probability lightly? Keep differentiable for joint
            # representation learning, while bounding suppression to preserve tamper cues.
            gamma = 0.85 * torch.sigmoid(self.gamma_raw).to(dtype=f_tam.dtype)
            sup_gate = torch.sigmoid(self.art_suppress(f_art))
            art_prob = torch.softmax(art_logits.float(), dim=1)[:, 1:2].to(dtype=f_tam.dtype)
            f_tam = f_tam * (1.0 - gamma * art_prob * sup_gate)

        tam_logits = self.tam_cls(f_tam)
        return tam_logits, art_logits


class NoiseGatedArtifactAwareNet(nn.Module):
    """NG-AAF (AAF-v2) full architecture supporting clean 2x2 factorial ablations.

    Forward return contract:
      - By default (`return_aux=False`): returns binary tamper logits `(B, 2, H, W)`
        so all sliding-window evaluation and baseline interfaces work seamlessly!
      - During training or telemetry inspection (`return_aux=True`): returns a dict
        containing `tamper_logits`, `artifact_logits` (or None), and `telemetry`.
    """

    def __init__(
        self,
        backbone: str = "convnext_tiny",
        pretrained: bool = True,
        artifact_head: bool = True,
        residual_stream: bool = True,
        hp_sigmas: Sequence[float] = (0.8, 1.5),
        mid_ch: int = 128,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone
        self.artifact_head = artifact_head
        self.residual_stream = residual_stream
        self.hp_sigmas = tuple(float(s) for s in hp_sigmas)
        # Primary output is ALWAYS clean 2-class binary (authentic vs tampered)
        self.n_cls = 2
        self.is_ng_aaf = True

        # Keep ConvNeXt image stem cleanly initialized from ImageNet (1-ch averaged weights
        # natively handled by timm without corrupting filters via raw noise concatenation).
        self.encoder = timm.create_model(
            backbone, pretrained=pretrained, features_only=True, in_chans=1
        )
        chs = list(self.encoder.feature_info.channels())

        self.ng_rm = (
            NoiseGatedMultiScaleResidual(enc_channels=chs, sigmas=self.hp_sigmas)
            if residual_stream
            else None
        )
        self.decoder = DecoupledArtifactSuppressionDecoder(
            chs=chs, mid=mid_ch, artifact_head=artifact_head
        )

    def forward(self, x: torch.Tensor, return_aux: bool = False) -> torch.Tensor | dict[str, Any]:
        h, w = x.shape[-2:]
        feats = self.encoder(x)
        telemetry: dict[str, torch.Tensor] = {}
        if self.ng_rm is not None:
            feats, telemetry = self.ng_rm(x, feats)
        tam_logits, art_logits = self.decoder(feats)
        tam_logits = F.interpolate(tam_logits, size=(h, w), mode="bilinear", align_corners=False)
        if art_logits is not None:
            art_logits = F.interpolate(art_logits, size=(h, w), mode="bilinear", align_corners=False)

        if return_aux:
            return {
                "tamper_logits": tam_logits,
                "artifact_logits": art_logits,
                "telemetry": telemetry,
            }
        return tam_logits


# ---------------------------------------------------------------------------
# 3. Same-Backbone Forensic Controls (BayarConv & SRM on ConvNeXt-Tiny)
# ---------------------------------------------------------------------------


class BayarConv2d(nn.Module):
    """Constrained forensic prediction-error filter (Bayar & Stamm, IEEE TIFS 2018).

    Enforces center weight = -1 and sum of remaining weights = +1 on every forward pass.
    """

    def __init__(self, in_ch: int = 1, out_ch: int = 3, kernel_size: int = 5) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.pad = kernel_size // 2
        self.weight = nn.Parameter(torch.randn(out_ch, in_ch, kernel_size, kernel_size) * 0.05)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.clone()
        c = self.kernel_size // 2
        w[:, :, c, c] = 0.0
        s = w.sum(dim=(2, 3), keepdim=True).clamp(min=1e-6)
        w = w / s
        w[:, :, c, c] = -1.0
        return F.conv2d(F.pad(x, (self.pad,) * 4, mode="reflect"), w)


class SRMFilterBank(nn.Module):
    """Fixed 3-kernel high-pass SRM residual filter bank (Zhou et al., CVPR 2018 RGB-N)."""

    def __init__(self) -> None:
        super().__init__()
        f1 = np.array(
            [[0, 0, 0, 0, 0],
             [0, -1, 2, -1, 0],
             [0, 2, -4, 2, 0],
             [0, -1, 2, -1, 0],
             [0, 0, 0, 0, 0]], dtype=np.float32
        ) / 4.0
        f2 = np.array(
            [[-1, 2, -2, 2, -1],
             [2, -6, 8, -6, 2],
             [-2, 8, -12, 8, -2],
             [2, -6, 8, -6, 2],
             [-1, 2, -2, 2, -1]], dtype=np.float32
        ) / 12.0
        f3 = np.array(
            [[0, 0, 0, 0, 0],
             [0, 0, 0, 0, 0],
             [0, 1, -2, 1, 0],
             [0, 0, 0, 0, 0],
             [0, 0, 0, 0, 0]], dtype=np.float32
        ) / 2.0
        bank = np.stack([f1, f2, f3], axis=0)[:, None, :, :]  # (3, 1, 5, 5)
        self.register_buffer("bank", torch.from_numpy(bank))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(F.pad(x, (2, 2, 2, 2), mode="reflect"), self.bank.to(dtype=x.dtype))


class ConvNeXtForensicControl(nn.Module):
    """Capacity-controlled ConvNeXt-Tiny binary baseline with classic Bayar or SRM filters.

    Capacity-controlled forensic baseline: isolates whether gains come solely from ConvNeXt-Tiny capacity
    versus NG-AAF's noise-gated residual + decoupled artifact suppression design.
    """

    n_cls = 2

    def __init__(
        self,
        filter_type: str = "bayar",
        backbone: str = "convnext_tiny",
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.filter_type = filter_type
        if filter_type == "bayar":
            self.forensic_filter = BayarConv2d(1, 3, kernel_size=5)
        elif filter_type == "srm":
            self.forensic_filter = SRMFilterBank()
        else:
            raise ValueError(f"Unknown filter_type: {filter_type}")

        # Concatenate 1 image channel + 3 forensic filter channels -> 4 channels
        self.encoder = timm.create_model(
            backbone, pretrained=pretrained, features_only=True, in_chans=4
        )
        self.decoder = FPNDecoder(self.encoder.feature_info.channels(), n_cls=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.cat([x, self.forensic_filter(x)], dim=1)
        logits = self.decoder(self.encoder(z))
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)


# ---------------------------------------------------------------------------
# 4. Loss Functions (Legacy & NG-AAF Decoupled Objective)
# ---------------------------------------------------------------------------


def focal_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    gamma: float = 2.0,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Multi-class / binary focal loss matching legacy train.py algebra."""
    logp = F.log_softmax(logits.float(), dim=1)
    p = logp.exp()
    tgt = target.unsqueeze(1)
    logp_t = logp.gather(1, tgt).squeeze(1)
    p_t = p.gather(1, tgt).squeeze(1)
    loss = -((1.0 - p_t) ** gamma) * logp_t
    if weight is not None:
        loss = loss * weight.float()[target]
    return loss.mean()


def soft_dice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    cls: int,
    eps: float = 1.0,
) -> torch.Tensor:
    """Per-class Soft Dice loss computed in float32 for AMP safety."""
    prob = F.softmax(logits.float(), dim=1)[:, cls]
    tgt = (target == cls).float()
    num = 2.0 * (prob * tgt).sum(dim=(1, 2)) + eps
    den = prob.sum(dim=(1, 2)) + tgt.sum(dim=(1, 2)) + eps
    return (1.0 - num / den).mean()


class NGAafLoss(nn.Module):
    """Decoupled multi-task + artifact false-positive suppression objective for NG-AAF.

    L_total = L_Focal(L_tam, y_tam) + L_Dice(L_tam, y_tam)
            + lambda_art * [L_Focal(L_art, y_art) + 0.5 * L_Dice(L_art, y_art)]
            + lambda_sup * L_ASup(p_tam, y_art, y_tam)

    where L_ASup penalizes confident tampered predictions exclusively on non-tampered
    legitimate artifact pixels Omega_{art \\ tam}:
        L_ASup = mean_{u in Omega_{art \\ tam}} [ -log(1 - p_tam(u) + eps) * p_tam(u)^eta ].
    """

    def __init__(
        self,
        tamper_weight: float = 12.0,
        artifact_weight: float = 4.0,
        lambda_art: float = 0.35,
        lambda_sup: float = 0.50,
        sup_eta: float = 1.0,
        gamma: float = 2.0,
    ) -> None:
        super().__init__()
        self.register_buffer("w_tam", torch.tensor([1.0, tamper_weight], dtype=torch.float32))
        self.register_buffer("w_art", torch.tensor([1.0, artifact_weight], dtype=torch.float32))
        self.lambda_art = float(lambda_art)
        self.lambda_sup = float(lambda_sup)
        self.sup_eta = float(sup_eta)
        self.gamma = float(gamma)

    def forward(
        self,
        outputs: torch.Tensor | dict[str, Any],
        y_3cls: torch.Tensor,
        cls_artifact: int = 1,
        cls_tampered: int = 2,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        if isinstance(outputs, dict):
            tam_logits = outputs["tamper_logits"]
            art_logits = outputs.get("artifact_logits")
        else:
            tam_logits = outputs
            art_logits = None

        y_tam = (y_3cls == cls_tampered).long()
        y_art = (y_3cls == cls_artifact).long()

        l_focal = focal_loss(tam_logits, y_tam, gamma=self.gamma, weight=self.w_tam.to(tam_logits.device))
        l_dice = soft_dice_loss(tam_logits, y_tam, cls=1)
        total = l_focal + l_dice

        parts = {
            "loss_tam_focal": float(l_focal.detach()),
            "loss_tam_dice": float(l_dice.detach()),
            "loss_art": 0.0,
            "loss_asup": 0.0,
        }

        if art_logits is not None and self.lambda_art > 0:
            l_art_f = focal_loss(art_logits, y_art, gamma=self.gamma, weight=self.w_art.to(art_logits.device))
            l_art_d = soft_dice_loss(art_logits, y_art, cls=1)
            l_art = l_art_f + 0.5 * l_art_d
            total = total + self.lambda_art * l_art
            parts["loss_art"] = float(l_art.detach())

        if art_logits is not None and self.lambda_sup > 0:
            # Pure non-tampered artifact mask Omega_{art \ tam}
            mask_art_clean = (y_3cls == cls_artifact) & (y_3cls != cls_tampered)
            if mask_art_clean.any():
                p_tam = F.softmax(tam_logits.float(), dim=1)[:, 1].clamp(1e-6, 1.0 - 1e-6)
                p_a = p_tam[mask_art_clean]
                l_sup = (-torch.log(1.0 - p_a) * (p_a ** self.sup_eta)).mean()
                total = total + self.lambda_sup * l_sup
                parts["loss_asup"] = float(l_sup.detach())

        parts["loss_total"] = float(total.detach())
        return total, parts


# ---------------------------------------------------------------------------
# 5. Unified Factory & Parameter Counting
# ---------------------------------------------------------------------------


LEGACY_CONFIGS = {
    "aaf": dict(artifact_head=True, residual_stream=True),
    "no_artifact": dict(artifact_head=False, residual_stream=True),
    "no_residual": dict(artifact_head=True, residual_stream=False),
    "binary_plain": dict(artifact_head=False, residual_stream=False),
}

NG_CONFIGS = {
    "ng_aaf": dict(artifact_head=True, residual_stream=True),
    "ng_no_artifact": dict(artifact_head=False, residual_stream=True),
    "ng_no_residual": dict(artifact_head=True, residual_stream=False),
    "ng_binary_plain": dict(artifact_head=False, residual_stream=False),
}

CONTROL_CONFIGS = {
    "convnext_bayar": "bayar",
    "convnext_srm": "srm",
}


def build_v2(
    name: str,
    pretrained: bool = True,
    backbone: str = "convnext_tiny",
    hp_sigmas: Sequence[float] = (0.8, 1.5),
    legacy_sigma: float = 1.5,
) -> nn.Module:
    """Build any legacy AAF, NG-AAF, or same-backbone forensic control architecture."""
    if name in LEGACY_CONFIGS:
        return ArtifactAwareNet(
            backbone=backbone,
            pretrained=pretrained,
            hp_sigma=legacy_sigma,
            **LEGACY_CONFIGS[name],
        )
    if name in NG_CONFIGS:
        return NoiseGatedArtifactAwareNet(
            backbone=backbone,
            pretrained=pretrained,
            hp_sigmas=hp_sigmas,
            **NG_CONFIGS[name],
        )
    if name in CONTROL_CONFIGS:
        return ConvNeXtForensicControl(
            filter_type=CONTROL_CONFIGS[name],
            backbone=backbone,
            pretrained=pretrained,
        )
    all_names = list(LEGACY_CONFIGS) + list(NG_CONFIGS) + list(CONTROL_CONFIGS)
    raise KeyError(f"Unknown model config '{name}'. Supported: {all_names}")


def count_params_m(model: nn.Module) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6


if __name__ == "__main__":
    print("=== Model V2 Architecture Smoke Test ===")
    x_clean = torch.randn(2, 1, 256, 256)
    x_noisy = x_clean + 0.5 * torch.randn_like(x_clean)
    for cfg in ["ng_aaf", "ng_no_artifact", "ng_no_residual", "ng_binary_plain",
                "aaf", "binary_plain", "convnext_bayar", "convnext_srm"]:
        m = build_v2(cfg, pretrained=False).eval()
        with torch.no_grad():
            y = m(x_clean)
        msg = f"{cfg:<18} out={tuple(y.shape)} n_cls={m.n_cls} params={count_params_m(m):.2f}M"
        if cfg == "ng_aaf":
            with torch.no_grad():
                out_c = m(x_clean, return_aux=True)
                out_n = m(x_noisy, return_aux=True)
            sc = float(out_c["telemetry"]["sigma_hat"].mean())
            sn = float(out_n["telemetry"]["sigma_hat"].mean())
            gc = float(out_c["telemetry"]["alpha4_mean"].mean())
            gn = float(out_n["telemetry"]["alpha4_mean"].mean())
            msg += f" | sigma_hat: {sc:.3f}->{sn:.3f}, alpha4: {gc:.4f}->{gn:.4f}"
        print(msg)
