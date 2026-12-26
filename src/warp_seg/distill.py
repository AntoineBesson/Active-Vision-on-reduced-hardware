"""Teacher distillation from a cached top-4 (plan Task 6).

Cache, one ``<key>.npz`` per train image, on the teacher's own 1/4 grid (256 x 512)::

    idx   (4, h, w) uint8    the teacher's 4 most probable train ids, best first
    logp  (4, h, w) float16  their log-probabilities, normalised over all 19 classes

A Mask2Former has no per-pixel logits: its semantic score is ``sum_q p_q(c) sigmoid(m_q)``. That score,
normalised over the classes, is the probability cached here, and its log plays the part of the logits
(they differ from true logits by a per-pixel constant only, which a softmax ignores). The mass outside
the top 4 is spread evenly over the other 15 classes.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

__all__ = ["TOPK", "STRIDE", "FORMAT", "encode_topk", "dense_probs", "warp_teacher", "has_teacher", "kd_loss",
           "load_manifest", "distill_gate", "FeatureDistiller"]

NUM_CLASSES = 19
TOPK = 4
STRIDE = 4
FORMAT = "top4-logp-v1"
_EPS = 1e-6


def encode_topk(probs: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    """(19, h, w) scores >= 0 -> (idx uint8, logp float16), both (4, h, w)."""
    p = probs.float().clamp(min=0)
    p = p / p.sum(0, keepdim=True).clamp(min=1e-12)
    if not bool(torch.isfinite(p).all()):
        raise FloatingPointError("non-finite teacher scores")
    top, idx = p.topk(TOPK, dim=0)
    return idx.to(torch.uint8).cpu().numpy(), top.clamp(min=_EPS).log().cpu().numpy().astype(np.float16)


def dense_probs(idx: torch.Tensor, logp: torch.Tensor, num_classes: int = NUM_CLASSES) -> torch.Tensor:
    """(B, 4, h, w) cache tensors -> (B, C, h, w) probabilities that sum to 1."""
    top = logp.float().exp()
    rest = (1 - top.sum(1, keepdim=True)).clamp(min=0) / (num_classes - idx.shape[1])
    p = rest.expand(-1, num_classes, -1, -1).clone().scatter_(1, idx.long(), top)
    return p / p.sum(1, keepdim=True)


def warp_teacher(idx: torch.Tensor, logp: torch.Tensor, theta: torch.Tensor,
                 hw: Optional[Tuple[int, int]] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """The teacher under the image's own ``theta`` (``augment_batch``): ``(probs, inside)`` at the cache
    resolution, or at ``hw`` (random crops: the crop size / 4). ``theta`` is in normalised coordinates, so the crop, scale and flip are the image's
    exactly. Probabilities (never class indices) are interpolated; ``inside`` is False wherever a
    sample touches the zoom-out padding, and everywhere for a sample without a teacher (``logp`` > 0)."""
    p = dense_probs(idx, logp)
    grid = F.affine_grid(theta.to(p.device, p.dtype), [*p.shape[:2], *(hw or p.shape[-2:])], align_corners=False)
    q = F.grid_sample(p, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    mass = q.sum(1, keepdim=True)
    has = has_teacher(logp).to(mass.device)
    return q / mass.clamp(min=_EPS), (mass[:, 0] > 1 - 1e-3) & has[:, None, None]


def has_teacher(logp: torch.Tensor) -> torch.Tensor:
    """(B,) True for the samples with a cached teacher; an extra image carries ``logp`` = +1 (``warp_seg.extra``)."""
    return logp.flatten(1)[:, 0] <= 0


class FeatureDistiller(torch.nn.Module):
    """Pull a convolutional student's 1/16 and 1/32 features towards a frozen DINOv3's patch features.

    The teacher sees the student's own input image (same crop, flip, jitter and warp), resized to at most
    ``max_height``. Each student map goes through a 1x1 projection, used in training only; the loss is
    ``1 - cosine similarity``, mean over positions and over the two maps. The padding of zoomed-out samples
    is not masked: both networks see the same grey there."""

    def __init__(self, channels: Tuple[int, int], teacher: str = "vit_base_patch16_dinov3", max_height: int = 512,
                 pretrained: bool = True, checkpoint_path: str = "", **teacher_kw: Any):
        super().__init__()
        import timm

        net = timm.create_model(teacher, pretrained=pretrained and not checkpoint_path, num_classes=0,
                                dynamic_img_size=True, checkpoint_path=checkpoint_path or "", **teacher_kw)
        self._teacher = [net.eval().requires_grad_(False)]  # in a list: neither trained, saved nor set to train()
        self.max_height, self.patch = int(max_height), 16
        self.proj = torch.nn.ModuleList(torch.nn.Conv2d(c, net.embed_dim, 1) for c in channels)
        self.register_buffer("mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1), persistent=False)

    def _apply(self, fn, *a, **k):
        self._teacher[0]._apply(fn)
        return super()._apply(fn, *a, **k)

    @torch.no_grad()
    def target(self, image: torch.Tensor) -> torch.Tensor:
        """(B, D, h/16, w/16) teacher patch features of the student's input."""
        h, w = image.shape[-2:]
        s = min(1.0, self.max_height / h)
        hw = tuple(max(1, round(v * s / self.patch)) * self.patch for v in (h, w))
        x = (image.detach().float() - self.mean) / self.std
        if hw != (h, w):
            x = F.interpolate(x, size=hw, mode="bilinear", align_corners=False, antialias=True)
        net = self._teacher[0]
        tok = net.forward_features(x)[:, net.num_prefix_tokens:]
        return tok.transpose(1, 2).reshape(len(x), -1, hw[0] // self.patch, hw[1] // self.patch)

    def forward(self, image: torch.Tensor, *feats: torch.Tensor) -> torch.Tensor:
        t = self.target(image).float()
        loss = 0.0
        for proj, f in zip(self.proj, feats, strict=True):
            size = f.shape[-2:]
            # downwards antialiased, so that every teacher patch counts
            want = t if t.shape[-2:] == size else F.interpolate(t, size=size, mode="bilinear", align_corners=False,
                                                                antialias=True)
            loss = loss + (1 - F.cosine_similarity(proj(f).float(), want, dim=1)).mean()
        return loss / len(self.proj)


def kd_loss(logits: torch.Tensor, probs: torch.Tensor, inside: torch.Tensor, target: torch.Tensor,
            temperature: float = 2.0, ignore: int = 255, has: Optional[torch.Tensor] = None) -> torch.Tensor:
    """``T^2 KL(teacher_T || student_T)``, mean over the 1/4 cells inside the frame whose 16 label pixels
    are all labelled. The student's frame logits are averaged over each cell.

    ``has`` (B,): the samples that have a teacher. The labelled cells of the others count in the denominator too,
    as their pixels do in the cross-entropy, so that a sample with a teacher weighs as much as in a batch where
    every sample has one. Without ``has``, every sample is taken to have a teacher (the result is then unchanged)."""
    s = logits.shape[-2] // probs.shape[-2]
    if logits.shape[-2:] != (probs.shape[-2] * s, probs.shape[-1] * s):
        raise ValueError(f"student {tuple(logits.shape[-2:])} is not a multiple of teacher {tuple(probs.shape[-2:])}")
    valid = F.max_pool2d((target == ignore).float().unsqueeze(1), s).squeeze(1) == 0
    m = (valid & inside).float()
    t = float(temperature)
    ls = F.log_softmax(F.avg_pool2d(logits.float(), s) / t, dim=1)
    lt = F.log_softmax(probs.clamp(min=_EPS).log() / t, dim=1)
    kl = (lt.exp() * (lt - ls)).sum(1)
    den = m.sum()
    if has is not None:
        den = den + (valid & ~has.to(valid.device)[:, None, None]).float().sum()
    return t * t * (kl * m).sum() / den.clamp(min=1.0)


def load_manifest(cache: Union[str, Path]) -> Dict[str, Any]:
    """The cache's ``manifest.json`` (written only once every image is cached)."""
    f = Path(cache) / "manifest.json"
    if not f.exists():
        raise FileNotFoundError(f"{f}: the teacher cache is missing or unfinished (scripts.cache_teacher finalize)")
    man = json.loads(f.read_text())
    if man.get("format") != FORMAT:
        raise ValueError(f"teacher cache format {man.get('format')!r}, expected {FORMAT!r}")
    return man


def distill_gate(u: Dict[str, Any], u_kd: Dict[str, Any], w: Dict[str, Any], w_kd: Dict[str, Any],
                 height: int = 384, min_gain: float = 0.5) -> Dict[str, Any]:
    """Plan Task 6's pre-registered decision on ``{height: {"miou": %}}`` dev results: keep distillation
    only if both U and W* gain at least ``min_gain`` at the primary operating point."""
    g = {}
    for name, a, b in (("U", u, u_kd), ("W*", w, w_kd)):
        base, kd = float(a[str(height)]["miou"]), float(b[str(height)]["miou"])
        if not (math.isfinite(base) and math.isfinite(kd)):
            raise ValueError(f"{name}: non-finite mIoU")
        g[name] = {"base": base, "distill": kd, "gain": kd - base, "pass": kd - base >= min_gain}
    return {"height": height, "min_gain": min_gain, **g, "keep": all(v["pass"] for v in g.values())}
