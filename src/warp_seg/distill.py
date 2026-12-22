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
from typing import Any, Dict, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

__all__ = ["TOPK", "STRIDE", "FORMAT", "encode_topk", "dense_probs", "warp_teacher", "kd_loss", "load_manifest",
           "distill_gate"]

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


def warp_teacher(idx: torch.Tensor, logp: torch.Tensor, theta: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """The teacher under the image's own ``theta`` (``augment_batch``): ``(probs, inside)`` at the cache
    resolution. ``theta`` is in normalised coordinates, so the crop, scale and flip are the image's
    exactly. Probabilities (never class indices) are interpolated; ``inside`` is False wherever a
    sample touches the zoom-out padding."""
    p = dense_probs(idx, logp)
    grid = F.affine_grid(theta.to(p.device, p.dtype), list(p.shape), align_corners=False)
    q = F.grid_sample(p, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    mass = q.sum(1, keepdim=True)
    return q / mass.clamp(min=_EPS), mass[:, 0] > 1 - 1e-3


def kd_loss(logits: torch.Tensor, probs: torch.Tensor, inside: torch.Tensor, target: torch.Tensor,
            temperature: float = 2.0, ignore: int = 255) -> torch.Tensor:
    """``T^2 KL(teacher_T || student_T)``, mean over the 1/4 cells inside the frame whose 16 label pixels
    are all labelled. The student's frame logits are averaged over each cell."""
    s = logits.shape[-2] // probs.shape[-2]
    if logits.shape[-2:] != (probs.shape[-2] * s, probs.shape[-1] * s):
        raise ValueError(f"student {tuple(logits.shape[-2:])} is not a multiple of teacher {tuple(probs.shape[-2:])}")
    valid = F.max_pool2d((target == ignore).float().unsqueeze(1), s).squeeze(1) == 0
    m = (valid & inside).float()
    t = float(temperature)
    ls = F.log_softmax(F.avg_pool2d(logits.float(), s) / t, dim=1)
    lt = F.log_softmax(probs.clamp(min=_EPS).log() / t, dim=1)
    kl = (lt.exp() * (lt - ls)).sum(1)
    return t * t * (kl * m).sum() / m.sum().clamp(min=1.0)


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
