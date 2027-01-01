"""Separable 1-D warp front ends for ``WarpDINOv3SegNet`` (plan 2026-12-18, Task 2).

Three ways to get the warped low-resolution view of a ``(B, 3, H, W)`` frame:

* :class:`UniformView` (``U``): antialiased bilinear resize, the same op the
  full-frame baselines use (``foveation.ops.downsample``); unwarp = bilinear
  upsampling of the logits.
* :class:`StaticWarp` (``W1``): a fixed density prior. Its resampling
  matrices, token coordinates, log-scale maps and unwarp grid are computed
  once at construction and stored as buffers, so a frame costs two matmuls
  and one ``grid_sample``.
* :class:`WarpFrontEnd1D` (``W2``): a tiny dense-conv saliency net on the
  1/8 frame predicts the density per frame. Its last 1x1 conv is
  zero-initialised so the warp starts as the identity (uniform density).

Every path is FP64-free and has static shapes (CUDA-graph capturable). The
antialiased ``r2`` filter matches ``src/warp/grid.py`` (tent of half-width
``max(1, span)`` source pixels, ``+0.5`` pixel centres, ``taps =
floor(2 / (scale * d_min) + 1e-9) + 3``); the unwarp is ``u1``
(``F.grid_sample``, ``align_corners=False``).

All front ends return a :class:`WarpOut`:

* ``image``: ``(B, 3, h, w)`` warped RGB (same dtype as the frame);
* ``log_scale``: ``(B, 2, h, w)`` local ``log(d source / d warped)`` for the
  y and x axes (0 everywhere for ``U``);
* ``coords``: ``(Ht*Wt, 2)`` (``(y, x)`` order, DINOv3's ``ij`` convention)
  scene coordinates of the patch-token centres in ``[-1, 1]``;
* ``token_log_scale``: ``(Ht*Wt, 2)`` log-scales pooled per token;
* ``grid``: ``(gy, gx)`` unwarp coordinates (``None`` for ``U``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "WarpOut",
    "clip_axis_density",
    "axis_edges",
    "axis_matrix",
    "unwarp_axis",
    "unwarp_labels",
    "UniformView",
    "StaticWarp",
    "WarpFrontEnd1D",
    "horizon_prior",
]


@dataclass
class WarpOut:
    image: torch.Tensor
    log_scale: torch.Tensor
    coords: torch.Tensor
    token_log_scale: torch.Tensor
    grid: Optional[Tuple[torch.Tensor, torch.Tensor]]
    #: W2 only: per-sample densities before clipping, ``(B, n_y)`` and ``(B, n_x)`` (regulariser input)
    dens: Optional[Tuple[torch.Tensor, torch.Tensor]] = None


# --------------------------------------------------------------------------- #
# 1-D warp math (FP32, no FP64)
# --------------------------------------------------------------------------- #
def clip_axis_density(s: torch.Tensor, lo: float, hi: float, rounds: int = 12) -> torch.Tensor:
    """Project a positive 1-D saliency onto densities with mean 1 inside ``[lo, hi]``.

    Fixed number of clip/renormalise rounds (no data-dependent loop), FP32."""
    d = s.float().clamp(min=1e-6)
    d = d / d.mean(dim=-1, keepdim=True)
    for _ in range(int(rounds)):
        d = d.clamp(lo, hi)
        d = d / d.mean(dim=-1, keepdim=True)
    return d.clamp(lo, hi)


def axis_edges(density: torch.Tensor, n_out: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Warp of one axis from a cell density (``(M,)``, mean 1).

    Output pixel ``j`` of ``n_out`` covers the source interval ``[x_j, x_{j+1}]``
    (in ``[0, 1]``) where the cumulative density reaches ``j / n_out``.

    Returns ``(edges (n_out + 1,), centres (n_out,), log_scale (n_out,))`` with
    ``log_scale = log(source span / uniform span)``: ``< 0`` where the warp
    magnifies, ``> 0`` where it compresses, ``0`` for a uniform density.
    """
    m = density.numel()
    dev = density.device
    knots_u = torch.cat([density.new_zeros(1, dtype=torch.float32), torch.cumsum(density.float(), 0)])
    knots_u = knots_u / knots_u[-1].clamp(min=1e-6)
    knots_x = torch.linspace(0.0, 1.0, m + 1, device=dev, dtype=torch.float32)
    u = torch.linspace(0.0, 1.0, n_out + 1, device=dev, dtype=torch.float32)
    idx = (torch.searchsorted(knots_u.contiguous(), u.contiguous(), right=True) - 1).clamp(0, m - 1)
    u0, u1 = knots_u[idx], knots_u[idx + 1]
    t = ((u - u0) / (u1 - u0).clamp(min=1e-6)).clamp(0.0, 1.0)
    edges = knots_x[idx] + t / float(m)
    centres = 0.5 * (edges[:-1] + edges[1:])
    log_scale = torch.log(((edges[1:] - edges[:-1]) * float(n_out)).clamp(min=1e-5))
    return edges, centres, log_scale


def axis_taps(scale: float, d_min: float) -> int:
    """Tap budget of the antialiased filter (``src/warp/grid.py:208``)."""
    return int(math.floor(2.0 / (scale * d_min) + 1e-9)) + 3


def axis_matrix(edges: torch.Tensor, n_src: int, taps: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Dense ``(n_out, n_src)`` antialiased tent resampling matrix (``r2``).

    Matches ``src/warp/grid.py:222-243``: tent centred on the output pixel's
    source interval, half-width ``max(1, span)`` source pixels, weights
    renormalised to sum to 1. Differentiable w.r.t. ``edges``."""
    dev = edges.device
    e = edges.float() * float(n_src)
    centre = 0.5 * (e[:-1] + e[1:])
    span = (e[1:] - e[:-1]).clamp(min=1.0)
    lo = torch.floor(centre - span + 0.5).long().clamp(min=0)
    hi = torch.floor(centre + span + 0.5).long().clamp(max=n_src)
    idx = lo[:, None] + torch.arange(taps, device=dev, dtype=torch.long)[None, :]
    w = (1.0 - ((idx.float() + 0.5 - centre[:, None]) / span[:, None]).abs()).clamp(min=0.0)
    w = torch.where(idx < hi[:, None], w, torch.zeros_like(w))
    w = w / w.sum(dim=1, keepdim=True).clamp(min=1e-6)
    mat = torch.zeros(e.numel() - 1, n_src, device=dev, dtype=torch.float32)
    mat = mat.scatter_add(1, idx.clamp(0, n_src - 1), w)
    return mat.to(dtype)


def unwarp_axis(density: torch.Tensor, n_frame: int) -> torch.Tensor:
    """``grid_sample`` coordinate (``[-1, 1]``, ``align_corners=False``) of every frame
    pixel centre along one axis: the inverse of the warp of :func:`axis_edges`."""
    m = density.numel()
    knots_u = torch.cat([density.new_zeros(1, dtype=torch.float32), torch.cumsum(density.float(), 0)])
    knots_u = knots_u / knots_u[-1].clamp(min=1e-6)
    x = (torch.arange(n_frame, device=density.device, dtype=torch.float32) + 0.5) * (float(m) / float(n_frame))
    cell = x.floor().long().clamp(0, m - 1)
    frac = x - cell.float()
    u = knots_u[cell] + frac * (knots_u[cell + 1] - knots_u[cell])
    return 2.0 * u - 1.0


def unwarp_logits(logits: torch.Tensor, grid: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """``u1``: bilinear ``grid_sample`` of warped logits back to the frame grid."""
    gy, gx = grid
    # BF16 has only 7 mantissa bits (collapses W=2048 to 898 unique coords); unwarp in FP32, keeping FP16 for T4.
    if logits.dtype == torch.bfloat16:
        logits = logits.float()
    b = logits.shape[0]
    gy = gy.reshape(-1, gy.shape[-1]) if gy.dim() > 1 else gy.view(1, -1)  # (1 or B, H)
    gx = gx.reshape(-1, gx.shape[-1]) if gx.dim() > 1 else gx.view(1, -1)
    h, w = gy.shape[-1], gx.shape[-1]
    g = torch.stack([gx.to(logits.dtype)[:, None, :].expand(b, h, w),
                     gy.to(logits.dtype)[:, :, None].expand(b, h, w)], dim=-1)
    return F.grid_sample(logits, g, mode="bilinear", padding_mode="border", align_corners=False)


def unwarp_labels(logits: torch.Tensor, grid: Optional[Tuple[torch.Tensor, torch.Tensor]],
                  frame_hw: Tuple[int, int]) -> torch.Tensor:
    """Logits at warped resolution -> ``(B, H, W)`` labels on the frame (unwarp + argmax)."""
    if grid is None:
        full = F.interpolate(logits, size=frame_hw, mode="bilinear", align_corners=False)
    else:
        full = unwarp_logits(logits, grid)
    return full.argmax(1)


def _token_coords(dy: torch.Tensor, dx: torch.Tensor, ht: int, wt: int) -> torch.Tensor:
    """``(ht*wt, 2)`` scene coordinates ``(y, x)`` in ``[-1, 1]`` of the patch centres.

    A patch covers 16 warped pixels; its centre is the source position of the
    middle of its warped interval. For a uniform density this is
    ``2 * (i + 0.5) / n - 1``, DINOv3's ``centered`` grid with ``separate``
    normalisation."""
    _, cy, _ = axis_edges(dy, ht)
    _, cx, _ = axis_edges(dx, wt)
    yy = (2.0 * cy - 1.0)[:, None].expand(ht, wt)
    xx = (2.0 * cx - 1.0)[None, :].expand(ht, wt)
    return torch.stack([yy, xx], dim=-1).reshape(ht * wt, 2)


def _token_log_scale(log_sy: torch.Tensor, log_sx: torch.Tensor, ht: int, wt: int) -> torch.Tensor:
    sy = F.adaptive_avg_pool1d(log_sy.float().view(1, 1, -1), ht).view(ht)
    sx = F.adaptive_avg_pool1d(log_sx.float().view(1, 1, -1), wt).view(wt)
    return torch.stack([sy[:, None].expand(ht, wt), sx[None, :].expand(ht, wt)], dim=-1).reshape(ht * wt, 2)


def horizon_prior(n_y: int = 64, n_x: int = 128, centre: float = 0.45, width: float = 0.12,
                  gain: float = 3.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """A stand-in static prior for timing: a horizontal band of high density around
    the horizon (``centre`` of the height), uniform across x. Latency does not
    depend on the prior's values, only on its shapes."""
    y = (torch.arange(n_y, dtype=torch.float32) + 0.5) / n_y
    dy = 1.0 + gain * torch.exp(-0.5 * ((y - centre) / width) ** 2)
    return dy, torch.ones(n_x)


class _Geometry(nn.Module):
    def __init__(self, frame_hw: Tuple[int, int], warp_hw: Tuple[int, int], patch: int = 16):
        super().__init__()
        if warp_hw[0] % patch or warp_hw[1] % patch:
            raise ValueError(f"warp size {warp_hw} must be divisible by the patch size {patch}")
        self.frame_hw = tuple(int(v) for v in frame_hw)
        self.warp_hw = tuple(int(v) for v in warp_hw)
        self.patch = int(patch)
        self.token_hw = (self.warp_hw[0] // patch, self.warp_hw[1] // patch)

    #: geometry buffers that stay FP32 when the model is cast to half
    _fp32 = ("coords", "token_ls", "gy", "gx")

    def _apply(self, fn, recurse=True):
        orig = {k: self._buffers.get(k) for k in self._fp32}
        super()._apply(fn, recurse=recurse)
        for k, prev in orig.items():
            cur = self._buffers.get(k)
            if prev is not None and cur is not None and prev.is_floating_point():
                self._buffers[k] = prev.to(device=cur.device, dtype=torch.float32)
        return self


class UniformView(_Geometry):
    """``U``: the uniform resize of the baselines; no unwarp grid."""

    def __init__(self, frame_hw: Tuple[int, int], warp_hw: Tuple[int, int], patch: int = 16):
        super().__init__(frame_hw, warp_hw, patch)
        ones_y, ones_x = torch.ones(64), torch.ones(128)
        ht, wt = self.token_hw
        self.register_buffer("coords", _token_coords(ones_y, ones_x, ht, wt), persistent=False)
        self.register_buffer("token_ls", torch.zeros(ht * wt, 2), persistent=False)
        self.register_buffer("log_scale", torch.zeros(1, 2, *self.warp_hw), persistent=False)

    def forward(self, frame: torch.Tensor) -> WarpOut:
        img = F.interpolate(frame, size=self.warp_hw, mode="bilinear", align_corners=False, antialias=True)
        b = frame.shape[0]
        return WarpOut(img, self.log_scale.to(frame.dtype).expand(b, -1, -1, -1), self.coords, self.token_ls, None)


class StaticWarp(_Geometry):
    """``W1``: a fixed density prior; everything but the two matmuls is precomputed."""

    def __init__(self, frame_hw: Tuple[int, int], warp_hw: Tuple[int, int], dy: torch.Tensor, dx: torch.Tensor,
                 d_min: float = 0.5, d_max: Optional[float] = None, patch: int = 16):
        super().__init__(frame_hw, warp_hw, patch)
        h_f, w_f = self.frame_hw
        h_w, w_w = self.warp_hw
        sy, sx = h_w / h_f, w_w / w_f
        d_max = float(d_max) if d_max is not None else 1.0 / min(sy, sx)
        dy = clip_axis_density(dy, d_min, d_max)
        dx = clip_axis_density(dx, d_min, d_max)
        ey, _, lsy = axis_edges(dy, h_w)
        ex, _, lsx = axis_edges(dx, w_w)
        self.register_buffer("my", axis_matrix(ey, h_f, axis_taps(sy, d_min)), persistent=False)
        self.register_buffer("mxt", axis_matrix(ex, w_f, axis_taps(sx, d_min)).t().contiguous(), persistent=False)
        ls = torch.stack([lsy.view(h_w, 1).expand(h_w, w_w), lsx.view(1, w_w).expand(h_w, w_w)], 0)[None]
        self.register_buffer("log_scale", ls, persistent=False)
        ht, wt = self.token_hw
        self.register_buffer("coords", _token_coords(dy, dx, ht, wt), persistent=False)
        self.register_buffer("token_ls", _token_log_scale(lsy, lsx, ht, wt), persistent=False)
        self.register_buffer("gy", unwarp_axis(dy, h_f), persistent=False)
        self.register_buffer("gx", unwarp_axis(dx, w_f), persistent=False)

    def forward(self, frame: torch.Tensor) -> WarpOut:
        my, mxt = self.my.to(frame.dtype), self.mxt.to(frame.dtype)
        img = torch.matmul(torch.matmul(my, frame), mxt)
        b = frame.shape[0]
        return WarpOut(img, self.log_scale.to(frame.dtype).expand(b, -1, -1, -1), self.coords, self.token_ls,
                       (self.gy, self.gx))


class WarpFrontEnd1D(_Geometry):
    """``W2``: per-frame learned density, zero-initialised to the identity warp.

    ``alpha`` (buffer, 0..1) blends the predicted density with the uniform one,
    for the warm-up ramp of guardrail 4. Batch 1 at inference (the density
    is shared by the batch: its mean over the batch)."""

    def __init__(self, frame_hw: Tuple[int, int], warp_hw: Tuple[int, int], d_min: float = 0.5,
                 d_max: Optional[float] = None, rounds: int = 12, patch: int = 16, alpha: float = 1.0):
        super().__init__(frame_hw, warp_hw, patch)
        h_f, w_f = self.frame_hw
        h_w, w_w = self.warp_hw
        self.sy, self.sx = h_w / h_f, w_w / w_f
        self.d_min = float(d_min)
        self.d_max = float(d_max) if d_max is not None else 1.0 / min(self.sy, self.sx)
        self.rounds = int(rounds)
        self.taps_y, self.taps_x = axis_taps(self.sy, self.d_min), axis_taps(self.sx, self.d_min)
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=1, padding=1, bias=False), nn.BatchNorm2d(64), nn.SiLU(inplace=True),
            nn.Conv2d(64, 1, 1, bias=True),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer("alpha", torch.tensor(float(alpha)), persistent=True)

    def raw_densities(self, frame: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Per-sample axis densities before clipping, mean 1: ``(B, h/16)`` and ``(B, w/16)``."""
        low = F.avg_pool2d(frame, kernel_size=8, stride=8)
        sal = F.softplus(self.net(low).float()).mean(dim=1)  # (B, h/16, w/16)
        a = self.alpha.float()
        my_ = sal.mean(dim=2)
        mx_ = sal.mean(dim=1)
        dy = (1.0 - a) + a * my_ / my_.mean(dim=1, keepdim=True).clamp(min=1e-6)
        dx = (1.0 - a) + a * mx_ / mx_.mean(dim=1, keepdim=True).clamp(min=1e-6)
        return dy, dx

    def densities(self, frame: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Clipped per-sample densities ``(B, n_y)``, ``(B, n_x)``."""
        dy, dx = self.raw_densities(frame)
        return (torch.stack([clip_axis_density(d, self.d_min, self.d_max, self.rounds) for d in dy]),
                torch.stack([clip_axis_density(d, self.d_min, self.d_max, self.rounds) for d in dx]))

    def forward(self, frame: torch.Tensor) -> WarpOut:
        """One warp per sample. At batch 1 the geometry is unbatched (``coords`` ``(N, 2)``,
        grid 1-D), as in Gate 0; at batch B it carries a leading batch dimension."""
        h_f, w_f = self.frame_hw
        h_w, w_w = self.warp_hw
        ht, wt = self.token_hw
        rdy, rdx = self.raw_densities(frame)
        imgs, lss, crd, tls, gys, gxs = [], [], [], [], [], []
        for i in range(frame.shape[0]):
            dy = clip_axis_density(rdy[i], self.d_min, self.d_max, self.rounds)
            dx = clip_axis_density(rdx[i], self.d_min, self.d_max, self.rounds)
            ey, _, lsy = axis_edges(dy, h_w)
            ex, _, lsx = axis_edges(dx, w_w)
            my = axis_matrix(ey, h_f, self.taps_y, frame.dtype)
            mxt = axis_matrix(ex, w_f, self.taps_x, frame.dtype).t()
            imgs.append(torch.matmul(torch.matmul(my, frame[i]), mxt))
            lss.append(torch.stack([lsy.view(h_w, 1).expand(h_w, w_w), lsx.view(1, w_w).expand(h_w, w_w)], 0))
            crd.append(_token_coords(dy, dx, ht, wt))
            tls.append(_token_log_scale(lsy, lsx, ht, wt))
            gys.append(unwarp_axis(dy, h_f))
            gxs.append(unwarp_axis(dx, w_f))
        img = torch.stack(imgs)
        ls = torch.stack(lss).to(frame.dtype)
        if frame.shape[0] == 1:
            return WarpOut(img, ls, crd[0], tls[0], (gys[0], gxs[0]), (rdy, rdx))
        return WarpOut(img, ls, torch.stack(crd), torch.stack(tls), (torch.stack(gys), torch.stack(gxs)), (rdy, rdx))
