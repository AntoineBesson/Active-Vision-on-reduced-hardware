"""``WarpDINOv3SegNet`` (plan 2026-12-18, section 3): one pass, frame in, labels out.

    frame (B, 3, H, W) -> front end (U | W1 | W2) -> normalise
      -> DINOv3 ViT-S/16 with scene-coordinate RoPE (taps at {L/2, 3L/4, L})
      -> dense 3x3 detail stem on [RGB, log s_y, log s_x] (heads fpn4 / fpn2)
      -> decoder: fpn4 (1/4 warped) | fpn2 (1/2 warped) | eomt (queries, no stem)
      -> unwarp (u1 grid_sample; bilinear upsample for U) -> argmax

``forward`` returns ``(B, H, W)`` int64 labels, as the baselines'
end-to-end path in ``scripts/latency_floor.py`` (``fullframe_fn``) does, so
the two are timed on the same contract. ``logits`` returns the logits at the
decoder's resolution (for training and tests).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dinov3_rope import DINOv3SceneRoPE
from .frontend import StaticWarp, UniformView, WarpFrontEnd1D, WarpOut, horizon_prior, unwarp_labels

__all__ = ["WarpDINOv3SegNet", "MODES", "HEADS", "fuse_conv_bn_sequential"]

MODES = ("U", "W1", "W2")
HEADS = ("fpn4", "fpn2", "eomt")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def conv_bn_act(cin: int, cout: int, k: int = 3, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, k, stride=stride, padding=k // 2, bias=False),
                         nn.BatchNorm2d(cout), nn.SiLU(inplace=True))


def dense_stage(cin: int, cout: int, stride: int = 2, depth: int = 2) -> nn.Sequential:
    layers = [conv_bn_act(cin, cout, 3, stride)] + [conv_bn_act(cout, cout, 3, 1) for _ in range(depth - 1)]
    return nn.Sequential(*layers)


def _fuse_seq(seq: nn.Sequential) -> nn.Sequential:
    from torch.nn.utils.fusion import fuse_conv_bn_eval

    kids, out, i = list(seq.children()), [], 0
    while i < len(kids):
        k = kids[i]
        if i + 1 < len(kids) and isinstance(k, nn.Conv2d) and isinstance(kids[i + 1], nn.BatchNorm2d):
            out.append(fuse_conv_bn_eval(k, kids[i + 1]))
            i += 2
            continue
        out.append(_fuse_seq(k) if isinstance(k, nn.Sequential) else fuse_conv_bn_sequential(k))
        i += 1
    return nn.Sequential(*out)


def fuse_conv_bn_sequential(module: nn.Module) -> nn.Module:
    """Fold every ``Conv2d -> BatchNorm2d`` pair that sits consecutively in an
    ``nn.Sequential`` (eval mode), at any nesting depth. Exact; this model's layout."""
    module.eval()
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Sequential):
            setattr(module, name, _fuse_seq(child))
        else:
            fuse_conv_bn_sequential(child)
    return module


class LayerNorm2d(nn.LayerNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ScaleBlock(nn.Module):
    """EoMT upscaling block: 2x transposed conv, depthwise 3x3, LayerNorm2d."""

    def __init__(self, dim: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(dim, dim, 2, stride=2)
        self.act = nn.GELU()
        self.dw = nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False)
        self.norm = LayerNorm2d(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.dw(self.act(self.up(x))))


class WarpDINOv3SegNet(nn.Module):
    def __init__(
        self,
        mode: str = "W2",
        warp_hw: Tuple[int, int] = (384, 768),
        frame_hw: Tuple[int, int] = (1024, 2048),
        head: str = "fpn4",
        depth: int = 12,
        num_classes: int = 19,
        dec_ch: int = 128,
        num_queries: int = 200,
        query_blocks: int = 4,
        pretrained: bool = False,
        checkpoint_path: Optional[str] = None,
        prior: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        geometry_aware: bool = True,
    ):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode {mode!r} not in {MODES}")
        if head not in HEADS:
            raise ValueError(f"head {head!r} not in {HEADS}")
        self.mode, self.head_type = mode, head
        self.frame_hw = tuple(int(v) for v in frame_hw)
        self.warp_hw = tuple(int(v) for v in warp_hw)
        self.num_classes = int(num_classes)
        # geometry_aware=False is ablation W3: uniform RoPE, no log-scale inputs
        self.geometry_aware = bool(geometry_aware)
        if mode == "W1":  # the static prior is part of the model: saved with the weights
            dy, dx = prior if prior is not None else horizon_prior()
            self.register_buffer("w1_prior_dy", torch.as_tensor(dy, dtype=torch.float32).clone())
            self.register_buffer("w1_prior_dx", torch.as_tensor(dx, dtype=torch.float32).clone())
            self.register_load_state_dict_post_hook(lambda module, keys: module._reset_fronts())
        self.front = self._make_front(self.warp_hw)
        if not self.geometry_aware:  # W3: the uniform grid's coordinates (FP32 inside UniformView)
            self.uniform_grid = UniformView(frame_hw, warp_hw)
        # per-height front ends for multi-height training (guardrail 5); not registered, so the
        # state dict does not depend on which heights were visited. W2's learned net is shared.
        self._fronts: Dict[Tuple[int, int], Tuple[nn.Module, Optional[nn.Module]]] = {
            self.warp_hw: (self.front, getattr(self, "uniform_grid", None))}
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        nq = num_queries if head == "eomt" else 0
        self.vit = DINOv3SceneRoPE(depth=depth, pretrained=pretrained, checkpoint_path=checkpoint_path,
                                   num_queries=nq, query_blocks=query_blocks,
                                   scale_embed=self.geometry_aware)
        d = self.vit.dim
        if head in ("fpn4", "fpn2"):
            cin = 5 if self.geometry_aware else 3
            self.s2 = dense_stage(cin, 32, stride=2, depth=1)  # 1/2
            self.s4 = dense_stage(32, 64, stride=2, depth=2)  # 1/4
            self.s8 = dense_stage(64, 128, stride=2, depth=2)  # 1/8
            self.lat4 = nn.Conv2d(64, dec_ch, 1, bias=False)
            self.lat8 = nn.Conv2d(128, dec_ch, 1, bias=False)
            self.latv = nn.Conv2d(d * len(self.vit.taps), dec_ch, 1, bias=False)
            self.fuse4 = conv_bn_act(dec_ch, dec_ch, 3)
            if head == "fpn4":
                self.cls = nn.Conv2d(dec_ch, num_classes, 1)
            else:
                self.red4 = nn.Conv2d(dec_ch, 64, 1, bias=False)
                self.lat2 = nn.Conv2d(32, 64, 1, bias=False)
                self.fuse2 = conv_bn_act(64, 64, 3)
                self.cls = nn.Conv2d(64, num_classes, 1)
        else:
            self.up = nn.Sequential(ScaleBlock(d), ScaleBlock(d))  # 1/16 -> 1/4
            self.class_head = nn.Linear(d, num_classes + 1)  # + "no object"
            self.mask_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))

    # ------------------------------------------------------------------ #
    def _make_front(self, warp_hw: Tuple[int, int]) -> nn.Module:
        if self.mode == "U":
            return UniformView(self.frame_hw, warp_hw)
        if self.mode == "W1":
            return StaticWarp(self.frame_hw, warp_hw, self.w1_prior_dy.detach().float().cpu(),
                              self.w1_prior_dx.detach().float().cpu()).to(self.w1_prior_dy.device)
        return WarpFrontEnd1D(self.frame_hw, warp_hw)

    def _reset_fronts(self) -> None:
        """Drop the cached front ends of other sizes (they are rebuilt on use) and, for W1, rebuild the
        current one from the prior buffers: after a state-dict load or a BN fold the cache is stale."""
        if self.mode == "W1":
            self.front = self._make_front(self.warp_hw)
        self._fronts = {self.warp_hw: (self.front, getattr(self, "uniform_grid", None))}

    def set_warp_hw(self, warp_hw: Tuple[int, int]) -> "WarpDINOv3SegNet":
        """Switch the warped (network input) size, keeping every learned weight.

        The ViT, stem and decoder are size-agnostic; only the front end's geometry depends on
        the size. Front ends are cached per size and moved to this model's device on use. For
        W2 the saliency net and ``alpha`` are the same objects at every size."""
        hw = tuple(int(v) for v in warp_hw)
        if hw == self.warp_hw:
            return self
        if hw not in self._fronts:
            front = self._make_front(hw)
            if self.mode == "W2":
                front.net = self.front.net
                front._buffers["alpha"] = self.front._buffers["alpha"]
            grid = UniformView(self.frame_hw, hw) if not self.geometry_aware else None
            self._fronts[hw] = (front, grid)
        front, grid = self._fronts[hw]
        dev = self.mean.device
        front.to(dev)
        front.train(self.training)
        if self.mode == "W2":  # the shared alpha buffer may have been replaced by .to()
            front._buffers["alpha"] = self.front._buffers["alpha"]
        self.front = front
        if grid is not None:
            self.uniform_grid = grid.to(dev)
        self.warp_hw = hw
        return self

    def _rope_inputs(self, w: WarpOut) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if not self.geometry_aware:
            return self.uniform_grid.coords, None
        return w.coords, w.token_log_scale

    def logits(self, frame: torch.Tensor) -> Tuple[torch.Tensor, WarpOut]:
        w = self.front(frame)
        img = (w.image - self.mean.to(w.image.dtype)) / self.std.to(w.image.dtype)
        coords, tls = self._rope_inputs(w)
        taps, queries = self.vit(img, coords, tls)
        if self.head_type == "eomt":
            feat = self.up(taps[-1])  # (B, D, h/4, w/4)
            cls = self.class_head(queries).softmax(-1)[..., :-1]  # (B, Q, C)
            emb = self.mask_head(queries)  # (B, Q, D)
            masks = torch.einsum("bqd,bdhw->bqhw", emb, feat).sigmoid()
            return torch.einsum("bqc,bqhw->bchw", cls, masks), w
        x5 = torch.cat([img, w.log_scale], dim=1) if self.geometry_aware else img
        f2 = self.s2(x5)
        f4 = self.s4(f2)
        f8 = self.s8(f4)
        size4 = f4.shape[-2:]
        v = self.latv(torch.cat(taps, dim=1))
        fused = (self.lat4(f4)
                 + F.interpolate(self.lat8(f8), size=size4, mode="bilinear", align_corners=False)
                 + F.interpolate(v, size=size4, mode="bilinear", align_corners=False))
        fused = self.fuse4(fused)
        if self.head_type == "fpn4":
            return self.cls(fused), w
        up = F.interpolate(self.red4(fused), size=f2.shape[-2:], mode="bilinear", align_corners=False)
        return self.cls(self.fuse2(up + self.lat2(f2))), w

    def forward(self, frame: torch.Tensor) -> torch.Tensor:
        logits, w = self.logits(frame)
        return unwarp_labels(logits, w.grid, self.frame_hw)

    def fuse_bn(self) -> "WarpDINOv3SegNet":
        """Fold the BatchNorms of the stem, decoder and saliency net (deployment form)."""
        fuse_conv_bn_sequential(self)
        self._reset_fronts()  # other sizes' cached fronts would keep the unfused saliency net
        return self

    def describe(self) -> dict:
        return {"mode": self.mode, "head": self.head_type, "warp_hw": list(self.warp_hw), "depth": self.vit.depth,
                "taps": list(self.vit.taps), "geometry_aware": self.geometry_aware,
                "params_m": sum(p.numel() for p in self.parameters()) / 1e6}
