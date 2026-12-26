"""Gate 0b network candidates (2026-12-22): cheaper per pixel than ``WarpDINOv3SegNet``.

Session 1 of the envelope timing showed our model is more accurate than every baseline at the
same input size, but 2-3x dearer per pixel (U @384: 13.5 ms vs YOLO26m 7.7 ms, YOLO26s 4.5 ms),
so at equal T4 time it sits 2.4-3 mIoU under the hull. The candidates below attack the cost
per pixel while keeping the frame-in / labels-out contract of ``WarpDINOv3SegNet``:

* ``HiResStemNet`` - the ViT runs at a lower height (``vit_hw``) while the dense detail stem and
  the fpn4 decoder run on a larger warped image (``stem_scale`` x ``vit_hw``). What we lose at 384
  is mostly thin classes and the horizon band, i.e. resolution, which a conv path buys cheaply.
* ``WarpConvNeXtSegNet`` - DINOv3's distilled ConvNeXt (timm ``convnext_tiny/small``,
  ``*.dinov3_lvd1689m``) instead of ViT-S: no attention kernels (weak on the T4), native
  stride 4/8/16/32 features, same warp front ends (U / W1).

Latency only for now: random weights, U and W1 (W2's learned front end adds ~1.2 ms, measured).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .frontend import StaticWarp, UniformView, horizon_prior, unwarp_labels
from .model import WarpDINOv3SegNet, conv_bn_act, fuse_conv_bn_sequential

__all__ = ["HiResStemNet", "WarpConvNeXtSegNet"]


def _scaled(hw: Tuple[int, int], s: float) -> Tuple[int, int]:
    return (int(round(hw[0] * s / 32)) * 32, int(round(hw[1] * s / 32)) * 32)


class HiResStemNet(WarpDINOv3SegNet):
    """ViT at ``vit_hw``; detail stem + fpn4 decoder at ``stem_scale * vit_hw`` (same warp)."""

    def __init__(self, mode: str = "U", vit_hw: Tuple[int, int] = (320, 640), stem_scale: float = 2.0,
                 depth: int = 12, **kw):
        stem_hw = _scaled(vit_hw, stem_scale)
        super().__init__(mode=mode, warp_hw=stem_hw, head="fpn4", depth=depth, **kw)
        if mode == "W2":
            raise ValueError("HiResStemNet: U / W1 only (latency candidates)")
        self.vit_hw = tuple(int(v) for v in vit_hw)
        self.stem_scale = float(stem_scale)
        if any(v % 16 for v in self.vit_hw):
            raise ValueError(f"vit_hw {self.vit_hw} must be multiples of 16")
        self.vit_front = self._make_front(self.vit_hw)  # only its token coordinates are used

    @property
    def input_hw(self) -> Tuple[int, int]:
        """The size training and evaluation speak of: the ViT's (the stem runs at ``stem_scale`` x it)."""
        return self.vit_hw

    def set_warp_hw(self, warp_hw: Tuple[int, int]) -> "HiResStemNet":
        """``warp_hw`` is the ViT size here; the stem / front end follow at ``stem_scale`` x it."""
        hw = tuple(int(v) for v in warp_hw)
        if hw == getattr(self, "vit_hw", None):
            return self
        super().set_warp_hw(_scaled(hw, self.stem_scale))
        self.vit_hw = hw
        self.vit_front = self._make_front(hw).to(self.mean.device)
        return self

    def logits(self, frame: torch.Tensor):
        w = self.front(frame)  # warped image at the stem size
        img = (w.image - self.mean.to(w.image.dtype)) / self.std.to(w.image.dtype)
        img_v = F.interpolate(img, size=self.vit_hw, mode="bilinear", align_corners=False, antialias=True)
        if self.geometry_aware:
            coords, tls = self.vit_front.coords, self.vit_front.token_ls
        else:
            coords, tls = self.uniform_grid.coords, None
        taps, _ = self.vit(img_v, coords, tls)
        x5 = torch.cat([img, w.log_scale], dim=1) if self.geometry_aware else img
        f4 = self.s4(self.s2(x5))
        f8 = self.s8(f4)
        size4 = f4.shape[-2:]
        v = self.latv(torch.cat(taps, dim=1))
        fused = (self.lat4(f4)
                 + F.interpolate(self.lat8(f8), size=size4, mode="bilinear", align_corners=False)
                 + F.interpolate(v, size=size4, mode="bilinear", align_corners=False))
        return self.cls(self.fuse4(fused)), w

    def describe(self) -> dict:
        d = super().describe()
        d.update({"variant": "hires_stem", "vit_hw": list(self.vit_hw), "stem_hw": list(self.warp_hw),
                  "stem_scale": self.stem_scale})
        return d


class WarpConvNeXtSegNet(nn.Module):
    """U / W1 front end -> timm ConvNeXt (features at 1/4..1/32) -> FPN to 1/4 -> classes -> unwarp."""

    def __init__(self, mode: str = "U", warp_hw: Tuple[int, int] = (384, 768),
                 frame_hw: Tuple[int, int] = (1024, 2048), backbone: str = "convnext_tiny",
                 num_classes: int = 19, dec_ch: int = 128, pretrained: bool = False,
                 prior: Optional[Tuple[torch.Tensor, torch.Tensor]] = None):
        super().__init__()
        import timm

        if mode not in ("U", "W1"):
            raise ValueError("WarpConvNeXtSegNet: U / W1 only")
        self.mode, self.backbone_name = mode, backbone
        self.frame_hw = tuple(int(v) for v in frame_hw)
        self.warp_hw = tuple(int(v) for v in warp_hw)
        if mode == "U":
            self.front = UniformView(self.frame_hw, self.warp_hw)
        else:
            dy, dx = prior if prior is not None else horizon_prior()
            self.front = StaticWarp(self.frame_hw, self.warp_hw, torch.as_tensor(dy).float(),
                                    torch.as_tensor(dx).float())
        self.register_buffer("mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1), persistent=False)
        self.backbone = timm.create_model(backbone, pretrained=pretrained, features_only=True)
        chs = self.backbone.feature_info.channels()
        self.lats = nn.ModuleList(nn.Conv2d(c, dec_ch, 1, bias=False) for c in chs)
        self.fuse4 = conv_bn_act(dec_ch, dec_ch, 3)
        self.cls = nn.Conv2d(dec_ch, num_classes, 1)

    def logits(self, frame: torch.Tensor):
        w = self.front(frame)
        img = (w.image - self.mean.to(w.image.dtype)) / self.std.to(w.image.dtype)
        feats = self.backbone(img)
        size4 = feats[0].shape[-2:]
        fused = self.lats[0](feats[0])
        for lat, f in zip(self.lats[1:], feats[1:]):
            fused = fused + F.interpolate(lat(f), size=size4, mode="bilinear", align_corners=False)
        return self.cls(self.fuse4(fused)), w

    def forward(self, frame: torch.Tensor) -> torch.Tensor:
        logits, w = self.logits(frame)
        return unwarp_labels(logits, w.grid, self.frame_hw)

    def fuse_bn(self) -> "WarpConvNeXtSegNet":
        fuse_conv_bn_sequential(self)
        return self

    def describe(self) -> dict:
        return {"variant": "convnext", "mode": self.mode, "backbone": self.backbone_name,
                "warp_hw": list(self.warp_hw), "params_m": sum(p.numel() for p in self.parameters()) / 1e6}
