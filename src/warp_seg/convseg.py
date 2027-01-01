"""``ConvSegNet``: our own convolutional network (plan of 2026-12-22), teachers at training time only.

    frame -> front end (U | W1) -> normalise -> ImageNet-pretrained conv encoder (timm; 1/8, 1/16, 1/32)
      -> context block on 1/32 (pooling pyramid + global mean) -> top-down 3x3 decoder to 1/8
      -> classes -> upsample (U) or unwarp (W1) -> argmax

No attention and no depthwise convolution of ours: wide dense 3x3 kernels are what the T4 runs best.
Same frame-in / labels-out contract as ``WarpDINOv3SegNet``, so both are timed by the same code.
"""

from __future__ import annotations

import copy
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .frontend import StaticWarp, UniformView, WarpOut, horizon_prior, unwarp_labels
from .model import IMAGENET_MEAN, IMAGENET_STD, conv_bn_act, fuse_conv_bn_sequential

__all__ = ["ConvSegNet", "ENCODERS", "DEEPER", "make_encoder", "added_blocks"]

#: short name -> timm model with public ImageNet weights
ENCODERS = {
    "hgnetv2_b2": "hgnetv2_b2.ssld_stage2_ft_in1k",
    "repvgg_a0": "repvgg_a0.rvgg_in1k",
    "resnet18d": "resnet18d.ra2_in1k",
    "repvgg_a1": "repvgg_a1.rvgg_in1k",
    "hgnetv2_b4": "hgnetv2_b4.ssld_stage2_ft_in1k",
}
#: a RepVGG encoder with more blocks at the end of one stage: (encoder, stage, number of added blocks)
DEEPER = {"repvgg_a1_d2": ("repvgg_a1", "stages_2", 2)}


def make_encoder(name: str, pretrained: bool = False) -> nn.Module:
    """timm ``features_only`` network giving 1/8, 1/16 and 1/32. The blocks added by ``DEEPER`` start with their two
    convolution branches at zero, so only their identity branch acts (``pretrain.match_identity`` makes that exact)."""
    import timm

    base, stage, extra = DEEPER.get(name, (name, None, 0))
    if base not in ENCODERS:
        raise ValueError(f"encoder {name!r} not in {sorted([*ENCODERS, *DEEPER])}")
    net = timm.create_model(ENCODERS[base], pretrained=pretrained, features_only=True, out_indices=(-3, -2, -1))
    for _ in range(extra):
        blocks = getattr(net, stage)
        new = copy.deepcopy(blocks[-1])
        for m in new.modules():
            if hasattr(m, "reset_parameters"):
                m.reset_parameters()
        nn.init.zeros_(new.conv_kxk.bn.weight)
        nn.init.zeros_(new.conv_1x1.bn.weight)
        blocks.append(new)
    return net


def added_blocks(name: str) -> List[str]:
    """Module names of the blocks ``DEEPER`` adds to this encoder."""
    if name not in DEEPER:
        return []
    base, stage, extra = DEEPER[name]
    n = len(getattr(make_encoder(base), stage))
    return [f"{stage}.{n + i}" for i in range(extra)]


class Context(nn.Module):
    """Three chained 5x5 max pools (as SPPF) and the global mean, merged by a 1x1 convolution."""

    def __init__(self, cin: int, ch: int):
        super().__init__()
        self.reduce = conv_bn_act(cin, ch, 1)
        self.merge = conv_bn_act(5 * ch, ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.reduce(x)
        out = [x]
        for _ in range(3):
            out.append(F.max_pool2d(out[-1], 5, stride=1, padding=2))
        out.append(x.mean((2, 3), keepdim=True).expand_as(x))
        return self.merge(torch.cat(out, dim=1))


class ConvSegNet(nn.Module):
    def __init__(self, mode: str = "U", warp_hw: Tuple[int, int] = (640, 1280),
                 frame_hw: Tuple[int, int] = (1024, 2048), encoder: str = "hgnetv2_b2", dec_ch: int = 128,
                 num_classes: int = 19, pretrained: bool = False,
                 prior: Optional[Tuple[torch.Tensor, torch.Tensor]] = None):
        super().__init__()
        if mode not in ("U", "W1"):
            raise ValueError(f"ConvSegNet: mode {mode!r} not in U, W1")
        self.mode, self.encoder_name, self.dec_ch = mode, encoder, int(dec_ch)
        self.frame_hw = tuple(int(v) for v in frame_hw)
        self.warp_hw = tuple(int(v) for v in warp_hw)
        if mode == "W1":  # saved with the weights: evaluation must use the training prior
            dy, dx = prior if prior is not None else horizon_prior()
            self.register_buffer("w1_prior_dy", torch.as_tensor(dy, dtype=torch.float32).clone())
            self.register_buffer("w1_prior_dx", torch.as_tensor(dx, dtype=torch.float32).clone())
            self.register_load_state_dict_post_hook(lambda module, keys: module._reset_fronts())
        self.front = self._make_front(self.warp_hw)
        self._fronts: Dict[Tuple[int, int], nn.Module] = {self.warp_hw: self.front}  # per height, not registered
        self.raw_input = False
        self.keep_features, self.kept = False, None  # training: the features a teacher is compared with
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.encoder = make_encoder(encoder, pretrained)
        if self.encoder.feature_info.reduction() != [8, 16, 32]:
            raise ValueError(f"{encoder}: features at 1/{self.encoder.feature_info.reduction()}, need 1/8, 1/16, 1/32")
        c8, c16, c32 = self.encoder.feature_info.channels()
        self.context = Context(c32, self.dec_ch)
        self.lat16, self.lat8 = conv_bn_act(c16, self.dec_ch, 1), conv_bn_act(c8, self.dec_ch, 1)
        self.fuse16, self.fuse8 = conv_bn_act(self.dec_ch, self.dec_ch, 3), conv_bn_act(self.dec_ch, self.dec_ch, 3)
        self.cls = nn.Conv2d(self.dec_ch, num_classes, 1)

    def _make_front(self, warp_hw: Tuple[int, int]) -> nn.Module:
        if any(v % 32 for v in warp_hw):
            raise ValueError(f"warp_hw {warp_hw} must be multiples of 32")
        if self.mode == "U":
            return UniformView(self.frame_hw, warp_hw)
        return StaticWarp(self.frame_hw, warp_hw, self.w1_prior_dy.detach().float().cpu(),
                          self.w1_prior_dx.detach().float().cpu()).to(self.w1_prior_dy.device)

    def _reset_fronts(self) -> None:
        self.front = self._make_front(self.warp_hw)
        self._fronts = {self.warp_hw: self.front}

    def set_warp_hw(self, warp_hw: Tuple[int, int]) -> "ConvSegNet":
        """Switch the network input size (multi-height training); every weight is shared."""
        hw = tuple(int(v) for v in warp_hw)
        if hw != self.warp_hw:
            if hw not in self._fronts:
                self._fronts[hw] = self._make_front(hw)
            self.front = self._fronts[hw].to(self.mean.device)
            self.warp_hw = hw
        return self

    def features(self, image: torch.Tensor) -> List[torch.Tensor]:
        """Encoder features at 1/8, 1/16, 1/32 (what a teacher's features would be compared with)."""
        return self.encoder((image - self.mean.to(image.dtype)) / self.std.to(image.dtype))

    def logits(self, frame: torch.Tensor) -> Tuple[torch.Tensor, WarpOut]:
        # raw_input: training on random crops, already at the scale the network should see
        w = WarpOut(frame, None, None, None, None) if self.raw_input and self.training else self.front(frame)
        f8, f16, f32 = self.features(w.image)
        if self.keep_features:
            self.kept = (w.image, f16, f32)
        x = self.context(f32)
        x = self.fuse16(self.lat16(f16) + F.interpolate(x, size=f16.shape[-2:], mode="bilinear", align_corners=False))
        x = self.fuse8(self.lat8(f8) + F.interpolate(x, size=f8.shape[-2:], mode="bilinear", align_corners=False))
        return self.cls(x), w

    def forward(self, frame: torch.Tensor) -> torch.Tensor:
        logits, w = self.logits(frame)
        return unwarp_labels(logits, w.grid, self.frame_hw)

    def fuse_bn(self) -> "ConvSegNet":
        """Deployment form: RepVGG branches merged, every BatchNorm folded into its convolution (exact)."""
        from torch.fx.experimental.optimization import fuse

        self.eval()
        for m in list(self.encoder.modules()):
            if hasattr(m, "reparameterize"):
                m.reparameterize()
        self.encoder = fuse(self.encoder)
        for name in ("context", "lat16", "lat8", "fuse16", "fuse8"):
            m = getattr(self, name)
            setattr(self, name, fuse_conv_bn_sequential(nn.Sequential(m))[0])
        left = [n for n, m in self.named_modules() if isinstance(m, nn.BatchNorm2d)]
        if left:
            raise RuntimeError(f"BatchNorms not folded: {left[:5]}")
        return self

    def describe(self) -> dict:
        return {"variant": "convseg", "mode": self.mode, "encoder": self.encoder_name, "dec_ch": self.dec_ch,
                "warp_hw": list(self.warp_hw), "params_m": sum(p.numel() for p in self.parameters()) / 1e6}
