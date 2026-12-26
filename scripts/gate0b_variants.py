"""Gate 0b: T4 latency of the cheaper-per-pixel network candidates (2026-12-22).

Same protocol and code path as Gate 0 (``scripts/gate0_warp_dinov3.py``: FP16, batch 1, BN folded,
CUDA graphs, interleaved rounds, PIDNet-S 0.75 / 1.0 anchors in every chunk, NVML telemetry),
random weights, 1024x2048 frame in, labels out. Only the cases differ:

``ref``       today's model: U fpn4 L12 at 384 / 448 / 512 (re-timed in this session)
``hires``     ``HiResStemNet``: ViT at 256 / 320 / 384, detail stem + fpn4 at 1.5x and 2x that height
``convnext``  ``WarpConvNeXtSegNet``: ConvNeXt-T and -S at 384 / 448 / 512 / 576 / 640 (U), W1 at 384 / 512
``depth``     U fpn4 with 8 and 10 blocks at 384 / 448 / 512

    python -m scripts.gate0b_variants --dry-run            # CPU: build each case, check the output
    python -m scripts.gate0b_variants --session g0b-s1 --strict-t4
    python -m scripts.gate0b_variants --report experiments/warp_seg/gate0b/gate0_g0b-s1.json
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts import gate0_warp_dinov3 as g0  # noqa: E402

import torch.nn as nn  # noqa: E402

PARTS = ("ref", "hires", "convnext", "depth")
VIT_HEIGHTS = (256, 320, 384)
STEM_SCALES = (1.5, 2.0)
CNX_HEIGHTS = (384, 448, 512, 576, 640)


def _variant(kind: str, mode: str, height: int, extra: Any, fused: bool,
             device: str = "cuda") -> Tuple[Callable, nn.Module, Dict[str, Any]]:
    from warp_seg.model import WarpDINOv3SegNet
    from warp_seg.variants import HiResStemNet, WarpConvNeXtSegNet

    if kind == "hires":
        net = HiResStemNet(mode=mode, vit_hw=(height, 2 * height), stem_scale=float(extra))
        eff_h = net.warp_hw[0]
    elif kind == "convnext":
        net = WarpConvNeXtSegNet(mode=mode, warp_hw=(height, 2 * height), backbone=str(extra))
        eff_h = height
    elif kind == "depth":
        net = WarpDINOv3SegNet(mode=mode, warp_hw=(height, 2 * height), head="fpn4", depth=int(extra))
        eff_h = height
    else:
        raise ValueError(kind)
    net = net.eval()
    if fused:
        net.fuse_bn()
    net = g0._to(net, device)
    info = dict(net.describe())
    info.update({"model": f"variant_{kind}", "height": height, "eff_height": eff_h,
                 "scale": eff_h / g0.FRAME[0], "bn_fused": fused, "bn_after": g0.count_bn(net)})
    return net, net, info


def case_specs(part: str, quick: bool) -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = []
    if part == "ref":
        for h in ((384,) if quick else (384, 448, 512)):
            specs.append({"name": f"ref/U/{h}/fpn4/L12", "kind": "ours", "args": ("U", h, "fpn4", 12, True)})
    elif part == "hires":
        for h in ((320,) if quick else VIT_HEIGHTS):
            for s in ((2.0,) if quick else STEM_SCALES):
                specs.append({"name": f"hires/U/vit{h}/stem{s:g}", "kind": "variant",
                              "args": ("hires", "U", h, s, True)})
        if not quick:
            specs.append({"name": "hires/W1/vit320/stem2", "kind": "variant", "args": ("hires", "W1", 320, 2.0, True)})
    elif part == "convnext":
        for bb in (("convnext_tiny",) if quick else ("convnext_tiny", "convnext_small")):
            for h in ((384,) if quick else CNX_HEIGHTS):
                specs.append({"name": f"convnext/U/{bb}/{h}", "kind": "variant", "args": ("convnext", "U", h, bb, True)})
        if not quick:
            for h in (384, 512):
                specs.append({"name": f"convnext/W1/convnext_tiny/{h}", "kind": "variant",
                              "args": ("convnext", "W1", h, "convnext_tiny", True)})
    elif part == "depth":
        for d in ((8,) if quick else (8, 10)):
            for h in ((384,) if quick else (384, 448, 512)):
                specs.append({"name": f"depth/U/{h}/L{d}", "kind": "variant", "args": ("depth", "U", h, d, True)})
    else:
        raise ValueError(f"unknown part {part!r}; known: {PARTS}")
    return specs


def install() -> None:
    """Point Gate 0's runner at these cases (same timing code, same JSON layout)."""
    g0.PARTS = PARTS
    g0.case_specs = case_specs
    g0.BUILDERS["variant"] = _variant


def main(argv=None) -> None:
    install()
    argv = list(sys.argv[1:] if argv is None else argv)
    if not any(a == "--out" or a.startswith("--out=") for a in argv):
        argv += ["--out", str(g0.REPO_ROOT / "experiments" / "warp_seg" / "gate0b")]
    g0.main(argv)


if __name__ == "__main__":
    main()
