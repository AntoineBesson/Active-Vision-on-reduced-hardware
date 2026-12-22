"""Gate 0b candidates: frame-size labels out, BN folding exact, the case lists build."""

import torch

from scripts import gate0b_variants as g0b
from warp_seg.variants import HiResStemNet, WarpConvNeXtSegNet

FRAME = (128, 256)


def _check(net):
    net.eval()
    x = torch.rand(1, 3, *FRAME)
    with torch.no_grad():
        ref, _ = net.logits(x)
        y = net(x)
        net.fuse_bn()
        fused, _ = net.logits(x)
    assert y.shape == (1, *FRAME) and y.dtype == torch.int64
    assert torch.allclose(ref, fused, atol=1e-4, rtol=1e-4)
    return ref


def test_hires_stem_shapes_and_fold():
    for mode in ("U", "W1"):
        net = HiResStemNet(mode=mode, vit_hw=(32, 64), stem_scale=2.0, depth=2, frame_hw=FRAME)
        assert net.warp_hw == (64, 128) and net.vit_hw == (32, 64)
        logits = _check(net)
        assert logits.shape[-2:] == (16, 32)  # 1/4 of the stem size, not of the ViT size


def test_convnext_shapes_and_fold():
    for mode in ("U", "W1"):
        net = WarpConvNeXtSegNet(mode=mode, warp_hw=(64, 128), frame_hw=FRAME, backbone="convnext_atto")
        assert _check(net).shape[-2:] == (16, 32)


def test_case_lists():
    for part in g0b.PARTS:
        for quick in (True, False):
            specs = g0b.case_specs(part, quick)
            assert specs and len({s["name"] for s in specs}) == len(specs)
