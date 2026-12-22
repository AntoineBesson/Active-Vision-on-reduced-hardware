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


def test_hires_stem_multi_height_switch_and_train_model():
    from scripts.train_warp_seg import _model
    from warp_seg.train import TrainConfig, warp_hw

    net = HiResStemNet(mode="U", vit_hw=(32, 64), stem_scale=2.0, depth=2, frame_hw=FRAME)
    net.set_warp_hw((48, 96))
    assert net.input_hw == (48, 96) and net.warp_hw == (96, 192)
    with torch.no_grad():
        logits, _ = net.logits(torch.rand(1, 3, *FRAME))
    assert logits.shape[-2:] == (24, 48)
    net.set_warp_hw((32, 64))
    assert net.input_hw == (32, 64) and net.warp_hw == (64, 128)
    cfg = TrainConfig(name="t", heights=[32], frame_hw=FRAME, stem_scale=2.0, depth=2, pretrained=False)
    m = _model(cfg)
    assert isinstance(m, HiResStemNet) and m.input_hw == warp_hw(32, FRAME)
