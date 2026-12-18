"""WarpDINOv3SegNet pieces needed for Gate 0 (plan 2026-12-18, Task 2 tests 1-3 and 5 on CPU).

Losses (Task 2 test 4, ``ignore_index=255``) and training come with the training
harness; the CUDA-graph capture test runs in the Gate 0 notebook itself.
"""

import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from warp_seg.dinov3_rope import DINOv3SceneRoPE, default_taps  # noqa: E402
from warp_seg.frontend import (  # noqa: E402
    StaticWarp, UniformView, WarpFrontEnd1D, axis_edges, axis_matrix, clip_axis_density, horizon_prior, unwarp_axis,
)
from warp_seg.model import WarpDINOv3SegNet  # noqa: E402

FRAME = (256, 512)
WARP = (128, 256)


def _randomise_bn(model):
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.uniform_(-0.5, 0.5)
            m.running_var.uniform_(0.5, 1.5)
            m.weight.data.uniform_(0.5, 1.5)
            m.bias.data.uniform_(-0.2, 0.2)


def test_alpha_zero_matches_pretrained_dinov3():
    """Uniform scene coordinates + zero-init scale embedding = the stock DINOv3 forward."""
    torch.manual_seed(0)
    br = DINOv3SceneRoPE(depth=12).eval()
    img = torch.randn(1, 3, 128, 256)
    coords = UniformView(FRAME, (128, 256)).coords
    with torch.no_grad():
        taps, q = br(img, coords, torch.zeros(coords.shape[0], 2))
        ref = br.vit.forward_features(img)[:, br.npt:]
    assert q is None
    assert br.taps == (6, 9, 12)
    got = taps[-1].flatten(2).transpose(1, 2)
    assert (got - ref).abs().max().item() < 1e-5


def test_scene_coords_change_the_output():
    """Non-uniform coordinates must reach the attention (the RoPE is really replaced)."""
    torch.manual_seed(0)
    br = DINOv3SceneRoPE(depth=2).eval()
    for name, p in br.named_parameters():  # random init has layer scale 1e-5: blocks ~ identity
        if "gamma" in name:
            p.data.fill_(1.0)
    img = torch.randn(1, 3, 64, 128)
    coords = UniformView((64, 128), (64, 128)).coords
    with torch.no_grad():
        a, _ = br(img, coords)
        b, _ = br(img, coords * 0.5)
    assert (a[-1] - b[-1]).abs().max().item() > 1e-3


def test_queries_get_identity_rotation():
    """EoMT queries inserted for the last blocks leave the earlier blocks' patch tokens alone."""
    torch.manual_seed(0)
    br = DINOv3SceneRoPE(depth=4, taps=(2, 4), num_queries=10, query_blocks=2).eval()
    img = torch.randn(1, 3, 64, 128)
    coords = UniformView((64, 128), (64, 128)).coords
    with torch.no_grad():
        taps, q = br(img, coords)
        br.num_queries = 0
        ref, _ = br(img, coords)
    assert q.shape == (1, 10, br.dim)
    assert (taps[0] - ref[0]).abs().max().item() < 1e-6  # block 2: before the queries
    assert taps[1].shape == ref[1].shape


def test_default_taps():
    assert default_taps(12) == (6, 9, 12)
    assert default_taps(8) == (4, 6, 8)


def test_zero_init_frontend_is_identity():
    torch.manual_seed(0)
    fe = WarpFrontEnd1D(FRAME, WARP).eval()
    frame = torch.rand(1, 3, *FRAME)
    dy, dx = fe.densities(frame)
    assert torch.allclose(dy, torch.ones_like(dy), atol=1e-6)
    assert torch.allclose(dx, torch.ones_like(dx), atol=1e-6)
    w, u = fe(frame), UniformView(FRAME, WARP)(frame)
    # the r2 tent filter is PyTorch's antialiased bilinear resize
    assert (w.image - u.image).abs().max().item() < 1e-4
    assert torch.allclose(w.coords, u.coords)
    assert w.log_scale.abs().max().item() < 1e-4


def test_density_clip_and_unwarp_inverse():
    dy, _ = horizon_prior(64, 128, gain=6.0)
    d = clip_axis_density(dy, 0.5, 2.0)
    assert abs(d.mean().item() - 1.0) < 1e-4 and d.min().item() >= 0.5 - 1e-6 and d.max().item() <= 2.0 + 1e-6
    edges, centres, log_s = axis_edges(d, 128)
    assert torch.all(edges[1:] >= edges[:-1])
    # magnified where the density is high: log scale < 0 there
    assert log_s.min().item() < -0.3 and log_s.max().item() > 0.1
    # unwarp maps each warped pixel centre's source position back to that pixel
    g = unwarp_axis(d, 1024)  # [-1, 1] warped coordinate of every source pixel
    src = ((centres * 1024).floor().long()).clamp(0, 1023)
    back = (g[src] + 1) / 2 * 128 - 0.5
    assert (back - torch.arange(128).float()).abs().max().item() < 0.6


def test_axis_matrix_rows_sum_to_one():
    d = clip_axis_density(horizon_prior(64, 128)[0], 0.5, 2.0)
    e, _, _ = axis_edges(d, 128)
    m = axis_matrix(e, 256, taps=int(math.floor(2 / (0.5 * 0.5) + 1e-9)) + 3)
    assert torch.allclose(m.sum(1), torch.ones(128), atol=1e-5)


def test_static_uniform_prior_is_uniform():
    s = StaticWarp(FRAME, WARP, torch.ones(64), torch.ones(128))
    u = UniformView(FRAME, WARP)
    frame = torch.rand(1, 3, *FRAME)
    assert (s(frame).image - u(frame).image).abs().max().item() < 1e-4
    assert torch.allclose(s.coords, u.coords)
    gx = (torch.arange(FRAME[1]) + 0.5) / FRAME[1] * 2 - 1
    assert torch.allclose(s.gx, gx, atol=1e-6)


def test_half_keeps_geometry_fp32():
    m = WarpDINOv3SegNet(mode="W1", warp_hw=WARP, frame_hw=FRAME, depth=2).half()
    assert m.front.coords.dtype == torch.float32 and m.front.gy.dtype == torch.float32
    assert m.front.my.dtype == torch.float16


@pytest.mark.parametrize("mode", ["U", "W1", "W2"])
@pytest.mark.parametrize("head", ["fpn4", "fpn2", "eomt"])
def test_model_shapes_and_bn_fold(mode, head):
    torch.manual_seed(0)
    m = WarpDINOv3SegNet(mode=mode, head=head, warp_hw=WARP, frame_hw=FRAME, depth=4, num_queries=8,
                         query_blocks=2).eval()
    _randomise_bn(m)
    frame = torch.rand(1, 3, *FRAME)
    with torch.no_grad():
        a, _ = m.logits(frame)
        labels = m(frame)
        m.fuse_bn()
        b, _ = m.logits(frame)
    assert labels.shape == (1, *FRAME) and labels.dtype == torch.int64
    stride = 2 if head == "fpn2" else 4
    assert a.shape == (1, 19, WARP[0] // stride, WARP[1] // stride)
    assert not any(isinstance(x, torch.nn.BatchNorm2d) for x in m.modules())
    assert (a - b).abs().max().item() < 1e-4 * max(1.0, a.abs().max().item())


def test_geometry_blind_ablation_w3():
    m = WarpDINOv3SegNet(mode="W1", warp_hw=WARP, frame_hw=FRAME, depth=2, geometry_aware=False).eval()
    assert m.vit.scale_proj is None and m.s2[0][0].in_channels == 3
    with torch.no_grad():
        assert m(torch.rand(1, 3, *FRAME)).shape == (1, *FRAME)


def test_gradients_flow_to_warp_frontend():
    torch.manual_seed(0)
    m = WarpDINOv3SegNet(mode="W2", warp_hw=WARP, frame_hw=FRAME, depth=2).train()
    frame = torch.rand(1, 3, *FRAME)
    logits, w = m.logits(frame)
    from warp_seg.frontend import unwarp_logits

    full = unwarp_logits(logits, w.grid)
    target = torch.randint(0, 19, (1, *FRAME))
    torch.nn.functional.cross_entropy(full, target).backward()
    g = m.front.net[-1].weight.grad  # zero-init layer: the first to receive a gradient
    assert g is not None and torch.isfinite(g).all() and g.abs().sum().item() > 0
