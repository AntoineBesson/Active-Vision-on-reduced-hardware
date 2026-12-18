"""Gate 0 timing script (plan 2026-12-18, Task 3): BN folding of the baselines, case lists, report."""

import copy

import pytest

torch = pytest.importorskip("torch")

from scripts import gate0_warp_dinov3 as g0  # noqa: E402


@pytest.mark.parametrize("kind", ["pidnet_s", "bisenetv2"])
def test_fold_bn_is_exact_on_baselines(kind):
    from models.registry import build_backbone

    torch.manual_seed(0)
    net = build_backbone({"type": kind, "allow_random_init": True}).eval()
    for m in net.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.uniform_(-0.5, 0.5)
            m.running_var.uniform_(0.5, 1.5)
    fused = copy.deepcopy(net)
    fused.net = g0.fold_bn(fused.net)
    x = torch.rand(1, 3, 128, 256)
    with torch.no_grad():
        a, b = net(x), fused(x)
    assert g0.count_bn(fused) < g0.count_bn(net) // 4
    assert (a - b).abs().max().item() <= 1e-4 * max(1.0, a.abs().max().item())


def test_case_lists():
    assert len(g0.case_specs("baselines", False)) == 2 * (5 + 2)
    assert len(g0.case_specs("dfine", False)) == 6
    assert len(g0.case_specs("heads384", False)) == 9
    assert len(g0.case_specs("curves", False)) == 15
    names = [s["name"] for p in g0.PARTS for s in g0.case_specs(p, False)]
    assert len(names) == len(set(names))
    with pytest.raises(ValueError):
        g0.case_specs("nope", False)


def test_report_reads_sessions():
    def case(ms, **kw):
        return {"median_ms": ms, "level": "graph", "params_m": 1.0, **kw}

    s = {"chunks": [{"part": "curves", "cases": {
        "anchor/pidnet_s/0.75": case(10.0), "anchor/pidnet_s/1": case(17.0),
        "curves/W2/384/fpn4/L12": case(9.0, height=384, model="warp_dinov3"),
        "curves/W2/512/fpn4/L12": case(18.0, height=512, model="warp_dinov3"),
        "dfine/n/1": {"name": "dfine/n/1", "error": "build: ModuleNotFoundError"}}}]}
    txt = g0.report([s, s])
    assert "sessions: 2" in txt
    assert "< PIDNet-S 0.75: yes (-1.00 ms)" in txt
    assert "< PIDNet-S 1.0: NO (+1.00 ms)" in txt
    assert "dfine/n/1: build: ModuleNotFoundError" in txt
