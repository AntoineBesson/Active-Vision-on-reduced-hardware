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


def test_run_chunk_splits_on_memory(monkeypatch):
    """Graphs are timed in sub-chunks once reserved memory passes the cap; anchors repeat."""
    reserved = {"v": 0}

    def fake_build(sp, frame, use_graph, device="cuda"):
        reserved["v"] += 4
        return (lambda: None), {"name": sp["name"], "level": "graph"}

    timed_sets = []

    def fake_interleaved(configs, *a):
        timed_sets.append(list(configs))
        from eval.cost import latency_stats
        return {n: {"cuda_event": latency_stats([1.0])} for n in configs}

    class Props:
        total_memory = 20

    monkeypatch.setattr(g0, "build_case", fake_build)
    monkeypatch.setattr(g0, "_interleaved", fake_interleaved)
    monkeypatch.setattr(torch, "rand", lambda *a, **k: torch.zeros(1))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: Props())
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: reserved["v"])
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    def empty():
        reserved["v"] = 0

    monkeypatch.setattr(torch.cuda, "empty_cache", empty)
    out = g0.run_chunk("curves", True, True, True, None, g0.QUICK, memory_fraction=0.6)
    cases = g0.case_specs("curves", True)
    timed = [n for s in timed_sets for n in s if not n.startswith("anchor/")]
    assert sorted(timed) == sorted(c["name"] for c in cases)
    assert len(timed_sets) > 1 and all(s[0].startswith("anchor/pidnet_s/0.75") for s in timed_sets)
    assert "anchor/pidnet_s/0.75@1" in out["cases"]


def test_build_case_keeps_model_alive(monkeypatch):
    """Regression (Colab, 2026-12-18): a captured graph outlived its model's weights."""
    import gc
    import weakref

    refs = {}

    class Net(torch.nn.Module):
        pass

    def builder(*a, **k):
        net = Net()
        refs["net"] = weakref.ref(net)
        return (lambda x: x), net, {}

    def fake_graph(fn, frame):
        def replay():
            return None
        return replay

    monkeypatch.setitem(g0.BUILDERS, "fake", builder)
    import eval.gpu_timing as gt

    monkeypatch.setattr(gt, "cuda_graph", fake_graph)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    replay, rec = g0.build_case({"name": "x", "kind": "fake", "args": ()}, torch.zeros(1, 3, 1024, 2048), True)
    gc.collect()
    assert rec["level"] == "graph" and refs["net"]() is not None
    del replay
    gc.collect()
    assert refs["net"]() is None
