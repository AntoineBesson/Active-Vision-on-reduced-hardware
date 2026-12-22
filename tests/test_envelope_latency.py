"""T4 envelope timing: the pre/core split gives the same labels as the whole model, exports, report. CPU only."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts import envelope_latency as el  # noqa: E402


@pytest.mark.parametrize("part", el.OURS)
def test_split_matches_whole_model(part):
    torch.manual_seed(0)
    pre, core, info = el.build(part, 384, "cpu", torch.float32, Path("."))
    frame = torch.rand(1, 3, *el.FRAME)
    with torch.no_grad():
        inputs = pre(frame)
        assert torch.equal(core(*inputs).long(), core.net(frame))
    assert len(inputs) == (4 if part == "ours_U" else 6) and info["bn_left"] == 0


def test_baseline_split_matches_the_harness_path():
    from foveation.ops import downsample
    from models.utils import upsample_logits

    torch.manual_seed(0)
    pre, core, info = el.build("pidnet_s", 0.25, "cpu", torch.float32, Path("."))
    frame = torch.rand(1, 3, *el.FRAME)
    with torch.no_grad():
        small = downsample(frame, 0.25)
        want = upsample_logits(core.net(small), el.FRAME, core.net.output_stride, core.net.align_corners,
                               input_size=tuple(small.shape[-2:])).argmax(1)
        assert torch.equal(core(*pre(frame)).long(), want)
    assert info["input_hw"] == [256, 512]


def test_every_mmseg_model_has_a_spec():
    specs = json.loads(el.SPECS_FILE.read_text())
    models = json.loads(el.MODELS_FILE.read_text())["models"]
    assert {m["name"] for m in models if m["kind"] == "mmseg"} == {k for k in specs if not k.startswith("_")}
    assert len(el.all_parts()) == len(models) + 3


def test_report_medians_and_labels():
    def part(session, torch_ms, trt):
        cases = {"torch/pidnet_s@1": {"model": "pidnet_s", "size": 1.0, "backend": "torch", "level": "graph",
                                      "median_ms": torch_ms},
                 "trt/pidnet_s@1": {"model": "pidnet_s", "size": 1.0, "backend": "trt", **trt},
                 "anchor/x": {"model": "pidnet_s", "size": 1.0, "backend": "torch", "anchor": True, "median_ms": 99.0}}
        return {"session": session, "environment": {"gpu": "Tesla T4"}, "cases": cases}

    ok = {"level": "trt_fp16", "median_ms": 8.0}
    text = el.report([part("s1", 17.0, ok), part("s2", 19.0, ok), part("s3", 18.0, {"error": "ONNX parse: x"})])
    row = next(line for line in text.splitlines() if line.startswith("pidnet_s"))
    assert "18.00" in row and "8.00" in row and "no trt: ONNX parse" in row and "99" not in row


def test_folding_that_changes_the_output_is_refused():
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 19, 1), torch.nn.SyncBatchNorm(19)).eval()
    el._plain_bn(net)
    assert type(net[1]) is torch.nn.BatchNorm2d
    core = el.Core(net, lambda x: core.net(x))

    def good():
        core.net = el.fold_bn(net)

    assert el._deployed(core, good, (32, 64)).fold_error < 1e-5 and el.count_bn(core) == 0

    def bad():
        core.net = torch.nn.Conv2d(3, 19, 1)

    with pytest.raises(RuntimeError, match="folding changed"):
        el._deployed(core, bad, (32, 64))
