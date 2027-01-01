"""profile_convseg: the chain of parts is the deployed network, variants run, the report adds up. CPU only."""

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from scripts import profile_convseg as pc  # noqa: E402


def test_base_is_the_deployed_network():
    from warp_seg.convseg import ConvSegNet

    torch.manual_seed(0)
    net = ConvSegNet(warp_hw=(64, 128), encoder="repvgg_a1", dec_ch=128).eval().fuse_bn()
    parts = pc.PartNet("base", seed=0)
    frame = torch.rand(1, 3, *pc.FRAME)
    with torch.no_grad():
        small = pc.resize(frame, 64)
        logits, _ = net.logits(frame)
        assert torch.allclose(parts(small, stop="cls"), logits, atol=1e-5)
        assert (parts(small).long() == net(frame)).float().mean() > 0.999
        assert parts(small, stop="stage2").shape == (1, 256, 4, 8)


@pytest.mark.parametrize("variant", [v for v in pc.VARIANTS if v != "base"])
def test_variants_give_full_size_labels(variant):
    net = pc.PartNet(variant)
    with torch.no_grad():
        out = net(torch.rand(1, 3, 64, 128))
    assert out.shape == (1, *pc.FRAME) and out.dtype == torch.int32
    assert ("dec4" in net.order()) == (variant == "skip4")


def test_export_keeps_part_names(tmp_path):
    onnx = pytest.importorskip("onnx")
    from scripts.envelope_latency import export_onnx

    export_onnx(pc.PartNet("skip4"), (torch.rand(1, 3, 64, 128),), tmp_path / "m.onnx")
    convs = [n.name for n in onnx.load(str(tmp_path / "m.onnx")).graph.node if n.op_type == "Conv"]
    assert {pc.part_of(n) for n in convs} == {"stem", "stage0", "stage1", "stage2", "stage3", "context", "dec16", "dec8",
                                              "dec4", "cls"}


def test_report_adds_up(tmp_path):
    cuts = {k: {"ms": i + 1.0} for i, k in enumerate(("resize", *[p for p in pc.PARTS if p != "dec4"]))}
    trt = {"ms": 6.0, "resize_ms": 0.5, "heat": 1.0, "layers": {"/core/stage2/convs.0/Conv + /core/stage2/act/Relu": 2.0,
                                                                "Reformatting CopyNode for /core/cls/Conv": 0.25}}
    for name, res in (("cuts_640", cuts), ("trt_base_640", trt), ("trt_last512_640", {**trt, "ms": 5.5}),
                      ("variants", {"base@640": {"ms": 10.0}, "last512@640": {"ms": 9.6}}), ("sizes", {"base@640": {"ms": 10}})):
        (tmp_path / f"{name}.json").write_text(json.dumps({"result": res}))
    text = pc.report(tmp_path)
    assert "total 12.00 ms" in text and "-0.40" in text and "-0.50" in text and "reformat     0.25" in text
