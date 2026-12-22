"""ConvSegNet (exact folding, contract, export split) and its speed gate. CPU only."""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from scripts import convnet_gate1 as g1  # noqa: E402
from scripts import envelope_latency as el  # noqa: E402
from warp_seg.convseg import ENCODERS, ConvSegNet  # noqa: E402

FRAME = (256, 512)


@pytest.mark.parametrize("encoder", list(ENCODERS))
@pytest.mark.parametrize("mode", ["U", "W1"])
def test_labels_and_exact_folding(encoder, mode):
    torch.manual_seed(0)
    net = ConvSegNet(mode=mode, warp_hw=(128, 256), frame_hw=FRAME, encoder=encoder, dec_ch=32)
    x = torch.rand(2, 3, *FRAME)
    net.train()
    with torch.no_grad():
        net.logits(x)  # BatchNorm statistics that are not the identity, so the folding check means something
        net.eval()
        ref, _ = net.logits(x)
        labels = net(x)
        fused, _ = net.fuse_bn().logits(x)
    assert ref.shape == (2, 19, 16, 32) and labels.shape == (2, *FRAME) and labels.dtype == torch.int64
    assert (ref - fused).abs().max() < 1e-3 * ref.abs().max()


@pytest.mark.parametrize("mode", ["U", "W1"])
def test_every_part_trains(mode):
    net = ConvSegNet(mode=mode, warp_hw=(64, 128), frame_hw=FRAME, dec_ch=32)
    net.logits(torch.rand(2, 3, *FRAME))[0].sum().backward()
    assert [n for n, p in net.named_parameters() if p.grad is None] == []


@pytest.mark.parametrize("part,size", [("conv_U_hgnetv2_b2_128", 640), ("conv_W1_repvgg_a0_96", 640)])
def test_timed_split_is_the_whole_network(part, size):
    torch.manual_seed(0)
    pre, core, info = el.build(part, size, "cpu", torch.float32, Path("."))
    frame = torch.rand(1, 3, *el.FRAME)
    with torch.no_grad():
        assert torch.equal(core(*pre(frame)).long(), core.net(frame))
    assert info["input_hw"] == [size, 2 * size] and info["bn_left"] == 0


def test_onnx_export_gives_the_same_labels(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    torch.manual_seed(0)
    for part in ("conv_U_hgnetv2_b2_96", "conv_W1_repvgg_a0_96"):
        pre, core, _ = el.build(part, 640, "cpu", torch.float32, Path("."))
        with torch.no_grad():
            fed = pre(torch.rand(1, 3, *el.FRAME))
            want = core(*fed)
        names = el.export_onnx(core, fed, tmp_path / "m.onnx")
        sess = ort.InferenceSession(str(tmp_path / "m.onnx"), providers=["CPUExecutionProvider"])
        got = sess.run(None, {n: fed[int(n[2:])].numpy() for n in names})[0]
        assert (torch.from_numpy(got) == want).float().mean() > 0.999


def _part(name, size, torch_ms, trt_ms, anchor=(19.28, 9.83), agree=1.0):
    cases = {}
    for eng, ms, a in (("torch", torch_ms, anchor[0]), ("trt", trt_ms, anchor[1])):
        cases[f"anchor/{eng}"] = {"model": "pidnet_s", "size": 1.0, "backend": eng, "subchunk": 0, "anchor": True,
                                  "median_ms": a}
        cases[eng] = {"model": name, "size": size, "backend": eng, "subchunk": 0, "anchor": False,
                      "level": "graph" if eng == "torch" else "trt_fp16", "median_ms": ms, "label_agreement": agree}
    return {"cases": cases}


def test_gate_needs_height_and_both_engines():
    def won(*a, **k):
        rows = g1.corrected([_part(*a, **k)])
        return [k for k, b in g1.BARS.items() if g1.passes(next(iter(rows.values())), a[1], b)]

    assert won("conv_x", 768.0, 11.0, 7.0) == ["A", "B"]
    assert won("conv_x", 640.0, 11.0, 7.0) == ["A"]  # B needs 768
    assert won("conv_x", 768.0, 11.0, 8.0) == ["B"]  # TensorRT misses A
    assert won("conv_x", 768.0, 11.0, 7.0, anchor=(16.0, 9.83)) == ["B"]  # cool GPU: 11.0 is really 13.3 ms
    assert won("conv_x", 768.0, 11.0, 7.0, agree=0.5) == []  # an engine with other labels does not count


def test_survivors_are_the_cases_worth_an_engine():
    rows = g1.corrected([_part("conv_a", 640.0, 11.5, 0.0), _part("conv_b", 640.0, 13.0, 0.0),
                         _part("conv_c", 768.0, 18.0, 0.0), _part("yolo26s_sem", 0.75, 11.3, 7.7)])
    assert g1.survivors(rows) == {"conv_a": [640.0], "conv_c": [768.0]}
    assert "nothing passes" in g1.verdict({})


def test_narrow_decoder_only_where_the_wide_one_does_not_pass():
    rows = g1.corrected([_part("conv_a_128", 640.0, 11.0, 7.0), _part("conv_a_96", 640.0, 10.0, 0.0),
                         _part("conv_b_128", 640.0, 11.0, 8.5), _part("conv_b_96", 640.0, 10.0, 0.0)])
    assert g1.survivors(rows, 96) == {"conv_b_96": [640.0]}
    assert set(g1.survivors(rows, 128)) == {"conv_a_128", "conv_b_128"}


def test_conv_parts_stay_out_of_the_envelope():
    assert len(el.conv_parts()) == 2 * 2 * len(ENCODERS) and not set(el.conv_parts()) & set(el.all_parts())
