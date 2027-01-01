"""diagnose_run: BatchNorm re-measurement is the true average, the saved weights stay untouched. CPU only."""

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from scripts import diagnose_run as dr  # noqa: E402
from warp_seg.convseg import ConvSegNet  # noqa: E402


def test_spread_is_even_and_distinct():
    assert dr.spread(10, 5) == [0, 2, 4, 6, 8] and dr.spread(3, 10) == [0, 1, 2]


def test_recalibrated_statistics_match_the_frames():
    net = ConvSegNet(warp_hw=(64, 128), frame_hw=(64, 128), encoder="resnet18d", dec_ch=32)
    data = [(torch.randint(0, 256, (3, 64, 128), dtype=torch.uint8), 0) for _ in range(8)]
    bn, seen = net.encoder.bn1 if hasattr(net.encoder, "bn1") else next(
        m for m in net.modules() if isinstance(m, torch.nn.BatchNorm2d)), []
    hook = bn.register_forward_pre_hook(lambda m, a: seen.append(a[0].mean((0, 2, 3))))
    before = [p.clone() for p in net.parameters()]
    with torch.no_grad():
        bn.running_mean.fill_(9.0)
    momentum = bn.momentum
    assert dr.recalibrate_bn(net, data, 64, (64, 128), "cpu", batch=4, workers=0) > 0
    hook.remove()
    assert len(seen) == 2 and torch.allclose(bn.running_mean, torch.stack(seen).mean(0), atol=1e-5)
    assert bn.momentum == momentum and not any(m.training for m in net.modules())
    assert all(torch.equal(a, b) for a, b in zip(before, net.parameters()))


def test_end_to_end_reproduces_the_dev_score(tmp_path, monkeypatch):
    from scripts import train_warp_seg as tws
    from tests.test_warp_seg_train import _fake_cityscapes

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cs, run, split = tmp_path / "cs", tmp_path / "run", tmp_path / "split.json"
    _fake_cityscapes(cs, ["aachen", "bochum", "zurich"])
    split.write_text(json.dumps({"train": ["aachen", "bochum"], "dev": ["zurich"]}))
    tws.main(["train", "--name", "c", "--encoder", "resnet18d", "--dec-ch", "32", "--heights", "64", "--batch", "2",
              "--frame-hw", "64,128", "--no-pretrained", "--cityscapes", str(cs), "--split", str(split), "--run-dir",
              str(run), "--workers", "0", "--eval-every", "0", "--epochs", "1", "--eval-heights", "64"])
    raw = (run / "weights.pt").read_bytes()
    dr.main(["--run-dir", str(run), "--cityscapes", str(cs), "--split", str(split), "--heights", "64", "--frames", "2",
             "--workers", "0"])
    d = json.loads((run / "diagnosis.json").read_text())
    want = json.loads((run / "dev_eval.json").read_text())["heights"]["64"]["miou"]
    assert d["heights"]["64"]["dev"]["miou"] == pytest.approx(want, abs=1e-6)
    assert set(d["heights"]["64"]) == {"dev", "train", "dev_rebn"} and d["losses"]["last_10_epochs"]["seg_loss"] > 0
    assert (run / "weights.pt").read_bytes() == raw
    (run / "weights_ema.pt").write_bytes(raw)
    dr.main(["--run-dir", str(run), "--cityscapes", str(cs), "--split", str(split), "--heights", "64", "--frames", "2",
             "--workers", "0", "--weights", "weights_ema.pt"])
    e = json.loads((run / "diagnosis_ema.json").read_text())
    assert e["weights"] == "weights_ema.pt" and e["heights"]["64"]["dev"] == d["heights"]["64"]["dev"]
