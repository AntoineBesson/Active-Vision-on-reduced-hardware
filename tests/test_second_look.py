"""second_look: the plain scores are the usual ones, composites and ceilings are ordered as they must be. CPU only."""

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from scripts import second_look as sl  # noqa: E402
from warp_seg.convseg import ConvSegNet  # noqa: E402


def test_tiles_take_the_best_ones_and_never_lose_pixels():
    lab = torch.randint(0, 19, (1, 16, 32))
    lab[0, :4, :8] = sl.IGNORE
    low, high = lab.clone().clamp(max=18), lab.clone().clamp(max=18)
    low[0, 4:8, 8:16] = (lab[0, 4:8, 8:16] + 1) % 19  # tile 5: wrong in the first look only
    low[0, 12, 24] = (lab[0, 12, 24] + 1) % 19  # tile 15: one pixel
    high[0, 0:4, 16:24] = (lab[0, 0:4, 16:24] + 1) % 19  # tile 2: the closer look is worse
    out = sl.best_tiles(low, high, lab, [1, 2, 16])
    ok = lab != sl.IGNORE
    wrong = {k: int((v != lab)[ok].sum()) for k, v in out.items()}
    assert wrong == {1: 1, 2: 0, 16: 0}


def test_the_least_sure_tiles_come_first():
    prob = torch.zeros(1, 3, 16, 32)
    prob[:, 0] = 1.0
    prob[0, :2, 8:12, 16:24] = 0.5  # row 2, column 2: undecided
    prob[0, 0, 0:4, 0:8], prob[0, 1, 0:4, 0:8] = 0.7, 0.3
    assert sl.unsure_tiles(prob)[:2] == [(8, 16), (0, 0)]


def test_look_at_the_whole_frame_is_the_network_itself():
    torch.manual_seed(0)
    net = ConvSegNet(warp_hw=(64, 128), frame_hw=(128, 256), encoder="resnet18d", dec_ch=32).eval()
    x = torch.rand(1, 3, 128, 256)
    with torch.no_grad():
        front = net.front
        assert torch.equal(sl.look(net, x, (64, 128), {}, False).argmax(1), net(x))
        assert net.front is front
        assert sl.look(net, x[..., 32:96, :], (64, 256), {}, False).shape == (1, 19, 64, 256)


def test_end_to_end(tmp_path, monkeypatch):
    from scripts import train_warp_seg as tws
    from tests.test_warp_seg_train import _fake_cityscapes

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(sl, "MS", {32: 1.0, 64: 2.0, 128: 6.0})
    cs, run, split = tmp_path / "cs", tmp_path / "run", tmp_path / "split.json"
    _fake_cityscapes(cs, ["aachen", "zurich"])
    split.write_text(json.dumps({"train": ["aachen"], "dev": ["zurich"]}))
    tws.main(["train", "--name", "c", "--encoder", "resnet18d", "--dec-ch", "32", "--heights", "32", "--batch", "2",
              "--frame-hw", "64,128", "--no-pretrained", "--cityscapes", str(cs), "--split", str(split), "--run-dir",
              str(run), "--workers", "0", "--eval-every", "0", "--epochs", "2", "--eval-heights", "32,64"])
    args = ["--run-dir", str(run), "--cityscapes", str(cs), "--split", str(split), "--out", str(tmp_path / "o.json"),
            "--base", "32", "--curve", "32,64", "--looks", "64", "--margin", "4", "--tiles", "2,16", "--tile-margin", "8", "--workers", "0"]
    r = sl.main([*args, "--bands", "16-48,0-64"])
    want = json.loads((run / "dev_eval.json").read_text())["heights"]
    for h in ("32", "64"):
        assert r[f"plain@{h}"]["miou"] == pytest.approx(want[h]["miou"], abs=1e-6)
    # a band that is the whole frame is the plain network at that size, with and without context
    assert r["band:0-64@64"]["miou"] == r["band_ctx:0-64@64"]["miou"] == r["plain@64"]["miou"]
    assert r["pixel_oracle:@64"]["miou"] >= max(v["miou"] for v in r.values()) - 1e-9
    assert r["unsure_16:@64"]["miou"] == r["plain@64"]["miou"]  # every tile looked at again
    assert r["tiles_2:@64"]["miou"] >= 0 and r["unsure_cut_2:@64"]["ms_estimated"] >= r["unsure_2:@64"]["ms_estimated"]
    assert r["plain@32"]["gain"] == pytest.approx(0) and len(json.loads((tmp_path / "o.json").read_text())["variants"]) == 19
    with pytest.raises(ValueError, match="multiples of 32"):
        sl.main([*args, "--bands", "16-40"])
