"""reuse_video: the network in two parts is the network, kept features behave, the fetch is complete. CPU only."""

import io
import json
import zipfile

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
cv2 = pytest.importorskip("cv2")

from scripts import reuse_video as rv  # noqa: E402
from warp_seg.convseg import ConvSegNet  # noqa: E402


@pytest.mark.parametrize("encoder", ["repvgg_a1", "repvgg_a1_d2"])
def test_two_parts_are_the_network(encoder):
    torch.manual_seed(0)
    net = ConvSegNet(warp_hw=(64, 128), frame_hw=(128, 256), encoder=encoder, dec_ch=32).eval()
    x = torch.rand(1, 3, 128, 256)
    with torch.no_grad():
        f8 = rv.shallow(net, x)
        assert torch.equal(rv.finish(net, f8, rv.deep(net, f8)), net(x))


def test_flow_brings_a_shifted_frame_back():
    rng = np.random.default_rng(0)
    big = cv2.resize(rng.integers(0, 255, (20, 40, 3), dtype=np.uint8), (1088, 512), interpolation=cv2.INTER_CUBIC)
    now, before = big[:, :1024].transpose(2, 0, 1), big[:, 32:1056].transpose(2, 0, 1)  # things were 32 px further left
    fl = rv.optical_flow(now, before)
    assert fl.shape == (2, 128, 256)
    assert np.median(fl[0]) == pytest.approx(-32 / 1024, abs=2e-3) and abs(np.median(fl[1])) < 2e-3
    d = torch.rand(1, 4, 32, 64)
    shift = torch.zeros(1, 2, 128, 256)
    assert torch.allclose(rv.move(d, shift), d, atol=1e-5)
    shift[:, 0] = -2 / 64
    assert torch.allclose(rv.move(d, shift)[..., 2:], d[..., :-2], atol=1e-4)


def test_score_pools_the_ages_and_compares_at_equal_time():
    rng = np.random.default_rng(0)
    good = np.zeros((5, 361), np.int64)
    good[:, ::20] = 100
    bad = good + rng.integers(1, 30, good.shape)
    got = {"plain@512": bad, "plain@640": good, "hold@640/age1": good, "flow@640/age1": bad}
    r = rv.score(got, [512, 640], [640], 1, draws=50)
    h = r["hold@640/every2"]
    assert h["miou"] == pytest.approx(100) and h["ms_mean_estimated"] == round(rv.MS[640] * (1 - rv.KEPT_SHARE / 2), 2)
    at = np.interp(rv.mean_ms(640, 2), [rv.MS[512], rv.MS[640]], [r["plain@512"]["miou"], 100])
    assert h["gain_miou"] == pytest.approx(100 - at) and h["gain_miou_ci"][0] > 0
    assert r["flow@640/every2"]["miou"] < 100 and rv.verdict(r).startswith("PASS hold")


def test_fetch_then_score(tmp_path, monkeypatch):
    from scripts import train_warp_seg as tws
    from tests.test_warp_seg_train import _fake_cityscapes

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(rv, "MS", {32: 1.0, 64: 2.0})
    cs, run, frames, split = (tmp_path / n for n in ("cs", "run", "frames", "split.json"))
    _fake_cityscapes(cs, ["aachen", "zurich"])
    for d in ("leftImg8bit", "gtFine"):  # labelled frames are the 20th of their sequence
        for f in list((cs / d / "train").glob("*/*")):
            city, _, i, rest = f.name.split("_", 3)
            f.rename(f.with_name(f"{city}_{i}_000019_{rest}"))
    split.write_text(json.dumps({"train": ["aachen"], "dev": ["zurich"]}))
    tws.main(["train", "--name", "c", "--encoder", "repvgg_a1", "--dec-ch", "32", "--heights", "32", "--batch", "2",
              "--frame-hw", "64,128", "--no-pretrained", "--cityscapes", str(cs), "--split", str(split), "--run-dir",
              str(run), "--workers", "0", "--eval-every", "0", "--epochs", "1", "--eval-heights", "32,64"])
    stills = sorted((cs / "leftImg8bit/train/zurich").glob("*.png"))
    blob = io.BytesIO()
    with zipfile.ZipFile(blob, "w") as z:  # every earlier frame is the labelled one: nothing moves
        for p in stills:
            key = p.name[: -len("_leftImg8bit.png")]
            for k in (1, 2):
                z.writestr(f"{rv.PREFIX}zurich/{rv.earlier(key, k)}_leftImg8bit.png", p.read_bytes())

    def args():
        (tmp_path / "s").write_text("[1, 2]")
        a = type("A", (), {})()
        a.cityscapes, a.split, a.ages, a.out, a.session, a.wait_hours = cs, str(split), 2, frames, str(tmp_path / "s"), 0
        return a

    class Lost(zipfile.ZipFile):
        def read(self, *a, **k):
            raise OSError("session ended")

    with pytest.raises(SystemExit, match="6 frames missing"):
        rv.cmd_fetch(args(), lambda c: Lost(io.BytesIO(blob.getvalue())), retries=2, wait_s=0)
    rv.cmd_fetch(args(), lambda c: zipfile.ZipFile(io.BytesIO(blob.getvalue())), wait_s=0)
    assert not (tmp_path / "s").exists() and len(list(frames.rglob("*.png"))) == 6
    r = rv.main(["score", "--run-dir", str(run), "--cityscapes", str(cs), "--frames", str(frames), "--split", str(split),
                 "--out", str(tmp_path / "o.json"), "--curve", "32,64", "--heights", "64", "--ages", "2", "--workers", "0",
                 "--draws", "20"])
    want = json.loads((run / "dev_eval.json").read_text())["heights"]
    for h in ("32", "64"):
        assert r[f"plain@{h}"]["miou"] == pytest.approx(want[h]["miou"], abs=1e-6)
    assert np.load(tmp_path / "o.npz")["plain@64"].sum() > 0
    # a network whose labels vary: a scene that stands still loses nothing, one that changed does
    torch.manual_seed(0)
    net = ConvSegNet(warp_hw=(64, 128), frame_hw=(64, 128), encoder="repvgg_a1", dec_ch=32)
    data = rv.DevVideo(cs, ["zurich"], frames, 2)
    with torch.no_grad():  # BatchNorm statistics and class offsets of these images, or one class wins everywhere
        x = torch.stack([data[i][0] for i in range(3)]).float() / 255
        for _ in range(40):
            out = net.logits(x)[0]
        net.cls.bias -= out.mean((0, 2, 3))
    net.eval()
    key = data.still.key(0)
    rv.frame_file(frames, rv.earlier(key, 2)).write_bytes(stills[1].read_bytes())
    got = rv.run(net, data, "cpu", False, [32, 64], [64], workers=0)
    assert len(np.unique(got["plain@64"][0].reshape(19, 19).nonzero()[1])) > 1
    assert np.array_equal(got["hold@64/age1"], got["plain@64"])
    assert np.array_equal(got["hold@64/age2"][1:], got["plain@64"][1:])
    assert not np.array_equal(got["hold@64/age2"][0], got["plain@64"][0])
