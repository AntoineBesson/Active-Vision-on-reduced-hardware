"""Extra images: download out of a remote zip, teacher labels, and mixed training, on synthetic files."""

from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

cv2 = pytest.importorskip("cv2")
pytest.importorskip("timm")

from scripts import cache_teacher, get_trainextra as gt, pseudo_label as pl, train_warp_seg as tws  # noqa: E402
from tests.test_warp_seg_distill import _FakeTeacher  # noqa: E402
from tests.test_warp_seg_train import _fake_cityscapes  # noqa: E402
from warp_seg.data import IGNORE, CityscapesFine  # noqa: E402
from warp_seg.distill import warp_teacher  # noqa: E402
from warp_seg.extra import FORMAT, MixedSet  # noqa: E402

HW = (64, 128)


def _png(a) -> bytes:
    return cv2.imencode(".png", a)[1].tobytes()


def _remote(n=6) -> bytes:
    rng, buf = np.random.default_rng(0), io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("README", "x")
        for k in range(n):
            small = rng.integers(40, 255, (4, 8, 3), dtype=np.uint8)
            a = cv2.resize(small, HW[::-1], interpolation=cv2.INTER_CUBIC)
            city = "erlangen" if k % 2 else "troisdorf"
            z.writestr(f"{gt.PREFIX}{city}/{city}_{k:06d}_000019{gt.SUFFIX}", _png(a if k else a * 0))  # first: black
    return buf.getvalue()


def _fetch(out, blob, sessions=(1, 2), opener=None, **kw):
    opener = opener or (lambda c: zipfile.ZipFile(io.BytesIO(blob)))
    return gt.fetch(opener, list(sessions), out, frame_hw=HW, wait_s=0, **kw)


def test_fetch_converts_skips_resumes_and_stops(tmp_path):
    blob, out = _remote(), tmp_path / "x"

    class Dropping(zipfile.ZipFile):  # the site closes the session after four images
        reads = 0

        def read(self, *a, **k):
            Dropping.reads += 1
            if Dropping.reads > 4:
                raise OSError("session ended")
            return super().read(*a, **k)

    assert not _fetch(out, blob, sessions=(1,), opener=lambda c: Dropping(io.BytesIO(blob)))
    assert not (out / "images.json").exists() and not list(out.rglob("*.tmp"))
    first = {p: p.stat().st_mtime_ns for p in out.glob("images/*/*.jpg")}
    assert len(first) == 3  # the black one is set aside, not written
    with pytest.raises(SystemExit) as e:  # a full disk is not cured by a new login
        _fetch(tmp_path / "full", blob, sessions=(1,), max_gb=1e-9)
    assert e.value.code == 4
    assert _fetch(out, blob)
    info = json.loads((out / "images.json").read_text())
    assert info["images"] == 5 and len(info["skipped"]) == 1 and info["complete"]
    assert all(p.stat().st_mtime_ns == t for p, t in first.items())  # nothing is fetched twice
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for m in z.namelist():
            if m.startswith(gt.PREFIX) and "_000000_" not in m:
                want = cv2.imdecode(np.frombuffer(z.read(m), np.uint8), 1).astype(int)
                assert abs(cv2.imread(str(gt.target(out, m))).astype(int) - want).mean() < 6


def test_login_keeps_no_password(tmp_path, monkeypatch):
    f = tmp_path / "session"
    monkeypatch.setattr("builtins.input", lambda _: "someone")
    monkeypatch.setattr(gt.getpass, "getpass", lambda _: "secret-word")
    monkeypatch.setattr(gt, "login", lambda u, p: {"PHPSESSID": "abc"})
    gt.main(["login", "--connections", "3", "--session", str(f)])
    assert json.loads(f.read_text()) == [{"PHPSESSID": "abc"}] * 3
    assert f.stat().st_mode & 0o777 == 0o600
    with pytest.raises(SystemExit) as e:
        gt.main(["fetch", "--out", str(tmp_path / "o"), "--session", str(tmp_path / "none")])
    assert e.value.code == 3


def test_fetch_waits_for_a_login_and_for_a_new_one(tmp_path):
    import threading
    import time

    blob, f, out = _remote(), tmp_path / "session", tmp_path / "x"

    def opener(cookies):  # the first login is already dead when it is used
        if cookies["sid"] == "old":
            raise OSError("login page instead of the zip")
        return zipfile.ZipFile(io.BytesIO(blob))

    def sign_in(sid):
        f.with_suffix(".tmp").write_text(json.dumps([{"sid": sid}]))
        f.with_suffix(".tmp").replace(f)

    orig = gt.wait_for_login
    a = SimpleNamespace(session=f, out=out, quality=85, max_gb=1, limit=0, wait_hours=0.01)
    timers = [threading.Timer(0.3, sign_in, ["old"]), threading.Timer(1.5, sign_in, ["new"])]
    gt.wait_for_login = lambda s, u, h: orig(s, u, h, poll_s=0.05)
    try:
        t0 = time.time()
        [t.start() for t in timers]
        gt.cmd_fetch(a, opener, frame_hw=HW, wait_s=0)
    finally:
        gt.wait_for_login = orig
    assert time.time() - t0 > 1.4 and (out / "images.json").exists() and not f.exists()


def test_pseudo_labels_ignore_unsure_pixels_and_the_bonnet():
    s = torch.zeros(1, 19, 4, 8)
    s[0, 13], s[0, 0, :, 4:] = 0.6, 0.55  # right half: 0.6 against 0.55
    void = torch.zeros(16, 32, dtype=torch.bool)
    void[12:] = True
    lab = pl.pseudo_label(s, (16, 32), void, 0.6)
    assert lab.dtype == torch.uint8 and (lab[:12, :12] == 13).all()
    assert (lab[:12, 20:] == IGNORE).all() and (lab[12:] == IGNORE).all()


@pytest.fixture()
def labelled(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cs, split = tmp_path / "cs", tmp_path / "split.json"
    _fake_cityscapes(cs, ["aachen", "bochum", "zurich"])
    split.write_text(json.dumps({"train": ["aachen", "bochum"], "dev": ["zurich"]}))
    data = tmp_path / "extra"
    assert _fetch(data, _remote(9))
    train_zip = tmp_path / "train.zip"
    with zipfile.ZipFile(train_zip, "w") as z:
        for f in cs.rglob("gtFine/train/*/*_labelIds.png"):
            lab = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
            lab[-8:] = 1  # our own car
            z.writestr(str(f.relative_to(cs)), _png(lab))
    teacher = tmp_path / "teacher"
    teacher.mkdir()
    (teacher / "model.safetensors").write_bytes(b"w")
    base = ["--data", str(data), "--teacher", str(teacher)]
    ns = lambda s: SimpleNamespace(data=data, teacher=teacher, train_zip=train_zip, shard=s, min_conf=0.05,  # noqa: E731
                                   workers=2, limit=0)
    pl.cmd_run(ns("0/2"), _FakeTeacher())
    with pytest.raises(SystemExit):
        pl.main(["finalize"] + base)
    with pytest.raises(FileNotFoundError):
        MixedSet(CityscapesFine(cs, ["aachen"]), data, 1, 2)
    pl.cmd_run(ns("1/2"), _FakeTeacher())
    pl.main(["finalize"] + base)
    return cs, split, data


def test_mixed_set_and_training(labelled, tmp_path):
    cs, split, data = labelled
    index = json.loads((data / "index.json").read_text())
    assert index["format"] == FORMAT and index["images"] == 8 and sum(index["counts"][0]) == HW[0] * HW[1]
    real = CityscapesFine(cs, ["aachen", "bochum"])
    mix = MixedSet(real, data, 1, 2, min_pixels=1)
    img, lab = mix[len(real)]
    assert img.shape == (3, *HW) and lab.shape == HW and (lab[-8:] == IGNORE).all() and (lab[:-8] != IGNORE).any()
    want = cv2.imread(str(data / "images" / f"{mix.keys[0]}.jpg"))[:, :, ::-1]
    assert (img.permute(1, 2, 0).numpy() == want).all()
    a, b = list(mix.batches(0, 3)), list(mix.batches(0, 3))
    assert a == b != list(mix.batches(0, 4)) and len(a) == len(real) // 2
    assert all([i < len(real) for i in x] == [True, False] for x in a)
    with pytest.raises(ValueError, match="evaluation"):
        MixedSet(real, data, 1, 2, exclude=["erlangen"])

    cache, run = tmp_path / "cache", tmp_path / "run"
    soft = SimpleNamespace(cityscapes=str(cs), teacher=str(tmp_path / "teacher"), out=str(cache), shard="0/1", workers=0,
                           limit=0)
    cache_teacher.cmd_run(soft, _FakeTeacher())
    cache_teacher.cmd_finalize(soft)
    args = ["train", "--name", "x", "--encoder", "resnet18d", "--heights", "32,64", "--batch", "2", "--frame-hw", "64,128",
            "--no-pretrained", "--cityscapes", str(cs), "--split", str(split), "--run-dir", str(run), "--workers", "0",
            "--eval-every", "0", "--epochs", "2", "--warmup-epochs", "1", "--extra-images", str(data),
            "--extra-per-batch", "1", "--teacher-cache", str(cache)]
    tws.main(args + ["--max-steps", str(len(real) // 2)])
    tws.main(args + ["--eval-heights", "64"])
    assert (run / "dev_eval.json").exists()
    conf = json.loads((run / "run.json").read_text())["config"]
    last = json.loads((run / "log.jsonl").read_text().splitlines()[-1])
    assert last["step"] == 2 * (len(real) // 2) and last["kd_loss"] > 0
    assert conf["extra_per_batch"] == 1 and len(conf["extra_sha256"]) == 64


def test_rare_classes_come_up_often(tmp_path):
    counts = np.zeros((1000, 20), int)
    counts[:, 0], counts[7, 16] = 9000, 5000  # one image with a train
    (tmp_path / "index.json").write_text(json.dumps(
        {"format": FORMAT, "keys": [f"erlangen/{i}" for i in range(1000)], "counts": counts.tolist()}))

    class Real:
        cities, teacher_dir = ["aachen"], None

        def __len__(self):
            return 800

    drawn = [i - 800 for e in range(3) for x in MixedSet(Real(), tmp_path, 6, 8).batches(0, e) for i in x[2:]]
    assert len(drawn) == 1800 and 0.2 < np.mean(np.array(drawn) == 7) < 0.3  # half of the draws, 1 of 2 classes


def test_samples_without_a_teacher_add_no_distillation():
    idx = torch.zeros(2, 4, 8, 16, dtype=torch.uint8) + torch.arange(4, dtype=torch.uint8)[None, :, None, None]
    logp = torch.full((2, 4, 8, 16), -2.0).half()
    logp[1] = 1
    theta = torch.tensor([[1.0, 0, 0], [0, 1, 0]]).expand(2, 2, 3)
    p, inside = warp_teacher(idx, logp, theta)
    assert inside[0].any() and not inside[1].any() and torch.isfinite(p).all()
