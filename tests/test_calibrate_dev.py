"""calibrate_dev: only retired runs may touch val, and val - dev is taken at the same height."""

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from scripts import calibrate_dev as cd, train_warp_seg as tws  # noqa: E402
from tests.test_warp_seg_train import _fake_cityscapes  # noqa: E402


def test_candidates_are_refused():
    for name in ("X1", "C1-P10", "C1,X1"):
        with pytest.raises(SystemExit, match="retired"):
            cd.main(["--runs", "r", "--cityscapes", "c", "--out", "o", "--only", name])


def test_val_against_dev(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setitem(cd.RETIRED, "C1", [64])
    cs, split = tmp_path / "cs", tmp_path / "split.json"
    _fake_cityscapes(cs, ["aachen", "zurich"])
    split.write_text(json.dumps({"train": ["aachen"], "dev": ["zurich"]}))
    tws.main(["train", "--name", "C1", "--encoder", "resnet18d", "--dec-ch", "32", "--heights", "64", "--batch", "2",
              "--frame-hw", "64,128", "--no-pretrained", "--cityscapes", str(cs), "--split", str(split), "--run-dir",
              str(tmp_path / "runs/C1"), "--workers", "0", "--eval-every", "0", "--epochs", "1", "--eval-heights", "64"])
    val = tmp_path / "val"
    for kind in ("leftImg8bit", "gtFine"):  # val = the dev city itself: the difference must be zero
        (val / kind).mkdir(parents=True)
        (val / kind / "val").symlink_to(cs / kind / "train")
    monkeypatch.setattr(cd, "CityscapesFine", lambda root, split: tws.CityscapesFine(root, ["zurich"], split=split))
    out = cd.main(["--runs", str(tmp_path / "runs"), "--cityscapes", str(val), "--out", str(tmp_path / "o.json"),
                   "--only", "C1", "--workers", "0"])
    r = out["runs"]["C1"]["64"]
    assert r["val_minus_dev"] == pytest.approx(0, abs=1e-6) and out["val_frames"] == 3
    assert json.loads((tmp_path / "o.json").read_text())["runs"]["C1"]["64"]["per_class"]["truck"].keys() == {"val", "dev"}
