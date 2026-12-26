"""Task 6: teacher cache encoding, synchronised augmentation, the KD loss, the decision rule, and a tiny
cache -> train -> resume -> eval run on synthetic Cityscapes-shaped files."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

pytest.importorskip("timm")

from scripts import cache_teacher, train_warp_seg as tws  # noqa: E402
from warp_seg.data import IGNORE, CityscapesFine, augment_batch, random_crop_batch  # noqa: E402
from warp_seg.distill import dense_probs, distill_gate, encode_topk, kd_loss, load_manifest, warp_teacher  # noqa: E402
from warp_seg.train import TrainConfig, _current_config  # noqa: E402


def _cache(p):
    idx, logp = encode_topk(p)
    return torch.from_numpy(idx)[None], torch.from_numpy(logp)[None]


def test_topk_roundtrip():
    p = torch.rand(19, 8, 16).pow(6)
    p = p / p.sum(0)
    q = dense_probs(*_cache(p * 7.3))[0]  # unnormalised scores are normalised
    assert torch.allclose(q.sum(0), torch.ones(8, 16), atol=1e-5)
    top, idx = p.topk(4, 0)
    assert torch.allclose(q.gather(0, idx), top, atol=2e-3)
    rest = q.scatter(0, idx, 0.0)
    assert torch.allclose(rest.sum(0), 1 - top.sum(0), atol=2e-3)


@pytest.mark.parametrize("zoom", [(0.5, 0.5), (0.8, 0.8), (1.5, 1.5), (0.5, 1.5)])
def test_teacher_follows_the_labels(zoom):
    """A teacher equal to the labels must stay equal to them under every crop, scale and flip."""
    b, h, w = 4, 64, 128
    lab4 = F.interpolate(torch.randint(0, 19, (b, 1, 4, 8)).float(), size=(h // 4, w // 4), mode="nearest")
    lab = F.interpolate(lab4, scale_factor=4, mode="nearest")[:, 0].to(torch.uint8)
    t = [encode_topk(F.one_hot(m.long(), 19).permute(2, 0, 1).float()) for m in lab4[:, 0]]
    idx, logp = (torch.stack([torch.from_numpy(x[k]) for x in t]) for k in (0, 1))
    img = torch.zeros(b, 3, h, w, dtype=torch.uint8)
    _, y, theta = augment_batch(img, lab, torch.Generator().manual_seed(1), zoom=zoom, jitter=0.0, return_theta=True)
    probs, inside = warp_teacher(idx, logp, theta)
    cells = F.unfold(y.float().unsqueeze(1), 4, stride=4)  # (B, 16, cells)
    pure = (cells.min(1).values == cells.max(1).values).view(b, h // 4, w // 4)
    cell = cells[:, 0].view(b, h // 4, w // 4).long()
    sure = pure & inside & (cell != IGNORE) & (probs.max(1).values > 0.9)
    assert sure.float().mean() > 0.1
    assert torch.equal(probs.argmax(1)[sure], cell[sure])
    assert not bool((inside & pure & (cell == IGNORE)).any())  # padding never counts as teacher signal


def test_augmentation_random_numbers_unchanged_by_distillation():
    img = torch.randint(0, 256, (2, 3, 32, 64), dtype=torch.uint8)
    lab = torch.randint(0, 19, (2, 32, 64), dtype=torch.uint8)
    g1, g2 = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
    x1, y1 = augment_batch(img, lab, g1)
    x2, y2, _ = augment_batch(img, lab, g2, return_theta=True)
    assert torch.equal(x1, x2) and torch.equal(y1, y2) and torch.equal(g1.get_state(), g2.get_state())


def test_kd_loss_zero_at_teacher_and_matches_hand_value():
    p = torch.rand(2, 19, 4, 8).softmax(1)
    inside, y = torch.ones(2, 4, 8, dtype=torch.bool), torch.zeros(2, 16, 32, dtype=torch.long)
    up = F.interpolate(p.log(), scale_factor=4, mode="nearest")
    assert float(kd_loss(up, p, inside, y)) == pytest.approx(0, abs=1e-5)
    logits = torch.zeros(2, 19, 16, 32, requires_grad=True)
    lt = F.log_softmax(p.log() / 2, 1)
    want = 4 * (lt.exp() * (lt + np.log(19))).sum(1).mean()
    loss = kd_loss(logits, p, inside, y)
    assert float(loss) == pytest.approx(float(want), rel=1e-5)
    loss.backward()
    assert logits.grad.abs().sum() > 0


def test_kd_loss_masks_ignored_and_outside_cells():
    p = torch.rand(1, 19, 4, 8).softmax(1)
    inside, y = torch.ones(1, 4, 8, dtype=torch.bool), torch.zeros(1, 16, 32, dtype=torch.long)
    y[0, 5, 6] = IGNORE  # one void pixel drops its whole cell (1, 1)
    inside[0, 0, 0] = False
    logits = torch.randn(1, 19, 16, 32, requires_grad=True)
    kd_loss(logits, p, inside, y).backward()
    g = logits.grad.abs().sum(1)[0]
    assert g[4:8, 4:8].sum() == 0 and g[:4, :4].sum() == 0 and g[8:, 8:].min() > 0
    y[:] = IGNORE
    assert float(kd_loss(logits, p, inside, y)) == 0


def test_distill_gate_needs_both_gains_at_384():
    r = lambda v: {"384": {"miou": v}, "512": {"miou": 0.0}}  # noqa: E731
    assert distill_gate(r(76.0), r(76.5), r(77.0), r(77.6))["keep"]
    assert not distill_gate(r(76.0), r(78.0), r(77.0), r(77.4))["keep"]
    assert not distill_gate(r(76.0), r(76.4), r(77.0), r(79.0))["keep"]


def test_config_guards_and_old_runs_still_resume():
    with pytest.raises(ValueError):
        TrainConfig(name="x", lam_kd=1.0)
    with pytest.raises(ValueError):
        TrainConfig(name="x", teacher="abc")
    from dataclasses import asdict

    new = json.loads(json.dumps(asdict(TrainConfig(name="W2", mode="W2"))))
    old = {k: v for k, v in new.items() if k not in ("lam_kd", "kd_temp", "teacher")}
    assert _current_config(old) == new
    assert _current_config({**old, "seed": 3}) != new


class _FakeTeacher:
    """Mask2Former's output shape on the 1/4 grid; no queries for the 'no object' class."""

    def __call__(self, pixel_values):
        b, _, h, w = pixel_values.shape
        g = torch.Generator().manual_seed(0)
        return SimpleNamespace(class_queries_logits=torch.randn(b, 10, 20, generator=g),
                               masks_queries_logits=torch.randn(b, 10, h // 4, w // 4, generator=g))


@pytest.mark.parametrize("variant", [["--mode", "U"], ["--mode", "W2", "--alpha-hold-epochs", "0",
                                                      "--alpha-full-epoch", "1"],
                                     ["--mode", "U", "--stem-scale", "2"],
                                     ["--mode", "U", "--encoder", "resnet18d", "--dec-ch", "32", "--heights", "32,64",
                                      "--recipe", "sgd-crop", "--crop", "64,96"]])
def test_cache_train_resume_eval(tmp_path, variant, monkeypatch):
    from tests.test_warp_seg_train import _fake_cityscapes

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cs, cache, tdir = tmp_path / "cs", tmp_path / "cache", tmp_path / "teacher"
    _fake_cityscapes(cs, ["aachen", "bochum", "zurich"])
    tdir.mkdir()
    (tdir / "model.safetensors").write_bytes(b"weights")
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train": ["aachen", "bochum"], "dev": ["zurich"]}))
    base = ["--cityscapes", str(cs), "--teacher", str(tdir), "--out", str(cache)]
    ns = lambda s: SimpleNamespace(cityscapes=str(cs), teacher=str(tdir), out=str(cache), shard=s, workers=0, limit=0)  # noqa: E731
    cache_teacher.cmd_run(ns("0/2"), _FakeTeacher())
    with pytest.raises(SystemExit):
        cache_teacher.main(["finalize"] + base)
    with pytest.raises(FileNotFoundError):
        load_manifest(cache)
    cache_teacher.cmd_run(ns("1/2"), _FakeTeacher())
    cache_teacher.main(["finalize"] + base)
    assert load_manifest(cache)["images"] == len(CityscapesFine(cs))
    assert len(CityscapesFine(cs, ["aachen"], teacher_dir=cache)[0]) == 4

    run = tmp_path / "run"
    args = ["train", "--name", "kd", "--depth", "2", "--heights", "32,48", "--batch", "2", "--frame-hw", "64,128",
            "--no-pretrained", "--cityscapes", str(cs), "--split", str(split), "--run-dir", str(run), "--workers", "0",
            "--eval-every", "0", "--epochs", "2", "--warmup-epochs", "1", "--teacher-cache", str(cache)] + variant
    steps = len(CityscapesFine(cs, ["aachen", "bochum"])) // 2
    tws.main(args + ["--max-steps", str(steps)])  # one epoch, then resume
    assert not (run / "weights.pt").exists()
    hs = "32,64" if "sgd-crop" in variant else "32,48"
    tws.main(args + ["--eval-heights", hs])
    logs = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    assert logs[-1]["step"] == 2 * steps and all(r["kd_loss"] > 0 and np.isfinite(r["loss"]) for r in logs)
    if "W2" in variant:
        assert logs[-1]["alpha"] > 0
        extra = 0.1 * logs[-1]["reg_smooth"] + 0.01 * logs[-1]["reg_ent"]
    else:
        extra = 0.0
    assert logs[-1]["loss"] == pytest.approx(logs[-1]["seg_loss"] + logs[-1]["kd_loss"] + extra, rel=1e-4)
    assert set(json.loads((run / "dev_eval.json").read_text())["heights"]) == set(hs.split(","))
    if "sgd-crop" in variant:  # PIDNet's values unless given by hand (epochs and batch are given here)
        c = json.loads((run / "run.json").read_text())["config"]
        assert (c["lr_head"], c["lr_backbone"], c["weight_decay"], c["epochs"], c["batch"]) == (1e-2, 1e-2, 5e-4, 2, 2)
        assert c["zoom"] == [0.5, 2.0] and c["crop"] == [64, 96]


def test_random_crops_show_the_same_place_in_image_labels_and_teacher():
    h, w, n = 128, 256, 64
    ys, xs = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    lab = ((ys // 32) * 4 + xs // 64).to(torch.uint8)  # 16 blocks, each its own class
    img = torch.stack((xs * 255 // w, ys * 255 // h, lab * 10)).to(torch.uint8)
    p = F.one_hot(lab.long(), 19).permute(2, 0, 1).float()
    p = F.avg_pool2d(p, 4)
    idx, logp = (v.expand(n, -1, -1, -1) for v in _cache(p))
    gen = torch.Generator().manual_seed(0)
    x, y, theta = random_crop_batch(img.expand(n, -1, -1, -1), lab.expand(n, -1, -1), gen, (128, 128), jitter=0.0)
    assert x.shape == (n, 3, 128, 128) and y.shape == (n, 128, 128) and y.dtype == torch.int64
    ok = y != IGNORE
    assert 0.7 < ok.float().mean() < 1 and abs(float(x[:, 2][~ok].mean()) - 0.5) < 0.05  # grey outside the frame
    spread = F.max_pool2d(y.float()[:, None], 5, 1, 2) + F.max_pool2d(-y.float()[:, None], 5, 1, 2)
    same = (spread[:, 0] == 0) & ok  # away from class borders
    same[:, [0, -1]] = same[:, :, [0, -1]] = False  # and from a frame edge that falls on the crop's edge
    assert (x[:, 2][same] * 255 / 10 - y[same]).abs().max() < 0.2
    q, inside = warp_teacher(idx, logp, theta, (32, 32))
    assert q.shape[-2:] == (32, 32)
    cell = same[:, 2::4, 2::4] & inside
    assert cell.float().mean() > 0.4 and (q.argmax(1)[cell] == y[:, 2::4, 2::4][cell]).float().mean() > 0.98
    s = 128 / (256 * theta[:, 0, 0].abs())  # scale of the frame inside the crop
    assert s.min() < 0.7 and s.max() > 1.8 and (theta[:, 0, 0] < 0).any() and (theta[:, 0, 0] > 0).any()
