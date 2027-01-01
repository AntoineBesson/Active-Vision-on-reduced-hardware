"""Encoder pretraining: packing, crops, teacher copy, resume, hand-over to train_warp_seg. CPU, random weights."""

import io
import json
import tarfile
import zipfile

import numpy as np
import pytest

torch = pytest.importorskip("torch")
timm = pytest.importorskip("timm")
Image = pytest.importorskip("PIL.Image")

from warp_seg import pretrain as pt  # noqa: E402

TEACHER = "vit_base_patch16_dinov3"
GEN = torch.Generator
SMALL = dict(depth=1, embed_dim=48, num_heads=3)


def _jpeg(seed, wh=(400, 320)):
    rng = np.random.default_rng(seed)
    im = Image.fromarray(rng.integers(0, 255, (5, 6, 3), dtype=np.uint8)).resize(wh, Image.BICUBIC)
    f = io.BytesIO()
    im.save(f, "JPEG")
    return f.getvalue()


@pytest.fixture()
def packed(tmp_path):
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as z:
        for i in range(12):
            z.writestr(f"train/{i}.jpg", _jpeg(i))
        z.writestr("train/broken.jpg", b"not an image")
        z.writestr("readme.txt", "x")
    inner = io.BytesIO()
    with tarfile.open(fileobj=inner, mode="w") as t:
        for i in range(10):
            info, raw = tarfile.TarInfo(f"n01_{i}.JPEG"), _jpeg(100 + i, (200, 250))
            info.size = len(raw)
            t.addfile(info, io.BytesIO(raw))
    with tarfile.open(tmp_path / "b.tar", "w") as t:
        info = tarfile.TarInfo("n01.tar")
        info.size = len(inner.getvalue())
        t.addfile(info, io.BytesIO(inner.getvalue()))
    m = pt.pack_images([tmp_path / "a.zip", tmp_path / "b.tar"], tmp_path / "packed", short=128, workers=0, shard_mb=0)
    return tmp_path / "packed", m


def test_pack_reads_zip_and_nested_tar_and_counts_bad_files(packed):
    root, m = packed
    assert m["images"] == 22 and m["skipped"] == 1 and m["per_source"] == {"a.zip": 12, "b.tar": 10}
    assert len(list(root.glob("shard_*.bin"))) == 22  # shard_mb=0: a new shard per image
    ds = pt.PackedImages(root, 64, train=False)
    im = Image.open(io.BytesIO(ds._read(0)))
    assert im.size == (160, 128) and ds[21].shape == (3, 64, 64) and ds[0].dtype == torch.uint8


def test_crops_vary_but_show_the_right_image(packed):
    ds = pt.PackedImages(packed[0], 64)
    centre = pt.PackedImages(packed[0], 64, train=False)
    torch.manual_seed(0)
    a, b = ds[3], ds[3]
    assert not torch.equal(a, b)
    near = [(a.float().mean((1, 2)) - centre[i].float().mean((1, 2))).abs().sum() for i in range(12)]
    assert int(torch.stack(near).argmin()) == 3


def test_target_is_standardised_and_teacher_is_frozen():
    c = pt.CopyTeacher((8, 16), TEACHER, pretrained=False, **SMALL)
    x = torch.randn(6, 3, 64, 64)
    c.measure(x)
    t = c.norm(c.features(x))
    assert t.mean((0, 2, 3)).abs().max() < 1e-3 and (t.var((0, 2, 3), unbiased=False) - 1).abs().max() < 0.05
    feats = [torch.randn(6, 8, 4, 4, requires_grad=True), torch.randn(6, 16, 2, 2, requires_grad=True)]
    before = c.norm.running_mean.clone()
    c.train()
    c(x, feats).backward()
    assert all(f.grad.abs().sum() > 0 for f in feats) and torch.equal(before, c.norm.running_mean)
    assert not any("teacher" in k for k in c.state_dict()) and len(list(c.parameters())) == 4
    assert all(p.grad is None for p in c._teacher[0].parameters())


def test_reads_compressed_tars(tmp_path):
    with tarfile.open(tmp_path / "c.tar.gz", "w:gz") as t:
        for i in range(3):
            info, raw = tarfile.TarInfo(f"d/{i}.jpg"), _jpeg(200 + i)
            info.size = len(raw)
            t.addfile(info, io.BytesIO(raw))
    (tmp_path / "d.tgz").write_bytes((tmp_path / "c.tar.gz").read_bytes())
    assert len(list(pt.iter_images(tmp_path / "c.tar.gz"))) == 3 and len(list(pt.iter_images(tmp_path))) == 6


def test_reads_the_image_column_of_parquet_files(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    rows = [{"bytes": _jpeg(200 + i), "path": f"{i}.JPEG"} for i in range(5)] + [{"bytes": None, "path": "x"}]
    pq.write_table(pa.table({"image": rows, "label": list(range(6))}), tmp_path / "train-0.parquet", row_group_size=2)
    got = list(pt.iter_images(tmp_path / "train-0.parquet"))
    assert [n for n, _ in got] == [f"{i}.JPEG" for i in range(5)] and got[3][1] == rows[3]["bytes"]
    assert len(list(pt.iter_images(tmp_path))) == 5
    m = pt.pack_images([tmp_path / "train-0.parquet"], tmp_path / "p", short=64, workers=0)
    assert m["images"] == 5 and m["per_source"] == {"train-0.parquet": 5}
    pq.write_table(pa.table({"label": [1]}), tmp_path / "bad.parquet")
    with pytest.raises(ValueError, match="no image column"):
        list(pt.iter_images(tmp_path / "bad.parquet"))


def test_accumulation_runs_and_must_divide_the_batch(packed, tmp_path):
    with pytest.raises(ValueError, match="multiple of accum"):
        _go(packed[0], tmp_path / "bad", 1, accum=3)
    _, row = _go(packed[0], tmp_path / "acc", 1, accum=2)
    assert row["epoch"] == 1 and np.isfinite(row["loss"])
    assert torch.load(tmp_path / "acc" / "last.pt", weights_only=False)["config"]["accum"] == 2


def _go(root, run, epochs, **kw):
    torch.manual_seed(0)
    enc = timm.create_model("resnet18d", features_only=True, out_indices=(-3, -2, -1))
    cop = pt.CopyTeacher(enc.feature_info.channels()[1:], TEACHER, pretrained=False, **SMALL)
    # a real teacher is the same on every start; here it is random, so fix it
    torch.manual_seed(1)
    for p in cop._teacher[0].parameters():
        torch.nn.init.normal_(p, std=0.05)
    return enc, pt.pretrain(enc, cop, root, run, "cpu", encoder_name="resnet18d", epochs=epochs, batch=4, size=64,
                            workers=0, keep_every=1, **kw)


def test_learns_resumes_and_feeds_the_segmentation_network(packed, tmp_path):
    from scripts import train_warp_seg as tws
    from tests.test_warp_seg_train import _fake_cityscapes

    root, run = packed[0], tmp_path / "run"
    real, calls = pt._save, []

    def stop_after_two(obj, path):
        real(obj, path)
        if path.name == "last.pt":
            calls.append(obj["epoch"])
            if calls == [1, 2]:
                raise KeyboardInterrupt  # the time limit

    pt._save = stop_after_two
    try:
        with pytest.raises(KeyboardInterrupt):
            _go(root, run, 4)
        enc, _ = _go(root, run, 4)
    finally:
        pt._save = real
    log = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in log] == [1, 2, 3, 4] and log[-1]["loss"] < log[0]["loss"]
    with pytest.raises(ValueError, match="other settings"):
        _go(root, run, 4, lr=5e-4)

    w = run / "encoder_e004.pt"
    cs, split, out = tmp_path / "cs", tmp_path / "split.json", tmp_path / "seg"
    _fake_cityscapes(cs, ["aachen", "zurich"])
    split.write_text(json.dumps({"train": ["aachen"], "dev": ["zurich"]}))
    args = ["train", "--name", "c", "--encoder", "resnet18d", "--dec-ch", "32", "--heights", "64", "--batch", "2",
            "--frame-hw", "64,128", "--no-pretrained", "--cityscapes", str(cs), "--split", str(split), "--run-dir",
            str(out), "--workers", "0", "--eval-every", "0", "--epochs", "1", "--lr-backbone", "0",
            "--encoder-weights", str(w)]
    tws.main(args)
    got = torch.load(out / "weights.pt", weights_only=False)
    assert torch.equal(got["state_dict"]["encoder.conv1.0.weight"].cpu(), enc.state_dict()["conv1.0.weight"].cpu())
    assert len(got["config"]["encoder_sha256"]) == 64
    bad = [a if a != "resnet18d" else "repvgg_a0" for a in args]
    with pytest.raises(SystemExit, match="holds resnet18d"):
        tws.main(bad)


def test_append_packs_a_dataset_in_parts(packed, tmp_path):
    root, _ = packed
    before = [pt.PackedImages(root, 64, train=False)[i] for i in range(22)]
    with tarfile.open(tmp_path / "c.tar.gz", "w:gz") as t:
        t.addfile(tarfile.TarInfo("folder.jpg.txt"))
        link = tarfile.TarInfo("link.jpg")
        link.type, link.linkname = tarfile.SYMTYPE, "nowhere.jpg"
        t.addfile(link)
        info, raw = tarfile.TarInfo("x.jpg"), _jpeg(500)
        info.size = len(raw)
        t.addfile(info, io.BytesIO(raw))
    with pytest.raises(FileExistsError):
        pt.pack_images([tmp_path / "c.tar.gz"], root, short=128, workers=0)
    m = pt.pack_images([tmp_path / "c.tar.gz"], root, short=128, quality=80, workers=0, append=True)
    assert m["quality_per_source"] == {"a.zip": 90, "b.tar": 90, "c.tar.gz": 80}
    assert m["images"] == 23 and m["per_source"]["c.tar.gz"] == 1 and m["per_source"]["a.zip"] == 12
    ds = pt.PackedImages(root, 64, train=False)
    assert all(torch.equal(a, ds[i]) for i, a in enumerate(before)) and ds[22].shape == (3, 64, 64)
    with pytest.raises(ValueError, match="new and distinct"):
        pt.pack_images([tmp_path / "c.tar.gz"], root, short=128, workers=0, append=True)


def test_accumulated_step_equals_the_full_batch():
    torch.manual_seed(0)
    c = pt.CopyTeacher((8, 16), TEACHER, pretrained=False, **SMALL)
    x, f = torch.randn(4, 3, 64, 64), [torch.randn(4, 8, 4, 4), torch.randn(4, 16, 2, 2)]
    c.measure(x)
    c(x, f).backward()
    full = [p.grad.clone() for p in c.parameters()]
    c.zero_grad()
    for k in (slice(0, 2), slice(2, 4)):
        (c(x[k], [v[k] for v in f]) / 2).backward()
    assert all(torch.allclose(a, p.grad, atol=1e-6) for a, p in zip(full, c.parameters()))


def test_smoke_leaves_no_weights(packed, tmp_path):
    _, row = _go(packed[0], tmp_path / "s", 4, max_steps=2, accum=2)
    assert row["epoch"] == 1 and not list((tmp_path / "s").glob("*.pt"))


def test_warm_start_with_added_layers_begins_where_the_old_run_ended(packed, tmp_path, monkeypatch):
    from warp_seg.convseg import added_blocks, make_encoder

    def go(name, run, **kw):
        torch.manual_seed(0)
        enc = make_encoder(name)
        cop = pt.CopyTeacher(enc.feature_info.channels()[1:], TEACHER, pretrained=False, **SMALL)
        torch.manual_seed(1)
        for p in cop._teacher[0].parameters():
            torch.nn.init.normal_(p, std=0.05)
        return enc, pt.pretrain(enc, cop, packed[0], run, "cpu", encoder_name=name, batch=4, size=64, workers=0,
                                keep_every=1, **kw)

    _, end = go("repvgg_a1", tmp_path / "old", epochs=1)
    last = torch.load(tmp_path / "old/last.pt", weights_only=False)
    new = dict(epochs=2, lr=1e-4, warm=last, new_blocks=added_blocks("repvgg_a1_d2"))
    enc, _ = go("repvgg_a1_d2", tmp_path / "new", **new, min_start_cosine=end["heldout_cosine"] - 0.01)
    log = [json.loads(line) for line in (tmp_path / "new/log.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in log] == [0, 1, 2]
    assert abs(log[0]["heldout_cosine"] - end["heldout_cosine"]) < 1e-3
    assert enc.stages_2[15].conv_kxk.bn.weight.abs().sum() > 0  # the new layers learn
    seeds, real = [], torch.Generator.manual_seed
    monkeypatch.setattr(pt.torch, "Generator", lambda: type("G", (), {"manual_seed": lambda _, n: (
        seeds.append(n), real(GEN(), n))[1]})())
    go("repvgg_a1_d2", tmp_path / "order", **{**new, "epochs": 1})
    assert seeds[-1] == 1  # after the old run's epoch 0: not the same order and crops again

    # a second warm start, from a run that already has the blocks: they stay as trained, and the count goes on
    deep = torch.load(tmp_path / "new/last.pt", weights_only=False)
    assert deep["epoch"] == 2 and deep["epochs_seen"] == 3
    seeds.clear()
    asked, match = [], pt.match_identity
    monkeypatch.setattr(pt, "match_identity", lambda e, blocks, x: (asked.append(list(blocks)), match(e, blocks, x)))
    go("repvgg_a1_d2", tmp_path / "third", **{**new, "epochs": 1, "warm": deep, "lr": 0.0})
    assert asked == [[]] and seeds[-1] == 3
    log = [json.loads(line) for line in (tmp_path / "third/log.jsonl").read_text().splitlines()]
    last_cos = json.loads((tmp_path / "new/log.jsonl").read_text().splitlines()[-1])["heldout_cosine"]
    assert log[0]["heldout_cosine"] == pytest.approx(last_cos, abs=1e-5)
    with pytest.raises(ValueError, match="at the start"):
        go("repvgg_a1_d2", tmp_path / "low", **new, min_start_cosine=1.0)
    with pytest.raises(ValueError, match="warm start"):
        go("repvgg_a1_d2", tmp_path / "bad", epochs=1, warm=last)
