"""Task 4 harness: data split, augmentation, optimiser groups, schedule, multi-height switching,
a tiny end-to-end train -> resume -> eval -> gate1 run on synthetic Cityscapes-shaped files."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

pytest.importorskip("timm")
try:
    import cv2
except ImportError:
    cv2 = None

from warp_seg.data import IGNORE, CityscapesFine, augment_batch, load_split, to_train_ids  # noqa: E402
from warp_seg.model import WarpDINOv3SegNet  # noqa: E402
from warp_seg.train import TrainConfig, gate1, height_for_step, lr_factor, param_groups, run_training, warp_hw  # noqa: E402


def test_split_is_15_3_and_disjoint():
    s = load_split()
    assert len(s["train"]) == 15 and sorted(s["dev"]) == ["tubingen", "weimar", "zurich"]
    assert not set(s["train"]) & set(s["dev"])


def test_label_mapping_hood_is_ignored():
    a = np.array([[7, 26, 1], [33, 0, 255]], dtype=np.uint8)  # road, car, ego vehicle / bicycle, unlabeled
    assert to_train_ids(a).tolist() == [[0, 13, IGNORE], [18, IGNORE, IGNORE]]


def test_augment_identity_and_label_values():
    g = torch.Generator().manual_seed(0)
    img = torch.randint(0, 256, (2, 3, 32, 64), dtype=torch.uint8)
    lab = torch.randint(0, 19, (2, 32, 64), dtype=torch.uint8)
    lab[:, :4] = IGNORE
    x, y = augment_batch(img, lab, g, zoom=(1.0, 1.0), flip=False, jitter=0.0)
    assert torch.allclose(x, img.float() / 255, atol=1e-5)
    assert torch.equal(y, lab.long())
    # zoom out: padded border is ignored, every other label is a real class
    x, y = augment_batch(img, lab, g, zoom=(2.0, 2.0), flip=True, jitter=0.25)
    vals = set(torch.unique(y).tolist())
    assert IGNORE in vals and vals <= set(range(19)) | {IGNORE}
    assert x.shape == (2, 3, 32, 64) and 0 <= float(x.min()) and float(x.max()) <= 1


def test_flip_mirrors_labels():
    g = torch.Generator().manual_seed(3)
    lab = torch.arange(64, dtype=torch.uint8).remainder(19).view(1, 1, 64).expand(1, 32, 64).contiguous()
    img = torch.zeros(1, 3, 32, 64, dtype=torch.uint8)
    flipped = None
    for _ in range(20):
        _, y = augment_batch(img, lab, g, zoom=(1.0, 1.0), flip=True, jitter=0.0)
        if not torch.equal(y, lab.long()):
            flipped = y
            break
    assert flipped is not None and torch.equal(flipped, lab.long().flip(-1))


def test_schedule_and_heights():
    assert lr_factor(0, 100, 10) == pytest.approx(0.1)
    assert lr_factor(9, 100, 10) == pytest.approx(1.0)
    assert lr_factor(100, 100, 10) == pytest.approx(0.0)
    hs = [height_for_step((384, 416, 448, 512, 576), 0, s) for s in range(200)]
    assert hs == [height_for_step((384, 416, 448, 512, 576), 0, s) for s in range(200)]
    assert set(hs) == {384, 416, 448, 512, 576}
    assert warp_hw(448, (1024, 2048)) == (448, 896)


def test_param_groups_layer_decay():
    cfg = TrainConfig(name="t", depth=4, heights=[32])
    m = WarpDINOv3SegNet(mode="U", warp_hw=(32, 64), frame_hw=(64, 128), depth=4)
    groups = param_groups(m, cfg)
    lr = {n: g["lr"] for g in groups for n in g["names"]}
    wd = {n: g["weight_decay"] for g in groups for n in g["names"]}
    assert lr["vit.vit.blocks.3.attn.qkv.weight"] == pytest.approx(1e-4)
    assert lr["vit.vit.blocks.0.attn.qkv.weight"] == pytest.approx(1e-4 * 0.85 ** 3)
    assert lr["vit.vit.patch_embed.proj.weight"] == pytest.approx(1e-4 * 0.85 ** 4)
    assert lr["cls.weight"] == pytest.approx(1e-3) and lr["vit.scale_proj.weight"] == pytest.approx(1e-3)
    assert wd["vit.vit.blocks.0.norm1.weight"] == 0.0 and wd["vit.vit.blocks.0.attn.qkv.weight"] == 0.01
    assert wd["vit.vit.cls_token"] == 0.0
    n_all = sum(1 for p in m.parameters() if p.requires_grad)
    assert sum(len(g["params"]) for g in groups) == n_all


@pytest.mark.parametrize("mode", ["U", "W1", "W2"])
def test_set_warp_hw_keeps_weights(mode):
    m = WarpDINOv3SegNet(mode=mode, warp_hw=(32, 64), frame_hw=(64, 128), depth=2)
    keys = set(m.state_dict())
    x = torch.rand(1, 3, 64, 128)
    a, _ = m.logits(x)
    m.set_warp_hw((48, 96))
    b, _ = m.logits(x)
    assert a.shape[-2:] == (8, 16) and b.shape[-2:] == (12, 24)
    assert set(m.state_dict()) == keys
    m.set_warp_hw((32, 64))
    c, _ = m.logits(x)
    assert torch.allclose(a, c)


def test_gate1_rule():
    def curve(vals):
        return {str(h): {"miou": v} for h, v in zip((384, 416, 448, 512, 576), vals)}
    ok = gate1(curve([66, 68, 69, 71, 71.8]), curve([60, 62, 65, 71.5, 70]))
    assert ok["pass"]
    assert not gate1(curve([66, 68, 69, 69.9, 71]), curve([0, 0, 0, 69, 0]))["pass"]  # rule 1
    assert not gate1(curve([66, 68, 67.5, 71, 72]), curve([0, 0, 0, 71, 0]))["pass"]  # rule 2
    assert not gate1(curve([66, 68, 69, 71, 72]), curve([0, 0, 0, 72.5, 0]))["pass"]  # rule 3


def _write_png(path: Path, arr: np.ndarray, color: bool) -> None:
    if cv2 is not None:
        cv2.imwrite(str(path), arr[:, :, ::-1] if color else arr)
    else:
        from PIL import Image

        Image.fromarray(arr).save(path)


def _fake_cityscapes(root: Path, cities, n=3, hw=(64, 128)):
    rng = np.random.default_rng(0)
    ids = np.array(list({7: 0, 8: 1, 11: 2, 26: 13, 23: 10, 1: 255}.keys()), dtype=np.uint8)
    for c in cities:
        (root / "leftImg8bit/train" / c).mkdir(parents=True, exist_ok=True)
        (root / "gtFine/train" / c).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            key = f"{c}_000000_{i:06d}"
            lab = ids[rng.integers(0, len(ids), (hw[0] // 8, hw[1] // 8))].repeat(8, 0).repeat(8, 1)
            img = (rng.random((*hw, 3)) * 60).astype(np.uint8) + (lab[..., None] * 5).astype(np.uint8)
            _write_png(root / "leftImg8bit/train" / c / f"{key}_leftImg8bit.png", img, color=True)
            _write_png(root / "gtFine/train" / c / f"{key}_gtFine_labelIds.png", lab, color=False)


def test_end_to_end_tiny(tmp_path):
    from scripts import train_warp_seg as tws

    cs = tmp_path / "cs"
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train": ["aachen", "bochum"], "dev": ["zurich"]}))
    _fake_cityscapes(cs, ["aachen", "bochum", "zurich"])
    ds = CityscapesFine(cs, ["aachen"], cache_dir=tmp_path / "npy")
    a1, b1 = ds[0]
    a2, b2 = ds[0]  # from the cache
    assert torch.equal(a1, a2) and torch.equal(b1, b2) and a1.dtype == torch.uint8 and b1.shape == (64, 128)
    run = tmp_path / "run"
    base = ["train", "--name", "tiny", "--mode", "U", "--depth", "2", "--heights", "32,48", "--batch", "2",
            "--frame-hw", "64,128", "--no-pretrained", "--cityscapes", str(cs), "--split", str(split),
            "--cache-dir", str(tmp_path / "npy"), "--run-dir", str(run), "--workers", "0", "--eval-every", "1",
            "--warmup-epochs", "1"]
    # Stopping at 3 steps = end of epoch 1 of 2: saves ckpt_last.pt, does NOT write weights.pt or dev_eval.json
    tws.main(base + ["--epochs", "2", "--max-steps", "3", "--eval-heights", "32,48"])
    state = torch.load(run / "ckpt_last.pt", weights_only=False)
    assert state["epoch"] == 1 and state["step"] == 3
    assert not (run / "weights.pt").exists()
    assert not (run / "dev_eval.json").exists()
    with pytest.raises(SystemExit):  # another config in the same folder is refused
        tws.main(base + ["--epochs", "3"])
    tws.main(base + ["--epochs", "2"])  # resumes cleanly after epoch 1 without needing to delete weights.pt
    assert torch.load(run / "ckpt_last.pt", weights_only=False)["step"] == 6
    assert (run / "weights.pt").exists()
    logs = [json.loads(l) for l in (run / "log.jsonl").read_text().splitlines()]
    assert logs and all(np.isfinite(r["loss"]) for r in logs)
    assert (run / "dev_monitor.jsonl").exists()
    tws.main(["eval", "--run-dir", str(run), "--cityscapes", str(cs), "--split", str(split), "--heights", "32,48,64",
              "--workers", "0"])
    ev = json.loads((run / "dev_eval.json").read_text())
    assert set(ev["heights"]) == {"32", "48", "64"} and ev["frames"] == 3
    assert all(0 <= v["miou"] <= 100 for v in ev["heights"].values())


def test_max_steps_mid_epoch_smoke_skips_ckpt_weights_and_eval(tmp_path):
    from scripts import train_warp_seg as tws

    cs = tmp_path / "cs"
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train": ["aachen", "bochum"], "dev": ["zurich"]}))
    _fake_cityscapes(cs, ["aachen", "bochum", "zurich"])
    run = tmp_path / "smoke"
    # 6 train frames, batch=2 -> per_epoch=3; --max-steps 2 stops mid-epoch
    tws.main(["train", "--name", "smoke", "--mode", "U", "--depth", "2", "--heights", "32", "--batch", "2",
              "--frame-hw", "64,128", "--no-pretrained", "--cityscapes", str(cs), "--split", str(split),
              "--run-dir", str(run), "--workers", "0", "--epochs", "1", "--max-steps", "2",
              "--eval-every", "0", "--eval-heights", "32,48"])
    assert not (run / "ckpt_last.pt").exists()
    assert not (run / "weights.pt").exists()
    assert not (run / "dev_eval.json").exists()
    logs = [json.loads(l) for l in (run / "log.jsonl").read_text().splitlines()]
    assert len(logs) == 1 and logs[0]["step"] == 2


def test_nan_in_tail_steps_raises_before_saving_ckpt(tmp_path):
    cs = tmp_path / "cs"
    _fake_cityscapes(cs, ["aachen", "zurich"], n=2)
    train_set = CityscapesFine(cs, ["aachen"])
    dev_set = CityscapesFine(cs, ["zurich"])
    cfg = TrainConfig(name="nan_test", mode="U", depth=2, heights=[32], frame_hw=(64, 128),
                      epochs=1, batch=2, eval_every=0, bf16=False, pretrained=False)
    m = WarpDINOv3SegNet(mode="U", warp_hw=(32, 64), frame_hw=(64, 128), depth=2)
    with torch.no_grad():
        m.cls.bias.fill_(float("nan"))
    run = tmp_path / "nan_run"
    # Only 1 step in the epoch (not a multiple of 50): epoch-end check must still raise before saving ckpt_last.pt
    with pytest.raises(FloatingPointError):
        run_training(cfg, m, train_set, dev_set, run, "cpu", workers=0)
    assert not (run / "ckpt_last.pt").exists()
    assert not (run / "weights.pt").exists()


def test_eomt_not_trainable_and_bad_loss():
    with pytest.raises(ValueError):
        TrainConfig(name="x", head="eomt")
    with pytest.raises(ValueError):
        TrainConfig(name="x", loss="focal")


def test_alpha_ramp_and_density_reg():
    from warp_seg.train import alpha_at, density_reg

    cfg = TrainConfig(name="x", mode="W2")
    assert alpha_at(0, cfg) == 0 and alpha_at(5, cfg) == 0 and alpha_at(12.5, cfg) == pytest.approx(0.5)
    assert alpha_at(20, cfg) == 1 and alpha_at(100, cfg) == 1
    ones = (torch.ones(2, 8), torch.ones(2, 16))
    sm, en = density_reg(ones)
    assert float(sm) == pytest.approx(0) and float(en) == pytest.approx(0, abs=1e-6)
    peaked = (torch.tensor([[1.0, 1, 6, 1, 1, 1, 1, 1]]), torch.ones(1, 16))
    sm, en = density_reg(peaked)
    assert float(sm) > 0 and float(en) > 0


def test_ohem_keeps_hard_pixels():
    from warp_seg.train import ohem_ce

    logits = torch.zeros(1, 2, 1, 4)
    logits[0, 0, 0, :2] = 10  # two easy pixels for class 0
    target = torch.tensor([[[0, 0, 1, 255]]])
    full = torch.nn.functional.cross_entropy(logits, target, ignore_index=255)
    hard = ohem_ce(logits, target, thresh=0.7, min_kept=1)
    assert float(hard) > float(full)  # easy pixels dropped, ignored pixel never counted


def test_ohem_fast_path_matches_kthvalue_and_nan_propagates():
    from warp_seg.train import ohem_ce

    torch.manual_seed(0)
    logits = torch.randn(2, 19, 16, 32) * 3
    target = torch.randint(0, 19, (2, 16, 32))
    ce = torch.nn.functional.cross_entropy(logits, target, reduction="none").flatten()
    p = torch.exp(-ce)
    for k in (8, 64, int((p <= 0.7).sum()) + 50):  # fast path, fast path, kthvalue fallback
        kth = torch.kthvalue(p, min(k, p.numel())).values
        ref = ce[p <= torch.clamp(kth, min=0.7)].mean()
        assert float(ohem_ce(logits, target, 0.7, k)) == pytest.approx(float(ref), rel=1e-6)
    logits[0, :, 0, 0] = float("nan")
    assert not torch.isfinite(ohem_ce(logits, target, 0.7, 8))


@pytest.mark.parametrize("variant", [["--mode", "W2"], ["--mode", "W2", "--no-geometry"],
                                     ["--mode", "W2", "--loss", "ohem"], ["--mode", "W1"],
                                     ["--mode", "U", "--stem-scale", "2"]])
def test_task5_variants_train_and_eval(tmp_path, variant):
    from scripts import train_warp_seg as tws

    cs = tmp_path / "cs"
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train": ["aachen", "bochum"], "dev": ["zurich"]}))
    _fake_cityscapes(cs, ["aachen", "bochum", "zurich"])
    run = tmp_path / "run"
    # alpha ramp compressed to the tiny run: hold 0 epochs so the warp is active from step 1
    tws.main(["train", "--name", "v", "--depth", "2", "--heights", "32,48", "--batch", "2", "--frame-hw", "64,128",
              "--no-pretrained", "--cityscapes", str(cs), "--split", str(split), "--run-dir", str(run),
              "--workers", "0", "--eval-every", "0", "--epochs", "2", "--warmup-epochs", "1",
              "--eval-heights", "32,48", "--alpha-hold-epochs", "0", "--alpha-full-epoch", "1"] + variant)
    assert (run / "weights.pt").exists() and (run / "dev_eval.json").exists()
    logs = [json.loads(l) for l in (run / "log.jsonl").read_text().splitlines()]
    assert all(np.isfinite(r["loss"]) for r in logs)
    if "W2" in variant:
        assert logs[-1]["alpha"] > 0.0 and "reg_ent" in logs[-1]
        assert logs[-1]["dy_max"] > 1.0 or logs[-1]["dx_max"] > 1.0  # the warp left the identity
        run_cfg = json.loads((run / "run.json").read_text())["config"]
        lam = (1.0, 0.1) if "ohem" in variant else (0.1, 0.01)
        assert (run_cfg["lam_smooth"], run_cfg["lam_ent"]) == pytest.approx(lam)


def test_w2_gets_gradient_once_alpha_is_on():
    from warp_seg.train import density_reg, frame_logits

    torch.manual_seed(0)
    m = WarpDINOv3SegNet(mode="W2", warp_hw=(32, 64), frame_hw=(64, 128), depth=2)
    m.front.alpha.fill_(1.0)
    x = torch.rand(2, 3, 64, 128)
    y = torch.randint(0, 19, (2, 64, 128))
    logits, w = frame_logits(m, x)
    sm, en = density_reg(w.dens)
    (torch.nn.functional.cross_entropy(logits, y) + sm + en).backward()
    g = m.front.net[-1].weight.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0


def test_gate1_cli_exit_code(tmp_path):
    from scripts import train_warp_seg as tws

    def write(d, vals):
        d.mkdir()
        (d / "dev_eval.json").write_text(json.dumps({"heights": {str(h): {"miou": v} for h, v in
                                                                 zip((384, 416, 448, 512, 576), vals)}}))
    write(tmp_path / "m", [66, 68, 69, 71, 72])
    write(tmp_path / "s", [0, 0, 0, 71.5, 0])
    write(tmp_path / "bad", [66, 68, 69, 69, 72])
    tws.main(["gate1", "--multi", str(tmp_path / "m"), "--single", str(tmp_path / "s")])
    with pytest.raises(SystemExit) as e:
        tws.main(["gate1", "--multi", str(tmp_path / "bad"), "--single", str(tmp_path / "s")])
    assert e.value.code == 3


def test_monitoring_stays_inside_the_training_heights():
    from scripts.train_warp_seg import monitor_height

    assert monitor_height([384, 416, 448, 512, 576]) == 512
    assert monitor_height([224, 256, 288, 320]) == 320
