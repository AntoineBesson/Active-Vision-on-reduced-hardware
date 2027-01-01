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


def test_height_switch_keeps_weights_and_state_dict():
    net = ConvSegNet(mode="W1", warp_hw=(64, 128), frame_hw=FRAME, dec_ch=32).eval()
    x, keys = torch.rand(1, 3, *FRAME), list(net.state_dict())
    with torch.no_grad():
        ref = net.logits(x)[0]
        assert net.set_warp_hw((96, 192)).logits(x)[0].shape[-2:] == (12, 24)
        assert list(net.state_dict()) == keys
        assert torch.equal(net.set_warp_hw((64, 128)).logits(x)[0], ref)
    with pytest.raises(ValueError, match="multiples of 32"):
        net.set_warp_hw((80, 160))


def _distiller(**kw):
    from warp_seg.distill import FeatureDistiller

    return FeatureDistiller((8, 16), "vit_small_patch16_dinov3", pretrained=False, depth=1, **kw)


def test_feature_loss_is_zero_on_the_teacher_and_trains_only_the_projections():
    d = _distiller()
    img = torch.rand(2, 3, 64, 128)
    t = d.target(img)
    assert t.shape == (2, 384, 4, 8) and not t.requires_grad
    names = {n for n, _ in d.named_parameters()}
    assert names == {f"proj.{i}.{k}" for i in (0, 1) for k in ("weight", "bias")} == set(d.state_dict())
    d.train()
    assert not d._teacher[0].training
    half = torch.nn.functional.interpolate(t, size=(2, 4), mode="bilinear", antialias=True)
    d.proj = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])
    assert float(d(img, 3 * t, 5 * half)) == pytest.approx(0, abs=1e-5)  # scale does not matter
    assert float(d(img, -t, -half)) == pytest.approx(2, abs=1e-5)


def test_teacher_input_is_capped():
    seen = []
    d = _distiller(max_height=32)
    forward = d._teacher[0].forward_features
    d._teacher[0].forward_features = lambda x: (seen.append(tuple(x.shape[-2:])), forward(x))[1]
    assert d.target(torch.rand(1, 3, 96, 192)).shape[-2:] == (2, 4) and seen == [(32, 64)]


@pytest.mark.parametrize("extra", [[], ["--feat-teacher", "vit_small_patch16_dinov3"], ["--mode", "W1"]])
def test_train_resume_eval(tmp_path, extra, monkeypatch):
    import json

    from scripts import train_warp_seg as tws
    from tests.test_warp_seg_train import _fake_cityscapes
    from warp_seg.data import CityscapesFine

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cs, run, split = tmp_path / "cs", tmp_path / "run", tmp_path / "split.json"
    _fake_cityscapes(cs, ["aachen", "bochum", "zurich"])
    split.write_text(json.dumps({"train": ["aachen", "bochum"], "dev": ["zurich"]}))
    args = ["train", "--name", "c", "--encoder", "hgnetv2_b2", "--dec-ch", "32", "--heights", "32,64", "--batch", "2",
            "--frame-hw", "64,128", "--no-pretrained", "--cityscapes", str(cs), "--split", str(split), "--run-dir",
            str(run), "--workers", "0", "--eval-every", "0", "--epochs", "2", "--warmup-epochs", "1", *extra]
    steps = len(CityscapesFine(cs, ["aachen", "bochum"])) // 2
    tws.main(args + ["--max-steps", str(steps)])  # one epoch, then resume
    assert ("feat" in torch.load(run / "ckpt_last.pt", weights_only=False)) == ("--feat-teacher" in extra)
    tws.main(args + ["--eval-heights", "32,64"])
    log = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()][-1]
    assert log["step"] == 2 * steps
    assert log["loss"] == pytest.approx(log["seg_loss"] + 0.5 * log.get("feat_loss", 0.0), rel=1e-4)
    assert ("feat_loss" in log) == ("--feat-teacher" in extra)
    assert json.loads((run / "run.json").read_text())["config"]["lr_backbone"] == 3e-4  # Gate 2 recipe by default
    assert set(json.loads((run / "dev_eval.json").read_text())["heights"]) == {"32", "64"}
    names = set(torch.load(run / "weights.pt", weights_only=False)["state_dict"])
    assert not [n for n in names if "proj" in n or "teacher" in n]


def test_step_leaves_nothing_behind_and_clips_the_projections(tmp_path, monkeypatch):
    from warp_seg import train as tr

    class Frames(torch.utils.data.Dataset):
        def __len__(self):
            return 4

        def __getitem__(self, i):
            return (torch.randint(0, 256, (3, 64, 128), dtype=torch.uint8),
                    torch.randint(0, 19, (64, 128), dtype=torch.uint8))

    net = ConvSegNet(warp_hw=(64, 128), frame_hw=(64, 128), dec_ch=32)
    from warp_seg.distill import FeatureDistiller

    feat = FeatureDistiller(tuple(net.encoder.feature_info.channels()[1:]), "vit_small_patch16_dinov3",
                            pretrained=False, depth=1)
    clipped, groups = [], []
    clip, adamw = torch.nn.utils.clip_grad_norm_, torch.optim.AdamW

    def spy_clip(ps, m):
        assert net.kept is None and not net.keep_features  # already released when the step ends
        clipped.append({id(p) for p in ps})
        return clip(ps, m)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", spy_clip)
    monkeypatch.setattr(torch.optim, "AdamW", lambda g, **k: (groups.extend(g), adamw(g, **k))[1])
    cfg = tr.TrainConfig(name="x", encoder="hgnetv2_b2", heights=[64], frame_hw=(64, 128), epochs=1, batch=2,
                         eval_every=0, warmup_epochs=0, lam_feat=0.5, feat_teacher="t")
    tr.run_training(cfg, net, Frames(), Frames(), tmp_path, "cpu", workers=0, feat=feat)
    assert len(clipped) == 2 and clipped[0] == {id(p) for p in [*net.parameters(), *feat.parameters()]}
    wd = {id(p): g["weight_decay"] for g in groups for p in g["params"]}
    assert all(wd[id(p)] == (0.0 if p.ndim <= 1 else cfg.weight_decay) for p in feat.parameters())


def test_encoder_learning_rate_and_config_guards():
    from warp_seg.train import TrainConfig, param_groups

    cfg = TrainConfig(name="x", encoder="resnet18d", heights=[640], lr_backbone=3e-4)
    net = ConvSegNet(warp_hw=(64, 128), frame_hw=FRAME, encoder="resnet18d", dec_ch=32)
    lr = {n: g["lr"] for g in param_groups(net, cfg) for n in g["names"]}
    assert set(lr) == {n for n, _ in net.named_parameters()}
    assert all(v == (3e-4 if n.startswith("encoder.") else 1e-3) for n, v in lr.items())
    for bad in ({"heights": [400]}, {"mode": "W2"}, {"lam_feat": 1.0}):
        with pytest.raises(ValueError):
            TrainConfig(**{"name": "x", "encoder": "resnet18d", "heights": [640], **bad})


def test_conv_parts_stay_out_of_the_envelope():
    assert len(el.conv_parts()) == 2 * 2 * len(ENCODERS) and not set(el.conv_parts()) & set(el.all_parts())


def test_deeper_encoder_keeps_the_old_layers_and_folds():
    from warp_seg.convseg import added_blocks, make_encoder

    torch.manual_seed(0)
    old, new = make_encoder("repvgg_a1"), make_encoder("repvgg_a1_d2")
    assert added_blocks("repvgg_a1") == [] and added_blocks("repvgg_a1_d2") == ["stages_2.14", "stages_2.15"]
    miss, extra = new.load_state_dict(old.state_dict(), strict=False)
    assert not extra and {k.rsplit(".", k.count(".") - 1)[0] for k in miss} == {"stages_2.14", "stages_2.15"}
    net = ConvSegNet(warp_hw=(64, 128), frame_hw=FRAME, encoder="repvgg_a1_d2", dec_ch=32)
    x = torch.rand(2, 3, *FRAME)
    net.train().logits(x)[0].sum().backward()
    assert [n for n, p in net.named_parameters() if p.grad is None] == []
    assert net.encoder.stages_2[15].conv_kxk.bn.weight.grad.abs().sum() > 0  # a zero scale still learns
    with torch.no_grad():
        ref = net.eval().logits(x)[0]
        assert (ref - net.fuse_bn().logits(x)[0]).abs().max() < 1e-3 * ref.abs().max()


def test_average_of_the_weights_is_saved_resumed_and_scored(tmp_path, monkeypatch):
    import json

    from scripts import train_warp_seg as tws
    from tests.test_warp_seg_train import _fake_cityscapes
    from warp_seg import train as tr

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)  # exact equality below holds on the CPU only
    cs, split = tmp_path / "cs", tmp_path / "split.json"
    _fake_cityscapes(cs, ["aachen", "zurich"])
    split.write_text(json.dumps({"train": ["aachen"], "dev": ["zurich"]}))

    def go(run, *more, heights="64,96"):  # two heights: the averaged state must not depend on the current one
        torch.manual_seed(0)  # the decoder's first weights are drawn before the run sets its own seed
        tws.main(["train", "--name", "e", "--encoder", "resnet18d", "--dec-ch", "32", "--heights", heights, "--batch", "2",
                  "--frame-hw", "64,128", "--no-pretrained", "--cityscapes", str(cs), "--split", str(split), "--run-dir",
                  str(run), "--workers", "0", "--eval-every", "0", "--epochs", "6", "--eval-heights", "64", *more])

    go(tmp_path / "plain")
    go(tmp_path / "a", "--ema", "0.9")
    load = lambda p: torch.load(p, weights_only=False)["state_dict"]  # noqa: E731
    plain, raw, avg = load(tmp_path / "plain/weights.pt"), load(tmp_path / "a/weights.pt"), load(tmp_path / "a/weights_ema.pt")
    lines = (tmp_path / "a/log.jsonl").read_text().splitlines()
    assert {json.loads(line)["height"] for line in lines} == {64, 96}
    assert all(torch.equal(plain[k], raw[k]) for k in plain)  # averaging does not touch the training
    assert set(avg) == set(raw) and not torch.equal(avg["cls.weight"], raw["cls.weight"])
    assert (tmp_path / "a/dev_eval.json").exists() and (tmp_path / "a/dev_eval_ema.json").exists()
    assert not (tmp_path / "plain/weights_ema.pt").exists()

    real, seen = tr._save_atomic, []

    def stop(obj, path):
        real(obj, path)
        seen.append(path.name)
        if len(seen) == 1:
            raise KeyboardInterrupt  # the time limit, after epoch 1

    tr._save_atomic = stop
    try:
        with pytest.raises(KeyboardInterrupt):
            go(tmp_path / "b", "--ema", "0.9")
    finally:
        tr._save_atomic = real
    go(tmp_path / "b", "--ema", "0.9")
    again = load(tmp_path / "b/weights_ema.pt")
    assert all(torch.allclose(avg[k].float(), again[k].float(), atol=1e-5) for k in avg)
