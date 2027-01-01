"""Train and evaluate WarpDINOv3SegNet on the Cityscapes 15/3 city split (plan Task 4).

    # train (1x RTX 3090; scripts/cluster/train_warp_seg.sh wraps this)
    python -m scripts.train_warp_seg train --name U-multi --mode U --heights 384,416,448,512,576 \
        --cityscapes /tmp/cs --cache-dir /tmp/cs_npy --run-dir ~/avrh_results/warp_seg/runs/U-multi
    # dev-city curve of a finished run (heights + diagnostic 768/1024)
    python -m scripts.train_warp_seg eval --run-dir RUN --cityscapes /tmp/cs --heights 384,416,448,512,576,768,1024
    # Gate 1 (pre-registered rule in the plan)
    python -m scripts.train_warp_seg gate1 --multi RUN_A --single RUN_B [--threshold 70]

Official Cityscapes val is never read here (guardrail 6): only the cities of
configs/cityscapes_train_dev_split.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from warp_seg.data import CityscapesFine, load_split  # noqa: E402
from warp_seg.distill import distill_gate, load_manifest  # noqa: E402
from warp_seg.model import WarpDINOv3SegNet  # noqa: E402
from warp_seg.train import HEIGHTS, TrainConfig, evaluate, gate1, run_training, warp_hw  # noqa: E402


DEFAULTS = dict(lr_backbone=None, lr_head=1e-3, weight_decay=0.01, epochs=160, batch=8)


def _ints(s: str):
    return [int(v) for v in s.split(",") if v.strip()]


def _model(cfg: TrainConfig, checkpoint: str = None, pretrained: bool = None):
    if cfg.encoder:
        from warp_seg.convseg import ConvSegNet

        return ConvSegNet(mode=cfg.mode, warp_hw=warp_hw(cfg.heights[0], cfg.frame_hw), frame_hw=cfg.frame_hw,
                          encoder=cfg.encoder, dec_ch=cfg.dec_ch,
                          pretrained=cfg.pretrained if pretrained is None else pretrained)
    if getattr(cfg, "stem_scale", 1.0) != 1.0:
        from warp_seg.variants import HiResStemNet

        if cfg.mode == "W2" or cfg.head != "fpn4":
            raise SystemExit("--stem-scale: modes U / W1 with the fpn4 head only")
        return HiResStemNet(mode=cfg.mode, vit_hw=warp_hw(cfg.heights[0], cfg.frame_hw), stem_scale=cfg.stem_scale,
                            depth=cfg.depth, frame_hw=cfg.frame_hw, geometry_aware=cfg.geometry_aware,
                            pretrained=cfg.pretrained if pretrained is None else pretrained,
                            checkpoint_path=checkpoint)
    return WarpDINOv3SegNet(mode=cfg.mode, warp_hw=warp_hw(cfg.heights[0], cfg.frame_hw), frame_hw=cfg.frame_hw,
                            head=cfg.head, depth=cfg.depth, geometry_aware=cfg.geometry_aware,
                            pretrained=cfg.pretrained if pretrained is None else pretrained,
                            checkpoint_path=checkpoint)


def monitor_height(heights) -> int:
    """Height of the in-training dev monitoring: 512 when the run trains there, else its largest height."""
    return 512 if 512 in heights else max(heights)


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def cmd_train(a) -> None:
    split = load_split(a.split) if a.split else load_split()
    if a.recipe == "sgd-crop":  # PIDNet's published values (arXiv 2206.02066), unless given by hand
        for k, v in dict(lr_backbone=1e-2, lr_head=1e-2, weight_decay=5e-4, epochs=484, batch=12).items():
            if getattr(a, k) == DEFAULTS[k]:
                setattr(a, k, v)
    if a.lr_backbone is None:
        a.lr_backbone = 3e-4 if a.encoder else 1e-4
    extra_sha = hashlib.sha256((Path(a.extra_images) / "index.json").read_bytes()).hexdigest() if a.extra_images else ""
    cfg = TrainConfig(name=a.name, mode=a.mode, head=a.head, depth=a.depth, heights=_ints(a.heights),
                      stem_scale=a.stem_scale, eval_height=monitor_height(_ints(a.heights)),
                      encoder=a.encoder, dec_ch=a.dec_ch, lam_feat=a.lam_feat if a.feat_teacher else 0.0,
                      feat_teacher=a.feat_teacher, encoder_weights=a.encoder_weights, recipe=a.recipe,
                      crop=tuple(_ints(a.crop)), zoom=(0.5, 2.0) if a.recipe == "sgd-crop" else (0.5, 1.5),
                      encoder_sha256=hashlib.sha256(Path(a.encoder_weights).read_bytes()).hexdigest()
                      if a.encoder_weights else "",
                      epochs=a.epochs, batch=a.batch, lr_backbone=a.lr_backbone, lr_head=a.lr_head,
                      layer_decay=a.layer_decay, weight_decay=a.weight_decay, warmup_epochs=a.warmup_epochs,
                      seed=a.seed, pretrained=not a.no_pretrained, eval_every=a.eval_every,
                      extra_per_batch=a.extra_per_batch if a.extra_images else 0, extra_sha256=extra_sha, ema=a.ema,
                      max_steps=a.max_steps, frame_hw=tuple(_ints(a.frame_hw)),
                      geometry_aware=not a.no_geometry, loss=a.loss, lam_smooth=a.lam_smooth, lam_ent=a.lam_ent,
                      alpha_hold_epochs=a.alpha_hold_epochs, alpha_full_epoch=a.alpha_full_epoch,
                      lam_kd=a.lam_kd if a.teacher_cache else 0.0, kd_temp=a.kd_temp,
                      teacher=load_manifest(a.teacher_cache)["weights_sha256"] if a.teacher_cache else "",
                      notes={"variant": a.variant} if a.variant else {})
    if cfg.encoder and (cfg.stem_scale != 1.0 or a.dinov3_weights):
        raise SystemExit("--encoder: no --stem-scale and no --dinov3-weights")
    if a.encoder_weights and not cfg.encoder:
        raise SystemExit("--encoder-weights needs --encoder")
    cache = Path(a.cache_dir) if a.cache_dir else None
    train_set = CityscapesFine(a.cityscapes, split["train"], cache_dir=cache, teacher_dir=a.teacher_cache)
    dev_set = CityscapesFine(a.cityscapes, split["dev"], cache_dir=cache)
    if a.extra_images:
        from warp_seg.extra import MixedSet

        train_set = MixedSet(train_set, a.extra_images, cfg.extra_per_batch, cfg.batch, exclude=split["dev"])
        if cfg.teacher and train_set.teacher_sha256 != cfg.teacher:
            raise SystemExit("the extra images and the teacher cache were labelled by different teachers")
        print(f"[train_warp_seg] {cfg.name}: + {len(train_set.keys)} teacher-labelled images "
              f"({len(train_set.extra_cities)} cities), {cfg.extra_per_batch} in every batch of {cfg.batch}", flush=True)
    print(f"[train_warp_seg] {cfg.name}: {len(train_set)} train frames ({len(split['train'])} cities), "
          f"{len(dev_set)} dev frames ({', '.join(split['dev'])})", flush=True)
    model = _model(cfg, a.dinov3_weights, pretrained=False if cfg.encoder_weights else None)
    if cfg.encoder_weights:
        w = torch.load(cfg.encoder_weights, map_location="cpu", weights_only=False)
        if w["encoder"] != cfg.encoder:
            raise SystemExit(f"{cfg.encoder_weights} holds {w['encoder']}, not {cfg.encoder}")
        model.encoder.load_state_dict(w["state_dict"])
    print(json.dumps(model.describe()), flush=True)
    feat = None
    if cfg.lam_feat > 0:
        from warp_seg.distill import FeatureDistiller

        feat = FeatureDistiller(tuple(model.encoder.feature_info.channels()[1:]), cfg.feat_teacher,
                                pretrained=cfg.pretrained)
    res = run_training(cfg, model, train_set, dev_set, Path(a.run_dir), _device(), workers=a.workers, feat=feat)
    if a.eval_heights and res.get("done"):
        for f in ("weights.pt", "weights_ema.pt") if cfg.ema > 0 else ("weights.pt",):
            cmd_eval(argparse.Namespace(run_dir=a.run_dir, cityscapes=a.cityscapes, split=a.split, cache_dir=a.cache_dir,
                                        heights=a.eval_heights, workers=a.workers, limit=None, out=None, weights=f))


def cmd_eval(a) -> None:
    run = Path(a.run_dir)
    w = torch.load(run / a.weights, map_location="cpu", weights_only=False)
    c = w["config"]
    cfg = TrainConfig(**{k: v for k, v in c.items() if k in TrainConfig.__dataclass_fields__})
    model = _model(cfg, pretrained=False)
    model.load_state_dict(w["state_dict"])
    model.to(_device())
    split = load_split(a.split) if a.split else load_split()
    dev_set = CityscapesFine(a.cityscapes, split["dev"], cache_dir=Path(a.cache_dir) if a.cache_dir else None)
    res = evaluate(model, dev_set, _ints(a.heights), _device(), cfg.frame_hw, cfg.bf16, workers=a.workers,
                   limit=a.limit)
    out = Path(a.out) if a.out else run / a.weights.replace("weights", "dev_eval").replace(".pt", ".json")
    out.write_text(json.dumps({"run": cfg.name, "dev_cities": split["dev"], "frames": len(dev_set),
                               "steps": w.get("steps"), "heights": res}, indent=1))
    print(f"wrote {out}")


def cmd_gate1(a) -> None:
    m = json.loads((Path(a.multi) / "dev_eval.json").read_text())["heights"]
    s = json.loads((Path(a.single) / "dev_eval.json").read_text())["heights"]
    res = gate1(m, s, threshold=a.threshold)
    res["multi_run"], res["single_run"] = str(a.multi), str(a.single)
    text = json.dumps(res, indent=1)
    print(text)
    if a.out:
        Path(a.out).write_text(text)
    print("GATE 1:", "PASS" if res["pass"] else "FAIL")
    if not res["pass"]:
        sys.exit(3)  # non-zero: Slurm jobs chained with --dependency=afterok never start


def cmd_distill_gate(a) -> None:
    res = distill_gate(*(json.loads((Path(r) / "dev_eval.json").read_text())["heights"]
                         for r in (a.u, a.u_distill, a.w, a.w_distill)))
    text = json.dumps(res, indent=1)
    print(text)
    if a.out:
        Path(a.out).write_text(text)
    print("DISTILLATION:", "KEEP" if res["keep"] else "DROP")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--name", required=True)
    t.add_argument("--mode", default="U", choices=["U", "W1", "W2"],
                   help="U uniform; W1 static horizon prior (frontend.horizon_prior defaults); W2 learned warp")
    t.add_argument("--no-geometry", action="store_true", help="W3: uniform RoPE, no log-scale inputs")
    t.add_argument("--loss", default="ce", choices=["ce", "ohem"], help="W4: ohem")
    t.add_argument("--lam-smooth", type=float, default=None, help="default 0.1 (ce) / 1.0 (ohem)")
    t.add_argument("--lam-ent", type=float, default=None, help="default 0.01 (ce) / 0.1 (ohem)")
    t.add_argument("--alpha-hold-epochs", type=float, default=5.0, help="W2: identity warp for these epochs")
    t.add_argument("--alpha-full-epoch", type=float, default=20.0, help="W2: alpha reaches 1 here")
    t.add_argument("--variant", default="", help="label recorded in run.json (W1..W4)")
    t.add_argument("--head", default="fpn4", choices=["fpn4", "fpn2"])
    t.add_argument("--depth", type=int, default=12)
    t.add_argument("--stem-scale", type=float, default=1.0,
                   help="Gate 0b HiResStemNet: detail stem + decoder at this multiple of the ViT height (e.g. 2)")
    t.add_argument("--encoder", default="", help="train ConvSegNet with this encoder (warp_seg.convseg.ENCODERS)")
    t.add_argument("--encoder-weights", default="", help="encoder_eNNN.pt of scripts.pretrain_encoder")
    t.add_argument("--dec-ch", type=int, default=128, help="ConvSegNet decoder width (128 or 96)")
    t.add_argument("--feat-teacher", default="", help="ConvSegNet: also copy this DINOv3's features, "
                                                      "e.g. vit_base_patch16_dinov3.lvd1689m")
    t.add_argument("--lam-feat", type=float, default=0.5, help="used only with --feat-teacher")
    t.add_argument("--heights", default=",".join(map(str, HEIGHTS)), help="one value = single-height run")
    t.add_argument("--recipe", default="adamw", choices=["adamw", "sgd-crop"],
                   help="sgd-crop: PIDNet's published values replace the defaults of epochs, batch, lr and weight decay")
    t.add_argument("--crop", default="1024,1024", help="sgd-crop only")
    t.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    t.add_argument("--batch", type=int, default=DEFAULTS["batch"])
    t.add_argument("--lr-backbone", type=float, default=None,
                   help="default 1e-4 (ViT) / 3e-4 (--encoder, Gate 2 recipe)")
    t.add_argument("--lr-head", type=float, default=DEFAULTS["lr_head"])
    t.add_argument("--layer-decay", type=float, default=0.85)
    t.add_argument("--weight-decay", type=float, default=DEFAULTS["weight_decay"])
    t.add_argument("--warmup-epochs", type=float, default=5.0)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--eval-every", type=int, default=20)
    t.add_argument("--eval-heights", default="", help="after training, write dev_eval.json at these heights")
    t.add_argument("--max-steps", type=int, default=None)
    t.add_argument("--frame-hw", default="1024,2048")
    t.add_argument("--no-pretrained", action="store_true", help="random ViT (smoke tests only)")
    t.add_argument("--dinov3-weights", default=None, help="timm-format DINOv3 ViT-S/16 file (else the HF cache)")
    t.add_argument("--cityscapes", required=True)
    t.add_argument("--cache-dir", default=None, help="decoded-array cache (e.g. on /tmp)")
    t.add_argument("--split", default=None)
    t.add_argument("--teacher-cache", default=None, help="Task 6: distil from this scripts.cache_teacher folder")
    t.add_argument("--extra-images", default="", help="also train on this folder of scripts.pseudo_label")
    t.add_argument("--extra-per-batch", type=int, default=6, help="used only with --extra-images")
    t.add_argument("--ema", type=float, default=0.0, help="also average the weights with this decay (weights_ema.pt)")
    t.add_argument("--lam-kd", type=float, default=1.0, help="used only with --teacher-cache (pre-registered 1.0)")
    t.add_argument("--kd-temp", type=float, default=2.0, help="pre-registered 2.0")
    t.add_argument("--run-dir", required=True)
    t.add_argument("--workers", type=int, default=8)
    t.set_defaults(fn=cmd_train)
    e = sub.add_parser("eval")
    e.add_argument("--run-dir", required=True)
    e.add_argument("--cityscapes", required=True)
    e.add_argument("--cache-dir", default=None)
    e.add_argument("--split", default=None)
    e.add_argument("--heights", default="384,416,448,512,576,768,1024")
    e.add_argument("--workers", type=int, default=4)
    e.add_argument("--weights", default="weights.pt", choices=["weights.pt", "weights_ema.pt"])
    e.add_argument("--limit", type=int, default=None)
    e.add_argument("--out", default=None)
    e.set_defaults(fn=cmd_eval)
    g = sub.add_parser("gate1")
    g.add_argument("--multi", required=True)
    g.add_argument("--single", required=True)
    g.add_argument("--threshold", type=float, default=70.0)
    g.add_argument("--out", default=None)
    g.set_defaults(fn=cmd_gate1)
    d = sub.add_parser("distill-gate", help="Task 6: keep distillation only if U and W* both gain >= 0.5 at 384")
    for r in ("--u", "--u-distill", "--w", "--w-distill"):
        d.add_argument(r, required=True, help="run dir with dev_eval.json")
    d.add_argument("--out", default=None)
    d.set_defaults(fn=cmd_distill_gate)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
