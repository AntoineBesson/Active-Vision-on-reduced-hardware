#!/usr/bin/env python3
"""Envelope baselines on official Cityscapes val (plan section 8, criterion 2; task 0).

Each model listed in a models file is run on the 500 official val images at input scales
0.25-1.0 (antialiased bilinear downscale of the 1024x2048 frame, logits upsampled back), FP32.
The script saves, per model and scale, the dataset confusion matrix and the per-image confusion
matrices (for the image bootstrap CIs of task 8), and one summary JSON.

Reading val for *baselines* is allowed: it reads nothing of our model (the single val read of our
models stays task 7).

    # what a checkpoint holds (keys, mmengine meta config, parsed model spec):
    python -m scripts.baseline_val_curves inspect ~/avrh_data/weights/ddrnet23-slim-mmseg.pth

    # accuracy curves (P100 FP32 is fine: it matched 3090 scores to 0.01 mIoU):
    python -m scripts.baseline_val_curves run --models configs/envelope_baselines.json \\
        --cityscapes /tmp/cityscapes --out ~/avrh_results/warp_seg/baselines --only ddrnet23_slim

Models file (JSON): ``{"models": [{"name": ..., "kind": ..., ...}, ...]}`` with kinds

* ``mmseg``: ``root`` (the ``mmseg`` package folder of the model's own repository clone),
  ``checkpoint``, optional ``spec`` (``model = dict(...)`` as JSON; default: read from the
  checkpoint's ``meta['cfg']``). Runs the repository's own code against stand-ins for
  mmcv/mmengine (``models.mmseg_compat``); needs no mmcv install.
* ``pidnet_s`` / ``pidnet_m`` / ``pidnet_l`` / ``bisenetv2``: our ports (``models.registry``),
  ``weights`` (+ ``mean``/``std`` for BiSeNetV2 as in its baseline config).
* ``segformer_b0`` .. ``segformer_b5``: ``weights`` = a Hugging Face hub id
  (``nvidia/segformer-b0-finetuned-cityscapes-1024-1024``) or a local directory; needs ``transformers``.
* ``eomt``: ``checkpoint`` (LightlyTrain DINOv3 EoMT Cityscapes model); needs ``lightly-train``.
* ``yolo_sem``: ``checkpoint`` (``yolo26{n,s,m}-sem.pt``); needs ``ultralytics``.
* ``efficientvit``: ``repo`` (clone of mit-han-lab/efficientvit), ``model``
  (``efficientvit-seg-b0-cityscapes`` ...), ``checkpoint``.
* ``dfine``: ``size`` (n/s/m/...), ``checkpoint`` (``dfine_sem_<size>_cityscapes.pt``); needs
  ``pip install dfine-seg``. Built per input size (its encoder fixes the size).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.common import ensure_src_on_path  # noqa: E402

ensure_src_on_path()

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

SCALES = (0.25, 0.375, 0.5, 0.75, 1.0)
FRAME_HW = (1024, 2048)
CITYSCAPES_TRAIN_NAMES = ("road", "sidewalk", "building", "wall", "fence", "pole", "traffic light", "traffic sign",
                          "vegetation", "terrain", "sky", "person", "rider", "car", "truck", "bus", "train",
                          "motorcycle", "bicycle")


def input_size(scale: float, frame_hw=FRAME_HW):
    return max(1, int(round(frame_hw[0] * scale))), max(1, int(round(frame_hw[1] * scale)))


def downscale(frame: torch.Tensor, scale: float) -> torch.Tensor:
    """The harness's resize rule (``eval.harness.FullFrameMethod``): bilinear, antialiased when shrinking."""
    size = input_size(scale, tuple(frame.shape[-2:]))
    if size == tuple(frame.shape[-2:]):
        return frame
    return F.interpolate(frame, size=size, mode="bilinear", align_corners=False, antialias=True)


# --------------------------------------------------------------------------------------------
# model builders: each returns fn(frame (1,3,H,W) in [0,1]) -> (H, W) int64 prediction, + info
# --------------------------------------------------------------------------------------------

def _backbone_predictor(model: torch.nn.Module, scale: float) -> Callable[[torch.Tensor], torch.Tensor]:
    from models.utils import upsample_logits

    def fn(frame: torch.Tensor) -> torch.Tensor:
        x = downscale(frame, scale)
        logits = model(x).float()
        logits = upsample_logits(logits, tuple(frame.shape[-2:]), model.output_stride, model.align_corners,
                                 input_size=tuple(x.shape[-2:]))
        return logits.argmax(1)[0]

    return fn


def build_mmseg(entry: Mapping[str, Any], device: str):
    from models.mmseg_compat import MMSegBackbone

    model = MMSegBackbone.from_checkpoint(Path(entry["root"]).expanduser(), Path(entry["checkpoint"]).expanduser(),
                                          spec=entry.get("spec"), strict=bool(entry.get("strict", True)))
    if model.num_classes != 19:
        raise ValueError(f"{entry['name']}: {model.num_classes} classes, expected the 19 Cityscapes train ids")
    model = model.to(device).eval()
    return (lambda scale: _backbone_predictor(model, scale)), model.describe()


def build_ours(entry: Mapping[str, Any], device: str):
    from models.registry import build_backbone, describe_backbone

    w = str(entry["weights"])
    weights = str(Path(w).expanduser()) if (w.startswith(("/", "~", ".")) or Path(w).exists()) else w  # or a hub id
    spec = {"type": entry["kind"], "num_classes": 19, "weights": weights, "strict": True}
    for k in ("mean", "std", "sha256"):
        if k in entry:
            spec[k] = entry[k]
    model = build_backbone(spec).to(device).eval()
    return (lambda scale: _backbone_predictor(model, scale)), describe_backbone(model)


def build_dfine(entry: Mapping[str, Any], device: str):
    from dfine_seg.model.dfine import build_model
    from dfine_seg.model.utils import unwrap_checkpoint

    from models.mmseg_compat import load_checkpoint_restricted

    ckpt = load_checkpoint_restricted(Path(entry["checkpoint"]).expanduser())
    state, meta = unwrap_checkpoint(ckpt)
    names = meta.get("label_to_name") if isinstance(meta, Mapping) else None
    perm: Optional[List[int]] = None
    if names:
        order = [str(names[k] if not isinstance(names, list) else k).lower().replace("-", " ") for k in
                 (sorted(names, key=int) if isinstance(names, Mapping) else names)]
        if order != list(CITYSCAPES_TRAIN_NAMES):
            idx = {n: i for i, n in enumerate(order)}
            missing = [n for n in CITYSCAPES_TRAIN_NAMES if n not in idx]
            if missing:
                raise ValueError(f"{entry['name']}: classes {missing} not in the checkpoint's label_to_name {order}")
            perm = [idx[n] for n in CITYSCAPES_TRAIN_NAMES]

    def make(scale: float):
        in_hw = input_size(scale)
        net = build_model(entry["size"], 19, False, "cpu", img_size=list(in_hw), task="sem_seg").eval()
        missing, _unexpected = net.load_state_dict(state, strict=False)
        if missing:
            raise RuntimeError(f"{entry['name']}: missing keys {list(missing)[:8]}")
        net = net.to(device)
        for m in net.modules():  # precomputed position embeddings are plain attributes (see gate0 script)
            for k in [k for k, v in vars(m).items() if k.startswith("pos_embed") and torch.is_tensor(v)]:
                setattr(m, k, getattr(m, k).to(device))

        def fn(frame: torch.Tensor) -> torch.Tensor:
            logits = net(downscale(frame, scale))["sem_seg_logits"].float()
            if perm is not None:
                logits = logits[:, perm]
            logits = F.interpolate(logits, size=tuple(frame.shape[-2:]), mode="bilinear", align_corners=False)
            return logits.argmax(1)[0]

        return fn

    return make, {"type": f"dfine_seg_{entry['size']}", "class_permutation": perm}


CITYSCAPES_RAW_IDS = (7, 8, 11, 12, 13, 17, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 31, 32, 33)  # of train ids 0-18


def eomt_class_order(known: Sequence[int], names: Mapping[int, str]) -> List[int]:
    """Internal index of each Cityscapes train id, for a model labelled with train ids or raw label ids."""
    ids = next((t for t in (tuple(range(19)), CITYSCAPES_RAW_IDS) if sorted(known) == sorted(t)), None)
    if ids is None or (names and [str(names[i]).lower() for i in ids] != list(CITYSCAPES_TRAIN_NAMES)):
        raise ValueError(f"model classes {names or known} are not the 19 Cityscapes classes")
    return [list(known).index(i) for i in ids]


def build_eomt(entry: Mapping[str, Any], device: str):
    """LightlyTrain's DINOv3 EoMT. Native inference resizes the short side to its 1024 crop and
    averages square windows; at scale s the same is done on the s-downscaled frame (square windows
    of side s * 1024), so every scale is the model's own tiling at a smaller resolution."""
    import lightly_train

    model = lightly_train.load_model(str(Path(entry["checkpoint"]).expanduser()), device=device).eval()
    ids = model.internal_class_to_class.detach().cpu().tolist()
    names = getattr(model, "classes", {})
    known = ids[: len(names)] if names else ids
    order = eomt_class_order(known, names)  # internal index of each train id
    mean, std = model.image_normalize["mean"], model.image_normalize["std"]
    patch = int(model.backbone.patch_size)

    def make(scale: float):
        def fn(frame: torch.Tensor) -> torch.Tensor:
            from models.utils import normalize

            x = downscale(frame, scale)
            if x.shape[-2] % patch or x.shape[-1] % patch:
                raise ValueError(f"{entry['name']}: input {tuple(x.shape[-2:])} not a multiple of {patch}")
            p = next(model.parameters())
            logits = model._forward_logits(normalize(x.to(p.dtype), mean, std))[:, order].float()
            logits = F.interpolate(logits, size=tuple(frame.shape[-2:]), mode="bilinear", align_corners=False)
            return logits.argmax(1)[0]

        return fn

    return make, {"type": "eomt_dinov3", "classes": names, "patch": patch}


def _logits_predictor(net: torch.nn.Module, scale: float, mean=None, std=None, divisor: int = 32,
                      take_first: bool = False) -> Callable[[torch.Tensor], torch.Tensor]:
    """For nets that return logits at an unknown stride: pad the downscaled frame to ``divisor``,
    bring the logits to the padded size, crop the padding, then upsample to the frame."""
    from models.utils import normalize, pad_to_multiple

    def fn(frame: torch.Tensor) -> torch.Tensor:
        x = downscale(frame, scale)
        h, w = x.shape[-2:]
        if mean is not None:
            x = normalize(x, mean, std)
        xp = pad_to_multiple(x, divisor)
        out = net(xp)
        if isinstance(out, (list, tuple)) and take_first:
            out = out[0]
        logits = F.interpolate(out.float(), size=tuple(xp.shape[-2:]), mode="bilinear", align_corners=False)
        logits = F.interpolate(logits[..., :h, :w], size=tuple(frame.shape[-2:]), mode="bilinear",
                               align_corners=False)
        return logits.argmax(1)[0]

    return fn


def build_yolo_sem(entry: Mapping[str, Any], device: str):
    """Ultralytics YOLO26-sem (trained on Cityscapes train, its ``cityscapes.yaml``). Inputs are RGB
    in [0, 1] without normalisation; the head returns logits at 1/8 in eval mode."""
    from ultralytics import YOLO

    net = YOLO(str(Path(entry["checkpoint"]).expanduser())).model.float().to(device).eval()
    names = getattr(net, "names", {})
    order = [str(names[i]).lower() for i in range(len(names))] if names else []
    if order and order != list(CITYSCAPES_TRAIN_NAMES):
        raise ValueError(f"{entry['name']}: class order {order} is not the Cityscapes train-id order")
    return (lambda scale: _logits_predictor(net, scale, take_first=True)), {"type": "yolo_sem", "names": order}


def build_efficientvit(entry: Mapping[str, Any], device: str):
    """MIT EfficientViT-Seg (Apache-2.0), from a local clone of github.com/mit-han-lab/efficientvit
    (``repo``); ImageNet mean/std as in its own Cityscapes evaluation."""
    repo = str(Path(entry["repo"]).expanduser())
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from efficientvit.seg_model_zoo import create_efficientvit_seg_model

    net = create_efficientvit_seg_model(entry["model"], pretrained=True,
                                        weight_url=str(Path(entry["checkpoint"]).expanduser())).to(device).eval()
    from models.utils import IMAGENET_MEAN, IMAGENET_STD

    return (lambda scale: _logits_predictor(net, scale, IMAGENET_MEAN, IMAGENET_STD)), {
        "type": f"efficientvit:{entry['model']}"}


BUILDERS = {"mmseg": build_mmseg, "yolo_sem": build_yolo_sem, "efficientvit": build_efficientvit, "dfine": build_dfine, "eomt": build_eomt, "pidnet_s": build_ours,
            "pidnet_m": build_ours, "pidnet_l": build_ours, "bisenetv2": build_ours,
            **{f"segformer_b{i}": build_ours for i in range(6)}}


# --------------------------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------------------------

def cmd_inspect(a: argparse.Namespace) -> None:
    from models.mmseg_compat import load_checkpoint_restricted, parse_config_text

    ckpt = load_checkpoint_restricted(Path(a.checkpoint).expanduser())
    top = sorted(ckpt) if isinstance(ckpt, dict) else type(ckpt).__name__
    print("top-level:", top)
    state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else {}
    tensors = {k: tuple(v.shape) for k, v in state.items() if torch.is_tensor(v)}
    prefixes = sorted({k.split(".")[0] for k in tensors})
    print(f"{len(tensors)} tensors, prefixes {prefixes}")
    for k in list(tensors)[: a.keys]:
        print(f"  {k} {tensors[k]}")
    meta = ckpt.get("meta") if isinstance(ckpt, dict) else None
    text = meta.get("cfg") if isinstance(meta, dict) else None
    if isinstance(text, str):
        cfg = parse_config_text(text)
        if a.spec_out and a.name:
            out = Path(a.spec_out)
            specs = json.loads(out.read_text()) if out.exists() else {}
            specs[a.name] = cfg.get("model")
            out.write_text(json.dumps(specs, indent=1, sort_keys=True, default=str) + "\n")
            print(f"spec of {a.name} written to {out}")
        print("model spec from meta['cfg']:")
        print(json.dumps(cfg.get("model"), indent=1, default=str))
        tr = cfg.get("train_dataloader", {})
        print("train data:", json.dumps(tr.get("dataset", tr), default=str)[:400])
    else:
        print("no meta['cfg'] config text: pass `spec` in the models file")


def _evaluate(predict_for_scale, dataset, scales: Sequence[float], device: str, limit: Optional[int],
              log: Callable[[str], None]) -> Dict[float, Dict[str, Any]]:
    from eval.metrics import ConfusionMatrix

    out: Dict[float, Dict[str, Any]] = {}
    n = len(dataset) if limit is None else min(limit, len(dataset))
    for s in scales:
        fn = predict_for_scale(s)
        total = ConfusionMatrix(19)
        per_image = np.zeros((n, 19, 19), dtype=np.int64)
        t0 = time.time()
        with torch.no_grad():
            for i in range(n):
                img, lab = dataset[i]
                frame = img.to(device).float().div_(255.0).unsqueeze(0)
                pred = fn(frame).cpu().numpy()
                cm = ConfusionMatrix(19)
                cm.update(pred, lab.numpy())
                per_image[i] = cm.matrix
                total.merge(cm)
        res = total.compute()
        out[s] = {"miou": 100.0 * float(res["miou"]), "pixel_accuracy": 100.0 * float(res["pixel_accuracy"]),
                  "per_class_iou": [None if not np.isfinite(v) else float(v) for v in total.iou()],
                  "images": n, "seconds": round(time.time() - t0, 1), "matrix": total.matrix,
                  "per_image": per_image, "input_hw": list(input_size(s))}
        log(f"  scale {s:g} {out[s]['input_hw']}: mIoU {out[s]['miou']:.2f} ({out[s]['seconds']} s)")
    return out


def cmd_run(a: argparse.Namespace) -> None:
    from warp_seg.data import CityscapesFine

    entries = json.loads(Path(a.models).read_text())["models"]
    if a.only:
        wanted = set(a.only.split(","))
        entries = [e for e in entries if e["name"] in wanted]
        if not entries:
            raise SystemExit(f"no model named {sorted(wanted)} in {a.models}")
    device = a.device if a.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    dataset = CityscapesFine(a.cityscapes, None, split="val", cache_dir=a.cache_dir)
    if len(dataset) != 500 and a.limit is None:
        raise SystemExit(f"official val has 500 images, found {len(dataset)} under {a.cityscapes}")
    scales = [float(s) for s in a.scales.split(",")]
    out_dir = Path(a.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "baselines_cityscapes_val.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {"models": {}}
    for e in entries:
        print(f"{e['name']} ({e['kind']})", flush=True)
        predict_for_scale, info = BUILDERS[e["kind"]](e, device)
        res = _evaluate(predict_for_scale, dataset, scales, device, a.limit, lambda m: print(m, flush=True))
        np.savez_compressed(out_dir / f"{e['name']}_confusions.npz",
                            **{f"s{s:g}_total": r["matrix"] for s, r in res.items()},
                            **{f"s{s:g}_per_image": r["per_image"] for s, r in res.items()})
        summary["models"][e["name"]] = {
            "entry": {k: v for k, v in e.items() if k != "spec"}, "model": info, "precision": "fp32",
            "device": torch.cuda.get_device_name(0) if device.startswith("cuda") else device,
            "scales": {f"{s:g}": {k: v for k, v in r.items() if k not in ("matrix", "per_image")}
                       for s, r in res.items()},
            "limit": a.limit}
        tmp = summary_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(summary, indent=1, default=str))
        tmp.replace(summary_path)
    print(f"wrote {summary_path}")


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("inspect", help="print a checkpoint's keys and its mmengine model spec")
    i.add_argument("checkpoint")
    i.add_argument("--keys", type=int, default=12)
    i.add_argument("--name", default=None, help="model name, for --spec-out")
    i.add_argument("--spec-out", default=None,
                   help="add the parsed model spec to this JSON (configs/envelope_specs.json, used for T4 timing)")
    r = sub.add_parser("run", help="accuracy curves on official val")
    r.add_argument("--models", required=True)
    r.add_argument("--cityscapes", required=True, help="folder with leftImg8bit/val and gtFine/val")
    r.add_argument("--out", required=True)
    r.add_argument("--only", default=None, help="comma-separated model names")
    r.add_argument("--scales", default=",".join(f"{s:g}" for s in SCALES))
    r.add_argument("--device", default="auto")
    r.add_argument("--cache-dir", default=None)
    r.add_argument("--limit", type=int, default=None, help="first N images only (smoke tests)")
    a = p.parse_args(argv)
    {"inspect": cmd_inspect, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
