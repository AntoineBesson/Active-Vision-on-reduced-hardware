"""Label the extra Cityscapes images with the Mask2Former Swin-L teacher (hard labels, one PNG per image).

    python -m scripts.pseudo_label run --data ~/avrh_data/trainextra --teacher ~/avrh_data/weights/teacher \
        --train-zip ~/avrh_data/cityscapes_train.zip --shard 0/3
    python -m scripts.pseudo_label finalize --data ~/avrh_data/trainextra --teacher ~/avrh_data/weights/teacher

``DATA/labels/<city>/<key>.png`` holds train ids at full size; 255 (ignored in training) where the teacher's best class
has less than ``--min-conf`` of the score, and on our own car's bonnet, which the real labels also ignore (the mask is
measured on real train labels). ``run`` skips finished images. ``finalize`` refuses a missing label and writes
``DATA/index.json`` with the pixel count of every class per image, for the class-balanced sampling.
Inference only; reads real ``train`` labels of our 15 train cities only, for the bonnet mask (never dev, never ``val``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from scripts.cache_teacher import MEAN, STD, load_teacher, semantic_scores  # noqa: E402
from warp_seg.data import IGNORE, _read_png, load_split  # noqa: E402
from warp_seg.extra import FORMAT  # noqa: E402

VOID_IDS = (1, 2, 3)  # labelIds: ego vehicle, rectification border, out of roi


def bonnet_mask(train_zip: Path, cities, samples: int = 200) -> np.ndarray:
    """True where most of ``samples`` real train labels of ``cities`` (our 15 train cities, never dev) are our own
    car or the frame's border."""
    keep = {f"gtFine/train/{c}/" for c in cities}
    with zipfile.ZipFile(train_zip) as z:
        names = sorted(n for n in z.namelist() if n.endswith("_gtFine_labelIds.png")
                       and any(k in n for k in keep))
        if not names:
            raise SystemExit(f"no train label in {train_zip}")
        names = names[:: max(1, len(names) // samples)][:samples]
        votes = 0
        for n in names:
            lab = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_UNCHANGED)
            votes = votes + np.isin(lab, VOID_IDS).astype(np.int32)
    return votes * 2 > len(names)


def images(data: Path) -> list:
    f = data / "images.json"
    if not f.exists() or not json.loads(f.read_text())["complete"]:
        raise SystemExit(f"{data}: the download is not finished")
    return sorted((data / "images").glob("*/*.jpg"))


def label_file(data: Path, img: Path) -> Path:
    return data / "labels" / img.parent.name / f"{img.stem}.png"


@torch.inference_mode()
def pseudo_label(scores: torch.Tensor, hw, void: torch.Tensor, min_conf: float) -> torch.Tensor:
    """(1, 19, h, w) teacher scores -> (H, W) uint8 train ids.

    ``semantic_scores`` leaves out Mask2Former's "no object" class, so where the queries see none of the 19 classes
    (bridges, trailers, other void) all 19 scores are small and their ratios mean nothing. A confident pixel scores
    about 1 in all; the missing part, ``1 - sum``, counts as a 20th, "none" share: the best class needs ``min_conf``
    of ``max(sum, 1)``."""
    s = F.interpolate(scores.float().clamp(min=0), size=hw, mode="bilinear", align_corners=False)[0]
    top, cls = s.max(0)
    sure = top >= min_conf * s.sum(0).clamp(min=1.0)
    return torch.where(sure & ~void, cls, torch.full_like(cls, IGNORE)).to(torch.uint8)


def cmd_run(a, model=None) -> None:
    data = Path(a.data)
    i, n = (int(v) for v in a.shard.split("/"))
    todo = [p for p in images(data)[i::n] if not label_file(data, p).exists()]
    todo = todo[: a.limit] if a.limit else todo
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model if model is not None else load_teacher(Path(a.teacher), device)
    mean, std = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in (MEAN, STD))
    _record_settings(data, a.min_conf)
    split = getattr(a, "split", None)
    void_np = bonnet_mask(Path(a.train_zip), (load_split(split) if split else load_split())["train"])
    void = torch.from_numpy(void_np).to(device)
    print(f"[pseudo {a.shard}] {len(todo)} images, bonnet mask {100 * void_np.mean():.1f}% of the frame", flush=True)
    t0, ignored = time.time(), 0.0
    with ThreadPoolExecutor(max(1, a.workers)) as pool, torch.inference_mode():
        ahead, queue = max(1, a.workers) * 2, []
        it = iter(todo)
        for j in range(len(todo)):
            while len(queue) < ahead and (p := next(it, None)) is not None:
                queue.append((p, pool.submit(_read_png, p, True)))
            p, img = queue.pop(0)
            x = torch.from_numpy(np.ascontiguousarray(img.result().transpose(2, 0, 1)))[None].to(device).float() / 255
            if tuple(x.shape[-2:]) != tuple(void.shape):
                raise SystemExit(f"{p}: {tuple(x.shape[-2:])}, the real labels are {tuple(void.shape)}")
            o = model(pixel_values=(x - mean) / std)
            s = semantic_scores(o.class_queries_logits.float(), o.masks_queries_logits.float())
            lab = pseudo_label(s, x.shape[-2:], void, a.min_conf).cpu().numpy()
            ignored += float(((lab == IGNORE) & ~void_np).mean())
            dst = label_file(data, p)
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(f".{os.getpid()}.tmp")
            ok, buf = cv2.imencode(".png", lab)
            if not ok:
                raise SystemExit(f"{p}: the label could not be encoded")
            tmp.write_bytes(buf.tobytes())
            tmp.replace(dst)
            if j % 100 == 0:
                print(f"[pseudo {a.shard}] {j + 1}/{len(todo)} {(time.time() - t0) / (j + 1):.2f} s/img, unsure "
                      f"{100 * ignored / (j + 1):.2f}% of pixels", flush=True)
    print(f"[pseudo {a.shard}] LABELS_OK", flush=True)


def _record_settings(data: Path, min_conf: float) -> None:
    """``DATA/labels/settings.json``: the labelling settings, the same for every shard and every resumed run."""
    f = data / "labels" / "settings.json"
    want = {"min_conf": float(min_conf)}
    if f.exists():
        have = json.loads(f.read_text())
        if have != want:
            raise SystemExit(f"{f}: labels were made with {have}, this run asks for {want}")
        return
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(want))
    tmp.replace(f)


def _counts(path: Path) -> list:
    lab = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if lab is None or lab.ndim != 2:
        raise SystemExit(f"{path} is unreadable")
    return np.bincount(lab.ravel(), minlength=256)[[*range(19), IGNORE]].tolist()


def cmd_finalize(a) -> None:
    data = Path(a.data)
    imgs = images(data)
    missing = [p.stem for p in imgs if not label_file(data, p).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(imgs)} images have no label, first {missing[:3]}")
    with ThreadPoolExecutor(max(1, a.workers)) as pool:
        counts = list(pool.map(_counts, [label_file(data, p) for p in imgs]))
    h = hashlib.sha256()
    with open(Path(a.teacher) / "model.safetensors", "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    settings = json.loads((data / "labels" / "settings.json").read_text())  # what `run` used, not a default
    index = {"format": FORMAT, "images": len(imgs), "weights_sha256": h.hexdigest(), "min_conf": settings["min_conf"],
             "keys": [f"{p.parent.name}/{p.stem}" for p in imgs], "counts": counts}
    tmp = data / "index.json.tmp"
    tmp.write_text(json.dumps(index))
    tmp.replace(data / "index.json")
    c = np.asarray(counts, dtype=np.float64)
    print(json.dumps({"images": len(imgs), "ignored_%": round(100 * c[:, 19].sum() / c.sum(), 2),
                      "class_%": (100 * c[:, :19].sum(0) / c[:, :19].sum()).round(3).tolist(),
                      "images_with_class": (c[:, :19] >= 2000).sum(0).tolist()}))
    print("FINALIZE_OK")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("run", cmd_run), ("finalize", cmd_finalize)):
        s = sub.add_parser(name)
        s.add_argument("--data", required=True)
        s.add_argument("--teacher", required=True)
        s.add_argument("--workers", type=int, default=4)
        if name == "run":
            s.add_argument("--min-conf", type=float, default=0.5)
            s.add_argument("--split", default=None, help="the train/dev split (default: the repository's)")
            s.add_argument("--train-zip", required=True)
            s.add_argument("--shard", default="0/1")
            s.add_argument("--limit", type=int, default=0)
        s.set_defaults(fn=fn)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
