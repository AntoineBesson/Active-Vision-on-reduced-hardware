"""Label the extra Cityscapes images with the Mask2Former Swin-L teacher (hard labels, one PNG per image).

    python -m scripts.pseudo_label run --data ~/avrh_data/trainextra --teacher ~/avrh_data/weights/teacher \
        --train-zip ~/avrh_data/cityscapes_train.zip --shard 0/3
    python -m scripts.pseudo_label finalize --data ~/avrh_data/trainextra --teacher ~/avrh_data/weights/teacher

``DATA/labels/<city>/<key>.png`` holds train ids at full size; 255 (ignored in training) where the teacher's best class
scores less than ``--min-conf`` (an absolute score, so places where the teacher finds no object at all are ignored too, not
only ties between classes), and on our own car's bonnet, which the real labels also ignore (the mask is
measured on real train labels). ``run`` skips finished images. ``finalize`` refuses a missing label and writes
``DATA/index.json`` with the pixel count of every class per image, for the class-balanced sampling.
``check`` measures these labels on real frames, for information. Both read real labels of the 15 training cities only,
never of the dev cities or ``val``. Inference only.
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
from warp_seg.data import IGNORE, _read_png, load_split, to_train_ids  # noqa: E402
from warp_seg.extra import FORMAT  # noqa: E402

VOID_IDS = (1, 2, 3)  # labelIds: ego vehicle, rectification border, out of roi


def train_labels(z: zipfile.ZipFile, samples: int) -> list:
    """Evenly spread label files of the training cities (never the dev cities)."""
    cities = set(load_split()["train"])
    names = sorted(n for n in z.namelist() if n.endswith("_gtFine_labelIds.png") and "gtFine/train/" in n
                   and n.split("/")[-2] in cities)
    if not names:
        raise SystemExit(f"no label of the training cities in {z.filename}")
    return names[:: max(1, len(names) // samples)][:samples]


def bonnet_mask(train_zip: Path, samples: int = 200) -> np.ndarray:
    """True where most of ``samples`` real train labels are our own car or the frame's border."""
    with zipfile.ZipFile(train_zip) as z:
        names = train_labels(z, samples)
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
    """(1, 19, h, w) teacher scores -> (H, W) uint8 train ids."""
    s = F.interpolate(scores.float().clamp(min=0), size=hw, mode="bilinear", align_corners=False)[0]
    top, cls = s.max(0)
    sure = top >= min_conf * s.sum(0).clamp(min=1)  # clamp: a tiny score is not sure, however pure
    return torch.where(sure & ~void, cls, torch.full_like(cls, IGNORE)).to(torch.uint8)


def _scores(model, img: np.ndarray, device: str) -> torch.Tensor:
    x = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))[None].to(device).float() / 255
    mean, std = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in (MEAN, STD))
    o = model(pixel_values=(x - mean) / std)
    return semantic_scores(o.class_queries_logits.float(), o.masks_queries_logits.float())


def cmd_check(a, model=None) -> dict:
    """The same labels on real training-city frames, against their real labels. The teacher was trained on these frames,
    so the agreement flatters it; the shares of ignored pixels are what to look at."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model if model is not None else load_teacher(Path(a.teacher), device)
    void_np = bonnet_mask(Path(a.train_zip))
    void = torch.from_numpy(void_np).to(device)
    n = dict.fromkeys(("known", "known_kept", "right", "void", "void_ignored"), 0)
    with zipfile.ZipFile(a.train_zip) as z, torch.inference_mode():
        for name in train_labels(z, a.samples):
            real = to_train_ids(cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_UNCHANGED))
            png = name.replace("gtFine/", "leftImg8bit/", 1).replace("_gtFine_labelIds.png", "_leftImg8bit.png")
            img = cv2.imdecode(np.frombuffer(z.read(png), np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
            lab = pseudo_label(_scores(model, img, device), img.shape[:2], void, a.min_conf).cpu().numpy()
            known, empty, kept = real != IGNORE, (real == IGNORE) & ~void_np, lab != IGNORE
            for k, m in (("known", known), ("known_kept", known & kept), ("right", known & kept & (lab == real)),
                         ("void", empty), ("void_ignored", empty & ~kept)):
                n[k] += int(m.sum())
    res = {"kept_of_labelled_%": round(100 * n["known_kept"] / max(1, n["known"]), 2),
           "right_of_kept_%": round(100 * n["right"] / max(1, n["known_kept"]), 2),
           "ignored_of_unlabelled_%": round(100 * n["void_ignored"] / max(1, n["void"]), 2),
           "unlabelled_outside_bonnet_%": round(100 * n["void"] / max(1, n["void"] + n["known"]), 2)}
    print(f"[pseudo] CHECK on real frames, min_conf {a.min_conf}: {json.dumps(res)}", flush=True)
    return res


def settings(data: Path, min_conf: float = None) -> dict:
    """How the labels in ``data`` were made: written by the first ``run``; a later one must agree."""
    f = data / "label_settings.json"
    if min_conf is not None and not f.exists():
        tmp = f.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"min_conf": min_conf}))
        tmp.replace(f)
    s = json.loads(f.read_text())
    if min_conf is not None and s["min_conf"] != min_conf:
        raise SystemExit(f"{data} holds labels made with min_conf {s['min_conf']}, not {min_conf}")
    return s


def cmd_run(a, model=None) -> None:
    data = Path(a.data)
    settings(data, a.min_conf)
    i, n = (int(v) for v in a.shard.split("/"))
    todo = [p for p in images(data)[i::n] if not label_file(data, p).exists()]
    todo = todo[: a.limit] if a.limit else todo
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model if model is not None else load_teacher(Path(a.teacher), device)
    void_np = bonnet_mask(Path(a.train_zip))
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
            img = img.result()
            if img.shape[:2] != void_np.shape:
                raise SystemExit(f"{p}: {img.shape[:2]}, the real labels are {void_np.shape}")
            lab = pseudo_label(_scores(model, img, device), img.shape[:2], void, a.min_conf).cpu().numpy()
            ignored += float(((lab == IGNORE) & ~void_np).mean())
            dst = label_file(data, p)
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(f".{os.getpid()}.tmp")
            ok, png = cv2.imencode(".png", lab)
            if not ok:
                raise SystemExit(f"{p}: its label cannot be encoded")
            tmp.write_bytes(png.tobytes())
            tmp.replace(dst)
            if j % 100 == 0:
                print(f"[pseudo {a.shard}] {j + 1}/{len(todo)} {(time.time() - t0) / (j + 1):.2f} s/img, unsure "
                      f"{100 * ignored / (j + 1):.2f}% of pixels", flush=True)
    print(f"[pseudo {a.shard}] LABELS_OK", flush=True)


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
    index = {"format": FORMAT, "images": len(imgs), "weights_sha256": h.hexdigest(), **settings(data),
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
    for name, fn in (("run", cmd_run), ("check", cmd_check), ("finalize", cmd_finalize)):
        s = sub.add_parser(name)
        s.add_argument("--teacher", required=True)
        if name != "check":
            s.add_argument("--data", required=True)
            s.add_argument("--workers", type=int, default=4)
        if name != "finalize":
            s.add_argument("--min-conf", type=float, default=0.5)
            s.add_argument("--train-zip", required=True)
        if name == "check":
            s.add_argument("--samples", type=int, default=100)
        if name == "run":
            s.add_argument("--shard", default="0/1")
            s.add_argument("--limit", type=int, default=0)
        s.set_defaults(fn=fn)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
