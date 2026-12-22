"""Run the Mask2Former Swin-L teacher once over Cityscapes fine ``train`` and cache its top 4 (plan Task 6).

    python -m scripts.cache_teacher run --cityscapes CS --teacher ~/avrh_data/weights/teacher --out CACHE --shard 0/3
    python -m scripts.cache_teacher finalize --cityscapes CS --teacher ~/avrh_data/weights/teacher --out CACHE

``run`` skips images already cached. ``finalize`` checks that every train image is there and writes
``manifest.json``, without which training refuses the cache. Inference only, FP32, whole 1024x2048 frame.
Reads ``train`` only, never ``val``. Needs ``transformers``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from warp_seg.data import IGNORE, CityscapesFine  # noqa: E402
from warp_seg.distill import FORMAT, STRIDE, TOPK, encode_topk  # noqa: E402
from warp_seg.train import CITYSCAPES_CLASSES  # noqa: E402

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def semantic_scores(class_logits: torch.Tensor, mask_logits: torch.Tensor) -> torch.Tensor:
    """Mask2Former's semantic inference: (B, Q, C + 1), (B, Q, h, w) -> (B, C, h, w)."""
    return torch.einsum("bqc,bqhw->bchw", class_logits.softmax(-1)[..., :-1], mask_logits.sigmoid())


def load_teacher(path: Path, device: str):
    from transformers import Mask2FormerForUniversalSegmentation

    m = Mask2FormerForUniversalSegmentation.from_pretrained(str(path), local_files_only=True, use_safetensors=True)
    names = tuple(m.config.id2label[i] for i in range(len(m.config.id2label)))
    if names != CITYSCAPES_CLASSES:
        raise SystemExit(f"teacher classes are not the 19 train ids in order: {names}")
    return m.to(device).eval()


def _write(path: Path, idx: np.ndarray, logp: np.ndarray) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        np.savez(f, idx=idx, logp=logp)
    tmp.replace(path)


def cmd_run(a, model=None) -> None:
    from eval.metrics import ConfusionMatrix

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    i, n = (int(v) for v in a.shard.split("/"))
    ds = CityscapesFine(a.cityscapes)
    todo = [k for k in range(i, len(ds), n) if not (out / f"{ds.key(k)}.npz").exists()]
    todo = todo[: a.limit] if a.limit else todo
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model if model is not None else load_teacher(Path(a.teacher), device)
    mean, std = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in (MEAN, STD))
    cm = ConfusionMatrix(len(CITYSCAPES_CLASSES), IGNORE, CITYSCAPES_CLASSES)
    t0 = time.time()
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, todo), batch_size=1, num_workers=a.workers)
    with torch.inference_mode():
        for j, (img, lab) in enumerate(loader):
            x = (img.to(device).float() / 255 - mean) / std
            o = model(pixel_values=x)
            s = semantic_scores(o.class_queries_logits.float(), o.masks_queries_logits.float())
            want = (img.shape[-2] // STRIDE, img.shape[-1] // STRIDE)
            if tuple(s.shape[-2:]) != want:
                raise SystemExit(f"teacher grid {tuple(s.shape[-2:])}, expected {want}")
            idx, logp = encode_topk(s[0])
            pred = F.interpolate(s, size=img.shape[-2:], mode="bilinear", align_corners=False).argmax(1)
            cm.update(pred[0].cpu().numpy(), lab[0].numpy())
            _write(out / f"{ds.key(todo[j])}.npz", idx, logp)
            if j % 50 == 0:
                print(f"[teacher {a.shard}] {j + 1}/{len(todo)} {(time.time() - t0) / (j + 1):.2f} s/img", flush=True)
    if todo:
        print(f"[teacher {a.shard}] {len(todo)} images, train mIoU {100 * cm.compute()['miou']:.2f} "
              f"(images the teacher was trained on)", flush=True)


def cmd_finalize(a) -> None:
    out = Path(a.out)
    ds = CityscapesFine(a.cityscapes)
    missing = [ds.key(k) for k in range(len(ds)) if not (out / f"{ds.key(k)}.npz").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(ds)} images are not cached, first {missing[:3]}")
    h = hashlib.sha256()
    with open(Path(a.teacher) / "model.safetensors", "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    man = {"format": FORMAT, "topk": TOPK, "stride": STRIDE, "images": len(ds), "weights_sha256": h.hexdigest(),
           "teacher": "facebook/mask2former-swin-large-cityscapes-semantic"}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("run", cmd_run), ("finalize", cmd_finalize)):
        s = sub.add_parser(name)
        s.add_argument("--cityscapes", required=True)
        s.add_argument("--teacher", required=True)
        s.add_argument("--out", required=True)
        if name == "run":
            s.add_argument("--shard", default="0/1", help="i/n: every n-th image from i")
            s.add_argument("--workers", type=int, default=4)
            s.add_argument("--limit", type=int, default=0)
        s.set_defaults(fn=fn)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
