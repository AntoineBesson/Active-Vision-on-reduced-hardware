#!/usr/bin/env python3
"""Could a second look at part of the frame beat a larger input at the same T4 time? Scoring only, dev cities, no training.

    python -m scripts.second_look --run-dir RUN --cityscapes CS --out second_look.json

The network sees the whole frame at height ``--base`` and then a second region closer up. Every variant below is scored with
an estimated T4 time, and compared with the SAME network simply run on a larger input at that time (its own height curve):

* ``band``: a fixed band of rows around the horizon, cut out of the frame and run alone (what a real network could do now);
* ``band_ctx``: the same rows taken from a pass over the WHOLE frame at that scale: a second look that lost no context;
* ``tiles_K``: as ``band_ctx``, for the K tiles of a 4 x 4 grid where the closer look corrects the most pixels, chosen with the
  labels: a perfect choice of where to look;
* ``noise_K``: the same label-made choice when the second look is only the mirrored frame at ``--base``. It sees nothing new, so
  what it gains is the luck of choosing with the labels, to be taken off ``tiles_K``;
* ``unsure_K``: as ``tiles_K``, but the K tiles are those where the first look is least sure. No labels: a real choice;
* ``unsure_cut_K``: the same tiles cut out of the frame (with ``--tile-margin`` around them) and run alone: a real second look;
* ``pixel_oracle``: in every pixel, right if either look is right: no fusion of these two looks can score higher.

``band_mean`` and ``*_mean`` average the two looks' probabilities instead of replacing the first. ``band_ctx``, ``tiles_K`` and
``pixel_oracle`` are ceilings, not methods. The network was never trained for a second look, so ``band`` is a floor for it.
Times are straight-line estimates from session prof-s1, not measurements.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from eval.metrics import ConfusionMatrix  # noqa: E402
from scripts.train_warp_seg import _device, _model  # noqa: E402
from warp_seg.data import CityscapesFine, load_split  # noqa: E402
from warp_seg.frontend import UniformView  # noqa: E402
from warp_seg.train import CITYSCAPES_CLASSES, IGNORE, TrainConfig, warp_hw  # noqa: E402

#: PyTorch ms of the whole network by input height on the T4 (results/warp_seg/convnet_profile/prof-s1, sizes)
MS = {576: 8.93, 608: 9.74, 640: 10.62, 672: 11.42, 704: 11.67, 736: 13.88, 768: 15.18, 800: 15.36, 832: 16.27, 864: 16.93,
      896: 17.65, 928: 18.78, 960: 19.92, 1024: 22.6}  # 1024 was not timed: 10.8 ms per megapixel, as at 928 and 960
#: ms per megapixel of extra input: the slope of that table from 640 to 896
MS_PER_MPX = (MS[896] - MS[640]) / ((896 * 1792 - 640 * 1280) / 1e6)
GRID = (4, 4)
N = len(CITYSCAPES_CLASSES)


class Score:
    """Confusion matrix kept on the GPU; the numbers come from ``eval.metrics`` like every other score."""

    def __init__(self, device: str):
        self.m, self.frames = torch.zeros(N * N, dtype=torch.int64, device=device), 0

    def add(self, pred: torch.Tensor, lab: torch.Tensor) -> None:
        ok = lab != IGNORE
        self.m += torch.bincount(N * lab[ok] + pred[ok], minlength=N * N)
        self.frames += 1

    def result(self) -> Dict[str, Any]:
        cm = ConfusionMatrix(N, IGNORE, CITYSCAPES_CLASSES)
        cm.matrix, cm.num_frames = self.m.reshape(N, N).cpu().numpy(), self.frames
        c = cm.compute()
        return {"miou": 100 * c["miou"], "per_class_iou": {k: 100 * v for k, v in c["per_class_iou"].items()}}


def look(model, image: torch.Tensor, hw: Tuple[int, int], fronts: Dict[Any, Any], bf16: bool) -> torch.Tensor:
    """Logits of ``image`` (any part of a frame) seen at ``hw``, enlarged to the size of ``image``."""
    size = tuple(image.shape[-2:])
    if (size, hw) not in fronts:
        fronts[size, hw] = UniformView(size, hw).to(image.device)
    kept, model.front = model.front, fronts[size, hw]
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            logits, _ = model.logits(image)
    finally:
        model.front = kept
    return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)


def unsure_tiles(prob: torch.Tensor) -> List[Tuple[int, int]]:
    """Top-left corners of the ``GRID`` tiles, the least sure first: 1 - (best - second best probability), on average."""
    gh, gw = GRID
    top = prob.topk(2, 1).values
    doubt = 1 - (top[:, 0] - top[:, 1])
    h, w = doubt.shape[-2] // gh, doubt.shape[-1] // gw
    order = doubt.reshape(gh, h, gw, w).mean((1, 3)).flatten().argsort(descending=True).tolist()
    return [(t // gw * h, t % gw * w) for t in order]


def best_tiles(low: torch.Tensor, high: torch.Tensor, lab: torch.Tensor, counts: Sequence[int]) -> Dict[int, torch.Tensor]:
    """``low`` with the K tiles replaced by ``high`` where that corrects the most pixels (never one that loses pixels)."""
    gh, gw = GRID
    gain = ((high == lab).int() - (low == lab).int()) * (lab != IGNORE)
    h, w = lab.shape[-2] // gh, lab.shape[-1] // gw
    per = gain.reshape(gh, h, gw, w).sum((1, 3)).flatten()
    order = per.argsort(descending=True).tolist()
    out = {}
    for k in counts:
        pred = low.clone()
        for t in order[:k]:
            if per[t] > 0:
                r, c = t // gw * h, t % gw * w
                pred[..., r:r + h, c:c + w] = high[..., r:r + h, c:c + w]
        out[k] = pred
    return out


def extra_ms(rows: int, cols: int, scale: float) -> float:
    return MS_PER_MPX * rows * cols * scale * scale / 1e6


@torch.no_grad()
def run(model, data, device: str, bf16: bool, base: int, curve: Sequence[int], looks: Sequence[int],
        bands: Sequence[Tuple[int, int]], margin: int, tiles: Sequence[int], workers: int = 4, tile_margin: int = 128) -> Dict[str, Any]:
    frame = tuple(model.frame_hw)
    if base not in curve or set(looks) - set(curve):
        raise ValueError("the base height and the heights of the second look must be on the curve")
    jobs = []  # (name, r0, r1, height of the look, its input size)
    for h in looks:
        s = h / frame[0]
        for r0, r1 in bands:
            hw = ((r1 - r0) * s, frame[1] * s)
            if not 0 <= r0 < r1 <= frame[0] or any(v % 32 for v in hw):
                raise ValueError(f"band {r0}-{r1} at height {h}: input {hw} is not in multiples of 32")
            jobs.append((f"{r0}-{r1}@{h}", r0, r1, h, (int(hw[0]), int(hw[1]))))
    scores: Dict[str, Score] = {}
    times: Dict[str, float] = {}

    def add(name: str, pred: torch.Tensor, lab: torch.Tensor, ms: float) -> None:
        scores.setdefault(name, Score(device)).add(pred, lab)
        times[name] = ms

    ms_at = lambda h: float(np.interp(h, list(MS), list(MS.values())))  # noqa: E731
    fronts: Dict[Any, Any] = {}
    loader = torch.utils.data.DataLoader(data, batch_size=1, num_workers=workers, pin_memory=device == "cuda")
    t0 = time.time()
    for i, (img, lab) in enumerate(loader):
        x, lab = img.to(device).float().div_(255), lab.to(device).long()
        preds = {}
        for h in curve:
            logits = look(model, x, warp_hw(h, frame), fronts, bf16)
            preds[h] = logits.argmax(1)
            if h == base:
                low = logits.float().softmax(1)
            add(f"plain@{h}", preds[h], lab, ms_at(h))
        for name, r0, r1, h, hw in jobs:
            a, b = (r0 + margin if r0 else 0), (r1 - margin if r1 < frame[0] else r1)  # the edge rows lack context
            ms = ms_at(base) + extra_ms(r1 - r0, frame[1], h / frame[0])
            near = look(model, x[..., r0:r1, :], hw, fronts, bf16).float().softmax(1)[..., a - r0:b - r0, :]
            for kind, part in (("band", near.argmax(1)), ("band_mean", (near + low[..., a:b, :]).argmax(1)),
                               ("band_ctx", preds[h][..., a:b, :])):
                out = preds[base].clone()
                out[..., a:b, :] = part
                add(f"{kind}:{name}", out, lab, ms)
        mirrored = look(model, x.flip(-1), warp_hw(base, frame), fronts, bf16).flip(-1).argmax(1)
        for k, pred in best_tiles(preds[base], mirrored, lab, tiles).items():
            add(f"noise_{k}:@{base}", pred, lab, ms_at(base) * (1 + k / (GRID[0] * GRID[1])))
        corners, (th, tw) = unsure_tiles(low), (frame[0] // GRID[0], frame[1] // GRID[1])
        for h in looks:
            # every tile is cut with the same size, moved inside the frame at its edges
            ch, cw = min(th + 2 * tile_margin, frame[0]), min(tw + 2 * tile_margin, frame[1])
            hw = tuple(max(32, round(v * h / frame[0] / 32) * 32) for v in (ch, cw))
            out = {n: preds[base].clone() for n in ("unsure", "unsure_cut", "unsure_cut_mean")}
            for k, (r, c) in enumerate(corners[:max(tiles)], 1):
                at = (..., slice(r, r + th), slice(c, c + tw))
                r0, c0 = min(max(r - tile_margin, 0), frame[0] - ch), min(max(c - tile_margin, 0), frame[1] - cw)
                near = look(model, x[..., r0:r0 + ch, c0:c0 + cw], hw, fronts, bf16).float().softmax(1)
                near = near[..., r - r0:r - r0 + th, c - c0:c - c0 + tw]
                out["unsure"][at] = preds[h][at]
                out["unsure_cut"][at] = near.argmax(1)
                out["unsure_cut_mean"][at] = (near + low[at]).argmax(1)
                if k in tiles:
                    for n, pred in out.items():
                        cost = extra_ms(th, tw, h / frame[0]) if n == "unsure" else MS_PER_MPX * hw[0] * hw[1] / 1e6
                        add(f"{n}_{k}:@{h}", pred, lab, ms_at(base) + k * cost)
        for h in looks:
            both = torch.where(preds[h] == lab, preds[h], preds[base])
            add(f"pixel_oracle:@{h}", both, lab, ms_at(base) + extra_ms(*frame, h / frame[0]))
            for k, pred in best_tiles(preds[base], preds[h], lab, tiles).items():
                share = k / (GRID[0] * GRID[1])
                add(f"tiles_{k}:@{h}", pred, lab, ms_at(base) + share * extra_ms(*frame, h / frame[0]))
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(data)} frames, {time.time() - t0:.0f} s", flush=True)
    res = {k: {"ms_estimated": round(times[k], 2), **s.result()} for k, s in scores.items()}
    xs = [ms_at(h) for h in sorted(curve)]
    ys = np.maximum.accumulate([res[f"plain@{h}"]["miou"] for h in sorted(curve)])  # a larger input is never forced on it
    for k, r in res.items():
        r["plain_at_same_ms"] = float(np.interp(r["ms_estimated"], xs, ys))
        r["gain"] = r["miou"] - r["plain_at_same_ms"]
    return res


def table(res: Dict[str, Any]) -> str:
    lines = [f"{'variant':<28}{'est. ms':>8}{'mIoU':>8}{'plain':>8}{'gain':>7}"]
    for k, r in res.items():
        lines.append(f"{k:<28}{r['ms_estimated']:>8.2f}{r['miou']:>8.2f}{r['plain_at_same_ms']:>8.2f}{r['gain']:>+7.2f}")
    return "\n".join(lines)


def _bands(text: str) -> List[Tuple[int, int]]:
    return [tuple(int(v) for v in b.split("-")) for b in text.split(",")]


def main(argv=None) -> Dict[str, Any]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ints = lambda s: [int(v) for v in s.split(",")]  # noqa: E731
    p.add_argument("--run-dir", required=True)
    p.add_argument("--cityscapes", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--base", type=int, default=640)
    p.add_argument("--curve", type=ints, default=[640, 704, 768, 864, 896, 1024], help="the plain network's heights")
    p.add_argument("--looks", type=ints, default=[896, 1024], help="height of the whole frame at the scale of the second look")
    p.add_argument("--bands", type=_bands, default=[(288, 544), (160, 672)], help="rows of the 1024-row frame")
    p.add_argument("--margin", type=int, default=32, help="rows of a band seen but not used, at each inner edge")
    p.add_argument("--tiles", type=ints, default=[2, 4, 8], help="tiles out of 16")
    p.add_argument("--tile-margin", type=int, default=128, help="pixels seen around a cut tile but not used")
    p.add_argument("--split", default=None)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--weights", default="weights.pt", choices=["weights.pt", "weights_ema.pt"])
    a = p.parse_args(argv)
    w = torch.load(Path(a.run_dir) / a.weights, map_location="cpu", weights_only=False)
    cfg = TrainConfig(**{k: v for k, v in w["config"].items() if k in TrainConfig.__dataclass_fields__})
    if not cfg.encoder or cfg.mode != "U":
        raise SystemExit("for the convolutional network without warp only")
    device = _device()
    model = _model(cfg, pretrained=False)
    model.load_state_dict(w["state_dict"])
    model.to(device).eval()
    bf16 = cfg.bf16 and device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    split = load_split(a.split) if a.split else load_split()
    dev = CityscapesFine(a.cityscapes, split["dev"])
    res = run(model, dev, device, bf16, a.base, a.curve, a.looks, a.bands, a.margin, a.tiles, a.workers, a.tile_margin)
    Path(a.out).write_text(json.dumps({"run": cfg.name, "weights": a.weights, "dev_cities": split["dev"], "frames": len(dev), "base": a.base,
                                       "margin": a.margin, "tile_margin": a.tile_margin, "ms_per_mpx": MS_PER_MPX, "variants": res}, indent=1))
    print(table(res))
    print("SECOND_LOOK_OK")
    return res


if __name__ == "__main__":
    main()
