#!/usr/bin/env python3
"""Could the conv net keep its deep layers from an earlier video frame? Scoring only, dev cities, no training.

    python -m scripts.reuse_video fetch --cityscapes CS --out FRAMES      # the 3 frames before each labelled dev frame
    python -m scripts.reuse_video score --run-dir RUN --cityscapes CS --frames FRAMES --out reuse.json

Every K-th frame runs the whole network. The frames in between run only the layers down to 1/8 and the last decoder
step, and take the 1/16 decoder output (which holds all that the 1/16 and 1/32 layers computed) from the last whole frame.
The mechanism is that of Clockwork Convnets (Shelhamer et al., 2016). A labelled frame is scored at every age 0..K-1 of the
kept features, and the ages are pooled, as a stream would meet them:

* ``hold``: the kept features as they are (what could be deployed now);
* ``flow``: the same, moved by optical flow between the two frames. The cost of the flow is NOT counted: a ceiling for any
  correction of the camera's motion, not a method.

``gain`` = against the SAME network run on every frame at the input height that costs the same mean T4 time. Times are
estimates from session prof-s1, and means: the slowest frame costs what it did before.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from scripts.get_trainextra import SESSION, take_login  # noqa: E402
from scripts.get_val import PACKAGE_URL  # noqa: E402
from scripts.second_look import MS as MS_TIMED  # noqa: E402
from scripts.train_warp_seg import _device, _model  # noqa: E402
from warp_seg.data import CityscapesFine, _read_png, load_split  # noqa: E402
from warp_seg.train import CITYSCAPES_CLASSES, IGNORE, TrainConfig, warp_hw  # noqa: E402

PACKAGE_ID, PREFIX = 14, "leftImg8bit_sequence/train/"  # leftImg8bit_sequence_trainvaltest.zip, 324 GB, read remotely
#: 512 was not timed: the slope between 576 and 640, per pixel, carried on
MS = {512: 7.29, **MS_TIMED}
#: part of the whole time spent in the layers that are kept (1/16 and 1/32 encoder, context, 1/16 decoder), prof-s1 cuts:
#: PyTorch 45.5% at 640, 45.2% at 896
KEPT_SHARE = 0.453
N = len(CITYSCAPES_CLASSES)
THINGS = [CITYSCAPES_CLASSES.index(c) for c in
          ("person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle")]


# ---------------------------------------------------------------- the frames before the labelled ones
def earlier(key: str, k: int) -> str:
    """Name (without suffix) of the frame ``k`` before ``<city>_<seq>_<frame>``."""
    city, seq, frame = key.rsplit("_", 2)
    return f"{city}_{seq}_{int(frame) - k:06d}"


def frame_file(frames: Path, key: str) -> Path:
    return Path(frames) / key.rsplit("_", 2)[0] / f"{key}_leftImg8bit.png"


def fetch(open_zip, sessions: list, keys: Sequence[str], out: Path, retries: int = 6, wait_s: float = 10.0) -> None:
    """The original PNG files of ``keys``, one thread per session; ``SystemExit`` unless all of them are there."""
    todo = deque(k for k in keys if not frame_file(out, k).exists())
    lock, done, t0, errors = threading.Lock(), [0], time.time(), []

    def worker(cookies) -> None:
        z, fails = None, 0
        while True:
            with lock:
                if not todo:
                    break
                key = todo.popleft()
            city = key.rsplit("_", 2)[0]
            try:
                z = z or open_zip(cookies)
                data = z.read(f"{PREFIX}{city}/{key}_leftImg8bit.png")  # the CRC is checked
            except Exception as e:  # network, or the site ended this session
                with lock:
                    todo.append(key)
                    errors.append(f"{type(e).__name__} on {key}: {str(e)[:120]}")
                print(f"[frames] {errors[-1]}", flush=True)
                z, fails = None, fails + 1
                if fails >= retries:
                    return
                time.sleep(wait_s * fails)
                continue
            fails = 0
            dst = frame_file(out, key)
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(dst)
            with lock:
                done[0] += 1
                if done[0] % 100 == 0:
                    print(f"[frames] {done[0]}/{len(keys)}, {time.time() - t0:.0f} s", flush=True)

    with ThreadPoolExecutor(len(sessions)) as pool:
        list(pool.map(worker, sessions))
    left = [k for k in keys if not frame_file(out, k).exists()]
    if left:
        raise SystemExit(f"[frames] {len(left)} frames missing, first {left[0]}; last error: {errors[-1:]}")
    print(f"[frames] FRAMES_OK: {len(keys)} frames", flush=True)


# ---------------------------------------------------------------- the network in two parts
def shallow(model, frame: torch.Tensor):
    """Every frame: the input step and the encoder down to 1/8."""
    enc = model.encoder
    x = model.front(frame).image
    x = (x - model.mean.to(x.dtype)) / model.std.to(x.dtype)
    return enc.stages_1(enc.stages_0(enc.stem(x)))


def deep(model, f8: torch.Tensor) -> torch.Tensor:
    """Only on whole frames: 1/16 and 1/32 encoder, context and 1/16 decoder."""
    enc = model.encoder
    f16 = enc.stages_2(f8)
    x = model.context(enc.final_conv(enc.stages_3(f16)))
    return model.fuse16(model.lat16(f16) + F.interpolate(x, size=f16.shape[-2:], mode="bilinear", align_corners=False))


def finish(model, f8: torch.Tensor, d16: torch.Tensor) -> torch.Tensor:
    """Every frame: the last decoder step, labels at the size of the frame."""
    x = model.fuse8(model.lat8(f8) + F.interpolate(d16, size=f8.shape[-2:], mode="bilinear", align_corners=False))
    return F.interpolate(model.cls(x), size=model.frame_hw, mode="bilinear", align_corners=False).argmax(1)


def move(d16: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """``d16`` of an earlier frame brought onto the present one. ``flow`` (1, 2, h, w): for each place of the present
    frame, where it was before, as a shift (x, y) in units of the frame's width and height."""
    h, w = d16.shape[-2:]
    f = F.interpolate(flow, size=(h, w), mode="area")
    ys = (torch.arange(h, device=d16.device) + 0.5) / h
    xs = (torch.arange(w, device=d16.device) + 0.5) / w
    grid = torch.stack([xs[None, :] + f[0, 0], ys[:, None] + f[0, 1]], dim=-1) * 2 - 1
    return F.grid_sample(d16.float(), grid[None].float(), mode="bilinear", padding_mode="border",
                         align_corners=False).to(d16.dtype)


def optical_flow(now: np.ndarray, before: np.ndarray, hw=(512, 1024)) -> np.ndarray:
    """(2, hw/4) shift from each place of ``now`` to the same thing in ``before`` (RGB uint8 (3, H, W) frames)."""
    a, b = (cv2.resize(cv2.cvtColor(np.ascontiguousarray(f.transpose(1, 2, 0)), cv2.COLOR_RGB2GRAY), hw[::-1],
                       interpolation=cv2.INTER_AREA) for f in (now, before))
    fl = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(a, b, None)
    fl = cv2.resize(fl, (hw[1] // 4, hw[0] // 4), interpolation=cv2.INTER_AREA)
    return (fl / np.array([hw[1], hw[0]], np.float32)).transpose(2, 0, 1)


class DevVideo(torch.utils.data.Dataset):
    """(labelled frame, label, the ``ages`` frames before it, the flow to each of them)."""

    def __init__(self, cityscapes, cities, frames, ages: int, flow_hw=(512, 1024)):
        self.still, self.frames, self.ages, self.flow_hw = CityscapesFine(cityscapes, cities), Path(frames), ages, flow_hw
        missing = [k for k in self.needed() if not frame_file(self.frames, k).exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} earlier frames missing, first {missing[0]}")

    def needed(self) -> List[str]:
        return [earlier(self.still.key(i), k) for i in range(len(self.still)) for k in range(1, self.ages + 1)]

    def __len__(self) -> int:
        return len(self.still)

    def __getitem__(self, i: int):
        cv2.setNumThreads(1)
        now, lab = self.still[i]
        prev = [np.ascontiguousarray(_read_png(frame_file(self.frames, earlier(self.still.key(i), k)), True)
                                     .transpose(2, 0, 1)) for k in range(1, self.ages + 1)]
        flows = [optical_flow(now.numpy(), p, self.flow_hw) for p in prev]
        return now, lab, torch.from_numpy(np.stack(prev)), torch.from_numpy(np.stack(flows)).float()


# ---------------------------------------------------------------- scores
def confusion(pred: torch.Tensor, lab: torch.Tensor) -> torch.Tensor:
    ok = lab != IGNORE
    return torch.bincount(N * lab[ok] + pred[ok], minlength=N * N).cpu()


def ious(m: np.ndarray) -> np.ndarray:
    """(..., 19) IoU of (..., 361) counts; NaN for a class that is nowhere."""
    m = m.reshape(*m.shape[:-1], N, N).astype(np.float64)
    tp = np.diagonal(m, axis1=-2, axis2=-1)
    union = m.sum(-1) + m.sum(-2) - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(union > 0, tp / union, np.nan)


def mean_ms(h: int, period: int) -> float:
    return MS[h] * (1 - KEPT_SHARE * (period - 1) / period)


@torch.no_grad()
def run(model, data, device: str, bf16: bool, curve: Sequence[int], heights: Sequence[int],
        workers: int = 4) -> Dict[str, np.ndarray]:
    """Counts of each variant per image, ``{name: (images, 361)}``: ``plain@h`` and ``hold|flow@h/age k``."""
    if set(heights) - set(curve):
        raise ValueError("the heights must be on the curve")
    frame, got = tuple(model.frame_hw), {}
    loader = torch.utils.data.DataLoader(data, batch_size=1, num_workers=workers, pin_memory=device == "cuda")
    t0 = time.time()
    for i, (img, lab, prev, flows) in enumerate(loader):
        x, lab = img.to(device).float().div_(255), lab.to(device).long()
        before = prev[0].to(device).float().div_(255)
        flows = flows[0].to(device)
        for h in curve:
            model.set_warp_hw(warp_hw(h, frame))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                f8 = shallow(model, x)
                got.setdefault(f"plain@{h}", []).append(confusion(finish(model, f8, deep(model, f8)), lab))
                for k in range(1, data.ages + 1) if h in heights else ():
                    old = deep(model, shallow(model, before[k - 1:k]))
                    for kind, d16 in (("hold", old), ("flow", move(old, flows[k - 1:k]))):
                        got.setdefault(f"{kind}@{h}/age{k}", []).append(confusion(finish(model, f8, d16), lab))
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(data)} frames, {time.time() - t0:.0f} s", flush=True)
    return {k: torch.stack(v).numpy() for k, v in got.items()}


def score(got: Dict[str, np.ndarray], curve: Sequence[int], heights: Sequence[int], ages: int, draws: int = 2000,
          seed: int = 0) -> Dict[str, Any]:
    """mIoU, mean time and gain of every schedule, with 95% intervals from drawing the labelled images again."""
    n = len(got[f"plain@{curve[0]}"])
    pick = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=draws)
    pick = np.concatenate([np.ones((1, n), dtype=np.int64), pick])  # row 0: the real images
    counts = {k: pick @ v for k, v in got.items()}
    curve = sorted(curve)
    xs = [MS[h] for h in curve]

    def curves(pool) -> np.ndarray:  # best of this height and every smaller one, for each draw
        return np.maximum.accumulate(np.stack([pool(ious(counts[f"plain@{h}"])) for h in curve], 1), axis=1)

    pools = {"miou": lambda v: 100 * np.nanmean(v, -1), "things": lambda v: 100 * np.nanmean(v[..., THINGS], -1)}
    plain = {p: curves(f) for p, f in pools.items()}
    res: Dict[str, Any] = {}

    def add(name: str, c: np.ndarray, ms: float, schedule: bool) -> None:
        v = ious(c)
        r: Dict[str, Any] = {"ms_mean_estimated": round(ms, 2)}
        for p, f in pools.items():
            r[p] = float(f(v)[0])
            if schedule:
                gain = f(v) - np.array([np.interp(ms, xs, row) for row in plain[p]])
                r[f"gain_{p}"] = float(gain[0])
                r[f"gain_{p}_ci"] = [float(q) for q in np.percentile(gain[1:], [2.5, 97.5])]
        r["per_class_iou"] = {c_: float(100 * q) for c_, q in zip(CITYSCAPES_CLASSES, v[0])}
        res[name] = r

    for h in curve:
        add(f"plain@{h}", counts[f"plain@{h}"], MS[h], False)
    for h in heights:
        for kind in ("hold", "flow"):
            total = counts[f"plain@{h}"]
            for k in range(1, ages + 1):
                add(f"{kind}@{h}/age{k}", counts[f"{kind}@{h}/age{k}"], MS[h] * (1 - KEPT_SHARE), False)
                total = total + counts[f"{kind}@{h}/age{k}"]
                add(f"{kind}@{h}/every{k + 1}", total, mean_ms(h, k + 1), True)
    return res


def verdict(res: Dict[str, Any]) -> str:
    """The rule of results/warp_seg/TRIES.md, "Deep layers kept across video frames"."""
    def passing(kind: str) -> List[str]:
        return [k for k, r in res.items() if k.startswith(kind) and "every" in k and r["gain_miou"] >= 1.0
                and r["gain_miou_ci"][0] > 0 and r["gain_things"] >= 0]

    if passing("hold"):
        return f"PASS hold: {passing('hold')}"
    if passing("flow"):
        return f"CEILING ONLY: motion correction could win, {passing('flow')}"
    return "FAIL: no schedule gains +1.0, even with free motion correction"


def table(res: Dict[str, Any]) -> str:
    lines = [f"{'variant':<20}{'mean ms':>8}{'mIoU':>8}{'things':>8}{'gain':>7}  {'95% interval':<16}{'things gain':>11}"]
    for k, r in res.items():
        s = f"{k:<20}{r['ms_mean_estimated']:>8.2f}{r['miou']:>8.2f}{r['things']:>8.2f}"
        if "gain_miou" in r:
            lo, hi = r["gain_miou_ci"]
            s += f"{r['gain_miou']:>+7.2f}  {f'[{lo:+.2f}, {hi:+.2f}]':<16}{r['gain_things']:>+11.2f}"
        lines.append(s)
    return "\n".join(lines)


# ---------------------------------------------------------------- commands
def _cities(split: Optional[str]) -> List[str]:
    return (load_split(split) if split else load_split())["dev"]


def cmd_fetch(a, open_zip=None, **kw) -> None:
    if open_zip is None:
        from remotezip import RemoteZip

        open_zip = lambda c: RemoteZip(PACKAGE_URL.format(PACKAGE_ID), cookies=c)  # noqa: E731
    still = CityscapesFine(a.cityscapes, _cities(a.split))
    keys = [earlier(still.key(i), k) for i in range(len(still)) for k in range(1, a.ages + 1)]
    fetch(open_zip, take_login(Path(a.session), a.wait_hours), keys, Path(a.out), **kw)


def cmd_score(a) -> Dict[str, Any]:
    w = torch.load(Path(a.run_dir) / a.weights, map_location="cpu", weights_only=False)
    cfg = TrainConfig(**{k: v for k, v in w["config"].items() if k in TrainConfig.__dataclass_fields__})
    if not cfg.encoder.startswith("repvgg") or cfg.mode != "U":
        raise SystemExit("for the RepVGG network without warp only")
    device = _device()
    model = _model(cfg, pretrained=False)
    model.load_state_dict(w["state_dict"])
    model.to(device).eval()
    bf16 = cfg.bf16 and device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    data = DevVideo(a.cityscapes, _cities(a.split), a.frames, a.ages)
    got = run(model, data, device, bf16, a.curve, a.heights, a.workers)
    np.savez_compressed(Path(a.out).with_suffix(".npz"), **got)
    res = score(got, a.curve, a.heights, a.ages, a.draws)
    Path(a.out).write_text(json.dumps({"run": cfg.name, "weights": a.weights, "dev_cities": _cities(a.split),
                                       "frames": len(data), "ms": MS, "kept_share": KEPT_SHARE, "verdict": verdict(res),
                                       "variants": res}, indent=1))
    print(table(res))
    print(verdict(res))
    print("REUSE_VIDEO_OK")
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ints = lambda s: [int(v) for v in s.split(",")]  # noqa: E731
    sub = p.add_subparsers(dest="cmd", required=True)
    f, s = sub.add_parser("fetch"), sub.add_parser("score")
    f.add_argument("--out", required=True)
    f.add_argument("--session", default=str(SESSION))
    f.add_argument("--wait-hours", type=float, default=0.5)
    f.set_defaults(fn=cmd_fetch)
    s.add_argument("--run-dir", required=True)
    s.add_argument("--frames", required=True, help="what fetch wrote")
    s.add_argument("--out", required=True)
    s.add_argument("--curve", type=ints, default=[512, 576, 640, 704, 768, 864, 896], help="the plain network's heights")
    s.add_argument("--heights", type=ints, default=[640, 704, 864, 896], help="heights at which the deep layers are kept")
    s.add_argument("--weights", default="weights.pt", choices=["weights.pt", "weights_ema.pt"])
    s.add_argument("--draws", type=int, default=2000)
    s.add_argument("--workers", type=int, default=4)
    s.set_defaults(fn=cmd_score)
    for q in (f, s):
        q.add_argument("--cityscapes", required=True)
        q.add_argument("--split", default=None)
        q.add_argument("--ages", type=int, default=3, help="earlier frames per labelled frame")
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    main()
