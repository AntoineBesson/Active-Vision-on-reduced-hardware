#!/usr/bin/env python3
"""Why does a finished run score what it scores? Inference only; the run's weights are never changed.

    python -m scripts.diagnose_run --run-dir RUN --cityscapes CS --heights 640,896

For each height, mIoU (total and per class) of three things:

* ``dev``        the 3 dev cities, the weights as saved (must reproduce ``dev_eval.json``)
* ``dev_rebn``   the same after re-measuring the BatchNorm statistics on clean, whole training frames at that
                 height. Training zooms out and pads with grey and mixes heights, so the saved running averages
                 may not fit whole frames. A clear gain here means a fault in our recipe, not in the network.
* ``train``      training frames, weights as saved: near dev = underfitting, far above dev = poor generalisation

The frames used for ``dev_rebn`` and ``train`` are spread evenly over the training cities; the two sets are disjoint.
Writes ``RUN/diagnosis.json``, with the mean training losses of the first, middle and last epochs.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from scripts.train_warp_seg import _device, _ints, _model  # noqa: E402
from warp_seg.data import CityscapesFine, load_split  # noqa: E402
from warp_seg.train import TrainConfig, evaluate, warp_hw  # noqa: E402


def spread(n: int, k: int, offset: float = 0.0) -> List[int]:
    """``min(k, n)`` distinct indices evenly spaced over ``range(n)``."""
    k = min(k, n)
    return sorted({min(n - 1, int((i + offset) * n / k)) for i in range(k)})


@torch.no_grad()
def recalibrate_bn(model: nn.Module, frames, height: int, frame_hw, device: str, batch: int = 8, bf16: bool = True,
                   workers: int = 4) -> int:
    """Replace every BatchNorm's running statistics by the plain average over ``frames`` at ``height``."""
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    if not bns:
        return 0
    model.eval()
    model.set_warp_hw(warp_hw(height, frame_hw))
    momenta = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None  # cumulative average
        m.train()
    loader = torch.utils.data.DataLoader(frames, batch_size=min(batch, len(frames)), drop_last=True,
                                         num_workers=workers)
    for img, _lab in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16 and device.startswith("cuda")):
            model.logits(img.to(device).float().div_(255))
    for m, v in zip(bns, momenta):
        m.momentum = v
    model.eval()
    return len(bns)


def loss_summary(log: Path) -> Dict[str, Any]:
    if not log.exists():
        return {}
    rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    last = max(r["epoch"] for r in rows)
    out = {}
    for name, lo in (("first_10_epochs", 0), ("middle_10_epochs", last // 2), ("last_10_epochs", max(0, last - 9))):
        part = [r for r in rows if lo <= r["epoch"] < lo + 10]
        out[name] = {k: round(sum(r[k] for r in part) / len(part), 4)
                     for k in ("seg_loss", "kd_loss", "feat_loss", "grad_norm") if part and k in part[0]}
    return out


def diagnose(run: Path, cityscapes: str, heights: List[int], frames: int = 200, split_file: str = None,
             cache_dir: str = None, workers: int = 4, weights: str = "weights.pt") -> Dict[str, Any]:
    device = _device()
    w = torch.load(run / weights, map_location="cpu", weights_only=False)
    cfg = TrainConfig(**{k: v for k, v in w["config"].items() if k in TrainConfig.__dataclass_fields__})
    model = _model(cfg, pretrained=False)
    model.load_state_dict(w["state_dict"])
    model.to(device).eval()
    bf16 = cfg.bf16 and device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    split = load_split(split_file) if split_file else load_split()
    cache = Path(cache_dir) if cache_dir else None
    dev = CityscapesFine(cityscapes, split["dev"], cache_dir=cache)
    train = CityscapesFine(cityscapes, split["train"], cache_dir=cache)
    chosen = spread(len(train), 2 * frames)
    clean, scored = (torch.utils.data.Subset(train, chosen[i::2]) for i in (0, 1))
    out: Dict[str, Any] = {"run": cfg.name, "weights": weights, "bf16": bf16, "train_frames": len(scored), "rebn_frames": len(clean),
                           "losses": loss_summary(run / "log.jsonl"), "heights": {}}

    def score(net, data, h, what):
        r = evaluate(net, data, [h], device, cfg.frame_hw, bf16, workers=workers,
                     log=lambda s: print(f"{cfg.name} {what}{s}", flush=True))[str(h)]
        return {"miou": r["miou"], "per_class_iou": r["per_class_iou"]}

    for h in heights:
        res = {"dev": score(model, dev, h, "dev"), "train": score(model, scored, h, "train")}
        fixed = copy.deepcopy(model)
        if recalibrate_bn(fixed, clean, h, cfg.frame_hw, device, bf16=bf16, workers=workers):
            res["dev_rebn"] = score(fixed, dev, h, "dev_rebn")
        del fixed
        out["heights"][str(h)] = res
        (run / weights.replace("weights", "diagnosis").replace(".pt", ".json")).write_text(json.dumps(out, indent=1))
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--cityscapes", required=True)
    p.add_argument("--heights", required=True)
    p.add_argument("--frames", type=int, default=200, help="training frames per use (BatchNorm, train score)")
    p.add_argument("--split", default=None)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--weights", default="weights.pt", choices=["weights.pt", "weights_ema.pt"])
    a = p.parse_args(argv)
    out = diagnose(Path(a.run_dir), a.cityscapes, _ints(a.heights), a.frames, a.split, a.cache_dir, a.workers,
                   a.weights)
    print(json.dumps(out["losses"]))
    for h, r in out["heights"].items():
        print(out["run"], h, " ".join(f"{k} {v['miou']:.2f}" for k, v in r.items()))


if __name__ == "__main__":
    main()
