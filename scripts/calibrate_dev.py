"""How do scores on our 3 dev cities compare with official val? Measured on RETIRED networks only.

    python -m scripts.calibrate_dev --runs ~/avrh_results/warp_seg/runs --cityscapes CS_VAL --out calibration.json

The bars to beat are baseline scores on val, our gates are read on dev. This scores abandoned networks on val once and
reports ``val - dev`` at the same height, to know what a dev score is worth. The val read of our candidate stays the final
proof (Gate 3): any run outside ``RETIRED`` is refused. Inference only. See results/warp_seg/TRIES.md, "Dev calibration".
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import torch  # noqa: E402

from scripts.train_warp_seg import _device, _model  # noqa: E402
from warp_seg.data import CityscapesFine  # noqa: E402
from warp_seg.train import CITYSCAPES_CLASSES, TrainConfig, evaluate  # noqa: E402

RETIRED = {"U-Distill": [512, 768], "C1": [640, 896], "C2": [640, 896]}


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", required=True)
    p.add_argument("--cityscapes", required=True, help="folder with leftImg8bit/val and gtFine/val")
    p.add_argument("--only", default=",".join(RETIRED))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    names = a.only.split(",")
    if set(names) - set(RETIRED):
        raise SystemExit(f"{sorted(set(names) - set(RETIRED))}: only the retired runs {list(RETIRED)} may be read on val")
    val = CityscapesFine(a.cityscapes, split="val")
    device, out = _device(), {"val_cities": val.cities, "val_frames": len(val), "runs": {}}
    for name in names:
        run = Path(a.runs) / name
        w = torch.load(run / "weights.pt", map_location="cpu", weights_only=False)
        cfg = TrainConfig(**{k: v for k, v in w["config"].items() if k in TrainConfig.__dataclass_fields__})
        if cfg.name != name:
            raise SystemExit(f"{run} holds {cfg.name!r}, not {name!r}")
        model = _model(cfg, pretrained=False)
        model.load_state_dict(w["state_dict"])
        bf16 = cfg.bf16 and device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
        got = evaluate(model.to(device), val, RETIRED[name], device, cfg.frame_hw, bf16, workers=a.workers,
                       log=lambda s: print(f"{name} VAL{s}", flush=True))
        dev = json.loads((run / "dev_eval.json").read_text())["heights"]
        out["runs"][name] = {}
        for h, v in got.items():
            d = dev[h]
            per = {c: {"val": v["per_class_iou"][c], "dev": d["per_class_iou"][c]} for c in CITYSCAPES_CLASSES}
            out["runs"][name][h] = {"val": v["miou"], "dev": d["miou"], "val_minus_dev": v["miou"] - d["miou"],
                                    "per_class": per}
            print(f"{name} @{h}: val {v['miou']:.2f}, dev {d['miou']:.2f}, val - dev {v['miou'] - d['miou']:+.2f}, truck "
                  f"{per['truck']['val']:.1f} / {per['truck']['dev']:.1f}", flush=True)
        Path(a.out).write_text(json.dumps(out, indent=1))
    print("CALIBRATION_OK")
    return out


if __name__ == "__main__":
    main()
