#!/usr/bin/env python3
"""Pretrain our convolutional encoder by copying DINOv3 on unlabelled images (``warp_seg.pretrain``).

    # once, on a CPU node: folders, .zip or .tar files -> compact shards
    python -m scripts.pretrain_encoder pack --out ~/avrh_data/pretrain288 train2017.zip ILSVRC2012_img_train.tar
    # one GPU; submit again to resume
    python -m scripts.pretrain_encoder train --data ~/avrh_data/pretrain288 --run-dir RUN --encoder repvgg_a1
    # then
    python -m scripts.train_warp_seg train --encoder repvgg_a1 --encoder-weights RUN/encoder_e050.pt ...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]


def cmd_pack(a) -> None:
    from warp_seg.pretrain import pack_images

    print(json.dumps(pack_images([Path(s) for s in a.sources], Path(a.out), a.short, a.quality, a.workers,
                                 limit=a.limit, append=a.append), indent=1))


def cmd_train(a) -> None:
    import timm
    import torch

    from warp_seg.convseg import ENCODERS
    from warp_seg.pretrain import CopyTeacher, pretrain

    enc = timm.create_model(ENCODERS[a.encoder], pretrained=not a.random_init, features_only=True,
                            out_indices=(-3, -2, -1))
    copier = CopyTeacher(enc.feature_info.channels()[1:], a.teacher, pretrained=not a.random_teacher)
    pretrain(enc, copier, Path(a.data), Path(a.run_dir), "cuda" if torch.cuda.is_available() else "cpu",
             encoder_name=a.encoder, epochs=a.epochs, batch=a.batch, accum=a.accum, lr=a.lr, size=a.size, seed=a.seed,
             warmup_epochs=a.warmup_epochs, workers=a.workers, keep_every=a.keep_every, max_steps=a.max_steps,
             config={"teacher": a.teacher, "init": "random" if a.random_init else ENCODERS[a.encoder],
                     "data": json.loads((Path(a.data) / "manifest.json").read_text())["per_source"]})


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("pack")
    k.add_argument("sources", nargs="+")
    k.add_argument("--out", required=True)
    k.add_argument("--short", type=int, default=288, help="short side of the stored images")
    k.add_argument("--quality", type=int, default=90)
    k.add_argument("--workers", type=int, default=4)
    k.add_argument("--limit", type=int, default=None, help="first N images of each source (smoke test)")
    k.add_argument("--append", action="store_true", help="add sources to a finished pack (dataset packed in parts)")
    k.set_defaults(fn=cmd_pack)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--run-dir", required=True)
    t.add_argument("--encoder", default="repvgg_a1")
    t.add_argument("--teacher", default="vit_base_patch16_dinov3.lvd1689m")
    t.add_argument("--epochs", type=int, default=50)
    t.add_argument("--batch", type=int, default=512)
    t.add_argument("--accum", type=int, default=2, help="split each batch in this many parts to fit 24 GB")
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--warmup-epochs", type=float, default=2.0)
    t.add_argument("--size", type=int, default=256)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--workers", type=int, default=4)
    t.add_argument("--keep-every", type=int, default=10, help="keep encoder_eNNN.pt every N epochs")
    t.add_argument("--max-steps", type=int, default=None)
    t.add_argument("--random-init", action="store_true", help="do not start from the ImageNet weights")
    t.add_argument("--random-teacher", action="store_true", help="tests only")
    t.set_defaults(fn=cmd_train)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
