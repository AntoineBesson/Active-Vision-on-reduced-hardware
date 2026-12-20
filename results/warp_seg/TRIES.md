# WarpDINOv3SegNet ledger

## Task 4 (Gate 1) - submitted 2026-12-20
U-multi (heights 384-576) and U-512, 15 train cities, dev = tubingen, weimar, zurich. Rule in the plan
(Task 4). Scored by `scripts.train_warp_seg gate1`.

## Task 5 settings, pre-registered 2026-12-20 before any Task 5 run
Same recipe as U (multi-height 384-576, 160 epochs, batch 8, AdamW, layer decay 0.85, CE in frame space).
- W1: static horizon prior, `frontend.horizon_prior()` defaults (row density 1 + 3 exp(-(y-0.45)^2 / (2 0.12^2)),
  uniform in x), clipped to [0.5, 1/scale]. Not learned.
- W2: learned 1-D warp, one warp per frame (per-sample densities). alpha = 0 for epochs 0-5, linear to 1 at
  epoch 20; saliency net LR = 0.1 x head LR; regulariser 1.0 x smoothness (mean squared step of log density)
  + 0.1 x entropy deficit (log n - H), both axes, on the unclipped densities.
- W3: W2 with geometry_aware = False (uniform RoPE, no log-scale inputs).
- W4: W2 with OHEM cross-entropy (thresh 0.7, min_kept 131072 pixels per batch).
Choice of W* (plan Task 5): highest dev mIoU minus latency-matched U at the primary operating point (height
384; U's curve interpolated at W*'s measured T4 latency from Gate 0: U/W1 13.7 ms, W2 14.5 ms). Recorded here
before Task 6.
