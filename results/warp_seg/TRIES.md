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

### Amendment 2026-12-21, before any Task 5 run (jobs held, none started)
After an external review of 3a4b61e: the regulariser weights above (1.0 smoothness, 0.1 entropy) would tax a
2.1x horizon warp by 0.0172 (r_sm 0.0031, r_en 0.140 on `horizon_prior()`), about 30% of U-multi's late CE
(~0.055), so W2/W3 would be held near uniform. New weights, set relative to each loss's scale:
- W2, W3 (CE): 0.1 x smoothness + 0.01 x entropy deficit (0.0017 for the same warp).
- W4 (OHEM, whose loss is ~15-19x the CE late in training): 1.0 x smoothness + 0.1 x entropy deficit, so the
  penalty-to-loss ratio is about the same as W2's and W4 - W2 measures OHEM, not the penalty.
OHEM now skips the k-th value search when at least min_kept pixels are at or below 0.7 (same result, faster),
and NaN losses fail the step instead of being masked out.

Choice of W* (plan Task 5): highest dev mIoU minus latency-matched U at the primary operating point (height
384; U's curve interpolated at W*'s measured T4 latency from Gate 0: U/W1 13.7 ms, W2 14.5 ms). Recorded here
before Task 6.

## Criterion 2 tightened, 2026-12-21 (before any val read of our models)
Antoine approved: the final model must beat the upper hull of ALL measured baselines at equal T4 latency
(PIDNet-S/M/L, BiSeNetV2, DDRNet-23-slim/23, SCTNet-S/B, GCNet-S/M, RDRNet-S, DINOv3 ViT-S EoMT, SegFormer-B0/B2,
5 input scales each), not only PIDNet-S and BiSeNetV2. D-FINE-seg stays reported, not gated. See the plan, section 8.
TensorRT deployment check added 2026-12-21 (Antoine): final T4 sessions also time all models as TensorRT FP16
engines; a Pareto/record claim needs the win under TensorRT as well. PyTorch FP16 stays the gate.
Baseline set extended 2026-12-21 (Antoine, before any val read of our models): YOLO26-sem n/s/m and
EfficientViT-Seg B0/B1/B2 join the hull of criterion 2.

## Detail-stem run (HS-multi) gates, pre-registered 2026-12-22 before any HS-multi result
Network: U with `--stem-scale 2` (`HiResStemNet`, Gate 0b): ViT-S/16 at the height, detail stem and fpn4 decoder at 2x it.
Heights changed before the run (Antoine, 2026-12-22, aiming for accuracy): trained at ViT 256 / 288 / 320 / 384 (384
replaces 224), stem up to 768x1536. Everything else as U-multi (160 epochs, batch 8, CE, seed 0).
Two gates, dev mIoU, read at the end of training from one checkpoint:

| ViT / stem height | T4 PyTorch ms | win | stop below |
|---|---|---|---|
| 320 / 640 | 13.3 | 79.4 (YOLO26s 0.75) | 77.5 |
| 384 / 768 | 19.1 | 80.8 (YOLO26s 1.0) | 78.9 |

- Stop values: what today's U scores with about 40% more time. Between stop and win: not decided by the rule, Antoine's call.
- 256 / 512 (9.4 ms) and 288 / 576 are scored for information only.
- The win values are baseline scores on official val, ours are on the dev cities: a win here is provisional until confirmed on val.
- Times are Gate 0b (one session), scaled to env-s1 heat.
