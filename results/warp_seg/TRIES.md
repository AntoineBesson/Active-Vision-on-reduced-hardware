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

## Task 6 settings, written 2026-12-21 before any Task 6 run
Teacher: `facebook/mask2former-swin-large-cityscapes-semantic` (published val 83.3). Trained on Cityscapes `train`
only: the authors' Swin-L config inherits `TRAIN: cityscapes_fine_sem_seg_train` and does not override it.
- Cache (`scripts/cache_teacher.py`): whole 1024x2048 train frames, FP32, the teacher's own 1/4 grid, top 4 classes.
  Mask2Former has no per-pixel logits; its semantic score, normalised over the 19 classes, is the probability, and
  the log of that is used as the logit. Mass outside the top 4 is spread evenly over the other 15 classes.
- Loss: CE + lam_kd x T^2 x KL(teacher_T || student_T), lam_kd = 1.0, T = 2.0. The T^2 factor is the standard one
  (the plan did not state it). Mean over 1/4 cells that lie inside the frame and have no 255 pixel.
- Same crop, scale and flip for image, labels and teacher; the teacher does not see the colour jitter. The random
  numbers are the same as without distillation, so U-Distill and U see identical batches.
- Decision (`scripts.train_warp_seg distill-gate`): keep only if U and W* both gain >= 0.5 dev mIoU at height 384.
- Known limits: the teacher was trained on all 18 train cities, so (a) it has seen the 3 dev cities' labels, which
  can make the dev gain look slightly better than it is, and (b) it fits its training images closely, so its
  outputs there carry less extra information than on new images. Val is clean of both.
- Open: if W* = W4 (OHEM, a loss ~15-19x larger), lam_kd = 1.0 is relatively weaker for it. Decide before that run.
