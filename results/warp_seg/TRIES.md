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

## Task 6 teacher cache and U-Distill, 2026-12-21
Cache done (jobs 1175264-1175267, P100, ~19 min each): 2,975 images, 2.4 GB, teacher train mIoU ~90.6 (its own
training images). 50-step W2 run with the cache on a P100: works, KD term 10.0 against CE 2.7 at step 50.
U-Distill queued on a 3090 (job 1175319, commit e3eca6e), U-multi's settings plus the cache.

## Baseline curves on official val, 2026-12-21 (accuracy only, FP32, P100)
mIoU by input scale of the 1024x2048 frame; full data in `baselines_cityscapes_val.json`. No model of ours was run.

| model | 0.25 | 0.375 | 0.5 | 0.75 | 1.0 |
|---|---|---|---|---|---|
| pidnet_s | 53.53 | 62.83 | 70.01 | 77.14 | 78.76 |
| bisenetv2 | 60.13 | 67.85 | 71.80 | 75.04 | 74.95 |
| ddrnet23_slim | 56.30 | 65.09 | 71.24 | 76.07 | 77.85 |
| ddrnet23 | 61.35 | 69.08 | 73.81 | 78.12 | 79.86 |
| rdrnet_s_simple | 54.10 | 63.24 | 69.22 | 74.94 | 76.59 |
| gcnet_s | 51.97 | 62.73 | 68.68 | 74.77 | 76.82 |
| gcnet_m | 53.35 | 64.35 | 71.52 | 77.06 | 78.79 |
| segformer_b0 | 55.40 | 64.78 | 70.26 | 74.14 | 74.43 |
| segformer_b2 | 64.30 | 71.75 | 74.91 | 79.34 | 79.94 |
| pidnet_m | 56.48 | 66.10 | 72.11 | 78.23 | 80.08 |
| sctnet_s_seg50 | 59.56 | 67.22 | 72.59 | 76.49 | 76.42 |
| sctnet_s_seg75 | 59.97 | 67.46 | 72.33 | 76.36 | 76.18 |
| sctnet_b_seg50 | 64.17 | 72.37 | 76.07 | 79.49 | 79.67 |
| sctnet_b_seg75 | 64.39 | 72.33 | 76.14 | 79.69 | 79.92 |
| sctnet_b_seg100 | 61.09 | 69.41 | 74.59 | 79.25 | 80.37 |
| pidnet_l | 56.75 | 65.87 | 73.13 | 79.21 | 80.77 |
| dfine_n | 59.70 | 67.69 | 72.87 | 77.82 | 78.00 |
| dfine_s | 63.30 | 71.18 | 75.57 | 79.85 | 81.12 |
| eomt_dinov3_vits16 | 57.43 | 66.68 | 72.16 | 77.59 | 78.67 |
| yolo26n_sem | 57.09 | 67.05 | 71.48 | 76.62 | 78.26 |
| yolo26s_sem | 65.05 | 72.69 | 76.42 | 79.44 | 80.80 |
| yolo26m_sem | 69.03 | 75.52 | 78.80 | 81.55 | 82.02 |
| efficientvit_seg_b0 | 50.81 | 62.39 | 67.66 | 73.57 | 75.37 |
| efficientvit_seg_b1 | 60.79 | 68.71 | 73.47 | 78.36 | 80.24 |
| efficientvit_seg_b2 | 62.66 | 71.24 | 75.14 | 79.79 | 81.75 |

Loading failures fixed on the way: SCTNet's head returns (features, logits) and the adapter took the first map
(caught before any score); PIDNet-M/L, EoMT class ids, D-FINE class spelling. T4 latency is not measured yet, so
no hull and no comparison with our models can be drawn from this table.
YOLO26m is the most accurate of the 25 at every input size (75.52 at 384x768; the best of the first 19, SCTNet-B, has
72.37). Its published 82.0, and those of YOLO26 n/s (78.3 / 80.8), are reproduced; EfficientViT B0/B1/B2 come out 0.28 /
0.31 / 0.32 below the published 75.65 / 80.55 / 82.07 (cause not looked for).

## T4 envelope timing: conversion check, 2026-12-21 (P100, no latency result)
`scripts/envelope_latency.py` with random weights at scales 0.5 and 1.0 (ours at 384 and 512). U, W1, W2 and 21 of the
22 baseline architectures export to ONNX and pass TensorRT 10.13's parser. EoMT does not: its code refuses to export a
non-square input, so it gets a PyTorch time only. Engine building is untested: TensorRT 10.13 refuses the P100 (SM 60).
Fixed on the way: EfficientViT left FP32 tensors in its FP16 forward (upstream relies on autocast); normalisation
constants made per frame blocked CUDA graphs for EoMT and EfficientViT.

## T4 short check on Colab, 2026-12-21 (`--quick`: 2 rounds, 8 iterations; not final latency)
Driver 580.82.07, PyTorch 2.14.1+cu130, TensorRT 10.13.3.9. Median ms, PyTorch FP16 / TensorRT FP16:

| model | half size (ours: 384) | full size (ours: 512) |
|---|---|---|
| pidnet_s | 5.8 / 4.9 | 16.7 / 9.5 |
| sctnet_b_seg50 | 9.4 / 6.4 | 28.0 / 15.1 |
| yolo26n_sem | 4.1 / 3.8 | 9.0 / 6.6 |
| efficientvit_seg_b0 | 4.7 / 4.1 | 12.9 / 7.3 |
| ours_U | 13.2 / 9.4 | 24.8 / 17.0 |

Engine and FP32 PyTorch labels agree on >= 99.0% of pixels. W2's engine at 384 built (0.998 agreement); the run was
stopped before 512, so W2 has no time. A second run shared the machine during part of PIDNet-S. The JSON files
are in the Drive folder `avrh_envelope_t4_quick/first_check`. Engine builds took 145-300 s each.
Reading: YOLO26n at full size (78.3 val) costs less than U at 384 (76.2 dev), in both engines.

## Task 5, W1 (static horizon prior), 2026-12-21
Job 1173722, 3090, 3.09 h, 160 epochs, finished normally. Dev mIoU (tubingen, weimar, zurich; 408 frames) by height:

| height | 384 | 416 | 448 | 512 | 576 | 768 | 1024 |
|---|---|---|---|---|---|---|---|
| U-multi | 76.20 | 76.90 | 77.53 | 78.75 | 79.48 | 80.27 | 79.50 |
| W1 | 76.98 | 77.53 | 78.45 | 79.02 | 79.59 | 79.94 | 79.34 |
| W1 - U | +0.78 | +0.63 | +0.92 | +0.27 | +0.11 | -0.33 | -0.16 |

W1 and U cost the same on the T4 (same network; the warp adds no work), so the gain at 384 is at equal latency.
One seed each: differences of a few tenths are within run-to-run noise. W* is chosen once W2 and W4 are in.
