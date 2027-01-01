# WarpDINOv3SegNet ledger

## Task 4 (Gate 1) - submitted 2026-12-20
U-multi (heights 384-576) and U-512, 15 train cities, dev = tubingen, weimar, zurich. Rule in the plan
(Task 4). Scored by `scripts.train_warp_seg gate1`.
Result, 2026-12-21: **PASS** (`gate1_check.json` on the cluster). Dev mIoU, 408 frames (row added here 2026-12-22):

| height | 384 | 416 | 448 | 512 | 576 | 768 | 1024 |
|---|---|---|---|---|---|---|---|
| U-multi | 76.20 | 76.90 | 77.53 | 78.75 | 79.48 | 80.27 | 79.50 |
| U-512 | 76.36 | 77.12 | 77.73 | 78.77 | 79.16 | 79.51 | 77.72 |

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

(Corrected in the env-s1 section below: the warp is not free on the T4, +0.5 ms PyTorch and +1.3 ms TensorRT at 384.)
One seed each: differences of a few tenths are within run-to-run noise. W* is chosen once W2 and W4 are in.

## Task 5, W2 and W3 (learned 1-D warp), 2026-12-22
W2: job 1173723, 3090, 5.10 h. W3 (W2 without geometry-aware RoPE): job 1173724, 3090, 4.78 h. Both 160 epochs,
finished normally. Dev mIoU (same 408 dev frames) by height:

| height | 384 | 416 | 448 | 512 | 576 | 768 | 1024 |
|---|---|---|---|---|---|---|---|
| U-multi | 76.20 | 76.90 | 77.53 | 78.75 | 79.48 | 80.27 | 79.50 |
| W2 | 74.37 | 74.77 | 75.94 | 76.78 | 77.52 | 77.99 | 77.24 |
| W3 | 75.24 | 76.55 | 77.89 | 77.85 | 78.48 | 79.54 | 78.20 |
| W2 - U | -1.83 | -2.13 | -1.59 | -1.97 | -1.96 | -2.28 | -2.26 |
| W3 - U | -0.96 | -0.35 | +0.36 | -0.90 | -1.00 | -0.73 | -1.30 |

The learned warp loses about 2 points to U at every height, and costs more on the T4 (+1.2 ms PyTorch, +2.0 ms
TensorRT at 384, env-s1). W3 is better than W2 by about 1 point: the geometry-aware inputs hurt here.

## Task 5 W4 (OHEM) and Task 6 U-Distill, 2026-12-22
W4: job 1173725, 3090, 5.48 h. U-Distill: job 1175319, 3090, 3.98 h. Both 160 epochs, finished normally. Dev mIoU:

| height | 384 | 416 | 448 | 512 | 576 | 768 | 1024 |
|---|---|---|---|---|---|---|---|
| U-multi | 76.20 | 76.90 | 77.53 | 78.75 | 79.48 | 80.27 | 79.50 |
| W4 | 76.05 | 75.48 | 77.23 | 77.78 | 78.30 | 78.44 | 78.81 |
| U-Distill | 77.38 | 77.48 | 78.64 | 79.53 | 80.24 | 80.82 | 80.52 |
| W4 - U | -0.15 | -1.42 | -0.30 | -0.97 | -1.18 | -1.83 | -0.69 |
| U-Distill - U | +1.18 | +0.58 | +1.11 | +0.78 | +0.76 | +0.55 | +1.02 |

## HS-multi (Gate 0b candidate), 2026-12-22
U with `--stem-scale 2` (ViT at the height, detail stem + fpn4 at 2x), heights 224/256/288/320, eval 224-384,
batch 8, code `claude/project-thread-e12h1n` ad20e46 in ~/avrh-ws16. Smoke 1177049 (60 steps, 3090): 49 tests
passed, peak 8.01 GiB allocated / 9.54 GiB reserved. HS-multi job 1177050 started 17:04 Paris after W4, ~50 s
per epoch. A resubmission with heights 256-384 was asked at 17:14 but HS-multi had already started, so nothing
was changed.

Result: job 1177050 finished normally (2.45 h, peak 8.03 GiB allocated). Dev mIoU by ViT height:

| ViT height | 224 | 256 | 288 | 320 | 384 |
|---|---|---|---|---|---|
| HS-multi | 71.66 | 72.65 | 72.80 | 74.23 | 74.76 |

This run was trained at 224-320, not the 256-384 of the pre-registered gates (e12h1n 13327ae), so the gates
are read for information only: at 320/640 it scores 74.23 against stop 77.5, at 384/768 (not a training
height) 74.76 against stop 78.9. At about the same T4 time (13.3 ms at 320) it is 2 points below U at 384
(76.20, 13.5 ms).

Queued from ~/avrh-ws17 (e12h1n 77b8eb9), teacher cache as U-Distill: HS-Distill-smoke 1177535, HS-Distill
1177536 (256-384, stem 2x, after HS-multi and the smoke), W1-Distill 1177537. At 22:25 Paris the smoke and
W1-Distill were still waiting on priority (fair-share after the day's runs), Slurm estimate 12:50 / 13:50 on 23 Dec.

## Task 6, T4 envelope, full session env-s1, 2026-12-21/22

Colab T4 (Pro), driver 580.82.07, torch 2.14.1+cu130, TensorRT 10.13.3.9; 28 models, 18:14 to 03:37 Paris, one run, no restart.
JSON per model in `results/warp_seg/envelope/env-s1/`. Batch 1, FP16, median ms; PyTorch = torch FP16 with CUDA graph, TensorRT = FP16 engine.
mIoU: baselines on official val (`baselines_cityscapes_val.json`), ours on the 3 dev cities (val is read once, in Task 7). Sizes: fraction of 1024x2048 for baselines, height for ours.

Checks:
- Clocks: the T4 ran at 1425 MHz / 47 C for the first model (YOLO26n), then 950-1300 MHz / 75-81 C for the rest. The PIDNet-S anchor read 16.87 ms (PyTorch, full size) in the first model and 18.85-19.68 ms in all others (median 19.28; TensorRT 9.62 vs 9.83). YOLO26n times below are scaled by those anchor ratios (x1.143 PyTorch, x1.022 TensorRT); raw values are in its JSON. Other models: anchors within +-2.2% of the median, not corrected.
- TensorRT label agreement 0.0 for GCNet-S, GCNet-M and RDRNet-S-simple at every size: the engines build but give wrong labels, so their TensorRT times are left out (cause not found yet; PyTorch times stand). All other engines agree >= 0.99.
- EoMT: TensorRT export refused for non-square inputs (known from the parse check): PyTorch only.
- Correction: I wrote above that W1 costs the same as U. Measured, the warp costs +0.5 ms PyTorch and +1.3 ms TensorRT at 384 (grid_sample).

| model | size | PyTorch ms | TensorRT ms | mIoU |
|---|---|---|---|---|
| ours_U | 384 | 13.52 | 9.37 | 76.2 |
| ours_U | 416 | 16.54 | 10.90 | 76.9 |
| ours_U | 448 | 18.78 | 12.46 | 77.5 |
| ours_U | 512 | 25.73 | 17.35 | 78.8 |
| ours_U | 576 | 35.13 | 23.24 | 79.5 |
| ours_W1 | 384 | 14.02 | 10.65 | 77.0 |
| ours_W1 | 416 | 16.86 | 12.35 | 77.5 |
| ours_W1 | 448 | 19.18 | 13.97 | 78.5 |
| ours_W1 | 512 | 26.51 | 19.07 | 79.0 |
| ours_W1 | 576 | 35.88 | 25.07 | 79.6 |
| ours_W2 | 384 | 14.74 | 11.41 | - |
| ours_W2 | 416 | 17.75 | 13.32 | - |
| ours_W2 | 448 | 20.08 | 14.51 | - |
| ours_W2 | 512 | 27.51 | 19.41 | - |
| ours_W2 | 576 | 36.70 | 25.49 | - |
| bisenetv2 | 0.25 | 4.10 | 6.08 | 60.1 |
| bisenetv2 | 0.375 | 6.31 | 7.15 | 67.8 |
| bisenetv2 | 0.5 | 9.71 | 8.78 | 71.8 |
| bisenetv2 | 0.75 | 19.56 | 13.65 | 75.0 |
| bisenetv2 | 1 | 31.45 | 19.25 | 75.0 |
| ddrnet23 | 0.25 | 5.00 | 3.77 | 61.3 |
| ddrnet23 | 0.375 | 7.32 | 4.94 | 69.1 |
| ddrnet23 | 0.5 | 11.17 | 6.72 | 73.8 |
| ddrnet23 | 0.75 | 21.68 | 11.76 | 78.1 |
| ddrnet23 | 1 | 35.15 | 18.79 | 79.9 |
| ddrnet23_slim | 0.25 | 3.22 | 2.84 | 56.3 |
| ddrnet23_slim | 0.375 | 4.17 | 3.33 | 65.1 |
| ddrnet23_slim | 0.5 | 5.36 | 3.94 | 71.2 |
| ddrnet23_slim | 0.75 | 9.55 | 6.11 | 76.1 |
| ddrnet23_slim | 1 | 15.21 | 8.15 | 77.8 |
| dfine_n | 0.25 | 4.38 | 3.40 | 59.7 |
| dfine_n | 0.375 | 6.59 | 4.61 | 67.7 |
| dfine_n | 0.5 | 9.89 | 6.33 | 72.9 |
| dfine_n | 0.75 | 21.18 | 11.24 | 77.8 |
| dfine_n | 1 | 35.72 | 15.72 | 78.0 |
| dfine_s | 0.25 | 5.86 | 4.51 | 63.3 |
| dfine_s | 0.375 | 9.77 | 6.78 | 71.2 |
| dfine_s | 0.5 | 15.09 | 10.07 | 75.6 |
| dfine_s | 0.75 | 32.74 | 19.37 | 79.9 |
| dfine_s | 1 | 56.11 | 30.45 | 81.1 |
| efficientvit_seg_b0 | 0.25 | 2.47 | 2.68 | 50.8 |
| efficientvit_seg_b0 | 0.375 | 3.32 | 3.04 | 62.4 |
| efficientvit_seg_b0 | 0.5 | 4.49 | 3.63 | 67.7 |
| efficientvit_seg_b0 | 0.75 | 8.58 | 5.52 | 73.6 |
| efficientvit_seg_b0 | 1 | 13.24 | 7.39 | 75.4 |
| efficientvit_seg_b1 | 0.25 | 3.90 | 3.63 | 60.8 |
| efficientvit_seg_b1 | 0.375 | 6.38 | 4.38 | 68.7 |
| efficientvit_seg_b1 | 0.5 | 9.70 | 5.94 | 73.5 |
| efficientvit_seg_b1 | 0.75 | 20.70 | 10.95 | 78.4 |
| efficientvit_seg_b1 | 1 | 33.99 | 16.97 | 80.2 |
| efficientvit_seg_b2 | 0.25 | 5.87 | 4.45 | 62.7 |
| efficientvit_seg_b2 | 0.375 | 10.93 | 6.99 | 71.2 |
| efficientvit_seg_b2 | 0.5 | 18.09 | 9.99 | 75.1 |
| efficientvit_seg_b2 | 0.75 | 40.47 | 19.92 | 79.8 |
| efficientvit_seg_b2 | 1 | 70.49 | 33.61 | 81.8 |
| eomt_dinov3_vits16 | 0.25 | 10.27 | - | 57.4 |
| eomt_dinov3_vits16 | 0.375 | 18.38 | - | 66.7 |
| eomt_dinov3_vits16 | 0.5 | 31.53 | - | 72.2 |
| eomt_dinov3_vits16 | 0.75 | 75.64 | - | 77.6 |
| eomt_dinov3_vits16 | 1 | 152.98 | - | 78.7 |
| gcnet_m | 0.25 | 5.74 | - | 53.3 |
| gcnet_m | 0.375 | 8.13 | - | 64.3 |
| gcnet_m | 0.5 | 11.85 | - | 71.5 |
| gcnet_m | 0.75 | 22.65 | - | 77.1 |
| gcnet_m | 1 | 36.27 | - | 78.8 |
| gcnet_s | 0.25 | 3.38 | - | 52.0 |
| gcnet_s | 0.375 | 4.25 | - | 62.7 |
| gcnet_s | 0.5 | 5.40 | - | 68.7 |
| gcnet_s | 0.75 | 9.52 | - | 74.8 |
| gcnet_s | 1 | 15.02 | - | 76.8 |
| pidnet_l | 0.25 | 7.70 | 4.93 | 56.8 |
| pidnet_l | 0.375 | 11.59 | 7.09 | 65.9 |
| pidnet_l | 0.5 | 18.28 | 10.21 | 73.1 |
| pidnet_l | 0.75 | 35.76 | 18.32 | 79.2 |
| pidnet_l | 1 | 60.09 | 30.95 | 80.8 |
| pidnet_m | 0.25 | 6.11 | 4.24 | 56.5 |
| pidnet_m | 0.375 | 8.94 | 5.84 | 66.1 |
| pidnet_m | 0.5 | 13.60 | 7.99 | 72.1 |
| pidnet_m | 0.75 | 26.91 | 13.66 | 78.2 |
| pidnet_m | 1 | 44.02 | 22.21 | 80.1 |
| pidnet_s | 0.25 | 3.76 | 3.03 | 53.5 |
| pidnet_s | 0.375 | 4.91 | 3.72 | 62.8 |
| pidnet_s | 0.5 | 6.56 | 4.49 | 70.0 |
| pidnet_s | 0.75 | 11.79 | 6.93 | 77.1 |
| pidnet_s | 1 | 19.01 | 9.81 | 78.8 |
| rdrnet_s_simple | 0.25 | 3.18 | - | 54.1 |
| rdrnet_s_simple | 0.375 | 4.10 | - | 63.2 |
| rdrnet_s_simple | 0.5 | 5.22 | - | 69.2 |
| rdrnet_s_simple | 0.75 | 9.24 | - | 74.9 |
| rdrnet_s_simple | 1 | 14.59 | - | 76.6 |
| sctnet_b_seg100 | 0.25 | 4.94 | 3.55 | 61.1 |
| sctnet_b_seg100 | 0.375 | 6.91 | 4.64 | 69.4 |
| sctnet_b_seg100 | 0.5 | 9.70 | 6.17 | 74.6 |
| sctnet_b_seg100 | 0.75 | 18.63 | 10.11 | 79.2 |
| sctnet_b_seg100 | 1 | 29.57 | 15.51 | 80.4 |
| sctnet_b_seg50 | 0.25 | 4.79 | 3.55 | 64.2 |
| sctnet_b_seg50 | 0.375 | 6.76 | 4.67 | 72.4 |
| sctnet_b_seg50 | 0.5 | 9.59 | 6.22 | 76.1 |
| sctnet_b_seg50 | 0.75 | 18.21 | 10.12 | 79.5 |
| sctnet_b_seg50 | 1 | 28.32 | 15.42 | 79.7 |
| sctnet_b_seg75 | 0.25 | 4.87 | 3.55 | 64.4 |
| sctnet_b_seg75 | 0.375 | 6.90 | 4.69 | 72.3 |
| sctnet_b_seg75 | 0.5 | 9.63 | 6.18 | 76.1 |
| sctnet_b_seg75 | 0.75 | 18.64 | 10.13 | 79.7 |
| sctnet_b_seg75 | 1 | 29.08 | 15.42 | 79.9 |
| sctnet_s_seg50 | 0.25 | 3.21 | 2.86 | 59.6 |
| sctnet_s_seg50 | 0.375 | 3.95 | 3.24 | 67.2 |
| sctnet_s_seg50 | 0.5 | 4.94 | 3.78 | 72.6 |
| sctnet_s_seg50 | 0.75 | 8.41 | 5.66 | 76.5 |
| sctnet_s_seg50 | 1 | 12.62 | 7.03 | 76.4 |
| sctnet_s_seg75 | 0.25 | 3.24 | 2.79 | 60.0 |
| sctnet_s_seg75 | 0.375 | 4.00 | 3.24 | 67.5 |
| sctnet_s_seg75 | 0.5 | 5.06 | 3.77 | 72.3 |
| sctnet_s_seg75 | 0.75 | 8.52 | 5.56 | 76.4 |
| sctnet_s_seg75 | 1 | 12.87 | 7.03 | 76.2 |
| segformer_b0 | 0.25 | 5.21 | 3.79 | 55.4 |
| segformer_b0 | 0.375 | 8.65 | 5.73 | 64.8 |
| segformer_b0 | 0.5 | 14.66 | 8.21 | 70.3 |
| segformer_b0 | 0.75 | 44.77 | 17.67 | 74.1 |
| segformer_b0 | 1 | 89.35 | 34.35 | 74.4 |
| segformer_b2 | 0.25 | 13.41 | 8.77 | 64.3 |
| segformer_b2 | 0.375 | 25.19 | 17.20 | 71.8 |
| segformer_b2 | 0.5 | 46.76 | 30.86 | 74.9 |
| segformer_b2 | 0.75 | 150.20 | 70.25 | 79.3 |
| segformer_b2 | 1 | 288.19 | 133.65 | 79.9 |
| yolo26m_sem | 0.25 | 4.78 | 3.99 | 69.0 |
| yolo26m_sem | 0.375 | 7.74 | 5.45 | 75.5 |
| yolo26m_sem | 0.5 | 11.75 | 7.83 | 78.8 |
| yolo26m_sem | 0.75 | 25.09 | 15.10 | 81.5 |
| yolo26m_sem | 1 | 44.15 | 25.34 | 82.0 |
| yolo26n_sem | 0.25 | 2.71 | 2.75 | 57.1 |
| yolo26n_sem | 0.375 | 3.27 | 3.04 | 67.0 |
| yolo26n_sem | 0.5 | 3.88 | 3.55 | 71.5 |
| yolo26n_sem | 0.75 | 6.68 | 5.26 | 76.6 |
| yolo26n_sem | 1 | 9.21 | 6.96 | 78.3 |
| yolo26s_sem | 0.25 | 3.19 | 3.08 | 65.0 |
| yolo26s_sem | 0.375 | 4.47 | 3.79 | 72.7 |
| yolo26s_sem | 0.5 | 5.98 | 4.72 | 76.4 |
| yolo26s_sem | 0.75 | 11.31 | 7.75 | 79.4 |
| yolo26s_sem | 1 | 18.08 | 11.44 | 80.8 |

Equal time: ours against U interpolated at the same ms, and the best baseline at or under the same ms.

| ours | size | dev mIoU | PyTorch ms | U at same ms | best baseline (PyTorch) | TensorRT ms | U at same ms | best baseline (TensorRT) |
|---|---|---|---|---|---|---|---|---|
| ours_U | 384 | 76.2 | 13.52 | 76.2 | yolo26s_sem@0.75 79.4 (11.3 ms) | 9.37 | 76.2 | yolo26s_sem@0.75 79.4 (7.7 ms) |
| ours_U | 416 | 76.9 | 16.54 | 76.9 | yolo26s_sem@0.75 79.4 (11.3 ms) | 10.90 | 76.9 | sctnet_b_seg75@0.75 79.7 (10.1 ms) |
| ours_U | 448 | 77.5 | 18.78 | 77.5 | yolo26s_sem@1 80.8 (18.1 ms) | 12.46 | 77.5 | yolo26s_sem@1 80.8 (11.4 ms) |
| ours_U | 512 | 78.8 | 25.73 | 78.8 | yolo26m_sem@0.75 81.5 (25.1 ms) | 17.35 | 78.8 | yolo26m_sem@0.75 81.5 (15.1 ms) |
| ours_U | 576 | 79.5 | 35.13 | 79.5 | yolo26m_sem@0.75 81.5 (25.1 ms) | 23.24 | 79.5 | yolo26m_sem@0.75 81.5 (15.1 ms) |
| ours_W1 | 384 | 77.0 | 14.02 | 76.3 | yolo26s_sem@0.75 79.4 (11.3 ms) | 10.65 | 76.8 | sctnet_b_seg75@0.75 79.7 (10.1 ms) |
| ours_W1 | 416 | 77.5 | 16.86 | 77.0 | yolo26s_sem@0.75 79.4 (11.3 ms) | 12.35 | 77.5 | yolo26s_sem@1 80.8 (11.4 ms) |
| ours_W1 | 448 | 78.5 | 19.18 | 77.6 | yolo26s_sem@1 80.8 (18.1 ms) | 13.97 | 77.9 | yolo26s_sem@1 80.8 (11.4 ms) |
| ours_W1 | 512 | 79.0 | 26.51 | 78.8 | yolo26m_sem@0.75 81.5 (25.1 ms) | 19.07 | 79.0 | yolo26m_sem@0.75 81.5 (15.1 ms) |
| ours_W1 | 576 | 79.6 | 35.88 | - | yolo26m_sem@0.75 81.5 (25.1 ms) | 25.07 | - | yolo26m_sem@0.75 81.5 (15.1 ms) |
| ours_W2 | 384 | - | 14.74 | 76.5 | yolo26s_sem@0.75 79.4 (11.3 ms) | 11.41 | 77.1 | sctnet_b_seg75@0.75 79.7 (10.1 ms) |
| ours_W2 | 416 | - | 17.75 | 77.2 | yolo26s_sem@0.75 79.4 (11.3 ms) | 13.32 | 77.7 | yolo26s_sem@1 80.8 (11.4 ms) |
| ours_W2 | 448 | - | 20.08 | 77.8 | yolo26s_sem@1 80.8 (18.1 ms) | 14.51 | 78.0 | yolo26s_sem@1 80.8 (11.4 ms) |
| ours_W2 | 512 | - | 27.51 | 78.9 | yolo26m_sem@0.75 81.5 (25.1 ms) | 19.41 | 79.0 | yolo26m_sem@0.75 81.5 (15.1 ms) |
| ours_W2 | 576 | - | 36.70 | - | yolo26m_sem@0.75 81.5 (25.1 ms) | 25.49 | - | yolo26m_sem@1 82.0 (25.3 ms) |

Reading: at every height our models are 2.4 to 3 points below the best baseline at or under the same T4 time, in PyTorch and in TensorRT (YOLO26s/m, SCTNet-B). W1 at equal time over U: +0.7 in PyTorch, +0.2 in TensorRT (one seed each). The dev/val difference does not explain a gap of this size.

## Gate 0b on the T4 (Colab), 2026-12-22, session g0b-s1
Notebook `gate0b_variants_colab.ipynb` from `claude/project-thread-e12h1n` (4d36834), Run all, about 15 min, all 4 parts in CUDA graphs (no eager fallback), 34 CPU tests passed.
Same T4 type as env-s1 (driver 580.82.07, torch 2.14.1+cu130), random weights, PyTorch FP16 only (no TensorRT in this script).
Result: `results/warp_seg/gate0b/gate0_g0b-s1.json`. PIDNet-S full-size anchor 16.9 ms (ref part, GPU still cool) to 19.3 ms (depth part, hot): compare across parts only through the anchor.
Note: ConvNeXt-T W1 at 384 (11.7 ms raw) is faster than ConvNeXt-T U at 384 (14.4 ms raw); not explained yet, to be checked in the script.

## Detail-stem gates, written 2026-12-22 before any HS-multi or HS-Distill result
Network: U with `--stem-scale 2` (`HiResStemNet`, Gate 0b): ViT-S/16 at the height, detail stem and fpn4 decoder at 2x it.
160 epochs, batch 8, seed 0, dev mIoU at the end of training. (13327ae first recorded the two CE gates for a run at
256-384; that run was not submitted because HS-multi had already started at 224-320. This section replaces it.)

- **HS-multi** (job 1177050, running): CE, ViT heights 224 / 256 / 288 / 320. Read only the 320 gate. Its 384 score is
  outside the training heights: information only, as are 224-288.
- **HS-Distill** (Antoine, 2026-12-22; after HS-multi): Task 6 distillation (same teacher cache, T = 2, weight 1), ViT
  heights 256 / 288 / 320 / 384, stem up to 768x1536. Both gates are read; compare with U-Distill, same recipe.

| ViT / stem height | T4 PyTorch ms | win | stop below, HS-multi (CE) | stop below, HS-Distill |
|---|---|---|---|---|
| 320 / 640 | 13.3 | 79.4 (YOLO26s 0.75) | 77.5 | 78.6 |
| 384 / 768 | 19.1 | 80.8 (YOLO26s 1.0) | - | 79.6 |

- Stop values: what our plain network with the same loss (U, U-Distill) scores with about 40% more time, interpolated on
  its env-s1 latency. Between stop and win: not decided by the rule, Antoine's call.
- Win values are baseline scores on official val, ours are on the dev cities: a win is provisional until confirmed on val.
- Times are Gate 0b (one session, random weights), scaled to env-s1 heat.

## Notes after an external review, 2026-12-22
- **Choice of W\***: W1 (the only warp above U at 384 at equal T4 time; W2, W3 and W4 are below U).
- **Why the learned warps lost (likely, not proven).** At height 1024 the density cap is 1, so every warp should become
  uniform; W1 then scores 79.34 against U's 79.50, but W2 77.24, W3 78.20, W4 78.81. This points to weights trained
  worse under a moving warp, not to the warp at test time. Limits: one seed each; 1024 is outside the training heights;
  and the cap is only approached (12 clip rounds: 1% left for W1's prior, more for some densities), W2's real residual
  warp at 1024 was not measured. A clean check is to score W2-W4 with alpha = 0.
- **HS-multi monitoring**: `dev_monitor.jsonl` is scored at ViT 512 / stem 1024, outside its training heights. Ignore it and
  read `dev_eval.json` at 320. Same for HS-Distill from clone 77b8eb9. Later runs monitor at a trained height.
- **ConvNeXt-T W1 faster than U in Gate 0b: still unexplained.** The antialiased resize is not the likely cause: the same
  two front ends give W1 +0.7 ms over U in the detail-stem cases of that session, and +0.5 ms in env-s1.

## Verdict on HS-multi, 2026-12-22
**STOP** at the 320 gate: 74.23 dev against the stop value 77.5 recorded before the run (win 79.4). The 320 gate applies to this
run, since 320 is one of its training heights; only its 384 score (74.76) is information only.
- The detail stem shows no gain: the plain network's fit on 384-576 (27.3 + 8.23 ln h) extrapolates to 74.8 at 320. U was not
  scored or trained at 320, so this is an estimate.
- HS-Distill needs 78.6 at 320 not to stop, i.e. +4.4 over HS-multi. Distillation gave U +0.6 to +1.2 at 384-576.
- One seed; the training heights (224-320) are lower than U's (384-576).

## Our convolutional network (`ConvSegNet`), Gate 1 set 2026-12-22 before any timing
Antoine, 2026-12-22: HS-Distill cancelled (jobs 1177535/1177536, never started); design our own conv net, and time it with the
horizon warp too. Encoders with public ImageNet weights: HGNetV2-B2/B4, RepVGG-A0/A1, ResNet-18d; decoder at 1/8, width 128, 96
where 128 does not pass; U and W1; heights 640 / 768 / 896. Notebook `convnet_gate1_colab.ipynb`, rule in `scripts/convnet_gate1.py`:
- Point A: height >= 640, PyTorch <= 11.3 ms and TensorRT <= 7.75 ms. Point B: height >= 768, <= 18.1 ms and <= 11.4 ms.
- Times are scaled to env-s1 heat by the PIDNet-S full-size anchor (19.28 / 9.83 ms). Both engines must pass.
- Nothing passes: stop. Gate 2 (at most two training runs): A win 79.4, stop < 78.1; B win 80.8, stop < 79.7 (dev mIoU).

### Gate 2 recipe, written 2026-12-23 before any speed result or training
For the network Gate 1 picks: same data, 160 epochs, batch 8, seed 0, CE + Mask2Former predictions (Task 6 cache, T = 2, weight 1),
encoder lr 3e-4, decoder lr 1e-3. Run 1 stops there; run 2 adds `lam_feat` = 0.5 x (1 - cosine) between the encoder's 1/16 and 1/32
features and a frozen DINOv3 ViT-B/16 that sees the same input at no more than 512 high. Features stay only if they add >= 0.5 dev mIoU
at the gate's height. Training heights: the gate's height, 128 below and 128 above (memory test first). Weights 0.5 and 3e-4 are choices, not tuned.
Before any Gate 2 run, after Antoine's review of fa083c2 (2026-12-23): the DINOv3 projections are now clipped together with the network and
their biases have no weight decay; features are released within the step (they held about 0.2 GB, not the encoder's activations, which
backward already frees); one FP32 copy of the logits serves both losses. With W1, DINOv3 sees the stretched image with its plain position
encoding: keep in mind if W1 + features trails U + features.
## ConvSegNet Gate 1 on the T4 (Colab), 2026-12-23, session conv-s1
Notebook `convnet_gate1_colab.ipynb` from `claude/project-thread-e12h1n` (c24e6ec), Run all. The Drive mount failed
(no click within 10 minutes), so it ran with SAVE_TO_DRIVE = False; SESSION COMPLETE printed, no failed part.
PyTorch 11 min, TensorRT about 60 min. Random weights, batch 1, FP16, times corrected for heat through the
PIDNet-S anchor (rule in `scripts/convnet_gate1.py`). JSON files in `results/warp_seg/convnet_gate1/conv-s1/`.
Check: YOLO26s here 11.45 / 7.93 ms (0.75) and 18.13 / 11.79 ms (1.0) against the bars 11.3 / 7.75 and 18.1 / 11.4
from env-s1 (+1 to +3%). TensorRT label agreement >= 0.99 everywhere except conv_U_resnet18d_96@640 (0.987, left out).

Cases that pass both engines (PyTorch / TensorRT ms):
- Point A (>= 640 high, <= 11.3 / 7.75): U repvgg_a0 128 @640 (7.55 / 5.34) and @768 (10.56 / 6.78); U repvgg_a1 128
  @640 (10.55 / 6.54); W1 repvgg_a0 128 @640 (8.16 / 6.43); W1 repvgg_a1 96 @640 (10.80 / 7.65).
- Point B (>= 768 high, <= 18.1 / 11.4): U repvgg_a0 128 @768, @896 (13.41 / 8.33); U repvgg_a1 128 @768 (15.08 / 7.95),
  @896 (17.99 / 10.68); U resnet18d 128 @768 (15.81 / 8.15); W1 repvgg_a0 128 @768 (11.23 / 8.05), @896 (14.14 / 9.82);
  W1 repvgg_a0 96 @768 (10.81 / 8.04); W1 repvgg_a1 128 @768 (15.72 / 9.41); W1 resnet18d 128 @768 (16.14 / 9.59).
- No HGNetV2 encoder passes: B2 is 13.2-13.4 ms PyTorch at 640, B4 17.8-18.1 ms.

### Gate 1 verdict and Gate 2 settings, 2026-12-23, before any training of this network
**PASS, both points** (verdict re-run from the JSON files). By the plan's rule (best ImageNet accuracy among those that pass) the network is
**U, RepVGG-A1, width 128**: top-1 74.5 against 72.4 (RepVGG-A0) and 72.3 (ResNet-18d).
- Point A is read at 640 (10.55 / 6.54 ms), point B at 896 (17.99 / 10.68 ms). 768 is information only.
- One network serves both points, so it trains at 512 / 640 / 768 / 896 (the recipe's "128 below and above", joined for the two heights and
  capped at 896 to save memory). Rest of the recipe unchanged. Runs: C1 (Mask2Former predictions), C2 (C1 + DINOv3 features).
- C2's features stay only if they add >= 0.5 at 640 and at 896. A: win 79.4, stop < 78.1. B: win 80.8, stop < 79.7. The B stop value was
  set as SCTNet-B's score at 768; its own score at 896 is about 79.8, so the value stands.
- The warp (W1) on RepVGG-A1 costs 0.4-0.6 ms (PyTorch) and 1.3-1.5 ms (TensorRT). It misses point A by 0.11 ms in TensorRT (7.86 against
  7.75) and point B at 896, and passes B at 768.
## W1-Distill (static horizon warp + teacher KD), 2026-12-23
Job 1177537, 3090 (node40), 3.55 h, 160 epochs, finished normally. Code e12h1n 77b8eb9 (~/avrh-ws17), teacher cache
as U-Distill, heights 384-576. Dev mIoU (408 frames):

| height | 384 | 416 | 448 | 512 | 576 | 768 | 1024 |
|---|---|---|---|---|---|---|---|
| U-Distill | 77.38 | 77.48 | 78.64 | 79.53 | 80.24 | 80.82 | 80.52 |
| W1-Distill | 78.20 | 78.39 | 79.21 | 80.05 | 80.17 | 80.94 | 80.53 |
| W1-Distill - U-Distill | +0.82 | +0.91 | +0.57 | +0.52 | -0.07 | +0.12 | +0.01 |

At equal T4 time (env-s1, W1 costs +0.5 ms PyTorch / +1.3 ms TensorRT at 384; U-Distill interpolated on U's
times): W1-Distill@384 is +0.8 over U-Distill in PyTorch (14.02 ms) and +0.7 in TensorRT (10.65 ms). One seed.

## Gate 2 queued, 2026-12-23
Clone ~/avrh-ws18 at e12h1n 498670d (sent by bundle: GitHub fetch failed on the gateway). Weights fetched on the
gateway: timm/repvgg_a1.rvgg_in1k, timm/vit_base_patch16_dinov3.lvd1689m. C-smoke 1179638 (U, repvgg_a1, 896,
feature teacher, 60 steps): passed, 89 tests, peak 11.37 GiB allocated / 12.92 reserved, 0.42 s per step at 896.
C1 1179639 (repvgg_a1, 512-896) and C2 1179640 (C1 + ViT-B/16 feature teacher), teacher cache as U-Distill, after the smoke.

### Task 6 decision, 2026-12-23
`distill_gate` at 384: U +1.18, W1 +1.22, both >= 0.5: **distillation is KEPT**. The warp's gain at 384 appears in both pairs of runs
(+0.78 with CE, +0.82 distilled; the pairs share seed 0). The ViT network still misses the envelope: W1-Distill 78.20 at 14.0 ms.
## Next steps after Cityscapes (agreed with Antoine, 2026-12-23; not started)
To do once our model on Cityscapes is settled. Nothing here is queued.
1. Training cost vs YOLO26-sem. Corrected 2026-12-24: the recipe is stored in the released checkpoints (`train_args`):
   start from yolo26{s,m}-seg.pt (Objects365 150 epochs, then COCO), Cityscapes 240 epochs, imgsz 1024, batch 16. So a
   100-epoch run would not measure it, and the pretraining has to be counted too. Our side counts every run of the final
   recipe plus the one-time teacher cache; exploration runs reported apart. Main claim stays accuracy at equal T4 latency.
2. ADE20K as the next dataset. Full retraining from the same public backbone (DINOv3 / RepVGG) with a new 150-class
   head, not a fine-tune of the Cityscapes model. U or C only (the W1 warp is road-specific). Teacher: public
   Mask2Former Swin-L ADE20K weights; the teacher cache must be rebuilt over ~20k images. Cost guess 6-12 h per run on
   a 3090, to be measured by a smoke. Bar: YOLO26-sem ADE20K at 640 px, n-x 38.8 / 45.6 / 47.4 / 49.7 / 51.5 mIoU.
Sources: docs.ultralytics.com/tasks/semantic, docs.ultralytics.com/datasets/semantic/cityscapes (read 2026-12-23).

## Gate 2: C1 result, 2026-12-24
C1 (1179639, U + repvgg_a1 encoder, train heights 512-896, teacher KD as U-Distill, 160 epochs) COMPLETED in 4.39 h on
nodemm05 (3090), peak 10.7 GiB allocated / 12.27 reserved. Dev mIoU (408 frames):

| height | 512 | 640 | 768 | 896 | 1024 |
|---|---|---|---|---|---|
| C1 | 71.52 | 72.31 | 72.26 | 71.94 | 70.64 |
| U-Distill (ViT-S) | 79.53 | - | 80.82 | - | 80.52 |

Reading: about 8 points under U-Distill at 512 and 768, and it peaks at 640. Far below the Gate 2 bars (point A: 640 at
<= 11.3 / 7.75 ms, accuracy of YOLO26s at 0.75, 79.4 val). On conv-s1 timings U repvgg_a1 128 @640 is 10.55 / 6.54 ms,
so the speed is there but not the accuracy. C2 (C1 + ViT-B/16 feature teacher) running since 2026-12-24 08:11 CET.

### C1 verdict and diagnosis, written before the diagnosis is run, 2026-12-24
C1 is under both stop values as scored (640: 72.31 < 78.1; 896: 71.94 < 79.7). Before closing it, one check of the
scoring conditions, because the curve is odd: flat from 640 to 896 and lower at 1024, with the same data and teacher that
give the ViT 79.5-80.8. Hypothesis, not verified: the BatchNorm running averages were measured on zoomed-out frames with
grey padding and on four mixed heights, and do not fit whole frames at one height. The ViT encoder has no BatchNorm.
`scripts/diagnose_run.py` (inference only, weights untouched) scores dev as saved, dev with the statistics re-measured on
200 whole training frames, and 200 other training frames, at 640 and 896; U-Distill at 512 is the reference. Reading:
* re-measured gains >= 2 points: the recipe has a BatchNorm fault. The re-measured scores are still read against the same
  gates; re-measuring is allowed in the final recipe because it only uses training frames.
* no gain, train score near dev: the network underfits. Train far above dev, much more than for U-Distill: it generalises
  badly from its ImageNet weights.
The same check applies to C2.
## C1 diagnosis, 2026-12-24 (ws_diag 1182191, P100 node20, 8 min, clone ~/avrh-ws19 at e12h1n cc9bf20)
Inference only, 200 + 200 training frames, FP32 on the P100 (bf16 off; the 3090 dev_eval.json was bf16).
| run | height | dev | dev_eval.json | dev_rebn | train |
|---|---|---|---|---|---|
| C1 | 640 | 72.27 | 72.31 | 71.92 | 85.64 |
| C1 | 896 | 71.71 | 71.94 (diff 0.23, over the 0.1 check; FP32 vs bf16 is the likely cause) | 72.51 | 87.45 |
| U-Distill | 512 | 79.53 | 79.53 | 79.48 | 88.34 |
Mean losses, epochs 1-10 / middle 10 / last 10: C1 seg 0.356 / 0.103 / 0.083, kd 1.139 / 0.168 / 0.122;
U-Distill seg 0.240 / 0.073 / 0.067, kd 0.827 / 0.102 / 0.086.
C1 per-class IoU at 640, dev / train (U-Distill dev at 512): road 97.7/98.9 (98.0), sidewalk 86.0/91.8 (88.1),
building 92.6/94.3 (93.9), wall 57.4/83.3 (64.4), fence 66.2/82.3 (72.1), pole 55.8/61.6 (62.5), traffic light
67.6/66.8 (71.7), traffic sign 75.1/79.2 (79.6), vegetation 92.2/93.2 (93.4), terrain 61.1/84.0 (68.5), sky 95.1/95.4
(95.7), person 80.4/86.1 (83.0), rider 61.3/71.5 (66.0), car 95.0/96.0 (95.7), truck 41.8/89.4 (51.9), bus 50.4/93.8
(89.2), train 68.0/96.5 (92.8), motorcycle 59.5/83.3 (70.8), bicycle 70.1/79.4 (74.1).
Reading against the pre-registered rule: re-measured BatchNorm changes -0.35 / +0.80, under 2 points, so no BatchNorm
fault. Train is far above dev (13.4 / 15.7 points against 8.8 for U-Distill), so C1 generalises badly from its
ImageNet weights rather than underfitting. The gap sits in the rare large classes: bus 93.8 train vs 50.4 dev (U-Distill
89.2), train 96.5 vs 68.0 (92.8), truck 89.4 vs 41.8, plus wall and terrain.

### What the C1 diagnosis changes, 2026-12-24
The BatchNorm hypothesis is rejected (-0.35 at 640, +0.80 at 896, against a threshold of +2). C1 stays a STOP: even the
re-measured 72.51 at 896 is 7 points under the stop value. Bus, train and truck make 3.9 of the 7.3 points between C1
@640 and U-Distill @512; without that part C1 would still read about 76.2, under 78.1. C1 fits the training frames
(85.6), so a longer training or a stronger weight on the same images is not the obvious remedy; better pretraining or more varied images is.
C2 (DINOv3 features) tests the pretraining side in part, but only on the same Cityscapes images.

## Encoder pretraining, pre-registered before C2 is read, 2026-12-24
Antoine, 2026-12-24: if C2 is bad, pretrain our own encoder directly instead of after Cityscapes. "Bad" = C2 under both
stop values (78.1 at 640, 79.7 at 896). Nothing below is queued.
* P1: RepVGG-A1 from its ImageNet weights copies frozen DINOv3 ViT-B/16 patch features (1/16 and 1/32 maps, 1x1
  projections, targets standardised per channel, smooth L1), no labels, crops 256, batch 512, AdamW 1e-3, 50 epochs, seed 0.
  Images: ImageNet-1k train + COCO train2017 (~1.4 M), the mix and length EdgeCrafter used (arXiv 2603.18739).
  A 600-step smoke first: images/s, data waiting and memory decide whether 50 epochs fit; only the length may change.
* Early check: the epoch-10 weights are fine-tuned with the better recipe of C1 / C2. Gain under 2 points at 640 over that
  run: stop P1. Final: epoch-50 weights, same recipe, read against the unchanged Gate 2 values at 640 and 896.
* Expectation: P1 needs +5.8 over C1 just to reach the stop value at 640 and +7.1 to win. Published gains from better
  pretraining of a small conv net are smaller (DreamTeacher, ResNet-50 on ADE20K: +1.6), so a win from P1 alone is unlikely.
* C1's level is ordinary for its size: PSPNet-ResNet-18 from ImageNet weights is reported at 73.4 val with a short and
  76.3 with a long training, and 77.8 / 79.0 when copying a segmentation teacher's features (arXiv 2604.25530).

### External review of 40883dc, 2026-12-24 (before any P1 run)
Fixed: gradient accumulation (batch 512 = 2 x 256; BatchNorm sees 256), gradients freed before the forward pass, no cosine
in training steps, `expandable_segments`, real bf16 check, archives with odd members and `.tar.gz`, no ImageNet weights
loaded before `--encoder-weights`, a smoke writes no weights. `pack --append` packs a dataset in parts, because raw
ImageNet (~138 GB) may not fit the home quota. Memory: we count 13.5 GiB of saved activations at 512 images (28.4 MB an
image, CPU, bf16) where the review counts 19.2; the split is kept either way and the smoke gives the true peak.
Accepted, network: C1 scores pole 61.6 and traffic light 66.8 on *training* frames, under U-Distill's dev scores (62.5,
71.7). C1 predicts at 1/8, the ViT network at 1/4. Pretraining should not be expected to fix this.
Not proven: a too small receptive field as the cause of the drop above 640. The context block has a global mean besides
the pooling pyramid, so the network does see the whole frame, though coarsely.
A 1/4 skip or a stronger context block is a new network: it needs its own T4 timing first. Room left on conv-s1 (PyTorch /
TensorRT): 0.75 / 1.21 ms at 640, 0.11 / 0.72 ms at 896.

## Gate 2: C2 result and diagnosis, 2026-12-24
C2 (job 1179640, C1 + DINOv3 ViT-B/16 feature teacher): COMPLETED on nodemm05 at 14:13 CET, 6.0 h. Dev mIoU
(`diagnosis/C2_dev_eval.json`), C1 in brackets:

| height | 512 | 640 | 768 | 896 | 1024 |
|---|---|---|---|---|---|
| C2 | 72.24 | 72.87 | 71.95 | 71.35 | 69.56 |
| C1 | (71.52) | (72.31) | (72.26) | (71.94) | (70.64) |

C2 is under both stop values (78.1 at 640, 79.7 at 896), so by the rule above it is "bad": go straight to P1.
The feature teacher adds 0.6 at 512 / 640 and loses 0.3 to 1.1 above.

Diagnosis (ws_diag 1183403, P100 node19, 5 min, FP32, clone ~/avrh-ws19 at cc9bf20; `diagnosis/C2.json`):

| height | dev | dev_eval.json | dev_rebn | train (200 frames) |
|---|---|---|---|---|
| 640 | 72.72 | 72.87 | 72.71 | 85.72 |
| 896 | 71.35 | 71.35 | 71.78 | 87.38 |

The 0.1 agreement check fails at 640 (0.15) and holds at 896; as for C1, FP32 against bf16 is the likely cause, not verified.
Losses, first / middle / last 10 epochs: seg 0.356 / 0.101 / 0.082, kd 1.148 / 0.164 / 0.121, feat 0.231 / 0.117 / 0.109.
Per-class at 640, dev / train: truck 31.8 / 89.3, bus 58.5 / 94.3, train 71.0 / 96.7, wall 55.3 / 83.3,
terrain 64.0 / 84.5, motorcycle 61.2 / 83.8, pole 55.8 / 61.4, traffic light 67.8 / 67.6.
Reading: same picture as C1. Not BatchNorm (re-measured statistics change at most 0.4); a 13-16 point train/dev gap
concentrated in rare large classes. Pole and traffic light stay low on training frames too (the 1/8 output).

### Gate 2 verdict and control run C3, 2026-12-24 (C3 written before any run; waits for Antoine's decision)
Gate 2 is a STOP: both runs are under both stop values. The DINOv3 feature loss is dropped (+0.56 at 640, -0.59 at 896; the
rule asked for +0.5 at both). It copied the features on Cityscapes images only, so it says little about P1.
Doubt about our reading: PIDNet-S also starts from ImageNet weights, is trained on Cityscapes alone, and reaches 77.1 at
768 and 78.8 at 1024 on val, where C1 and C2 get 72.0-72.3 at 768 on dev (dev and val are not the same cities, and PIDNet
trains on all 18 cities). So ImageNet weights do not explain the whole gap; the recipe may. Ours was made for the ViT:
AdamW, 160 epochs, and mostly whole views, which let a conv net learn the layout of the training cities by heart.
C3 = C1 (same network, ImageNet weights, Mask2Former KD, 15 cities, seed 0) with PIDNet's published values
(arXiv 2206.02066): SGD momentum 0.9 lr 0.01 poly 0.9, weight decay 5e-4, 484 epochs, batch 12, crops 1024x1024 at scale 0.5-2.
Not copied: its boundary and hard-pixel losses. `--recipe sgd-crop`. Expected ~14 h on a 3090.
Reading at 640 and 768 against C1: +3 or more = the recipe was a main cause and P1 is fine-tuned with C3's recipe; under +1
= the recipe is not the problem. In between: both matter. C3 is a third run on dev beyond the two of Gate 2: it is a diagnosis,
though its scores are still read against the unchanged gate values.

## C3 control run, P1 smoke, ImageNet pack, 2026-12-24/25 (clone ~/avrh-ws21 at e12h1n f879b49)
C3-smoke (1183655, nodemm05, 4 min): 60 steps, ~0.36 s/step at 640 (steps 50-60), peak 8.86 GiB allocated / 10.09
reserved, 4 s of 26 waiting for data in the first epoch. C3 (1183656, `--recipe sgd-crop`, heights 640:896, teacher KD):
COMPLETED on nodemm05, 103,092 steps in 8.26 h (0.29 s/step), peak 8.86 GiB. Dev mIoU, C1 in brackets:

| height | 512 | 640 | 768 | 896 | 1024 |
|---|---|---|---|---|---|
| C3 | 67.55 | 69.17 | 70.57 | 71.02 | 70.73 |
| C1 | (71.52) | (72.31) | (72.26) | (71.94) | (70.64) |

PIDNet's published recipe on our network is 3.1 under C1 at 640 and 0.9 under at 896; only 1024 is level.
P1-smoke (1183657, nodemm05): FAILED after 80 s, before any training: the job's test run failed in
`tests/test_pretrain.py::test_learns_resumes_and_feeds_the_segmentation_network` (`torch.equal` of a CUDA tensor and a
CPU tensor; the test only fails on a GPU node). No speed numbers yet.
ImageNet-1k (`timm/imagenet-1k-wds`, 1,024 train shards, 154.4 GB): first job 1183658 cancelled (nodecpu04 has 134 GB
free on /tmp); 1183659 on nodecpu10, 1.5 h: 5 shards at quality 80 -> 6,246 images, 0.15 GB, 0.024 GB per 1,000 images,
estimate 30.8 GB for all (under 38, so continued); all shards downloaded in 49 min, packed with `--append` into
`~/avrh_data/pretrain288` in 42 min. Manifest: 1,397,828 images (COCO 118,285 at quality 90 + ImageNet 1,279,543 at
quality 80), 1,626 skipped, 34.78 GB (ImageNet part 30.3 GB). Home 84 GB used, ~16 GB free against the 100 GB cap.

### C3 verdict, 2026-12-25
By the rule written before the run (under +1 = the recipe is not the problem): the recipe is not the problem. C3 is 3.1 under C1
at 640 and 1.7 under at 768. Its low heights suffer more, as expected from crops cut at 0.5-2 times full size, but it does not
beat C1 where it should be at its best either (1024: 70.7 against 70.6). C1's recipe stays.
Three recipes give about 70-73 from ImageNet weights, and the same data gives 78-81 from DINOv3 weights (ViT). This points to
the weights or the encoder itself; P1 separates the two. The dev-against-val difference stays unknown.
P1 early check, made exact before any P1 result: epoch-10 weights, C1's recipe (the feature loss was dropped), and at least
74.87 at 640 (2 over C2, the better run there), else P1 stops.
## P1-smoke2, 2026-12-25 (clone ~/avrh-ws22 at e12h1n 4dcde2d)
P1-smoke2 (1185542, `--max-steps 600`): queued ~2 h for a 3090, started 15:15 on node40, OUT_OF_MEMORY after 4 min 41 s,
before the tests or any training step. Cause: on the 3090 nodes `/tmp` is a tmpfs (RAM, 62 GB), so the script's
`cp -r` of the 34.8 GB pack into `/tmp` is charged to the job's 32 GB memory limit. No speed numbers; P1 not started.
Fix, 2026-12-25: the job now reads the pack from home instead of copying it to /tmp (memory on the 3090 nodes), and the speed test
is the first step of the P1 job itself: under 60 h and 22 GiB it goes on with P1 in the same job, otherwise it stops. It submits
C1-P10 when the epoch-10 weights exist. Dry-run with stand-ins on CPU: refusal, full pass and second start.

## P1 started, 2026-12-25 (clone ~/avrh-ws23 at e12h1n c3e742c)
The pack is now read from home, with no copy into `/tmp`. A CPU job (1186736, nodecpu06) showed that compute nodes can
run `sbatch` (`sbatch --test-only` for a 3090 job accepted), so P1 submits C1-P10 itself.
P1 = 1186738 (nodemm05, started 22:28), resume job 1186739 (`afterany`). Tests 10 passed; speed test (P1-speed,
600 steps): SPEED TEST PASS: 463 images/s, data_wait 0.003, peak 6.89 GiB, 41.9 h for 50 epochs of 1,397,828 images
(so one resume after the 36 h limit). Epoch-10 weights expected ~8.4 h after the start.

## C1-P10: C1 from P1's epoch-10 weights, 2026-12-26 (clone ~/avrh-ws23 at e12h1n c3e742c)
P1 wrote `encoder_e010.pt` and submitted C1-P10 itself (1187799, nodemm05, started 07:24, COMPLETED in 4.4 h, 51,200
steps; C1's settings plus `--encoder-weights .../P1/encoder_e010.pt`). Dev mIoU, C1 (ImageNet weights) in brackets:

| height | 512 | 640 | 768 | 896 | 1024 |
|---|---|---|---|---|---|
| C1-P10 | 73.82 | 73.79 | 73.59 | 73.14 | 70.87 |
| C1 | (71.52) | (72.31) | (72.26) | (71.94) | (70.64) |

+1.48 at 640 over C1, under the 74.87 bar by 1.08. Lowest classes at 640: truck 37.7, pole 55.3, wall 58.1, bus 60.8.
P1 continues (epoch 17 at 14:00 on 26 Dec, heldout cosine 0.630; 419-430 images/s in epochs 16-17 while C1-P10 shared
the node, 461 before).

### P1 early check verdict, 2026-12-26
73.79 at 640 < 74.87: the rule written before the run says P1 stops. Antoine decides. P1 saves every epoch, so a stop can be undone.
Pretraining does help (+1.48 at 640 over C1, the same recipe), but the stop value of Gate 2 is still 4.3 away. A caveat that
we should have written before: epoch 10 of 50 is read while the learning rate is still high, so it understates the final weights.
P1 stopped on the owner's request at 14:06 on 26 Dec: 1186738 cancelled after 15.6 h (17 epochs done; `last.pt` saved
at the end of epoch 17), resume job 1186739 cancelled before it started. Kept: all of `~/avrh_results/warp_seg/pretrain/P1`
(`encoder_e010.pt`, `last.pt`, `log.jsonl`, `speed.txt`) and `~/avrh_data/pretrain288`.

## X1: 20,000 extra Cityscapes images labelled by the teacher (written before the run, 2026-12-26)
Antoine, 2026-12-26: stop P1, then try the extra images. Reason: our conv net fits its 2,567 training frames (~86) but not
the dev cities (~73), so it lacks varied data. Precedent: arXiv 2004.14960, Fast-SCNN 68.6 -> 72.5 on Cityscapes val with
~40,000 teacher-labelled images (here ~20,000, so expect less).
- Images: `leftImg8bit_trainextra` (19,998 images, 23 cities, none of them in dev, val or test), kept as JPEG quality 85 at full size
  (home space is short; 90 was planned, changed before any download).
- Labels: the Task 6 teacher (Mask2Former Swin-L), hard classes at full size (hard beat soft in that paper); ignored where the
  best class scores < 0.5 (absolute, so also where the teacher finds no object) and on our own car's bonnet (mask measured on
  the 15 training cities). The coarse labels of Cityscapes are not used.
- Run X1 = C1-P10 (repvgg_a1, `encoder_e010.pt`, heights 512-896, teacher KD on the real frames, seed 0) plus 6 extra images in
  every batch of 8, half of them class-balanced, and 320 epochs' worth of steps instead of 160 (102,400), because there is
  ~9x more data. Two things change, so X1 does not separate "more data" from "longer".
- Reading, dev cities at 640 (C1-P10: 73.79) and 896, Gate 2 values unchanged: win 79.4 / 80.8, stop < 78.1 / < 79.7.
  At 640: below 76.0 = the conv net line stops (recommendation to Antoine). 76.0 to 78.1 = still a fail of Gate 2, but the
  remaining levers (rest of P1, a 1/4 skip) are worth discussing. A win from X1 alone is unlikely.
- Caveats: the teacher was trained on the dev cities (as for every distilled run here); any claim must say that extra
  Cityscapes images were used, which the baselines did not have (YOLO26 has Objects365 and COCO instead).
- Corrected after Antoine's review of 31b7ba8, before any job: the soft-teacher loss is a mean over the 2 real frames only, so each
  real frame would have had 4x the teacher weight it had in C1-P10. It is now scaled by 2/8: a real frame weighs in X1 what it
  weighed in C1-P10, and the 6 extra images keep 75% of the cross-entropy. Also corrected: the confidence threshold was
  relative and let nearly empty regions through; the bonnet mask sampled dev-city labels; download robustness.
  The first label job prints a check on 100 real training-city frames (share kept, share right, unlabelled share ignored).
- The same review was also fixed in parallel in a1f17a8 (54 tests passed on the cluster, CPU job 1188935). The merge keeps one
  version of the code, d4fe400's, so that the teacher loss is not scaled twice; X1 runs from the merge, not from a1f17a8.

## X1 run, 2026-12-26/27 (clone ~/avrh-ws24 at e12h1n b1d4977)
Chain, each step `afterok` on the one before with `--kill-on-invalid-dep=yes`. xt-fetch went to cpu-high, the earliest
of three `--test-only` start estimates: CPU 01:27 next day, cpu-high 14:48, P100 15:34.

**Fetch, labels and index**
- xt-fetch (1188956, nodecpu01): 41 min, after the owner's login.
  - First size estimate ~5.2 GB; FETCH_OK: 19,997 images, 1 skipped, 4.73 GB.
- xt-label0-2 (1188957-59, P100 node18/19): 1.75 h each, 0.94 s/img, 6.3% of pixels unsure.
  - CHECK on real frames, min_conf 0.5: kept 99.17% of labelled pixels, 98.38% of kept right, 86.95% of unlabelled
    pixels ignored, 6.48% unlabelled outside the bonnet.
- xt-index (1188960): 19,997 images, 11.74% ignored.
  - Class shares (%): road 37.2, sidewalk 5.8, building 19.9, wall 0.7, fence 1.1, pole 1.2, light 0.16, sign 0.58,
    vegetation 18.2, terrain 1.8, sky 5.0, person 0.38, rider 0.06, car 7.2, truck 0.15, bus 0.18, train 0.11,
    motorcycle 0.04, bicycle 0.17.
  - Images with >= 2,000 pixels: truck 1,237, bus 1,023, train 705, motorcycle 1,047.

**Training**
- X1-smoke (1188961, nodemm01): 300 steps in 89 s, data_wait_s 0.89 of elapsed_s 88.7 (1%), peak 10.7 GiB.
- X1 (1188962, nodemm01): COMPLETED, 102,400 steps in 8.8 h, ~97 s per epoch of which ~1 s waiting for data.
Dev mIoU, C1-P10 in brackets:

| height | 512 | 640 | 768 | 896 | 1024 |
|---|---|---|---|---|---|
| X1 | 75.40 | 76.30 | 77.44 | 77.48 | 75.23 |
| C1-P10 | (73.82) | (73.79) | (73.59) | (73.14) | (70.87) |

**Reading** (pre-registered rule above)
- 640: 76.30 is in the 76.0-78.1 band, so Gate 2 still fails (stop < 78.1). The remaining levers are worth discussing.
- 896: 77.48, under its stop value of 79.7.
- Against C1-P10: +2.5 at 640 and +4.3 at 896. Two things changed at once: the extra data, and twice the steps.
- At 640 per class (C1-P10 in brackets): bus 73.8 (60.8), train 89.5 (79.6), truck 44.4 (37.7), terrain 68.8 (62.4),
  pole 56.7 (55.3).

### X1 verdict, 2026-12-29
Gate 2 is failed at both points: 76.30 at 640 (stop < 78.1, win 79.4) and 77.48 at 896 (stop < 79.7, win 80.8), one seed. The best
convolutional run so far, and the first one that gets better up to 896 (C1-P10 was best at 512). Still 3.1 and 3.3 under the wins.
Next, for information and written before it is run: `diagnose_run.sh` on X1 (P100, no training). If X1 still fits the training
frames far better than dev (C1 at 640: 85.6 against 72.3), generalisation is still the limit and the rest of P1 is the lever;
if both have come close, the network itself is the limit and the 1/4 skip (T4 timing first) is the lever.
### X1 diagnosis, 2026-12-29 (1201629, P100 node47, 4.6 min; ws24 b1d4977)
FP32. Train is 200 frames of the 15 train cities; dev_rebn re-estimates BatchNorm on 200 frames.

| height | dev | dev_rebn | train | dev_eval (bf16) |
|---|---|---|---|---|
| 640 | 76.23 | 76.96 | 84.14 | 76.30 |
| 896 | 77.46 | 77.18 | 85.68 | 77.48 |

- Train minus dev at 640: 7.9 (C2: 13.0). The extra images narrowed the gap mostly by raising dev; train fell 1.6.
- Losses (first / middle / last 10 epochs): seg 0.313 / 0.091 / 0.075, kd 0.248 / 0.049 / 0.037.
- Largest dev/train gaps at 640: truck 44.1/85.9, bus 73.3/93.0, wall 59.7/78.9, motorcycle 64.1/82.0, terrain 68.6/82.1.
- Files: `diagnosis/X1.json`, `diagnosis/X1_dev_eval.json`.

### What the X1 diagnosis says, 2026-12-29
By the rule above the result is mixed. X1's train-dev gap (7.9 at 640) is now smaller than U-Distill's (8.8 at 512), and it no longer
fits the training frames as well (84.1 against 88.3). At 896 its thin classes match U-Distill's at 512 on dev; what is left is
truck, bus and train. At 640 it lacks on both sides (1.5 points in thin and small classes, 1.7 in rare large ones), so a 1/4 skip that
brought those classes to the ViT's level would give ~77.8, still under the stop value, and it would bring nothing at 896.

An observation made after the result, so it changes no gate: truck scores 43-52 on dev for X1 and for the ViT, but 84-87 on val for
YOLO26s and SCTNet-B. Without truck, X1 at 896 has 79.4 on dev, YOLO26s at 1024 has 80.6 on val. Our gates compare dev
scores with val scores, and that yardstick has never been checked.

## Dev calibration (written before it is run; waits for Antoine, it reads val)
`scripts/calibrate_dev.py` scores three RETIRED networks once on official val: U-Distill (512, 768), C1 and C2 (640, 896). X1 and
C1-P10 are refused by the code; the candidate's val read stays Gate 3. Offset = mean of val - dev over C1 and C2 at each height
(U-Distill for information). X1's expected val score = its dev score + offset.
- Expected val < 78.1 at 640 and < 79.7 at 896: the conv net line stops (recommendation).
- At or over one of them: it goes on, and the next lever is chosen at that point. The win values stay 79.4 and 80.8.
- If C1's and C2's offsets differ by more than 1.5 at the same height, the calibration is too noisy to use: gates stay as they are.
- Limits: two networks of the same family, one seed each; C1 is weaker than X1 on exactly the classes in question.

### Dev calibration on official val, 2026-12-29 (1201876, P100 node46, 5.3 min; ws24 70deb6a)
Antoine approved one read of official val (frankfurt, lindau, munster; 500 frames) with the retired runs U-Distill, C1
and C2 only; X1 and C1-P10 are not read. File: `diagnosis/dev_calibration.json`.

| run | height | val | dev | val - dev | truck val / dev | bus val / dev | val - dev without truck |
|---|---|---|---|---|---|---|---|
| U-Distill | 512 | 79.82 | 79.53 | +0.29 | 81.3 / 51.9 | 90.8 / 89.2 | -1.33 |
| U-Distill | 768 | 81.86 | 80.82 | +1.04 | 84.0 / 53.3 | 92.0 / 89.8 | -0.61 |
| C1 | 640 | 75.56 | 72.31 | +3.25 | 82.4 / 40.5 | 85.2 / 51.9 | +1.10 |
| C1 | 896 | 76.43 | 71.94 | +4.49 | 69.9 / 24.0 | 84.4 / 47.6 | +2.18 |
| C2 | 640 | 75.33 | 72.87 | +2.46 | 76.5 / 32.7 | 81.4 / 58.1 | +0.16 |
| C2 | 896 | 76.06 | 71.35 | +4.71 | 70.4 / 19.4 | 79.8 / 47.9 | +2.14 |

- Val is higher than dev in every row, by +0.3 to +4.7. The conv nets gain more than the ViT network, and more at 896.
- Most of the gap comes from truck, and for the conv nets also from bus: dev has few of them, and the conv nets miss them
  on dev.
- Fence, rider and traffic light go the other way (lower on val).

**Rule applied to X1 (X1 itself not read on val).** C1's and C2's offsets differ by 0.79 at 640 and 0.22 at 896 (limit 1.5), so the
calibration is usable. Mean offset +2.86 and +4.60: expected val of X1 = 79.2 at 640 (stop 78.1) and 82.1 at 896 (stop 79.7).
Verdict by the rule: the conv net line goes on. No gate is changed and nothing is won.
**The two expected values are too high, seen after the result.** Applied class by class, the same offsets put X1's bus at 102 (640) and
108 (896) and its train at 105 (896): C1 and C2 had far more to regain on large vehicles than X1. Three other readings, all post hoc:
large vehicles (truck, bus, train) set to the better val score of C1/C2: 77.0 / 78.2; set to the better of those and the ViT: 77.9 / 79.7;
the ViT's offset for every class: 76.6 / 78.5. Realistic range: 76.6-77.9 at 640, 78.2-79.7 at 896, so at or under the stops and
roughly 1.5-3 (640) and 1-2.5 (896) under the wins.

## T4 profile of the network (session prof-s1, 2026-12-29; `convnet_profile/prof-s1/report.txt`)
Random weights, trained shape, PyTorch FP16 with CUDA graphs and TensorRT FP16, heat-corrected with PIDNet-S.
- No waste found. BatchNorm costs nothing (merged). PyTorch at 640 / 896: encoder 74 / 78%, full-size input + output 17 / 13%, rest
  (context, decoder, classes) 9%. In TensorRT the input + output is 34 / 27% (enlarging the class maps 1.0-1.1 ms, arg-max 0.6-0.7 ms).
- Input and output are paid by the baselines too: choosing the class at half size saves 0.7 ms PyTorch / 1.1-1.2 ms TensorRT, but would
  have to be given to every model. Not a relative gain.
- Last encoder stage at 512 channels: -0.2 / -0.4 ms PyTorch (640 / 896). Decoder width 96: 0.0 / -0.25 ms. Small.
- 1/4 skip: +1.2 / +2.0 ms PyTorch: 11.8 and 19.8 ms, over both bars (11.3, 18.1). Ruled out in this form.
- One more stage-2 layer (1/16) costs ~0.28 / 0.49 ms PyTorch, 0.17 / 0.29 TensorRT: room for 2-3 layers at 640, none to one at 896.
- Heights: 704 costs 11.67 ms, 736 already 13.88. 704 is the best size near bar A, but is 0.37 ms over it.
### Next run, written before it is launched (waits for Antoine)
P1 resumed from `last.pt` (epoch 17) to epoch 50, then X2 = X1 with `encoder_e050.pt` instead of `encoder_e010.pt`, nothing else changed.
Reason: free on the T4, and at epoch 10 the learning rate was still ~93% of its peak, so those weights were far from settled.
- Gates unchanged (dev, 640 / 896): win 79.4 / 80.8, stop < 78.1 / < 79.7. The calibration informs the discussion, not the gates.
- X2 - X1 >= +1.0 at 640 or at 896: longer pretraining pays, X2 replaces X1. Under +1.0 at both: this network is at its limit with
  this recipe, and the next step is another network shape, not more training. One seed each, so smaller differences say nothing.
## T4 profile of the conv network, session prof-s1, 2026-12-29
The notebook `notebooks/convnet_profile_colab.ipynb` (e8e7ed5) ran on Colab T4, with Antoine running it. The JSON files
come from Drive `avrh_convnet_profile/prof-s1` and are in `convnet_profile/prof-s1/`, with `report.txt` (output of
`--report`).

Base network (X1's), PyTorch / TensorRT ms:

| part | 640 | 896 |
|---|---|---|
| total | 10.54 / 6.61 | 18.13 / 10.47 |
| input resize and norm | 0.55 / 0.55 | 0.91 / 0.92 |
| stem and stages 0-1 | 3.33 / 1.13 | 6.57 / 2.18 |
| stage 2 (1/16) | 3.90 / 2.36 | 6.86 / 4.04 |
| stage 3 and context | 0.68 / 0.32 | 1.14 / 0.59 |
| decoder and cls | 0.79 / 0.34 | 1.27 / 0.65 |
| output: upsample to 1024x2048 and argmax | 1.28 / 1.06 | 1.37 / 1.16 |

- TensorRT also lists 0.72-0.75 ms as "other" (not tied to a part).
- Variants against base, PyTorch / TensorRT ms:

| variant | 640 | 896 |
|---|---|---|
| halfout | -0.65 / -1.22 | -0.68 / -1.14 |
| last512 | -0.18 / -0.22 | -0.40 / -0.24 |
| last256 | -0.08 / -0.19 | -0.55 / -0.43 |
| dec96 | +0.01 / -0.12 | -0.25 / -0.13 |
| skip4 | +1.24 / +0.44 | +2.03 / +1.06 |

- By height (PyTorch), 704 is cheap for its size (11.67 ms, against 13.88 at 736).

(In the T4 profile table made on the laptop, TensorRT "other" 0.72-0.75 ms is almost all the arg-max: it belongs to the output step.)

## P1 resumed, then X2 (submitted 29 Dec 2026, 21:50 CET)

- Checks before submitting:
  - last.pt holds epoch 17, step 46342, with P1's config (read by CPU job 1202729).
  - check_submitted holds 1187799 (C1-P10), so C1-P10 is not submitted again.
  - Home uses 96.6 GB (90.0 GiB): 3.35 GB free if the cap is 100 GB, 10 GiB if it is 100 GiB.
- 1202734, P1: from ~/avrh-ws23 at c3e742c, same variables as 1186738. It resumes after epoch 17, with 33 epochs (about 30 h) left.
- 1202735: P1 resume, afterany:1202734.
- 1202736, X2: afterok:1202735, from ~/avrh-ws24 at 70deb6a. It uses X1's variables except NAME=X2 and --encoder-weights P1/encoder_e050.pt. It scores dev only, no official val.

### X2 result (1 Jan 2027)

- 1202734 (P1) COMPLETED 31 Dec 22:31 CET: epoch 50, heldout cosine 0.655.
- 1202735 (resume) COMPLETED in 2 s, with nothing left to do.
- 1202736 (X2) COMPLETED 1 Jan 11:31 CET, after 9 h 00 min on nodemm05.
- Dev only: results/warp_seg/diagnosis/X2_dev_eval.json.

| height | X1 | X2 | X2 - X1 |
|---|---|---|---|
| 512 | 75.40 | 76.74 | +1.34 |
| 640 | 76.30 | 77.64 | +1.33 |
| 768 | 77.44 | 78.81 | +1.38 |
| 896 | 77.48 | 79.14 | +1.66 |
| 1024 | 75.23 | 77.07 | +1.84 |

- Truck X1 / X2: 44.4 / 51.6 at 640, 43.0 / 56.0 at 896.
- Bus X1 / X2: 73.8 / 83.2 at 640, 74.2 / 82.3 at 896.
- Train X1 / X2: 84.6 / 91.8 at 896.
- Terrain is the only class that drops by more than 1 point: -1.4 at both sizes.

**Reading of X2 by the rules written before it.** X2 - X1 = +1.33 at 640 and +1.66 at 896, both >= 1.0: longer pretraining pays and X2
replaces X1. Gate 2 still fails on dev: 0.46 and 0.56 under the stops (78.1 / 79.7), 1.76 and 1.66 under the wins (79.4 / 80.8).
Of the gain, truck + bus + train give 0.95 of 1.33 at 640 and 1.49 of 1.66 at 896; the 16 other classes average +0.45 and +0.2.
Post hoc range for X2 on val, same readings as for X1 (not read): 77.4-78.3 at 640, 78.4-80.2 at 896. No longer clearly under the
stops, still under the wins. One seed.
### X2 diagnosis, rule written before it is run (P100, no training, dev + training frames only)
Heights 640, 704, 864, 896. X1 had train 84.1 / dev 76.2 at 640 and 85.7 / 77.5 at 896 (gap 7.9 and 8.2).
- Train score up by >= 1 and gap still >= 7: generalisation is still the limit -> more pretraining or data, same network.
- Train score up by < 0.5 and gap smaller than X1's by >= 0.8: the network is too small -> 2 more stage-2 layers, point B moved to 864.
- Anything else: undecided, both are discussed.
### X2 diagnosis (1 Jan 2027, job 1216276, P100, 10 min 27 s)

- Training and dev frames only: 200 train frames, 408 dev frames, BatchNorm re-measured on 200 frames. No official val.
- File: results/warp_seg/diagnosis/X2.json.

| height | X1 dev / train / rebn | X2 dev / train / rebn | X2 train - dev |
|---|---|---|---|
| 640 | 76.23 / 84.14 / 76.96 | 77.63 / 84.49 / 78.16 | 6.86 (X1 7.91) |
| 704 | - | 78.52 / 85.21 / 78.42 | 6.69 |
| 864 | - | 79.13 / 85.99 / 78.72 | 6.86 |
| 896 | 77.46 / 85.68 / 77.18 | 79.14 / 86.09 / 78.56 | 6.95 (X1 8.22) |

- The encoder gain shows up on dev (+1.4 / +1.7), not on train (+0.35 / +0.41), so the train-dev gap narrowed by about 1 to 1.3 points.
- Truck dev / train, X1 to X2: 44.1 / 85.9 to 52.1 / 87.6 at 640, and 42.6 / 85.6 to 55.9 / 87.9 at 896.

**Reading by the rule written before the run.** Train score up by 0.35 / 0.41 (< 0.5) and the gap 1.05 / 1.27 smaller (>= 0.8): the rule's
second case, "the network is too small": 2 more stage-2 layers, point B at 864. Limits: the gap is still ~7, so generalisation has not
stopped mattering, and X1 and X2 had the same number of steps, so an equal train score could also mean equal training time.
**Distance to the baselines at equal T4 time** (straight line between YOLO26n@1 9.21 ms / 78.3, YOLO26s@0.75 11.31 / 79.4, YOLO26s@1
18.08 / 80.8; X2 dev against their val; times from prof-s1): 640 10.6 ms -1.4; 704 11.67 ms -0.95; 768 15.2 ms -1.4; 864 16.9 ms -1.4; 896
17.6 ms -1.6. 704 is the closest size, found after the result; it is 0.37 ms over bar A, so point A moves there only if Antoine says so.
"Best baseline no slower than us" (79.4 up to 18 ms) would flatter 864 (-0.3): not used, a YOLO26s between 768 and 1024 would fill that step.
Criterion 2 of the plan asks for +1.0 above the baselines on val, not a tie: the wins 79.4 / 80.8 are the entry ticket to Gate 3.

## Next run, written before it is launched: P2 then X3 (waits for Antoine)
- P2: encoder `repvgg_a1_d2` = RepVGG-A1 with 2 more stage-2 blocks (16 instead of 14). Starts from P1's `last.pt` (epoch 50, encoder and
  projections); the new blocks start as the identity, so the held-out cosine before the first step must be >= 0.645 (P1: 0.655), else the
  job stops. 30 more epochs, same data and teacher, peak learning rate 5e-4 (P1: 1e-3), 1 warm-up epoch.
- X3 = X2's settings with that encoder, plus an average of the weights (decay 0.9998). Training itself does not see the average. Both versions
  are scored; the AVERAGED one is X3's score (fixed here, not picked afterwards).
- Three things change (size, more pretraining, averaging); only averaging can be separated, from the two files of the same run.
- Reading on dev, against X2 (640: 77.64, 704: 78.52, 864: 79.13). Point A stays 640 and its bars stay 79.4 / stop < 78.1. 864 replaces 896 as
  point B (same score, less time; chosen on dev after X2, before X3), bars unchanged: 80.8 / stop < 79.7.
  - >= +1.0 at 640 or 864: kept, X3 is the new base, next step discussed with the final training on all 18 cities.
  - < +0.5 at both: two layers and more epochs of the same images are not the way; X2 stays and only data or the final training is left.
  - Between: kept only if the T4 time holds the limits.
- T4 time, estimated ~11.1-11.2 ms PyTorch at 640 and ~17.9 at 864 (limits 11.3 and 18.1): to be measured before any claim.
- Antoine, 2027-01-01: go for P2 and X3. Then, in this order: (1) if X3 gets close, retrain YOLO26s with our images and teacher, before any val
  read; (2) a wider network, shaped by what the smaller runs taught; (3) a Pareto point on native-size frames, maybe with active vision,
  since the time budget is larger there (~24 ms, baselines ~81.3).
- Corrected before launch, found in my own re-read: P2 would have replayed the image order and crops of P1's first 30 epochs (the generator is
  seeded by epoch number). It now goes on counting from epoch 50. The warm start also refuses a run with another image set or crop size.

## Second look (active vision) on X2, written before it is run (waits for Antoine; P100, dev cities, no training)
`scripts/second_look.py`: whole frame at 640, then part of it again closer up (scale of 896 or 1024). `gain` = against X2 simply run on a larger
input for the same estimated T4 time. Ceilings: `tiles_K` (perfect choice of K of 16 tiles, uses the labels) and `pixel_oracle`.
- `band` or `band_mean` gains >= +0.5 without any training: build and train the two-look network.
- Else `tiles_4` or `band_ctx` gains >= +1.0: there is something to win; a trained version gets a design and its own gate.
- Else, both under +1.0 even with a perfect choice: a second look at this budget is dropped, native size is left to a wider network.
- Limits: bands were placed from an earlier result on the same dev cities; X2 never trained at 1024 (it loses 2 points there); times are
  straight-line estimates and leave out the cost of cutting and pasting; the tile choice uses labels, so no method reaches it.

### P2/X3: corrected after Antoine's review of 0bc9295, before launch
- The averaging test compared runs bit for bit on the GPU, where that does not hold: it would have ended X3 before its first step. Now on CPU.
- X3's own heights 704 and 864 are scored by default. `diagnose_run` and `second_look` can read the averaged weights.
- A later warm start from an already deeper encoder no longer resets its trained blocks, and epochs are counted over the whole chain.
- New blocks are measured on 2,048 training images (cropped and jittered), not on the held-out ones. The start check stays >= 0.645.
- The pretraining job refuses `CHECK_TEACHER` together with another encoder.
- Found on a cluster CPU node (E5-2643 v4, torch 2.14.1): the CPU backward pass of RepVGG in the channels-last layout crashes, so the new warm-start
  test could have ended P2 before it started. That layout is now used on the GPU only; the GPU path is unchanged.
- Antoine, 2027-01-01 (22:39): P2 and X3 unchanged; the Muon optimizer instead of AdamW is agreed as a later try for the pretraining. Reusing
  X2's deep layers across video frames is tested in another thread.

### X2 second look (1 Jan 2027, job 1216469, P100, 3 min 43 s)

- Setup: dev frames only (408), X2 weights.pt, no training, code at 21aaedb.
- The whole frame is seen at 640, then a closer second look at the scale of 896 or 1024.
- Times are estimates from prof-s1.
- `plain` is the same network run on a larger input at the same estimated time.
- File: results/warp_seg/diagnosis/X2_second_look.json.

| variant | est. ms | mIoU | plain | gain |
|---|---|---|---|---|
| plain@640 | 10.62 | 77.63 | 77.63 | +0.00 |
| plain@704 | 11.67 | 78.52 | 78.52 | +0.00 |
| plain@768 | 15.18 | 78.74 | 78.74 | +0.00 |
| plain@864 | 16.93 | 79.13 | 79.13 | +0.00 |
| plain@896 | 17.65 | 79.14 | 79.14 | +0.00 |
| plain@1024 | 22.60 | 77.01 | 79.14 | -2.12 |
| band:288-544@896 | 14.21 | 76.89 | 78.68 | -1.79 |
| band_mean:288-544@896 | 14.21 | 78.27 | 78.68 | -0.41 |
| band_ctx:288-544@896 | 14.21 | 78.92 | 78.68 | +0.25 |
| band:160-672@896 | 17.80 | 78.78 | 79.14 | -0.36 |
| band_mean:160-672@896 | 17.80 | 79.17 | 79.14 | +0.03 |
| band_ctx:160-672@896 | 17.80 | 79.29 | 79.14 | +0.15 |
| band:288-544@1024 | 15.31 | 76.73 | 78.76 | -2.04 |
| band_mean:288-544@1024 | 15.31 | 78.41 | 78.76 | -0.35 |
| band_ctx:288-544@1024 | 15.31 | 78.07 | 78.76 | -0.69 |
| band:160-672@1024 | 19.99 | 77.96 | 79.14 | -1.18 |
| band_mean:160-672@1024 | 19.99 | 79.10 | 79.14 | -0.04 |
| band_ctx:160-672@1024 | 19.99 | 77.83 | 79.14 | -1.31 |
| pixel_oracle:@896 | 24.97 | 83.21 | 79.14 | +4.07 |
| tiles_2:@896 | 12.41 | 79.88 | 78.56 | +1.32 |
| tiles_4:@896 | 14.21 | 80.44 | 78.68 | +1.76 |
| tiles_8:@896 | 17.80 | 80.73 | 79.14 | +1.59 |
| pixel_oracle:@1024 | 29.37 | 83.74 | 79.14 | +4.61 |
| tiles_2:@1024 | 12.96 | 79.87 | 78.60 | +1.27 |
| tiles_4:@1024 | 15.31 | 80.50 | 78.76 | +1.73 |
| tiles_8:@1024 | 19.99 | 80.79 | 79.14 | +1.65 |

Reading by the rule above: no `band`/`band_mean` gains +0.5, so nothing is built as it stands. `tiles_4` passes +1.0 (+1.76 / +1.73), so a trained
version may be designed. But `tiles_K` chooses with the labels: part of that gain is luck, and 0.57 of its 2.81 points over plain@640 are truck alone.

### Second look, part 2: written before it is run (waits for Antoine; same job, P100, dev cities, no training)
New variants in `scripts/second_look.py`: `noise_K` (label-made choice, the second look is only the mirrored frame at 640: measures the luck),
`unsure_K` (the K tiles where the first look is least sure, no labels), `unsure_cut_K` and `unsure_cut_mean_K` (same tiles really cut out, 128 px around).
- Luck = noise_4 - plain@640. It is a low estimate: two looks at different scales differ more than a frame and its mirror.
- An `unsure_cut_4` or `unsure_cut_mean_4` gain >= +0.5: design and train the two-look network with this choice of tiles.
- Else, `tiles_4` gain minus luck >= +1.0 (at 896): there is room but the choice or the crops must be learned; design only, after X3.
- Else: the second look on X2 is dropped, native size is left to a wider network.
## P2 and X3 submitted (1 Jan 2027, 22:22 CET)

- Code: ~/avrh-ws25 at 21aaedb (e12h1n; contains b5bc58d).
- Checks before submitting:
  - P1 log ends at epoch 50 (cosine 0.6552); last.pt was written 1.5 s after encoder_e050.pt.
  - Home uses 97.09 GB: 2.9 GB free if the cap is 100 GB.
- 1216479: P2, EPOCHS=30, EXTRA as the owner wrote it, CHECK_TEACHER unset.
- 1216480: P2 resume, afterany:1216479.
- 1216481: X3, afterok:1216480, --kill-on-invalid-dep=yes.
  - X2's variables, with REPO=ws25, NAME=X3, EVAL_HEIGHTS=512:640:704:768:864:896:1024.
  - EXTRA adds --encoder repvgg_a1_d2, --encoder-weights P2/encoder_e030.pt and --ema 0.9998.
  - Dev only.
