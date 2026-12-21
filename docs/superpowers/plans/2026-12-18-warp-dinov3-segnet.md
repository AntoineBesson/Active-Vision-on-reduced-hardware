# Warp-Native Single-Pass Segmentation (`WarpDINOv3SegNet`) — Multi-Session Plan

> **For future sessions (human or agentic):** This document is the single source of truth for the next phase of `Active-Vision-on-reduced-hardware`. Read this before writing code or submitting cluster/Colab jobs. All prior Methods 1–6 results are frozen and must not be modified.

**Date:** 2026-12-18 (revised after Opus review + independent verification; second-pass review fixes: multi-height training, distillation before the `val` read, numeric Gate 1, one pre-registered operating point, D-FINE-seg claim rule)  
**Branch:** `warp-dinov3-segnet` (currently cut from `main` at `6f27228`; **merge PR #15 into `main`, then merge/rebase `main` into this branch before Task 2**).  
**Status:** Design & T4 hardware microbenchmark complete; plan revised and verified; implementation not yet started.

---

## 1. Why We Are Pivoting Here (Full Repo Context & 2026-12-18 Audit)

1. **Frozen CNNs on a T4 hit a structural wall (Methods 1–6 verified clean, no sabotage):**
   - Methods 2–6 proved that a strictly frozen black-box wrapper around ultra-fast real-time CNNs (`PIDNet-S`, `BiSeNetV2`) cannot beat full-frame downscaling on 19-class mIoU on a T4 GPU, even at zero wrapper overhead.
   - Root causes:
     - (a) Global average pooling (`PAPPM` / `CEBlock`) collapses on isolated crops and strong warps (`α > 0.25`);
     - (b) Full-frame `PIDNet-S` at `s = 0.75` is already `13.0 ms` e2e (unfused BN) on a T4, leaving almost no latency headroom;
     - (c) In Method 5 Phase 2 (`results/method5/README.md`), Gate A stopped the per-frame policies (`B`, `S`, `U`) on cost (`1.45–1.7 ms`, mostly building float64 maps), **and** the static prior `P` continued through Stage B/C and failed on `val` (no finalist CI above `0`, with the warp's own in-sample gain only `+0.05` to `+0.8` pts). The lesson is that the frozen warp gain itself is small, not only that the per-frame step was slow.
2. **Postponed draft branches (Methods 7–11 — do not treat Methods 1–6 as the entire history):**
   - **PR #10** (`claude/project-thread-pbd01q`, draft): larger frozen models (`SegFormer` curve on T4) and **Method 10** (slow-branch reuse, renamed from Method 9 on 2026-11-24 per `results/method10/TRIES.md`; the only method to pass Gate 1 on `PIDNet-S`, with Phase 2 still open).
   - **PR #13** (`claude/project-thread-7qe7zd`, draft): **Methods 7, 8, and 9** (guided upsampling, per-frame scale oracle, and Method 9 scale selector in `results/method9/`).
   - **PR #14** (`claude/project-thread-9jstfg`, draft): **Method 11** (warp fine-tuning, passed Gate 0; also staged `~/avrh_data/cityscapes_train.zip` on the cluster).
   - Methods 7–11 are **postponed** while we investigate a warp-native ViT hybrid (`WarpDINOv3SegNet`), not discarded.
   - **PR #15** (`claude/project-thread-akonp4`, draft): fixes for the 2026-12-18 audit bugs (including `tradeoff.py` frontier handling, `oracle.py` void masking, symmetric full-frame pricing `fullframe_ref(price="same_parts")` in `scripts/method3.py` + `results/objects/README.md`, and the B-12 guard in `scripts/objects.py` refusing `val`'s default `panoptic_video` RGB IDs unless loaded with `annotation_subdir: panoptic_inst` and `id_rule: divisor`). Task 0 merges PR #15 rather than re-implementing it.
3. **Goal for this phase:**
   - Move from a frozen black-box harness to a **trainable, single-pass, warp-native segmentation model** co-designed for a **Tesla T4** (`sm_75`), aiming to test (i) whether **learned 1D warping + continuous scene-coordinate RoPE** beats a **latency-matched uniform control `U`** of the same backbone, and (ii) whether the resulting T4-native model pushes the project's **full-frame T4 curve envelope** (measured on official Cityscapes `val`, Cityscapes-VPS `val`, and `results/objects/` moving-object recall).
   - **Realistic accuracy expectations:** LightlyTrain's `78.6 mIoU` for `dinov3/vits16-eomt` is measured at **`1024×1024` input** (`~4,096` tokens/window, `53.8 ms` on T4), not at `384×768` (`1,152` tokens) or `512×1024` (`2,048` tokens). Expect uniform **`U-512` to land around `~72–76 mIoU`** on official Cityscapes `val` before warping or distillation; reaching **`80+ mIoU`** at `< 20 ms` on a T4 is an **aspirational stretch** (literature `83–84` numbers come from ViT-L or full-resolution inputs), **not** a pass/fail floor.
   - **Mandatory attribution rule:** Any write-up must **separate the two sources of gain** side by side:
     1. **Backbone pretraining / architecture gain:** `U` vs. `PIDNet-S`, `BiSeNetV2`, and `D-FINE-seg` full-frame curves at equal T4 latency.
     2. **Active-vision warp gain:** `W1` (static prior) and `W2` (learned warp) minus latency-matched `U`.
   - **Explicit non-goals for now:** Multi-pass sequential glimpses (cannot run in one pass) and `CanViT` (saved for a later research internship).
4. **Measured T4 Roofline Proof (`notebooks/t4_arch_microbench_colab.ipynb`, run 2026-12-18, `QUICK=False`, `FUSE_BN=True`, 100% FP16 CUDA-graph capture):**
   - **Dense `3×3` conv beats FLOP-matched `MBConv 4×` by `3.0–3.2×` on T4:** at `128×256, C=64`, dense `3×3` (`2.42 GF`) took **`0.220 ms`** (`11.0 TFLOP/s`) vs. `MBConv 4×` (`2.30 GF`) at **`0.702 ms`** (`3.3 TFLOP/s`); at `C=128`, **`0.482 ms`** (`20.0 TFLOP/s`) vs. **`1.427 ms`** (`6.2 TFLOP/s`).
   - **`mem_efficient` SDPA is `7.0–10.6×` faster than `math` on Turing `sm_75`** (`flash=False, mem_efficient=True`): `N=512: 0.057 ms`, `N=1024: 0.121 ms`, `N=2048: 0.442 ms` (`D=384, 6h×64`).
   - **Warped `u1` (`F.grid_sample`) beats `u2` (separable lerp) by `2.75×`:** `1.19 ms` vs. `3.26 ms` (`-2.07 ms/frame`), because `u2` materializes two extra `79.7 MB` FP16 tensors.
   - **Global Continuous-2D-RoPE ViT neck (`D=384, head_dim=64`) is fast on T4:** 6 layers take **`1.84 ms`** (`N=512`), **`3.34 ms`** (`N=1152`), and **`6.98 ms`** (`N=2048`); full end-to-end 6-layer hybrids ran in **`7.33–7.35 ms`** (`Hybrid-Small-384` / `Hybrid-Med-512`) and **`12.08 ms`** (`Hybrid-DenseTok-512`, `101.7` NN GFLOPs).

---

## 2. Selected Pretrained Backbone

### Primary Choice: **`DINOv3 ViT-S/16`**
- **Hugging Face ID:** `facebook/dinov3-vits16-pretrain-lvd1689m`
- **`timm` ID:** `vit_small_patch16_dinov3.lvd1689m`
- **Specs:** `21.6M` params (`~86 MB` FP32 / `~43 MB` FP16), **`patch_size = 16`**, **`D = 384`**, **`6` heads (`head_dim = 64`)**, **`12` layers**, **`4` register tokens + `1` CLS token**, **standard GELU MLP FFN**, **native 2D RoPE**, pretrained on `LVD-1689M`.
- **Why this exact backbone:**
  1. **Exact T4 hardware match:** `D=384, 6h×64` + GELU MLP matches our verified Suite C T4 sweet spot (`~6.7 ms` for 12 layers at `1,152` tokens / `384×768`; `~14.0 ms` at `2,048` tokens / `512×1024`). Picked over `ViT-S+/16` (`29M`, SwiGLU) because standard 2-linear MLP is faster on T4 than 3-linear SwiGLU.
  2. **Native 2D RoPE pretrained on 1.69B images:** Every attention head already uses 2D RoPE. **Coordinate caveat (`arXiv:2508.10104v1`):** DINOv3 places patches in a `[-1, 1]` box and globally rescales the box by `s ∈ [0.5, 2]` during pretraining — so global rescaling is in-distribution, while non-uniform anisotropic warped spacing is **not** (making ablation `W3` essential to verify whether scene-coordinate RoPE genuinely helps after fine-tuning). Before implementing `dinov3_rope.py`, inspect the exact per-axis normalization mode in the loaded DINOv3 implementation so `test_alpha_zero_matches_pretrained_dinov3` is exact.
  3. **Exact `patch_size = 16` divisibility:** Cleanly divides `384×768` (`24×48`), `416×832` (`26×52`), `448×896` (`28×56`), `512×1024` (`32×64`), and `576×1152` (`36×72`), allowing one checkpoint to run across a smooth height curve and aligning cleanly with stride-`4`/`8`/`16` FPN features.
  4. **Published reference point:** LightlyTrain reports `78.6 mIoU` on Cityscapes `val` for `dinov3/vits16-eomt` at **`1024×1024`** (`~4,096` tokens/window, `107` epochs, `53.8 ms` on T4 with `torch.compile` FP16). This serves as our high-resolution scaling anchor for Gate 1, not as a floor at `s = 0.375–0.5`.
- **Access & Offline Slurm Setup (DINOv3 License — Gated on HF):**
  - User accepts Meta's DINOv3 license once on `https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m` (using `HF_TOKEN`).
  - Download weights **once** locally or on the login node to `~/avrh_data/dinov3_vits16_lvd1689m/` (and back up to Google Drive) so Slurm compute jobs load with `local_files_only=True` and never touch the network.

### Zero-Gate Fallback (only if HF approval is delayed): **`DINOv2 ViT-S/14+reg4`**
- **ID:** `timm/vit_small_patch14_reg4_dinov2.lvd142m` (Apache-2.0, ungated, `22.1M`, `D=384, 6h×64, 12L`, `4` registers).
- **Adaptation:** Sample its learned `37×37` 2D `pos_embed` bilinearly at unwarped `(x(u), y(u))` via `F.grid_sample`, and either use `392×784` / `504×1008` warped sizes (divisible by `14`) or bilinearly resample `patch_embed` `14×14 → 16×16`.

---

## 3. Target Architecture (`WarpDINOv3SegNet`)

Single-pass, pure-FP16 (at inference), static-shape, 100% CUDA-graphable architecture (`1024×2048` RGB → `1024×2048` 19-class logits/labels):

```text
Input frame (1, 3, 1024, 2048)
  │
  ├─► [1] WarpFrontEnd1D (~1.4 ms on T4; skipped at ~0 ms for W1 static prior & U uniform control)
  │     • avg_pool2d(8) -> (1, 3, 128, 256)
  │     • 2x dense 3x3 + 1x1 conv (3 -> 32 -> 64 -> 1), LAST 1x1 LAYER ZERO-INITIALIZED (exact identity at step 0)
  │     • softplus -> 1D marginals -> clip_axis_density_fp32 (d_min=0.5, d_max=1/scale, 12 rounds, zero FP64)
  │     • Separable antialiased FP16 r2 matmul: My @ frame @ Mx^T -> warped_rgb (1, 3, Hw, Ww)
  │     • Exact local log-scales (log_sy, log_sx) -> warped_5ch (1, 5, Hw, Ww)
  │     • Exact unwarped token centers (x_tok, y_tok) in DINOv3's exact [-1, 1] RoPE convention
  │     • Exact warped u1 grid_sample coords (gy, gx) in [-1, 1] for (1024, 2048)
  │
  ├─► [2a] Semantic Branch: Pretrained DINOv3 ViT-S/16 (~6.7 ms @ 384x768 | ~14.0 ms @ 512x1024)
  │     • Untouched pretrained patch_embed(warped_rgb) -> (1, N, 384)  [zero shock at step 0]
  │     • + zero-initialized Linear(2 -> 384) of pooled (log_sy, log_sx) per token
  │     • 12 pretrained blocks with Scene-Coordinate 2D RoPE evaluated at (x_tok, y_tok)
  │       (CLS + 4 register tokens keep identity RoPE; inv_freq stays strictly FP32)
  │     • Multi-depth taps at blocks {6, 9, 12} (or {3, 6, 9, 12}) -> (1, 384, Hw/16, Ww/16)
  │
  ├─► [2b] Parallel Spatial Detail Branch: Dense 3x3 Conv Stem (~0.6–1.1 ms)
  │     • Input: warped_5ch [RGB, log_sy, log_sx] (explicit local magnification for convs)
  │     • DenseConvStage 5 -> 32 (s=2)                    => f2  (1, 32,  Hw/2, Ww/2) [for optional 1/2-res head]
  │     • DenseConvStage 32 -> 64 (s=2, depth=2)          => f4  (1, 64,  Hw/4, Ww/4)
  │     • DenseConvStage 64 -> 128 (s=2, depth=2)         => f8  (1, 128, Hw/8, Ww/8)
  │
  └─► [3] Decoder (benchmarked in Gate 0: FPN-1/4 vs FPN-1/2 vs EoMT-style query head) + u1 Warped Unwarp
        • Default FPN-1/4: fuse f4 + f8 + DINOv3 taps at (Hw/4, Ww/4), dense 3x3 (128->128) -> 1x1 (128->19)
        • FPN-1/2 option (for 384x768): fuse f2 (32->64) at (192x384) to avoid 10.7x upsample blur on poles/signs/riders
        • EoMT option: plain ViT with learnable query tokens in the last blocks (no FPN) — timed in Gate 0
        • Unwarp logits via F.grid_sample (u1, align_corners=False) to (1, 19, 1024, 2048) -> argmax(dim=1)
```

### Target Operating Points (To Be Verified in Gate 0 Alongside BN-Fused Baselines)

| Variant | Warped `Hw×Ww` | Tokens `N` (`1/16`) | Projected T4 E2E (`FUSE_BN=True`) | Note on Baselines |
| :--- | :---: | :---: | :---: | :--- |
| **`WarpDINOv3-384`** (primary) | `384×768` (`s=0.375`) | `24×48 = 1,152` | **measured `13.7 ms` `U`/`W1`, `14.5 ms` `W2`** (projected `10.7–11.5`) | Between `PIDNet-S` `s=0.75` (`~11.9 ms` warm) and `s=1.0`; `D-FINE-seg-S` `s=0.5` (`14.1 ms`) |
| **`WarpDINOv3-448`** (secondary) | `448×896` (`s=0.4375`) | `28×56 = 1,568` | **measured `19.0 ms` `U`, `18.8` `W1`, `19.9` `W2`** | About `PIDNet-S` `s=1.0` (`~19.3 ms` warm); `D-FINE-seg-N` `s=0.75` (`20.0 ms`) |

**Gate 0 measured (2026-12-19, T4 session `g0-s1`, `results/warp_seg/gate0/SUMMARY.md`):** the projections were optimistic (`512×1024` at 12 blocks is `26.3 ms`, not `~19.5`). Antoine's Gate 0 decision: **`fpn4` decoder, full 12-block neck, operating points at heights `384` and `448`** (height `512` replaced by `448`, which costs what `PIDNet-S` `s=1.0` costs).

- **Note on video saliency (future follow-up):** A `128×256` RGB CNN has limited semantics; on Cityscapes-VPS video, feeding frame `t-1`'s own prediction (FOVEA-style, near-zero inference cost) is a natural follow-up after static Cityscapes fine is validated. On static images, `W1` (learned static horizon prior, `~0 ms` extra) is the cost-free reference that `W2` must beat despite its `~1.4 ms` front-end cost.

---

## 4. Compute, Storage & Infrastructure Budget

| Resource | Limit | Allocation in This Plan |
| :--- | :--- | :--- |
| **Slurm `3090` partition** | Max 2× RTX 3090 (`24 GB`, `sm_86`, BF16 + FlashAttn-2), `36 h` QoS | **All model training.** Prefer **1× 3090** with **`≥ 8` CPU cores** per job (queues faster than 2× 3090). Budget **`6–8 h` per 18-city 160-epoch run** (~59.5k steps at `batch=8`, including `1024×2048` augs, 19-ch full-res loss, and `grid_sample` backward; `~5–7 h` on 15 dev-train cities). Full study (Tasks 4–7 = `12–14` runs: 2 + 4 dev ablations + 2 distillation checks + 4–6 final 18-city runs at 2 seeds): **`~72–112` 3090 GPU-hours** (+`12–24 h` if a 3rd seed is needed). |
| **Slurm `P100` partition** | Max 4× Tesla P100 (`16 GB`, `sm_60`, no Tensor Cores, no `mem_efficient` SDPA) | **Never use for ViT training** (`4–6×` slower than 3090). Use for 5-scale official Cityscapes `val` baseline curves, VPS `val` eval, `results/objects/` moving-object recall, and teacher dumps. |
| **Slurm shared home (`~`)** | **100 GB hard cap** *(existing `vps_train_all_chunk*.zip` + venv already use ~`25–35 GB`)* | **Incremental home disk:** reuse existing `~/avrh_data/cityscapes_train.zip` (`7.6 GB`, staged by PR #14) + add official `val` (`~1.5 GB`, skipping unused `test`) + DINOv3 weights (`0.1 GB`) + cached top-4 teacher logits on fine (`4.5 GB`) + active checkpoints (`~3 GB`) = **`~17 GB` incremental** (`~42–52 GB` total used). Inside every training job, **pre-decode the `2,975` PNGs once to raw arrays on node `/tmp`** (`~19 GB` RGB, `~25 GB` with `uint8` labels on `845 GB` local scratch) and delete on exit. |
| **Colab Pro** | **100 Compute Units** | **Do NOT train on Colab.** Spend **`~8–12 CU`** strictly for T4 CUDA-graph latency sessions (Gate 0 + final 3-session timing with BN-fused baselines + `D-FINE-seg-N/-S`). Keep ~88 CU free. |
| **Google Drive** | **5 TB** | Cold archive for finished checkpoints, old `vps_train_all_chunk*.zip`, and optional Phase 2b `train_extra` JPEG-95 dataset (`~7 GB`). |

---

## 5. Mandatory Guardrails (Audit Lessons + Review Fixes)

Every session working on this plan **must** enforce these seven rules:

1. **Mask `ignore_index = 255` everywhere:** In segmentation loss, auxiliary losses, distillation KL loss, and any saliency/oracle computation. Never let the unscored Cityscapes ego-vehicle hood absorb warp magnification.
2. **Zero FP64 in warp/model paths + exact FP32 `inv_freq`:** Use `clip_axis_density_fp32` (fixed 12 rounds) and preserve RoPE `inv_freq` in FP32 by saving `orig = self.inv_freq` *before* `super()._apply(fn, recurse=recurse)`.
3. **Antialiased `r2` filter & `u1` unwarp exactness:** Match `src/warp/grid.py:208,222-243` (`span = (edges[1:] - edges[:-1]).clamp(min=1.0)`, `+0.5` offset in pixel tap bounds `lo`/`hi`, `taps = floor(2/(scale * d_min) + 1e-9) + 3`). Use `u1` (`F.grid_sample`, `align_corners=False`) for unwarp.
4. **Zero-init identity warp + smooth `α` ramp (no epoch-16 shock):** Zero-initialize the last `1×1` conv (weight & bias `0`) of `WarpFrontEnd1D.net` so the warp starts at exact identity (`dy = dx = 1`). Hold `α = 0` for only the first `5` epochs (random decoder warmup), then **ramp `α` linearly `0 → 1` over epochs `5–20`** with `0.1×` LR on the front-end and an anti-collapse smoothness/entropy regularizer (Jin et al., ICLR 2022).
5. **Project standing rule (2026-11-19) — full-frame curves, BN-fused in the same session, latency-matched `U`:**
   - Never judge against `s = 1.0` points alone or unfused `REPO_T4_REFS_MS`. Time `WarpDINOv3SegNet` (`U`, `W1`, `W2`), **BN-fused `PIDNet-S`** (5 scales), **BN-fused `BiSeNetV2`** (5 scales), and **`D-FINE-seg-N/-S`** (PyTorch FP16 CUDA graph) in the **same** Colab T4 sessions (`round_warmup >= 5`, `GpuTelemetry(interval_s=0.02)`).
   - Price `W1` and `W2` against **`U` interpolated at their exact measured T4 latency** along `U`'s height curve (`384, 416, 448, 512, 576`), NOT at equal input resolution.
   - **Multi-height training (review fix 2026-12-18):** every variant (`U`, `W1`, `W2`, `W3`, `W4`, and any `-Distill`) is trained with the **same per-batch random warped height** drawn from `{384, 416, 448, 512, 576}` (aspect 1:2). A checkpoint trained at one height loses accuracy when read at another (train/test resolution mismatch), so reading a single-height `U` along a curve while `W` sits at its own training height would bias Criterion 1 toward the warp. With one shared multi-height schedule, each variant has its own fair height curve and comparisons read **curve against curve at equal measured latency**.
6. **Strict `val` hygiene & final 18-city retrain:**
   - Hold out 3 of the 18 Cityscapes `train` cities (`zurich`, `weimar`, `tubingen` — deterministic split) for Gate 1, HPO, distillation `λ_kd` selection, and ablations. **Do NOT read official Cityscapes `val` (`500` imgs) or VPS `val` (`300` frames) during tuning or Gate 1.**
   - After locking all hyperparameters on the 15/3 split, **retrain the final `U` and `W*` (plus `W1` if `W*` is learned) models on all 18 train cities** (fair parity with public `PIDNet-S`/`BiSeNetV2` weights) with **2 seeds** (add a 3rd seed if the 2-seed spread exceeds `0.4 mIoU`) before the single final evaluation on official `val` and VPS `val`.
7. **Distillation teacher integrity:** Any distillation teacher (e.g., `Mask2Former-Swin-L`) must be verified **train-only** (not trained on Cityscapes `val`). Exclude `D-FINE-seg` as a teacher (non-commercial Cityscapes weights; train-only split unconfirmed) — treat it strictly as an external competitor. Apply the **exact same crop, scale, and horizontal flip** to cached `1/4`-res teacher logits as to each training image.

---

## 6. Task-by-Task Implementation Checklist

### Task 0: Sync Audit Fixes (PR #15) & Complete Official `val` Full-Frame Curves
- [ ] Merge **PR #15** (`Audit 2026-12-18: verify and fix the reported bugs`) into `main`, then merge/rebase `main` into `warp-dinov3-segnet`. Confirm `pytest -q` green.
- [ ] Run a short P100 evaluation job producing the **5-scale official Cityscapes `val` (`500` imgs) full-frame curves** (`s ∈ {0.25, 0.375, 0.5, 0.75, 1.0}`) for `PIDNet-S` and `BiSeNetV2` (currently only `s = 1.0` exists on official `val`). Save to `results/warp_seg/baselines_cityscapes_val.json`.

### Task 1: Data, Weight Staging & `/tmp` Pre-Decoder on Slurm (`~9–10 GB` Incremental Disk)
- [ ] Check if `~/avrh_data/cityscapes_train.zip` (`7.6 GB`, staged by PR #14) is already present on Telecom Paris Slurm; reuse it and stage only official Cityscapes `val` (`500` imgs + `gtFine` `val`, `~1.5 GB`) rather than duplicating the unused `test` split.
- [ ] Accept Meta's DINOv3 license on HF (`facebook/dinov3-vits16-pretrain-lvd1689m`), download weights once to `~/avrh_data/dinov3_vits16_lvd1689m/` (+ Drive backup), and verify offline load (`local_files_only=True`) in `~/avrh-venv`.
- [ ] Commit deterministic 15-train / 3-dev city split (`configs/cityscapes_train_dev_split.json`) and a fast `/tmp` PNG→raw-array staging script (`scripts/stage_cityscapes_tmp.py`, `~19 GB` RGB / `~25 GB` with labels on `845 GB` local scratch) so 3090 jobs don't bottleneck on 2 MP PNG decoding.

### Task 2: Model, Warp Front-End & Unit Tests (`src/warp_seg/`)
- [ ] Create `src/warp_seg/frontend.py`: differentiable `WarpFrontEnd1D` (zero-init last `1×1` conv, smooth `alpha ∈ [0, 1]` parameter, `d_min=0.5`, `d_max=1/scale`, 12 FP32 clip rounds, exact `r2` antialiased tent matmul, `u1` `F.grid_sample` unwarp, plus static-prior `W1` mode and `α=0` uniform `U` mode).
- [ ] Create `src/warp_seg/dinov3_rope.py`: verify DINOv3's exact per-axis `[-1, 1]` RoPE coordinate normalization in the loaded checkpoint, inject continuous unwarped `(x_tok, y_tok)` (CLS + 4 registers untouched; `inv_freq` strictly FP32 via `orig` before `super()._apply()`), add zero-init `Linear(2 -> 384)` log-scale token embedding, and expose multi-depth taps `{6, 9, 12}` (plus optional EoMT query-token head for Gate 0).
- [ ] Create `src/warp_seg/model.py`: `WarpDINOv3SegNet` supporting `head_type ∈ {"fpn4", "fpn2", "eomt"}`, `fuse_all_conv_bn`, and a `SegmentationBackbone` adapter (`src/models/interfaces.py`, compatible with `src/eval/`).
- [ ] Create `src/warp_seg/losses.py`: CE / OHEM loss (ignoring `255`), anti-collapse warp smoothness + entropy regularizer, and Stage 2a top-4 KL distillation loss (`T = 2.0`, pre-registered default `λ_kd = 1.0`, ignoring `255`, synchronized spatial transforms).
- [ ] Add `tests/test_warp_seg.py`:
  1. `test_alpha_zero_matches_pretrained_dinov3`: at `α = 0` with zero-init scale proj, `DINOv3` branch output matches stock uniform `DINOv3 ViT-S/16` to `< 1e-5` (verifying RoPE per-axis convention).
  2. `test_zero_init_frontend_is_identity`: freshly initialized `WarpFrontEnd1D` outputs `dy = dx = 1.0` to `< 1e-6`.
  3. `test_gradients_flow_to_warp_frontend`: non-zero finite gradients reach `WarpFrontEnd1D.net` through `r2`, RoPE coords, and `u1`.
  4. `test_ignore_255_zero_grad`: changing labels on `255` pixels leaves loss and warp gradients unchanged.
  5. `test_cuda_graph_fp16_capture` (CUDA): captures `WarpDINOv3SegNet` (`fpn4`, `fpn2`, `eomt`) in FP16 CUDA graph with `FUSE_BN=True`, exact `(1, 1024, 2048)` output, zero NaNs.
- [ ] Run `pytest -q`; commit.

### Task 3: Gate 0 — Real T4 Latency Check BEFORE Training (`~2 CU` on Colab T4)
- [ ] Run **in one interleaved Colab T4 session** (`FUSE_BN=True`, FP16 CUDA graphs, `round_warmup=5`, `GpuTelemetry(0.02)`):
  - `WarpDINOv3SegNet` (`U`, `W1`, `W2`) across `384×768` and `512×1024`, comparing `fpn4` vs. `fpn2` (`192×384` head at `s=0.375`) vs. `eomt` query head, and `12L` vs. `8–10L` neck;
  - **`U`, `W1` and `W2` height curves** at `{384, 416, 448, 512, 576}` (each variant is trained multi-height, so each is read along its own curve at equal latency);
  - **BN-fused `PIDNet-S`** (5 scales), **BN-fused `BiSeNetV2`** (5 scales), and **`D-FINE-seg-N` / `D-FINE-seg-S`** (PyTorch FP16 CUDA graph, same protocol; eager FP16 fallback, labelled `eager`, if graph capture fails). Notebook: `notebooks/gate0_warp_dinov3_colab.ipynb`.
- [x] **Gate 0 decision (Antoine, 2026-12-19):** `fpn4` (cheapest decoder at both heights: `eomt` +0.6–1.2 ms, `fpn2` +1.4–2.2 ms), **12 blocks** (keep every pretrained block; curves are compared at equal latency, so no point has to sit under a given `PIDNet-S` point), operating points **`384`** (primary, `~13.7–14.5 ms`) and **`448`** (secondary, `~19–20 ms`). Results: `results/warp_seg/gate0/`.

### Task 4: Training Harness, Uniform Baseline `U` & Gate 1 on Dev Cities (`2` runs = `~10–14` 3090-hrs)
- [ ] Implement `scripts/train_warp_seg.py` and `scripts/cluster/train_warp_seg.sh` (1× RTX 3090, 4 CPUs (the 3090 partition caps CPUs at 4 per GPU), `/tmp` pre-decoded arrays, BF16 AMP, `batch = 8`, `160` epochs, AdamW `wd = 0.01`, cosine LR with 5-epoch warmup, backbone LR `1e-4` × layer decay `0.85`, head/stem LR `1e-3`, full-aspect/wide crops so 1D warp sees realistic driving perspective).
- [ ] Train **one multi-height Uniform `U`** (per-batch random height in `{384, 416, 448, 512, 576}`, guardrail 5) on the **15 train cities**, plus a single-height **`U-512`** control to measure what multi-height training costs at one height (`~5–7 h` each on `1× 3090`).
- [ ] **Gate 1 (measured on the 3 dev cities ONLY — do NOT read official `val`). Pre-registered pass rule, fixed before the run:**
  1. multi-height `U` read at height `512` reaches **`≥ 70.0` mIoU** on the dev cities;
  2. its dev curve is monotone over `{384, 416, 448, 512, 576}` (each step `≥ −0.3` mIoU);
  3. multi-height `U` at `512` is within **`1.0` mIoU** of the single-height `U-512` control (Gate 1 stays at `512` after the Gate 0 decision: it checks training health, and `512` remains on the trained height curve) (otherwise multi-height training is too costly and the plan must be revisited before Task 5).
  - Reading `U` at heights `768`/`1024` against LightlyTrain's `78.6` (trained at `1024×1024`) is a **diagnostic only**, not a pass rule: a gap there is expected from the train/test resolution mismatch and does not by itself mean a bug.
  - If rule 1 or 2 fails, debug preprocessing/LR/augmentations on dev before Task 5. Antoine may change the `70.0` threshold **before** the run, never after.

**Task 4 runbook (`src/warp_seg/{data,train}.py`, `scripts/train_warp_seg.py`, `scripts/cluster/train_warp_seg.sh`, `configs/cityscapes_train_dev_split.json`).** On the gateway (only `git`, `pip`, downloads and `sbatch`; no compute):
1. `git clone -b <branch> https://github.com/AntoineBesson/Active-Vision-on-reduced-hardware.git ~/avrh-ws` (a separate clone, so `~/avrh` and `~/avrh-m11` stay as they are; use `warp-dinov3-segnet` once merged or `fix/task4-blockers` before merge).
2. `module load python/3.12.3 && source ~/avrh-venv/bin/activate && pip install "timm>=1.0.20" opencv-python-headless` (opencv is optional: faster PNG decoding).
3. Cache the DINOv3 ViT-S/16 weights once in `~/.cache/huggingface/hub` (jobs run with `HF_HUB_OFFLINE=1`; alternatively pass `--dinov3-weights <file>`): `python -c "import timm; timm.create_model('vit_small_patch16_dinov3', pretrained=True)"`. If Hugging Face refuses (gated), accept the DINOv3 license on the model page, run `hf auth login`, and retry.
4. Smoke job (~15 min; early `--max-steps` stops skip `weights.pt` and post-train eval automatically): `cd ~/avrh-ws && sbatch --job-name=ws_smoke --output=$HOME/avrh_jobs/%x_%j.out --export=ALL,NAME=smoke,EXTRA="--epochs 1 --max-steps 60 --eval-every 0" scripts/cluster/train_warp_seg.sh`, then read `~/avrh_results/warp_seg/runs/smoke/log.jsonl` (step time, `data_wait_s`, `max_mem_gib`, `max_res_gib`).
5. The two Gate 1 runs (`~5–7 h` each): `NAME=U-multi,HEIGHTS=384:416:448:512:576` and `NAME=U-512,HEIGHTS=512` (see the header of `scripts/cluster/train_warp_seg.sh`). Each writes `dev_eval.json` (dev cities, heights 384–576 plus diagnostic 768/1024).
6. Gate 1: `python -m scripts.train_warp_seg gate1 --multi ~/avrh_results/warp_seg/runs/U-multi --single ~/avrh_results/warp_seg/runs/U-512 --out ~/avrh_results/warp_seg/gate1.json` (CPU only, run inside a short job or on the laptop after copying the two `dev_eval.json`).
Recipe as implemented: AdamW, no weight decay on norms/biases/layer-scale gammas/tokens, gradient clip `1.0`, frame-space cross-entropy (logits upsampled for `U`, `u1`-unwarped in FP32 under BF16 for `W`), full-aspect zoom `r ∈ [0.5, 1.5]` log-uniform (zoom-out padded grey / label `255`), flip, photometric jitter `0.25`; per-step height from a seeded schedule (identical on resume). Dev mIoU at height `512` every 20 epochs goes to `dev_monitor.jsonl` (monitoring only, not a gate read).

### Task 5: Warp Ablations on the 15/3 Dev Split (`4` runs = `~20–28` 3090-hrs)
**Primary operating point (pre-registered, review fix 2026-12-18; latency measured in Gate 0): warped height `384` (`384×768`, `s = 0.375`, `~13.7 ms` `U`/`W1`, `~14.5 ms` `W2`).** All ablations are read on the dev cities at the measured T4 latency of their height-`384` point; height `448` is secondary (reported, never a pass path). All runs use the multi-height schedule of guardrail 5.
- [ ] **W1 (Static Horizon Prior):** Learned/scored static prior `P` (`~0 ms` extra) + scene-coord RoPE + log-scale stem.
- [ ] **W2 (Learned `WarpFrontEnd1D`):** Zero-init identity front-end, `α = 0` epochs `1–5`, linear ramp `0 → 1` epochs `5–20`, `0.1×` LR + smoothness/entropy regularizer.
- [ ] **W3 (Geometry-Awareness Ablation):** Identical to `W2`, with uniform RoPE and no log-scale channels — directly tests whether warp-geometry awareness helps on the 15/3 dev split.
- [ ] **W4 (Small-Object Loss):** `W2` with OHEM / rare-class weighting.
- [ ] **Pick exactly ONE warp variant `W*`** (from `W1`, `W2`, `W4`) on dev: highest dev mIoU minus latency-matched `U` at the primary operating point. Record the choice and its reason in `results/warp_seg/TRIES.md` **before** Task 6. Only `W*` (plus `W1` as the cost-free reference if `W*` is learned) goes to the final runs.

### Task 6: Stage 2a — Train-Only Cached Teacher Distillation, Decided on Dev (`2` runs = `~10–14` 3090-hrs, `+4.5 GB` Disk)
Distillation is decided **before** any `val` read (review fix 2026-12-18: the previous order trained `W2-Distill` after Task 5 had already read `val`).
- [ ] Verify the `Mask2Former-Swin-L` Cityscapes checkpoint (`83.3 mIoU`) was trained on **Cityscapes `train` only** (not `train+val`). *(Do NOT use `D-FINE-seg` as a teacher.)*
- [ ] Run teacher once over all `2,975` train images (`~15–30 min` on 1× 3090), saving `1/4`-res (`256×512`) top-4 class indices (`uint8`) + top-4 logits (`float16`) → `~4.5 GB`.
- [ ] On the 15/3 dev split, 1 seed each: train **`U-Distill`** and **`W*-Distill`** with pre-registered `λ_kd = 1.0`, `T = 2.0`, **exact synchronized crop/scale/flip** applied to image, GT mask, and cached teacher logits (`CE + λ_kd · KL(T=2.0)`, masked on `255`).
- [ ] **Pre-registered decision:** distillation is kept for the final runs only if **both** `U-Distill` and `W*-Distill` gain `≥ +0.5` dev mIoU over their non-distilled runs at the primary operating point. If kept, it applies to **all** final variants (U and W alike) so the warp comparison stays symmetric.

### Task 7: Final Multi-Seed Retrain on All 18 Cities + the ONE `val` Read (`4–6` runs = `~24–48` 3090-hrs)
- [ ] Lock every hyperparameter, `W*`, and the distillation decision in `results/warp_seg/TRIES.md` (commit hash recorded) before any `val` read.
- [ ] Train **2 seeds** each of **`U`**, **`W*`** (and **`W1`** if `W*` is learned), all multi-height, distilled or not per Task 6; add a 3rd seed if the 2-seed spread at the primary operating point exceeds `0.4 mIoU`.
- [ ] Evaluate every final checkpoint along its height curve `{384, 416, 448, 512, 576}` **once** on:
  - (a) Official Cityscapes `val` (`500` single imgs: 19-class mIoU + small-class mean IoU `{5, 6, 7, 11, 12, 17, 18}` + **image** bootstrap CI);
  - (b) Cityscapes-VPS `val` (`300` frames: **clip** bootstrap CI);
  - (c) `results/objects/` tiny+small moving-object recall on P100s — **explicitly passing `annotation_subdir: panoptic_inst` and `id_rule: divisor`** for VPS `val` per PR #15 guard B-12.
- [ ] No model trained after this read can be reported against the pre-registered criteria; anything new is a separate, newly pre-registered experiment with its own single read.

### Task 8: Final 3-Session T4 Proof & Write-Up (`~6 CU` on Colab T4)
- [ ] Run 3 fresh Colab T4 sessions timing the final BN-fused `WarpDINOv3SegNet` height curves (`U`, `W*`, and `W1` if timed in Task 7) interleaved with BN-fused `PIDNet-S` (5 scales), BN-fused `BiSeNetV2` (5 scales), and `D-FINE-seg-N/-S`.
- [ ] Compute Pareto deltas + 95% image bootstrap CIs (official `val`) / clip bootstrap CIs (VPS `val`, `frontier=True`) + multi-seed mean ± std across Cityscapes `val`, VPS `val`, and `results/objects/`.
- [ ] Report **pretraining gain** (`U` vs. baseline curves) and **active-vision warp gain** (`W1`/`W2` vs. latency-matched `U`) separately in `results/warp_seg/README.md` and `results/warp_seg/TRIES.md`. Archive checkpoints to Google Drive (`5 TB`).
- [ ] **Optional Phase 2b Stretch (only if the final models clear Criterion 1; a new pre-registered experiment with its own single `val` read):** Convert Cityscapes `train_extra` (`20k` imgs) to JPEG-95 (`~7 GB`) on Colab/Drive, archive old `vps_train_all_chunk*.zip` from Slurm to Drive (`+21 GB` free), cache `1/8`-res (`128×256`) top-4 teacher logits (`~7.9 GB`), and run `2× 3090` (`~20–28 h`).

---

## 7. Prior Work & Novelty Statement

**What is new here:** Combining a **learned differentiable 1D separable warp** with **continuous scene-coordinate 2D RoPE** inside a pretrained ViT (`DINOv3`) and a T4-native dense `3×3` detail branch, for real-time single-pass dense segmentation priced end-to-end on a T4 with camera-corrected moving-object recall.

| Prior Work | What It Does | Overlap & Difference |
| :--- | :--- | :--- |
| [Learning to Zoom and Unzoom (LZU)](https://arxiv.org/abs/2303.15390) (CVPR 2023) | Saliency warp + trained segmenter + unzoomed features on Cityscapes | Closest prior work (already in `docs/research/RELATED.md`); uses CNNs without scene-coordinate RoPE and focuses on `64–256 px` inputs rather than T4 real-time full-frame curves. |
| [Learning to Downsample](https://arxiv.org/abs/2109.11071) (Jin et al., ICLR 2022) | Learned non-uniform downsampling trained jointly with segmenter + anti-collapse regularizer | Direct precedent for our `W2` front-end and Guardrail 4 regularizer. |
| Marin et al. (ICCV 2019) | Content-adaptive downsampling near semantic boundaries on Cityscapes | Boundary-driven saliency precedent (already in `docs/research/RELATED.md`). |
| [FishRoPE](https://arxiv.org/html/2604.10391) (2026) | 2D RoPE at angular coordinates of fisheye patches (frozen DINOv2 + LoRA) | Same geometric idea as scene-coordinate RoPE, applied to a fixed lens distortion rather than a dynamic content-adaptive warp. |
| [FOVI](https://arxiv.org/pdf/2602.03766) (2026) | Foveated sensor feeding DINOv3 via kNN patches | Foveated DINOv3, but classification only (no dense segmentation or T4 latency curve). |
| [EoMT](https://github.com/tue-mps/eomt) (CVPR 2025) | Plain ViT with mask-query tokens in final blocks, no FPN | Published `78.6 mIoU` (`1024×1024`) `DINOv3 ViT-S/16` reference; timed as an alternative decoder head in Gate 0. |
| [D-FINE-seg](https://pypi.org/project/dfine-seg/) (preprint 2026) | Real-time DETR-style segmenter (`78.0–84.8 mIoU` on Cityscapes `val`) | Strong modern full-frame competitor timed in Gate 0 / Task 8 under identical PyTorch T4 CUDA-graph rules (excluded as teacher due to non-commercial weights). |

---

## 8. Pre-Registered Success Criteria

1. **Criterion 1 — Active-Vision Warp Gain (Self-Pareto, Latency-Matched, Multi-Seed). One variant, one operating point, two endpoints (review fix 2026-12-18):**
   - **Variant:** the single `W*` chosen on dev in Task 5. **Operating point:** `W*`'s measured T4 latency at warped height `384`, read against `U`'s height curve interpolated at that latency. Height `448` is reported but cannot pass the criterion.
   - **Endpoint A (mIoU):** across the 2 (or 3) seeds trained on all 18 Cityscapes train cities, `W*` beats latency-matched `U` on official Cityscapes `val` by **`≥ +1.0 mIoU`** (seed mean `≥ +1.0`, and every seed's **97.5%** image bootstrap CI strictly `> 0`).
   - **Endpoint B (moving objects):** `W*` gains **`≥ +2.0 pts`** on `results/objects/` tiny+small moving-object recall on VPS `val` (**97.5%** clip bootstrap CI strictly `> 0`) with `≥ −0.3 mIoU` overall change.
   - The criterion passes if A **or** B passes; each endpoint uses a 97.5% CI (Bonferroni split of 5%) because two endpoints are tested.
   - If `W*` is a learned warp (`W2`/`W4`), it must also beat **`W1` at equal measured T4 latency** on the passing endpoint (equivalently `Δ(W* vs U@lat_W*) > Δ(W1 vs U@lat_W1)`), to justify its `~1.4 ms` front-end.
   - **Geometry-awareness check (15/3 dev split):** `W2` must beat geometry-blind `W3` (uniform RoPE, no log-scale channels) on the dev split to support the claim that scene-coordinate RoPE + log-scale conditioning contribute to the gain.
2. **Criterion 2 — Project Standing Rule (Global T4 Full-Frame Envelope). Tightened 2026-12-21 (Antoine), before any `val` read of our models:**
   - The final model sits **`≥ +1.0 mIoU`** (95% image bootstrap CI on official `val` / clip bootstrap CI on VPS `val`, both strictly `> 0`) above the **upper hull of all measured baselines' BN-fused full-frame curves** at equal measured T4 latency in the same 3-session Colab benchmark. The hull is the best model at each latency, so the final model must beat the strongest rival there, not only PIDNet-S and BiSeNetV2.
   - **Baseline set (public Cityscapes weights, each at input scales 0.25, 0.375, 0.5, 0.75, 1.0; accuracy on P100 FP32, latency on T4):** PIDNet-S/M/L, BiSeNetV2, DDRNet-23-slim/23, SCTNet-S/B, GCNet-S/M, RDRNet-S, DINOv3 ViT-S EoMT (LightlyTrain), SegFormer-B0/B2, and (added 2026-12-21, Antoine) YOLO26-sem n/s/m and EfficientViT-Seg B0/B1/B2. Shortlist and sources: Claude Doc "Real-time Cityscapes envelope: candidate models" (2026-12-21). A model whose weights may have seen `val` (training split not stated) stays in the hull and is flagged; dropping it would only make the bar easier.
   - **Deployment check (TensorRT), added 2026-12-21 (Antoine):** the final T4 sessions also time every model (ours and every baseline, all scales) as a TensorRT FP16 engine, batch 1, same session. The PyTorch FP16 comparison above stays the pre-registered gate. A **Pareto / record claim** additionally requires the final model to sit above the TensorRT hull at equal TensorRT latency (point estimate, same accuracy numbers). If it passes in PyTorch but not under TensorRT, the write-up reports both and makes no Pareto claim. A model that cannot be built as an engine is timed in PyTorch FP16 and labelled so.
   - **Known limitation:** public weights were trained at full resolution, so downscaled baseline points are not re-tuned for their input size. Stated in the write-up; low-resolution fine-tuned baselines are out of scope.
   - Also report exact delta vs. external competitor **`D-FINE-seg-N` / `-S`** (transparently noting Objects365+COCO pretraining & non-commercial Cityscapes weights). D-FINE-seg is **reported, not gated** (different pretraining and license).
   - **Claim rule (review fix 2026-12-18):** if `D-FINE-seg-N` or `-S` sits at or above our final model at equal measured T4 latency, the write-up must **not** claim a new record on the T4 cost/accuracy plane; the claim is then limited to beating the in-repo baselines' curves plus the warp gain of Criterion 1.
   - **D-FINE-seg timing:** same protocol as every other model (PyTorch FP16, batch 1, BN folded where its code allows). If its DETR-style head cannot be captured in a CUDA graph, time it **eager FP16** and label the number `eager` in every table and plot; never mix the two levels silently.

---

## 9. Quick Reference for Future Sessions

- **T4 microbenchmark notebook:** `notebooks/t4_arch_microbench_colab.ipynb`
- **Cluster SSH / Slurm rules:** `docs/cluster.md`
- **Canonical warp math reference:** `src/warp/grid.py` (`filter_taps`, `_axis_filter`, `axis_matrix`, `unwarp_logits`)
- **Backbone interface & evaluation harness:** `src/models/interfaces.py`, `src/eval/metrics.py`, `src/eval/tradeoff.py`, `src/eval/objects.py`, `scripts/objects.py`
