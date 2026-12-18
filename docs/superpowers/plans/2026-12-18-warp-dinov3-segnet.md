# Warp-Native Single-Pass Segmentation (`WarpDINOv3SegNet`) — Multi-Session Plan

> **For future sessions (human or agentic):** This document is the single source of truth for the next phase of `Active-Vision-on-reduced-hardware`. Read this before writing code or submitting cluster/Colab jobs. All prior Methods 1–6 results are frozen and must not be modified.

**Date:** 2026-12-18  
**Branch:** Create a new feature branch (e.g. `warp-dinov3-segnet`) off `main` (`6f27228`).  
**Status:** Design & T4 hardware microbenchmark complete; implementation not yet started.

---

## 1. Why We Are Pivoting Here (Context from Methods 1–6 & 2026-12-18 Audit)

1. **Frozen CNNs on a T4 hit a structural wall (verified clean, no sabotage):**
   - Methods 2–6 proved that a strictly frozen black-box wrapper around ultra-fast real-time CNNs (`PIDNet-S`, `BiSeNetV2`) cannot beat full-frame downscaling on 19-class mIoU on a T4 GPU, even at zero wrapper overhead.
   - Root causes: (a) global average pooling (`PAPPM` / `CEBlock`) collapses on isolated crops and strong warps (`α > 0.25`); (b) full-frame `PIDNet-S s=0.75` is already `13.0 ms` e2e on T4, leaving almost no latency headroom; (c) Method 5 Phase 2's dynamic policies (`B`/`S`/`U`) were killed at Gate A solely by an unoptimized FP64-on-T4 `WarpStep` (`1.45 ms`).
2. **Goal for this phase:**
   - Move from a frozen black-box harness to a **trainable, single-pass, warp-native segmentation model** co-designed for a **Tesla T4** (`sm_75`), aiming for **maximum accuracy** (`80–83.5+ mIoU` on Cityscapes `val`) inside a real-time T4 budget (`~11–19 ms` e2e, faster than `PIDNet-S s=1.0` at `21.5 ms`), and strong **small/moving-object recall** (`results/objects/`).
   - **Explicit non-goals for now:** Multi-pass sequential glimpses (cannot run in one pass) and `CanViT` (saved for a later research internship).
3. **Measured T4 Roofline Proof (`notebooks/t4_arch_microbench_colab.ipynb`, run 2026-12-18, `QUICK=False`, `FUSE_BN=True`, 100% FP16 CUDA-graph capture):**
   - **Dense `3×3` conv beats FLOP-matched `MBConv 4×` by `3.0–3.2×` on T4:** at `128×256, C=64`, dense `3×3` (`2.42 GF`) took **`0.220 ms`** (`11.0 TFLOP/s`) vs. `MBConv 4×` (`2.30 GF`) at **`0.702 ms`** (`3.3 TFLOP/s`); at `C=128`, **`0.482 ms`** (`20.0 TFLOP/s`) vs. **`1.427 ms`** (`6.2 TFLOP/s`).
   - **`mem_efficient` SDPA is `7.0–10.6×` faster than `math` on Turing `sm_75`** (`flash=False, mem_efficient=True`): `N=512: 0.057 ms`, `N=1024: 0.121 ms`, `N=2048: 0.442 ms` (`D=384, 6h×64`).
   - **Warped `u1` (`F.grid_sample`) beats `u2` (separable lerp) by `2.75×`:** `1.19 ms` vs. `3.26 ms` (`-2.07 ms/frame`), because `u2` materializes two extra `79.7 MB` FP16 tensors.
   - **Global Continuous-2D-RoPE ViT neck (`D=384, head_dim=64`) is remarkably fast on T4:** 6 layers take **`1.84 ms`** (`N=512`), **`3.34 ms`** (`N=1152`), and **`6.98 ms`** (`N=2048`); full end-to-end 6-layer hybrids ran in **`7.33–7.35 ms`** (`Hybrid-Small-384` / `Hybrid-Med-512`) and **`12.08 ms`** (`Hybrid-DenseTok-512`, `101.7` NN GFLOPs).

---

## 2. Selected Pretrained Backbone

### Primary Choice: **`DINOv3 ViT-S/16`**
- **Hugging Face ID:** `facebook/dinov3-vits16-pretrain-lvd1689m`
- **`timm` ID:** `vit_small_patch16_dinov3.lvd1689m`
- **Specs:** `21.6M` params (`~86 MB` FP32 / `~43 MB` FP16), **`patch_size = 16`**, **`D = 384`**, **`6` heads (`head_dim = 64`)**, **`12` layers**, **`4` register tokens + `1` CLS token**, **standard GELU MLP FFN**, **native 2D RoPE**, pretrained on `LVD-1689M`.
- **Why this exact backbone:**
  1. **Exact T4 hardware match:** `D=384, 6h×64` + GELU MLP matches our verified Suite C T4 sweet spot (`~6.7 ms` for 12 layers at `1,152` tokens / `384×768`; `~14.0 ms` at `2,048` tokens / `512×1024`). Picked over `ViT-S+/16` (`29M`, SwiGLU) because standard 2-linear MLP is faster on T4 than 3-linear SwiGLU.
  2. **Native 2D RoPE pretrained on 1.69B images:** Every attention head already understands continuous 2D rotary positions. Replacing the uniform grid with unwarped scene coordinates `(x(u), y(u))` gives exact warp-geometry consistency from step 0 with zero random-init RoPE re-learning.
  3. **Exact `patch_size = 16` divisibility:** Cleanly divides both `384×768` (`24×48 = 1,152` tokens) and `512×1024` (`32×64 = 2,048` tokens), aligning cleanly with stride-`4`/`8`/`16` FPN feature maps.
  4. **Strong Cityscapes floor:** Even a plain single-scale `EoMT` head on `dinov3/vits16` reaches `78.6` mIoU on Cityscapes `val` without a high-res conv detail branch, warping, or distillation.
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
  ├─► [1] WarpFrontEnd1D (~1.4 ms on T4)
  │     • avg_pool2d(8) -> (1, 3, 128, 256)
  │     • 3-layer dense 3x3 CNN (3 -> 32 -> 64 -> 1) -> softplus saliency (64, 128)
  │     • 1D marginals -> clip_axis_density_fp32 (lo=0.5, hi=1/scale, 12 rounds, zero FP64)
  │     • Separable antialiased FP16 r2 matmul: My @ frame @ Mx^T -> warped_rgb (1, 3, Hw, Ww)
  │     • Exact local log-scales (log_sy, log_sx) -> warped_5ch (1, 5, Hw, Ww)
  │     • Exact unwarped token centers (x_tok, y_tok) in [-1, 1] for (Hw/16, Ww/16)
  │     • Exact warped u1 grid_sample coords (gy, gx) in [-1, 1] for (1024, 2048)
  │
  ├─► [2a] Semantic Branch: Pretrained DINOv3 ViT-S/16 (~6.7 ms @ 384x768 | ~14.0 ms @ 512x1024)
  │     • Untouched pretrained patch_embed(warped_rgb) -> (1, N, 384)  [zero shock at step 0!]
  │     • + zero-initialized Linear(2 -> 384) of pooled (log_sy, log_sx) per token
  │     • 12 pretrained blocks with Scene-Coordinate 2D RoPE evaluated at (x_tok, y_tok)
  │       (CLS + 4 register tokens keep identity RoPE; inv_freq stays strictly FP32)
  │     • Multi-depth taps at blocks {6, 9, 12} (or {3, 6, 9, 12}) -> (1, 384, Hw/16, Ww/16)
  │
  ├─► [2b] Parallel Spatial Detail Branch: Dense 3x3 Conv Stem (~0.6–1.1 ms)
  │     • Input: warped_5ch [RGB, log_sy, log_sx] (explicit local magnification for convs)
  │     • DenseConvStage 5 -> 32 (s=2) -> 64 (s=2, depth=2)  => f4  (1, 64,  Hw/4, Ww/4)
  │     • DenseConvStage 64 -> 128 (s=2, depth=2)           => f8  (1, 128, Hw/8, Ww/8)
  │
  └─► [3] FPN Decoder + u1 Warped Unwarp (~2.0–2.5 ms)
        • Project f4 (64->128), f8 (128->128), and DINOv3 multi-depth (3x384 -> 128)
        • Fuse at 1/4 warped resolution (Hw/4, Ww/4) -> dense 3x3 (128->128) -> 1x1 (128->19)
        • Unwarp logits via F.grid_sample (u1, align_corners=False) to (1, 19, 1024, 2048)
        • argmax(dim=1) -> (1, 1024, 2048)
```

### Two Target Operating Points (Estimated T4 FP16 CUDA-Graph E2E, `FUSE_BN=True`)

| Variant | Warped `Hw×Ww` | Tokens `N` (`1/16`) | Projected T4 E2E | vs. `PIDNet-S` T4 E2E | Role |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`WarpDINOv3-384`** | `384×768` (`s=0.375`) | `24×48 = 1,152` | **`~10.7–11.5 ms`** (`~90 FPS`) | Faster than `PIDNet-S s=0.75` (`13.0 ms`) | Primary speed/accuracy point |
| **`WarpDINOv3-512`** | `512×1024` (`s=0.5`) | `32×64 = 2,048` | **`~19.0–20.0 ms`** (`~51 FPS`) | Faster than `PIDNet-S s=1.0` (`21.5 ms`) | Maximum accuracy point |

*(Optional ablation: dropping blocks `9–12` or using an 8-layer pruned neck cuts `WarpDINOv3-512` to `~14.5 ms` if needed.)*

---

## 4. Compute, Storage & Infrastructure Budget

| Resource | Limit | Allocation in This Plan |
| :--- | :--- | :--- |
| **Slurm `3090` partition** | Max 2× RTX 3090 (`24 GB`, `sm_86`, BF16 + FlashAttn-2), `36 h` QoS | **All model training.** Prefer **1× 3090** per job (queues much faster than 2× 3090; `160` epochs on Cityscapes fine takes only `3–4 h` on 1× 3090). |
| **Slurm `P100` partition** | Max 4× Tesla P100 (`16 GB`, `sm_60`, no Tensor Cores, no `mem_efficient` SDPA) | **Never use for ViT training** (`4–6×` slower than 3090). Use for parallel eval, Cityscapes-VPS scoring, `results/objects/` small-object recall, and teacher inference dumps. |
| **Slurm shared home (`~`)** | **100 GB hard cap** | Cityscapes fine (`11.5 GB`) + DINOv3 weights (`0.1 GB`) + cached top-4 teacher logits on fine (`4.5 GB`) + active checkpoints (`~2 GB`) = **`~18–20 GB`**. Extract zips to node `/tmp` (`~845 GB` local scratch) per job as in `docs/cluster.md`. |
| **Colab Pro** | **100 Compute Units** | **Do NOT train on Colab.** Spend **`~6–10 CU`** strictly for T4 CUDA-graph latency checks (Gate 0 + final 3-session timing). Keep ~90 CU free. |
| **Google Drive** | **5 TB** | Cold archive for finished checkpoints, old `vps_train_all_chunk*.zip` (if Slurm disk gets tight), and optional Phase 2b `train_extra` JPEG-95 dataset (`~7 GB`). |

---

## 5. Mandatory Guardrails (Lessons from the 2026-12-18 Audit)

Every session working on this plan **must** enforce these six rules:

1. **Mask `ignore_index = 255` everywhere:** In segmentation loss, auxiliary losses, distillation KL loss, and any saliency/oracle computation. Never let the unscored Cityscapes ego-vehicle hood absorb warp magnification.
2. **Zero FP64 in warp/model paths + preserve FP32 `inv_freq`:** Use `clip_axis_density_fp32` (fixed 12 rounds) and preserve `ContinuousRoPE2D` / DINOv3 RoPE frequencies in FP32 via `orig = ...` *before* `super()._apply(fn, recurse=recurse)`.
3. **Antialiased `r2` filter & `u1` unwarp exactness:** Match `src/warp/grid.py:208,222-243` (`span = (edges[1:] - edges[:-1]).clamp(min=1.0)`, `+0.5` offset in `lo`/`hi`, `taps = floor(2/(scale*lo) + 1e-9) + 3`). Use `u1` (`F.grid_sample`, `align_corners=False`) for unwarp.
4. **Warp warmup schedule (prevent collapse):** Freeze `WarpFrontEnd1D` at uniform (`α = 0`) for the first `10–15` epochs so the stem, RoPE adaptation, and FPN decoder stabilize; then unfreeze the warp front-end with `0.1×` LR and a mild density-smoothness / entropy regularizer.
5. **Symmetric latency comparisons & clean timing:** Always compare BN-fused vs. BN-fused (or unfused vs. unfused), end-to-end vs. end-to-end, with `round_warmup >= 5` and `GpuTelemetry(interval_s=0.02)`. Never compare an end-to-end model against backbone-only `area` latencies.
6. **Evaluation hygiene:** Do not tune hyperparameters on Cityscapes `val` (`500` imgs) or Cityscapes-VPS `val` (`300` frames). Hold out 3 of the 18 Cityscapes `train` cities (`~500` imgs, e.g. `zurich`, `weimar`, `tubingen` — deterministic city split) for HPO/early stopping, and evaluate final checkpoints once on official Cityscapes `val`, Cityscapes-VPS `val`, and `results/objects/` (small/moving-object recall).

---

## 6. Task-by-Task Implementation Checklist

### Task 0: Prerequisite Audit Fixes (Optional, Clean Isolated Commit)
- [ ] Fix `src/eval/tradeoff.py` (`frontier=True` in `latency_saved_at_equal_miou`/`clip_bootstrap` and Pareto upper envelope in `miou_at`).
- [ ] Fix `src/warp/oracle.py` (`ignore_index=255` masking option, default on for new runs while preserving backward-compatible flag if needed by old tests).
- [ ] Fix `scripts/objects.py` to support symmetric `final_e2e` latency reference alongside `area`.
- [ ] Add unit tests in `tests/test_tradeoff.py`, `tests/test_warp_oracle.py`, `tests/test_objects.py`; confirm `pytest -q` green. Do not overwrite committed Methods 1–6 result JSONs.

### Task 1: Data & Weight Staging on Slurm (`~12 GB` Disk)
- [ ] Upload/stage official Cityscapes fine (`leftImg8bit_trainvaltest.zip` + `gtFine_trainvaltest.zip`, `~11.5 GB`) to `~/avrh_data/cityscapes_fine/` on Telecom Paris Slurm (extract to `/tmp` inside jobs).
- [ ] Accept Meta's DINOv3 license on Hugging Face (`facebook/dinov3-vits16-pretrain-lvd1689m`), download weights once to `~/avrh_data/dinov3_vits16_lvd1689m/` (+ backup on Google Drive). Verify `timm`/`transformers` offline load in `~/avrh-venv` (add `timm` / `transformers` if not installed).
- [ ] Write a deterministic 15-train / 3-dev city split JSON (`configs/cityscapes_train_dev_split.json`) for HPO without touching official `val`.

### Task 2: Model, Warp Front-End & Unit Tests (`src/warp_seg/`)
- [ ] Create `src/warp_seg/frontend.py`: differentiable `WarpFrontEnd1D` (`r2` FP16/BF16/FP32-safe antialiased matmul, `u1` `F.grid_sample` unwarp, `alpha` override for `α=0` uniform mode, `lo_density=0.5`, `hi_density=1/scale`, 12 fixed clip rounds, smoothness/entropy regularizer).
- [ ] Create `src/warp_seg/dinov3_rope.py`: wrapper around pretrained `DINOv3 ViT-S/16` injecting continuous unwarped `(x_tok, y_tok) ∈ [-1, 1]` into its native 2D RoPE (preserving CLS + 4 register tokens untouched and keeping `inv_freq` strictly FP32), adding zero-init `Linear(2 -> 384)` log-scale token embedding, and returning multi-depth features from blocks `{6, 9, 12}`.
- [ ] Create `src/warp_seg/model.py`: `WarpDINOv3SegNet` (parallel dense `3×3` 5-ch stem + `DINOv3` semantic branch + `C=128` FPN decoder + `u1` unwarp + `fuse_all_conv_bn` helper + `SegmentationBackbone` adapter for compatibility with `src/eval/`).
- [ ] Create `src/warp_seg/losses.py`: OHEM / focal / standard CrossEntropy (strictly ignoring `255`), warp regularizer (total variation + entropy on `dy`, `dx`), and Stage 2a top-k KL distillation loss (ignoring `255`).
- [ ] Add `tests/test_warp_seg.py`:
  1. `test_alpha_zero_matches_pretrained_dinov3`: at `α = 0` with zero-init scale proj, `DINOv3` branch output matches stock uniform `DINOv3 ViT-S/16` to `< 1e-5`.
  2. `test_gradients_flow_to_warp_frontend`: backward pass from `1024×2048` loss produces non-zero, finite gradients on `WarpFrontEnd1D.net` weights (confirming differentiability through `r2`, RoPE coords, and `u1`).
  3. `test_ignore_255_zero_grad`: changing labels on `255` pixels produces zero change in loss and warp gradients.
  4. `test_cuda_graph_fp16_capture` (CUDA test): captures `WarpDINOv3SegNet` in FP16 CUDA graph with `FUSE_BN=True`, exact `(1, 1024, 2048)` output, zero NaNs.
- [ ] Run `pytest -q`; commit.

### Task 3: Gate 0 — Real T4 Latency Check BEFORE Training (`~1 CU` on Colab T4)
- [ ] Add a minimal Colab timing notebook (or extend `notebooks/t4_arch_microbench_colab.ipynb`) timing the **actual `WarpDINOv3SegNet`** (`384×768` and `512×1024`, both `12`-layer and `8`-layer neck options, `FUSE_BN=True`) interleaved with **BN-fused `PIDNet-S`** and **BN-fused `BiSeNetV2`** in FP16 CUDA graphs.
- [ ] **Gate 0 pass rule:** Confirm `WarpDINOv3-384 <= 13.0 ms` and `WarpDINOv3-512 <= 21.5 ms` on T4. If `512×1024` exceeds budget, adjust neck depth (e.g., 8–10 blocks) *before* spending 3090 hours training.

### Task 4: Training Harness & Uniform Baselines (`~6–8` 3090-hrs)
- [ ] Implement `scripts/train_warp_seg.py` and `scripts/cluster/train_warp_seg.sh` (1× RTX 3090, BF16 AMP, `batch = 8`, AdamW `wd = 0.01`, cosine LR with 5-epoch warmup, backbone LR `1e-4` × layer-wise decay `0.85`, head/stem LR `1e-3`, random horizontal flip + color jitter + random scale `[0.75, 1.5]` + full-aspect `1024×2048` or `768×1536` crops — **note:** train on full-aspect / wide crops so the 1D warp sees realistic Cityscapes perspective!).
- [ ] Run **Baseline U-384** (`α = 0`, uniform `384×768`, `160` epochs, ~`2.5–3 h` on 1× 3090).
- [ ] Run **Baseline U-512** (`α = 0`, uniform `512×1024`, `160` epochs, ~`3.5–4 h` on 1× 3090).
- [ ] Record Cityscapes `dev` (3 held-out train cities) and `val` mIoU + per-class IoU in `results/warp_seg/TRIES.md`.
- [ ] **Gate 1 sanity check:** `Baseline U-512` should clear `~79–80+ mIoU` on Cityscapes `val` before moving to warp ablations (if lower, debug preprocessing/LR/augmentations first).

### Task 5: End-to-End Warp Training & Core Ablations (`~12–16` 3090-hrs)
Run at the stronger operating point (start on `384×768` for fast iteration, then run winner on `512×1024`):
- [ ] **Run W1 (Static Horizon Prior):** Fixed learned/scored horizon prior `P` + scene-coord RoPE + log-scale stem.
- [ ] **Run W2 (Learned `WarpFrontEnd1D` — Full Model):** Freeze warp (`α = 0`) for epochs `1–15`, unfreeze epochs `16–160` (`0.1×` LR + smoothness reg).
- [ ] **Run W3 (Geometry-Awareness Ablation — Core Hypothesis Test):** Identical to W2, *without* scene-coord RoPE (uniform RoPE) and *without* log-scale channels — directly proves whether warp-geometry awareness drives accuracy gains at strong warps (`lo=0.5, hi=1/scale`).
- [ ] **Run W4 (Small-Object Loss Variant):** W2 with OHEM / rare-class weighting; evaluate all W1–W4 + U baselines on:
  1. Cityscapes `val` (`500` imgs, 19-class mIoU + small-class mean IoU on `{pole, tlight, tsign, person, rider, moto, bike}`);
  2. Cityscapes-VPS `val` (`300` frames);
  3. `results/objects/` tiny+small moving-object recall (on P100s).

### Task 6: Stage 2a — Cached Teacher Distillation on Fine (`~4–8` 3090-hrs, `+4.5 GB` Disk)
- [ ] Pick one frozen high-accuracy teacher (`Mask2Former-Swin-L`, `83.3 mIoU`, or `D-FINE-seg-X`, `84.8 mIoU` — whichever loads cleanest with MIT/Apache weights).
- [ ] Run teacher **once** over `2,975` Cityscapes `train` images (`~5 min` on 1× 3090), saving `1/4`-res (`256×512`) top-4 class indices (`uint8`) + top-4 logits (`float16`) → `~4.5 GB` total on Slurm.
- [ ] Train `W2-Distill` (`384×768` and `512×1024`) with `CE + λ_kd · KL(T=2.0)` (masked on `ignore_index=255`). Target: `+1.0` to `+2.0 mIoU` gain at zero inference latency cost.

### Task 7: Final 3-Session T4 Proof & Write-Up (`~5 CU` on Colab T4)
- [ ] Run 3 fresh Colab T4 sessions timing the final `WarpDINOv3-384` and `WarpDINOv3-512` checkpoints (`FUSE_BN=True`) interleaved with **BN-fused** `PIDNet-S` and `BiSeNetV2` across scales `{0.25, 0.375, 0.5, 0.75, 1.0}`.
- [ ] Compute Pareto deltas + clip bootstrap CIs (`frontier=True`) on Cityscapes `val`, VPS `val`, and `results/objects/`.
- [ ] Archive checkpoints to Google Drive (`5 TB`); commit results summary to `results/warp_seg/README.md` and `results/warp_seg/TRIES.md`.
- [ ] **Optional Phase 2b Stretch (only if Stage 2a succeeds and time permits):** Convert Cityscapes `train_extra` (`20k` images) to JPEG-95 (`~7 GB`) on Colab/Drive, archive old `vps_train_all_chunk*.zip` from Slurm to Drive to free `21 GB`, cache `1/8`-res top-4 teacher logits (`~12 GB`), and run one `2× 3090` (`~15–20 h`) distillation run to push toward `83–84+ mIoU`.

---

## 7. Quick Reference for Future Sessions

- **Existing T4 microbenchmark notebook:** `notebooks/t4_arch_microbench_colab.ipynb`
- **Cluster SSH / Slurm rules:** `docs/cluster.md`
- **Canonical warp math reference:** `src/warp/grid.py` (`filter_taps`, `_axis_filter`, `axis_matrix`, `unwarp_logits`)
- **Evaluation & object recall harness:** `src/eval/metrics.py`, `src/eval/tradeoff.py`, `src/eval/objects.py`, `scripts/objects.py`
- **Success criteria:**
  1. **Self-Pareto (same architecture):** Learned warp + scene-coord RoPE (`W2`) beats uniform `U` of the same backbone at equal resolution/latency (especially on small classes & moving-object recall), and beats the geometry-blind ablation (`W3`).
  2. **Global T4 Frontier:** `WarpDINOv3-384` (`~11 ms`) and/or `WarpDINOv3-512` (`~19 ms`) beat `PIDNet-S` (`78.8` @ `21.5 ms`) and `BiSeNetV2` (`75.0` @ `33.3 ms`) on Cityscapes `val` mIoU at lower measured T4 latency.
