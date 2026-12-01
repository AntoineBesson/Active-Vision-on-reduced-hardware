# Active Vision Transformers (aViT): what it does, and how it differs from our work

Fry, Kim, Lewandowski, Taher, Dudek, Kelly, Davison. *Active Vision Transformers.* arXiv 2611.39952, v1 posted 29 Nov 2026 (preprint).
Code: github.com/nmjfry/active-vision-transformers (MIT). Weights: huggingface.co/Small-ML/aViT (license depends on the backbone).

Read on 2026-12-01 from the arXiv HTML. Sections 1-4.1 were read as written. Numbers marked (†) come from a summary of the later sections and tables; check them against the PDF before quoting.

## What aViT does
- Takes a pretrained ViT (default DINOv3 ViT-B/16) and fine-tunes it on foveated **token glimpses**. Square boxes grow from 16 px at the fixation to 128 px at the edge, and each box is averaged down to one 16×16 token. The frame itself is not warped.
- The full-frame ViT is the teacher. A "canvas" memory builds up over glimpses and is carried across video frames.
- **Fixations are never learned.** Training samples them uniformly at random (U-IID). At test time they come from outside: object boxes (YOLO11 tracker), grids, coarse-to-fine, or random. They compare these strategies on DAVIS (†Table 8: one glimpse, 41.2-50.8 J&F across strategies). They leave "task-specific glimpse policies" to future work (†).
- Semantic segmentation on **ADE20K only**: †42.9 / 44.8 / 46.0 mIoU at 1 / 4 / 16 glimpses, against 48.6 for full-frame DINOv3-B. Video results are object segmentation (DAVIS, YouTube-VOS, MOSE), not video semantic segmentation. No driving data, no Cityscapes.
- Cost: 17.8 GFLOPs per glimpse at 720 px, against 499 GFLOPs for full-frame DINOv3. 37 fps on an iPhone 13. †3.41 ms per glimpse on an RTX 5090.
- Does not appear to cite (body text only): learning-to-zoom / LZU, saliency-based sampling (Recasens 2018), or real-time segmenters (BiSeNet, PIDNet).

## What aViT already shows (we cannot claim it)
"Foveated input lets a segmentation model run at a fraction of the compute." aViT shows this for large ViT foundation models, and glimpse models go back to Mnih et al. (2014).

## What stays ours
1. **Where to look.** Our methods choose the fixation or warp from the model's own signals. aViT uses random, scheduled or detector fixations and leaves learned policies open.
2. **Real-time segmenters on reduced hardware.** PIDNet-S and BiSeNetV2, kept frozen except in Method 11, scored on end-to-end latency on a T4 GPU. aViT uses ViT-B/L foundation models and reports FLOPs and phone fps.
3. **Driving video and video semantic segmentation.** Cityscapes-VPS with a fixed protocol (train_all for development, val read once), including the negative methods.
4. **Resampling the frame for a CNN.** Separable and 2-D warps (Methods 5, 6) and fine-tuning on warped frames (Method 11), rather than multi-resolution tokens for a ViT.

## Use
- Cite as closely related concurrent work in the introduction and related work.
- Possible baseline later: aViT-B with object or grid fixations on our clips, at a matched glimpse or FLOP budget. Caveats: it needs a segmentation head trained for the Cityscapes classes, and its cost per token is not comparable to our CNNs, so match on measured T4 latency.

## Draft related-work sentence
> Closest to our setting, Active Vision Transformers [Fry et al. 2026] adapt a pretrained ViT to foveated glimpses with a recurrent canvas memory, matching much of the full-frame accuracy at a fraction of the FLOPs; their fixations, however, are sampled at random during training and supplied by a schedule or an object tracker at test time. We instead study *where* to place the high-resolution region for real-time CNN segmenters, under an end-to-end latency budget on driving video.
