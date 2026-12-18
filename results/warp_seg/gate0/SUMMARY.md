# Gate 0 (T4 latency before training), session g0-s1, 2026-12-19

Colab T4 (driver 580.82.07, torch 2.14.1+cu130), FP16, batch 1, CUDA graphs, BN folded,
1024x2048 frame in, 1024x2048 labels out, random weights. Notebook commit 8cc6c87; raw file
`gate0_g0-s1.json`. D-FINE-seg re-timed as CUDA graphs after fix ec3842a (session g0-s1-dfine2,
same runtime); the D-FINE rows in the raw file are the earlier eager fallback.

Latency drifts ~+12% over the first minutes (PIDNet-S 0.75 anchor 10.35 -> ~11.9 ms, then stable),
so compare each case to the PIDNet-S anchors timed in the same part.

## Median end-to-end ms

| case | ms | same-part PIDNet-S 0.75 / 1.0 anchor |
|---|---|---|
| PIDNet-S fused 0.25 / 0.375 / 0.5 / 0.75 / 1.0 | 3.29 / 4.29 / 5.64 / 10.36 / 17.16 | 10.35 / 16.79 (cool start) |
| BiSeNetV2 fused 0.25 / 0.375 / 0.5 / 0.75 / 1.0 | 3.55 / 5.56 / 8.54 / 17.10 / 27.14 | |
| D-FINE-seg-N 0.5 / 0.75 / 1.0 (graph) | 9.08 / 19.95 / 31.59 | 11.16-11.95 / 18.02-19.38 |
| D-FINE-seg-S 0.5 / 0.75 / 1.0 (graph) | 14.14 / 33.00 / 57.06 | |
| U fpn4 L12 @ 384 / 416 / 448 / 512 / 576 | 13.65 / 16.67 / 19.00 / 26.28 / 34.56 | ~11.9 / ~19.3 |
| W1 fpn4 L12 @ 384 / 416 / 448 / 512 / 576 | 13.57 / 16.45 / 18.80 / 25.65 / 34.87 | |
| W2 fpn4 L12 @ 384 / 416 / 448 / 512 / 576 | 14.53 / 17.47 / 19.92 / 27.09 / 36.17 | |

W2 @384, decoder x neck depth (L12 / L10 / L8): fpn4 14.58 / 13.10 / 11.49; eomt 15.78 / 14.23 / 12.61;
fpn2 16.02 / 14.22 / 12.77. W2 @512: fpn4 27.47 / 24.12 / 20.63; eomt 28.11 / 24.67 / 21.26;
fpn2 29.65 / 25.56 / 22.04.

## Reading

- fpn4 is the cheapest decoder at both heights (eomt +0.6-1.2 ms, fpn2 +1.4-2.2 ms).
- The plan's projections were optimistic: 384 L12 is 13.6-14.5 ms (projected 10.7-11.5), 512 L12 is
  25.7-27.1 ms (projected 19-20). Only W2/384/fpn4/L8 is under the PIDNet-S 0.75 anchor; nothing at 512
  is under PIDNet-S 1.0 (best: L8, +1.3 ms).
- At 12 blocks, height 448 costs about what PIDNet-S 1.0 costs (19-20 ms).
- W1 costs the same as U (precomputed matrices); W2's learned front end adds 0.9-1.6 ms.
- BiSeNetV2 is slower than PIDNet-S at every scale >= 0.375, so PIDNet-S and D-FINE-seg form the
  latency side of the envelope. D-FINE-seg-N at 0.5 (9.1 ms) and -S at 0.5 (14.1 ms) need accuracy
  measured at those scales.
