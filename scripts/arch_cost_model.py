"""Analytic cost model of WarpDINOv3SegNet / HiResStemNet and a T4 latency fit (2026-12-22).

Pure numpy, no torch: FLOPs (2 per multiply-add), parameters and memory traffic are counted from the
layer shapes in src/warp_seg/{model,variants,frontend}.py. The latency fit uses the measured T4 medians
of Gate 0 (g0-s1) and Gate 0b (g0b-s1), each rescaled by its chunk's PIDNet-S full-size anchor to the
env-s1 anchor (19.01 ms), so heat drift cancels.

    python scripts/arch_cost_model.py            # tables to stdout
"""
from __future__ import annotations

import math

import numpy as np

D, MLP, HEADS, PATCH, PREFIX, NCLS, DEC = 384, 1536, 6, 16, 5, 19, 128
FRAME = (1024, 2048)


def vit_flops(h: int, depth: int = 12):
    """(GEMM flops, attention flops, tokens) of the DINOv3 ViT-S/16 trunk at input height h (w = 2h)."""
    n = (h // PATCH) * (2 * h // PATCH)
    t = n + PREFIX
    embed = 2 * n * (3 * PATCH * PATCH) * D
    gemm_blk = 2 * t * (3 * D * D + D * D + 2 * D * MLP)  # qkv, proj, fc1, fc2
    att_blk = 2 * 2 * t * t * D  # QK^T and AV
    return embed + depth * gemm_blk, depth * att_blk, n


def conv(cin, cout, k, hw):
    return 2 * cin * cout * k * k * hw


def stem_flops(h: int, vit_tokens: int, geometry: bool = True):
    """Dense detail stem + fpn4 decoder at stem height h (w = 2h), per layer."""
    w = 2 * h
    p2, p4, p8 = (h // 2) * (w // 2), (h // 4) * (w // 4), (h // 8) * (w // 8)
    cin = 5 if geometry else 3
    layers = {
        "s2 3x3 s2 5->32": conv(cin, 32, 3, p2),
        "s4a 3x3 s2 32->64": conv(32, 64, 3, p4),
        "s4b 3x3 64->64": conv(64, 64, 3, p4),
        "s8a 3x3 s2 64->128": conv(64, 128, 3, p8),
        "s8b 3x3 128->128": conv(128, 128, 3, p8),
        "lat4 1x1 64->128": conv(64, DEC, 1, p4),
        "lat8 1x1 128->128": conv(128, DEC, 1, p8),
        "latv 1x1 1152->128": conv(3 * D, DEC, 1, vit_tokens),
        "fuse4 3x3 128->128": conv(DEC, DEC, 3, p4),
        "cls 1x1 128->19": conv(DEC, NCLS, 1, p4),
    }
    return layers


def w1_matmul_flops(h: int):
    """StaticWarp: dense My (h x H) @ frame (3 x H x W) @ Mx^T (W x w)."""
    H, W = FRAME
    w = 2 * h
    return 2 * 3 * (h * H * W + h * W * w)


def w1_taps(h: int, d_min: float = 0.5):
    return int(math.floor(2.0 / ((h / FRAME[0]) * d_min) + 1e-9)) + 3


def params():
    blk = 3 * D * D + D * D + 2 * D * MLP + (D + MLP + D) + 4 * D + 2 * D  # weights, biases (no qkv bias), 2 LN, 2 LayerScale
    vit = 3 * PATCH * PATCH * D + D + 12 * blk + PREFIX * D + 2 * D
    stem = (5 * 9 * 32 + 32 * 9 * 64 + 64 * 9 * 64 + 64 * 9 * 128 + 128 * 9 * 128) + (32 + 64 + 64 + 128 + 128)  # fused BN -> bias
    dec = 64 * DEC + 128 * DEC + 3 * D * DEC + DEC * DEC * 9 + DEC + DEC * NCLS + NCLS
    return vit, stem, dec, 2 * D + D


def output_bytes():
    """Fixed tail of every model's contract: 19-ch FP16 logits at full res (write + argmax read) + int64 labels."""
    px = FRAME[0] * FRAME[1]
    return 2 * NCLS * px * 2 + 8 * px + 3 * px * 2  # + FP16 frame read


# ----------------------------------------------------------------------------------------------- #
# Measured T4 medians (PyTorch FP16, CUDA graphs, BN folded, batch 1, frame in -> labels out).
# (label, vit_h, stem_h, depth, ms, chunk anchor PIDNet-S@1.0 mean)
REF = 19.01
G0_C1 = np.mean([19.58, 19.26, 19.13, 19.44])
G0B = {0: np.mean([18.18, 18.94, 18.97]), 1: np.mean([18.81, 19.32]), 2: np.mean([17.29, 17.68]), 3: 16.94}
POINTS = [
    ("g0 U384 L12", 384, 384, 12, 13.65, G0_C1), ("g0 U416 L12", 416, 416, 12, 16.67, G0_C1),
    ("g0 U448 L12", 448, 448, 12, 19.00, G0_C1), ("g0 U512 L12", 512, 512, 12, 26.28, G0_C1),
    ("g0 U576 L12", 576, 576, 12, 34.56, G0_C1),
    ("g0b U384 L8", 384, 384, 8, 9.96, G0B[1]), ("g0b U448 L8", 448, 448, 8, 13.57, G0B[1]),
    ("g0b U512 L8", 512, 512, 8, 18.44, G0B[1]), ("g0b U384 L10", 384, 384, 10, 11.55, G0B[1]),
    ("g0b U448 L10", 448, 448, 10, 16.29, G0B[1]), ("g0b U512 L10", 512, 512, 10, 22.37, G0B[1]),
    ("g0b ref U384", 384, 384, 12, 11.45, G0B[3]), ("g0b ref U448", 448, 448, 12, 16.03, G0B[3]),
    ("g0b ref U512", 512, 512, 12, 21.86, G0B[3]),
    ("g0b HS vit256 stem384", 256, 384, 12, 7.40, G0B[2]), ("g0b HS vit256 stem512", 256, 512, 12, 8.67, G0B[2]),
    ("g0b HS vit320 stem480", 320, 480, 12, 10.07, G0B[2]), ("g0b HS vit320 stem640", 320, 640, 12, 12.19, G0B[2]),
    ("g0b HS vit384 stem576", 384, 576, 12, 14.55, G0B[2]), ("g0b HS vit384 stem768", 384, 768, 12, 17.52, G0B[2]),
]


def features(vit_h, stem_h, depth):
    g, a, n = vit_flops(vit_h, depth)
    c = sum(stem_flops(stem_h, n).values())
    return np.array([1.0, g / 1e9, a / 1e9, c / 1e9])


def fit(rows):
    X = np.stack([features(*r[1:4]) for r in rows])
    y = np.array([r[4] * REF / r[5] for r in rows])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coef, X, y


# env-s1 (heat-corrected table of results/warp_seg/TRIES.md): U's latency per engine, and the bars.
HEIGHTS = np.array([384, 416, 448, 512, 576])
U_MS = {"PyTorch": np.array([13.52, 16.54, 18.78, 25.73, 35.13]), "TensorRT": np.array([9.37, 10.90, 12.46, 17.35, 23.24])}
DEV = {"U": np.array([76.20, 76.90, 77.53, 78.75, 79.48]), "U-Distill": np.array([77.38, 77.48, 78.64, 79.53, 80.24])}
DEV_768 = {"U": 80.27, "U-Distill": 80.82}
BARS = {"PyTorch": [(9.21, 78.3), (11.31, 79.4), (18.08, 80.8)], "TensorRT": [(6.96, 78.3), (7.75, 79.4), (11.44, 80.8)]}
# SCTNet-B-Seg75: scale -> val mIoU
SCTNET_B = {0.25: 64.4, 0.375: 72.3, 0.5: 76.1, 0.75: 79.7, 1.0: 79.9}


def review_tables():
    """Follow-up to the 2026-12-22 adversarial review: distillation, TensorRT, dense-CNN fallback."""
    curve = {r: np.polyfit(np.log(HEIGHTS), a, 1) for r, a in DEV.items()}
    acc = lambda r, h: float(np.polyval(curve[r], np.log(h)))  # noqa: E731
    print("\n== Accuracy curves (dev)")
    for r, c in curve.items():
        res = np.abs(np.polyval(c, np.log(HEIGHTS)) - DEV[r]).max()
        print(f"  {r}: {c[1]:.1f} + {c[0]:.2f} ln h, max residual {res:.2f}")

    print("\n== Points missing at each bar, as built (latency = quadratic in tokens, fitted per engine on U)")
    n = 2 * HEIGHTS ** 2 / PATCH ** 2
    grid = np.arange(192, 769)
    for eng, ms in U_MS.items():
        lat = np.polyfit(n, ms, 2)
        for t, bar in BARS[eng]:
            h = grid[np.polyval(lat, 2 * grid ** 2 / PATCH ** 2) <= t].max()
            print(f"  {eng} {t} ms, bar {bar}: height {h}; "
                  + "; ".join(f"{r} short by {bar - acc(r, h):.1f}" for r in DEV))

    print("\n== Same with free attention and free decoder (PyTorch heights of the budget bound)")
    for h, bar in ((384, 78.3), (448, 79.4), (576, 80.8)):
        print(f"  height {h}, bar {bar}: " + "; ".join(f"{r} short by {bar - acc(r, h):.1f}" for r in DEV))

    print("\n== Share of the ViT(h) -> ViT(2h) gap the detail stem must recover")
    for r in DEV:
        for h, bar in ((256, 78.3), (320, 79.4), (384, 80.8)):
            hi = np.interp(np.log(2 * h), np.log([512, 576, 768]), [*DEV[r][3:], DEV_768[r]])
            print(f"  {r} {h}/{2*h}: {acc(r, h):.1f} -> {hi:.1f}, bar {bar}: {(bar - acc(r, h)) / (hi - acc(r, h)):.0%}")

    print("\n== Dense-CNN fallback: points needed above SCTNet-B's val accuracy at the same input scale")
    px = FRAME[0] * FRAME[1] / 1e6
    ls, la = np.log(list(SCTNET_B)), list(SCTNET_B.values())
    for eng, costs in (("PyTorch", (10, 12.5, 15)), ("TensorRT", (6, 7, 8))):
        for c in costs:
            for t, bar in BARS[eng][1:]:
                sc = min(1.0, math.sqrt(t / c / px))
                print(f"  {eng} {c} ms/Mpx, {t} ms: scale {sc:.2f}, needs {bar - np.interp(np.log(sc), ls, la):+.1f}")


def main():
    print("== Parameters (BN folded)")
    vit, stem, dec, sp = params()
    print(f"ViT {vit:,}  stem {stem:,}  decoder {dec:,}  scale_proj {sp:,}  total {vit + stem + dec + sp:,}")

    print("\n== FLOPs per configuration (GFLOP, 2 per MAC)")
    print("config | tokens | ViT GEMM | attention | stem+dec | total | attention share of ViT")
    for vh, sh in [(256, 256), (256, 512), (320, 640), (384, 384), (384, 768), (448, 448), (512, 512), (576, 576)]:
        g, a, n = vit_flops(vh)
        c = sum(stem_flops(sh, n).values())
        print(f"vit{vh}/stem{sh} | {n} | {g/1e9:.1f} | {a/1e9:.1f} | {c/1e9:.1f} | {(g+a+c)/1e9:.1f} | {a/(g+a):.0%}")

    print("\n== Stem + fpn4 layers at stem 384 and 512 (GFLOP)")
    for sh, vh in [(384, 384), (512, 256)]:
        _, _, n = vit_flops(vh)
        for k, v in stem_flops(sh, n).items():
            print(f"  stem{sh} {k}: {v/1e9:.2f}")

    print("\n== W1 dense-matmul resampling")
    for h in (256, 384, 448, 512, 768):
        taps = w1_taps(h)
        print(f"  h{h}: {w1_matmul_flops(h)/1e9:.1f} GFLOP dense; rows hold <= {taps} nonzeros of {FRAME[0]} "
              f"({taps/FRAME[0]:.1%}) -> banded cost {2*3*(h*FRAME[1]*taps + h*2*h*w1_taps(h))/1e9:.2f} GFLOP")

    print(f"\n== Fixed output tail: {output_bytes()/1e6:.0f} MB -> >= {output_bytes()/320e9*1e3:.2f} ms at 320 GB/s")

    print("\n== Latency fit T = t0 + a*GEMM + b*attn + c*conv (ms, GFLOP), anchors rescaled to 19.01 ms")
    coef, X, y = fit(POINTS)
    t0, a, b, c = coef
    print(f"t0 {t0:.2f} ms | GEMM {1/a:.1f} TFLOP/s | attention {1/b:.1f} TFLOP/s | conv {1/c:.1f} TFLOP/s")
    pred = X @ coef
    for r, yy, pp in zip(POINTS, y, pred):
        print(f"  {r[0]:<24} meas {yy:6.2f}  fit {pp:6.2f}  err {pp-yy:+.2f}")
    print(f"  RMS error {np.sqrt(np.mean((pred-y)**2)):.2f} ms")
    plain = [r for r in POINTS if "HS" not in r[0]]
    coef2, _, _ = fit(plain)
    print("\n== Hold-out: fit on plain ViT points only, predict the HiResStem points")
    for r in POINTS:
        if "HS" in r[0]:
            m = r[4] * REF / r[5]
            p = features(*r[1:4]) @ coef2
            print(f"  {r[0]:<24} meas {m:6.2f}  pred {p:6.2f}  err {p-m:+.2f}")
    print(f"  plain-only coef: t0 {coef2[0]:.2f}, GEMM {1/coef2[1]:.1f}, attn {1/coef2[2]:.1f}, conv {1/coef2[3]:.1f} TFLOP/s")

    print("\n== Time split of the fit per config (ms)")
    for vh, sh, dpt in [(384, 384, 12), (512, 512, 12), (256, 512, 12), (320, 640, 12)]:
        f = features(vh, sh, dpt)
        parts = f * coef
        print(f"  vit{vh}/stem{sh}: fixed {parts[0]:.2f} GEMM {parts[1]:.2f} attn {parts[2]:.2f} conv {parts[3]:.2f} = {parts.sum():.2f}")

    print("\n== Rivals (ultralytics fused GFLOPs at 1024x2048 scaled by s^2; env-s1 PyTorch ms; val mIoU)")
    for name, gf, s, ms, miou in [("YOLO26n", 23.8, 1.0, 9.21, 78.3), ("YOLO26n", 23.8, 0.75, 6.68, 76.6),
                                  ("YOLO26s", 91.0, 0.75, 11.31, 79.4), ("YOLO26s", 91.0, 0.5, 5.98, 76.4),
                                  ("YOLO26m", 305.5, 0.5, 11.75, 78.8), ("YOLO26m", 305.5, 0.375, 7.74, 75.5)]:
        f = gf * s * s
        px = FRAME[0] * FRAME[1] * s * s
        print(f"  {name}@{s}: {f:.1f} GFLOP, {f/ms:.1f} TFLOP/s eff, {f*1e9/px/1e3:.0f} kFLOP/input px, {ms/ (px/1e6):.2f} ms/Mpx, {miou}")
    for vh, sh, ms, miou in [(384, 384, 13.52, 76.2), (448, 448, 18.78, 77.5), (512, 512, 25.73, 78.8)]:
        g, a, n = vit_flops(vh)
        f = (g + a + sum(stem_flops(sh, n).values())) / 1e9
        px = vh * 2 * vh
        print(f"  ours U{vh}: {f:.1f} GFLOP, {f/ms:.1f} TFLOP/s eff, {f*1e9/px/1e3:.0f} kFLOP/input px, {ms/(px/1e6):.2f} ms/Mpx, {miou} dev")

    print("\n== Accuracy vs resolution (U-multi dev): slope per ln(height)")
    hs = np.array([384, 416, 448, 512, 576]); acc = np.array([76.20, 76.90, 77.53, 78.75, 79.48])
    k, a0 = np.polyfit(np.log(hs), acc, 1)
    print(f"  max |residual| of the log fit: {np.abs(np.polyval([k, a0], np.log(hs)) - acc).max():.2f}")
    print(f"  A(h) = {a0:.1f} + {k:.2f} ln h  -> {k/2:.2f} per ln(pixels); A(256) log-linear = {a0 + k*np.log(256):.1f}")
    for ratio in (1.5, 2.0, 2.2, 3.0):
        print(f"  cost-per-pixel ratio {ratio}: equal-time deficit = {k/2*np.log(ratio):.2f} mIoU")

    print("\n== Budget bound: largest ViT height (12 blocks, stem at the same height) under each hull bar")
    for budget, bar, rival in [(9.4, 78.3, "YOLO26n s1.0"), (11.3, 79.4, "YOLO26s s0.75"), (18.1, 80.8, "YOLO26s s1.0")]:
        best = None
        for h in range(192, 769, 16):
            if features(h, h, 12) @ coef <= budget:
                best = h
        need = bar - (a0 + k * np.log(best))
        print(f"  {budget} ms ({rival}, {bar}): ViT height <= {best} -> U-curve {a0 + k*np.log(best):.1f}; "
              f"needs +{need:.1f} from non-resolution levers")
        for dpt in (8, 10):
            hb = max(h for h in range(192, 769, 16) if features(h, h, dpt) @ coef <= budget)
            print(f"     depth {dpt}: height <= {hb}")
        for label, mask in (("free attention", [1, 1, 0, 1]), ("free attention and free stem/decoder", [1, 1, 0, 0])):
            hb = max(h for h in range(192, 769, 16) if features(h, h, 12) @ (coef * np.array(mask)) <= budget)
            print(f"     {label}: height <= {hb} -> U-curve {a0 + k*np.log(hb):.1f}")

    print("\n== Ceiling of a vertical 1-D warp at h384 (horizon band: 18.75% of rows, 2.23 of the 3.29 points)")
    f, share = 0.1875, 2.23 / 3.29
    for m in (1.5, 2.0, 2.67):  # 2.67 = d_max = 1/scale at h384
        rest = (1 - f * m) / (1 - f)
        # half the slope: the warp changes the vertical resolution only
        print(f"  band density x{m}: rest x{rest:.2f} -> {0.5*k*(share*np.log(m) + (1-share)*np.log(rest)):+.2f} mIoU")

    print("\n== Detail-stem candidate, ViT 256 / stem 512, decoder width 128 -> 64")
    global DEC
    f128 = features(256, 512, 12) @ coef
    DEC = 64
    f64 = features(256, 512, 12) @ coef
    DEC = 128
    print(f"  {f128:.2f} -> {f64:.2f} ms (saves {f128 - f64:.2f})")
    review_tables()


if __name__ == "__main__":
    main()
