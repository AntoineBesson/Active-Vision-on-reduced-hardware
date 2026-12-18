# Response to the external audit of 2026-12-18

The audit (an adversarial review of Methods 1-6 and the moving-object study) listed 15 code
bugs (B-01..B-15), 9 reasoning limits (R-01..R-09) and 8 documentation issues (D-01..D-08).
Each code bug was checked against the code on `main` (6f27228) and, where it has a number,
against the committed results. Methods 7-11 live on other branches and were not audited;
they were checked here for use of the same code.

## Verdict per bug

| ID | Confirmed? | What was checked | Fixed here | Verdict impact |
|---|---|---|---|---|
| B-01 full frame priced without post-processing | **Yes** | `fullframe_ref` used `LatencyTables.fullframe` (backbone only) while M3/M4 paid `post`/`glimpse_post`. Recomputed from `results/objects/report_train_all_bisenetv2.json` + latency tables: reproduces the audit's numbers to 0.01 pt (4o-B y0.05: −2.66 area / −0.63 final_e2e / +1.31 area+post; 4o-N k4: −0.84 / +0.23 / +1.31) | `fullframe_ref(price="same_parts")` (backbone + post, = `predict_warp_frame`) is the default; M5/M6 keep `price="backbone"` for their registered `judges` and already had `judges_same_parts` | **BiSeNetV2 objects point estimates flip positive** (CIs not yet recomputed). PIDNet-S stays ≤ −6 pts. M3/M4 19-class verdicts unchanged (audit's 0-ms counterfactual, and M4 had `judges_e2e`) |
| B-02 oracle saliency counts the ego hood | **Yes** | `warp.oracle.saliency` had no ignore mask; `bound.py` and `bound2d.py` call it per frame. Only the static prior P (`prior --scored-only`) had the fix | `saliency(valid=...)`; `bound_clip`/`bound_clip2d(scored_only=True)`; `--unscored-oracle` reproduces old runs; rows record `oracle` | M5 phase 1 ceiling was understated (it passed anyway). **M6 at c0.5/0.75 tainted**; c0.25 (the best cell) unaffected per the audit |
| B-03 2-D Jacobian in normalised, not pixel, units | **Yes** | `corner_jacobians` worked on [0,1]²; frame is 2:1, so shear terms were ×2 / ×½ | Physical J = D J_norm D⁻¹ (cells are square, so aspect = gw/gh); new rotation-isotropy test | M6 only (clip/backoff over-triggered). Same rerun as B-02 |
| B-04 non-frontier curve readings | **Yes** | `latency_saved_at_equal_miou` and `clip_bootstrap` used `frontier=False`; `miou_at` interpolated through dips | `miou_at` reads the upper frontier (flat after its last point); `latency_saved` defaults to the frontier | M2 `latency_saved` CIs and the bogus M5p2 p95 "+8.08" go away on re-score; no mean verdict changes (the frontier can only lower a method's Δ) |
| B-05 M4 pricing claim inverted | Yes (by inspection) | eager FP32 `post`+`glimpse_post` vs M2's graph overhead | Not changed (closed method); documented in M4 README | None (0-ms M4 still < +1.0) |
| B-06 final sessions: references alone in last chunk | **Yes** | `final_cases` appended the 10 full frames after the finalists; `time_part` chunks in order | `interleave()` spreads references among cases | Favoured M2 finalists slightly; M2 still negative. M10 gate 0 ran in one chunk (checked) |
| B-07 no per-round warm-up | **Yes** | `interleaved_benchmark` warmed only once at the start | `round_warmup=3` untimed calls before each timed block | p95 only (and the M5p2 p95 artefact); every verdict reads the mean |
| B-08 t4/m3 session clocks mixed | Yes (by inspection) | `_merge` takes the median across all sessions | Not changed; caveat added to M4 README (M3 already had it) | None |
| B-09 compounded p95 judge | Yes (by inspection) | p95 over frames of summed per-part p95s | Not changed (secondary judge, conservative) | None |
| B-10 M3b warped confidence keeps border | **Yes** | `warp_memory` and `replay` dropped `valid`; M4's canvas had it | Confidence 0 where the warp has no source | ~0.1 pt on M3b; M3 gap is 2.6-7.3 pts |
| B-11 FP32 timing inputs, harness FP32 upsample | Yes (minor) | as described | Not changed (only inflates M3 reuse timings / RTX 2060 README numbers) | None |
| B-12 objects garbage on val RGB ids | **Yes** | val default is `panoptic_video` (random RGB ids); `frame_objects` assumes ×1000 | `clip_ground_truth` refuses non-divisor ids, with the fix in the message | None so far (only train_all scored). Matters for any val object read (M10/M11) |
| B-13 `.flip(1)` inside timed fusion | **Yes** | | flips moved out of the timed call | ~0.4 ms on a closed method's table |
| B-14 `select_greedy` −1e9 per neighbour, double deepcopy | Yes (minor) | in float32 `s − 1e9` collapses every suppressed score to −1e9, so ties go to the lowest index | Not changed | Edge case (k beyond the free cells) |
| B-15 side-car JSON check uses split, not directory | **Yes** | `train_all` reads `train` | `directory or split` | Diagnostic only |

R-01..R-09 are fair scope statements; R-02 (dynamic M5 policies never evaluated because of slow
FP64 code) and R-04 (M5/M6 never scored on moving objects) are real open gaps.
D-01, D-03, D-04, D-05, D-06 (partly), D-07 are fixed in this change; D-02 and D-08 are left.

## Methods 7-11 (not in the audit)

- **M7/M8/M9** price the full frame with the measured end-to-end `final` sessions on both sides
  (`results/method10/fullframe_train_all.json` → `price_ms`), so B-01 does not apply.
- **M10** times key, fresh and full frames end to end in the same interleaved session (one chunk),
  and reads medians: B-01, B-06 and B-07 do not change its gate 1 pass (PIDNet-S N/K2 +1.57,
  N/K3 +1.39). Its envelope reader `curve_at` is not frontier-based, but both curves rise
  monotonically up to the latencies it reads (~5-6 ms). Before its Phase 2 T4 sessions, merge this
  branch so they get the per-round warm-up.
- **M11** uses the scored-only error prior (`prior_scored_<model>.pt`) and the boundary prior skips
  ignored pixels; it uses the 1-D grid only. Not affected.
- Any **val** moving-object read (M10 Phase 2, M11 val) must load val with `panoptic_inst` (B-12).

## What needs to be rerun

CPU only (laptop, minutes; needs the experiment files on the laptop or cluster):
1. `method3 score` and `method4 score` on train_all (new same-parts reference + frontier).
2. `objects report` for both models on the rescored files: gives the BiSeNetV2 CIs. If the
   Method 2 screen's interval is above 0, the pre-registered Method 2 rerun (3 below) is due.
3. `method2` val re-score (latency-saved CIs) and the M5 phase 2 val verdict (p95 artefact).

GPU (none launched; the cluster is on hold):
4. Pre-registered Method 2 object-recall rerun, best BiSeNetV2 finalists with a prediction dump
   on 400 train_all clips: ~2-4 P100 GPU-h. Only if step 2 triggers it.
5. Method 6 oracle bound again (hood + Jacobian): 8 jobs × ~2 h = **~16 P100 GPU-h**. Needed only to
   publish M6's c0.5/0.75 numbers; otherwise report c0.25 only with a footnote.
6. Method 5 phase 1 bound with the masked oracle: ~5-8 P100 GPU-h. Optional (phase 2 closed M5).
7. Optional R-04: M5/M6 finalists on the moving-object metric: ~3-5 P100 GPU-h.

## GPU hours left in the project

| Item | Hardware | Hours |
|---|---|---|
| Audit reruns, required (1-3, 4 if triggered) | laptop CPU + P100 | 0-4 |
| Audit reruns, to publish clean M5/M6 numbers (5-7) | P100 | ~25-30 |
| M10 Phase 2: 3 streamed timing sessions + val read once | Colab T4 + any GPU | ~3-4 T4 + ~1 |
| M11 gate 1: 20 runs × 40 epochs + eval (estimate from gate 0 epoch times) | P100 | ~95 |
| M11 val: finalists + their envelope runs × 2 more seeds, val eval | P100 | ~30-65 |
| M11 T4 timing of warp + unwarp at 0.5-1.0, then final prices | Colab T4 | ~3-5 |
| **Total** | | **~150-200 P100 GPU-h + ~6-9 Colab T4 h** |

Not included: LZU's "saliency from the previous frame" follow-up (only if M11 gate 1 passes), a
re-run of M2-M4 on the GPU (not needed: their verdicts hold even at zero overhead).
