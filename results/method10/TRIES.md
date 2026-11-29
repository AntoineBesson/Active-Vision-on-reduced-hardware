# Method 10 (reuse the slow branch across frames): tries

Spec: [docs/superpowers/specs/2026-11-23-method10-slow-branch-reuse-design.md](../../docs/superpowers/specs/2026-11-23-method10-slow-branch-reuse-design.md).

| Date | What | Where | Outcome |
|---|---|---|---|
| 2026-11-23 | Spec drafted (gate 0 cost split, gate 1 staleness bound) | cloud thread | nothing coded or run; awaits Antoine's acceptance |
| 2026-11-24 | Spec accepted (scales 0.5 and 1, +1.0 margins, moving objects in gate 1, gate 1 on the cluster); written as frozen but NOT model-agnostic; literature check: mechanism = Clockwork Convnets 2016 | cloud thread | gate 0 coded; FLOP prediction: BiSeNetV2 fresh = 95 % of full (expected fail), PIDNet-S 67 % (ceiling ~+1 at s=1, several points at 0.5) |
| 2026-11-24 | Gate 0 on a Colab T4 (1 session, envelope priced in the same session) | Colab | **PASSES at s = 0.5 for both models, FAILS at s = 1 for both.** PIDNet-S 0.5: fresh 4.70 ms = 74 % of key 6.34 ms, ceiling +4.72 (K=inf), +2.10/+2.97/+3.40/+3.66 at K=2..5. BiSeNetV2 0.5: fresh 6.90 = 76 % of 9.02 (its semantic branch is 2.2 ms despite 5 % of FLOPs), ceiling +1.77 (K=inf), +0.08/+0.82/+1.06/+1.20. s = 1: PIDNet-S +0.41 max, BiSeNetV2 -0.22. Gate 1 runs s = 0.5 only. [gate0_report.json](gate0_report.json) |
| 2026-11-24 | Renamed Method 9 -> Method 10 (9 was the scale selector on branch 7qe7zd). Gate 1 coded (scale 0.5, N + H0, k = 1..4, objects), fixture smoke test passes | cloud thread | awaiting cluster run (4 chunks x 2 models) |
| 2026-11-29 | Gate 1, train_all, 400 clips, cluster jobs 1125839-46 | cluster | **PIDNet-S PASSES** (finalists N/K2 +1.57 [+0.58, +2.25] at 5.52 ms, N/K3 +1.39 [+0.37, +2.39] at 5.24 ms; moving recall vs envelope +3.2 / +4.3, CIs above 0). **BiSeNetV2 FAILS** (best N +0.13, CI includes 0). H0 bound: PIDNet-S up to +2.42, BiSeNetV2 up to +0.58. FF curve check vs Methods 7/8: 0.000. [gate1_score.log](gate1_score.log) |
| 2026-11-29 | Phase 2 timing notebook (streamed K-frame calls, PIDNet-S 0.5 K=2/3, 3 sessions) | cloud thread | awaiting Antoine's 3 T4 sessions |
