# Method 11 (fine-tuning on warped frames): tries

Spec: [docs/superpowers/specs/2026-11-25-method11-warp-finetune-design.md](../../docs/superpowers/specs/2026-11-25-method11-warp-finetune-design.md).

| Date | What | Where | Outcome |
|---|---|---|---|
| 2026-12-01 | Boundary prior from the 2,975 Cityscapes train frames (`boundary-prior`) | laptop CPU | 5 min; mean boundary share 0.0139; committed as `prior_boundary.pt`/`.json` |
| 2026-12-01 | Data to the cluster: `cityscapes_train.zip` (7.6 GB, stored, 2,975 images + 2,975 labelIds) | laptop → cluster | the laptop disk had 5 GB free, so the zip was streamed over ssh, deterministic and resumable; the VPN cut the link about every 0.8 GB, 12 tries |
| 2026-12-01 | Gate 0 training, 4 jobs on Tesla P100 from a separate clone `~/avrh-m11` at 57b5d67 (jobs 1129997-1130000) | cluster | all COMPLETED, JOB_OK, 13 tests pass on the node. lr 0, 20 steps at c1 (batch 4×2): 33 s BiSeNetV2, 28 s PIDNet-S. 1 epoch at c0.5 (batch 8, 371 steps): 217 s BiSeNetV2, 211 s PIDNet-S |
| 2026-12-01 | Gate 0 eval, chunk 1, clips 0126 0127 0128 0129 0131, first submission (jobs 1130013-1130016) | cluster | scored clip 0126 only: `sbatch --export` splits `CLIPS=a,b,c` at the commas. Fix: export CLIPS in the shell, keep it out of `--export`. The evals resumed and finished |
| 2026-12-01 | Gate 0 eval, same 5 clips (jobs 1130022-1130027, d449e73), `summary` on the laptop | cluster + laptop CPU | **Gate 0 passes for both models.** (a) lr 0 at c1 vs public c1: BiSeNetV2 53.44 vs 53.44, PIDNet-S 53.99 vs 53.99 (identical). (b) 1 epoch at c0.5 vs public c0.5: BiSeNetV2 50.50 vs 50.88 (−0.38), PIDNet-S 51.03 vs 49.55 (+1.48); both within 2 points |
