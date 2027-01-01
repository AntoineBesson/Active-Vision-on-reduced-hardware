#!/bin/bash
#SBATCH --partition=3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
# One WarpDINOv3SegNet training run on 1x RTX 3090 (plan Task 4; docs/cluster.md, runbook in
# docs/superpowers/plans/2026-12-18-warp-dinov3-segnet.md "Task 4 runbook").
#
#   cd ~/avrh-ws && sbatch --job-name=ws_U-multi --output=$HOME/avrh_jobs/%x_%j.out \
#       --export=ALL,NAME=U-multi,MODE=U,HEIGHTS=384:416:448:512:576 scripts/cluster/train_warp_seg.sh
#   cd ~/avrh-ws && sbatch --job-name=ws_U-512 --output=$HOME/avrh_jobs/%x_%j.out \
#       --export=ALL,NAME=U-512,MODE=U,HEIGHTS=512 scripts/cluster/train_warp_seg.sh
#
# HEIGHTS and EVAL_HEIGHTS use ':' (sbatch --export splits on commas; set EVAL_HEIGHTS="" to skip post-train eval).
# Convolutional network (plan 2026-12-22): EXTRA="--encoder resnet18d --dec-ch 128", and
# "--feat-teacher vit_base_patch16_dinov3.lvd1689m" for the DINOv3 feature loss; HEIGHTS multiples of 32.
# Jobs are offline: first fetch both weight files once on the gateway (ViT-B/16 is not the cached ViT-S/16):
#   python -c "import timm; [timm.create_model(m, pretrained=True) for m in ('resnet18d.ra2_in1k', 'vit_base_patch16_dinov3.lvd1689m')]"
# EXTRA: more `train` arguments (smoke test: EXTRA="--epochs 1 --max-steps 60 --eval-every 0").
# Data: ~/avrh_data/cityscapes_train.zip (leftImg8bit/train + gtFine/train, staged for Method 11),
# unzipped to node-local /tmp, decoded arrays cached there on the first epoch.
# DINOv3 ViT-S/16 weights: the HF cache filled once on the gateway (runbook); the job is offline.
# Output: ~/avrh_results/warp_seg/runs/<NAME>/ (weights.pt, dev_eval.json at the end).
# Resumable per epoch: if the job hits the time limit, submit it again with the same variables.
set -euo pipefail
: "${NAME:?}" "${MODE:=U}" "${HEIGHTS:=384:416:448:512:576}"
if [[ "${EXTRA:-}" == *--encoder* ]]; then DEFAULT_EVAL=512:640:704:768:864:896:1024; else DEFAULT_EVAL=384:416:448:512:576:768:1024; fi
EVAL_HEIGHTS="${EVAL_HEIGHTS-$DEFAULT_EVAL}"
RUN=$HOME/avrh_results/warp_seg/runs/$NAME

module purge
module load python/3.12.3
unset PYTHONPATH
source ~/avrh-venv/bin/activate
# nodemm01/nodemm05 lack libbz2.so.1.0 (torchvision import fails there): a copy in ~/avrh_libs fixes it
# (one-time on the gateway: mkdir -p ~/avrh_libs && cp -L /usr/lib64/libbz2.so.1* ~/avrh_libs/)
[ -d "$HOME/avrh_libs" ] && export LD_LIBRARY_PATH="$HOME/avrh_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -c "import bz2, torchvision" || { echo "torch/torchvision import failed on $(hostname)"; exit 1; }
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CS=/tmp/avrh_ws_$SLURM_JOB_ID
trap 'rm -rf "$CS"' EXIT TERM INT
mkdir -p "$CS/cs" "$CS/npy"
python -c "import zipfile, sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" \
    "$HOME/avrh_data/cityscapes_train.zip" "$CS/cs"

cd "${REPO:-$HOME/avrh-ws}"
git log --oneline -1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
TESTS=(tests/test_warp_seg.py tests/test_warp_seg_train.py)
[[ "${EXTRA:-}" == *--encoder* ]] && TESTS+=(tests/test_convseg.py)
KD_ARGS=()
if [[ -n "${TEACHER:-}" ]]; then  # Task 6: TEACHER=<cache folder of scripts.cache_teacher>, read from local /tmp
    cp -r "$TEACHER" "$CS/teacher"
    KD_ARGS=(--teacher-cache "$CS/teacher")
    TESTS+=(tests/test_warp_seg_distill.py)
fi
if [[ -n "${EXTRA_IMAGES:-}" ]]; then  # self-training: folder of scripts.pseudo_label, read from home
    KD_ARGS+=(--extra-images "$EXTRA_IMAGES")
    TESTS+=(tests/test_extra.py)
fi
python -m pytest -q "${TESTS[@]}"

mkdir -p "$RUN"
EVAL_ARGS=()
if [[ -n "$EVAL_HEIGHTS" ]]; then
    EVAL_ARGS=(--eval-heights "${EVAL_HEIGHTS//:/,}")
fi
python -u -m scripts.train_warp_seg train --name "$NAME" --mode "$MODE" --heights "${HEIGHTS//:/,}" \
    --cityscapes "$CS/cs" --cache-dir "$CS/npy" --run-dir "$RUN" --workers "${SLURM_CPUS_PER_TASK:-4}" \
    "${EVAL_ARGS[@]}" "${KD_ARGS[@]}" ${EXTRA:-}
echo JOB_OK
