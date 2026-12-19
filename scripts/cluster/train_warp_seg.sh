#!/bin/bash
#SBATCH --partition=3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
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
# HEIGHTS uses ':' (sbatch --export splits on commas). EXTRA: more `train` arguments
# (smoke test: EXTRA="--epochs 1 --max-steps 30 --eval-every 0").
# Data: ~/avrh_data/cityscapes_train.zip (leftImg8bit/train + gtFine/train, staged for Method 11),
# unzipped to node-local /tmp, decoded arrays cached there on the first epoch.
# DINOv3 ViT-S/16 weights: the HF cache filled once on the gateway (runbook); the job is offline.
# Output: ~/avrh_results/warp_seg/runs/<NAME>/ (weights.pt, dev_eval.json at the end).
# Resumable per epoch: if the job hits the time limit, submit it again with the same variables.
set -euo pipefail
: "${NAME:?}" "${MODE:=U}" "${HEIGHTS:=384:416:448:512:576}"
RUN=$HOME/avrh_results/warp_seg/runs/$NAME

module purge
module load python/3.12.3
unset PYTHONPATH
source ~/avrh-venv/bin/activate
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

CS=/tmp/avrh_ws_$SLURM_JOB_ID
trap 'rm -rf "$CS"' EXIT
mkdir -p "$CS/cs" "$CS/npy"
python -c "import zipfile, sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" \
    "$HOME/avrh_data/cityscapes_train.zip" "$CS/cs"

cd "${REPO:-$HOME/avrh-ws}"
git log --oneline -1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
python -m pytest -q tests/test_warp_seg.py tests/test_warp_seg_train.py

mkdir -p "$RUN"
python -u -m scripts.train_warp_seg train --name "$NAME" --mode "$MODE" --heights "${HEIGHTS//:/,}" \
    --cityscapes "$CS/cs" --cache-dir "$CS/npy" --run-dir "$RUN" --workers 8 \
    --eval-heights 384,416,448,512,576,768,1024 ${EXTRA:-}
echo JOB_OK
